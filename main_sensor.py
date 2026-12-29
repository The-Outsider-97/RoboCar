"""Host side of the Pico link: transport, frame decoding, link health and the vehicle lights.

:class:`SensorBus` has no thread. The control loop calls :meth:`SensorBus.pump` on every tick, so a frame is always handled in the same
place and order as the control step that uses it. A link that fails stays failed until real frames arrive again; there is no fallback to
simulated data. Simulation is a transport of its own (:mod:`.modules.simulation`), chosen before anything starts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Protocol

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

from .firmware.pico import rc_protocol as proto
from .hardware.gnss import GNSSFix, L76KNMEAParser
from .utils.rc_errors import CommunicationError

logger = get_logger("RoboCar Sensors")
CLEAR = math.inf                       # a range sensor measured and found nothing in range; None means there is no measurement


# ------------------------------------------------------------------------------------------------------------------- one sensor frame
@dataclass(frozen=True, slots=True)
class SensorReading:
    """One frame in SI units. ``t`` is the host's monotonic time of receipt; the ages count from the measurement on the Pico to that moment."""

    t: float
    seq: int
    pico_s: float
    accel: Optional[tuple[float, float, float]] = None        # m/s^2
    gyro: Optional[tuple[float, float, float]] = None         # rad/s
    ticks: Optional[int] = None
    tick_period_s: Optional[float] = None
    tick_age_s: Optional[float] = None
    front_m: Optional[float] = None
    front_age_s: Optional[float] = None
    rear_m: Optional[float] = None
    rear_age_s: Optional[float] = None
    tof_m: Optional[float] = None
    tof_age_s: Optional[float] = None
    mag_ut: Optional[tuple[float, float, float]] = None
    mag_age_s: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe; a range with nothing in it is the word "clear"."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        return {k: "clear" if v == CLEAR else list(v) if isinstance(v, tuple) else v for k, v in out.items()}


def _scaled(value: Any, scale: float) -> Optional[float]:
    return value * scale if type(value) is int and value >= 0 else None


def _triple(value: Any, scale: float) -> Optional[tuple[float, float, float]]:
    if isinstance(value, list) and len(value) == 3 and all(type(v) is int for v in value):
        return (value[0] * scale, value[1] * scale, value[2] * scale)
    return None


def _range(value: Any) -> Optional[float]:
    return CLEAR if value == -1 and type(value) is int else _scaled(value, 0.001)


def parse_sensor_frame(frame: Mapping[str, Any], now: float) -> Optional[SensorReading]:
    """A field that is missing or of the wrong type becomes None, never a default. Without sequence and time the frame is refused."""
    if type(frame.get("q")) is not int or type(frame.get("m")) is not int:
        return None
    return SensorReading(
        t=now, seq=frame["q"], pico_s=frame["m"] / 1000.0, accel=_triple(frame.get("a"), 1e-3), gyro=_triple(frame.get("g"), 1e-4),
        ticks=frame["e"] if type(frame.get("e")) is int and frame["e"] >= 0 else None, tick_period_s=_scaled(frame.get("p"), 1e-6),
        tick_age_s=_scaled(frame.get("pa"), 1e-6), front_m=_range(frame.get("f")), front_age_s=_scaled(frame.get("fa"), 1e-3),
        rear_m=_range(frame.get("r")), rear_age_s=_scaled(frame.get("ra"), 1e-3), tof_m=_range(frame.get("z")), tof_age_s=_scaled(frame.get("za"), 1e-3),
        mag_ut=_triple(frame.get("b"), 1.0), mag_age_s=_scaled(frame.get("ba"), 1e-3))


# --------------------------------------------------------------------------------------------------------------------------- transports
class Transport(Protocol):
    simulated: bool

    def read(self) -> bytes: ...
    def write(self, data: bytes) -> None: ...
    def close(self) -> None: ...


class SerialTransport:
    """The Pico over a UART or USB port. Reading never blocks: it returns what the operating system already has."""

    simulated = False

    def __init__(self, port: str, baud: int) -> None:
        import serial  # type: ignore

        self.port = find_pico_port() if port == "auto" else port
        self._serial = serial.Serial(self.port, baud, timeout=0, write_timeout=0.05)

    def read(self) -> bytes:
        return self._serial.read(self._serial.in_waiting or 0)

    def write(self, data: bytes) -> None:
        self._serial.write(data)

    def close(self) -> None:
        self._serial.close()


def find_pico_port() -> str:
    """The one USB port with Raspberry Pi's vendor id. Several or none is an error: the wrong device must not be mistaken for the car."""
    from serial.tools import list_ports  # type: ignore

    ports = [p.device for p in list_ports.comports() if p.vid == 0x2E8A]
    if len(ports) != 1:
        raise CommunicationError("Raspberry Pi", "Pico", f"expected one Pico on USB, found {len(ports)}: {ports}")
    return ports[0]


# ------------------------------------------------------------------------------------------------------------------------------- lights
class LightingMode(str, Enum):
    OFF = "off"
    DRIVE = "drive"
    TURN = "turn"
    OBSTACLE = "obstacle"
    PARKING = "parking"


@dataclass(frozen=True, slots=True)
class Pattern:
    kind: int = proto.OFF
    low_hz: float = 0.0
    high_hz: float = 0.0                # the Pico alternates between the two rates

    def wire(self) -> list[int]:
        return [self.kind, round(self.low_hz * 1000), round(self.high_hz * 1000)]


@dataclass(frozen=True, slots=True)
class LightingCommand:
    mode: LightingMode = LightingMode.OFF
    white: bool = False
    red: bool = False
    front: Pattern = Pattern()          # yellow at the front (GP2)
    rear: Pattern = Pattern()           # yellow at the rear (GP22)
    duration_s: float = 0.0

    def frame(self, sequence: int) -> dict[str, Any]:
        return {"k": "l", "q": sequence, "w": int(self.white), "r": int(self.red), "f": self.front.wire(), "b": self.rear.wire(),
                "d": round(self.duration_s * 1000)}


class VehicleLights:
    """Which lights are wanted. The yellow lights are front and rear, not left and right, so a coming turn blinks both of them.

    Priority: parking pulse, obstacle warning, coming turn, driving, off. Each yellow light warns for its own end of the car.
    """

    def __init__(self, config: Mapping[str, Any], clock: Callable[[], float] = time.monotonic) -> None:
        self._cfg, self._clock = config, clock
        self.driving = False
        self.turn_distance_m: Optional[float] = None
        self._parked_at: Optional[float] = None
        self._ranges: tuple[Optional[float], Optional[float]] = (None, None)

    def drive(self, on: bool) -> None:
        self.driving = on
        if on:
            self._parked_at = None
        else:
            self.turn_distance_m = None

    def park(self) -> None:
        self.drive(False)
        self._parked_at = self._clock()

    def observe(self, front_m: Optional[float], rear_m: Optional[float]) -> None:
        self._ranges = (front_m, rear_m)

    def _warning(self, distance: Optional[float]) -> Pattern:
        c = self._cfg
        if distance is None or distance > c["obstacle_start_m"]:
            return Pattern()
        near = min(1.0, (c["obstacle_start_m"] - distance) / (c["obstacle_start_m"] - c["obstacle_full_rate_m"]))
        rate = [round(2 * (s + near * (f - s))) / 2 for s, f in zip(c["obstacle_slow_hz"], c["obstacle_fast_hz"])]     # half-hertz steps: fewer messages
        return Pattern(proto.BLINK, *rate)

    def command(self) -> LightingCommand:
        c = self._cfg
        if self._parked_at is not None:
            left = c["parking_duration_s"] - (self._clock() - self._parked_at)
            if left > 0:
                pulse = Pattern(proto.PULSE, c["parking_pulse_hz"], c["parking_pulse_hz"])
                return LightingCommand(LightingMode.PARKING, front=pulse, rear=pulse, duration_s=c["parking_duration_s"])
            self._parked_at = None
        if not self.driving:
            return LightingCommand()
        front, rear = (self._warning(d) for d in self._ranges)
        if front.kind or rear.kind:
            return LightingCommand(LightingMode.OBSTACLE, True, True, front, rear)
        if self.turn_distance_m is not None and self.turn_distance_m <= c["turn_activation_m"]:
            blink = Pattern(proto.BLINK, c["turn_blink_hz"], c["turn_blink_hz"])
            return LightingCommand(LightingMode.TURN, True, True, blink, blink)
        return LightingCommand(LightingMode.DRIVE, True, True)


# ------------------------------------------------------------------------------------------------------------------------ the link itself
class SensorBus:
    KEEPALIVE_S, LIGHT_REPEAT_S, REOPEN_S = 0.25, 1.0, 1.0

    def __init__(self, connect: Callable[[], Transport], *, full_duplex: bool, expected_pinmap: str = "", clock: Callable[[], float] = time.monotonic) -> None:
        self._connect, self.full_duplex, self._expected, self._clock = connect, full_duplex, expected_pinmap, clock
        self._transport: Optional[Transport] = None
        self._lines = proto.LineBuffer()
        self._gnss = L76KNMEAParser()
        self.latest: Optional[SensorReading] = None
        self.last_health: Optional[Mapping[str, Any]] = None
        self.last_health_at: Optional[float] = None
        self.counters = {"frames": 0, "lost_frames": 0, "bad_lines": 0, "pico_restarts": 0, "transport_errors": 0, "gnss_sentences": 0, "gnss_rejected": 0}
        self.last_error: Optional[str] = None
        self._sequence = 0
        self._sent_at = self._lights_at = self._retry_at = -math.inf
        self._lights: Optional[LightingCommand] = None

    @property
    def connected(self) -> bool:
        return self._transport is not None

    @property
    def simulated(self) -> bool:
        return self._transport is not None and self._transport.simulated

    def open(self) -> None:
        """Open the link or raise. Used at start-up, where a missing Pico must stop the application."""
        if self._transport is None:
            try:
                self._transport = self._connect()
            except CommunicationError:
                raise
            except Exception as exc:                              # noqa: BLE001
                raise CommunicationError("Raspberry Pi", "Pico", f"{type(exc).__name__}: {exc}") from exc

    def close(self) -> None:
        transport, self._transport = self._transport, None
        if transport is not None:
            try:
                transport.close()
            except Exception as exc:                              # noqa: BLE001
                logger.warning("Closing the Pico link failed: %s", exc)

    def _broken(self, exc: BaseException) -> None:
        self.counters["transport_errors"] += 1
        self.last_error = f"{type(exc).__name__}: {exc}"
        self._retry_at = self._clock() + self.REOPEN_S
        logger.error("Pico link failed: %s", self.last_error)
        self.close()

    def pump(self) -> tuple[list[SensorReading], list[GNSSFix]]:
        """Everything that arrived since the last call. A broken link is reopened once a second; until then the lists are empty."""
        now = self._clock()
        if self._transport is None:
            if now < self._retry_at:
                return [], []
            try:
                self.open()
                self._lines = proto.LineBuffer()
            except CommunicationError as exc:
                self.last_error, self._retry_at = str(exc), now + self.REOPEN_S
                return [], []
        try:
            data = self._transport.read()                         # type: ignore[union-attr]
        except Exception as exc:                                  # noqa: BLE001 - serial, OS and USB errors all mean the link is gone
            self._broken(exc)
            return [], []
        readings: list[SensorReading] = []
        fixes: list[GNSSFix] = []
        for line in self._lines.feed(data):
            frame = proto.decode(line)
            if frame is None:
                self.counters["bad_lines"] += 1
            elif frame["k"] == "s":
                reading = parse_sensor_frame(frame, now)
                if reading is None:
                    self.counters["bad_lines"] += 1
                    continue
                self._count(reading)
                self.latest = reading
                readings.append(reading)
            elif frame["k"] == "h":
                self.last_health, self.last_health_at = frame, now
            elif frame["k"] == "n":
                fix = self._nmea(frame.get("s"), now)
                if fix is not None:
                    fixes.append(fix)
        return readings, fixes

    def _count(self, reading: SensorReading) -> None:
        self.counters["frames"] += 1
        previous = self.latest
        if previous is None:
            return
        if reading.pico_s < previous.pico_s:
            self.counters["pico_restarts"] += 1
        elif reading.seq > previous.seq + 1:
            self.counters["lost_frames"] += reading.seq - previous.seq - 1

    def _nmea(self, body: Any, now: float) -> Optional[GNSSFix]:
        if not isinstance(body, str):
            return None
        self.counters["gnss_sentences"] += 1
        try:
            return self._gnss.feed("$" + body, receipt_monotonic=now)
        except Exception:                                         # noqa: BLE001 - a sentence that fails its checksum is dropped and counted
            self.counters["gnss_rejected"] += 1
            return None

    def _send(self, frame: Mapping[str, Any]) -> bool:
        if self._transport is None or not self.full_duplex:
            return False
        try:
            self._transport.write(proto.encode(frame))
            self._sent_at = self._clock()
            return True
        except Exception as exc:                                  # noqa: BLE001
            self._broken(exc)
            return False

    def show(self, command: LightingCommand) -> None:
        """Send the lights when they changed, and repeat them every second in case a line was lost. Also keeps the link alive."""
        now = self._clock()
        if command != self._lights or now - self._lights_at >= self.LIGHT_REPEAT_S:
            if command.duration_s and command == self._lights:    # repeating a timed pattern would restart it
                pass
            else:
                self._sequence += 1
                if self._send(command.frame(self._sequence)):
                    self._lights, self._lights_at = command, now
                    return
        if now - self._sent_at >= self.KEEPALIVE_S:
            self._sequence += 1
            self._send({"k": "p", "q": self._sequence})

    def health(self) -> dict[str, Any]:
        now = self._clock()
        pico = dict(self.last_health or {})
        out = {
            "connected": self.connected, "mode": "simulation" if self.simulated else "hardware", "direction": "both" if self.full_duplex else "from Pico only",
            **self.counters, "frame_age_s": None if self.latest is None else round(now - self.latest.t, 3),
            "heartbeat_age_s": None if self.last_health_at is None else round(now - self.last_health_at, 3),
            "devices": pico.get("dev", {}), "pico_errors": pico.get("err", {}), "imu_pins": pico.get("i2c0"), "last_error": self.last_error,
            "warnings": []}
        if pico and self._expected and pico.get("hw") != self._expected:
            out["warnings"].append(f"the Pico runs pin map {pico.get('hw')}, configs/hardware.yaml is {self._expected}: export and copy the firmware again")
        if pico and pico.get("v") != proto.VERSION:
            out["warnings"].append(f"the Pico speaks protocol {pico.get('v')}, the host {proto.VERSION}")
        return out


__all__ = ["CLEAR", "SensorReading", "SensorBus", "SerialTransport", "Transport", "VehicleLights", "LightingCommand", "LightingMode", "Pattern",
           "parse_sensor_frame", "find_pico_port"]
