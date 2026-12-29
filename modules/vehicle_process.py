"""The vehicle process: the deterministic car runs apart from the SLAI agents, which need seconds and hundreds of megabytes.

* The child owns the PWM board, the Pico link and the emergency-stop input. It ticks at ``control.rate_hz`` and imports no agent.
* The parent sends short requests (drive this route, stop) and receives a snapshot 20 times a second.
* If the parent disappears, the child sees the closed pipe, commands neutral and exits.
* If the child disappears or stops answering, the parent ends it and writes neutral itself, because a PCA9685 keeps its last pulse.
* If both are killed at once nothing in Python is left to do it: the systemd unit in docs/OPERATION.md runs ``--neutral`` afterwards.
"""
from __future__ import annotations

import gc
import multiprocessing
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

from ..utils.rc_errors import CommunicationError, HardwareError, RoboCarError

logger = get_logger("RoboCar Vehicle Process")
SNAPSHOT_S, SILENCE_S = 0.05, 1.0
REQUESTS = ("drive_route", "pulse", "stop", "clear", "health", "get_parameter", "set_parameter", "advise_speed", "driving_log", "locate", "simulation")


@dataclass(frozen=True)
class VehicleSpec:
    """Everything the child needs to build the car. Plain values, so it can be sent to a new process."""

    config: Mapping[str, Mapping[str, Any]]
    hardware: Mapping[str, Any]
    simulate: bool = False
    port: Optional[str] = None
    simulation: Mapping[str, Any] = field(default_factory=dict)     # keyword arguments of SimulatedCar


def pwm_writer(spec: VehicleSpec) -> Any:
    from ..motion_controller import PCA9685Writer

    device = spec.hardware["devices"]["pwm"]
    return PCA9685Writer(bus=1, address=int(device["address"]), frequency_hz=spec.config["motion"]["pwm_freq_hz"])


def write_neutral(spec: VehicleSpec) -> None:
    """Open the PWM board, command motor neutral and straight wheels, and close it."""
    from ..motion_controller import MotionController

    if not spec.simulate:
        devices = spec.hardware["devices"]
        MotionController(spec.config, pwm_writer(spec), throttle_channel=devices["esc"]["pwm_channel"], steering_channel=devices["steering_servo"]["pwm_channel"]).close()


def build_core(spec: VehicleSpec, clock: Callable[[], float] = time.monotonic) -> tuple[Any, Any]:
    """(core, simulated car or None). On the vehicle every part has to open; nothing is skipped or simulated."""
    from ..hardware.hardware_map import HardwareMap
    from ..main_sensor import SensorBus, SerialTransport
    from ..motion_controller import MotionController
    from .vehicle_core import VehicleCore

    hw, devices = HardwareMap(spec.hardware), spec.hardware["devices"]
    esc, servo = devices["esc"]["pwm_channel"], devices["steering_servo"]["pwm_channel"]
    if spec.simulate:
        from .simulation import SimulatedCar

        car = SimulatedCar(spec.config, clock=clock, pinmap=hw.pinmap_hash(), **spec.simulation)
        car.channels = {esc: "esc", servo: "servo"}
        bus = SensorBus(lambda: car, full_duplex=hw.full_duplex, expected_pinmap=hw.pinmap_hash(), clock=clock)
        bus.open()
        return VehicleCore(dict(spec.config), bus, MotionController(spec.config, car, throttle_channel=esc, steering_channel=servo), clock=clock), car   # type: ignore[arg-type]

    from ..hardware.pi5 import EStopInput, release_uart_tx

    motion = MotionController(spec.config, pwm_writer(spec), throttle_channel=esc, steering_channel=servo)      # neutral before anything else
    try:
        if hw.pi_tx_must_float:
            release_uart_tx(hw.pin("pi5", "link_tx"))
        link = spec.hardware["link"]
        port = spec.port or (link["usb_device"] if hw.profile == "usb" else link["uart_device"])
        bus = SensorBus(lambda: SerialTransport(port, int(link["baud"])), full_duplex=hw.full_duplex, expected_pinmap=hw.pinmap_hash(), clock=clock)
        bus.open()
        if hw.pi_tx_must_float:                                    # opening the port may have switched the pin back to the UART
            release_uart_tx(hw.pin("pi5", "link_tx"))
        estop = None
        if devices["e_stop"]["status"] != "absent":
            try:
                estop = EStopInput(hw.pin("pi5", "e_stop"), active_low=bool(devices["e_stop"]["active_low"]))
            except HardwareError as exc:
                if hw.confirmed("e_stop"):
                    raise
                logger.warning("The unconfirmed emergency-stop input could not be opened: %s", exc)
        return VehicleCore(dict(spec.config), bus, motion, estop=estop, estop_confirmed=hw.confirmed("e_stop"), clock=clock), None   # type: ignore[arg-type]
    except BaseException:
        motion.close()
        raise


def answer(core: Any, car: Any, name: str, args: Mapping[str, Any]) -> Any:
    if name not in REQUESTS:
        raise ValueError(f"unknown request {name!r}")
    if name == "stop":
        return core.stop(args["reason"], latch=bool(args.get("latch")))
    if name == "advise_speed":
        core.safety.advised_cap_mps = args["cap_mps"]
        return None
    if name == "driving_log":
        return [list(row) for row in core.log]
    if name == "locate":
        if core.segment is not None:
            return {"located": False, "reason": "not while driving"}
        core.localizer.x[:3] = args["x"], args["y"], args["yaw"]
        return {"located": True}
    if name == "simulation":
        if car is None:
            return None
        car.faults ^= set(args.get("toggle_faults", ()))
        car.add_walls(args.get("add_walls", ()))
        return {"x": car.x, "y": car.y, "yaw": car.yaw, "v": car.v, "contacts": car.contacts, "min_clearance_m": car.min_clearance, "faults": sorted(car.faults)}
    return getattr(core, name)(**args)


def vehicle_main(pipe: Any, spec: VehicleSpec) -> None:
    """Entry point of the child process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)                    # Ctrl+C goes to the parent, which stops us in order
    ending = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: ending.set())
    try:
        core, car = build_core(spec)
    except BaseException as exc:                                    # noqa: BLE001 - whatever stops the car from being built is reported
        pipe.send(("failed", f"{type(exc).__name__}: {exc}"))
        return
    scheduling = "normal"
    if not spec.simulate:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(20))
            scheduling = "real-time"
        except (AttributeError, OSError):
            logger.warning("No permission for real-time scheduling; the control loop runs at normal priority (docs/OPERATION.md)")
    gc.collect()
    gc.freeze()
    period, sent_event = 1.0 / spec.config["control"]["rate_hz"], 0
    due = last_snapshot = time.monotonic()
    try:
        pipe.send(("ready", {"pid": os.getpid(), "scheduling": scheduling}))
        while not ending.is_set():
            core.tick()
            while pipe.poll():
                number, name, args = pipe.recv()
                if name == "shutdown":
                    ending.set()
                    break
                try:
                    pipe.send(("reply", number, True, answer(core, car, name, args)))
                except (EOFError, BrokenPipeError):
                    raise
                except Exception as exc:                            # noqa: BLE001 - a bad request must not stop the control loop
                    pipe.send(("reply", number, False, f"{type(exc).__name__}: {exc}"))
            now = time.monotonic()
            if now - last_snapshot >= SNAPSHOT_S:
                last_snapshot, snap = now, core.snapshot(sent_event)
                if snap["events"]:
                    sent_event = snap["events"][-1]["id"]
                pipe.send(("snapshot", snap))
            due = max(due + period, now)
            time.sleep(max(0.0, due - time.monotonic()))
    except (EOFError, BrokenPipeError, OSError) as exc:
        logger.critical("The SLAI side is gone (%s); the car stops", type(exc).__name__)
    finally:
        core.close()


class VehicleClient:
    """The parent's end. Every method is safe to call from any thread."""

    def __init__(self, spec: VehicleSpec, on_snapshot: Callable[[dict[str, Any]], None]) -> None:
        self.spec, self._on_snapshot = spec, on_snapshot
        self._lock = threading.Lock()
        self._waiting: dict[int, list[Any]] = {}
        self._number = 0
        self._heard = 0.0
        self.info: dict[str, Any] = {}
        self.failure: Optional[str] = None
        self._closing = False
        self._process: Any = None

    def start(self, timeout_s: float = 30.0) -> None:
        context = multiprocessing.get_context("spawn")
        self._pipe, theirs = context.Pipe()
        self._process = context.Process(target=vehicle_main, args=(theirs, self.spec), name="robocar-vehicle", daemon=False)
        self._process.start()
        theirs.close()
        if not self._pipe.poll(timeout_s):
            self._end_child()
            raise CommunicationError("RoboCar", "vehicle process", f"no answer within {timeout_s:.0f} s")
        try:
            kind, info = self._pipe.recv()
        except EOFError as exc:
            raise CommunicationError("RoboCar", "vehicle process", "it ended while starting") from exc
        if kind != "ready":
            self._process.join(5)
            raise HardwareError("vehicle", "start", str(info))
        self.info, self._heard = info, time.monotonic()
        self._thread = threading.Thread(target=self._listen, name="robocar-vehicle-listener", daemon=True)
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self.failure is None and self._process is not None and self._process.is_alive()

    def _listen(self) -> None:
        while True:
            try:
                if not self._pipe.poll(0.1):
                    if not self._closing and time.monotonic() - self._heard > SILENCE_S:
                        self._lost("the vehicle process stopped answering")
                        return
                    continue
                message = self._pipe.recv()
            except (EOFError, OSError):
                if not self._closing:
                    self._lost("the vehicle process ended")
                return
            self._heard = time.monotonic()
            if message[0] == "snapshot":
                try:
                    self._on_snapshot(message[1])
                except Exception:                                   # noqa: BLE001
                    logger.exception("Snapshot could not be processed")
            elif message[0] == "reply":
                with self._lock:
                    slot = self._waiting.pop(message[1], None)
                if slot is not None:
                    slot[1:] = [message[2], message[3]]
                    slot[0].set()

    def _lost(self, reason: str) -> None:
        self.failure = reason
        self._end_child()
        try:
            write_neutral(self.spec)
            logger.critical("%s; neutral was written from here", reason)
        except RoboCarError as exc:
            self.failure = f"{reason}, and neutral could not be written: {exc}"
            logger.critical(self.failure)
        with self._lock:
            waiting, self._waiting = list(self._waiting.values()), {}
        for slot in waiting:
            slot[1:] = [False, self.failure]
            slot[0].set()
        self._on_snapshot({"failure": self.failure, "latched": self.failure, "events": [{"id": -1, "event": "vehicle.process_lost", "severity": "critical", "reason": reason}]})

    def _end_child(self) -> None:
        if self._process is not None and self._process.is_alive():
            self._process.terminate()
            self._process.join(0.5)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(1.0)

    def request(self, name: str, timeout_s: float = 2.0, **args: Any) -> Any:
        slot: list[Any] = [threading.Event(), False, "no answer"]
        with self._lock:
            if self.failure or self._process is None:
                raise CommunicationError("RoboCar", "vehicle process", self.failure or "not started")
            self._number += 1
            number = self._number
            self._waiting[number] = slot
            try:
                self._pipe.send((number, name, args))
            except (OSError, ValueError) as exc:
                self._waiting.pop(number, None)
                raise CommunicationError("RoboCar", "vehicle process", str(exc)) from exc
        if not slot[0].wait(timeout_s):
            with self._lock:
                self._waiting.pop(number, None)
            raise CommunicationError("RoboCar", "vehicle process", f"{name}: no answer within {timeout_s} s")
        if not slot[1]:
            raise RuntimeError(f"{name}: {slot[2]}")
        return slot[2]

    def close(self) -> None:
        if self._process is None:
            return
        self._closing = True
        try:
            with self._lock:
                self._pipe.send((0, "shutdown", {}))
        except OSError:
            pass                                                    # it is gone already, or it sees the end of the pipe below
        self._process.join(5.0)
        if self._process.is_alive():
            self._end_child()
            write_neutral(self.spec)
        self._pipe.close()
        self._process = None


__all__ = ["VehicleSpec", "VehicleClient", "build_core", "vehicle_main", "write_neutral"]
