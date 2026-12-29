"""The simulated car: physics, a room with walls, and a Pico that speaks the real link protocol.

It replaces the two hardware ends only (the serial transport and the PWM writer). Everything between them is the code that drives the vehicle,
so a simulated run also exercises framing, checksums, freshness and fusion. It is a model with round numbers, not a copy of your car: results say
that the software behaves, never that the vehicle is calibrated or safe.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..firmware.pico import rc_protocol as proto

Segment = tuple[float, float, float, float]


def box(x0: float, y0: float, x1: float, y1: float) -> list[Segment]:
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def demo_room() -> list[Segment]:
    """6 x 5 m room, the car starts at the origin heading along +x, with a cupboard and a chair in the way."""
    return [*box(-1.0, -2.5, 5.0, 2.5), *box(1.8, -0.7, 2.2, 0.5), *box(3.3, 0.9, 3.7, 1.3)]


@dataclass
class Plant:
    """Longitudinal first-order motor with rolling friction, bicycle steering with a servo lag."""

    top_speed_mps: float = 2.5          # at full throttle
    motor_tau_s: float = 0.30
    friction_mps2: float = 0.6
    dead_band: float = 0.03
    servo_tau_s: float = 0.06
    steering_offset: float = 0.0        # normalized; a car that pulls to one side


@dataclass
class SimulatedCar:
    """World, physics, the PWM writer and the Pico transport in one object, driven by ``clock``."""

    config: Mapping[str, Mapping[str, Any]]
    walls: Sequence[Segment] = field(default_factory=demo_room)
    plant: Plant = field(default_factory=Plant)
    seed: int = 0
    clock: Callable[[], float] = time.monotonic
    gnss_origin: Optional[tuple[float, float, float]] = None       # latitude, longitude, heading of the local x axis against east (radians)
    magnets: Sequence[tuple[float, float]] = ()
    pinmap: str = ""
    simulated: bool = True

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._w = np.array(self.walls, dtype=float).reshape(-1, 4)
        self.x = self.y = self.yaw = self.v = self.steer = self.yaw_rate = 0.0
        m = self.config["motion"]
        self._neutral, self._center = m["esc_neutral_us"], m["servo_center_us"]
        self._esc = float(self._neutral)
        self._servo = float(self._center)
        self.channels = {0: "esc", 1: "servo"}
        self.pulses: list[tuple[float, int, int]] = []             # (time, channel, us): what a PCA9685 would have been told
        self.faults: set[str] = set()                              # front_sonar, rear_sonar, tof, imu, magnetometer, hall, silent, corrupt, unplugged, pwm
        self.distance = 0.0
        self.contacts = 0
        self.min_clearance = math.inf
        self.gyro_bias = float(self._rng.normal(0, 0.01))
        self._start = self._t = self.clock()
        self._next_frame = self._next_health = self._next_gnss = self._t
        self._seq = 0
        self._ticks = 0
        self._tick_times: list[float] = []
        v = self.config["vehicle"]
        self._per_tick = math.pi * v["wheel_diameter_m"] / (v["ticks_per_rev"] * v["gear_ratio"])
        self.received: list[Mapping[str, Any]] = []
        self._host_at: Optional[float] = None
        self._inbox = proto.LineBuffer()
        self._outbox: list[bytes] = []
        self._sonar: dict[str, tuple[Optional[int], float]] = {"f": (None, self._t), "r": (None, self._t), "z": (None, self._t)}
        self._sonar_due = self._t

    def add_walls(self, walls: Sequence[Segment]) -> None:
        """Put something in the way, also while the car drives."""
        self.walls = [*self.walls, *(tuple(w) for w in walls)]
        self._w = np.array(self.walls, dtype=float).reshape(-1, 4)

    # ------------------------------------------------------------------------------------------------------------------ PWM writer
    def write_us(self, channel: int, pulse_us: int) -> None:
        if "pwm" in self.faults:
            raise OSError("simulated: the PCA9685 does not answer")
        self._advance()
        self.pulses.append((self._t, channel, pulse_us))
        if self.channels.get(channel) == "esc":
            self._esc = float(pulse_us)
        elif self.channels.get(channel) == "servo":
            self._servo = float(pulse_us)

    # ------------------------------------------------------------------------------------------------------------------- transport
    def read(self) -> bytes:
        if "unplugged" in self.faults:
            raise OSError("simulated: the serial device disappeared")
        self._advance()
        out, self._outbox = self._outbox, []
        if "silent" in self.faults:
            return b""
        data = b"".join(out)
        if "corrupt" in self.faults and data:
            damaged = bytearray(data)
            for i in self._rng.integers(0, len(damaged), max(1, len(damaged) // 60)):
                damaged[i] ^= 0x15
            data = bytes(damaged)
        return data

    def write(self, data: bytes) -> None:
        for line in self._inbox.feed(data):
            frame = proto.decode(line)
            if frame is not None:
                self.received.append(frame)
                self._host_at = self._t

    def close(self) -> None:
        return None

    # --------------------------------------------------------------------------------------------------------------------- physics
    def _advance(self) -> None:
        now = self.clock()
        if now - self._t > 2.0:                                    # the process was suspended; do not simulate the gap
            self._t = now - 0.02
        while self._t + 0.005 <= now + 1e-9:
            self._physics(0.005)
            self._pico(self._outbox)
        del self._outbox[:-500]                                    # a serial driver's buffer is finite too

    def _physics(self, dt: float) -> None:
        self._t += dt
        m, v = self.config["motion"], self.config["vehicle"]
        span = m["esc_max_us"] - self._neutral if self._esc >= self._neutral else self._neutral - m["esc_min_us"]
        throttle = (self._esc - self._neutral) / span
        drive = self.plant.top_speed_mps * throttle if abs(throttle) > self.plant.dead_band else 0.0
        a = (drive - self.v) / self.plant.motor_tau_s
        a -= math.copysign(min(self.plant.friction_mps2, abs(self.v) / dt), self.v) if self.v and not drive else 0.0
        self.v += max(-2.5, min(2.5, a)) * dt
        if not drive and abs(self.v) < 0.01:
            self.v = 0.0
        reach = m["servo_max_us"] - self._center
        wanted = (self._servo - self._center) / reach * (-1 if m["steering_inverted"] else 1) + self.plant.steering_offset
        self.steer += (max(-1.0, min(1.0, wanted)) - self.steer) * dt / self.plant.servo_tau_s
        self.yaw_rate = self.v * math.tan(self.steer * v["max_steer_rad"]) / v["wheelbase_m"]
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += self.yaw_rate * dt
        before, self.distance = self.distance, self.distance + abs(self.v) * dt
        if "hall" not in self.faults and int(self.distance / self._per_tick) > int(before / self._per_tick):
            self._ticks += 1
            self._tick_times = [*self._tick_times[-1:], self._t]
        if self.v:
            clearance = self.clearance()
            self.min_clearance = min(self.min_clearance, clearance)
            if clearance <= 0.0:
                self.contacts += 1
                self.v = 0.0
                self.x -= math.copysign(0.002, drive or 1) * math.cos(self.yaw)
                self.y -= math.copysign(0.002, drive or 1) * math.sin(self.yaw)

    def _outline(self) -> np.ndarray:
        v = self.config["vehicle"]
        front, back, half = v["wheelbase_m"] + v["front_overhang_m"], -0.08, v["width_m"] / 2
        xs = np.linspace(back, front, 6)
        points = np.array([(x, s * half) for x in xs for s in (-1, 1)] + [(e, y) for e in (back, front) for y in np.linspace(-half, half, 5)[1:-1]])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return points @ np.array([[c, s], [-s, c]]) + (self.x, self.y)

    def clearance(self) -> float:
        """Smallest distance from the car's outline to a wall; 0 when a wall crosses the outline."""
        p = self._outline()[:, None, :]
        a, b = self._w[None, :, :2], self._w[None, :, 2:]
        d = b - a
        f = np.clip(((p - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
        nearest = float(np.linalg.norm(p - a - f[..., None] * d, axis=-1).min())
        return 0.0 if nearest < 0.004 else nearest

    def _cast(self, x: float, y: float, angles: np.ndarray, limit: float) -> Optional[float]:
        """Distance to the nearest wall within a fan of rays, None when nothing is closer than ``limit``."""
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
        ex, ey = self._w[:, 2] - self._w[:, 0], self._w[:, 3] - self._w[:, 1]
        ox, oy = self._w[:, 0] - x, self._w[:, 1] - y
        det = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t, u = (ox * ey - oy * ex) / det, (ox * dy - oy * dx) / det
        hit = t[(np.abs(det) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)]
        return float(hit.min()) if hit.size and hit.min() <= limit else None

    # ------------------------------------------------------------------------------------------------------------------ Pico frames
    def _measure(self) -> None:
        v = self.config["vehicle"]
        nose = v["wheelbase_m"] + v["front_overhang_m"]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        for key, fault, along, facing, half, limit, noise in (("f", "front_sonar", nose, 0.0, 0.13, 4.0, 0.004), ("r", "rear_sonar", -0.08, math.pi, 0.13, 4.0, 0.004),
                                                              ("z", "tof", nose, 0.0, 0.20, 1.2, 0.006)):
            if fault in self.faults:
                continue                                           # a dead sensor keeps its last value, which then only gets older
            hit = self._cast(self.x + along * c, self.y + along * s, self.yaw + facing + np.linspace(-half, half, 7), limit)
            self._sonar[key] = (-1 if hit is None else max(20, round(1000 * (hit + self._rng.normal(0, noise)))), self._t)

    def _pico(self, out: list[bytes]) -> None:
        if self._t >= self._sonar_due:
            self._sonar_due += 0.07
            self._measure()
        if self._t >= self._next_frame:
            self._next_frame += 0.02
            out.append(proto.encode(self._sensor_frame()))
        if self._t >= self._next_health:
            self._next_health += 0.5
            dead = {"imu": "imu", "mag": "magnetometer", "tof": "tof", "sonar_front": "front_sonar", "sonar_rear": "rear_sonar"}
            out.append(proto.encode({"k": "h", "v": proto.VERSION, "up": int(self._t - self._start), "hw": self.pinmap,
                                     "dev": {n: "simulated fault" if f in self.faults else "ok" for n, f in dead.items()}, "err": {}, "rst": 1, "i2c0": [8, 9],
                                     "host": None if self._host_at is None else int(1000 * (self._t - self._host_at))}))
        if self.gnss_origin and self._t >= self._next_gnss:
            self._next_gnss += 0.2
            out.append(proto.encode({"k": "n", "s": self._gga()}))

    def _sensor_frame(self) -> dict[str, Any]:
        g = self._rng.normal
        frame: dict[str, Any] = {"k": "s", "q": self._seq, "m": round(1000 * (self._t - self._start)), "a": None, "g": None, "e": self._ticks, "p": None, "pa": None}
        self._seq += 1
        if "imu" not in self.faults:
            frame["a"] = [round(1000 * n) for n in (g(0, 0.15), self.v * self.yaw_rate + g(0, 0.15), 9.81 + g(0, 0.15))]
            frame["g"] = [round(1e4 * n) for n in (g(0, 0.01), g(0, 0.01), self.yaw_rate + self.gyro_bias + g(0, 0.01))]
        if self._tick_times:
            frame["pa"] = min(5_000_000, round(1e6 * (self._t - self._tick_times[-1])))
            if len(self._tick_times) == 2:
                frame["p"] = round(1e6 * (self._tick_times[1] - self._tick_times[0]))
        for key, (value, at) in self._sonar.items():
            if value is not None:
                frame[key], frame[key + "a"] = value, round(1000 * (self._t - at))
        if "magnetometer" not in self.faults and "imu" not in self.faults:
            near = min((math.hypot(self.x - mx, self.y - my) for mx, my in self.magnets), default=9.0)
            frame["b"], frame["ba"] = [round(g(0, 98)), round(g(0, 98)), round(4000 * math.exp(-(near / 0.04) ** 2) + g(0, 98))], 10
        return frame

    def _gga(self) -> str:
        assert self.gnss_origin is not None
        lat0, lon0, turn = self.gnss_origin
        ex, ny = self._rng.normal(0, 0.8, 2)
        east = self.x * math.cos(turn) - self.y * math.sin(turn) + ex
        north = self.x * math.sin(turn) + self.y * math.cos(turn) + ny
        lat, lon = lat0 + north / 111_194.9, lon0 + east / (111_319.5 * math.cos(math.radians(lat0)))
        dm = lambda v, w: f"{int(abs(v)):0{w}d}{(abs(v) % 1) * 60:07.4f}"                       # noqa: E731
        body = f"GNGGA,120000.00,{dm(lat, 2)},{'N' if lat >= 0 else 'S'},{dm(lon, 3)},{'E' if lon >= 0 else 'W'},1,12,0.9,2.0,M,45.0,M,,"
        check = 0
        for ch in body:
            check ^= ord(ch)
        return f"{body}*{check:02X}"


__all__ = ["SimulatedCar", "Plant", "demo_room", "box", "Segment"]
