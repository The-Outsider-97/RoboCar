"""The deterministic car: one object, one tick, no thread of its own and no SLAI agent.

Order inside a tick is fixed: read the link, estimate the state, check the emergency stop and the watchdog, then decide one actuator command.
The same object runs in the vehicle process at the control rate, and in the tests under a virtual clock.
"""
from __future__ import annotations

import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

from ..main_sensor import SensorBus, VehicleLights
from ..motion_controller import MotionController, SpeedController
from ..utils.config import missing_calibration
from ..utils.rc_errors import ConfigurationError, HardwareError
from .local_safety import LocalSafety, Ranges
from .localization import Localizer
from .trajectory_control import RouteTracker
from .watchdog import VehicleWatchdog, WatchdogInputs, WatchdogThresholds
from .world_model import WaypointState

logger = get_logger("RoboCar Core")

# Parameters that may be changed while running, always through AdaptationGuard: name -> (config section, key)
TUNABLE = {"speed.kp": ("speed", "kp"), "speed.ki": ("speed", "ki"), "speed.feedforward": ("speed", "feedforward"), "control.lookahead_m": ("control", "lookahead_m")}


@dataclass
class Segment:
    """One authorized piece of driving. It ends by itself: goal reached, time over, blocked, stopped or failed."""

    kind: str                                   # "route" or "pulse"
    deadline: float
    tracker: Optional[RouteTracker] = None
    throttle: float = 0.0
    steering: float = 0.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = 0.0
    blocked_since: Optional[float] = None
    status: str = "running"
    reason: str = ""
    cross_track: list[float] = field(default_factory=list)
    speed_error: list[float] = field(default_factory=list)
    min_front_m: float = math.inf


class VehicleCore:
    def __init__(self, config: dict[str, dict[str, Any]], bus: SensorBus, motion: MotionController, *, estop: Any = None, estop_confirmed: bool = False,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.config, self.bus, self.motion, self._estop, self._clock = config, bus, motion, estop, clock
        self._estop_confirmed = estop_confirmed
        self.localizer = Localizer(config)
        self.safety = LocalSafety(config)
        self.speed = SpeedController(config)
        self.lights = VehicleLights(config["lighting"], clock)
        w = config["watchdog"]
        self.watchdog = VehicleWatchdog(WatchdogThresholds(w["sensor_frame_timeout_s"], w["pico_heartbeat_timeout_s"], w["control_cycle_deadline_s"]))
        self.segment: Optional[Segment] = None
        self.latched: Optional[str] = None                          # why the car may not move until a person clears it
        self.ranges = Ranges(None, None, 0)
        self.limit: tuple[float, str] = (0.0, "not started")
        self._born = clock()
        self._last_tick: Optional[float] = None
        self.ticks = self.late_ticks = 0
        self.gaps: deque[float] = deque(maxlen=3000)
        self.log: deque[tuple[float, float, float, float]] = deque(maxlen=6000)       # while on a route: (Pico time, throttle, time of the last tick, ticks)
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self._event_id = 0
        self._severity: Optional[str] = "unset"

    # ---------------------------------------------------------------------------------------------------------------------- events
    def _event(self, name: str, severity: str = "info", **data: Any) -> None:
        self._event_id += 1
        self.events.append({"id": self._event_id, "t": round(self._clock(), 3), "event": name, "severity": severity, **data})
        (logger.critical if severity == "critical" else logger.warning if severity == "warning" else logger.info)("%s %s", name, data)

    # -------------------------------------------------------------------------------------------------------------------- the tick
    def tick(self) -> None:
        now = self._clock()
        gap = None if self._last_tick is None else now - self._last_tick
        dt = 1.0 / self.config["control"]["rate_hz"] if gap is None else min(0.2, max(1e-3, gap))
        self._last_tick = now
        if gap is not None:
            self.gaps.append(gap)
            self.late_ticks += gap > self.config["watchdog"]["control_cycle_deadline_s"]
        self.ticks += 1
        readings, fixes = self.bus.pump()
        for reading in readings:
            self.localizer.on_reading(reading, throttle=self.motion.throttle, steering=self.motion.steering)
            tick = self.localizer.encoder.last_tick
            if tick is not None and self.segment is not None and self.segment.tracker is not None:
                self.log.append((reading.pico_s, self.motion.throttle, *tick))
        for fix in fixes:
            self.localizer.on_gnss(fix)
        self.ranges = self.safety.ranges(self.bus.latest, now)
        self._supervise(now, gap)
        if self.latched is None and self.segment is not None:
            try:
                self._drive(self.segment, now, dt)
            except HardwareError as exc:
                self.stop("actuator failure", detail=str(exc), latch=True)
        elif self.motion.throttle or self.motion.steering:
            self._neutral()
        self._show()

    _wanted = 0.0

    def _supervise(self, now: float, gap: Optional[float]) -> None:
        if self._estop is not None:
            try:
                pressed = self._estop.pressed()
            except Exception as exc:                                # noqa: BLE001 - a stop input that cannot be read counts as pressed
                pressed = True
                self._event("estop.unreadable", "critical", error=f"{type(exc).__name__}: {exc}")
            if pressed and self.latched != "emergency-stop switch":
                self.stop("emergency-stop switch", latch=True)
        if self.localizer.tipped_over and self.latched is None:
            self.stop("car tipped over", latch=True)
        reading, health = self.bus.latest, self.bus.last_health_at
        starting = now - self._born < self.config["watchdog"]["startup_grace_s"]
        report = self.watchdog.check(WatchdogInputs(
            now_monotonic=now, last_sensor_frame_monotonic=reading.t if reading else (now if starting else None),
            last_pico_heartbeat_monotonic=health if health is not None else (now if starting else None),
            last_control_cycle_duration_s=gap if self.segment is not None else None, actuator_fault=self.motion.fault is not None))
        if report.requires_stop and self.latched is None:
            self.stop("; ".join(e.code for e in report.events), latch=True)

    def _drive(self, s: Segment, now: float, dt: float) -> None:
        if now >= s.deadline:
            self._finish("completed" if s.kind == "pulse" else "timeout", "time is over")
            return
        if s.kind == "pulse":
            refusal = self.safety.manual_refusal(s.throttle, max(1e-3, s.deadline - now), self.ranges) if s.throttle else None
            if refusal:
                self._finish("blocked", refusal)
            else:
                self.motion.send(s.throttle, s.steering)
            return
        pose = self.localizer.pose()
        if pose is None or not self.localizer.used["wheel"]:
            self._finish("failed", "no wheel measurement, so the position is unknown")
            return
        assert s.tracker is not None
        command = s.tracker.command(pose)
        if command.goal_reached:
            self._finish("reached", "goal reached")
            return
        self.limit = self.safety.speed_limit(self.ranges)
        self._wanted = min(command.speed_mps, self.limit[0])
        self.lights.turn_distance_m = command.turn_in_m
        s.cross_track.append(command.cross_track_error_m)
        if self.ranges.front_m is not None:
            s.min_front_m = min(s.min_front_m, self.ranges.front_m)
        if self._wanted <= 0.02:                                    # an obstacle or no measurement: stand still, and give up after a while
            s.blocked_since = now if s.blocked_since is None else s.blocked_since
            self.speed.reset()
            self.motion.send(0.0, command.steering)
            if now - s.blocked_since >= self.config["safety"]["blocked_timeout_s"]:
                self._finish("blocked", self.limit[1])
            return
        s.blocked_since = None
        self.motion.send(self.speed.update(self._wanted, pose.speed_mps, dt), command.steering)
        s.speed_error.append(self.speed.reference - pose.speed_mps)

    # ---------------------------------------------------------------------------------------------------------------- stop and finish
    def _neutral(self) -> None:
        try:
            self.motion.stop()
        except HardwareError as exc:
            if self.latched is None:
                self.latched = "actuator failure"
            self._event("actuator.neutral_failed", "critical", error=str(exc))

    def _finish(self, status: str, reason: str) -> None:
        self._neutral()
        self.speed.reset()
        self._wanted = 0.0
        s, self.segment = self.segment, None
        self.lights.turn_distance_m = None
        if s is not None:
            s.status, s.reason = status, reason
            self.last_segment = self._summary(s)
            self._event("segment.finished", "info" if status in ("reached", "completed") else "warning", segment=s.id, status=status, reason=reason)
            if status == "reached":
                self.lights.park()

    last_segment: Optional[dict[str, Any]] = None

    def stop(self, reason: str, *, detail: str = "", latch: bool = False) -> None:
        """Neutral first, everything else after it."""
        self._neutral()
        if latch:
            self.latched = reason
        self._event("vehicle.stopped", "critical" if latch else "info", reason=reason, detail=detail, latched=latch)
        if self.segment is not None:
            self._finish("stopped", reason)

    def clear(self) -> dict[str, Any]:
        """Release the latch after a person asked for it. Refused while the cause is still there. Nothing starts to move."""
        problems = []
        if self._estop is not None and self._estop.pressed():
            problems.append("the emergency-stop switch is still pressed")
        now = self._clock()
        if self.bus.latest is None or now - self.bus.latest.t > self.config["watchdog"]["sensor_frame_timeout_s"]:
            problems.append("no fresh sensor frames")
        if self.localizer.tipped_over:
            problems.append("the car is not upright")
        if not problems and self.motion.fault is not None:
            self.motion.fault = None
            self._neutral()                                         # sets the fault again when the board still does not answer
        if self.motion.fault is not None:
            problems.append(self.motion.fault)
        if problems:
            return {"cleared": False, "problems": problems}
        self.latched = None
        self._event("vehicle.cleared")
        return {"cleared": True, "problems": []}

    # ------------------------------------------------------------------------------------------------------------------- driving
    def refusal(self) -> Optional[str]:
        """Why no route may be driven now, or None."""
        if self.latched:
            return f"stopped: {self.latched}"
        if self.segment is not None:
            return "already driving"
        missing = missing_calibration(self.config)
        if missing:
            return "not calibrated: " + ", ".join(missing)
        if not self.motion.simulated and self.config["safety"]["require_e_stop_input"] and (self._estop is None or not self._estop_confirmed):
            return "no confirmed emergency-stop input (pi5.e_stop in configs/hardware.yaml)"
        if self.bus.latest is None or self.localizer.pose() is None:
            return "no sensor frames yet"
        if self.localizer._up is None:
            return "the IMU has not measured gravity at rest yet"
        return None

    def drive_route(self, waypoints: Sequence[Sequence[float]], *, max_speed_mps: Optional[float] = None, timeout_s: float = 40.0) -> dict[str, Any]:
        refused = self.refusal()
        if refused:
            return {"accepted": False, "reason": refused}
        points = [WaypointState(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 and p[2] is not None else None) for p in waypoints]
        limit = self.config["safety"]["max_speed_mps"]
        tracker = RouteTracker(points, self.config, max_speed_mps=min(limit, max_speed_mps) if max_speed_mps is not None else limit)
        now = self._clock()
        self.speed.reset()
        self.segment = Segment("route", now + min(float(timeout_s), self.config["mission"]["max_segment_s"]), tracker=tracker, started=now)
        self.lights.drive(True)
        self._event("segment.started", segment=self.segment.id, length_m=round(tracker.length_m, 2))
        return {"accepted": True, "segment": self.segment.id}

    def pulse(self, throttle: float, steering: float, duration_s: float) -> dict[str, Any]:
        """One bounded command for bench work and calibration. Allowed without calibration, inside the bench limits."""
        if self.latched or self.segment is not None:
            return {"accepted": False, "reason": f"stopped: {self.latched}" if self.latched else "already driving"}
        if throttle < 0 and not self.config["motion"]["reverse_enabled"]:
            return {"accepted": False, "reason": "motion.reverse_enabled is false"}
        refused = self.safety.manual_refusal(throttle, duration_s, self.ranges)
        if refused:
            return {"accepted": False, "reason": refused}
        self.motion.pulses(throttle, steering)
        now = self._clock()
        self.segment = Segment("pulse", now + duration_s, throttle=throttle, steering=max(-1.0, min(1.0, steering)), started=now)
        self.lights.drive(True)
        return {"accepted": True, "segment": self.segment.id}

    def get_parameter(self, parameter: str) -> float:
        section, key = TUNABLE[parameter]
        return float(self.config[section][key])

    def set_parameter(self, parameter: str, value: float) -> dict[str, Any]:
        """Used by AdaptationGuard's apply and rollback only. Never while driving."""
        if parameter not in TUNABLE:
            raise ConfigurationError(parameter, value, tuple(TUNABLE))
        if self.segment is not None:
            return {"applied": False, "reason": "not while driving"}
        section, key = TUNABLE[parameter]
        self.config[section][key] = float(value)
        self.speed = SpeedController(self.config)
        self._event("parameter.changed", parameter=parameter, value=float(value))
        return {"applied": True, "value": self.get_parameter(parameter)}

    # ------------------------------------------------------------------------------------------------------------------- reporting
    def _show(self) -> None:
        self.lights.observe(self.ranges.front_m, self.ranges.rear_m)
        self.bus.show(self.lights.command())
        level = "red" if self.latched else "yellow" if self.bus.latest is None or self.ranges.front_sensors < 2 else "green" if self.segment else "blue"
        if level != self._severity:
            self._severity = level
            self.motion.severity(level)

    def _summary(self, s: Segment) -> dict[str, Any]:
        n = len(s.cross_track)
        rms = lambda values: math.sqrt(sum(v * v for v in values) / len(values)) if values else None           # noqa: E731
        return {"segment": s.id, "kind": s.kind, "status": s.status, "reason": s.reason, "duration_s": round(self._clock() - s.started, 2),
                "progress_m": round(s.tracker.progress_m, 3) if s.tracker else None, "length_m": round(s.tracker.length_m, 3) if s.tracker else None,
                "cross_track_rms_m": rms(s.cross_track), "cross_track_max_m": max(s.cross_track) if n else None, "speed_error_rms_mps": rms(s.speed_error),
                "min_front_m": None if math.isinf(s.min_front_m) else round(s.min_front_m, 3), "samples": n}

    def timing(self) -> dict[str, Any]:
        if not self.gaps:
            return {}
        g = sorted(self.gaps)
        return {"ticks": self.ticks, "gap_p50_ms": round(1000 * g[len(g) // 2], 2), "gap_p99_ms": round(1000 * g[min(len(g) - 1, int(0.99 * len(g)))], 2),
                "gap_max_ms": round(1000 * g[-1], 2)}

    def snapshot(self, events_after: int = 0) -> dict[str, Any]:
        """JSON-safe state for the SLAI side. Plain numbers and words only."""
        pose, clear = self.localizer.pose(), lambda v: "clear" if v == math.inf else v                              # noqa: E731
        return {
            "t": self._clock(), "latched": self.latched, "driving": None if self.segment is None else self._summary(self.segment), "last_segment": self.last_segment,
            "pose": None if pose is None else {"x": pose.x_m, "y": pose.y_m, "yaw": pose.yaw_rad, "speed": pose.speed_mps, "yaw_rate": pose.yaw_rate_rad_s,
                                               "confidence": pose.confidence, "sigma_m": self.localizer.sigma_position_m, "t": pose.timestamp_monotonic},
            "route_offset_m": self.segment.cross_track[-1] if self.segment is not None and self.segment.cross_track else None,
            "lost_frames": self.bus.counters["lost_frames"], "late_ticks": self.late_ticks,
            "front": clear(self.ranges.front_m), "rear": clear(self.ranges.rear_m), "front_sensors": self.ranges.front_sensors,
            "throttle": self.motion.throttle, "steering": self.motion.steering, "speed_limit": None if math.isinf(self.limit[0]) else self.limit[0],
            "limited_by": self.limit[1], "lights": self.lights.command().mode.value, "events": [e for e in self.events if e["id"] > events_after]}

    def health(self) -> dict[str, Any]:
        return {"refusal": self.refusal(), "link": self.bus.health(), "motion": self.motion.status(), "localization": self.localizer.health(),
                "watchdog": self.watchdog.health(), "timing": self.timing(),
                "e_stop": "not fitted" if self._estop is None else "confirmed" if self._estop_confirmed else "read, but not confirmed on the vehicle"}

    def close(self) -> None:
        self.stop("shutdown")
        self.lights.drive(False)
        self._show()
        self.motion.close()
        self.bus.close()
        if self._estop is not None:
            self._estop.close()


__all__ = ["VehicleCore", "Segment", "TUNABLE"]
