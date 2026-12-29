"""The deterministic safety rules directly in front of the actuators. No SLAI agent, no learned value and no network is involved.

Rules use only measured configuration values. A missing range measurement is not a clear path: with both front sensors silent the car does
not drive forward at all.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from ..main_sensor import SensorReading


@dataclass(frozen=True, slots=True)
class Ranges:
    """What is known about the space in front and behind at this moment."""

    front_m: Optional[float]           # smallest fresh reading; inf when measured and clear; None when not measured
    rear_m: Optional[float]
    front_sensors: int                 # how many of the two front sensors delivered a fresh measurement


class LocalSafety:
    def __init__(self, config: Mapping[str, Mapping[str, Any]]) -> None:
        self._s = config["safety"]
        self.advised_cap_mps: Optional[float] = None               # lowered by SLAI's forecasts; can only lower the limit

    def ranges(self, reading: Optional[SensorReading], now: float) -> Ranges:
        if reading is None:
            return Ranges(None, None, 0)
        waited = max(0.0, now - reading.t)

        def fresh(value: Optional[float], age: Optional[float]) -> Optional[float]:
            return value if value is not None and age is not None and age + waited <= self._s["range_max_age_s"] else None

        front = [d for d in (fresh(reading.front_m, reading.front_age_s), fresh(reading.tof_m, reading.tof_age_s)) if d is not None]
        return Ranges(min(front) if front else None, fresh(reading.rear_m, reading.rear_age_s), len(front))

    def stopping_speed(self, distance_m: float) -> float:
        """The highest speed from which the car still stands ``stop_margin_m`` before an obstacle at this distance:
        v*t + v^2/(2a) = distance - margin, solved for v."""
        free = distance_m - self._s["stop_margin_m"]
        if free <= 0:
            return 0.0
        if math.isinf(free):
            return math.inf
        a, t = self._s["max_deceleration_mps2"], self._s["reaction_time_s"]
        return -a * t + math.sqrt((a * t) ** 2 + 2 * a * free)

    def speed_limit(self, ranges: Ranges) -> tuple[float, str]:
        """(limit in m/s for driving forward, the rule that sets it). Needs the calibrated values."""
        limits = [(self._s["max_speed_mps"], "configured maximum")]
        if self.advised_cap_mps is not None:
            limits.append((self.advised_cap_mps, "SLAI advisory"))
        if ranges.front_m is None:
            return 0.0, "no front range measurement"
        if ranges.front_sensors < 2:
            limits.append((self._s["single_front_sensor_speed_mps"], "one front sensor missing"))
        limits.append((self.stopping_speed(ranges.front_m), "obstacle ahead"))
        return min(limits, key=lambda item: item[0])

    def manual_refusal(self, throttle: float, duration_s: float, ranges: Ranges) -> Optional[str]:
        """Why a single bounded throttle pulse is not allowed, or None. Works before calibration, so its limits are fixed and low."""
        s = self._s
        if not math.isfinite(duration_s) or not 0 < duration_s <= s["manual_max_duration_s"]:
            return f"the duration must be above 0 and at most {s['manual_max_duration_s']} s"
        if abs(throttle) > s["manual_max_throttle"]:
            return f"the throttle is above the bench limit of {s['manual_max_throttle']}"
        margin = s["stop_margin_m"] if s["stop_margin_m"] is not None else 0.30
        if throttle > 0 and ranges.front_m is not None and ranges.front_m <= margin:
            return f"obstacle {ranges.front_m:.2f} m ahead"
        if throttle < 0 and ranges.rear_m is not None and ranges.rear_m <= margin:
            return f"obstacle {ranges.rear_m:.2f} m behind"
        return None


__all__ = ["LocalSafety", "Ranges"]
