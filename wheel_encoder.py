"""Wheel speed and distance from Hall ticks.

The Pico timestamps the last tick, so speed is distance between two ticks divided by the time between those same two ticks. Counting ticks per
frame instead would jump between 0 and 0.5 m/s at walking speed, because at 50 frames a second most frames contain no tick at all.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping, Optional

MAX_PLAUSIBLE_MPS = 6.0


class WheelEncoder:
    WINDOW_S, STANDSTILL_S = 0.15, 0.6

    def __init__(self, config: Mapping[str, Mapping[str, Any]]) -> None:
        v = config["vehicle"]
        self.metres_per_tick = math.pi * v["wheel_diameter_m"] / (v["ticks_per_rev"] * v["gear_ratio"])
        self._ticks: Optional[int] = None
        self._seen: deque[tuple[float, int]] = deque()            # (Pico time of a tick, count at that tick)
        self.speed_mps = 0.0
        self.resets = self.rejected = 0

    def update(self, ticks: Optional[int], tick_age_s: Optional[float], pico_s: float) -> Optional[float]:
        """Unsigned distance since the previous frame in metres, or None when this frame has no usable count. Updates ``speed_mps``."""
        if ticks is None:
            return None
        previous, self._ticks = self._ticks, ticks
        if previous is None or ticks < previous:                  # first frame, or the Pico restarted: a new baseline, not a distance
            self.resets += previous is not None
            self._seen.clear()
            if tick_age_s is not None and tick_age_s < self.STANDSTILL_S:
                self._seen.append((pico_s - tick_age_s, ticks))
            self.speed_mps = 0.0
            return 0.0
        if tick_age_s is None:
            self.speed_mps = 0.0
            return 0.0
        if ticks > previous:
            self._seen.append((pico_s - tick_age_s, ticks))
        while len(self._seen) > 2 and self._seen[-1][0] - self._seen[1][0] >= self.WINDOW_S:
            self._seen.popleft()
        if tick_age_s >= self.STANDSTILL_S:
            self._seen.clear()
            self.speed_mps = 0.0
        elif len(self._seen) >= 2:
            (t0, n0), (t1, n1) = self._seen[0], self._seen[-1]
            speed = (n1 - n0) * self.metres_per_tick / (t1 - t0) if t1 > t0 else math.inf
            speed = min(speed, self.metres_per_tick / tick_age_s if tick_age_s > 0 else math.inf)     # no tick for a while: it must be slower
            if speed > MAX_PLAUSIBLE_MPS:
                self.rejected += 1
                self._seen.clear()
            else:
                self.speed_mps = speed
        return (ticks - previous) * self.metres_per_tick

    @property
    def last_tick(self) -> Optional[tuple[float, int]]:
        """(Pico time, count) of the newest tick while rolling: exact positions, for identification afterwards."""
        return self._seen[-1] if self._seen else None

    def health(self) -> dict[str, Any]:
        return {"speed_mps": round(self.speed_mps, 3), "ticks": self._ticks, "metres_per_tick": round(self.metres_per_tick, 5),
                "count_resets": self.resets, "rejected_speeds": self.rejected}


__all__ = ["WheelEncoder"]
