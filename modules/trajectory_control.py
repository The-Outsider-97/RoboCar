"""Path tracking for an Ackermann vehicle: where to steer and how fast, from a pose and a route. Geometry only.

The steering point is interpolated on the route at the look-ahead distance, so a route may be sparse. The speed is limited before a bend by the
lateral acceleration it would cause, and towards the goal by the distance left.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..utils.rc_helpers import clamp, require_finite_float
from .world_model import PoseState, WaypointState


@dataclass(frozen=True, slots=True)
class TrackingCommand:
    steering: float                 # -1..1, positive to the left
    speed_mps: float                # wanted by the route, before the safety limit
    progress_m: float               # distance along the route
    remaining_m: float
    cross_track_error_m: float
    heading_error_rad: float
    turn_in_m: float | None         # distance to the next real bend, for the lights
    goal_reached: bool


def wrap_angle_rad(angle: float) -> float:
    value = require_finite_float(angle, "angle")
    return math.atan2(math.sin(value), math.cos(value))


class RouteTracker:
    """Pure pursuit on one route. Create one per route: progress only moves forward, so a route that crosses itself is followed in order."""

    BEND_RAD = math.radians(25)

    def __init__(self, route: Sequence[WaypointState], config: Mapping[str, Mapping[str, Any]], *, max_speed_mps: float) -> None:
        points = [route[0]] + [b for a, b in zip(route, route[1:]) if math.hypot(b.x_m - a.x_m, b.y_m - a.y_m) > 1e-6]
        if len(points) < 2:
            raise ValueError("a route needs two different points")
        self.points = points
        self._c, self._v = config["control"], config["vehicle"]
        self.max_speed_mps = require_finite_float(max_speed_mps, "max_speed_mps", minimum=0.0)
        self._at = [0.0]
        for a, b in zip(points, points[1:]):
            self._at.append(self._at[-1] + math.hypot(b.x_m - a.x_m, b.y_m - a.y_m))
        self.length_m = self._at[-1]
        self.progress_m = 0.0
        self._bends = self._find_bends()

    def _find_bends(self) -> list[tuple[float, float, float]]:
        """(distance along the route, curvature, turn angle) for every vertex that turns, from the turn within half a look-ahead either side."""
        out, reach = [], max(0.15, self._c["lookahead_m"] / 2)
        for i in range(1, len(self.points) - 1):
            here = self._at[i]
            before, after = self.point_at(here - reach), self.point_at(here + reach)
            v = self.points[i]
            turn = abs(wrap_angle_rad(math.atan2(after[1] - v.y_m, after[0] - v.x_m) - math.atan2(v.y_m - before[1], v.x_m - before[0])))
            if turn > 1e-3:
                out.append((here, turn / (2 * reach), turn))
        return out

    def point_at(self, distance: float) -> tuple[float, float]:
        distance = clamp(distance, 0.0, self.length_m)
        i = next((k for k in range(1, len(self._at)) if self._at[k] >= distance), len(self._at) - 1)
        a, b, span = self.points[i - 1], self.points[i], self._at[i] - self._at[i - 1]
        f = (distance - self._at[i - 1]) / span
        return a.x_m + f * (b.x_m - a.x_m), a.y_m + f * (b.y_m - a.y_m)

    def _advance(self, x: float, y: float) -> float:
        """Project onto the route a little ahead of the last progress. Returns the distance to the route."""
        best, best_at = math.inf, self.progress_m
        for i in range(1, len(self._at)):
            if self._at[i] < self.progress_m - 1e-9 or self._at[i - 1] > self.progress_m + 1.0:
                continue
            a, b = self.points[i - 1], self.points[i]
            dx, dy, span = b.x_m - a.x_m, b.y_m - a.y_m, self._at[i] - self._at[i - 1]
            f = clamp(((x - a.x_m) * dx + (y - a.y_m) * dy) / (span * span), 0.0, 1.0)
            off = math.hypot(x - a.x_m - f * dx, y - a.y_m - f * dy)
            if off < best - 1e-9:
                best, best_at = off, self._at[i - 1] + f * span
        self.progress_m = max(self.progress_m, best_at)
        return best

    def command(self, pose: PoseState) -> TrackingCommand:
        c, speed = self._c, abs(pose.speed_mps)
        off = self._advance(pose.x_m, pose.y_m)
        goal = self.points[-1]
        to_goal = math.hypot(goal.x_m - pose.x_m, goal.y_m - pose.y_m)
        remaining = self.length_m - self.progress_m
        reached = to_goal <= c["goal_tolerance_m"] or remaining <= 1e-3
        ahead = c["lookahead_m"] + c["lookahead_time_s"] * speed
        tx, ty = self.point_at(self.progress_m + ahead)
        if remaining < ahead:                                       # look past the end along the last leg, so steering stays calm near the goal
            last = self.points[-2]
            span = self._at[-1] - self._at[-2]
            extra = (ahead - remaining) / span
            tx, ty = goal.x_m + extra * (goal.x_m - last.x_m), goal.y_m + extra * (goal.y_m - last.y_m)
        distance = max(math.hypot(tx - pose.x_m, ty - pose.y_m), 1e-6)
        error = wrap_angle_rad(math.atan2(ty - pose.y_m, tx - pose.x_m) - pose.yaw_rad)
        angle = math.atan(2.0 * self._v["wheelbase_m"] * math.sin(error) / distance)
        wanted = self.max_speed_mps
        lateral = c["max_lateral_accel_mps2"]
        turn_in = None
        for at, curvature, turn in self._bends:
            if at < self.progress_m - 0.05:
                continue
            allowed = math.sqrt(lateral / curvature)
            wanted = min(wanted, math.sqrt(allowed ** 2 + 2 * 0.5 * max(0.0, at - self.progress_m - 0.1)))
            if turn_in is None and turn >= self.BEND_RAD:
                turn_in = max(0.0, at - self.progress_m)
        wanted = min(wanted, max(0.08, math.sqrt(2 * 0.3 * max(0.0, to_goal - c["goal_tolerance_m"] / 2))))
        target = self.points[min(range(len(self._at)), key=lambda k: abs(self._at[k] - self.progress_m))].target_speed_mps
        if target:                                                  # 0 at the last waypoint means "stop there", which the approach already does
            wanted = min(wanted, target)
        return TrackingCommand(0.0 if reached else clamp(angle / self._v["max_steer_rad"], -1.0, 1.0), 0.0 if reached else wanted, self.progress_m,
                               remaining, off, error, turn_in, reached)


__all__ = ["TrackingCommand", "RouteTracker", "wrap_angle_rad"]
