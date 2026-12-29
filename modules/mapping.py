"""The local map and routes on it, both through SLAI's Spatial agent.

The occupancy grid is Spatial's ``OccupancyGrid2D``; the path search is Spatial's ``path_plan``. RoboCar adds what is specific to this car: how a
sonar or time-of-flight cone turns into cells, and making a grid path drivable for a car that cannot turn on the spot.
"""
from __future__ import annotations

import math
import threading
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.agents.spatial.world.occupancy import OccupancyGrid2D

MAP_ID, FRAME = "robocar_local", "robocar_odom"
Point = tuple[float, float]


class LocalMap:
    """Occupancy around the starting point. Unknown cells are allowed in routes, because this car can only see what is in front of it; the
    control loop's own distance limit protects the unknown part."""

    HIT, MISS, RAYS, CONE = 0.72, 0.35, 5, 0.13

    def __init__(self, config: Mapping[str, Mapping[str, Any]], spatial: Any = None) -> None:
        m, v = config["mapping"], config["vehicle"]
        self.resolution, self.inflation = m["resolution_m"], m["inflation_m"]
        self._nose = v["wheelbase_m"] + v["front_overhang_m"]
        self._half_width = v["width_m"] / 2
        self._radius = 1.2 * v["wheelbase_m"] / math.tan(v["max_steer_rad"])     # turning circle with some steering left for corrections
        cells = int(math.ceil(m["size_m"] / self.resolution))
        self.half = cells * self.resolution / 2
        self.grid = OccupancyGrid2D(cells, cells, resolution=self.resolution, origin=(-self.half, -self.half))
        self._cells = cells
        self._lock = threading.RLock()
        self._spatial: Any = None
        self._last: Optional[tuple[float, ...]] = None
        if spatial is not None:
            self.attach(spatial)

    def attach(self, spatial: Any) -> None:
        self._spatial = spatial
        self._call({"operation": "register_map", "map_id": MAP_ID, "representation": self.grid, "frame_id": FRAME})

    def _call(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        answer = self._spatial.perform_task(dict(payload))
        if answer.get("status") != "ok":
            raise RuntimeError(f"Spatial agent: {answer.get('status')}")
        return answer["result"]

    def _touch(self, x: float, y: float, probability: float) -> None:
        i, j = int((x + self.half) / self.resolution), int((y + self.half) / self.resolution)
        if 0 <= i < self._cells and 0 <= j < self._cells and x >= -self.half and y >= -self.half:
            now = self.grid.probability(i, j)
            if now is None or 0.05 < now < 0.95 or (now >= 0.95) != (probability > 0.5):         # bounded evidence: the world may change
                self.grid.update_probability(i, j, probability)

    def observe(self, pose: Mapping[str, float], front: Any, rear: Any) -> None:
        """One pair of range readings: metres, "clear" or None. A standing car with unchanged readings adds no new evidence."""
        key = tuple(round(v, 2) if isinstance(v, float) else v for v in (pose["x"], pose["y"], pose["yaw"], front, rear))
        if key == self._last:
            return
        self._last = key                                            # type: ignore[assignment]
        with self._lock:
            for distance, along, facing in ((front, self._nose, 0.0), (rear, -0.08, math.pi)):
                if distance is None:
                    continue
                reach = min(1.5, 1.5 if distance == "clear" else float(distance))     # beyond 1.5 m the cone is too wide to call the cells free
                hit = distance != "clear" and float(distance) <= 1.5
                x0, y0 = pose["x"] + along * math.cos(pose["yaw"]), pose["y"] + along * math.sin(pose["yaw"])
                for angle in np.linspace(-self.CONE, self.CONE, self.RAYS):
                    c, s = math.cos(pose["yaw"] + facing + angle), math.sin(pose["yaw"] + facing + angle)
                    for d in np.arange(0.0, max(0.0, reach - self.resolution), self.resolution):
                        self._touch(x0 + d * c, y0 + d * s, self.MISS)
                    if hit:
                        self._touch(x0 + reach * c, y0 + reach * s, self.HIT)

    # ----------------------------------------------------------------------------------------------------------------------- routes
    def obstacles(self) -> np.ndarray:
        """Centres of the occupied cells, one row per cell."""
        with self._lock:
            cells = np.asarray(self.grid.occupied_cells(), dtype=float).reshape(-1, 2)
        return (cells + 0.5) * self.resolution - self.half

    def blocked_ahead(self, route: Sequence[Point], progress_m: float, *, within_m: float = 1.4) -> bool:
        """Is a known obstacle closer than half the car's width to the next stretch of the route? The control loop would stop in front of it
        anyway; knowing it earlier leaves room for a new route."""
        walls, at = self.obstacles(), 0.0
        for a, b in zip(route, route[1:]):
            length = math.dist(a, b)
            lo, hi = max(progress_m - at, 0.0), min(progress_m + within_m - at, length)
            at += length
            if length > 0 and hi > lo:
                p, q = ((a[0] + (b[0] - a[0]) * d / length, a[1] + (b[1] - a[1]) * d / length) for d in (lo, hi))
                if gap(p, q, walls) < self._half_width:
                    return True
        return False

    def plan(self, start: Point, goal: Point, *, inflation_m: Optional[float] = None) -> dict[str, Any]:
        """Spatial's cheapest grid path, straightened and rounded. ``status`` is Spatial's own word (found, unreachable, goal_blocked, ...)."""
        wide = self.inflation if inflation_m is None else inflation_m
        with self._lock:
            result = self._call({"operation": "path_plan", "map_id": MAP_ID, "start": list(start), "goal": list(goal), "allow_unknown": True, "allow_uncertain": True,
                                 "inflate_cells": min(32, math.ceil(wide / self.resolution)), "connectivity": 8})
        if not result["found"]:
            return {"status": result["status"], "route": []}
        if result.get("waypoints_truncated"):
            return {"status": "path_too_long_for_one_answer", "route": []}
        walls = self.obstacles()
        points = [start, *[(float(p[0]), float(p[1])) for p in result["waypoints"][1:-1]], goal]
        route = round_corners(straighten(points, walls, wide), walls, wide * 0.9)
        return {"status": "found", "route": route, "length_m": path_length(route), "expansions": result["expansions"]}


    def plan_turning(self, pose: Mapping[str, float], goal: Point, *, inflation_m: Optional[float] = None) -> list[dict[str, Any]]:
        """Routes that begin with a turn at the car's own radius, shortest first. The grid search knows no heading, and this car cannot turn on the
        spot: when the way leads backwards, the turn has to be part of the route."""
        walls, found = self.obstacles(), []
        c, s, r = math.cos(pose["yaw"]), math.sin(pose["yaw"]), self._radius
        for side in (1, -1):
            for angle in (math.pi / 3, 2 * math.pi / 3, math.pi):
                arc = [(pose["x"] + r * math.sin(a) * c - side * r * (1 - math.cos(a)) * s, pose["y"] + r * math.sin(a) * s + side * r * (1 - math.cos(a)) * c)
                       for a in np.linspace(0, angle, 2 + round(angle / 0.35))]
                if any(gap(p, q, walls) < self._half_width for p, q in zip(arc, arc[1:])):
                    break                                           # a longer turn to this side passes the same place
                rest = self.plan(arc[-1], goal, inflation_m=inflation_m)
                if rest["status"] == "found":
                    route = [*arc, *rest["route"][1:]]
                    found.append({"status": "found", "route": route, "length_m": path_length(route)})
        return sorted(found, key=lambda f: f["length_m"])


def path_length(points: Sequence[Point]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def speed_steps(points: Sequence[Point], fast: float, slow: float, stretch_m: float = 0.6) -> list[list[float]]:
    """The same route with a wanted speed that changes every ``stretch_m``, so that a drive over it shows how the motor answers."""
    out, at = [[*points[0], fast]], 0.0
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        count = max(1, math.ceil(length / (stretch_m / 3)))
        for i in range(1, count + 1):
            here = at + length * i / count
            out.append([a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count, slow if int(here / stretch_m) % 2 else fast])
        at += length
    return out


def gap(a: Point, b: Point, walls: np.ndarray) -> float:
    """Smallest distance from the segment a-b to any obstacle cell centre."""
    if not len(walls):
        return math.inf
    p, q = np.array(a), np.array(b)
    d = q - p
    f = np.clip((walls - p) @ d / max(float(d @ d), 1e-12), 0, 1)
    return float(np.linalg.norm(walls - p - f[:, None] * d, axis=1).min())


def straighten(points: Sequence[Point], walls: np.ndarray, clearance: float) -> list[Point]:
    """Drop grid corners as long as the direct line keeps the clearance."""
    out, i = [points[0]], 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and gap(points[i], points[j], walls) < clearance:
            j -= 1
        out.append(points[j])
        i = j
    return out


def round_corners(points: Sequence[Point], walls: np.ndarray, clearance: float, radius: float = 0.5) -> list[Point]:
    """Replace each corner by a quadratic curve of about ``radius``, where the neighbouring legs are long enough and it stays clear."""
    out = [points[0]]
    for before, corner, after in zip(points, points[1:], points[2:]):
        cut = min(radius, math.dist(before, corner) / 2, math.dist(corner, after) / 2)
        if cut < 0.05:
            out.append(corner)
            continue
        a = tuple(corner[k] + (before[k] - corner[k]) * cut / math.dist(before, corner) for k in (0, 1))
        b = tuple(corner[k] + (after[k] - corner[k]) * cut / math.dist(corner, after) for k in (0, 1))
        curve = [tuple((1 - t) ** 2 * a[k] + 2 * t * (1 - t) * corner[k] + t * t * b[k] for k in (0, 1)) for t in np.linspace(0, 1, 6)]
        if all(gap(p, q, walls) >= clearance for p, q in zip(curve, curve[1:])):          # type: ignore[arg-type]
            out.extend((float(p[0]), float(p[1])) for p in curve)
        else:
            out.append(corner)
    return [*out, points[-1]]


__all__ = ["LocalMap", "path_length", "gap", "speed_steps", "straighten", "round_corners", "MAP_ID"]
