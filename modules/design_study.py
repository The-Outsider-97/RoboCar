"""Compare chassis geometries before cutting one (work packages P0 and P1 of the morphology report).

Every candidate drives the same course with RoboCar's own controller in the simulated car, so geometry and control are judged together.
Two rounds share one budget: all candidates once, the better half again with new disturbances. What cannot be computed from known data is
listed as not evaluated and never counted as passed. The result ranks geometries in a model; it is not a measurement of a vehicle.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from src.agents.optimization.modules.pareto_efficiency import ParetoEfficiency

from ..main_sensor import SensorBus
from ..motion_controller import MotionController
from .simulation import SimulatedCar, box
from .vehicle_core import VehicleCore

GENES = ("wheelbase_m", "width_m", "wheel_diameter_m")
SPREAD = 0.25                                                      # candidates lie within 25 % of the present vehicle
OBJECTIVES = {"course_s": "min", "cross_track_rms_m": "min", "clearance_m": "max"}
COURSE = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.55), (3.0, 0.55), (4.0, -0.2), (5.0, -0.2), (5.6, 0.4), (5.6, 1.6)]
WALLS = [*box(-1, -2, 7, 3), *box(1.9, -0.35, 2.3, 0.1), *box(3.7, 0.4, 4.1, 0.9)]
CORRIDOR_M = 0.9                                                   # the car has to turn around between walls this far apart, forwards
LATERAL_MPS2 = 1.5


def _gates(vehicle: Mapping[str, float], cg_height_m: Optional[float]) -> dict[str, dict[str, Any]]:
    radius = vehicle["wheelbase_m"] / math.tan(vehicle["max_steer_rad"])
    outer = math.hypot(radius + vehicle["width_m"] / 2, vehicle["wheelbase_m"] + vehicle["front_overhang_m"])
    gates = {"turning_radius": {"value_m": round(radius, 3), "limit_m": round(2 * CORRIDOR_M, 2), "passed": outer <= 2 * CORRIDOR_M}}
    if cg_height_m is None:
        gates["roll_over"] = {"passed": None, "missing": "height of the centre of gravity"}
    else:
        tilt = 9.81 * vehicle["width_m"] / (2 * cg_height_m)
        gates["roll_over"] = {"value_mps2": round(tilt, 2), "limit_mps2": 2 * LATERAL_MPS2, "passed": tilt >= 2 * LATERAL_MPS2}
    gates["motor_esc_battery"] = {"passed": None, "missing": "mass, motor constants, ESC and battery limits, measured drive friction"}
    return gates


def _drive(config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    now = [100.0]
    car = SimulatedCar(config, walls=WALLS, seed=seed, clock=lambda: now[0])
    rng = np.random.default_rng(1000 + seed)
    car.plant.steering_offset, car.plant.top_speed_mps = float(rng.normal(0, 0.04)), float(rng.normal(2.5, 0.2))
    bus = SensorBus(lambda: car, full_duplex=True, clock=lambda: now[0])
    bus.open()
    core = VehicleCore(copy.deepcopy(dict(config)), bus, MotionController(config, car, throttle_channel=0, steering_channel=1), clock=lambda: now[0])
    period, started = 1.0 / config["control"]["rate_hz"], False
    for tick in range(round(45 / period)):
        now[0] += period
        core.tick()
        if tick == round(1.5 / period):
            started = core.drive_route(COURSE)["accepted"]
        if started and core.segment is None:
            break
    end = core.last_segment or {"status": "not started", "duration_s": math.inf, "cross_track_rms_m": math.inf}
    return {"seed": seed, "status": end["status"], "course_s": end["duration_s"], "cross_track_rms_m": end["cross_track_rms_m"], "clearance_m": float(car.min_clearance), "contacts": car.contacts}


def _candidates(vehicle: Mapping[str, float], count: int, seed: int) -> list[dict[str, float]]:
    """The present vehicle and a Latin hypercube around it."""
    rng = np.random.default_rng(seed)
    cells = np.stack([(rng.permutation(count - 1) + rng.random(count - 1)) / (count - 1) for _ in GENES], axis=1)
    return [{g: vehicle[g] for g in GENES}] + [{g: round(vehicle[g] * (1 - SPREAD + 2 * SPREAD * u), 4) for g, u in zip(GENES, row)} for row in cells]


def study(config: Mapping[str, Mapping[str, Any]], *, count: int = 24, repeats: int = 4, seed: int = 0, cg_height_m: Optional[float] = None) -> dict[str, Any]:
    rows = []
    for genes in _candidates(config["vehicle"], count, seed):
        vehicle = {**config["vehicle"], **genes}
        gates = _gates(vehicle, cg_height_m)
        rows.append({"id": hashlib.sha256(json.dumps(genes, sort_keys=True).encode()).hexdigest()[:10], "genes": genes, "gates": gates, "runs": [],
                     "feasible": all(g["passed"] is not False for g in gates.values()), "present_vehicle": not rows, "config": {**config, "vehicle": vehicle}})
    alive = [r for r in rows if r["feasible"]]
    for row in alive:
        row["runs"].append(_drive(row["config"], 0))
    alive.sort(key=lambda r: (r["runs"][0]["status"] != "reached", r["runs"][0]["contacts"], r["runs"][0]["course_s"] * (1 + 5 * r["runs"][0]["cross_track_rms_m"])))
    kept = alive[: max(1, len(alive) // 2)] + [r for r in alive[max(1, len(alive) // 2):] if r["present_vehicle"]]
    for row in kept:
        row["runs"] += [_drive(row["config"], s) for s in range(1, repeats)]
        good = [r for r in row["runs"] if r["status"] == "reached" and not r["contacts"]]
        row["reliability"] = len(good) / len(row["runs"])
        if good:
            row["mean"] = {o: float(np.mean([r[o] for r in good])) for o in OBJECTIVES}
            row["std"] = {o: float(np.std([r[o] for r in good])) for o in OBJECTIVES}
    judged = [{"values": r["genes"], "objectives": r["mean"], "feasible": r["reliability"] == 1.0, "violation": 1.0 - r["reliability"], "candidate_id": r["id"]}
              for r in kept if "mean" in r]
    front = {c.candidate_id for c in ParetoEfficiency().analyze(judged, OBJECTIVES).front if c.feasible} if judged else set()
    for row in rows:
        row["pareto"] = row["id"] in front
        del row["config"]
    digest = hashlib.sha256(json.dumps({k: v for k, v in config.items()}, sort_keys=True).encode()).hexdigest()[:12]
    return {"kind": "model comparison, not a vehicle measurement", "config_sha256": digest, "seed": seed, "drives": sum(len(r["runs"]) for r in rows), "course": COURSE,
            "objectives": OBJECTIVES, "not_evaluated": sorted({n for r in rows for n, g in r["gates"].items() if g["passed"] is None}), "candidates": rows}


def summary(result: Mapping[str, Any]) -> str:
    lines = [f"{'id':<11}{'wheelbase':>10}{'width':>8}{'wheel':>8}{'time s':>9}{'off mm':>8}{'gap mm':>8}{'good':>6}"]
    shown = [r for r in result["candidates"] if r["pareto"] or r["present_vehicle"]]
    for r in sorted(shown, key=lambda r: r.get("mean", {}).get("course_s", math.inf)):
        m = r.get("mean")
        lines.append(f"{r['id']:<11}{r['genes']['wheelbase_m']:>10.3f}{r['genes']['width_m']:>8.3f}{r['genes']['wheel_diameter_m']:>8.3f}"
                     + (f"{m['course_s']:>9.2f}{1000 * m['cross_track_rms_m']:>8.0f}{1000 * m['clearance_m']:>8.0f}{r['reliability']:>6.0%}" if m else "   did not finish")
                     + ("  <- present vehicle" if r["present_vehicle"] else "") + ("" if r["pareto"] else "  (dominated)"))
    present = next(r for r in shown if r["present_vehicle"])
    lines.append("No candidate is better than the present geometry in every objective: this study gives no reason to change it." if present["pareto"] else
                 "Some candidates are better than the present geometry in every objective of this model.")
    return "\n".join([*lines, f"{result['drives']} simulated drives. Not evaluated: {', '.join(result['not_evaluated'])}."])


def write(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")


__all__ = ["study", "summary", "write", "GENES", "OBJECTIVES"]
