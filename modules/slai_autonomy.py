"""One leg of a mission through SLAI's AutonomousControlLoop: reason -> plan -> authorize -> execute -> evaluate.

The loop decides about a leg as a whole and repeats it with a new route when the way was blocked. It never steers. Every stage may end the leg;
only the local safety rules in the vehicle process may stop the car, and they do so without waiting for any stage.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping

from src.agents.autonomous_control_loop import AutonomousControlLoop, AutonomousLoopConfig
from src.agents.planning.planning_types import Task, TaskType

from .mapping import speed_steps
from .slai_gateway import perform_once
from .trajectory_control import wrap_angle_rad

_PLANNING_RESERVE_S = 120.0            # SLAI Planning keeps this much time before a deadline


class LegStages:
    def __init__(self, car: Any) -> None:
        self.car = car
        self.attempts, self.last_status = 0, ""

    def observation(self, _: Mapping[str, Any]) -> Mapping[str, Any]:
        return self.car.world_model.snapshot().to_dict()

    def reason(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.attempts += 1
        view = self.car.judgement.assess(self.car.vehicle.request("health"), self.car.latest(), tolerance_m=self.car.config["localization"]["pose_tolerance_m"],
                                         attempts=self.attempts, last_status=self.last_status)
        if not view["possible"]:
            return {"status": "blocked", "reason": "neither front sensor measures", **view}
        return {"status": "success", **view}

    def _routes(self, goal: Mapping[str, Any], view: Mapping[str, Any], speed: float) -> tuple[list[dict[str, Any]], str]:
        """Candidate routes on the map as it is now, and the Spatial agent's word for the last search."""
        car, pose = self.car, self.car.latest()["pose"]
        # Widest first: the sensors see a narrow strip, so an obstacle is probably wider than the part on the map. Rehearsal picks the first drivable one.
        found = [car.map.plan((pose["x"], pose["y"]), (goal["x"], goal["y"]), inflation_m=car.map.inflation + extra)
                 for extra in dict.fromkeys((view["extra_clearance_m"], view["extra_clearance_m"] / 2, 0.0))]
        ways = [f for f in found if f["status"] == "found"]
        if not ways or abs(wrap_angle_rad(math.atan2(ways[0]["route"][1][1] - pose["y"], ways[0]["route"][1][0] - pose["x"]) - pose["yaw"])) > 0.8:
            ways += car.map.plan_turning(pose, (goal["x"], goal["y"]))
        return [{"waypoints": speed_steps(f["route"], speed, 0.4 * speed) if goal.get("speed_steps") else [list(p) for p in f["route"]],
                 "length_m": f["length_m"]} for f in ways[:6]], found[-1]["status"]

    def plan(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Routes from the Spatial agent, a time slot from the Planning agent."""
        car, view = self.car, payload["reason"]
        speed = car.config["safety"]["max_speed_mps"] * view["speed_factor"]
        routes, word = self._routes(payload["goal"], view, speed)
        if not routes:
            return {"status": "failed", "reason": f"no route: {word}"}
        reserved = car.config["mission"]["max_segment_s"]
        task = Task(name="drive_route", task_type=TaskType.PRIMITIVE, description=f"drive {routes[0]['length_m']:.1f} m", duration=reserved,
                    deadline=time.time() + reserved + 2 * _PLANNING_RESERVE_S, preconditions=[lambda _state: True])
        slot = car.agent("planning").generate_plan(task)
        if not slot:
            return {"status": "failed", "reason": "the Planning agent refused the drive"}
        return {"status": "success", "routes": routes, "max_speed_mps": speed, "plan": [t.name for t in slot]}

    def _rehearse(self, routes: list[dict[str, Any]], speed: float) -> tuple[dict[str, Any], dict[str, Any]]:
        car, walls = self.car, self.car.map.obstacles()
        for route in routes:
            trial = car.rehearsal.run(route["waypoints"], car.latest()["pose"], walls, max_speed_mps=speed, cell_m=car.map.resolution)
            if trial["success"] >= car.config["mission"]["min_confidence"]:
                break
        return route, trial

    def authorize(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Rehearse the route, ask the Safety agent, and only then create the authorization the Execution agent needs."""
        plan, car = payload["plan"], self.car
        refused = car.vehicle.request("health")["refusal"]
        if refused:
            return {"status": "blocked", "approved": False, "decision": "blocked", "reason": refused}
        least, speed = car.config["mission"]["min_confidence"], plan["max_speed_mps"]
        route, trial = self._rehearse(plan["routes"], speed)
        if trial["success"] < least:                                # the map goes on learning after planning: search once more on what it knows now
            newer, _ = self._routes(payload["goal"], payload["reason"], speed)
            if newer:
                route, trial = self._rehearse(newer, speed)
        if trial["success"] < least:
            return {"status": "review_required", "approved": False, "decision": "review_required", "confidence": trial["success"], "rehearsal": trial,
                    "reason": f"only {trial['success']:.0%} of the rehearsals reached the goal, {least:.0%} are required"}
        action = {"name": "drive_route", "length_m": round(route["length_m"], 2), "max_speed_mps": round(plan["max_speed_mps"], 3), "goal": [round(payload["goal"][k], 3) for k in ("x", "y")],
                  "rehearsal_success": round(trial["success"], 3), "smallest_rehearsed_clearance_m": round(trial["min_clearance_m"], 3)}
        verdict = car.agent("safety").validate_action(action, {"system": "RoboCar", "run_id": payload.get("run_id"), "cycle": payload.get("cycle")})
        if verdict.get("approved") is not True:
            return {"status": "blocked", "approved": False, "decision": "blocked", "reason": "refused by the Safety agent", "safety": verdict.get("decision"), "rehearsal": trial}
        route_id = car.adapter.authorize(route["waypoints"], max_speed_mps=plan["max_speed_mps"], timeout_s=car.config["mission"]["max_segment_s"])
        return {"status": "approved", "approved": True, "decision": "approved", "confidence": trial["success"], "rehearsal": trial, "route_id": route_id,
                "validation_id": verdict.get("validation_id")}

    def execute(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        car, budget = self.car, self.car.config["mission"]["max_segment_s"]
        car.adapter.outcome = None
        name = f"{payload['run_id']}-{payload['cycle']}".replace(":", "-")                     # the task scheduler accepts no colon
        task = {"id": name, "name": f"robocar {name}", "goal_type": "robot_control",
                "timeout": budget + 5, "deadline": time.time() + budget + 60, "action_sequence": [{"name": "drive_route", "route_id": payload["authorize"]["route_id"]}]}
        result = perform_once(car.agent("execution"), task, car.mission_context)
        drive = car.adapter.outcome
        if drive is None:
            return {"status": "failed", "reason": result.get("reason", "the Execution agent did not start the drive"), "execution": result}
        self.last_status = drive["status"]
        if drive["status"] in ("stopped", "failed", "refused"):
            return {"status": "failed", "reason": drive["reason"], "drive": drive}
        return {"status": "success", "drive": drive}

    def evaluate(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Did the leg do what it should? Arrival and distance kept are measured. A blocked way is not a failure: the next cycle plans around it."""
        drive, car = payload["execute"]["drive"], self.car
        pose, goal = car.latest()["pose"], payload["goal"]
        off = ((pose["x"] - goal["x"]) ** 2 + (pose["y"] - goal["y"]) ** 2) ** 0.5
        arrived = drive["status"] == "reached" and off <= 2 * car.config["control"]["goal_tolerance_m"]
        car.observe("leg", {"arrived": arrived, "status": drive["status"], "goal_error_m": round(off, 3)},
                    durations={name: m["latency_ms"] for name, m in payload["stage_metrics"].items()})
        return {"status": "completed" if arrived else "incomplete", "completed": arrived, "goal_error_m": off, "drive": drive, "kpis": car.kpis.snapshot().to_dict()}


def build_leg_loop(car: Any) -> tuple[AutonomousControlLoop, LegStages]:
    stages, m = LegStages(car), car.config["mission"]
    config = AutonomousLoopConfig(max_cycles=1 + m["max_replans"], max_cycle_seconds=45.0, max_run_seconds=45.0 * (1 + m["max_replans"]),
                                  min_action_confidence=m["min_confidence"], require_explicit_execution_task=False)
    loop = AutonomousControlLoop({n: getattr(stages, n) for n in ("reason", "plan", "authorize", "execute", "evaluate")}, shared_memory=car.shared_memory,
                                 handler=car.stage_failed, observation_provider=stages.observation, config=config)
    return loop, stages


__all__ = ["LegStages", "build_leg_loop"]
