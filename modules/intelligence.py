"""What SLAI's agents contribute around the control loop. Nothing here can move the car or widen a limit.

* :class:`Rehearsal`   Simulation agent: drives a route many times in a model with varied errors, before the car drives it once.
* :class:`Judgement`   Reasoning agent: derives how carefully to drive from the vehicle's condition and earlier attempts.
* :class:`Forecasts`   Prediction agent: when will the battery or the position error cross its limit.
* :class:`Tuning`      Control, Optimization and Evaluation agents: identify the drive from logs, tune in simulation, accept only on evidence.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from src.agents.simulation.simulation_models import CallableSimulationModel

from ..motion_controller import SpeedController
from ..wheel_encoder import WheelEncoder
from .trajectory_control import RouteTracker
from .world_model import PoseState, WaypointState


class Rehearsal:
    MODEL_ID, STEP_S = "robocar_route", 0.1

    def __init__(self, simulation: Any, config: Mapping[str, Mapping[str, Any]]) -> None:
        self._agent, self._config = simulation, config
        self._tracker: Optional[RouteTracker] = None
        self._walls = np.empty((0, 2))
        self._agent.register_model(CallableSimulationModel(self._step, model_id=self.MODEL_ID, version="1", stochastic=True), replace=True)

    def _step(self, state: Mapping[str, Any], rng: Any, dt: float) -> dict[str, Any]:
        """One 0.1 s step of the bicycle model under the same tracker the car uses. Each run draws its own errors in its first step."""
        s, v = dict(state), self._config["vehicle"]
        if s["ended"]:
            return s
        if s["steer_error"] is None:
            s["steer_error"], s["scale"] = float(rng.normal(0, 0.05)), float(rng.normal(1.0, 0.05))
            s["yaw"] += float(rng.normal(0, 0.03))
            s["x"] += float(rng.normal(0, s["sigma"]))
            s["y"] += float(rng.normal(0, s["sigma"]))
        tracker = self._tracker
        assert tracker is not None
        tracker.progress_m = s["progress"]
        command = tracker.command(PoseState(s["x"], s["y"], s["yaw"], s["v"]))
        s["progress"] = tracker.progress_m
        if command.goal_reached:
            s["ended"] = "reached"
            return s
        s["v"] += (command.speed_mps - s["v"]) * min(1.0, dt / 0.3)
        steer = max(-1.0, min(1.0, command.steering + s["steer_error"])) * v["max_steer_rad"]
        moved = s["v"] * s["scale"] * dt
        turn = moved * math.tan(steer) / v["wheelbase_m"]
        s["x"] += moved * math.cos(s["yaw"] + turn / 2)
        s["y"] += moved * math.sin(s["yaw"] + turn / 2)
        s["yaw"] += turn
        if len(self._walls):
            c, n = math.cos(s["yaw"]), math.sin(s["yaw"])
            rel = self._walls - (s["x"], s["y"])
            along, across = rel @ (c, n), rel @ (-n, c)
            dx = np.maximum(np.maximum(-0.08 - along, along - v["wheelbase_m"] - v["front_overhang_m"]), 0)
            dy = np.maximum(np.abs(across) - v["width_m"] / 2, 0)
            s["clearance"] = min(s["clearance"], float(np.hypot(dx, dy).min()))
            if s["clearance"] <= self._half_cell:
                s["ended"] = "contact"
        return s

    def run(self, route: Sequence[Sequence[float]], pose: Mapping[str, float], walls: np.ndarray, *, max_speed_mps: float, cell_m: float) -> dict[str, Any]:
        """``success`` is the share of simulated runs that reached the goal without touching a known obstacle: a counted frequency under the
        stated errors (start position by the filter's sigma up to 5 cm, because map and pose drift together, heading 1.7 deg, steering 5 %, distance 5 %), not a guess."""
        self._tracker = RouteTracker([WaypointState(p[0], p[1]) for p in route], self._config, max_speed_mps=max_speed_mps)
        self._walls, self._half_cell = np.asarray(walls, dtype=float).reshape(-1, 2), cell_m / 2
        steps = int(min(900, (self._tracker.length_m / max(0.1, max_speed_mps * 0.5) + 8) / self.STEP_S))
        start = {"x": pose["x"], "y": pose["y"], "yaw": pose["yaw"], "v": 0.0, "progress": 0.0, "clearance": 9.0, "ended": "", "sigma": min(0.05, pose.get("sigma_m", 0.02)),
                 "steer_error": None, "scale": 1.0}
        batch = self._agent.simulate({"operation": "monte_carlo", "model_id": self.MODEL_ID, "initial_state": start, "actions": [None] * steps, "time_step": self.STEP_S,
                                      "options": {"sample_count": self._config["mission"]["rehearsal_samples"], "seed": 7}, "mode": "stochastic",
                                      "termination_condition": _ended})
        batch = getattr(batch, "result", batch)
        ends = [r.terminal_state for r in batch.results]
        good = sum(e["ended"] == "reached" for e in ends)
        return {"success": good / max(1, batch.sample_count), "runs": batch.sample_count, "contacts": sum(e["ended"] == "contact" for e in ends),
                "min_clearance_m": min((e["clearance"] for e in ends), default=0.0),
                "expected_s": float(np.median([r.trajectory.transition_count * self.STEP_S for r in batch.results])) if batch.results else 0.0}


def _ended(state: Any, *_: Any, **__: Any) -> bool:
    return bool(state["ended"])


class Judgement:
    """Rules over facts, evaluated by the Reasoning agent's forward chaining. The result can only make the car slower or keep more distance."""

    def __init__(self, reasoning: Any) -> None:
        self._agent = reasoning
        when = lambda *facts: lambda known: all(known.get(("robocar", *f), 0.0) > 0.5 for f in facts)             # noqa: E731

        def rule(condition: Callable[[Mapping[Any, float]], bool], *conclusion: str) -> Callable[[Mapping[Any, float]], dict[Any, float]]:
            return lambda known: {("robocar", *conclusion): 0.95} if condition(known) else {}

        for name, condition, conclusion in (
                ("robocar_one_eye", when(("front_view", "partial")), ("drive", "slowly")),
                ("robocar_lost", when(("position", "uncertain")), ("drive", "slowly")),
                ("robocar_no_gyro", when(("heading", "from_steering")), ("drive", "slowly")),
                ("robocar_blocked", when(("last_route", "blocked")), ("keep", "more_distance")),
                ("robocar_blocked_twice", when(("last_route", "blocked"), ("attempts", "several")), ("drive", "slowly")),
                ("robocar_blind", when(("front_view", "none")), ("mission", "impossible"))):
            self._agent.add_rule(rule(condition, *conclusion), name)

    def assess(self, health: Mapping[str, Any], snapshot: Mapping[str, Any], *, tolerance_m: float, attempts: int, last_status: str) -> dict[str, Any]:
        used = health["localization"]["used"]
        facts = [f for ok, f in (
            (snapshot["front_sensors"] == 0, ("front_view", "none")), (snapshot["front_sensors"] == 1, ("front_view", "partial")),
            (health["localization"]["sigma_position_m"] > tolerance_m, ("position", "uncertain")), (used["steering_model"] and not used["gyro"], ("heading", "from_steering")),
            (last_status in ("blocked", "timeout"), ("last_route", "blocked")), (attempts >= 2, ("attempts", "several"))) if ok]
        self._agent.forget_by_subject("robocar")
        for fact in facts:
            self._agent.add_fact(("robocar", *fact), 1.0, publish=False)
        self._agent.forward_chaining(max_iterations=5)
        known = {tuple(k) for k, v in dict(self._agent.knowledge_base).items() if v > 0.5}
        has = lambda *f: ("robocar", *f) in known                                                              # noqa: E731
        return {"facts": [" ".join(f) for f in facts], "possible": not has("mission", "impossible"), "speed_factor": 0.5 if has("drive", "slowly") else 1.0,
                "extra_clearance_m": 0.25 if has("keep", "more_distance") else 0.0}


class Forecasts:
    """Time until a slowly changing quantity reaches its limit. A forecast lowers the advised speed or warns; an abstention changes nothing."""

    PERIOD_S, STEPS = 10.0, 12

    def __init__(self, prediction: Any, limits: Mapping[str, tuple[float, str, bool]]) -> None:
        """``limits``: name -> (limit, unit, True when dangerous above it)."""
        self._agent, self._limits = prediction, limits
        self._history = {name: deque(maxlen=120) for name in limits}

    def add(self, name: str, value: Optional[float], now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        series = self._history[name]
        if value is not None and math.isfinite(value) and (not series or now - series[-1][0] >= self.PERIOD_S):
            series.append((now, float(value)))

    def outlook(self) -> dict[str, dict[str, Any]]:
        out = {}
        for name, (limit, unit, above) in self._limits.items():
            series = list(self._history[name])
            if len(series) < 8:
                out[name] = {"status": "too little data", "samples": len(series)}
                continue
            answer = self._agent.predict(target={"target_id": f"robocar.{name}", "type": "continuous", "unit": unit},
                                         horizon={"steps": self.STEPS, "step_seconds": self.PERIOD_S},
                                         data={"observations": [{"observed_at": t, "value": v} for t, v in series]}, model={"id": "auto"})["data"]
            steps = answer.get("forecasts") or []
            crossing = next((i + 1 for i, f in enumerate(steps) if f.get("point") is not None and (f["point"] >= limit) == above), None)
            out[name] = {"status": answer["status"], "limit_in_s": None if crossing is None else crossing * self.PERIOD_S, "limit": limit, "now": series[-1][1]}
        return out


class Tuning:
    """Learning from driving, in five steps that each can end it: identify, tune, compare, propose, apply. Every value keeps its way back."""

    TENANT = "robocar"
    WORTH_IT = 0.9                              # the error must fall by a tenth at least, at the upper end of its interval

    def __init__(self, control: Any, optimization: Any, evaluation: Any, config: Mapping[str, Mapping[str, Any]]) -> None:
        self._control, self._optimization, self._evaluation, self._config = control, optimization, evaluation, config
        self._per_tick = WheelEncoder(config).metres_per_tick

    def identify(self, log: Sequence[Sequence[float]], period_s: float = 0.1) -> dict[str, Any]:
        """Drive model v' = a v + b throttle, and v' = a v + c while the motor does not pull, from logged driving, checked by the Control agent on held-out data.

        Speed comes from the times of the ticks and both signals pass the same centred average, which leaves the model between them unchanged.
        The live speed lags behind its averaging window and would make the motor look slower than it is."""
        rows = np.asarray(log, dtype=float).reshape(-1, 4)
        cuts = np.flatnonzero((np.diff(rows[:, 0]) > 2 * period_s) | (np.diff(rows[:, 3]) < 0)) + 1
        rows = max(np.split(rows, cuts), key=lambda r: len(r) * np.var(r[:, 1])) if len(rows) else rows          # the uninterrupted drive that tells most
        ticks, first = np.unique(rows[:, 2], return_index=True)
        if len(ticks) < 50 or ticks[-1] - ticks[0] < 3.0:
            return {"status": "rejected", "reasons": ["less than three seconds of driving in one piece in the log"]}
        half = 1.5 * period_s
        average = lambda at, x, integral: (np.interp(at + half, x, integral) - np.interp(at - half, x, integral)) / (2 * half)                   # noqa: E731
        times = np.arange(ticks[0] + half, ticks[-1] - half - period_s, period_s)
        speed = average(times, ticks, rows[first, 3] * self._per_tick)

        def held(signal: np.ndarray) -> np.ndarray:
            total = np.concatenate([[0.0], np.cumsum(signal[:-1] * np.diff(rows[:, 0]))])
            return np.mean([average(times + share * period_s, rows[:, 0], total) for share in (0.1, 0.3, 0.5, 0.7, 0.9)], axis=0)

        coasting = held((rows[:, 1] <= self._config["speed"]["dead_band"]).astype(float))
        inputs = np.column_stack([held(rows[:, 1]), *([coasting] if coasting.any() else [])])
        found = self._control.identify_system(tenant_id=self.TENANT, data={"states": speed[:, None].tolist(), "inputs": inputs[:-1].tolist()})["data"]
        if found["status"] != "accepted":
            return {"status": "rejected", "reasons": found["reasons"], "samples": len(times)}
        a, b, c = found["A"][0][0], found["B"][0][0], found["B"][0][1] if coasting.any() else 0.0
        if not 0.0 < a < 1.0 or b <= 0:
            return {"status": "rejected", "reasons": [f"implausible drive: a={a:.3f}, b={b:.3f}"], "samples": len(times)}
        return {"status": "accepted", "a": a, "b": b, "c": c, "period_s": period_s, "gain_mps_per_throttle": b / (1 - a), "tau_s": -period_s / math.log(a),
                "samples": len(times), "validation": found["validation"]}

    def speed_errors(self, plant: Mapping[str, float], gains: Mapping[str, float], *, seed: int) -> list[float]:
        """Speed error of a standard profile on the identified drive at the car's own control rate, with that run's own noise and load."""
        rng = np.random.default_rng(seed)
        controller = SpeedController({"speed": {**self._config["speed"], **{n.removeprefix("speed."): v for n, v in gains.items()}}})
        dt, dead_band = 1.0 / self._config["control"]["rate_hz"], self._config["speed"]["dead_band"]
        # battery charge, load and slope change what the motor makes of a throttle: 30 % either way keeps the integral part honest
        a = plant["a"] ** (dt / plant["period_s"])                 # the same drive, seen at the shorter interval
        gain, coast = plant["gain_mps_per_throttle"] * (1 - a) * float(rng.uniform(0.7, 1.3)), plant["c"] * (1 - a) / (1 - plant["a"])
        delay = deque([0.0] * max(1, round(WheelEncoder.WINDOW_S / 2 / dt)))                  # the live speed is an average over a window
        noise, top, v, errors = rng.normal(0, 0.01, round(12.0 / dt)), self._config["safety"]["max_speed_mps"] or 0.5, 0.0, []
        for k, disturbance in enumerate(noise):
            wanted = top * (1.0 if int(k * dt / 1.5) % 2 == 0 else 0.4)
            u = controller.update(wanted, delay[0] + float(disturbance), dt)
            errors.append(controller.reference - delay[0])
            delay.append(v)
            delay.popleft()
            v = max(0.0, a * v + (gain * u if u > dead_band else coast))
        return errors[::5]

    def tune(self, plant: Mapping[str, float], rules: Mapping[str, Any], current: Mapping[str, float]) -> dict[str, Any]:
        """Feedforward from the measured gain, best kp and ki for it, all inside the allowed range; then the Evaluation agent's verdict on runs the search has not seen."""
        box = {n: (max(rules[n].minimum, current[n] - rules[n].max_delta_per_proposal), min(rules[n].maximum, current[n] + rules[n].max_delta_per_proposal))
               for n in current}
        feedforward = round(min(box["speed.feedforward"][1], max(box["speed.feedforward"][0], 1.0 / plant["gain_mps_per_throttle"])), 3)
        cost = lambda x: float(np.mean([np.square(self.speed_errors(plant, {"speed.feedforward": feedforward, "speed.kp": x["kp"], "speed.ki": x["ki"]}, seed=s)).mean() for s in range(6)]))   # noqa: E731
        # Tangent steps through noise-free repeats of the same seeds: the search sees one fixed function.
        best: Optional[tuple[float, dict[str, float]]] = None
        for kp0, ki0 in ((current["speed.kp"], current["speed.ki"]), (sum(box["speed.kp"]) / 2, sum(box["speed.ki"]) / 2)):
            answer = self._optimization.optimize({"problem": {"name": "robocar_speed_loop", "variables": {
                n: {"domain": "real", "lower": lo, "upper": hi, "initial": min(hi, max(lo, x0))} for n, (lo, hi), x0 in
                (("kp", box["speed.kp"], kp0), ("ki", box["speed.ki"], ki0))}, "objectives": {"error": {"sense": "minimize", "function": cost}}}, "max_evaluations": 200})
            values = (answer.get("solution") or {}).get("decision_variables")
            if answer.get("success") and values:
                found = {"speed.feedforward": feedforward, "speed.kp": round(float(values["kp"]), 3), "speed.ki": round(float(values["ki"]), 3)}
                value = cost({"kp": found["speed.kp"], "ki": found["speed.ki"]})
                best = min(best, (value, found), key=lambda b: b[0]) if best else (value, found)
        if best is None:
            return {"status": "rejected", "reason": "the optimizer found no feasible point"}
        records = []
        for seed in range(100, 112):
            new, old = self.speed_errors(plant, best[1], seed=seed), self.speed_errors(plant, current, seed=seed)
            records += [{"block": str(seed), "reference": [0.0], "candidate": [n], "baseline": [o]} for n, o in zip(new, old)]
        report = self._evaluation.evaluate_independently(records, profile="control")["report"]
        ratio, interval = report["metrics"]["error_ratio"], report["metrics"]["error_ratio_interval"]
        reason = report["verdict"]
        if reason == "meets_gates" and interval[1] > self.WORTH_IT:
            reason = "the improvement is too small to change a working controller"
        good = reason == "meets_gates"
        return {"status": "accepted" if good else "rejected", "reason": reason, "values": best[1], "samples": len(records), "error_ratio": ratio,
                "error_ratio_interval": interval, "confidence": 0.95 if good else 0.0}


__all__ = ["Rehearsal", "Judgement", "Forecasts", "Tuning"]
