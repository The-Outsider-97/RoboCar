"""RoboCar: the vehicle process and SLAI's agents put together.

``start()`` brings up the deterministic car in its own process first, neutral and supervised, and only then loads the agents. ``mission()`` drives
goals through SLAI's autonomy loop. ``emergency_stop()`` goes straight to the vehicle process and waits for no agent.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]
from applications.tools.agents import AgentHub, AgentSpec
from applications.tools.errors import DependencyMissing
from applications.tools.storage import default_data_dir

from .hardware.hardware_map import HardwareMap, load_hardware, validate
from .modules.adaptation_guard import AdaptationGuard, AdaptationStatus, ParameterRule
from .modules.kpi_tracker import VehicleKPITracker
from .modules.vehicle_core import TUNABLE
from .modules.vehicle_process import VehicleClient, VehicleSpec
from .modules.world_model import (ActuationState, AutonomyState, HealthLevel, ObstacleState, OperatingMode, PoseState, SafetyState, SensorHealthState,
                                  WorldModel)
from .utils.config import load_config
from .utils.rc_errors import CommunicationError, ConfigurationError

logger = get_logger("RoboCar")

AGENTS = (
    AgentSpec("safety", "Safety Agent", "safety_agent", "SafetyAgent", "authorizes every route and every parameter change"),
    AgentSpec("execution", "Execution Agent", "execution_agent", "ExecutionAgent", "dispatches an authorized route through the command gateway"),
    AgentSpec("spatial", "Spatial Agent", "spatial_agent", "SpatialAgent", "occupancy map and path search"),
    AgentSpec("simulation", "Simulation Agent", "simulation_agent", "SimulationAgent", "rehearses a route before it is driven"),
    AgentSpec("reasoning", "Reasoning Agent", "reasoning_agent", "ReasoningAgent", "derives how carefully to drive"),
    AgentSpec("planning", "Planning Agent", "planning_agent", "PlanningAgent", "checks and schedules the drive"),
    AgentSpec("handler", "Handler Agent", "handler_agent", "HandlerAgent", "recovery after a failed stage, always from standstill"),
    AgentSpec("observability", "Observability Agent", "observability_agent", "ObservabilityAgent", "events, latencies and incidents"),
    AgentSpec("prediction", "Prediction Agent", "prediction_agent", "PredictionAgent", "time until battery or position error reach a limit"),
    AgentSpec("control", "Control Agent", "control_agent", "ControlAgent", "identifies the drive from logged driving"),
    AgentSpec("optimization", "Optimization Agent", "optimization_agent", "OptimizationAgent", "tunes the speed loop in simulation"),
    AgentSpec("evaluation", "Evaluation Agent", "evaluation_agent", "EvaluationAgent", "independent verdict on a tuned controller"))
MISSION_AGENTS = ("safety", "execution", "spatial", "simulation", "reasoning", "planning", "handler", "observability", "prediction")
MIRROR_S = 0.2


class SafeStandstill:
    """The Handler agent's recovery target. The only recovery this car offers by itself is to stay stopped; a person decides about going on."""

    name = "robocar_recovery"

    def __init__(self, car: "RoboCar") -> None:
        self._car = car

    def perform_task(self, _: Any) -> dict[str, Any]:
        self._car.vehicle.request("stop", reason="recovery")
        return {"status": "degraded", "recovered": True, "reason": "standing still; nothing restarts by itself"}


class RoboCar:
    def __init__(self, *, config_path: Optional[str] = None, hardware_path: Optional[str] = None, profile: Optional[str] = None, port: Optional[str] = None,
                 simulate: bool = False, simulation: Optional[Mapping[str, Any]] = None, overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
                 data_dir: Optional[Path] = None) -> None:
        self.config = load_config(config_path, simulate=simulate, overrides=overrides)
        self.hardware: HardwareMap = load_hardware(hardware_path, profile=profile)
        problems = [f"{f.name}: {f.detail}" for f in validate(self.hardware) if f.status == "error"]
        if problems:
            raise ConfigurationError("configs/hardware.yaml", "; ".join(problems), ("no wiring conflict", ""))
        self.simulate, self.data_dir = simulate, Path(data_dir) if data_dir else default_data_dir("robocar", "RoboCar")
        self.vehicle = VehicleClient(VehicleSpec(self.config, self.hardware.data, simulate, port, dict(simulation or {})), self._on_snapshot)
        self.world_model = WorldModel()
        kpi, safety = self.config["kpi"], self.config["safety"]
        self.kpis = VehicleKPITracker(near_miss_distance_m=kpi["near_miss_distance_m"], reaction_time_s=safety["reaction_time_s"], max_deceleration_mps2=safety["max_deceleration_mps2"])
        self.adaptation = AdaptationGuard({n: ParameterRule(**r) for n, r in self.config["adaptation"]["rules"].items()})
        self.shared_memory: Any = None
        self.mission_context: Optional[object] = None
        self._factory: Any = None
        self._gateway: Any = None
        self._memory: Any = None
        self._hub: Optional[AgentHub] = None
        self._snapshot: dict[str, Any] = {}
        self._seen = threading.Event()
        self._reports: "queue.Queue[tuple[str, Any]]" = queue.Queue(maxsize=200)
        self._reporter: Optional[threading.Thread] = None
        self._mirrored = 0.0
        self._mode = OperatingMode.STOPPED
        self._trial: Optional[dict[str, Any]] = None
        self._mission_lock = threading.Lock()
        self._stop_mission = threading.Event()
        self._loop: Any = None
        self.map: Any = None

    # --------------------------------------------------------------------------------------------------------------------- lifecycle
    def start(self, *, agents: bool = True) -> None:
        try:
            self.vehicle.start()
            if not self._seen.wait(5.0):
                raise CommunicationError("RoboCar", "vehicle process", "no snapshot")
            self._reporter = threading.Thread(target=self._report_loop, name="robocar-reports", daemon=True)
            self._reporter.start()
            if agents:
                self.load_agents()
        except BaseException:
            self.close()
            raise

    def load_agents(self) -> None:
        """Build the agents a mission needs. The car stands still and stays supervised meanwhile, because it does not live in this process."""
        from src.agents.agent_factory import AgentFactory
        from src.agents.collaborative.shared_memory import SharedMemory

        from .modules.intelligence import Forecasts, Judgement, Rehearsal
        from .modules.mapping import LocalMap
        from .modules.slai_gateway import RoboCarAuthority, RobotAdapter, build_execution

        self.shared_memory, self._factory = SharedMemory(), AgentFactory()
        hub = AgentHub(AGENTS)
        for spec in AGENTS:
            hub.register_factory(spec.key, lambda _module, key=spec.key: self._factory.create(key, shared_memory=self.shared_memory))
        hub.register_factory("spatial", lambda _: self._factory.create("spatial", shared_memory=self.shared_memory, config={"publish_shared_memory": False, "max_result_items": 4000}))
        self.adapter = RobotAdapter(self.vehicle, self.latest, lambda route, progress_m: self.map.blocked_ahead(route, progress_m))
        self.authority = RoboCarAuthority(self.latest)

        def execution(_: Any) -> Any:
            agent, self._gateway, self._memory = build_execution(self._factory, self.shared_memory, self.adapter, self.authority, self.data_dir / "commands.sqlite")
            return agent

        hub.register_factory("execution", execution)
        for key in MISSION_AGENTS:
            if hub.load(key) is None:
                raise DependencyMissing(f"The SLAI {hub.specs[key].label} is not available: {hub.reason(key)}", hint="Run with SLAI's own Python environment; --check lists what is missing.")
        self._hub = hub
        self.map = LocalMap(self.config, hub.require("spatial"))
        self.rehearsal = Rehearsal(hub.require("simulation"), self.config)
        self.judgement = Judgement(hub.require("reasoning"))
        self.forecasts = Forecasts(hub.require("prediction"), {"position_error": (self.config["localization"]["pose_tolerance_m"], "m", True)})
        self.recovery = SafeStandstill(self)

    def agent(self, key: str) -> Any:
        if self._hub is None:
            raise RuntimeError("the SLAI agents are not loaded")
        return self._hub.require(key)

    def close(self) -> None:
        """The car first: neutral and out of its process. Then everything that only thinks."""
        self._stop_mission.set()
        if self._loop is not None:
            self._loop.request_stop()
        self.vehicle.close()
        if self._reporter is not None:
            self._put(("end", None))
            self._reporter.join(3.0)
            self._reporter = None
        for part, name in ((self._factory, "shutdown"), (self._gateway, "close"), (self._memory, "close")):
            if part is not None:
                try:
                    getattr(part, name)()
                except Exception as exc:                            # noqa: BLE001
                    logger.warning("Closing %s: %s", type(part).__name__, exc)
        self._factory = self._gateway = self._memory = self._hub = None

    def __enter__(self) -> "RoboCar":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # --------------------------------------------------------------------------------------------------- what the vehicle process says
    def latest(self) -> dict[str, Any]:
        return self._snapshot

    def _put(self, item: tuple[str, Any]) -> None:
        try:
            self._reports.put_nowait(item)
        except queue.Full:                                          # reports are dropped, never the car
            pass

    def _on_snapshot(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = {**self._snapshot, **snapshot}
        self._seen.set()
        self._put(("snapshot", self._snapshot))
        if any(e["severity"] == "critical" for e in snapshot["events"]) and self._loop is not None:
            self._loop.request_stop()

    def _report_loop(self) -> None:
        """Slow followers of the snapshots: world model, KPIs, map, shared memory, observability."""
        while True:
            kind, item = self._reports.get()
            if kind == "end":
                return
            try:
                self._follow(item)
            except Exception:                                       # noqa: BLE001
                logger.exception("A vehicle report could not be processed")

    def _follow(self, s: Mapping[str, Any]) -> None:
        for event in s["events"]:
            self.world_model.record_event(event["event"], payload=event, severity=event["severity"])
            if event["severity"] == "critical":
                self.kpis.record_intervention()
                self.observe(event["event"], event, severity="critical")
        if s.get("pose") is None or s.get("failure"):
            return
        p, now = s["pose"], time.monotonic()
        metres = lambda v: None if v is None or v == "clear" else float(v)                                      # noqa: E731
        front, rear = metres(s["front"]), metres(s["rear"])
        near = [d for d in (front, rear) if d is not None]
        pose = PoseState(p["x"], p["y"], p["yaw"], p["speed"], p["yaw_rate"], p["confidence"], p["t"])
        snap = self.world_model.update(
            pose=pose, obstacles=ObstacleState(front, rear, min(near) if near else None, source_health={"front_sensors": str(s["front_sensors"])}),
            sensor_health=SensorHealthState(HealthLevel.HEALTHY if s["front_sensors"] == 2 else HealthLevel.DEGRADED, score=s["front_sensors"] / 2, last_sensor_frame_monotonic=p["t"]),
            safety=SafetyState(estop_latched=bool(s["latched"]), allowed_to_move=s["driving"] is not None and not s["latched"], speed_cap_mps=s["speed_limit"],
                               reasons=(s["latched"],) if s["latched"] else ()),
            actuation=ActuationState(s["throttle"], s["steering"], source="vehicle process", status="driving" if s["driving"] else "neutral"),
            autonomy=AutonomyState(OperatingMode.EMERGENCY_STOP if s["latched"] else self._mode))
        self.kpis.observe(pose=pose, front_obstacle_distance_m=front, configured_stop_distance_m=self.config["safety"]["stop_margin_m"],
                          sensor_health_score=s["front_sensors"] / 2, mode=self._mode.value, sensor_available=s["front_sensors"], sensor_total=2, route_offset_m=s["route_offset_m"],
                          deadline_misses_total=s["late_ticks"], dropped_pico_frames_total=s["lost_frames"])
        if self.map is not None:
            self.map.observe(p, s["front"], s["rear"])
            self.forecasts.add("position_error", p["sigma_m"])
        if self.shared_memory is not None and now - self._mirrored >= MIRROR_S:
            self._mirrored = now
            self.shared_memory.set("robocar:world_state", snap.to_dict(), ttl=60)

    def observe(self, event: str, payload: Mapping[str, Any], *, severity: str = "info", durations: Optional[Mapping[str, float]] = None) -> None:
        """Tell the Observability agent. Telemetry has no authority: its failure is logged and changes nothing."""
        if self._hub is None:
            return
        try:
            self.agent("observability").perform_task({
                "task_name": "robocar", "agent_name": "RoboCar", "operation_name": event, "source": "robocar",
                "latencies": [{"subject": f"robocar.{n}", "duration_ms": float(ms), "status": "ok"} for n, ms in (durations or {}).items()],
                "events": [{"event": event, "severity": severity, "payload": dict(payload)}]})
        except Exception as exc:                                    # noqa: BLE001
            logger.warning("Observability: %s", exc)

    # ------------------------------------------------------------------------------------------------------------------------ stopping
    def emergency_stop(self, reason: str = "operator") -> dict[str, Any]:
        """Neutral now, latched until :meth:`clear_emergency_stop`. Independent of missions and agents."""
        self._stop_mission.set()
        try:
            self.vehicle.request("stop", timeout_s=1.0, reason=reason, latch=True)
            return {"stopped": True, "reason": reason}
        except CommunicationError as exc:                           # the client has already written neutral itself when the process was lost
            return {"stopped": self.vehicle.failure is not None and "could not" not in self.vehicle.failure, "reason": reason, "error": str(exc)}
        finally:
            if self._loop is not None:
                self._loop.request_stop()

    def clear_emergency_stop(self, *, operator_confirmed: bool = False) -> dict[str, Any]:
        """Never called by an agent. Clearing does not start the car."""
        if operator_confirmed is not True:
            raise PermissionError("a person has to confirm that the car may move again")
        return self.vehicle.request("clear")

    def stage_failed(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """A failed autonomy stage: stand still, then let the Handler agent record and classify it."""
        self.vehicle.request("stop", reason=f"stage {payload['failed_stage']} failed")
        self.kpis.record_recovery()
        return self.agent("handler").perform_task({"error": RuntimeError(str(payload["error"])), "target_agent": self.recovery, "task_data": {"operation": "stand_still"},
                                                   "context": {"source": "robocar", "stage": payload["failed_stage"], "agent": self.recovery.name}})

    # ------------------------------------------------------------------------------------------------------------------------- driving
    def pulse(self, throttle: float, steering: float, duration_s: float) -> dict[str, Any]:
        """One bounded bench command, for calibration with the wheels off the ground. Not available to agents."""
        self._mode = OperatingMode.MANUAL
        try:
            return self.vehicle.request("pulse", throttle=throttle, steering=steering, duration_s=duration_s)
        finally:
            self._mode = OperatingMode.STOPPED

    def mission(self, goals: Sequence[Sequence[float]], *, objective: str = "drive to the goals", speed_steps: bool = False) -> dict[str, Any]:
        """Drive to each goal ``[x, y]`` in metres in the local frame (origin and x axis: where the car was started).

        ``speed_steps`` alternates the wanted speed below its limit. :meth:`tune` needs one such drive of about 4 m."""
        from .modules.slai_autonomy import build_leg_loop

        points = [(float(g[0]), float(g[1])) for g in goals]
        if not points or not all(math.isfinite(v) for p in points for v in p):
            raise ValueError("a mission needs at least one goal [x, y] with finite numbers")
        if not self._mission_lock.acquire(blocking=False):
            raise RuntimeError("a mission is already running")
        legs: list[dict[str, Any]] = []
        self._stop_mission.clear()
        try:
            self._mode, self.mission_context = OperatingMode.AUTONOMOUS, self.authority.open_mission()
            for x, y in points:
                if self._stop_mission.is_set():
                    break
                self._look_ahead()
                self._loop, stages = build_leg_loop(self)
                run = self._loop.run({"objective": f"{objective}: ({x:.2f}, {y:.2f})", "x": x, "y": y, "speed_steps": speed_steps})
                last = run.cycles[-1] if run.cycles else None
                detail = next((s.output.get("reason") or s.error for s in reversed(last.stages) if s.output.get("reason") or s.error), "") if last else ""
                drives = [s.output["drive"] for c in run.cycles for s in c.stages if s.stage == "execute" and "drive" in s.output]
                legs.append({"goal": [x, y], "state": run.state.value, "reason": run.reason if run.succeeded else f"{run.reason}: {detail}" if detail else run.reason,
                             "attempts": stages.attempts, "drives": drives,
                             "rehearsals": [s.output["rehearsal"] for c in run.cycles for s in c.stages if s.stage == "authorize" and "rehearsal" in s.output],
                             "stage_ms": [{s.stage: round(s.duration_ms) for s in c.stages} for c in run.cycles]})
                if drives:
                    self._judge_trial(drives[-1], speed_steps)
                if not run.succeeded:
                    break
        finally:
            self.authority.close_mission()
            self._mode, self.mission_context, self._loop = OperatingMode.STOPPED, None, None
            self._mission_lock.release()
        done = len(legs) == len(points) and all(leg["state"] == "succeeded" for leg in legs)
        result = {"succeeded": done, "legs": legs, "pose": self.latest().get("pose"), "kpis": self.kpis.snapshot().to_dict()}
        self.observe("mission_finished", {"succeeded": done, "legs": len(legs)}, severity="info" if done else "warning")
        return result

    def _look_ahead(self) -> None:
        """Before a leg: slow down when a forecast says the position error reaches its limit within the leg."""
        cap = None
        for name, view in self.forecasts.outlook().items():
            if view.get("limit_in_s") is not None and view["limit_in_s"] <= self.config["mission"]["max_segment_s"]:
                cap = 0.5 * self.config["safety"]["max_speed_mps"]
                self.observe("forecast_limit", {"quantity": name, **view}, severity="warning")
        self.vehicle.request("advise_speed", cap_mps=cap)

    # ------------------------------------------------------------------------------------------------------------------------ learning
    def tune(self) -> dict[str, Any]:
        """Learn the speed loop from the driving logged so far. Ends without a change unless every step accepts (docs/ARCHITECTURE.md)."""
        from .modules.intelligence import Tuning

        names = ("speed.feedforward", "speed.kp", "speed.ki")
        if any(n not in self.adaptation.rules for n in names):
            return {"changed": False, "step": "rules", "reason": "adaptation.rules does not allow changing " + ", ".join(names)}
        tuning = Tuning(self.agent("control"), self.agent("optimization"), self.agent("evaluation"), self.config)
        plant = tuning.identify(self.vehicle.request("driving_log", timeout_s=5.0))
        if plant["status"] != "accepted":
            return {"changed": False, "step": "identify", "reason": "; ".join(plant["reasons"]), "plant": plant}
        now = {n: self.vehicle.request("get_parameter", parameter=n) for n in names}
        found = tuning.tune(plant, self.adaptation.rules, now)
        if found["status"] != "accepted":
            return {"changed": False, "step": "compare", "reason": found["reason"], "plant": plant, "tuning": found}
        records = []
        for n in names:
            if math.isclose(found["values"][n], now[n]):
                continue
            record = self.adaptation.propose(parameter=n, current_value=now[n], proposed_value=found["values"][n], evidence_samples=found["samples"],
                                             confidence=found["confidence"], source="control+optimization+evaluation", reason="lower speed error on the identified drive",
                                             evidence={"error_ratio": found["error_ratio"], "interval": found["error_ratio_interval"]})
            identifier = record.proposal.proposal_id
            if record.status == AdaptationStatus.APPROVED:
                record = self.adaptation.safety_approve(identifier, self.agent("safety").validate_action)
            if record.status == AdaptationStatus.APPROVED:
                record = self.adaptation.apply(identifier, getter=self._get, setter=self._set)
            records.append(record)
            if record.status != AdaptationStatus.APPLIED:
                self._roll_back([r for r in records if r.status == AdaptationStatus.APPLIED])
                return {"changed": False, "step": "apply", "reason": record.decision_reason, "plant": plant, "tuning": found}
        last = self.latest().get("last_segment") or {}
        self._trial = {"records": records, "before": last.get("speed_error_rms_mps"), "length_m": last.get("length_m")} if records else None
        return {"changed": bool(records), "values": found["values"], "previous": now, "plant": plant, "tuning": found}

    def _get(self, name: str) -> float:
        return self.vehicle.request("get_parameter", parameter=name)

    def _set(self, name: str, value: float) -> None:
        answer = self.vehicle.request("set_parameter", parameter=name, value=value)
        if not answer["applied"]:
            raise RuntimeError(answer["reason"])
        section, key = TUNABLE[name]
        self.config[section][key] = value

    def _roll_back(self, records: Sequence[Any]) -> None:
        for record in records:
            self.adaptation.rollback(record.proposal.proposal_id, setter=self._set)

    def _judge_trial(self, drive: Mapping[str, Any], speed_steps: bool) -> None:
        """The first comparable drive after a change (speed steps, about the same length) decides whether it stays: a larger speed error than
        before takes it back. Other drives in between are not evidence and leave the question open."""
        trial, after = self._trial, drive.get("speed_error_rms_mps")
        if trial is None or None in (trial["before"], after) or not speed_steps or abs(drive["length_m"] - trial["length_m"]) > 0.15 * trial["length_m"]:
            return
        self._trial = None
        keep = after <= 1.05 * trial["before"]
        if not keep:
            self._roll_back(trial["records"])
        self.observe("tuning_kept" if keep else "tuning_rolled_back", {"before": trial["before"], "after": after}, severity="info" if keep else "warning")
        self.last_trial = {"kept": keep, "before": trial["before"], "after": after}

    last_trial: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------------------------------------------------------------- reports
    def health(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": "simulation" if self.simulate else "vehicle", "process": self.vehicle.info, "failure": self.vehicle.failure}
        if self.vehicle.alive:
            out["vehicle"] = self.vehicle.request("health")
        s = self.latest()
        out["state"] = {k: s.get(k) for k in ("latched", "pose", "front", "rear", "front_sensors", "speed_limit", "limited_by", "lights")}
        out["kpis"] = self.kpis.snapshot().to_dict()
        if self._hub is not None:
            out["agents"] = self._hub.status()
            out["forecasts"] = self.forecasts.outlook()
        return out


__all__ = ["RoboCar", "AGENTS", "MISSION_AGENTS"]
