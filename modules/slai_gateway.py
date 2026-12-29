"""RoboCar behind SLAI's Execution agent.

SLAI lets an effect happen only through a trusted :class:`CommandGateway`, for actions that the host injected when the agent was built. RoboCar
registers one action, ``drive_route``. What it carries is the id of a route, not coordinates: the coordinates are those that were rehearsed and
authorized, so nothing between authorization and execution can change them. One id drives once.

The action ends when the vehicle process reports the end of the segment. It does not steer; the control loop does.
"""
from __future__ import annotations

import pickle
import shelve
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

from src.agents.execution.actions.robot_actions import RobotAction, StopAction
from src.agents.execution.command_gateway import Capability, Command, CommandGateway, Decision
from src.agents.execution.execution_memory import ExecutionMemory

from ..utils.rc_errors import SafetyViolationError

_ACTIONS = {"drive_route", "stop"}


class Vehicle(Protocol):
    def request(self, name: str, timeout_s: float = ..., **args: Any) -> Any: ...


class DriveRouteAction(RobotAction):
    name = "drive_route"
    priority = 5
    retry_attempts = 0                          # a drive is never repeated on its own
    timeout = 44                                # below the 45 s limit of one autonomy cycle
    preconditions = ["robot_ready"]
    postconditions = ["route_finished"]
    _required_context_keys = ["robot"]         # preflight sees only the task; the adapter refuses a missing or unknown route_id
    robot_capabilities = ("drive_route", "stop")

    def _execute(self) -> bool:
        self._execute_robot_command("drive_route", self.context.get("route_id"), self._should_interrupt)
        self.context["route_finished"] = True
        return True


class RobotAdapter:
    """What the Execution agent sees of the car. It holds authorized routes and passes them to the vehicle process."""

    def __init__(self, vehicle: Vehicle, latest: Any, blocked_ahead: Any = lambda route, progress_m: False) -> None:
        self._vehicle, self._latest = vehicle, latest             # latest() -> last snapshot of the vehicle process
        self._blocked_ahead = blocked_ahead                       # does the map now hold something on the rest of this route?
        self._routes: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.outcome: Optional[dict[str, Any]] = None

    def __deepcopy__(self, _: Any) -> "RobotAdapter":
        return self                                               # the Execution agent copies its context; there is still only one car

    def authorize(self, waypoints: Sequence[Sequence[float]], *, max_speed_mps: float, timeout_s: float, valid_s: float = 10.0) -> str:
        route_id = uuid.uuid4().hex
        with self._lock:
            self._routes = {route_id: {"waypoints": [list(p) for p in waypoints], "max_speed_mps": max_speed_mps, "timeout_s": timeout_s,
                                       "until": time.monotonic() + valid_s}}      # a newer authorization replaces an unused older one
        return route_id

    def known(self, route_id: Any) -> bool:
        with self._lock:
            route = self._routes.get(route_id)
        return route is not None and time.monotonic() < route["until"]

    def drive_route(self, route_id: str, interrupted: Any = lambda: False) -> bool:
        with self._lock:
            route = self._routes.pop(route_id, None)
        if route is None or time.monotonic() >= route.pop("until"):
            raise SafetyViolationError("route is not authorized or its authorization expired", 0, 0)
        started = self._vehicle.request("drive_route", **route)
        if not started["accepted"]:
            self.outcome = {"status": "refused", "reason": started["reason"]}
            return True                                           # the vehicle's own refusal is a result of the mission, not a broken robot
        end = time.monotonic() + route["timeout_s"] + 3.0
        while time.monotonic() < end:
            done = self._latest().get("last_segment")
            if done and done["segment"] == started["segment"]:
                self.outcome = done
                return done["status"] not in ("stopped", "failed")
            now = self._latest().get("driving")
            if now and now["segment"] == started["segment"] and self._blocked_ahead(route["waypoints"], now["progress_m"]):
                self.stop("obstacle on the route")                # early, while there is still room to steer around it
                self._standstill()
                self.outcome = {**(self._latest().get("last_segment") or {}), "status": "blocked", "reason": "the map shows an obstacle on the route"}
                return True
            if self._latest().get("failure"):
                self.outcome = {"status": "failed", "reason": self._latest()["failure"]}
                return False
            if interrupted():
                self.stop()
                break
            time.sleep(0.02)
        self.stop()
        self.outcome = {"status": "stopped", "reason": "interrupted or no end reported"}
        return False

    def _standstill(self, limit_s: float = 2.0) -> None:
        end = time.monotonic() + limit_s
        while time.monotonic() < end:
            time.sleep(0.05)
            snapshot = self._latest()
            if snapshot.get("driving") is None and abs((snapshot.get("pose") or {}).get("speed", 0.0)) < 0.02:
                return

    def stop(self, reason: str = "SLAI stop action") -> bool:
        self._vehicle.request("stop", reason=reason)
        return True


class RoboCarAuthority:
    """Authorizes commands of one running mission. The mission's context object is the credential: it is created here, stays in this process and
    is never part of a task, a prompt or shared memory."""

    def __init__(self, latest: Any) -> None:
        self._latest, self._mission = latest, None

    def open_mission(self) -> object:
        self._mission = object()
        return self._mission

    def close_mission(self) -> None:
        self._mission = None

    def authorize(self, request_context: Any, command: Command, capability: Capability) -> Decision:
        action = str(command.parameters.get("action"))
        if self._mission is None or request_context is not self._mission:
            return Decision(False, "", "no mission is open for this caller")
        if action not in _ACTIONS:
            return Decision(False, "", f"{action} is not an action of this car")
        if action != "stop" and self._latest().get("latched"):
            return Decision(False, "", "the car is stopped until a person clears it")
        return Decision(True, "robocar-mission")


def perform_once(execution: Any, task: Mapping[str, Any], context: Any) -> Mapping[str, Any]:
    """Run one task and leave nothing of it behind. The Execution agent keeps a task that ended with an error in its queue and would pick it
    instead of the next one. A drive is never resumed later, so it is taken out."""
    try:
        return execution.perform_task(dict(task, max_retries=0), request_context=context)
    finally:
        execution.task_coordinator.cancel_task(task["name"])


class DriveMemory(ExecutionMemory):
    """The Execution agent's queue and checkpoints, kept for this run only. SLAI's own folder is shared by every program and survives a crash:
    a power cut there can damage the files or leave a task behind, and either would keep the car from ever starting again."""

    def __init__(self) -> None:
        self._folder = tempfile.TemporaryDirectory(prefix="robocar-execution-", ignore_cleanup_errors=True)
        super().__init__()

    def _load_and_normalize_config(self) -> None:
        super()._load_and_normalize_config()
        self.cache_dir, self.checkpoint_dir = (str(Path(self._folder.name) / n) for n in ("cache", "checkpoints"))
        self.cookie_jar_path = str(Path(self._folder.name) / "cookies.dat")

    def _init_shelve(self, path: str) -> shelve.Shelf[Any]:
        """In memory: nothing outlives the run. Since Python 3.13 a shelve file is SQLite and refuses every thread but the one that opened it,
        while missions run on another thread than the start."""
        return shelve.Shelf({}, protocol=pickle.HIGHEST_PROTOCOL)

    def close(self) -> None:
        super().close()
        self._folder.cleanup()


def build_execution(factory: Any, shared_memory: Any, adapter: RobotAdapter, authority: RoboCarAuthority, journal: Path) -> tuple[Any, CommandGateway, DriveMemory]:
    """The Execution agent with this car attached, its durable command journal, and its working memory (the caller closes the last two)."""
    journal.parent.mkdir(parents=True, exist_ok=True)
    gateway, memory = CommandGateway(journal, authority), DriveMemory()
    agent = factory.create("execution", shared_memory=shared_memory, robot=adapter, command_gateway=gateway,
                           execution_memory=memory, action_registry={"drive_route": DriveRouteAction, "stop": StopAction})
    return agent, gateway, memory


__all__ = ["DriveRouteAction", "RobotAdapter", "RoboCarAuthority", "build_execution", "perform_once"]
