"""RoboCar with SLAI's real agents, the real vehicle process and the command line. Simulated hardware ends, real time; about two minutes."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from applications.RoboCar.hardware.hardware_map import load_hardware
from applications.RoboCar.modules.simulation import box
from applications.RoboCar.modules.slai_gateway import perform_once
from applications.RoboCar.modules.vehicle_process import VehicleSpec, write_neutral
from applications.RoboCar.robocar import RoboCar
from applications.RoboCar.utils.config import load_config
from applications.RoboCar.utils.rc_errors import RoboCarError

ROOT = Path(__file__).resolve().parents[3]
HALL = box(-1, -3, 14, 3)


def wait(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def alone(tmp_path):
    """The vehicle process without agents."""
    car = RoboCar(simulate=True, profile="usb", simulation={"walls": HALL}, data_dir=tmp_path)
    car.start(agents=False)
    yield car
    car.close()


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """All agents, in the furnished demo room."""
    car = RoboCar(simulate=True, data_dir=tmp_path_factory.mktemp("room"))
    car.start()
    yield car
    car.close()


# ------------------------------------------------------------------------------------------------------------------ the vehicle process
def test_control_loop_keeps_its_period_while_the_slai_side_is_busy(alone):
    wait(lambda: alone.latest().get("pose"), 2)
    time.sleep(1.5)
    assert alone.vehicle.request("drive_route", waypoints=[[0, 0], [9, 0]])["accepted"]
    end = time.monotonic() + 3
    while time.monotonic() < end:                                                         # this process holds its interpreter lock all the time
        sum(i * i for i in range(20000))
    timing = alone.vehicle.request("health")["timing"]
    assert timing["gap_p50_ms"] == pytest.approx(20, abs=1) and timing["gap_p99_ms"] < 40, timing
    assert alone.emergency_stop()["stopped"]
    assert wait(lambda: alone.latest()["latched"] == "operator" and alone.latest()["throttle"] == 0.0, 0.5)
    assert not alone.vehicle.request("drive_route", waypoints=[[0, 0], [9, 0]])["accepted"]
    with pytest.raises(PermissionError):
        alone.clear_emergency_stop()
    assert alone.clear_emergency_stop(operator_confirmed=True)["cleared"]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGSTOP])
def test_dead_or_frozen_vehicle_process_is_noticed(alone, how):
    os.kill(alone.vehicle.info["pid"], how)
    assert wait(lambda: alone.vehicle.failure, 3.0)
    assert wait(lambda: alone.latest().get("latched"), 1.0) and not alone.vehicle.alive
    with pytest.raises(RoboCarError):
        alone.vehicle.request("health")


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX process handling")
def test_vehicle_process_ends_when_the_slai_side_dies(tmp_path):
    script = ("import os, sys, time\nsys.path.insert(0, sys.argv[1])\n"
              "if __name__ == '__main__':\n"
              "    from applications.RoboCar.robocar import RoboCar\n"
              "    car = RoboCar(simulate=True, data_dir=sys.argv[2]); car.start(agents=False)\n"
              "    print(car.vehicle.info['pid'], flush=True); os._exit(1)\n")
    (tmp_path / "host.py").write_text(script)
    done = subprocess.run([sys.executable, str(tmp_path / "host.py"), str(ROOT), str(tmp_path)], capture_output=True, text=True, timeout=60)
    pid = int(done.stdout.split()[-1])

    def gone():
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return True
        return state == "Z"

    assert wait(gone, 3.0)


def test_neutral_is_written_by_whoever_is_left(monkeypatch):
    writes, closed = [], []
    bus = types.SimpleNamespace(write_i2c_block_data=lambda a, r, d: writes.append((r, bytes(d))), read_i2c_block_data=lambda a, r, n: [0] * n, close=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=lambda n: bus))
    write_neutral(VehicleSpec(load_config(), load_hardware().data, False))
    off = [d[2] | d[3] << 8 for r, d in writes if r in (6, 10) and len(d) == 4]
    assert off and all(v == pytest.approx(307, abs=2) for v in off) and closed                # 1500 us of 20 ms in 4096 steps


def test_physical_start_without_hardware_fails_and_simulates_nothing(tmp_path):
    car = RoboCar(data_dir=tmp_path)
    with pytest.raises(RoboCarError):
        car.start(agents=False)
    assert not car.latest()


# --------------------------------------------------------------------------------------------------------------------------- SLAI agents
def test_only_an_open_mission_and_a_known_route_can_drive(room):
    execution, now = room.agent("execution"), time.time()

    def task(route):
        return {"id": "test-1", "name": "test", "goal_type": "robot_control", "timeout": 10, "deadline": now + 100, "action_sequence": [{"name": "drive_route", "route_id": route}]}

    def attempt(route, context):
        try:
            return perform_once(execution, task(route), context)
        except Exception as exc:                                                          # noqa: BLE001 - a refusal may be an exception or a failed result
            return {"status": "failed", "reason": str(exc)}

    wait(lambda: room.vehicle.request("health")["refusal"] is None, 3)
    route = room.adapter.authorize([[0, 0], [1, 0]], max_speed_mps=0.3, timeout_s=5)
    for context in (None, object()):
        assert attempt(route, context)["status"] != "completed"
    mission = room.authority.open_mission()
    try:
        assert attempt("0" * 32, mission)["status"] != "completed"
    finally:
        room.authority.close_mission()
    assert room.vehicle.request("simulation")["x"] == 0.0 and room.adapter.outcome is None
    expired = room.adapter.authorize([[0, 0], [1, 0]], max_speed_mps=0.3, timeout_s=5, valid_s=0.0)
    with pytest.raises(RoboCarError):
        room.adapter.drive_route(expired)


def test_rehearsal_refuses_what_would_touch_and_reasoning_slows_down(room):
    import numpy as np

    pose, wall = {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma_m": 0.02}, np.array([[1.0, y] for y in np.arange(-0.3, 0.3, 0.05)])
    assert room.rehearsal.run([[0, 0], [2, 0]], pose, wall, max_speed_mps=0.5, cell_m=0.05)["success"] == 0.0
    assert room.rehearsal.run([[0, 0], [2, 0]], pose, wall + [0, 1.0], max_speed_mps=0.5, cell_m=0.05)["success"] == 1.0
    health, snapshot = room.vehicle.request("health"), {**room.latest(), "front_sensors": 2}
    assess = lambda s, **kw: room.judgement.assess(health, s, **{"tolerance_m": 0.3, "attempts": 1, "last_status": "", **kw})                # noqa: E731
    assert assess(snapshot)["speed_factor"] == 1.0
    assert assess({**snapshot, "front_sensors": 1})["speed_factor"] == 0.5
    assert assess(snapshot, last_status="blocked")["extra_clearance_m"] > 0
    assert not assess({**snapshot, "front_sensors": 0})["possible"]


def test_mission_around_unknown_furniture(room):
    result = room.mission([[4.3, 0.0]])
    truth = room.vehicle.request("simulation")
    assert result["succeeded"], json.dumps(result, default=str)
    leg = result["legs"][0]
    assert leg["attempts"] >= 2 and leg["drives"][-1]["status"] == "reached"                 # the cupboard was not on the map at first
    assert truth["contacts"] == 0 and truth["min_clearance_m"] > 0.05
    assert ((truth["x"] - 4.3) ** 2 + (truth["y"]) ** 2) ** 0.5 < 0.3
    assert room.shared_memory.get("robocar:world_state")["pose"]
    commands = room.agent("execution")                                                       # and it really went through the Execution agent
    assert commands is not None and (room.data_dir / "commands.sqlite").stat().st_size > 0


def test_emergency_stop_ends_a_running_mission(room):
    result = {}
    worker = threading.Thread(target=lambda: result.update(room.mission([[2.8, -1.6]])))
    worker.start()
    try:
        if wait(lambda: room.latest()["throttle"] > 0, 10):
            started = time.monotonic()
            assert room.emergency_stop("test")["stopped"]
            took = time.monotonic() - started
            assert took < 0.1, took
            assert wait(lambda: room.latest()["throttle"] == 0.0, 0.3)
        else:
            pytest.fail(f"the mission did not start driving: {result}")
    finally:
        worker.join(30)
    assert not worker.is_alive() and result["succeeded"] is False
    refused = room.mission([[2.8, -1.6]])
    assert not refused["succeeded"] and "test" in refused["legs"][0]["reason"]
    assert room.clear_emergency_stop(operator_confirmed=True)["cleared"]


def test_learning_keeps_an_improvement_and_takes_back_a_mistake(tmp_path):
    with RoboCar(simulate=True, simulation={"walls": HALL}, data_dir=tmp_path,
                 overrides={"speed": {"feedforward": 0.0, "kp": 0.5, "ki": 0.1}, "mapping": {"size_m": 26.0}}) as car:
        assert car.tune()["step"] == "identify"                                              # nothing driven, nothing learned
        assert car.mission([[4.0, 0.0]], speed_steps=True)["succeeded"]
        learned = car.tune()
        assert learned["changed"], learned
        plant = learned["plant"]
        assert plant["gain_mps_per_throttle"] == pytest.approx(2.5, rel=0.08) and plant["tau_s"] == pytest.approx(0.30, rel=0.15)      # the simulator's true values
        assert car.mission([[7.9, 0.0]], speed_steps=True)["succeeded"]
        trial = car.last_trial
        assert trial["kept"] and trial["after"] < 0.7 * trial["before"], trial

        good = {n: car._get(n) for n in learned["values"]}                                   # now a change that is worse in reality than on paper
        record = car.adaptation.propose(parameter="speed.feedforward", current_value=good["speed.feedforward"], proposed_value=0.0, evidence_samples=1000, confidence=0.95,
                                        source="test", reason="wrong on purpose")
        record = car.adaptation.safety_approve(record.proposal.proposal_id, car.agent("safety").validate_action)
        record = car.adaptation.apply(record.proposal.proposal_id, getter=car._get, setter=car._set)
        assert car._get("speed.feedforward") == 0.0, record
        car._trial = {"records": [record], "before": trial["after"], "length_m": 3.9}
        assert car.mission([[11.8, 0.0]], speed_steps=True)["succeeded"]
        assert car.last_trial["kept"] is False
        assert {n: car._get(n) for n in good} == good


# ---------------------------------------------------------------------------------------------------------------------- the command line
def command(*args, **kw):
    return subprocess.run([sys.executable, "-m", "applications.RoboCar", *args], cwd=ROOT, capture_output=True, text=True, timeout=200, **kw)


def test_command_line_check_export_and_errors(tmp_path):
    done = command("--check", "--simulate", "--no-agents")
    assert done.returncode == 0 and "no pin, bus, address or channel conflict" in done.stdout, done.stdout + done.stderr
    assert command("--export-firmware", str(tmp_path / "pico")).returncode == 0 and (tmp_path / "pico" / "rc_pins.py").is_file()
    physical = command("--check", "--no-agents", "--port", str(tmp_path / "missing"))
    assert physical.returncode == 1 and "safety.stop_margin_m" in physical.stdout and "Emergency stop" in physical.stdout
    wrong = command("--simulate", "--no-agents", "--profile", "radio")
    assert wrong.returncode == 1 and "link.profile" in wrong.stderr


def test_command_line_drives_in_simulation(tmp_path):
    done = command("--simulate", "--goal", "1.0,0", "--data-dir", str(tmp_path))
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert '"succeeded": true' in done.stdout


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
def test_command_line_ends_in_order(tmp_path):
    process = subprocess.Popen([sys.executable, "-m", "applications.RoboCar", "--simulate", "--no-agents", "--health-interval", "1", "--data-dir", str(tmp_path)], cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(4)
    process.send_signal(signal.SIGTERM)
    out, err = process.communicate(timeout=15)
    assert process.returncode == 0 and "at neutral and supervised" in out and '"health"' in out, out[-2000:] + err[-2000:]
