"""The deterministic car: configuration, wiring, link, firmware, estimation, control, safety and faults. No SLAI agent, no real time."""
import copy
import json
import math
import os
import random
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from applications.RoboCar.firmware.pico import rc_protocol as proto
from applications.RoboCar.hardware import hardware_map as hm
from applications.RoboCar.hardware.gnss import GNSSFix, parse_nmea_sentence
from applications.RoboCar.main_sensor import CLEAR, LightingMode, SensorBus, VehicleLights, parse_sensor_frame
from applications.RoboCar.modules.local_safety import LocalSafety, Ranges
from applications.RoboCar.modules.simulation import box
from applications.RoboCar.motion_controller import MotionController, SpeedController
from applications.RoboCar.utils.config import load_config, missing_calibration
from applications.RoboCar.utils.rc_errors import CommunicationError, ConfigurationError, GNSSProtocolError, HardwareError
from applications.RoboCar.wheel_encoder import WheelEncoder

APP = Path(__file__).resolve().parents[1]
STRAIGHT = [(0, 0), (4, 0)]


# ------------------------------------------------------------------------------------------------------------------------ configuration
def test_shipped_configuration_loads_and_asks_for_calibration():
    physical = load_config()
    assert missing_calibration(physical) == ["safety.max_speed_mps", "safety.stop_margin_m", "safety.max_deceleration_mps2", "safety.reaction_time_s", "safety.calibrated"]
    assert physical["adaptation"]["rules"] == {} and physical["motion"]["reverse_enabled"] is False
    assert missing_calibration(load_config(simulate=True)) == []


@pytest.mark.parametrize("change", [{"speed": {"kpp": 1.0}}, {"speeed": {}}, {"control": {"rate_hz": 50.5}}, {"safety": {"stop_margin_m": -1}}, {"speed": {"kp": float("nan")}},
                                    {"motion": {"esc_neutral_us": 2100}}, {"power": {"v_critical": 9.0}}, {"vehicle": {"wheelbase_m": None}},
                                    {"localization": {"magnetic_markers": [[1]]}}, {"motion": {"reverse_enabled": 1}}])
def test_wrong_settings_are_named(change):
    with pytest.raises(ConfigurationError) as error:
        load_config(overrides=change)
    section = next(iter(change))
    assert section in str(error.value)


# ------------------------------------------------------------------------------------------------------------------------------ wiring
OWNER = {"pico": {"link_tx": (0, 1), "link_rx": (1, 2), "led_front_yellow": (2, 4), "led_rear_yellow": (22, 29), "led_white": (16, 21), "led_red": (18, 24), "imu_int": (17, 22)},
         "pi5": {"link_rx": (15, 10), "link_tx": (14, 8)}}


def test_wiring_file_is_the_owners_wiring_and_has_no_conflict():
    hw = hm.load_hardware()
    for board, pins in OWNER.items():
        for name, (gpio, header) in pins.items():
            spec = hw.data[board][name]
            assert (spec["gpio"], spec["pin"], spec["status"]) == (gpio, header, "confirmed"), name
    assert hw.data["devices"]["lidar"]["status"] == "absent"
    assert hw.data["devices"]["magnetometer"]["via"] == "imu"
    findings = hm.validate(hw)
    assert not [f for f in findings if f.status == "error"]
    unconfirmed = next(f.detail for f in findings if f.name == "Unconfirmed hardware")
    for name in ("camera", "e_stop", "battery_sense", "pico.i2c0_sda", "pico.tof_xshut", "pico.tof_gpio1"):
        assert name in unconfirmed


def _changed(change):
    data = copy.deepcopy(hm.load_hardware().data)
    change(data)
    return {f.name for f in hm.validate(hm.HardwareMap(data)) if f.status == "error"}


@pytest.mark.parametrize("change, where", [
    (lambda d: d["pico"]["hall"].update(gpio=2, pin=4), "pico.hall"),                                    # pin used twice
    (lambda d: d["pico"]["hall"].update(pin=18), "pico.hall"),                                           # GPIO and header pin disagree
    (lambda d: d["pico"]["hall"].update(gpio=23, pin=30), "pico.hall"),                                  # not on the header
    (lambda d: d["pico"]["i2c1_sda"].update(gpio=12, pin=16), "pico.i2c1_sda"),                          # pin of the other I2C controller
    (lambda d: d["devices"]["tof"].update(bus="pico.i2c0", address=0x68), "tof"),                        # same address as the IMU
    (lambda d: d["devices"]["esc"].update(pwm_channel=1), "steering_servo"),                             # one PWM channel for two devices
    (lambda d: d["devices"]["esc"].update(pwm_channel=16), "esc")])
def test_wiring_conflicts_are_found(change, where):
    assert where in _changed(change)


def test_moving_the_gnss_to_uart1_conflicts_with_an_imu_on_gp4():
    data = copy.deepcopy(hm.load_hardware(profile="gnss_uart1").data)
    assert not [f for f in hm.validate(hm.HardwareMap(data)) if f.status == "error"]
    data["pico"]["i2c0_sda"].update(gpio=4, pin=6)
    assert [f.name for f in hm.validate(hm.HardwareMap(data)) if f.status == "error"] == ["Pico link"]


def test_firmware_pins_come_from_the_wiring_file(tmp_path):
    hw = hm.load_hardware()
    assert (hm.FIRMWARE_DIR / "rc_pins.py").read_text(encoding="utf-8") == hm.pin_file(hw), "run --export-firmware and commit rc_pins.py"
    written = {p.name for p in hm.export_firmware(hw, tmp_path)}
    assert written == {"main.py", "rc_app.py", "rc_lights.py", "rc_pins.py", "rc_protocol.py", "rc_sensors.py"}
    pins = runpy.run_path(str(tmp_path / "rc_pins.py"))
    assert pins["LEDS"] == {"white": 16, "red": 18, "front": 2, "rear": 22} and pins["TOF_XSHUT"] is None     # unconfirmed: never driven
    data = copy.deepcopy(hw.data)
    data["pico"]["hall"].update(gpio=12, pin=16)
    assert hm.HardwareMap(data).pinmap_hash() != hw.pinmap_hash()


# ---------------------------------------------------------------------------------------------------------------------------- protocol
def test_damaged_lines_are_never_accepted():
    frame = {"k": "s", "q": 1, "m": 20, "f": 812, "fa": 3}
    line = proto.encode(frame)
    assert proto.decode(line) == frame
    rng = random.Random(1)
    for _ in range(3000):
        damaged = bytearray(line)
        for _ in range(rng.randint(1, 3)):
            damaged[rng.randrange(len(line) - 1)] ^= 1 << rng.randrange(8)
        got = proto.decode(bytes(damaged))
        assert got is None or got == frame
    assert proto.decode(line[: len(line) // 2]) is None and proto.decode(b"") is None and proto.decode(b"[1]*00000000") is None


def test_line_buffer_joins_pieces_and_drops_endless_lines():
    buffer, line = proto.LineBuffer(), proto.encode({"k": "p", "q": 1})
    assert buffer.feed(line[:5]) == [] and [proto.decode(x) for x in buffer.feed(line[5:] + line)] == [{"k": "p", "q": 1}] * 2
    assert buffer.feed(b"x" * 1000) == [] and buffer.dropped == 1


def test_missing_and_clear_are_different_and_nothing_gets_a_default():
    r = parse_sensor_frame({"k": "s", "q": 1, "m": 20, "f": -1, "fa": 3, "z": "7", "za": 1, "a": [0, 0], "g": None}, 5.0)
    assert r.front_m == CLEAR and r.tof_m is None and r.rear_m is None and r.accel is None and r.gyro is None and r.ticks is None
    assert parse_sensor_frame({"k": "s", "m": 20}, 5.0) is None and parse_sensor_frame({"k": "s", "q": True, "m": 20}, 5.0) is None


# ---------------------------------------------------------------------------------------------------------------------------- firmware
FIRMWARE_SCRIPT = r"""
import sys
import pico_board
import rc_protocol as proto

def sent(uart):
    data = b"".join(uart.sent)
    uart.sent = []
    return [f for f in (proto.decode(l) for l in data.split(b"\n")) if f], len(data)

def fresh(profile=None, **board):
    b = pico_board.Board(**board).install()
    for name in ("rc_app", "rc_sensors", "rc_lights"):
        sys.modules.pop(name, None)
    import rc_pins
    rc_pins.PROFILE = profile or "uart0_shared"
    rc_pins.GNSS_UART = None if profile == "gnss_isolated" else (0, 0, 1)
    import rc_app
    return b, rc_app.App()

# everything answers: units, ages, wheel ticks from the interrupt, bypass on, XSHUT and GPIO1 untouched, room on the shared wire
b, app = fresh()
uart = b.uarts[0]
assert uart.bauds == [115200, 9600, 115200] and uart.sent[0].startswith(b"$PCAS01,5*"), (uart.bauds, uart.sent)
sent(uart)
b.wheel(20, 20000)
b.run(app, 1000)
frames, size = sent(uart)
s = [f for f in frames if f["k"] == "s"]
h = [f for f in frames if f["k"] == "h"]
assert 45 <= len(s) <= 51, len(s)
assert s[-1]["a"] == [0, 0, 9807] and abs(s[-1]["g"][2] - 1745) <= 1, s[-1]
assert s[-1]["e"] == 20 and s[-1]["p"] == 20000 and s[-1]["pa"] > 500000, s[-1]
assert abs(s[-1]["f"] - 1200) <= 3 and s[-1]["fa"] <= 90 and s[-1]["r"] == -1 and s[-1]["z"] == 750, s[-1]
assert [f["b"] for f in s if "b" in f][-1] == [980, -1960, 29400]
assert set(h[-1]["dev"].values()) == {"ok"} and h[-1]["i2c0"] == [8, 9] and h[-1]["host"] is None, h[-1]
assert size < 0.8 * 11520, size
assert b.mag.config is not None and sum(bin(x).count("1") for x in b.mag.config) % 2 == 1
assert 26 not in b.modes and 27 not in b.modes
assert b.leds[16] == 65535 and b.leds[18] == 65535 and b.leds[2] == 0 and b.leds[22] == 0

# GNSS sentences share the wire; only the useful ones are passed on
uart.waiting = b"$GNGGA,1*00\r\n$GPGSV,2*00\r\n$GNRMC,3*00\r\n"
b.run(app, 5)
assert [f["s"] for f in sent(uart)[0] if f["k"] == "n"] == ["GNGGA,1*00", "GNRMC,3*00"]

# a sensor that dies is reported missing, the others go on, and it comes back by itself
b.imu.dead = True
b.tof.dead = True
b.silent_sonar.add(10)
b.run(app, 1000)
frames, _ = sent(uart)
last = [f for f in frames if f["k"] == "s"][-1]
assert last["a"] is None and last["g"] is None and last["za"] > 800 and last["fa"] > 800 and last["ra"] < 200, last
state = [f for f in frames if f["k"] == "h"][-1]
assert state["dev"]["imu"] != "ok" and state["dev"]["tof"] != "ok" and state["dev"]["sonar_front"] != "ok" and state["dev"]["sonar_rear"] == "ok", state
b.imu.dead = b.tof.dead = False
b.silent_sonar.clear()
b.run(app, 3000)
frames, _ = sent(uart)
last = [f for f in frames if f["k"] == "s"][-1]
assert last["a"] == [0, 0, 9807] and last["za"] < 60 and last["fa"] < 100 and any("b" in f for f in frames), last

# no target for the laser is -1, a sigma failure is not a distance
b.tof.status = 1
b.run(app, 100)
assert [f for f in sent(uart)[0] if f["k"] == "s"][-1]["z"] == -1

# the other wiring of the IMU is found and reported; lights obey the host, and fall back when it goes silent
b, app = fresh("gnss_isolated", imu_pins=(4, 5))
uart = b.uarts[0]
b.run(app, 600)
assert [f for f in sent(uart)[0] if f["k"] == "h"][-1]["i2c0"] == [4, 5]
uart.waiting = proto.encode({"k": "l", "q": 1, "w": 0, "r": 1, "f": [3, 0, 0], "b": [0, 0, 0], "d": 0})
b.run(app, 300)
assert (b.leds[16], b.leds[18], b.leds[2], b.leds[22]) == (0, 65535, 65535, 0), b.leds
seen = set()
for _ in range(30):
    b.run(app, 100)
    seen.add((b.leds[16], b.leds[2] > 0, b.leds[22] > 0))
assert (65535, True, True) in seen and (65535, False, False) in seen, seen

# an old tick must not become a new one when the microsecond counter wraps
b.wheel(2, 5000)
b.run(app, 100)
b.run(app, 6000)
b.us += pico_board.Board.WRAP - 6100000
b.advance(1000)
assert app.wheel.read()[2] == 5000000
print("firmware ok on", sys.implementation.name)
"""


@pytest.fixture
def pico_folder(tmp_path):
    hm.export_firmware(hm.load_hardware(), tmp_path)
    shutil.copy(APP / "tests" / "pico_board.py", tmp_path)
    (tmp_path / "check.py").write_text(FIRMWARE_SCRIPT, encoding="utf-8")
    return tmp_path


def test_firmware_on_register_level_devices(pico_folder):
    done = subprocess.run([sys.executable, str(pico_folder / "check.py")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.skipif(not os.environ.get("ROBOCAR_MICROPYTHON_MJS"), reason="set ROBOCAR_MICROPYTHON_MJS to micropython.mjs of the npm package @micropython/micropython-webassembly-pyscript")
def test_firmware_on_real_micropython(pico_folder):
    script = """
import fs from "fs"; import { pathToFileURL } from "url";
const [mjs, dir] = process.argv.slice(2);
const { loadMicroPython } = await import(pathToFileURL(mjs).href);
const mp = await loadMicroPython({ heapsize: 4 * 1024 * 1024, stdout: (t) => console.log(t), linebuffer: true });
for (const f of fs.readdirSync(dir)) if (f.endsWith(".py")) mp.FS.writeFile("/" + f, fs.readFileSync(dir + "/" + f));
mp.runPython("import sys; sys.path.append('/')");
mp.runPython(fs.readFileSync(dir + "/check.py", "utf8"));
"""
    (pico_folder / "run.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", str(pico_folder / "run.mjs"), os.environ["ROBOCAR_MICROPYTHON_MJS"], str(pico_folder)], capture_output=True, text=True, timeout=300)
    assert "firmware ok on micropython" in done.stdout, done.stdout + done.stderr


# --------------------------------------------------------------------------------------------------------------------------- actuators
class ChipBus:
    """The PCA9685's registers behind smbus2's two block calls."""

    def __init__(self):
        self.regs, self.writes, self.dead, self.closed = bytearray(256), [], False, False

    def write_i2c_block_data(self, address, register, data):
        if self.dead:
            raise OSError(121, "Remote I/O error")
        self.writes.append((address, register, bytes(data)))
        self.regs[register:register + len(data)] = bytes(data)

    def read_i2c_block_data(self, address, register, count):
        if self.dead:
            raise OSError(121, "Remote I/O error")
        return list(self.regs[register:register + count])

    def close(self):
        self.closed = True


@pytest.fixture
def chip(monkeypatch):
    bus = ChipBus()
    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=lambda number: bus))
    return bus


def _pulse_us(chip, channel):
    on_l, on_h, off_l, off_h = chip.regs[6 + 4 * channel:10 + 4 * channel]
    return ((off_l | off_h << 8) - (on_l | on_h << 8)) / 4096 * 20000


def test_pwm_board_gets_neutral_first_and_one_write_per_pulse(chip):
    from applications.RoboCar.motion_controller import PCA9685Writer

    config = load_config()
    motion = MotionController(config, PCA9685Writer(bus=1, address=0x40, frequency_hz=50), throttle_channel=0, steering_channel=1)
    assert _pulse_us(chip, 0) == pytest.approx(1500, abs=5) and _pulse_us(chip, 1) == pytest.approx(1500, abs=5)
    chip.writes.clear()
    motion.send(0.2, -0.5)
    assert len(chip.writes) == 2 and all(len(data) == 4 for _, _, data in chip.writes)                     # on and off time change together
    assert _pulse_us(chip, 0) == pytest.approx(1600, abs=5) and _pulse_us(chip, 1) == pytest.approx(1250, abs=5)
    motion.close()
    assert _pulse_us(chip, 0) == pytest.approx(1500, abs=5) and chip.closed


def test_without_a_pwm_board_there_is_no_motion_controller(monkeypatch):
    from applications.RoboCar.motion_controller import PCA9685Writer

    dead = ChipBus()
    dead.dead = True
    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=lambda number: dead))
    with pytest.raises(HardwareError):
        MotionController(load_config(), PCA9685Writer(bus=1, address=0x40, frequency_hz=50), throttle_channel=0, steering_channel=1)


def test_no_pulse_below_neutral_while_reverse_is_not_enabled(bench):
    b = bench()
    assert b.motion.pulses(0.0, 0.0) == (1500, 1500)
    with pytest.raises(Exception, match="reverse"):
        b.motion.send(-0.1, 0.0)
    with pytest.raises(Exception):
        b.motion.send(float("nan"), 0.0)
    s = SpeedController(b.config)
    assert min(s.update(0.1, 2.0, 0.02) for _ in range(100)) == 0.0


# -------------------------------------------------------------------------------------------------------------------------- estimation
def test_wheel_speed_uses_tick_times(bench):
    config = load_config(simulate=True)
    encoder, per_tick, wanted = WheelEncoder(config), WheelEncoder(config).metres_per_tick, 0.30
    seen = []
    for i in range(1, 150):
        t = i * 0.02
        ticks = int(wanted * t / per_tick)
        encoder.update(ticks, t - ticks * per_tick / wanted if ticks else None, t)
        if t > 0.5:
            seen.append(encoder.speed_mps)
    assert max(abs(v - wanted) for v in seen) < 0.02
    encoder.update(ticks, 1.0, t + 1.0)
    assert encoder.speed_mps == 0.0
    assert encoder.update(3, 0.01, 0.5) == 0.0 and encoder.resets == 1                                       # the Pico restarted: no distance


def test_imu_mounting_and_bias_do_not_turn_the_car(bench):
    b = bench(seed=3)
    b.car.gyro_bias = 0.05                                                                                  # 2.9 deg/s
    frame, tilt = b.car._sensor_frame, np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])                         # the board stands on its edge

    def mounted():
        f = frame()
        f["a"], f["g"] = ([round(v) for v in tilt @ np.array(f[k])] for k in ("a", "g"))
        return f

    b.car._sensor_frame = mounted
    b.run(3.0)
    end = b.drive([(0, 0), (3, 0), (4.5, 1.2)])
    assert end["status"] == "reached" and b.error_m < 0.08 and abs(b.core.localizer.x[3] - 0.05) < 0.01


def test_gnss_aligns_itself_and_bounds_drift(bench):
    def far(**kw):
        b = bench(walls=box(-50, -50, 50, 50), overrides={"control": {"max_lateral_accel_mps2": 3.0}, "mission": {"max_segment_s": 44}, "localization": {"gnss_uere_m": 1.0}}, seed=5, **kw)
        b.car._per_tick *= 1.08                                                                             # tyre 8 % larger than configured
        end = b.drive([(0, 0), (12, 0), (20, 3)], seconds=60, timeout_s=60)
        return b, end

    without, _ = far()
    with_gnss, _ = far(gnss_origin=(51.0, 4.0, 0.7))
    local = with_gnss.core.localizer
    assert local.gnss_yaw == pytest.approx(0.7, abs=0.25) and local.used["gnss"]
    assert with_gnss.error_m < without.error_m


def test_gnss_outliers_and_poor_fixes_are_refused(bench):
    b = bench(walls=box(-50, -50, 50, 50), gnss_origin=(51.0, 4.0, 0.0), overrides={"localization": {"gnss_uere_m": 1.0}})
    b.drive([(0, 0), (11, 0)], seconds=60)
    local = b.core.localizer
    assert local.gnss_yaw is not None
    before, rejected = local.x.copy(), local.rejected["gnss"]
    fix = dict(valid=True, latitude_deg=51.01, longitude_deg=4.0, hdop=0.9, last_sentence_type="GGA", receipt_monotonic=b.now)
    local.on_gnss(GNSSFix(**{**dict.fromkeys(GNSSFix.__dataclass_fields__), **fix}))
    assert local.rejected["gnss"] == rejected + 1 and np.allclose(local.x, before)
    local.on_gnss(GNSSFix(**{**dict.fromkeys(GNSSFix.__dataclass_fields__), **fix, "latitude_deg": 51.0, "hdop": 9.0}))
    assert np.allclose(local.x, before)
    with pytest.raises(GNSSProtocolError):
        parse_nmea_sentence("$GNGGA,1*00")


def test_floor_magnet_corrects_the_position(bench):
    kw = dict(seed=2, magnets=[(3.0, 0.0)])
    plain, marked = bench(**kw), bench(overrides={"localization": {"magnetic_markers": [[3.0, 0.0]]}}, **kw)
    for b in (plain, marked):
        b.car._per_tick *= 1.05
        b.drive([(0, 0), (4, 0)])
    assert marked.core.localizer.used["magnet"] == 1
    assert marked.error_m < 0.6 * plain.error_m
    assert marked.core.localizer.x[4] == pytest.approx(0.05, abs=0.02)                                      # and the filter has learned the wheel


# ------------------------------------------------------------------------------------------------------------------ control and safety
def test_route_is_followed(bench):
    b = bench()
    end = b.drive([(0, 0), (2, 0), (3, 1), (3, 2.2)])
    assert end["status"] == "reached" and end["cross_track_rms_m"] < 0.12 and b.car.contacts == 0
    assert math.hypot(b.car.x - 3, b.car.y - 2.2) < 0.25 and b.esc_us == 1500


def test_car_that_pulls_to_one_side_still_follows(bench):
    b = bench()
    b.car.plant.steering_offset = 0.12
    end = b.drive(STRAIGHT)
    assert end["status"] == "reached" and end["cross_track_max_m"] < 0.1


@pytest.mark.parametrize("at, moving", [(1.5, False), (2.5, True)])
def test_stops_before_an_obstacle_and_gives_up_later(bench, at, moving):
    b = bench()
    b.run(1.5)
    b.core.drive_route(STRAIGHT)
    if moving:
        b.run(20, lambda: b.car.x > at - 0.32 - 0.55)                                                       # it appears half a metre in front
    b.car.add_walls(box(at, -0.3, at + 0.1, 0.3))
    assert b.run(20, lambda: b.core.segment is None)
    assert b.core.last_segment["status"] == "blocked" and b.car.contacts == 0
    assert b.car.clearance() > 0.10


def test_speed_limit_is_the_stopping_distance():
    config = load_config(simulate=True)
    safety, s = LocalSafety(config), config["safety"]
    for distance in (0.2, 0.3, 0.5, 1.0):
        v = safety.stopping_speed(distance)
        assert v * s["reaction_time_s"] + v * v / (2 * s["max_deceleration_mps2"]) + s["stop_margin_m"] == pytest.approx(distance)
    assert safety.stopping_speed(0.1) == 0.0
    assert safety.speed_limit(Ranges(None, None, 0))[0] == 0.0                                              # not measured is not clear
    assert safety.speed_limit(Ranges(CLEAR, None, 1))[0] == s["single_front_sensor_speed_mps"]
    safety.advised_cap_mps = 99.0
    assert safety.speed_limit(Ranges(CLEAR, None, 2))[0] == s["max_speed_mps"]                              # advice never widens a limit


def test_uncalibrated_vehicle_refuses_routes_and_allows_small_pulses(bench):
    empty = {"safety": {"calibrated": False, "max_speed_mps": None, "stop_margin_m": None, "max_deceleration_mps2": None, "reaction_time_s": None}}
    b = bench(overrides=empty)
    b.run(1.5)
    refused = b.core.drive_route(STRAIGHT)
    assert not refused["accepted"] and "safety.stop_margin_m" in refused["reason"]
    assert not b.core.pulse(0.5, 0.0, 0.5)["accepted"] and not b.core.pulse(0.15, 0.0, 5.0)["accepted"] and not b.core.pulse(-0.1, 0, 0.5)["accepted"]
    assert b.core.pulse(0.15, 0.0, 0.5)["accepted"]
    b.run(3.0)
    assert b.core.last_segment["status"] == "completed" and b.car.distance > 0.05 and b.car.v == 0.0 and b.esc_us == 1500


class Switch:
    def __init__(self):
        self.on, self.broken = False, False

    def pressed(self):
        if self.broken:
            raise OSError("no pin")
        return self.on

    def close(self):
        pass


def test_physical_driving_needs_a_confirmed_stop_switch(bench):
    for switch, confirmed, allowed in ((None, False, False), (Switch(), False, False), (Switch(), True, True)):
        b = bench(estop=switch, estop_confirmed=confirmed)
        b.car.simulated = False
        b.run(1.5)
        assert b.core.drive_route(STRAIGHT)["accepted"] is allowed


@pytest.mark.parametrize("how", ["pressed", "broken"])
def test_stop_switch_acts_in_the_same_tick_and_latches(bench, how):
    switch = Switch()
    b = bench(estop=switch, estop_confirmed=True)
    b.run(1.5)
    b.core.drive_route(STRAIGHT)
    b.run(2.0)
    assert b.esc_us > 1500
    setattr(switch, "on" if how == "pressed" else "broken", True)
    b.run(0.02)
    assert b.esc_us == 1500 and b.core.latched == "emergency-stop switch"
    if how == "pressed":
        assert not b.core.clear()["cleared"]
        switch.on = False
        assert not b.core.drive_route(STRAIGHT)["accepted"]                                                 # releasing the switch is not enough
        b.run(1.0)
        assert b.core.clear()["cleared"] and b.car.v == 0.0 and b.core.segment is None
        assert b.core.drive_route(STRAIGHT)["accepted"]


# ----------------------------------------------------------------------------------------------------------------------------- faults
@pytest.mark.parametrize("fault, within_s", [("silent", 0.35), ("unplugged", 0.35), ("corrupt", 2.0)])
def test_lost_link_stops_the_car(bench, fault, within_s):
    b = bench()
    b.run(1.5)
    b.core.drive_route([(0, 0), (9, 0)])
    b.run(2.0)
    b.car.faults.add(fault)
    if fault == "corrupt":                                                                                  # some lines survive: it may go on, but only on good ones
        good = b.bus.counters["frames"]
        b.run(within_s)
        assert b.bus.counters["bad_lines"] > 20 and b.bus.counters["frames"] > good and b.car.contacts == 0
        return
    assert b.run(within_s, lambda: b.esc_us == 1500), "no neutral in time"
    b.run(within_s)
    assert b.core.latched
    b.run(2.0)
    assert not b.core.clear()["cleared"]
    b.car.faults.clear()
    b.run(3.0)
    assert b.core.latched and b.core.clear()["cleared"]                                                     # the link comes back by itself, the permission does not


def test_dead_sensors_degrade_and_do_not_invent(bench):
    b = bench()
    b.run(1.5)
    b.core.drive_route([(0, 0), (9, 0)])
    b.run(3.0)
    assert b.car.v > 0.4
    b.car.faults.add("tof")
    b.run(2.0)
    assert 0.05 < b.car.v < 0.2 and b.core.limit[1] == "one front sensor missing"
    b.car.faults.add("front_sonar")
    b.run(1.0)
    assert b.car.v == 0.0 and b.core.limit == (0.0, "no front range measurement")
    b.car.faults.clear()
    b.run(3.0)
    assert b.car.v > 0.4                                                                                    # same segment, nothing was latched


def test_drives_on_without_gyro_and_stops_without_wheel(bench):
    b = bench()
    b.run(1.5)
    b.core.drive_route([(0, 0), (4, 0.5), (8, 0)])
    b.run(2.0)
    b.car.faults.add("imu")
    b.run(2.0)
    assert b.core.localizer.used["steering_model"] and b.car.v > 0.3 and b.error_m < 0.2
    good = b.car._sensor_frame
    b.car._sensor_frame = lambda: {**good(), "e": None}
    b.run(0.1)
    assert b.core.last_segment["status"] == "failed" and b.esc_us == 1500


def test_dead_pwm_board_is_noticed_and_latched(bench):
    b = bench()
    b.run(1.5)
    b.core.drive_route(STRAIGHT)
    b.run(1.0)
    b.car.faults.add("pwm")
    b.run(0.1)
    assert b.core.latched and b.motion.fault
    assert not b.core.clear()["cleared"]
    b.car.faults.clear()
    assert b.core.clear()["cleared"]


def test_tipped_car_stops(bench):
    b = bench()
    b.run(1.5)
    b.core.drive_route(STRAIGHT)
    b.run(1.0)
    good = b.car._sensor_frame
    b.car._sensor_frame = lambda: {**good(), "a": [9810, 0, 0]}
    b.run(0.6)
    assert b.core.latched == "car tipped over" and b.esc_us == 1500


def test_late_control_loop_stops_the_drive(bench):
    b = bench()
    b.run(1.5)
    b.core.drive_route(STRAIGHT)
    b.run(1.0)
    b.now += 0.3
    b.core.tick()
    assert b.core.latched and b.esc_us == 1500


def test_link_restart_and_missing_pico():
    def absent():
        raise OSError("no such port")

    with pytest.raises(CommunicationError):
        SensorBus(absent, full_duplex=True).open()


# ----------------------------------------------------------------------------------------------------------------------------- lights
def test_yellow_lights_are_front_and_rear(bench):
    lights = VehicleLights(load_config()["lighting"], lambda: 0.0)
    assert lights.command().mode is LightingMode.OFF
    lights.drive(True)
    lights.observe(0.2, None)
    c = lights.command()
    assert c.mode is LightingMode.OBSTACLE and c.front.kind == proto.BLINK and c.rear.kind == proto.OFF
    lights.observe(CLEAR, 0.05)
    c = lights.command()
    assert c.front.kind == proto.OFF and (c.rear.low_hz, c.rear.high_hz) == (6.0, 9.0)
    lights.observe(None, None)
    lights.turn_distance_m = 0.8
    c = lights.command()
    assert c.mode is LightingMode.TURN and c.front == c.rear and c.white and c.red
    lights.park()
    assert lights.command().mode is LightingMode.PARKING


def test_shared_uart_sends_nothing_to_the_pico(bench):
    b = bench(full_duplex=False)
    b.drive(STRAIGHT)
    assert b.car.received == []
    b = bench()
    b.drive(STRAIGHT)
    kinds = {f["k"] for f in b.car.received}
    assert kinds == {"l"} or kinds == {"l", "p"}
    assert json.dumps(b.core.snapshot())                                                                    # and the report is plain data


# ------------------------------------------------------------------------------------------------------------- the physical start-up path
@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo terminal")
def test_physical_parts_open_and_drive_over_a_real_serial_port(chip, monkeypatch, tmp_path):
    """The code that runs on the Pi, with pyserial on a pseudo terminal. Behind the terminal is the simulated Pico, behind smbus2 the chip's registers;
    the car moves only by what the registers say."""
    import pty
    import time
    import tty

    from applications.RoboCar.modules.simulation import SimulatedCar
    from applications.RoboCar.modules.vehicle_process import VehicleSpec, build_core

    tool, state = tmp_path / "pinctrl", tmp_path / "pin14"
    tool.write_text(f'#!/bin/sh\nif [ "$1" = set ]; then echo "$2 $3" >> {state}; else echo " 14: ip    pn | hi // GPIO14 = input"; fi\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    switch = types.SimpleNamespace(is_active=False, close=lambda: None)
    monkeypatch.setitem(sys.modules, "gpiozero", types.SimpleNamespace(DigitalInputDevice=lambda gpio, pull_up, pin_factory: switch))
    hw = copy.deepcopy(hm.load_hardware().data)
    hw["devices"]["e_stop"]["status"] = hw["pi5"]["e_stop"]["status"] = "confirmed"
    config = load_config(simulate=True, overrides={"adaptation": {"rules": {}}})
    ours, theirs = pty.openpty()
    tty.setraw(theirs)
    os.set_blocking(ours, False)
    pico = SimulatedCar(config, walls=box(-3, -3, 12, 3), pinmap=hm.HardwareMap(hw).pinmap_hash())
    core, simulated = build_core(VehicleSpec(config, hw, False, os.ttyname(theirs)))
    assert simulated is None and state.read_text() == "14 ip\n14 ip\n" and not core.motion.simulated

    def run(seconds, until=lambda: False):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            pico._esc, pico._servo = _pulse_us(chip, 0), _pulse_us(chip, 1)
            os.write(ours, pico.read())
            core.tick()
            time.sleep(0.01)

    try:
        run(1.5)
        health = core.health()
        assert health["refusal"] is None and health["link"]["mode"] == "hardware" and not health["link"]["warnings"], health
        assert core.drive_route([(0, 0), (1.0, 0)])["accepted"]
        run(8, lambda: core.segment is None)
        assert core.last_segment["status"] == "reached" and abs(pico.x - 1.0) < 0.2, core.last_segment
        assert core.drive_route([(pico.x, pico.y), (3.0, 0)])["accepted"]
        run(0.8)
        assert _pulse_us(chip, 0) > 1510
        switch.is_active = True
        run(0.05)
        assert _pulse_us(chip, 0) == pytest.approx(1500, abs=5) and core.latched
        with pytest.raises(BlockingIOError):
            os.read(ours, 100)                                                                              # shared UART: the Pi never sent a byte
    finally:
        core.close()
        os.close(ours)
        os.close(theirs)
