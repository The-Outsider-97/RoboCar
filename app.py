"""The command line of RoboCar. Starting it never moves the car: motion needs --goal or --pulse.

    python -m applications.RoboCar --check                              is this machine ready? touches no pin
    python -m applications.RoboCar --simulate --goal 4.3,0              drive in the simulated room
    python -m applications.RoboCar                                      neutral and supervised, with a health report every 5 s
    python -m applications.RoboCar --goal 2.0,0 --goal 2.0,1.0          drive on the vehicle, once it is calibrated
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from applications.tools import slai, startup
from applications.tools.agents import AgentHub
from applications.tools.errors import AppError

HERE = Path(__file__).resolve().parent
REQUIREMENTS: tuple[tuple[startup.Requirement, bool], ...] = (              # (package, also needed for --simulate)
    (("numpy", "numpy", "1.26", "geometry and estimation"), True),
    (("PyYAML", "yaml", "6.0", "configuration"), True),
    (("scipy", "scipy", "1.11", "SLAI's estimation, imported by the control loop"), True),
    (("psutil", "psutil", "5.9", "SLAI's agent base, imported by the control loop"), True),
    (("pyserial", "serial", "3.5", "the link to the Pico"), False),
    (("smbus2", "smbus2", "0.4", "the PCA9685 on the Pi's I2C bus"), False),
    (("gpiozero", "gpiozero", "2.0", "the emergency-stop input"), False),
    (("lgpio", "lgpio", "0.2", "gpiozero on the Raspberry Pi 5"), False))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m applications.RoboCar", description="SLAI RoboCar. Starting it does not move the car; --goal and --pulse do.")
    p.add_argument("--check", action="store_true", help="report wiring, calibration, packages and agents, then end; touches no hardware")
    p.add_argument("--export-firmware", metavar="DIR", type=Path, help="write the Pico's files for the wiring in configs/hardware.yaml to DIR, then end")
    p.add_argument("--design-study", metavar="FILE", type=Path, help="compare wheelbase, width and wheel size in the simulator and write every run to FILE (JSON)")
    p.add_argument("--cg-height", type=float, metavar="M", help="height of the centre of gravity, for the roll-over limit in --design-study")
    p.add_argument("--neutral", action="store_true", help="write motor neutral and straight wheels, then end (for a service's stop command)")
    p.add_argument("--simulate", action="store_true", help="simulated car and room; no hardware is opened")
    p.add_argument("--goal", metavar="X,Y", action="append", default=[], help="drive there; metres from the start, x ahead and y to the left; may be repeated")
    p.add_argument("--speed-steps", action="store_true", help="vary the speed on the way, as --tune needs it")
    p.add_argument("--tune", action="store_true", help="after the goals: learn the speed loop from the drive, inside adaptation.rules")
    p.add_argument("--pulse", metavar="THROTTLE,STEERING,SECONDS", action="append", default=[], help="one bounded bench command, for calibration; may be repeated")
    p.add_argument("--no-agents", action="store_true", help="vehicle process only: sensors, lights, emergency stop, bench pulses")
    p.add_argument("--profile", help="link profile instead of the one in configs/hardware.yaml")
    p.add_argument("--port", help="serial port of the Pico, for example /dev/ttyACM0")
    p.add_argument("--config", help="another rc_configs.yaml")
    p.add_argument("--hardware", help="another hardware.yaml")
    p.add_argument("--data-dir", type=Path, help="where the command journal is kept")
    p.add_argument("--health-interval", type=float, default=5.0, metavar="S", help="seconds between health reports; 0 for none")
    return p


def numbers(text: str, count: int, what: str) -> list[float]:
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) != count:
        raise SystemExit(f"{what}: {count} numbers separated by commas are needed, not {text!r}")
    return values


def check(args: argparse.Namespace, root: Optional[Path]) -> list[startup.Finding]:
    Finding = startup.Finding
    out = [startup.check_python(root, "RoboCar"), startup.check_environment_marker(root, "RoboCar"), startup.check_slai(root, "RoboCar", required=True)]
    out += [startup.check_dependency(r, "RoboCar", required=simulated or not args.simulate, requirements_file=HERE / "requirements.txt")
            for r, simulated in REQUIREMENTS if simulated or not args.simulate]
    if any(f.status == "error" for f in out[2:] if f.name not in ("pyserial", "smbus2", "gpiozero", "lgpio")):
        return out                                                  # without these RoboCar's own modules cannot be imported, so nothing more can be checked
    from .hardware.hardware_map import FIRMWARE_DIR, load_hardware, pin_file, validate
    from .robocar import AGENTS, MISSION_AGENTS
    from .utils.config import load_config, missing_calibration

    hw, config = load_hardware(args.hardware, profile=args.profile), load_config(args.config, simulate=args.simulate)
    out += validate(hw)
    committed = FIRMWARE_DIR / "rc_pins.py"
    same = committed.is_file() and committed.read_text(encoding="utf-8") == pin_file(hw)
    out.append(Finding("Pico firmware", "ok" if same else "warn", f"pin file matches the wiring ({hw.pinmap_hash()})" if same else "rc_pins.py was made for another wiring",
                       "" if same else "Run --export-firmware DIR and copy the files to the Pico."))
    missing = missing_calibration(config)
    out.append(Finding("Calibration", "warn" if missing else "ok", "not measured yet: " + ", ".join(missing) if missing else "complete" + (" (simulator)" if args.simulate else ""),
                       "Routes stay refused until these are measured (docs/CALIBRATION.md)." if missing else ""))
    if not args.simulate:
        link = hw.data["link"]
        port = args.port or (link["usb_device"] if hw.profile == "usb" else link["uart_device"])
        for name, path, fix in (("I2C bus", "/dev/i2c-1", "Enable I2C: sudo raspi-config nonint do_i2c 0"),
                                ("Pico port", port, "Connect the Pico, or see docs/OPERATION.md for dtparam=uart0=on.")):
            if path != "auto":
                there = Path(path).exists()
                out.append(Finding(name, "ok" if there else "error", path if there else f"{path} does not exist", "" if there else fix))
        if not hw.confirmed("e_stop") and config["safety"]["require_e_stop_input"]:
            out.append(Finding("Emergency stop", "warn", "no confirmed stop input", "Routes stay refused until the switch was tested and pi5.e_stop is confirmed in configs/hardware.yaml."))
    if not args.no_agents:
        out += startup.check_agents(AgentHub(AGENTS), [a.key for a in AGENTS], required=MISSION_AGENTS)
    return out


def run(args: argparse.Namespace) -> int:
    from .robocar import RoboCar

    goals = [numbers(g, 2, "--goal") for g in args.goal]
    pulses = [numbers(p, 3, "--pulse") for p in args.pulse]
    if goals and args.no_agents:
        raise SystemExit("--goal needs the SLAI agents; remove --no-agents")
    ending = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: ending.set())
    car = RoboCar(config_path=args.config, hardware_path=args.hardware, profile=args.profile, port=args.port, simulate=args.simulate, data_dir=args.data_dir)
    outcome: dict[str, Any] = {"good": True}

    def work() -> None:
        try:
            for throttle, steering, seconds in pulses:
                answer = car.pulse(throttle, steering, seconds)
                report("pulse", answer)
                outcome["good"] &= answer["accepted"]
                ending.wait(seconds + 1.0)
                if ending.is_set() or not answer["accepted"]:
                    return
            if goals:
                result = car.mission(goals, speed_steps=args.speed_steps)
                report("mission", result)
                outcome["good"] &= result["succeeded"]
            if args.tune and not ending.is_set():
                report("tune", car.tune())
        except Exception as exc:                                    # noqa: BLE001 - reported, and the car is closed below
            print(f"RoboCar: {type(exc).__name__}: {exc}", file=sys.stderr)
            outcome["good"] = False

    try:
        car.start(agents=not args.no_agents)
        print(f"RoboCar is at neutral and supervised ({'simulated car' if args.simulate else 'vehicle'}, {car.vehicle.info['scheduling']} priority). Ctrl+C ends it.", flush=True)
        worker = threading.Thread(target=work, name="robocar-command", daemon=True) if goals or pulses or args.tune else None
        if worker:
            worker.start()
        due = time.monotonic()
        while not ending.is_set() and not (worker and not worker.is_alive()):
            if car.vehicle.failure:
                print(f"RoboCar: {car.vehicle.failure}", file=sys.stderr)
                return 1
            if args.health_interval > 0 and not worker and time.monotonic() >= due:
                report("health", car.health())
                due = time.monotonic() + args.health_interval
            ending.wait(0.05)
        if worker and worker.is_alive():
            car.emergency_stop("operator ended the program")
            worker.join(10.0)
        return 0 if outcome["good"] else 1
    finally:
        car.close()


def report(kind: str, value: Any) -> None:
    print(json.dumps({kind: value}, default=str, indent=2), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    root = slai.activate(slai.find_slai_root())
    try:
        if args.check:
            findings = check(args, root)
            print(startup.render(findings))
            return 1 if startup.blocking(findings) else 0
        if args.export_firmware:
            from .hardware.hardware_map import export_firmware, load_hardware

            for path in export_firmware(load_hardware(args.hardware, profile=args.profile), args.export_firmware):
                print(path)
            return 0
        if args.design_study:
            from .modules.design_study import study, summary, write
            from .utils.config import load_config

            result = study(load_config(args.config, simulate=True), cg_height_m=args.cg_height)
            write(result, args.design_study)
            print(summary(result))
            return 0
        if args.neutral:
            from .hardware.hardware_map import load_hardware
            from .modules.vehicle_process import VehicleSpec, write_neutral
            from .utils.config import load_config

            write_neutral(VehicleSpec(load_config(args.config, simulate=args.simulate), load_hardware(args.hardware).data, args.simulate))
            print("neutral written" if not args.simulate else "simulation: nothing to write")
            return 0
        return run(args)
    except (AppError, OSError, ValueError) as exc:
        print(f"RoboCar: {exc}", file=sys.stderr)
        hint = getattr(exc, "hint", "")
        if hint:
            print(f"  {hint}", file=sys.stderr)
        return 1
    except Exception as exc:                                        # noqa: BLE001
        from .utils.rc_errors import RoboCarError

        if not isinstance(exc, RoboCarError):
            raise
        print(f"RoboCar: {exc}", file=sys.stderr)
        return 1


__all__ = ["main", "run", "check"]
