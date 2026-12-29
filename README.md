# RoboCar

An Ackermann-steered RC car with a Raspberry Pi 5, a Raspberry Pi Pico H and SLAI's agents. The agents decide *where* to drive and whether a
route may be driven. A separate deterministic process steers, brakes and stops, and needs none of them.

RoboCar is an SLAI application: it lives in `SLAI/applications/RoboCar/`, has its own Git repository, and uses SLAI's agents and
`applications/tools` instead of copies.

```bash
cd SLAI/applications
git clone https://github.com/The-Outsider-97/RoboCar.git
cd ..                                                              # every command below runs in the SLAI folder
python -m pip install -r applications/RoboCar/requirements.txt     # in SLAI's Python environment (3.10 to 3.12)

python -m applications.RoboCar --check --simulate                  # is this machine ready?
python -m applications.RoboCar --simulate --goal 4.3,0             # drive around furniture in the simulated room
```

Starting RoboCar never moves the car. Only `--goal` and `--pulse` do.

## State of the vehicle

The software runs and is tested in simulation, down to the registers of the Pico's sensors. **It has not driven this vehicle yet.** On the
vehicle it refuses routes until these are done, and `--check` lists what is open:

1. Confirm the open wiring questions, above all the emergency-stop switch: [docs/HARDWARE.md](docs/HARDWARE.md)
2. Install the Pico firmware and the service: [docs/OPERATION.md](docs/OPERATION.md)
3. Measure five safety values: [docs/CALIBRATION.md](docs/CALIBRATION.md)

## Commands

| Command (after `python -m applications.RoboCar`) | What it does |
| --- | --- |
| `--check [--simulate] [--no-agents]` | Python, packages, wiring conflicts, firmware pin file, calibration, ports, agents. Touches no hardware. |
| (nothing) | Neutral, supervised, health report every 5 s (`--health-interval`). Ctrl+C ends it. |
| `--goal X,Y` (repeatable) | Drive there. Metres in the frame of the start: x ahead, y to the left. |
| `--goal ... --speed-steps --tune` | Drive with changing speed, then learn the speed loop from it, inside `adaptation.rules`. |
| `--pulse THROTTLE,STEERING,SECONDS` | One bounded bench command, for calibration. |
| `--no-agents` | Sensors, lights, emergency stop and pulses without SLAI's agents. |
| `--export-firmware DIR` | The Pico's files for the wiring in `configs/hardware.yaml`. |
| `--neutral` | Write neutral and end. For the service's stop command. |
| `--design-study FILE` | Compare wheelbase, width and wheel size in the simulator. |

## Layout

| Path | Content |
| --- | --- |
| `configs/hardware.yaml` | Every pin, address and channel, each with a status: confirmed, repository, unconfirmed, absent. The only place for wiring. |
| `configs/rc_configs.yaml` | Behaviour and limits. `null` means "not measured yet". |
| `firmware/pico/` | MicroPython for the Pico. `rc_protocol.py` is the same file on both ends of the link. |
| `main_sensor.py`, `motion_controller.py`, `wheel_encoder.py`, `hardware/` | The link, the actuators, the wheel sensor, the drivers. |
| `modules/vehicle_core.py`, `vehicle_process.py`, `localization.py`, `trajectory_control.py`, `local_safety.py`, `watchdog.py` | The deterministic car. |
| `robocar.py`, `modules/slai_*.py`, `mapping.py`, `intelligence.py`, `adaptation_guard.py` | SLAI around it. |
| `modules/simulation.py` | The simulated car. Used only with `--simulate` and in tests. |
| `tests/` | `test_vehicle.py` (seconds, virtual clock) and `test_slai.py` (two minutes, real agents). |

How the parts work together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tests

```bash
python -m pytest applications/RoboCar/tests -q
```

With `ROBOCAR_MICROPYTHON_MJS` set to `micropython.mjs` of the npm package `@micropython/micropython-webassembly-pyscript`, the firmware test
also runs on real MicroPython.
