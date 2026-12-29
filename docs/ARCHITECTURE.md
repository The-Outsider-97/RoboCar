# Architecture

## Two processes and a Pico

```mermaid
flowchart LR
  subgraph A["SLAI side (seconds, ~800 MB)"]
    M[mission] --> L["AutonomousControlLoop<br>reason, plan, authorize, execute, evaluate"]
  end
  subgraph V["Vehicle process (50 Hz, no agent)"]
    E[estimate] --> S[stop switch, watchdog] --> D[drive one route segment] --> N[lights, snapshot]
  end
  subgraph P["Pico (interrupts, 50 Hz frames)"]
    F[sensors, light patterns]
  end
  L -- "one authorized route, or stop" --> V
  V -- "snapshot, 20 a second" --> A
  P -- "checksummed frames" --> V
  V -- "lights, keep-alive" --> P
  V -- PCA9685 --> X[ESC, steering]
  Z[stop switch, GPIO23] --> V
```

The SLAI side never steers. It hands over a route that was planned, rehearsed and authorized; the vehicle process drives it and reports how it
ended. Agents may take as long as they need, because nothing they do is inside the control loop.

| If this fails | then |
| --- | --- |
| an agent, or a stage of the loop | the segment is stopped, the Handler agent records it, the mission ends; the car stands |
| the SLAI process | the vehicle process sees the closed pipe, writes neutral and ends |
| the vehicle process | the SLAI side notices within 1 s, ends it and writes neutral itself, because a PCA9685 keeps its last pulse |
| both at once | the service runs `--neutral` ([OPERATION.md](OPERATION.md)) |
| the Pi, or power to the PCA9685 | the ESC loses its signal and must cut the motor: test this on the bench |
| the Pico, or its cable | no frame for 0.25 s: neutral, latched |

## One tick of the vehicle process

1. **Read** what arrived. Every line carries a CRC-32; a damaged line is dropped and counted.
2. **Estimate** (`localization.py`). A Kalman filter for position, heading, gyro bias and the error of the wheel's diameter, with SLAI Control's
   update step. Gravity is measured at rest, so the IMU may be mounted at any angle. While the car stands, the gyro reading is the bias.
3. **Check** the stop switch, tipping over, the age of the frames, and the loop's own delay. Any of them stops and latches; a person has to
   clear it (`clear_emergency_stop(operator_confirmed=True)`), and clearing does not start the car.
4. **Drive.** Pure pursuit towards a point interpolated on the route. The speed is the smallest of: the configured maximum, what the next bend
   allows, what the goal allows, and the speed from which the car still stops `stop_margin_m` before the nearest thing in front. Feedforward plus
   PI turns it into throttle. Nothing below neutral is sent while `reverse_enabled` is false.
5. **Show** the lights and publish a snapshot.

### What each sensor is used for

| Sensor | Used for | When it is missing |
| --- | --- | --- |
| Front ultrasonic and time-of-flight | speed limit and map; the nearer of the two counts | one missing: 0.15 m/s; both missing: no driving |
| Rear ultrasonic | map, rear warning light | nothing depends on it, because the car only drives forward |
| Hall sensor on the wheel | distance and speed, from the times of the ticks | the route ends |
| Gyro and accelerometer | heading, tipping over | heading from the steering angle, half speed |
| Magnetometer | floor magnets at known places correct the position. It is no compass: one step is 98 uT, the Earth's field about 50 uT | nothing |
| GNSS | limits drift outdoors, after about 8 m of driving have aligned the frames. Metres of error: no help indoors | nothing |

"Nothing in range" and "not measured" are different values everywhere. Neither is ever replaced by a default.

## One leg of a mission

`modules/slai_autonomy.py` gives SLAI's `AutonomousControlLoop` five stages.

| Stage | Agent | Contribution |
| --- | --- | --- |
| reason | Reasoning | rules over the car's condition: half speed, more distance, or not at all |
| plan | Spatial | occupancy grid and path search; RoboCar makes the path drivable for a car that cannot turn on the spot |
| plan | Planning | checks and schedules the drive |
| authorize | Simulation | drives the route 20 times in a model with varied errors; fewer than 70 % arrivals refuse it |
| authorize | Safety | approves or refuses the action |
| execute | Execution | runs `drive_route` through its command gateway. The command carries the id of the authorized route, usable once, for 10 s |
| evaluate | Observability | arrival and KPIs are measured; the agent records events and stage times |
| after a failure | Handler | recovery. The only recovery offered is to stand still |
| between legs | Prediction | will the position error reach its limit during the next leg? Then half speed |

When the map shows something on the route, the drive ends early, while there is still room, and the next cycle plans around it. The car sees only a
narrow strip ahead, so it first tries routes with more distance than the map asks for.

SLAI's shared memory gets the world state (`robocar:world_state`) five times a second, for other SLAI components. RoboCar reads nothing
back from it.

Agents that are deliberately not used: Perception (no camera confirmed, and no model for this task), Knowledge, Learning and the language agents.
They would load the Pi without contributing to driving.

## Learning

`tune()` changes three numbers: feedforward, kp and ki of the speed loop. Each step can end it, and then nothing changes.

1. **Identify.** The Control agent fits the drive model to a logged drive and checks it on the part of the log it has not seen.
2. **Tune.** Feedforward follows from the measured gain; the Optimization agent finds kp and ki in simulation, with 30 % more or less motor gain.
3. **Compare.** The Evaluation agent compares old and new on runs the search has not seen. The error must fall by a tenth at least.
4. **Propose and apply.** `AdaptationGuard` checks range, step size, samples and confidence, the Safety agent approves, and only a standing
   car takes the values.
5. **Judge.** The next comparable drive decides: a larger speed error than before restores the old values.

`adaptation.rules` is empty as delivered, so nothing is learned on the vehicle until you allow it. Learned values live until the program ends;
copy them into `rc_configs.yaml` to keep them. Safety limits are not tunable.

## Measured

On a desktop-class CPU in simulation, 29 December 2026; "before" is commit 6453d10. A Raspberry Pi 5 will be slower and has not been measured.

| | Before | Now |
| --- | --- | --- |
| Start against SLAI v2.5 | fails: `PermissionError: runtime registration disabled` | 9 to 11 s with agents, 0.8 s without |
| Wheel speed error at a steady 0.3 m/s (RMS) | 0.071 m/s | below 0.001 m/s with exact tick times |
| Distance to the route at 0.5 m/s, sparse waypoints (RMS / max) | 0.60 / 1.35 m | 0.02 / 0.08 m |
| The same with a waypoint every 5 cm | 0.016 / 0.074 m | 0.02 / 0.08 m |
| Decision whether a control step is safe | about 100 ms (Safety agent in each step) | 0.0012 ms (local rule); the agent decides once per route |
| Control period 20 ms: 99th percentile | not measured (no such loop) | 20.2 ms |
| Work per tick, median / 99 % | - | 0.29 / 0.55 ms |
| Vehicle process | none, everything in one process | 75 MB, 8 % of one core including the simulator |
| Request to stop, answered | - | 13 ms median, 14 ms 99 % |
| 10 missions with 3 goals in the demo room, different noise | cannot run | 30 of 30 goals reached, no contact, smallest gap 0.20 m |

## Files RoboCar writes

`commands.sqlite`, the journal of dispatched commands, in the application's data folder (`--data-dir`). The Execution agent's queue and checkpoints
live in memory for the run, not in SLAI's own, so a power cut cannot leave a damaged file or an old task behind.

## The design study

`--design-study` covers P0 and the traceability part of P1 of the morphology report: bounded candidates, the same course and controller for each,
feasibility gates, repeated seeds, a Pareto front (SLAI Optimization) and a JSON file with every run. What needs unknown data (centre of gravity, motor, ESC
and battery limits) is listed as *not evaluated* and never as passed. P2 (reconfigurable chassis) does not apply to this vehicle.
