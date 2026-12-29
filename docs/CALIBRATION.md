# Calibration

The car refuses routes while a safety value in `configs/rc_configs.yaml` is `null` or `safety.calibrated` is false. The numbers under `simulation:` describe the simulator. Do not copy them.

You need: the wheels off the ground for steps 1 to 3, then 5 m of the floor the car will drive on, a tape measure, and a person at the emergency stop.

`P` stands for `python -m applications.RoboCar --no-agents`.

| Step | Do this | Set this |
| --- | --- | --- |
| 1. Stop switch | `P`, press the switch, check `latched` in the report | `pi5.e_stop` and `e_stop` to `confirmed` (`hardware.yaml`) |
| 2. Neutral and direction | Calibrate the ESC by its manual with 1000/1500/2000 us. `P --pulse 0,0,0.5`: nothing turns. `P --pulse 0.05,0,0.5`, then 0.08, 0.10 ...: the wheels turn *forward* | `motion.esc_*`; `speed.dead_band`: the last throttle at which nothing turned |
| 3. Steering | `P --pulse 0,1,0.5`: wheels go to the **left**. `P --pulse 0,0,0.5`: straight. No buzzing at `1` and `-1` | `steering_inverted`, `servo_center_us`, `servo_min_us`, `servo_max_us` |
| 4. Geometry | Measure wheelbase, width, front overhang (axle to bumper). Drive a full circle at steering 1 and measure its radius R at the rear axle | `vehicle.*`; `max_steer_rad` = atan(wheelbase / R) |
| 5. Wheel | Push the car 3 m straight and compare with `travelled_m` | `wheel_diameter_m` times (3 / travelled_m) |
| 6. Braking | On the floor: `--pulse 0.15,0,1.0` and measure from where the throttle ends to where the car stands, at speed v. Repeat 5 times and take the longest distance d | `max_deceleration_mps2` = v² / (2 d) |
| 7. Reaction | Film an obstacle being put in front of the driving car; count frames until it slows. Take the longest | `reaction_time_s` |
| 8. Limits | Choose | `stop_margin_m` (at least 0.15), `max_speed_mps` (start with 0.3) |
| 9. Release | Read the values again | `safety.calibrated: true` |

A pulse is limited to `manual_max_throttle` 0.20 and one second, and is refused with an obstacle close in front.

## First routes

1. `--goal 1.0,0` with a box 3 m ahead, then with a box 0.8 m ahead: the car must stop at `stop_margin_m` or before.
2. While it drives, one test each: stop switch; pull the Pico's cable; cover both front sensors. Each time the car must stop.
3. `--goal 1.5,0.8` and measure the error at the goal. Below 0.10 m is normal over this distance.

## Speed loop

`feedforward` is the throttle per m/s. Drive about 4 m with `--goal 4,0 --speed-steps --tune` in free space. As delivered, `--tune` ends with "adaptation.rules does not allow changing"; to allow it,
copy the three `speed.*` rules from `simulation.adaptation` to `adaptation.rules` and adjust their limits. Copy the result into `speed:` afterwards.

## Floor magnets

Put a strong flat magnet where the car passes, measure its place in the car's frame, and add it to `localization.magnetic_markers`. `magnetic_marker_ut` is the change of field that counts; the default 1500 uT fits a
magnet that passes a few centimetres below the sensor. The position error after passing one is about 3 cm.
