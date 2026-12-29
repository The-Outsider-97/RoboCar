# Installation and operation on the Raspberry Pi 5

Raspberry Pi OS (64 bit), no desktop needed. Use a Python that SLAI supports (3.10 to 3.12; `--check` says so).

## Pi

```bash
sudo raspi-config nonint do_i2c 0
echo "dtparam=uart0=on" | sudo tee -a /boot/firmware/config.txt        # not with the profile usb
sudo usermod -aG i2c,gpio,dialout $USER && sudo reboot
```

- `uart0=on` puts UART0 on GPIO14/15 as `/dev/ttyAMA0`. `/dev/serial0` is the debug connector of the Pi 5, not these pins.
- With the profile `usb`, leave that line out: GPIO14 then stays an input from boot on ([HARDWARE.md](HARDWARE.md), "The GP0/GP1 conflict").
- Turn off the login console on the serial port: `sudo raspi-config nonint do_serial_cons 1`.

## Pico

1. Install MicroPython for the Pico; the firmware was tested on 1.29 (hold BOOTSEL, copy the `.uf2`).
2. ```bash
   python -m applications.RoboCar --export-firmware /tmp/pico
   pip install mpremote && mpremote cp /tmp/pico/*.py : + reset
   ```
3. Repeat step 2 after each change of `configs/hardware.yaml`. The Pico reports a hash of its pins; when it differs from the file, the health report says so.

With the profile `usb`, stop RoboCar before you use `mpremote`: both use the same port.

## Start

```bash
python -m applications.RoboCar --check          # solve every ERROR first
python -m applications.RoboCar --no-agents      # sensors only; look at the health report
python -m applications.RoboCar                  # with SLAI's agents: takes longer and about 0.8 GB
```

In the health report: `link` counts frames, lost frames and damaged lines and shows each sensor's state; `motion.fault` must be null; `refusal` says why the car would not drive.

## As a service

`/etc/systemd/system/robocar.service`

```ini
[Unit]
Description=RoboCar, neutral and supervised
After=multi-user.target

[Service]
User=pi
WorkingDirectory=/home/pi/SLAI
ExecStart=/home/pi/SLAI/.venv/bin/python -m applications.RoboCar --health-interval 60
ExecStopPost=/home/pi/SLAI/.venv/bin/python -m applications.RoboCar --neutral
Restart=on-failure
RestartSec=5
KillSignal=SIGTERM
TimeoutStopSec=15
LimitRTPRIO=30

[Install]
WantedBy=multi-user.target
```

`ExecStopPost` writes neutral after every end, also after a crash or a kill. `LimitRTPRIO` lets the control loop run with real-time priority; without it the loop
runs at normal priority and says so. The service only supervises. It does not drive.

## Stopping

| | Effect |
| --- | --- |
| Stop switch | neutral within one tick (20 ms), latched |
| Ctrl+C, `systemctl stop` | neutral, then everything ends |
| `car.emergency_stop()` in Python | neutral, latched, ends the mission |

A latched car needs `car.clear_emergency_stop(operator_confirmed=True)` or a restart. It is refused while the cause is still there.

## Troubleshooting

| Message or symptom | Cause and remedy |
| --- | --- |
| `Hardware failure in PCA9685 during initialize` | No answer on the Pi's I2C bus. `i2cdetect -y 1` must show `40`. RoboCar does not start without it, and never simulates it. |
| `Hardware failure in GPIO14 during release UART TXD` | `pinctrl` is missing (not Raspberry Pi OS?) or the pin is held by something else, usually the serial console. |
| `expected one Pico on USB, found 0` | Cable without data lines, or MicroPython is not running. Name the port with `--port`. |
| No frames, `bad_lines` rises | Wrong speed or two outputs on GP1: check the profile. After a change of profile, export the firmware again. |
| `imu: no MPU6050 on either pin pair` | Shield switch not at 3V3, AD0 not at GND, or SDA and SCL swapped. |
| `mag: waiting for imu` | The TLV493D hangs behind the MPU6050; solve the IMU first. |
| `sonar_front: no echo pulse from the module` | Supply or trigger wire. "Nothing in range" is a different value and no error. |
| `not calibrated: ...` | [CALIBRATION.md](CALIBRATION.md) |
| `no confirmed emergency-stop input` | Test the switch, then set it to `confirmed` in `configs/hardware.yaml`. |
| The car creeps at 0.15 m/s | One of the two front sensors delivers nothing: see `front_sensors`. |
| Mission ends with `only 0% of the rehearsals reached the goal` | From where the car stands, it cannot get there going forward, usually because it is too close to something. Move the car. |
| `obstacle ahead`, but nothing is there | Dirty time-of-flight sensor, or the ultrasonic cone touches the floor or the bumper. |
| `The SLAI ... Agent is not available` | Not SLAI's Python environment. `--check` names what is missing. |
