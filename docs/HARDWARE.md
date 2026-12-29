# Hardware

`configs/hardware.yaml` is the only place where pins, addresses and channels are written down. The host reads it, the Pico's `rc_pins.py` is generated
from it, and `--check` looks for conflicts in it. This page explains it; when the two disagree, the file is right.

## Wiring

Owner's wiring of the boards: Pico H on top, Waveshare Pico-GPS-L76K below it, Grove Shield for Pi Pico v1.0 at the bottom.

| Pico GPIO (pin) | Goes to | Status |
| --- | --- | --- |
| GP0 (1), TX | Pi 5 GPIO15 (pin 10) | confirmed |
| GP1 (2), RX | Pi 5 GPIO14 (pin 8), and the L76K's TX on the same wire | confirmed |
| GND (3) | Pi 5 GND (pin 34); MPU6050 AD0 | confirmed |
| GP2 (4), ground pin 8 | front yellow light | confirmed |
| GP22 (29), ground pin 8 | rear yellow light | confirmed |
| GP16 (21), Grove D16 | white lights | confirmed |
| GP18 (24), Grove D18 | red lights | confirmed |
| GP17 (22) | MPU6050 INT | confirmed |
| GP8 / GP9 (11 / 12), Grove I2C0 | MPU6050 SDA / SCL | **pins to check** |
| MPU6050 XDA / XCL | TLV493D SDA / SCL; its 3V3 from Pi pin 17, GND to Pi pin 34 | confirmed |
| GP6 / GP7 (9 / 10) | VL53L0X SDA / SCL | from the repository |
| GP26 / GP27 (31 / 32) | VL53L0X GPIO1 / XSHUT | **sources disagree** |
| GP10 / GP11 (14 / 15) | front ultrasonic trigger / echo | from the repository |
| GP14 / GP15 (19 / 20) | rear ultrasonic trigger / echo | from the repository |
| GP13 (17) | Hall sensor; 3V3 on pin 36, GND on pin 38 | from the repository |

| Pi 5 | Goes to | Status |
| --- | --- | --- |
| GPIO2 / GPIO3 (pins 3 / 5) | PCA9685, address 0x40 | from the repository |
| GPIO23 (pin 16) | emergency-stop switch to GND | **not confirmed** |
| PCA9685 channel 0 (board: 1) | ESC | from the repository |
| PCA9685 channel 1 (board: 2) | steering servo | from the repository |
| PCA9685 channels 4 to 7 (board: 5 to 8) | blue, green, yellow, red status LEDs | from the repository |

The YDLIDAR is off the vehicle and out of the code. Camera, battery measurement, AS5600, MCP9808, nRF24L01+, SSD1306 and the fan are not confirmed: their drivers
stay in `hardware/`, and nothing uses them.

## The GP0/GP1 conflict

The L76K board ships on UART0, so its TX and the Pi's TX (GPIO14) are two outputs on one wire, the Pico's GP1. When they disagree about the level, current flows
between them and both messages are lost. `link.profile` selects how this is resolved:

| Profile | What to change on the vehicle | GNSS | Pi can send to the Pico |
| --- | --- | --- | --- |
| `uart0_shared` (default) | nothing | yes | no |
| `usb` | USB cable between Pico and Pi | yes | yes |
| `gnss_uart1` | L76K jumpers H1 and H2 to position B: GNSS moves to GP4/GP5 | yes | yes |
| `gnss_isolated` | disconnect the L76K's UART | no | yes |

With `uart0_shared` and `usb`, RoboCar makes GPIO14 an input (`pinctrl`) and checks it, before and after it opens the link; if that fails, it does not start. With `uart0_shared`,
Raspberry Pi OS drives the pin from boot until RoboCar starts. With `usb` this does not happen, because UART0 then stays switched off ([OPERATION.md](OPERATION.md)).

In `uart0_shared` nothing is lost for driving. The lights then follow the Pico's own rule (white and red on) instead of warning and turn signals. `usb` is the
recommended profile: it needs one cable, no change to the boards, and leaves only one output on the wire. `gnss_uart1` needs GP4/GP5 free: if the MPU6050 turns out to be there, `--check` reports a conflict.

## To check on the vehicle

Set the status to `confirmed` in `configs/hardware.yaml` afterwards.

| Question | Why it is open | How to find out |
| --- | --- | --- |
| MPU6050 on GP8/GP9 or GP4/GP5? | The v1.0 shield's port I2C0 is GP8/GP9 in Seeed's schematic. Earlier project documents say GP4/GP5, which is the port UART1. | Start the Pico. It tries both and reports the pair that answered: `imu_pins` in the health report. |
| VL53L0X: which of GP26/GP27 is XSHUT? | The repository and an earlier note give them the other way round. GPIO1 is an output of the sensor; driving it would short two outputs. | Follow the wire from the sensor's XSHUT pad. Until then the firmware leaves both as inputs, and the sensor runs without a reset line. |
| Emergency-stop switch | Nobody has tested it with this software, and the old code never read it. | `--no-agents`, press it: `latched` must say `emergency-stop switch`, at the next report. Pull its plug as well. |
| ESC type and running mode | The repository says QuicRun 1060, the manual in the project folder is for another QuicRun. Below neutral, one mode brakes and another reverses. | Read the label; see [CALIBRATION.md](CALIBRATION.md). Leave `reverse_enabled: false` until then. |
| ESC without signal | The last line of defence when everything else is dead. | Wheels off the ground: pulse, then pull the signal wire. The motor must stop. |
| Ultrasonic supply | HC-SR04**P** runs on 3.3 V. A plain HC-SR04 needs 5 V, and its echo then exceeds what the Pico tolerates. | Read the print on the board. |
| Grove shield switch | It sets the voltage of all Grove ports. | It must be at **3V3**. |
| Hall sensor pull-up, ticks per revolution | 20 ticks per revolution is an old value. | Turn the wheel ten times by hand and read `ticks`. |
| L76K resistors | GP14, GP16 and GP17 can also reach the L76K board, depending on resistors that are normally not fitted. | Compare with the board's schematic if the lights, the rear sensor or INT behave oddly. |

**Recommendation, not installed:** a normally closed stop switch (GPIO23 to GND, `active_low: false`), so that a broken wire also stops the car, and a second contact that
cuts the ESC's supply. The software stop cannot help when the ESC itself fails.

Battery measurement is not fitted. The old assignment to GP26 belongs to the time-of-flight sensor; GP28 is free and can measure. Until then, nothing warns of an empty battery.
