"""RoboCar Pico application: samples the sensors, runs the lights and talks to the Raspberry Pi. It never commands the motor or steering."""
import sys
import time

import machine

import rc_pins as cfg
import rc_protocol as proto
from rc_lights import Lights
from rc_sensors import MPU6050, TLV493D, VL53L0X, Ultrasonic, WheelTicks

IMU_MS, MAG_MS, TOF_MS, SONAR_MS, HEALTH_MS, RETRY_MS, HOST_LOST_MS = 20, 40, 10, 35, 500, 2000, 1000
_LOCAL_LIGHTS = {"w": 1, "r": 1}                               # used while no host command can arrive: visible, and never an all-clear


class UsbLink:
    def __init__(self):
        import select
        self._poll = select.poll()
        self._poll.register(sys.stdin, select.POLLIN)

    def read(self):
        data = b""
        while len(data) < 256 and self._poll.poll(0):
            data += sys.stdin.buffer.read(1)
        return data

    def write(self, data):
        sys.stdout.buffer.write(data)


class UartLink:
    def __init__(self, uart, receives):
        self.uart, self.receives = uart, receives

    def read(self):
        return (self.uart.read() or b"") if self.receives and self.uart.any() else b""

    def write(self, data):
        self.uart.write(data)


def nmea(body):
    check = 0
    for ch in body:
        check ^= ord(ch)
    return "${}*{:02X}\r\n".format(body, check).encode()


class App:
    def __init__(self):
        pin = machine.Pin
        self.errors, self.device, self._retry, self.i2c0_pins = {}, {}, {}, None
        self.link_uart = self.gnss_uart = None
        if cfg.PROFILE == "usb":
            self.link = UsbLink()
        else:
            self.link_uart = self._uart(cfg.LINK_UART, cfg.LINK_BAUD)
            self.link = UartLink(self.link_uart, receives=cfg.PROFILE != "uart0_shared")
        if cfg.GNSS_UART is not None:
            shared = cfg.PROFILE == "uart0_shared"
            self.gnss_uart = self.link_uart if shared else self._uart(cfg.GNSS_UART, 9600)
            self._start_gnss(shared)
        self.i2c1 = machine.I2C(cfg.I2C1[0], sda=pin(cfg.I2C1[1]), scl=pin(cfg.I2C1[2]), freq=400000)
        self.imu = self.mag = self.tof = None
        edges = pin.IRQ_RISING | pin.IRQ_FALLING
        self.sonar = [Ultrasonic(pin(t, pin.OUT, value=0), pin(e, pin.IN), edges) for t, e in (cfg.SONAR_FRONT, cfg.SONAR_REAR)]
        self.wheel = WheelTicks(pin(cfg.HALL, pin.IN, pin.PULL_UP), pin.IRQ_FALLING, cfg.HALL_MIN_US)
        self.lights = Lights({n: machine.PWM(pin(p)) for n, p in cfg.LEDS.items()})
        self.xshut = pin(cfg.TOF_XSHUT, pin.OUT, value=0) if cfg.TOF_XSHUT is not None else None
        # value -> (reading, ticks_ms of the measurement)
        self.values = {"f": (None, 0), "r": (None, 0), "z": (None, 0), "b": (None, 0)}
        self.seq = self.uptime_ms = 0
        self._now = time.ticks_ms()
        self._due = {"imu": self._now, "mag": self._now, "tof": self._now, "sonar": self._now, "health": self._now}
        self._sonar_turn, self._fired = 0, False
        self.host_seen, self._from_host, self._from_gnss = None, proto.LineBuffer(), proto.LineBuffer()
        self.reset_cause = machine.reset_cause()

    def _uart(self, spec, baud):
        return machine.UART(spec[0], baudrate=baud, tx=machine.Pin(spec[1]), rx=machine.Pin(spec[2]), rxbuf=1024, txbuf=1024, timeout=0)

    def _start_gnss(self, shared):
        """Raise the L76K from its 9600 baud default to the link speed. It keeps the setting while powered, so both speeds are tried."""
        if shared:
            self.gnss_uart.init(baudrate=9600)
        self.gnss_uart.write(nmea("PCAS01,5"))                 # 115200 baud
        time.sleep_ms(250)
        self.gnss_uart.init(baudrate=cfg.LINK_BAUD if shared else 115200)
        time.sleep_ms(50)
        self.gnss_uart.write(nmea("PCAS02,200"))               # 5 Hz, the L76K maximum
        self.gnss_uart.read()

    def _fail(self, name, exc):
        self.device[name] = (str(exc) or "OSError")[:40]
        self.errors[name] = self.errors.get(name, 0) + 1
        self._retry[name] = time.ticks_add(time.ticks_ms(), RETRY_MS)

    def _may_retry(self, name):
        return name not in self._retry or time.ticks_diff(time.ticks_ms(), self._retry[name]) >= 0

    def _open_imu(self):
        """The IMU is on Grove port I2C0. Both wirings seen in the project's documents are probed; the one that answers is reported."""
        error = OSError("no MPU6050 on either pin pair")
        for sda, scl in cfg.I2C0_CANDIDATES:
            try:
                bus = machine.I2C(cfg.I2C0, sda=machine.Pin(sda), scl=machine.Pin(scl), freq=400000)
                self.imu = MPU6050(bus, cfg.IMU_ADDRESS, 1000 // IMU_MS)
                self.i2c0, self.i2c0_pins, self.device["imu"] = bus, [sda, scl], "ok"
                return
            except OSError as exc:
                error = exc
        raise error

    def _read_imu(self):
        try:
            if self.imu is None:
                if not self._may_retry("imu"):
                    return None, None
                self._open_imu()
            return self.imu.read()
        except OSError as exc:
            self.imu = self.mag = None                         # the magnetometer is reachable only through the IMU
            self._fail("imu", exc)
            return None, None

    def _read_mag(self, now):
        if self.imu is None:
            self.device["mag"] = "waiting for imu"
            return
        try:
            if self.mag is None:
                if not self._may_retry("mag"):
                    return
                self.imu.enable_bypass()
                self.mag = TLV493D(self.i2c0, cfg.MAG_ADDRESS)
                self.device["mag"] = "ok"
                return
            value = self.mag.read()
            if value is not None:
                self.values["b"] = (value, now)
        except OSError as exc:
            self.mag = None
            self._fail("mag", exc)

    def _read_tof(self, now):
        try:
            if self.tof is None:
                if not self._may_retry("tof"):
                    return
                self.tof = VL53L0X(self.i2c1, self.xshut, cfg.TOF_ADDRESS)
                self.device["tof"] = "ok"
                return
            value = self.tof.poll()
            if value is not None:
                self.values["z"] = (value, now)
        except OSError as exc:
            self.tof = None
            self._fail("tof", exc)

    def _read_sonar(self, now):
        """Front and rear take turns, so one never hears the other's pulse."""
        name, key = (("sonar_front", "f"), ("sonar_rear", "r"))[self._sonar_turn]
        if self._fired:
            value = self.sonar[self._sonar_turn].result()
            if value is None:
                self._fail(name, OSError("no echo pulse from the module"))
            else:
                self.device[name] = "ok"
                self.values[key] = (value, now)
            self._sonar_turn ^= 1
        self.sonar[self._sonar_turn].fire()
        self._fired = True

    def _send(self, frame):
        try:
            self.link.write(proto.encode(frame))
        except OSError:
            self.errors["link"] = self.errors.get("link", 0) + 1

    def _sensor_frame(self, now):
        accel, gyro = self._read_imu()
        ticks, period, age = self.wheel.read()
        frame = {"k": "s", "q": self.seq, "m": self.uptime_ms, "a": accel, "g": gyro, "e": ticks, "p": period, "pa": age}
        for key, (value, at) in self.values.items():
            age = time.ticks_diff(now, at)
            if value is not None and (key != "b" or age < IMU_MS):          # the field is sent once per measurement: the shared UART has no room to repeat it
                frame[key] = value
                frame[key + "a"] = age
        self.seq += 1
        self._send(frame)

    def _health(self, now):
        self._send({"k": "h", "v": proto.VERSION, "up": self.uptime_ms // 1000, "hw": cfg.PINMAP_HASH, "dev": self.device, "err": self.errors,
                    "rst": self.reset_cause, "i2c0": self.i2c0_pins,
                    "host": None if self.host_seen is None else time.ticks_diff(now, self.host_seen)})

    def _handle_host(self, now):
        for line in self._from_host.feed(self.link.read()):
            frame = proto.decode(line)
            if frame is None:
                self.errors["host_frame"] = self.errors.get("host_frame", 0) + 1
                continue
            self.host_seen = now
            if frame["k"] == "l":
                self.lights.apply(frame)

    def _handle_gnss(self):
        if self.gnss_uart is None or not self.gnss_uart.any():
            return
        for line in self._from_gnss.feed(self.gnss_uart.read() or b""):
            line = line.strip()
            if line[:1] == b"$" and line[3:6] in (b"RMC", b"GGA", b"GSA"):          # position, quality and dilution; the rest stays here
                try:
                    self._send({"k": "n", "s": line[1:].decode()})
                except (UnicodeError, ValueError):
                    self.errors["gnss"] = self.errors.get("gnss", 0) + 1

    def _local_lights(self, now):
        silent = self.host_seen is None or time.ticks_diff(now, self.host_seen) > HOST_LOST_MS
        if not silent:
            return
        command = dict(_LOCAL_LIGHTS)
        if self.host_seen is not None:                         # the host was there and went away: slow warning on both ends
            command["f"] = command["b"] = [proto.BLINK, 1000, 1000]
        if self.lights.command != command:
            self.lights.apply(command)

    def step(self):
        now = time.ticks_ms()
        self.uptime_ms += time.ticks_diff(now, self._now)
        self._now = now
        for name, period, run in (("tof", TOF_MS, self._read_tof), ("mag", MAG_MS, self._read_mag), ("sonar", SONAR_MS, self._read_sonar),
                                  ("imu", IMU_MS, self._sensor_frame), ("health", HEALTH_MS, self._health)):
            late = time.ticks_diff(now, self._due[name])
            if late >= 0:
                self._due[name] = time.ticks_add(now if late > period else self._due[name], period)
                run(now)
        self._handle_host(now)
        self._handle_gnss()
        self._local_lights(now)
        self.lights.update()


def run():
    app = App()
    watchdog = machine.WDT(timeout=3000)                       # a hung bus resets the Pico; the host sees the gap and has already stopped
    while True:
        app.step()
        watchdog.feed()
        time.sleep_ms(1)
