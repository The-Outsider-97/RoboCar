"""Non-blocking sensor drivers for the RoboCar Pico (MicroPython).

Every driver raises OSError when the device does not answer; the application records that, reports the value as missing and tries again
later. Nothing here invents a reading.
"""
import struct
import time


class MPU6050:
    """IMU, and the bypass that puts the TLV493D (wired to XDA/XCL) on the main bus."""

    def __init__(self, i2c, address=0x68, sample_hz=50):
        self.i2c, self.address = i2c, address
        self.identity = self._read(0x75, 1)[0]                 # 0x68 on a genuine part; clones answer 0x70, 0x72 or 0x98
        if self.identity in (0x00, 0xFF):
            raise OSError("MPU6050 identity register reads 0x%02x" % self.identity)
        self._write(0x6B, 0x80)                                # reset
        time.sleep_ms(100)
        self._write(0x6B, 0x01)                                # wake, clock from gyro X
        time.sleep_ms(10)
        self._write(0x1A, 0x03)                                # low-pass filter 44 Hz: chassis vibration is far above vehicle motion
        self._write(0x19, max(0, min(255, 1000 // sample_hz - 1)))
        self._write(0x1B, 0x08)                                # gyro +-500 deg/s
        self._write(0x1C, 0x08)                                # accelerometer +-4 g
        self._write(0x38, 0x01)                                # data-ready interrupt on INT
        if self._read(0x1B, 1)[0] != 0x08 or self._read(0x1C, 1)[0] != 0x08:
            raise OSError("MPU6050 did not keep its range settings")

    def _write(self, reg, value):
        self.i2c.writeto_mem(self.address, reg, bytes([value]))

    def _read(self, reg, n):
        return self.i2c.readfrom_mem(self.address, reg, n)

    def enable_bypass(self):
        """Connect XDA/XCL to the main bus. The auxiliary master must be off first, or both would drive the wires.

        Bypass, not master mode: the MPU6050 master writes a register address before each read, and the TLV493D has no address pointer, it
        would take that byte as the start of a configuration write.
        """
        self._write(0x6A, self._read(0x6A, 1)[0] & ~0x20)      # USER_CTRL.I2C_MST_EN = 0
        self._write(0x37, 0x02)                                # INT_PIN_CFG.I2C_BYPASS_EN = 1, INT active high push-pull
        if self._read(0x6A, 1)[0] & 0x20 or not self._read(0x37, 1)[0] & 0x02:
            raise OSError("MPU6050 did not enter bypass mode")

    def read(self):
        """(accel mm/s^2, gyro 1e-4 rad/s) as integer triples in the sensor's own axes."""
        ax, ay, az, _, gx, gy, gz = struct.unpack(">7h", self._read(0x3B, 14))
        # 8192 LSB/g and 65.5 LSB/(deg/s)
        return ([ax * 9807 // 8192, ay * 9807 // 8192, az * 9807 // 8192],
                [int(gx * 2.66463), int(gy * 2.66463), int(gz * 2.66463)])


class TLV493D:
    """3-axis magnetic sensor (98 uT per step, +-130 mT). It sees nearby magnets. The Earth's field, about 50 uT, is below one step."""

    def __init__(self, i2c, address=0x5E):
        self.i2c, self.address = i2c, address
        factory = i2c.readfrom(address, 10)
        config = [0x00, (factory[7] & 0x18) | 0x03, factory[8], factory[9] & 0x1F]     # FAST+LOW: a new sample after every read; INT off,
        ones = sum(bin(b).count("1") for b in config)                                  # because INT pulses the SCL line of the shared bus
        if ones % 2 == 0:
            config[1] |= 0x80                                                          # odd parity over the written registers
        i2c.writeto(address, bytes(config))
        time.sleep_ms(5)
        self._frame = None

    def read(self):
        """[x, y, z] in microtesla, or None when the conversion is not finished or the frame did not advance (frozen sensor)."""
        d = self.i2c.readfrom(self.address, 7)
        if d[3] & 0x03 or not d[5] & 0x10:
            return None
        frame = (d[3] >> 2) & 0x03
        if frame == self._frame:
            return None
        self._frame = frame
        raw = ((d[0] << 4) | (d[4] >> 4), (d[1] << 4) | (d[4] & 0x0F), (d[2] << 4) | (d[5] & 0x0F))
        return [(v - 4096 if v & 0x800 else v) * 98 for v in raw]


_VL53_TUNING = (
    b"\xff\x01\x00\x00\xff\x00\x09\x00\x10\x00\x11\x00\x24\x01\x25\xff\x75\x00\xff\x01\x4e\x2c\x48\x00\x30\x20\xff\x00\x30\x09\x54\x00"
    b"\x31\x04\x32\x03\x40\x83\x46\x25\x60\x00\x27\x00\x50\x06\x51\x00\x52\x96\x56\x08\x57\x30\x61\x00\x62\x00\x64\x00\x65\x00\x66\xa0"
    b"\xff\x01\x22\x32\x47\x14\x49\xff\x4a\x00\xff\x00\x7a\x0a\x7b\x00\x78\x21\xff\x01\x23\x34\x42\x00\x44\xff\x45\x26\x46\x05\x40\x40"
    b"\x0e\x06\x20\x1a\x43\x40\xff\x00\x34\x03\x35\x44\xff\x01\x31\x04\x4b\x09\x4c\x05\x4d\x04\xff\x00\x44\x00\x45\x20\x47\x08\x48\x28"
    b"\x67\x00\x70\x04\x71\x01\x72\xfe\x76\x00\x77\x00\xff\x01\x0d\x01\xff\x00\x80\x01\x01\xf8\xff\x01\x8e\x01\x00\x01\xff\x00\x80\x00")


class VL53L0X:
    """Time-of-flight range, continuous mode, 33 ms default timing budget. Register sequence from ST's public API."""

    def __init__(self, i2c, xshut=None, address=0x29):
        self.i2c, self.address = i2c, address
        if xshut is not None:                                  # reset pulse; active low
            xshut.value(0)
            time.sleep_ms(5)
            xshut.value(1)
            time.sleep_ms(5)
        if self._r(0xC0) != 0xEE:
            raise OSError("VL53L0X model id is not 0xEE")
        self._w(0x89, self._r(0x89) | 0x01)                    # 2.8 V I/O
        self._seq(b"\x88\x00\x80\x01\xff\x01\x00\x00")
        self._stop = self._r(0x91)
        self._seq(b"\x00\x01\xff\x00\x80\x00")
        self._w(0x60, self._r(0x60) | 0x12)
        self._w16(0x44, 32)                                    # 0.25 MCPS return signal limit
        self._w(0x01, 0xFF)
        count, aperture = self._spads()
        spads = bytearray(self.i2c.readfrom_mem(address, 0xB0, 6))
        self._seq(b"\xff\x01\x4f\x00\x4e\x2c\xff\x00\xb6\xb4")
        first, enabled = (12 if aperture else 0), 0
        for i in range(48):
            if i < first or enabled >= count:
                spads[i // 8] &= ~(1 << (i % 8)) & 0xFF
            elif spads[i // 8] & (1 << (i % 8)):
                enabled += 1
        self.i2c.writeto_mem(address, 0xB0, bytes(spads))
        self._seq(_VL53_TUNING)
        self._w(0x0A, 0x04)                                    # interrupt when a sample is ready
        self._w(0x84, self._r(0x84) & ~0x10 & 0xFF)
        self._w(0x0B, 0x01)
        self._w(0x01, 0xE8)
        for step, start in ((0x01, 0x41), (0x02, 0x01)):       # VHV, then phase calibration
            self._w(0x01, step)
            self._w(0x00, start)
            self._until(lambda: self._r(0x13) & 0x07)
            self._w(0x0B, 0x01)
            self._w(0x00, 0x00)
        self._w(0x01, 0xE8)
        self._seq(bytes((0x80, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x91, self._stop, 0x00, 0x01, 0xFF, 0x00, 0x80, 0x00, 0x00, 0x02)))

    def _r(self, reg):
        return self.i2c.readfrom_mem(self.address, reg, 1)[0]

    def _w(self, reg, value):
        self.i2c.writeto_mem(self.address, reg, bytes([value]))

    def _w16(self, reg, value):
        self.i2c.writeto_mem(self.address, reg, bytes([value >> 8, value & 0xFF]))

    def _seq(self, pairs):
        for i in range(0, len(pairs), 2):
            self._w(pairs[i], pairs[i + 1])

    def _until(self, ready, timeout_ms=500):
        start = time.ticks_ms()
        while not ready():
            if time.ticks_diff(time.ticks_ms(), start) > timeout_ms:
                raise OSError("VL53L0X timeout")
            time.sleep_ms(1)

    def _spads(self):
        self._seq(b"\x80\x01\xff\x01\x00\x00\xff\x06")
        self._w(0x83, self._r(0x83) | 0x04)
        self._seq(b"\xff\x07\x81\x01\x80\x01\x94\x6b\x83\x00")
        self._until(lambda: self._r(0x83))
        self._w(0x83, 0x01)
        value = self._r(0x92)
        self._seq(b"\x81\x00\xff\x06")
        self._w(0x83, self._r(0x83) & ~0x04 & 0xFF)
        self._seq(b"\xff\x01\x00\x01\xff\x00\x80\x00")
        if not 0 < (value & 0x7F) <= 48:
            raise OSError("VL53L0X SPAD count is out of range")
        return value & 0x7F, bool(value & 0x80)

    def poll(self):
        """None while no new sample is ready, otherwise the range in mm, or -1 when the light found no target."""
        if not self._r(0x13) & 0x07:
            return None
        status = (self._r(0x14) & 0x78) >> 3
        distance = struct.unpack(">H", self.i2c.readfrom_mem(self.address, 0x1E, 2))[0]
        self._w(0x0B, 0x01)
        # 11 is the device's own code for a valid range (0 means "no update"; ST's API translates 11 to 0 for its callers).
        return distance if status == 11 and 0 < distance < 8000 else -1


class Ultrasonic:
    """HC-SR04P measured by pin interrupts, so waiting for an echo never blocks the loop."""

    def __init__(self, trigger, echo, irq_edges):
        self.trigger, self.echo = trigger, echo
        self._rise = self._width = self._fired = None
        trigger.value(0)
        echo.irq(handler=self._edge, trigger=irq_edges)

    def _edge(self, pin):
        now = time.ticks_us()
        if pin.value():
            self._rise = now
        elif self._rise is not None:
            self._width = time.ticks_diff(now, self._rise)
            self._rise = None

    def fire(self):
        self._rise = self._width = None
        self.trigger.value(1)
        time.sleep_us(10)
        self.trigger.value(0)
        self._fired = time.ticks_ms()

    def result(self):
        """None when the module gave no pulse at all (missing or dead), -1 for no echo in range, otherwise mm."""
        if self._width is None:
            return -1 if self._rise is not None else None      # echo line still high: the module is alive and still listening
        mm = self._width * 1715 // 10000                       # 343 m/s, there and back
        return mm if 20 <= mm <= 4000 else -1


class WheelTicks:
    """Hall pulses counted in an interrupt. ``min_us`` rejects contact chatter faster than any possible wheel speed."""

    def __init__(self, pin, falling, min_us):
        self.ticks, self._last, self._period, self._min = 0, None, None, min_us
        pin.irq(handler=self._edge, trigger=falling)

    def _edge(self, _):
        now = time.ticks_us()
        if self._last is not None:
            period = time.ticks_diff(now, self._last)
            if 0 <= period < self._min:
                return
            self._period = period
        self._last = now
        self.ticks += 1

    def read(self):
        """(ticks, us between the last two ticks or None, us since the last tick or None). Ages above 5 s are reported as 5 s."""
        last, period = self._last, self._period
        if last is None:
            return self.ticks, None, None
        age = time.ticks_diff(time.ticks_us(), last)
        if age < 0 or age > 5000000:                           # ticks_us wraps after 17.9 minutes; an old tick must not become a fresh one
            self._last = time.ticks_add(time.ticks_us(), -5000000)
            self._period, age, period = None, 5000000, None
        return self.ticks, period, age
