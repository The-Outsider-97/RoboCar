"""A Raspberry Pi Pico with RoboCar's sensors, at register level and on a virtual clock. Runs under CPython and under MicroPython.

``Board().install()`` puts its own ``machine`` and ``time`` in front of the real ones, so the unchanged firmware files run on it.
"""
import sys


class Module:
    pass


class Pin:
    IN, OUT, PULL_UP, IRQ_RISING, IRQ_FALLING = 0, 1, 1, 8, 4
    board = None

    def __init__(self, number, mode=0, pull=None, value=None):
        self.number, self.handler, self.edges = number, None, 0
        self.board.modes[number] = mode
        self.board.pins.setdefault(number, []).append(self)
        if value is not None:
            self.board.levels[number] = value

    def value(self, level=None):
        if level is None:
            return self.board.levels.get(self.number, 1)
        self.board.drive(self.number, level)

    def irq(self, handler, trigger):
        self.handler, self.edges = handler, trigger


class I2C:
    board = None

    def __init__(self, ident, sda, scl, freq):
        if (sda.number // 2) % 2 != ident:
            raise ValueError("bad SDA pin")                       # what the RP2040 port says for a pin of the other controller
        self.wires = (sda.number, scl.number)

    def _device(self, address):
        device = self.board.i2c.get((self.wires, address))
        if device is None or device.dead or not device.reachable():
            raise OSError(5)
        self.board.advance(100)
        return device

    def readfrom_mem(self, address, reg, n):
        return self._device(address).read(reg, n)

    def writeto_mem(self, address, reg, data):
        self._device(address).write(reg, data)

    def readfrom(self, address, n):
        return self._device(address).raw_read(n)

    def writeto(self, address, data):
        self._device(address).raw_write(data)


class Device:
    dead = False

    def reachable(self):
        return True


class IMU(Device):
    def __init__(self):
        self.regs = {0x75: 0x68, 0x6A: 0x20, 0x37: 0, 0x1B: 0, 0x1C: 0}
        self.sample = (0, 0, 8192, 0, 0, 0, 655)                   # flat, at rest, turning 10 deg/s about z

    def read(self, reg, n):
        if reg == 0x3B:
            return b"".join(bytes([(v >> 8) & 255, v & 255]) for v in self.sample)
        return bytes([self.regs.get(reg, 0)]) * n

    def write(self, reg, data):
        self.regs[reg] = data[0]


class Magnet(Device):
    def __init__(self, imu):
        self.imu, self.frame, self.field, self.config = imu, 0, (10, -20, 300), None

    def reachable(self):
        return not self.imu.regs[0x6A] & 0x20 and bool(self.imu.regs[0x37] & 2)      # only through the bypass

    def raw_read(self, n):
        if n == 10:
            return bytes([0, 0, 0, 0, 0, 0x10, 0, 0x08, 0x55, 0x0B])
        self.frame = (self.frame + 1) % 4
        x, y, z = (v & 0xFFF for v in self.field)
        return bytes([x >> 4, y >> 4, z >> 4, self.frame << 2, (x & 15) << 4 | (y & 15), 0x10 | (z & 15), 0])[:n]

    def raw_write(self, data):
        self.config = bytes(data)


class ToF(Device):
    def __init__(self):
        self.mm, self.status, self.regs = 750, 11, {0xC0: 0xEE, 0x92: 0x8C, 0x83: 1}

    def read(self, reg, n):
        if reg == 0x13:
            return b"\x07"
        if reg == 0x14:
            return bytes([self.status << 3])
        if reg == 0x1E:
            return bytes([self.mm >> 8, self.mm & 255])
        if reg == 0xB0:
            return b"\xff" * n
        return bytes([self.regs.get(reg, 0)]) * n

    def write(self, reg, data):
        self.regs[reg] = 1 if reg == 0x83 else data[0]


class UART:
    board = None

    def __init__(self, ident, baudrate, tx, rx, rxbuf, txbuf, timeout):
        self.baud, self.sent, self.waiting, self.bauds = baudrate, [], b"", [baudrate]
        self.board.uarts[ident] = self

    def init(self, baudrate):
        self.baud = baudrate
        self.bauds.append(baudrate)

    def write(self, data):
        self.sent.append(bytes(data))

    def any(self):
        return len(self.waiting)

    def read(self):
        data, self.waiting = self.waiting, b""
        return data


class PWM:
    board = None

    def __init__(self, pin):
        self.board.leds[pin.number] = 0
        self.number = pin.number

    def freq(self, _):
        pass

    def duty_u16(self, duty):
        self.board.leds[self.number] = duty


class Board:
    WRAP = 1 << 30

    def __init__(self, imu_pins=(8, 9)):
        self.us, self.pins, self.levels, self.modes, self.uarts, self.leds, self.events = 0, {}, {11: 0, 15: 0}, {}, {}, {}, []
        self.imu, self.tof = IMU(), ToF()
        self.mag = Magnet(self.imu)
        self.i2c = {(imu_pins, 0x68): self.imu, (imu_pins, 0x5E): self.mag, ((6, 7), 0x29): self.tof}
        self.echo_mm = {10: 1200, 14: None}                        # trigger pin -> distance; None: nothing in range
        self.silent_sonar = set()
        self._cause = {10: 11, 14: 15}
        self.fed = 0

    # ---- clock and pins
    def advance(self, us):
        end = self.us + us
        while self.events and self.events[0][0] <= end:
            at, pin, level = self.events.pop(0)
            self.us = max(self.us, at)
            self.drive(pin, level)
        self.us = end

    def later(self, us, pin, level):
        self.events.append((self.us + us, pin, level))
        self.events.sort()

    def drive(self, number, level):
        before, self.levels[number] = self.levels.get(number, 1), level
        if before == level:
            return
        if number in self._cause and level == 0 and number not in self.silent_sonar:
            mm = self.echo_mm[number]
            self.later(450, self._cause[number], 1)
            self.later(450 + (38000 if mm is None else mm * 10000 // 1715), self._cause[number], 0)
        for pin in self.pins.get(number, ()):
            if pin.handler and pin.edges & (Pin.IRQ_RISING if level else Pin.IRQ_FALLING):
                pin.handler(pin)

    def wheel(self, times, every_us):
        for i in range(times):
            self.later((i + 1) * every_us, 13, 0)
            self.later((i + 1) * every_us + 300, 13, 1)

    # ---- modules
    def install(self):
        machine, clock, board = Module(), Module(), self
        for cls in (Pin, I2C, UART, PWM):
            cls.board = board
        machine.Pin, machine.I2C, machine.UART, machine.PWM = Pin, I2C, UART, PWM
        machine.reset_cause = lambda: 1
        half = self.WRAP // 2
        clock.ticks_us = lambda: board.us % self.WRAP
        clock.ticks_ms = lambda: board.us // 1000 % self.WRAP
        clock.ticks_add = lambda a, b: (a + b) % self.WRAP
        clock.ticks_diff = lambda a, b: (a - b + half) % self.WRAP - half
        clock.sleep_ms = lambda ms: board.advance(ms * 1000)
        clock.sleep_us = lambda us: board.advance(us)
        clock.sleep = lambda s: board.advance(int(s * 1000000))
        sys.modules["machine"], sys.modules["time"] = machine, clock
        return self

    def run(self, app, ms):
        end = self.us + ms * 1000
        while self.us < end:
            app.step()
            self.advance(1000)
