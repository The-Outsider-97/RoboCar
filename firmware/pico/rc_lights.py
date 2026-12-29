"""The four vehicle LEDs. Patterns run here, so blink timing never depends on Linux or on the serial link."""
import math
import time

from rc_protocol import BLINK, ON, PULSE


class Lights:
    def __init__(self, pwms):
        """``pwms`` maps white, red, front, rear to PWM objects."""
        self.pwms = pwms
        for pwm in pwms.values():
            pwm.freq(1000)
            pwm.duty_u16(0)
        self.command, self._start, self._phase = None, 0, {"front": 0.0, "rear": 0.0}
        self._last = time.ticks_ms()

    def apply(self, command):
        self.command, self._start = command, time.ticks_ms()

    def update(self):
        now = time.ticks_ms()
        dt, self._last = time.ticks_diff(now, self._last) / 1000, now
        c = self.command
        if c is not None and c.get("d") and time.ticks_diff(now, self._start) >= c["d"]:
            c = self.command = None
        c = c or {}
        self.pwms["white"].duty_u16(65535 if c.get("w") else 0)
        self.pwms["red"].duty_u16(65535 if c.get("r") else 0)
        for name, key in (("front", "f"), ("rear", "b")):
            pattern, low, high = c.get(key) or (0, 0, 0)
            cycle = int(self._phase[name])
            self._phase[name] = (self._phase[name] + dt * (high if cycle % 2 and high else low) / 1000) % 1000
            part = self._phase[name] - int(self._phase[name])
            level = 0
            if pattern == ON or (pattern == BLINK and part < 0.5):
                level = 65535
            elif pattern == PULSE:
                level = int(32767 * (1 - math.cos(2 * math.pi * part)))
            self.pwms[name].duty_u16(level)
