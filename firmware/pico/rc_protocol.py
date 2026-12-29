"""RoboCar Pico <-> Raspberry Pi link, protocol 2. This file runs unchanged on MicroPython and on the host.

One frame per line: ``<compact JSON object>*<CRC-32, 8 hex digits>\\n``. Every number is an integer in the unit named below, so both sides
agree exactly. ``null`` always means "no measurement"; -1 in a range means "measured, nothing in range". Neither is ever replaced by a guess.

Pico to host (``k`` is the kind of frame)
    s  sensors at the IMU rate: q sequence, m Pico milliseconds, a [x,y,z] mm/s^2, g [x,y,z] 1e-4 rad/s, e wheel ticks since boot,
       p microseconds between the last two ticks, pa microseconds since the last tick,
       f/r front/rear ultrasonic mm, z time-of-flight mm, b [x,y,z] microtesla; fa/ra/za/ba age of that measurement in ms
    h  health twice a second: v protocol, up seconds, hw pin-map hash, dev {sensor: "ok" or the error}, err {counter: n}, rst reset cause,
       i2c0 [sda, scl] pins on which the IMU answered, host milliseconds since the last valid host frame (null: never)
    n  one NMEA sentence from the L76K without its leading "$"
Host to Pico
    p  keep-alive (q)
    l  lights: q, w white, r red (0/1), f/b front/rear yellow [pattern, low mHz, high mHz], d duration ms or 0
"""
import binascii
import json

VERSION = 2
MAX_LINE = 400
OFF, BLINK, PULSE, ON = 0, 1, 2, 3          # yellow light patterns


def encode(frame):
    body = json.dumps(frame, separators=(",", ":")).encode()
    return body + b"*" + ("%08x" % (binascii.crc32(body) & 0xFFFFFFFF)).encode() + b"\n"


def decode(line):
    """The frame, or None when the line is truncated, corrupted or not a frame."""
    line = bytes(line).strip()
    if len(line) < 11 or len(line) > MAX_LINE or line[-9:-8] != b"*" or line[:1] != b"{":
        return None
    body = line[:-9]
    try:
        if int(line[-8:], 16) != (binascii.crc32(body) & 0xFFFFFFFF):
            return None
        frame = json.loads(body)
    except ValueError:
        return None
    return frame if isinstance(frame, dict) and isinstance(frame.get("k"), str) else None


class LineBuffer:
    """Splits a byte stream into lines and drops anything longer than MAX_LINE."""

    def __init__(self):
        self._data = b""
        self.dropped = 0

    def feed(self, chunk):
        self._data += chunk
        if b"\n" not in self._data:
            if len(self._data) > MAX_LINE:
                self._data = b""
                self.dropped += 1
            return []
        parts = self._data.split(b"\n")
        self._data = parts[-1]
        return [p for p in parts[:-1] if p.strip()]
