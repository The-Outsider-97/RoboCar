"""Production-oriented Waveshare Pico-GPS-L76K / AT6558R GNSS support.

The module separates NMEA parsing from serial transport so RoboCar can use the
same parser for direct UART, replay, or NMEA forwarded by Pico firmware.

On the vehicle the L76K is read by the Pico, which forwards its sentences to the host (firmware/pico/rc_app.py), so this module is the
parser only.

Hardware contract used here (Waveshare L76K product/module documentation):
- AT6558R; GPS/BDS/GLONASS/QZSS;
- UART + NMEA 0183 / CASIC proprietary protocol;
- default 9600 baud;
- default 1 Hz, supported PCAS02 rates 1/2/5 Hz.

The driver never fabricates coordinates, never silently enables simulation, and
never changes receiver configuration at import/startup time.
"""
from __future__ import annotations

import math
import threading
import time

from dataclasses import asdict, dataclass
from datetime import date, datetime, time as dt_time, timezone
from typing import Any, Optional, Sequence

from ..utils.rc_errors import GNSSProtocolError
from ..utils.rc_helpers import optional_finite_float, optional_int, require_int
from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("L76K GNSS")


KNOT_TO_MPS = 0.5144444444444445
KPH_TO_MPS = 1.0 / 3.6
NAV_TYPES = frozenset({"RMC", "GGA", "GNS", "GSA", "VTG", "GLL", "ZDA", "GSV"})


@dataclass(frozen=True, slots=True)
class NMEASentence:
    raw: str
    talker: str
    sentence_type: str
    fields: tuple[str, ...]
    checksum: Optional[int]


@dataclass(frozen=True, slots=True)
class GNSSFix:
    sequence: int
    receipt_time: float
    receipt_monotonic: float
    utc_datetime: Optional[datetime]
    latitude_deg: Optional[float]
    longitude_deg: Optional[float]
    altitude_m: Optional[float]
    geoid_separation_m: Optional[float]
    speed_mps: Optional[float]
    track_deg: Optional[float]
    fix_quality: Optional[int]
    fix_type: Optional[int]
    satellites_used: Optional[int]
    satellites_in_view: Optional[int]
    hdop: Optional[float]
    vdop: Optional[float]
    pdop: Optional[float]
    mode: Optional[str]
    valid: bool
    talker: Optional[str]
    last_sentence_type: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["utc_datetime"] = self.utc_datetime.isoformat() if self.utc_datetime else None
        return payload

    def age_seconds(self, *, now_monotonic: Optional[float] = None) -> float:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        return max(0.0, now - self.receipt_monotonic)


@dataclass(slots=True)
class _State:
    sequence: int = 0
    utc_date: Optional[date] = None
    utc_time: Optional[dt_time] = None
    latitude_deg: Optional[float] = None
    longitude_deg: Optional[float] = None
    altitude_m: Optional[float] = None
    geoid_separation_m: Optional[float] = None
    speed_mps: Optional[float] = None
    track_deg: Optional[float] = None
    fix_quality: Optional[int] = None
    fix_type: Optional[int] = None
    satellites_used: Optional[int] = None
    satellites_in_view: Optional[int] = None
    hdop: Optional[float] = None
    vdop: Optional[float] = None
    pdop: Optional[float] = None
    mode: Optional[str] = None
    status_valid: Optional[bool] = None
    talker: Optional[str] = None
    last_sentence_type: Optional[str] = None


def nmea_checksum(payload: str) -> int:
    value = 0
    for char in str(payload):
        value ^= ord(char)
    return value


def parse_nmea_sentence(sentence: str | bytes, *, require_checksum: bool = True,
                        max_length: int = 256) -> NMEASentence:
    limit = require_int(max_length, "gnss.max_sentence_length", minimum=16)
    try:
        text = sentence.decode("ascii", errors="strict").strip() if isinstance(sentence, bytes) else str(sentence or "").strip()
    except UnicodeDecodeError as exc:
        raise GNSSProtocolError("NMEA sentence is not ASCII") from exc
    if not text or not text.startswith("$"):
        raise GNSSProtocolError("NMEA sentence must be non-empty and start with '$'")
    if len(text) > limit:
        raise GNSSProtocolError(f"NMEA sentence exceeds {limit} characters")

    body_checksum = text[1:]
    supplied = None
    if "*" in body_checksum:
        body, checksum_text = body_checksum.rsplit("*", 1)
        if len(checksum_text) != 2:
            raise GNSSProtocolError("NMEA checksum must be two hex digits")
        try:
            supplied = int(checksum_text, 16)
        except ValueError as exc:
            raise GNSSProtocolError("invalid NMEA checksum") from exc
        calculated = nmea_checksum(body)
        if supplied != calculated:
            raise GNSSProtocolError(
                f"NMEA checksum mismatch received={supplied:02X} calculated={calculated:02X}"
            )
    else:
        body = body_checksum
        if require_checksum:
            raise GNSSProtocolError("NMEA checksum required")

    parts = body.split(",")
    header = parts[0].upper().strip()
    if len(header) < 5:
        raise GNSSProtocolError(f"invalid NMEA header {header!r}")
    sentence_type = header[-3:]
    talker = header[:-3]
    if sentence_type not in NAV_TYPES:
        raise GNSSProtocolError(f"unsupported navigation sentence {sentence_type!r}")
    if not talker or not talker.isalnum():
        raise GNSSProtocolError(f"invalid NMEA talker {talker!r}")
    return NMEASentence(text, talker, sentence_type, tuple(parts[1:]), supplied)


def _f(fields: Sequence[str], i: int) -> Optional[str]:
    if i >= len(fields):
        return None
    value = str(fields[i]).strip()
    return value or None


def _utc_time(raw: Optional[str]) -> Optional[dt_time]:
    if raw is None or len(raw) < 6:
        return None
    try:
        hour, minute = int(raw[:2]), int(raw[2:4])
        sec_f = float(raw[4:])
        second = int(sec_f)
        microsecond = min(999999, int(round((sec_f - second) * 1_000_000)))
        return dt_time(hour, minute, second, microsecond)
    except (TypeError, ValueError, OverflowError):
        return None


def _rmc_date(raw: Optional[str]) -> Optional[date]:
    if raw is None or len(raw) != 6 or not raw.isdigit():
        return None
    try:
        yy = int(raw[4:6])
        return date(1900 + yy if yy >= 80 else 2000 + yy, int(raw[2:4]), int(raw[:2]))
    except ValueError:
        return None


def _coord(raw: Optional[str], hemi: Optional[str], *, latitude: bool) -> Optional[float]:
    if raw is None or hemi is None:
        return None
    hemi = hemi.upper()
    if hemi not in ({"N", "S"} if latitude else {"E", "W"}):
        return None
    digits = 2 if latitude else 3
    try:
        deg, minutes = int(raw[:digits]), float(raw[digits:])
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(minutes) or not 0.0 <= minutes < 60.0:
        return None
    value = deg + minutes / 60.0
    if hemi in {"S", "W"}:
        value = -value
    limit = 90.0 if latitude else 180.0
    return value if -limit <= value <= limit else None


def _course(raw: Optional[str]) -> Optional[float]:
    value = optional_finite_float(raw)
    return None if value is None else value % 360.0


def _mode_valid(mode: Optional[str]) -> Optional[bool]:
    if not mode:
        return None
    return any(c not in {"N", "-"} for c in mode.upper())


class L76KNMEAParser:
    """Checksum-validating, stateful NMEA parser for L76K navigation output."""

    def __init__(self, *, require_checksum: bool = True, max_sentence_length: int = 256):
        self.require_checksum = bool(require_checksum)
        self.max_sentence_length = require_int(max_sentence_length, "gnss.max_sentence_length", minimum=16)
        self._state = _State()
        self._latest: Optional[GNSSFix] = None
        self._lock = threading.RLock()
        self.sentences_parsed = 0
        self.sentences_ignored = 0
        self.parse_errors = 0
        self.checksum_errors = 0

    def latest(self) -> Optional[GNSSFix]:
        with self._lock:
            return self._latest

    def feed(self, sentence: str | bytes, *, receipt_time: Optional[float] = None,
             receipt_monotonic: Optional[float] = None) -> Optional[GNSSFix]:
        wall = time.time() if receipt_time is None else float(receipt_time)
        mono = time.monotonic() if receipt_monotonic is None else float(receipt_monotonic)
        try:
            text = sentence.decode("ascii", errors="strict").strip() if isinstance(sentence, bytes) else str(sentence or "").strip()
        except UnicodeDecodeError as exc:
            self.parse_errors += 1
            raise GNSSProtocolError("NMEA sentence is not ASCII") from exc
        if not text:
            return None
        header = text[1:].split(",", 1)[0].split("*", 1)[0].upper() if text.startswith("$") else ""
        if header.startswith("PCAS"):
            self.sentences_ignored += 1
            return None
        try:
            msg = parse_nmea_sentence(text, require_checksum=self.require_checksum,
                                      max_length=self.max_sentence_length)
        except GNSSProtocolError as exc:
            self.parse_errors += 1
            if "checksum" in str(exc).lower():
                self.checksum_errors += 1
            raise
        with self._lock:
            getattr(self, f"_apply_{msg.sentence_type.lower()}")(msg.fields)
            self._state.sequence += 1
            self._state.talker = msg.talker
            self._state.last_sentence_type = msg.sentence_type
            self.sentences_parsed += 1
            self._latest = self._snapshot(wall, mono)
            return self._latest

    def _snapshot(self, wall: float, mono: float) -> GNSSFix:
        s = self._state
        utc = datetime.combine(s.utc_date, s.utc_time, tzinfo=timezone.utc) if s.utc_date and s.utc_time else None
        return GNSSFix(
            s.sequence, wall, mono, utc, s.latitude_deg, s.longitude_deg,
            s.altitude_m, s.geoid_separation_m, s.speed_mps, s.track_deg,
            s.fix_quality, s.fix_type, s.satellites_used, s.satellites_in_view,
            s.hdop, s.vdop, s.pdop, s.mode,
            bool(s.status_valid is True and s.latitude_deg is not None and s.longitude_deg is not None),
            s.talker, s.last_sentence_type,
        )

    def _position(self, lat, ns, lon, ew):
        lat_v, lon_v = _coord(lat, ns, latitude=True), _coord(lon, ew, latitude=False)
        if lat_v is not None and lon_v is not None:
            self._state.latitude_deg, self._state.longitude_deg = lat_v, lon_v

    def _apply_rmc(self, x):
        s = self._state
        s.utc_time = _utc_time(_f(x, 0)) or s.utc_time
        status = (_f(x, 1) or "").upper()
        if status in {"A", "V"}:
            s.status_valid = status == "A"
        self._position(_f(x, 2), _f(x, 3), _f(x, 4), _f(x, 5))
        knots = optional_finite_float(_f(x, 6), minimum=0.0)
        if knots is not None:
            s.speed_mps = knots * KNOT_TO_MPS
        track = _course(_f(x, 7))
        if track is not None:
            s.track_deg = track
        s.utc_date = _rmc_date(_f(x, 8)) or s.utc_date
        mode = _f(x, 11)
        if mode:
            s.mode = mode.upper()
            if _mode_valid(s.mode) is False:
                s.status_valid = False

    def _apply_gga(self, x):
        s = self._state
        s.utc_time = _utc_time(_f(x, 0)) or s.utc_time
        self._position(_f(x, 1), _f(x, 2), _f(x, 3), _f(x, 4))
        q = optional_int(_f(x, 5), minimum=0)
        if q is not None:
            s.fix_quality, s.status_valid = q, q > 0
        sats = optional_int(_f(x, 6), minimum=0)
        if sats is not None:
            s.satellites_used = sats
        for attr, value in (("hdop", optional_finite_float(_f(x, 7), minimum=0.0)),
                            ("altitude_m", optional_finite_float(_f(x, 8))),
                            ("geoid_separation_m", optional_finite_float(_f(x, 10)))):
            if value is not None:
                setattr(s, attr, value)

    def _apply_gns(self, x):
        s = self._state
        s.utc_time = _utc_time(_f(x, 0)) or s.utc_time
        self._position(_f(x, 1), _f(x, 2), _f(x, 3), _f(x, 4))
        mode = _f(x, 5)
        if mode:
            mode = mode.upper()
            s.mode = mode
            valid = _mode_valid(s.mode)
            if valid is not None:
                s.status_valid = valid
        sats = optional_int(_f(x, 6), minimum=0)
        if sats is not None:
            s.satellites_used = sats
        for attr, value in (("hdop", optional_finite_float(_f(x, 7), minimum=0.0)),
                            ("altitude_m", optional_finite_float(_f(x, 8))),
                            ("geoid_separation_m", optional_finite_float(_f(x, 9)))):
            if value is not None:
                setattr(s, attr, value)

    def _apply_gll(self, x):
        s = self._state
        self._position(_f(x, 0), _f(x, 1), _f(x, 2), _f(x, 3))
        s.utc_time = _utc_time(_f(x, 4)) or s.utc_time
        status = (_f(x, 5) or "").upper()
        if status in {"A", "V"}:
            s.status_valid = status == "A"
        mode = _f(x, 6)
        if mode:
            s.mode = mode.upper()

    def _apply_gsa(self, x):
        s = self._state
        fix_type = optional_int(_f(x, 1), minimum=1, maximum=3)
        if fix_type is not None:
            s.fix_type = fix_type
            if fix_type == 1:
                s.status_valid = False
        for attr, idx in (("pdop", 14), ("hdop", 15), ("vdop", 16)):
            value = optional_finite_float(_f(x, idx), minimum=0.0)
            if value is not None:
                setattr(s, attr, value)

    def _apply_vtg(self, x):
        s = self._state
        track = _course(_f(x, 0))
        if track is not None:
            s.track_deg = track
        kph = optional_finite_float(_f(x, 6), minimum=0.0)
        knots = optional_finite_float(_f(x, 4), minimum=0.0)
        if kph is not None:
            s.speed_mps = kph * KPH_TO_MPS
        elif knots is not None:
            s.speed_mps = knots * KNOT_TO_MPS
        mode = _f(x, 8)
        if mode is not None:
            s.mode = mode.upper()

    def _apply_zda(self, x):
        s = self._state
        s.utc_time = _utc_time(_f(x, 0)) or s.utc_time
        day, month, year = optional_int(_f(x, 1), minimum=1, maximum=31), optional_int(_f(x, 2), minimum=1, maximum=12), optional_int(_f(x, 3), minimum=1, maximum=9999)
        if day and month and year:
            try:
                s.utc_date = date(year, month, day)
            except ValueError:
                pass

    def _apply_gsv(self, x):
        value = optional_int(_f(x, 2), minimum=0)
        if value is not None:
            self._state.satellites_in_view = value


__all__ = [
    "GNSSFix", "NMEASentence", "L76KNMEAParser",
    "nmea_checksum", "parse_nmea_sentence",
]
