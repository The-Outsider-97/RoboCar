"""RoboCar settings: ``configs/rc_configs.yaml`` read through SLAI's ConfigRepository, checked key by key.

A misspelled key, a wrong type or a value out of range is an error that names the setting. ``null`` is allowed only for the values that have
to be measured on the vehicle, and stays ``None``: nothing downstream replaces it with a default.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping

from applications.tools.config import load_document

from .rc_errors import ConfigurationError

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rc_configs.yaml"

_num = lambda low, high, null=False: ("number", low, high, null)                        # noqa: E731
_int = lambda low, high: ("int", low, high, False)                                      # noqa: E731
_bool = ("bool", None, None, False)
SCHEMA: dict[str, dict[str, tuple]] = {
    "vehicle": {"wheelbase_m": _num(0.05, 2), "max_steer_rad": _num(0.05, 1.2), "wheel_diameter_m": _num(0.01, 1), "ticks_per_rev": _int(1, 10000),
                "gear_ratio": _num(0.01, 100), "front_overhang_m": _num(0, 1), "width_m": _num(0.03, 2)},
    "motion": {"pwm_freq_hz": _int(40, 100), **{f"{d}_{k}_us": _int(500, 2500) for d in ("esc", "servo") for k in ("min", "max")},
               "esc_neutral_us": _int(500, 2500), "servo_center_us": _int(500, 2500), "steering_inverted": _bool, "reverse_enabled": _bool},
    "speed": {"feedforward": _num(0, 10), "kp": _num(0, 20), "ki": _num(0, 20), "max_throttle": _num(0.01, 1), "dead_band": _num(0, 0.5)},
    "control": {"rate_hz": _int(10, 200), "lookahead_m": _num(0.05, 5), "lookahead_time_s": _num(0, 5), "goal_tolerance_m": _num(0.01, 2),
                "max_lateral_accel_mps2": _num(0.05, 10)},
    "safety": {"calibrated": _bool, "max_speed_mps": _num(0.01, 6, True), "stop_margin_m": _num(0.02, 5, True),
               "max_deceleration_mps2": _num(0.05, 10, True), "reaction_time_s": _num(0, 2, True), "range_max_age_s": _num(0.05, 2),
               "single_front_sensor_speed_mps": _num(0, 6), "blocked_timeout_s": _num(0.1, 60), "manual_max_throttle": _num(0, 1),
               "manual_max_duration_s": _num(0.05, 10), "require_e_stop_input": _bool},
    "watchdog": {"sensor_frame_timeout_s": _num(0.02, 2), "pico_heartbeat_timeout_s": _num(0.2, 30), "control_cycle_deadline_s": _num(0.005, 1),
                 "startup_grace_s": _num(0.1, 60)},
    "localization": {"gyro_noise_rad_s": _num(1e-5, 1), "wheel_slip_fraction": _num(0, 1), "wheel_scale_sigma": _num(0, 0.5), "gnss_uere_m": _num(0.1, 50), "gnss_max_hdop": _num(0.5, 20),
                     "gnss_alignment_baseline_m": _num(1, 500), "pose_tolerance_m": _num(0.02, 10), "magnetic_marker_ut": _num(300, 130000),
                     "magnetic_markers": ("points", None, None, False)},
    "mapping": {"size_m": _num(2, 100), "resolution_m": _num(0.02, 1), "inflation_m": _num(0, 2)},
    "power": {"v_warn": _num(0, 60), "v_critical": _num(0, 60)},
    "lighting": {"obstacle_start_m": _num(0.05, 5), "obstacle_full_rate_m": _num(0.01, 5), "obstacle_slow_hz": ("pair", 0.1, 20, False),
                 "obstacle_fast_hz": ("pair", 0.1, 20, False), "turn_activation_m": _num(0.05, 20), "turn_blink_hz": _num(0.1, 20),
                 "parking_pulse_hz": _num(0.1, 20), "parking_duration_s": _num(0.1, 600)},
    "kpi": {"near_miss_distance_m": _num(0, 5, True)},
    "mission": {"max_replans": _int(0, 50), "rehearsal_samples": _int(1, 1000), "min_confidence": _num(0, 1), "max_segment_s": _num(1, 44)},
    "adaptation": {"rules": ("mapping", None, None, False)},
}


def _check(name: str, value: Any, rule: tuple) -> Any:
    kind, low, high, nullable = rule
    if value is None and nullable:
        return None
    number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    good = {"number": number, "int": type(value) is int, "bool": type(value) is bool, "mapping": isinstance(value, Mapping),
            "pair": isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) and low <= v <= high for v in value) and value[0] <= value[1]
            if kind == "pair" else False,
            "points": isinstance(value, list) and all(isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) for p in value)
            if kind == "points" else False}[kind]
    if not good or (kind in ("number", "int") and not low <= value <= high):
        raise ConfigurationError(name, value, (low, high))
    return float(value) if kind == "number" else copy.deepcopy(value)


def load_config(path: str | Path | None = None, *, simulate: bool = False, overrides: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Checked settings by section. With ``simulate`` the ``simulation`` section replaces the values it names; without it that section is not used."""
    source = Path(path).expanduser() if path else DEFAULT_CONFIG
    if not source.is_file():
        raise ConfigurationError("configuration file", str(source), ("an existing YAML file", ""))
    raw, note = load_document(source)
    if note:
        raise ConfigurationError("configuration file", note, ("SLAI's ConfigRepository", ""))
    simulation = raw.pop("simulation", None) or {}
    for layer in ([simulation] if simulate else []) + ([overrides] if overrides else []):
        for section, values in layer.items():
            raw[section] = {**(raw.get(section) or {}), **values}
    unknown = sorted(set(raw) - set(SCHEMA)) + [f"{s}.{k}" for s in SCHEMA for k in (raw.get(s) or {}) if k not in SCHEMA[s]]
    if unknown:
        raise ConfigurationError(unknown[0], "unknown setting", ("a setting listed in configs/rc_configs.yaml", ""))
    config: dict[str, dict[str, Any]] = {}
    for section, rules in SCHEMA.items():
        given = raw.get(section) or {}
        missing = [k for k in rules if k not in given]
        if missing:
            raise ConfigurationError(f"{section}.{missing[0]}", "missing", ("a value", ""))
        config[section] = {key: _check(f"{section}.{key}", given[key], rule) for key, rule in rules.items()}
    m, p, light = config["motion"], config["power"], config["lighting"]
    if not m["esc_min_us"] < m["esc_neutral_us"] < m["esc_max_us"] or not m["servo_min_us"] < m["servo_center_us"] < m["servo_max_us"]:
        raise ConfigurationError("motion pulse widths", m, ("minimum < neutral < maximum", ""))
    if p["v_critical"] > p["v_warn"]:
        raise ConfigurationError("power.v_critical", p["v_critical"], (0, p["v_warn"]))
    if light["obstacle_full_rate_m"] >= light["obstacle_start_m"]:
        raise ConfigurationError("lighting.obstacle_full_rate_m", light["obstacle_full_rate_m"], (0, light["obstacle_start_m"]))
    return config


CALIBRATION_KEYS = ("max_speed_mps", "stop_margin_m", "max_deceleration_mps2", "reaction_time_s")


def missing_calibration(config: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Safety values that have to be measured before a route may be driven."""
    safety = config["safety"]
    missing = [f"safety.{k}" for k in CALIBRATION_KEYS if safety[k] is None]
    return missing + ([] if safety["calibrated"] else ["safety.calibrated"])


__all__ = ["load_config", "missing_calibration", "DEFAULT_CONFIG", "SCHEMA"]
