"""Shared helper primitives for the RoboCar subsystem.

Finite-number checks, validated commands and the PCA9685 pulse conversion. Standard library only.
"""

from __future__ import annotations

import math

from numbers import Real
from typing import Any, Optional

from .rc_errors import ConfigurationError, ControlError



def _to_float(value: Any) -> Optional[float]:
    """Best-effort float conversion retained for backward compatibility.

    Unlike :func:`optional_finite_float`, this helper does not reject ``NaN`` or
    infinity; callers that consume physical measurements should normally use the
    finite variant below.
    """

    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def optional_finite_float(
    value: Any,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> Optional[float]:
    """Return a finite bounded float, or ``None`` for absent/invalid input."""

    converted = _to_float(value)
    if converted is None or not math.isfinite(converted):
        return None
    if minimum is not None and converted < float(minimum):
        return None
    if maximum is not None and converted > float(maximum):
        return None
    return converted


def optional_int(
    value: Any,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> Optional[int]:
    """Return a bounded integer, or ``None`` for absent/invalid input."""

    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, int):
            converted = value
        elif isinstance(value, Real):
            numeric = float(value)
            if not math.isfinite(numeric) or not numeric.is_integer():
                return None
            converted = int(numeric)
        elif isinstance(value, str):
            converted = int(value.strip(), 10)
        else:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if minimum is not None and converted < int(minimum):
        return None
    if maximum is not None and converted > int(maximum):
        return None
    return converted


def require_finite_float(
    value: Any,
    parameter: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """Return a validated configuration float or raise ``ConfigurationError``."""

    converted = optional_finite_float(value, minimum=minimum, maximum=maximum)
    if converted is None:
        raise ConfigurationError(
            parameter=parameter,
            value=value,
            valid_range=(minimum, maximum),
        )
    return converted


def require_int(
    value: Any,
    parameter: str,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Return a validated configuration integer or raise ``ConfigurationError``."""

    converted = optional_int(value, minimum=minimum, maximum=maximum)
    if converted is None:
        raise ConfigurationError(
            parameter=parameter,
            value=value,
            valid_range=(minimum, maximum),
        )
    return converted


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp a finite value to an inclusive interval.

    Invalid or inverted intervals fail explicitly rather than producing a
    plausible but incorrect control value.
    """

    candidate = optional_finite_float(value)
    lower = optional_finite_float(minimum)
    upper = optional_finite_float(maximum)
    if candidate is None or lower is None or upper is None:
        raise ValueError("clamp requires finite numeric values")
    if lower > upper:
        raise ValueError("minimum cannot be greater than maximum")
    return max(lower, min(upper, candidate))


def normalize_signed_command(value: Any, name: str) -> float:
    """Validate a normalized actuator command in ``[-1, 1]``.

    A ``ControlError`` is used here because invalid commands must never be
    silently clamped at the physical hardware boundary.  Upstream policy may
    clamp intentionally before calling this helper.
    """

    converted = optional_finite_float(value)
    if converted is None or converted < -1.0 or converted > 1.0:
        raise ControlError(
            controller=name,
            command=value,
            actual="expected finite normalized command in [-1.0, 1.0]",
        )
    return converted


__all__ = [
    "_to_float",
    "optional_finite_float",
    "optional_int",
    "require_finite_float",
    "require_int",
    "clamp",
    "normalize_signed_command",
]
