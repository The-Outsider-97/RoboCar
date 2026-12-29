"""The actuator boundary: steering servo and ESC on the PCA9685, and the speed controller.

There is one PWM backend for the vehicle and one for the simulator. The caller chooses; a PCA9685 that does not answer is an error and is
never replaced by the simulated one.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

from .hardware.PCA9685 import PCA9685
from .utils.rc_errors import ControlError, HardwareError
from .utils.rc_helpers import clamp, normalize_signed_command, optional_finite_float

logger = get_logger("RoboCar Motion")


class PulseWriter(Protocol):
    simulated: bool

    def write_us(self, channel: int, pulse_us: int) -> None: ...
    def close(self) -> None: ...


class PCA9685Writer:
    """Pulses on the real board. Both actuator channels are neutral before the outputs are used for the first time."""

    simulated = False

    def __init__(self, *, bus: int, address: int, frequency_hz: int) -> None:
        try:
            self._pwm = PCA9685(bus, address, frequency_hz)
        except Exception as exc:                                  # noqa: BLE001
            raise HardwareError("PCA9685", "initialize", f"{type(exc).__name__}: {exc}") from exc
        self._counts_per_us = 4096 * frequency_hz / 1_000_000

    def write_us(self, channel: int, pulse_us: int) -> None:
        self._pwm.set_pwm(channel, 0, round(pulse_us * self._counts_per_us))

    def set_severity(self, color: Optional[str]) -> None:
        if color is None:
            self._pwm.clear_severity_leds()
        else:
            self._pwm.set_severity_led(color)

    def close(self) -> None:
        self._pwm.close()


class MotionController:
    """Normalized throttle and steering in, two pulses out. A failed write commands neutral and latches a fault."""

    def __init__(self, config: Mapping[str, Mapping[str, Any]], writer: PulseWriter, *, throttle_channel: int, steering_channel: int) -> None:
        self._m, self._writer = config["motion"], writer
        self._throttle_ch, self._steering_ch = throttle_channel, steering_channel
        self.throttle = self.steering = 0.0
        self.fault: Optional[str] = None
        self.stop()

    @property
    def simulated(self) -> bool:
        return self._writer.simulated

    def pulses(self, throttle: float, steering: float) -> tuple[int, int]:
        m = self._m
        up, down = m["esc_max_us"] - m["esc_neutral_us"], m["esc_neutral_us"] - m["esc_min_us"]
        if m["steering_inverted"]:
            steering = -steering
        right, left = m["servo_max_us"] - m["servo_center_us"], m["servo_center_us"] - m["servo_min_us"]
        return (round(m["esc_neutral_us"] + throttle * (up if throttle > 0 else down)),
                round(m["servo_center_us"] + steering * (right if steering > 0 else left)))

    def send(self, throttle: float, steering: float) -> None:
        throttle, steering = normalize_signed_command(throttle, "throttle"), normalize_signed_command(steering, "steering")
        if throttle < 0 and not self._m["reverse_enabled"]:
            raise ControlError("throttle", throttle, "motion.reverse_enabled is false: what the ESC does below neutral is not confirmed")
        esc, servo = self.pulses(throttle, steering)
        try:
            self._writer.write_us(self._steering_ch, servo)
            self._writer.write_us(self._throttle_ch, esc)
        except Exception as exc:                                  # noqa: BLE001
            self._failed("write", exc)
        self.throttle, self.steering = throttle, steering

    def _failed(self, operation: str, exc: BaseException) -> None:
        self.fault = f"{operation}: {type(exc).__name__}: {exc}"
        logger.critical("Actuator write failed (%s); commanding neutral", self.fault)
        for channel, pulse in ((self._throttle_ch, self._m["esc_neutral_us"]), (self._steering_ch, self._m["servo_center_us"])):
            try:
                self._writer.write_us(channel, pulse)
            except Exception as again:                            # noqa: BLE001
                logger.critical("Neutral on channel %s could not be written: %s", channel, again)
        self.throttle = self.steering = 0.0
        raise HardwareError("PCA9685", operation, self.fault) from exc

    def stop(self) -> None:
        """Motor neutral first, then wheels straight."""
        try:
            self._writer.write_us(self._throttle_ch, self._m["esc_neutral_us"])
            self._writer.write_us(self._steering_ch, self._m["servo_center_us"])
        except Exception as exc:                                  # noqa: BLE001
            self._failed("stop", exc)
        self.throttle = self.steering = 0.0

    def severity(self, color: Optional[str]) -> None:
        """Severity LED on the same board. It is an indicator: a failure is logged and never stops or moves the car."""
        show = getattr(self._writer, "set_severity", None)
        if callable(show):
            try:
                show(color)
            except Exception as exc:                              # noqa: BLE001
                logger.warning("Severity LED: %s", exc)

    def status(self) -> dict[str, Any]:
        return {"mode": "simulation" if self.simulated else "hardware", "throttle": self.throttle, "steering": self.steering, "fault": self.fault}

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._writer.close()


class SpeedController:
    """Feedforward plus PI on the speed error, forward only: slowing down means less throttle, never a pulse below neutral.

    ``reference`` is the speed that a good drive would have by now: the wanted speed after a delay of ``RESPONSE_S``. The distance to it is what
    drives are judged by and what tuning minimizes; the distance to the wanted speed itself mostly counts how often that speed changed."""

    RESPONSE_S = 0.35

    def __init__(self, config: Mapping[str, Mapping[str, Any]]) -> None:
        s = config["speed"]
        self.feedforward, self.kp, self.ki, self.max_throttle = s["feedforward"], s["kp"], s["ki"], s["max_throttle"]
        self._integral = self.reference = 0.0

    def reset(self) -> None:
        self._integral = self.reference = 0.0

    def update(self, desired_mps: float, measured_mps: float, dt: float) -> float:
        desired, measured = optional_finite_float(desired_mps, minimum=0.0), optional_finite_float(measured_mps)
        if desired is None or measured is None or not dt > 0:
            raise ControlError("speed", (desired_mps, measured_mps, dt), "finite speeds and a positive interval are required")
        if desired == 0.0:
            self.reset()
            return 0.0
        self.reference += (desired - self.reference) * min(1.0, dt / self.RESPONSE_S)
        error = desired - measured
        raw = self.feedforward * desired + self.kp * error + self.ki * (self._integral + error * dt)
        if 0.0 < raw < self.max_throttle or (raw >= self.max_throttle) != (error > 0):
            self._integral += error * dt                          # frozen while the output is limited in the same direction
        return clamp(raw, 0.0, self.max_throttle)


__all__ = ["MotionController", "PCA9685Writer", "PulseWriter", "SpeedController"]
