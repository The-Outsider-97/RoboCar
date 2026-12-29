"""Vehicle state estimation: wheel distance, IMU, GNSS and magnetic floor markers in one extended Kalman filter.

State: position and heading in the local frame (metres, radians, x forward at start, counter-clockwise positive) and the gyro bias. The motion
model is the car's own; the measurement update is SLAI Control's Kalman update (Joseph form), not a second implementation.

What each sensor contributes, and what it does not:

* wheel ticks  distance travelled. One Hall sensor cannot see direction, so the sign is that of the last non-zero throttle command.
* gyro         turn rate about the measured direction of gravity, so the board may be mounted at any angle. While the car stands still
               the reading *is* the bias and is learned as such.
* steering     turn rate from the bicycle model, only while the gyro is missing, with a much larger uncertainty.
* GNSS         position, after enough distance has been driven to find how the local frame is turned against north. The L76K's metres of
               error make it useful for drift over tens of metres, not for driving around furniture.
* TLV493D      not a compass: one step is 98 uT, the Earth's field about 50 uT. It detects magnets laid at known places, and each one
               passed resets the position error.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]
from src.agents.control.modules.state_estimation import innovation, update
from src.agents.spatial.modules.coordinate_frames import CRSRegistry

from ..hardware.gnss import GNSSFix
from ..main_sensor import SensorReading
from ..wheel_encoder import WheelEncoder
from .world_model import PoseState

logger = get_logger("RoboCar Localization")
_CHI2_2DOF_99 = 9.21


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class LocalTangent:
    """East and north in metres around the first position (WGS84 through SLAI's coordinate registry)."""

    def __init__(self, latitude: float, longitude: float) -> None:
        self._origin = CRSRegistry.geodetic_to_ecef(latitude, longitude)
        a, o = math.radians(latitude), math.radians(longitude)
        self._rotation = np.array([[-math.sin(o), math.cos(o), 0.0], [-math.sin(a) * math.cos(o), -math.sin(a) * math.sin(o), math.cos(a)]])

    def __call__(self, latitude: float, longitude: float) -> np.ndarray:
        return self._rotation @ (CRSRegistry.geodetic_to_ecef(latitude, longitude) - self._origin)


class Localizer:
    STILL_S = 0.5

    def __init__(self, config: Mapping[str, Mapping[str, Any]]) -> None:
        self._c, self._v = config["localization"], config["vehicle"]
        self.encoder = WheelEncoder(config)
        self.markers = np.array(self._c["magnetic_markers"], dtype=float).reshape(-1, 2)
        self.reset()

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        self.x = np.array([x, y, yaw, 0.0, 0.0])                  # x, y, yaw, gyro bias, relative error of the wheel's distance
        self.P = np.diag([1e-4, 1e-4, 1e-4, 0.05 ** 2, self._c["wheel_scale_sigma"] ** 2])
        self._last_pico: Optional[float] = None
        self._still_for = 0.0
        self._direction = 1.0
        self._up: Optional[np.ndarray] = None                     # gravity direction in IMU axes, measured at rest
        self._up_samples: list[np.ndarray] = []
        self._tipped_for = 0.0
        self.yaw_rate = 0.0
        self.travelled_m = 0.0
        self._tangent: Optional[LocalTangent] = None
        self._anchor: Optional[tuple[np.ndarray, np.ndarray]] = None   # (GNSS east/north, local x/y) at the same moment
        self.gnss_yaw: Optional[float] = None                      # local frame -> east/north rotation, once known
        self._field: Optional[np.ndarray] = None
        self._over_marker = False
        self.t: Optional[float] = None
        self.used = {"wheel": False, "gyro": False, "steering_model": False, "gnss": False, "magnet": 0}
        self.rejected = {"gnss": 0, "magnet": 0}

    # ------------------------------------------------------------------------------------------------------------------- prediction
    def on_reading(self, r: SensorReading, *, throttle: float, steering: float) -> None:
        """Advance the state by one frame. ``throttle`` and ``steering`` are the commands in force."""
        if throttle:
            self._direction = math.copysign(1.0, throttle)
        distance = self.encoder.update(r.ticks, r.tick_age_s, r.pico_s)
        dt = 0.0 if self._last_pico is None else r.pico_s - self._last_pico
        self._last_pico, self.t = r.pico_s, r.t
        if not 0.0 < dt < 1.0:                                     # first frame, a Pico restart or a gap: no motion is invented for it
            return
        self.used["wheel"] = distance is not None
        moved = distance or 0.0
        self._still_for = 0.0 if moved or throttle else self._still_for + dt
        still = self._still_for >= self.STILL_S
        self._gravity(r, still, dt)
        rate = self._gyro_rate(r)
        self.used["gyro"], self.used["steering_model"] = rate is not None, rate is None and moved > 0
        if still:
            self.yaw_rate = 0.0
            if rate is not None:
                self._correct([[0, 0, 0, 1, 0]], [rate], [[self._c["gyro_noise_rad_s"] ** 2]])
            return
        raw = self._direction * moved
        step = raw * (1.0 + self.x[4])
        if rate is not None:
            turn, sigma_turn, d_bias = (rate - self.x[3]) * dt, self._c["gyro_noise_rad_s"] * math.sqrt(dt * 0.02), -dt
        else:
            turn = step * math.tan(steering * self._v["max_steer_rad"]) / self._v["wheelbase_m"]
            sigma_turn, d_bias = 0.3 * abs(turn) + 0.02 * abs(step), 0.0
        self.yaw_rate = turn / dt
        heading = self.x[2] + turn / 2
        c, s = math.cos(heading), math.sin(heading)
        F = np.eye(5)
        F[0, 2], F[1, 2], F[2, 3] = -step * s, step * c, d_bias
        F[0, 3], F[1, 3] = -step * s * d_bias / 2, step * c * d_bias / 2
        F[0, 4], F[1, 4] = raw * c, raw * s
        G = np.array([[c, -step * s / 2], [s, step * c / 2], [0, 1], [0, 0], [0, 0]])
        sigma_step = self._c["wheel_slip_fraction"] * math.sqrt(abs(step) * 0.1) + (0.1 if distance is None else 0.0) * dt
        self.x = self.x + np.array([step * c, step * s, turn, 0.0, 0.0])
        self.x[2] = _wrap(self.x[2])
        self.P = F @ self.P @ F.T + G @ np.diag([sigma_step ** 2, sigma_turn ** 2]) @ G.T
        self.P[3, 3] += (1e-4 ** 2) * dt
        self.travelled_m += moved
        self._magnet(r)

    def _gravity(self, r: SensorReading, still: bool, dt: float) -> None:
        if r.accel is None:
            return
        a = np.array(r.accel)
        norm = float(np.linalg.norm(a))
        if self._up is None:
            if self.travelled_m == 0.0 and 8.0 < norm < 11.5:
                self._up_samples.append(a)
                if len(self._up_samples) >= 25:
                    mean = np.mean(self._up_samples, axis=0)
                    self._up, self._up_samples = mean / np.linalg.norm(mean), []
            return
        leaning = norm > 4.0 and float(a @ self._up) / norm < 0.5  # more than 60 degrees from the resting attitude
        self._tipped_for = self._tipped_for + dt if leaning else 0.0

    def _gyro_rate(self, r: SensorReading) -> Optional[float]:
        return None if r.gyro is None or self._up is None else float(np.dot(r.gyro, self._up))

    @property
    def tipped_over(self) -> bool:
        return self._tipped_for > 0.4

    # ------------------------------------------------------------------------------------------------------------------ corrections
    def _correct(self, C: Sequence[Sequence[float]], y: Sequence[float], R: Sequence[Sequence[float]], gate: float = math.inf) -> bool:
        C_, y_, R_ = np.array(C, dtype=float), np.array(y, dtype=float), np.array(R, dtype=float)
        if gate < math.inf and innovation(C_, self.x, self.P, y_, R_)[2] > gate:
            return False
        self.x, self.P, _ = update(C_, self.x, self.P, y_, R_)
        self.x[2] = _wrap(self.x[2])
        return True

    def on_gnss(self, fix: GNSSFix) -> None:
        """Use one GGA fix. Until the frame is aligned, positions only serve to find the alignment."""
        if fix.last_sentence_type != "GGA" or not fix.valid or fix.hdop is None or fix.hdop > self._c["gnss_max_hdop"]:
            return
        lat, lon = fix.latitude_deg, fix.longitude_deg
        if lat is None or lon is None:
            return
        if self._tangent is None:
            self._tangent = LocalTangent(lat, lon)
        here = self._tangent(lat, lon)
        sigma = self._c["gnss_uere_m"] * fix.hdop
        if self._anchor is None:
            self._anchor = (here, self.x[:2].copy())
            return
        if self.gnss_yaw is None:
            there, local = here - self._anchor[0], self.x[:2] - self._anchor[1]
            driven, measured = float(np.linalg.norm(local)), float(np.linalg.norm(there))
            baseline = max(self._c["gnss_alignment_baseline_m"], 3 * sigma)
            if driven < baseline or abs(measured - driven) > 2 * sigma:
                return
            self.gnss_yaw = _wrap(math.atan2(there[1], there[0]) - math.atan2(local[1], local[0]))
            logger.info("Local frame aligned with GNSS after %.1f m: turned %.1f degrees against east", driven, math.degrees(self.gnss_yaw))
        c, s = math.cos(self.gnss_yaw), math.sin(self.gnss_yaw)
        local = self._anchor[1] + np.array([[c, s], [-s, c]]) @ (here - self._anchor[0])
        # The anchor fix has an error of its own, so the variance counts twice.
        ok = self._correct([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], local.tolist(), (np.eye(2) * 2 * sigma ** 2).tolist(), _CHI2_2DOF_99)
        self.used["gnss"] = ok or self.used["gnss"]
        self.rejected["gnss"] += not ok

    def _magnet(self, r: SensorReading) -> None:
        if r.mag_ut is None or r.mag_age_s is None or r.mag_age_s > 0.15:
            return
        field = np.array(r.mag_ut)
        if self._field is None:
            self._field = field
            return
        over = float(np.linalg.norm(field - self._field)) > self._c["magnetic_marker_ut"]
        if not over:
            self._field = 0.98 * self._field + 0.02 * field        # follows the car's own slowly changing field
        elif not self._over_marker and len(self.markers):
            distance = np.linalg.norm(self.markers - self.x[:2], axis=1)
            nearest = int(np.argmin(distance))
            ok = self._correct([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], self.markers[nearest].tolist(), (np.eye(2) * 0.03 ** 2).tolist(), _CHI2_2DOF_99)
            self.used["magnet"] += ok
            self.rejected["magnet"] += not ok
        self._over_marker = over

    # ----------------------------------------------------------------------------------------------------------------------- results
    @property
    def sigma_position_m(self) -> float:
        return math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(self.P[:2, :2])))))

    def pose(self) -> Optional[PoseState]:
        """None until the first frame. Confidence is the probability that the position error is below ``pose_tolerance_m`` (round Gaussian with
        the larger of the two axes, so it errs on the low side)."""
        if self.t is None:
            return None
        sigma = max(self.sigma_position_m, 1e-6)
        confidence = 1.0 - math.exp(-self._c["pose_tolerance_m"] ** 2 / (2 * sigma ** 2))
        return PoseState(float(self.x[0]), float(self.x[1]), float(self.x[2]), self._direction * self.encoder.speed_mps, self.yaw_rate, confidence, self.t)

    def health(self) -> dict[str, Any]:
        return {"sigma_position_m": round(self.sigma_position_m, 3), "sigma_yaw_rad": round(math.sqrt(max(0.0, float(self.P[2, 2]))), 4),
                "gyro_bias_rad_s": round(float(self.x[3]), 5), "wheel_scale_error": round(float(self.x[4]), 4), "gravity_found": self._up is not None, "used": dict(self.used), "rejected": dict(self.rejected),
                "gnss_aligned": self.gnss_yaw is not None, "travelled_m": round(self.travelled_m, 2), "encoder": self.encoder.health()}


__all__ = ["Localizer", "LocalTangent"]
