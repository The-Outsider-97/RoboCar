"""Shared pieces: the real control code on a virtual clock. Only the two hardware ends are simulated (modules/simulation.py)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.RoboCar.main_sensor import SensorBus                                  # noqa: E402
from applications.RoboCar.modules.simulation import SimulatedCar, box                   # noqa: E402
from applications.RoboCar.modules.vehicle_core import VehicleCore                       # noqa: E402
from applications.RoboCar.motion_controller import MotionController                     # noqa: E402
from applications.RoboCar.utils.config import load_config                               # noqa: E402


class Bench:
    """One car and its control loop. ``run`` advances the clock tick by tick."""

    def __init__(self, walls=None, overrides=None, estop=None, estop_confirmed=False, full_duplex=True, **car):
        self.now = 100.0
        self.config = load_config(simulate=True, overrides=overrides)
        self.car = SimulatedCar(self.config, walls=box(-3, -3, 12, 3) if walls is None else walls, clock=lambda: self.now, **car)
        self.bus = SensorBus(lambda: self.car, full_duplex=full_duplex, clock=lambda: self.now)
        self.bus.open()
        self.motion = MotionController(self.config, self.car, throttle_channel=0, steering_channel=1)
        self.core = VehicleCore(self.config, self.bus, self.motion, estop=estop, estop_confirmed=estop_confirmed, clock=lambda: self.now)

    def run(self, seconds, until=None):
        for _ in range(round(seconds * self.config["control"]["rate_hz"])):
            self.now += 1.0 / self.config["control"]["rate_hz"]
            self.core.tick()
            if until and until():
                return True
        return False

    def drive(self, route, seconds=40, **options):
        """Start the route after a second of rest and run until it ends. Returns the segment's summary."""
        if self.core.bus.latest is None:
            self.run(1.5)
        started = self.core.drive_route(route, **options)
        assert started["accepted"], started
        assert self.run(seconds, lambda: self.core.segment is None)
        return self.core.last_segment

    @property
    def error_m(self):
        pose = self.core.localizer.pose()
        return ((pose.x_m - self.car.x) ** 2 + (pose.y_m - self.car.y) ** 2) ** 0.5

    @property
    def esc_us(self):
        return next(us for _, channel, us in reversed(self.car.pulses) if channel == 0)


@pytest.fixture
def bench():
    return Bench
