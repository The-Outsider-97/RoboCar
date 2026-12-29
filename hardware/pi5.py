"""Raspberry Pi 5 pins the application itself uses: the emergency-stop input and the UART pin that has to be released."""
from __future__ import annotations

import shutil
import subprocess
from typing import Any

from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

from ..utils.rc_errors import HardwareError

logger = get_logger("RoboCar Pi 5")


def release_uart_tx(gpio: int) -> None:
    """Make the Pi's TXD an input and verify it. While the L76K is on the same wire, two outputs would otherwise fight over it."""
    tool = shutil.which("pinctrl")
    if tool is None:
        raise HardwareError(f"GPIO{gpio}", "release UART TXD", "the `pinctrl` command of Raspberry Pi OS was not found, so the shared GP1 wire cannot be made safe")
    done = subprocess.run([tool, "set", str(gpio), "ip", "pn"], capture_output=True, text=True, timeout=5)
    state = subprocess.run([tool, "get", str(gpio)], capture_output=True, text=True, timeout=5)
    if done.returncode or f"{gpio}: ip" not in " ".join(state.stdout.split()):
        raise HardwareError(f"GPIO{gpio}", "release UART TXD", (done.stderr or state.stdout or "no answer").strip())
    logger.info("GPIO%s released: the L76K is the only driver of the Pico's GP1", gpio)


class EStopInput:
    """The emergency-stop switch. ``pressed()`` is read on every control tick, without SLAI and without an event queue in between."""

    def __init__(self, gpio: int, *, active_low: bool, pin_factory: Any = None) -> None:
        try:
            from gpiozero import DigitalInputDevice  # type: ignore

            self._device = DigitalInputDevice(gpio, pull_up=active_low, pin_factory=pin_factory)
        except Exception as exc:                                  # noqa: BLE001 - any failure means there is no working stop input
            raise HardwareError(f"GPIO{gpio}", "open emergency-stop input", f"{type(exc).__name__}: {exc}") from exc

    def pressed(self) -> bool:
        return bool(self._device.is_active)

    def close(self) -> None:
        self._device.close()


__all__ = ["EStopInput", "release_uart_tx"]
