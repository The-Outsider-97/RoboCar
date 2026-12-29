"""The vehicle's wiring as data: loading, conflict validation and the Pico pin file.

``configs/hardware.yaml`` is the only source. :func:`validate` reports what is electrically or logically wrong with it; an ``error`` stops
the application from starting on the vehicle.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from applications.tools.config import load_document
from applications.tools.startup import Finding

from ..utils.rc_errors import ConfigurationError

APP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_HARDWARE = APP_DIR / "configs" / "hardware.yaml"
FIRMWARE_DIR = APP_DIR / "firmware" / "pico"
PROFILES = ("uart0_shared", "usb", "gnss_uart1", "gnss_isolated")
STATUSES = ("confirmed", "repository", "unconfirmed", "absent")
LEGACY_I2C0 = (4, 5)

# RP2040: header pin of each GPIO on the Pico, and the pins each peripheral signal can use (RP2040 datasheet, GPIO functions).
PICO_PIN = {0: 1, 1: 2, 2: 4, 3: 5, 4: 6, 5: 7, 6: 9, 7: 10, 8: 11, 9: 12, 10: 14, 11: 15, 12: 16, 13: 17, 14: 19, 15: 20, 16: 21, 17: 22, 18: 24,
            19: 25, 20: 26, 21: 27, 22: 29, 26: 31, 27: 32, 28: 34}
PI_PIN = {2: 3, 3: 5, 4: 7, 14: 8, 15: 10, 17: 11, 18: 12, 27: 13, 22: 15, 23: 16, 24: 18, 10: 19, 9: 21, 25: 22, 11: 23, 8: 24, 7: 26, 0: 27, 1: 28,
          5: 29, 6: 31, 12: 32, 13: 33, 19: 35, 16: 36, 26: 37, 20: 38, 21: 40}
PICO_FUNCTION = {
    "i2c0_sda": {0, 4, 8, 12, 16, 20}, "i2c0_scl": {1, 5, 9, 13, 17, 21}, "i2c1_sda": {2, 6, 10, 14, 18, 26}, "i2c1_scl": {3, 7, 11, 15, 19, 27},
    "link_tx": {0, 12, 16}, "link_rx": {1, 13, 17}}
PI_FUNCTION = {"i2c1_sda": {2}, "i2c1_scl": {3}, "link_tx": {14}, "link_rx": {15}}


@dataclass(frozen=True)
class HardwareMap:
    data: Mapping[str, Any]

    @property
    def profile(self) -> str:
        return str(self.data["link"]["profile"])

    @property
    def full_duplex(self) -> bool:
        return self.profile != "uart0_shared"

    @property
    def has_gnss(self) -> bool:
        return self.profile != "gnss_isolated" and self.device("gnss")["status"] != "absent"

    @property
    def pi_tx_must_float(self) -> bool:
        """The L76K drives GP1 in these profiles, so the Pi must not."""
        return self.profile in ("uart0_shared", "usb")

    def device(self, name: str) -> Mapping[str, Any]:
        return self.data["devices"][name]

    def confirmed(self, name: str) -> bool:
        return self.device(name)["status"] == "confirmed"

    def present(self, name: str) -> bool:
        """Good enough to use when it answers: stated by the owner or by earlier working code."""
        return self.device(name)["status"] in ("confirmed", "repository")

    def pin(self, board: str, name: str) -> int:
        return int(self.data[board][name]["gpio"])

    def pico_pins(self) -> dict[str, Any]:
        """Everything the firmware needs, already resolved for the link profile."""
        g = lambda name: self.pin("pico", name)                                               # noqa: E731
        i2c0 = (g("i2c0_sda"), g("i2c0_scl"))
        candidates = [i2c0]
        gnss_uses_legacy = self.profile == "gnss_uart1"
        if self.data["pico"]["i2c0_sda"]["status"] != "confirmed" and i2c0 != LEGACY_I2C0 and not gnss_uses_legacy:
            candidates.append(LEGACY_I2C0)
        xshut_known = self.data["pico"]["tof_xshut"]["status"] == "confirmed"
        gnss_uart = {"uart0_shared": (0, g("link_tx"), g("link_rx")), "usb": (0, g("link_tx"), g("link_rx")), "gnss_uart1": (1, 4, 5)}
        return {
            "PROFILE": self.profile, "LINK_BAUD": int(self.data["link"]["baud"]), "LINK_UART": (0, g("link_tx"), g("link_rx")),
            "GNSS_UART": gnss_uart.get(self.profile) if self.has_gnss else None, "I2C0": 0, "I2C0_CANDIDATES": tuple(candidates),
            "I2C1": (1, g("i2c1_sda"), g("i2c1_scl")), "IMU_ADDRESS": int(self.device("imu")["address"]),
            "MAG_ADDRESS": int(self.device("magnetometer")["address"]), "TOF_ADDRESS": int(self.device("tof")["address"]),
            "TOF_XSHUT": g("tof_xshut") if xshut_known else None, "SONAR_FRONT": (g("sonar_front_trig"), g("sonar_front_echo")),
            "SONAR_REAR": (g("sonar_rear_trig"), g("sonar_rear_echo")), "HALL": g("hall"), "HALL_MIN_US": 1500,
            "LEDS": {"white": g("led_white"), "red": g("led_red"), "front": g("led_front_yellow"), "rear": g("led_rear_yellow")}}

    def pinmap_hash(self) -> str:
        """What the Pico reports in its health frame, so a Pico running other pins than this file is noticed."""
        return hashlib.sha256(json.dumps(self.pico_pins(), sort_keys=True).encode()).hexdigest()[:8]


def load_hardware(path: str | Path | None = None, *, profile: str | None = None) -> HardwareMap:
    source = Path(path) if path else DEFAULT_HARDWARE
    if not source.is_file():
        raise ConfigurationError("hardware.file", str(source), ("an existing hardware.yaml", ""))
    data, note = load_document(source)
    if note or data.get("schema") != "robocar.hardware.v1":
        raise ConfigurationError("hardware.schema", note or data.get("schema"), ("robocar.hardware.v1", ""))
    if profile:
        data = {**data, "link": {**data["link"], "profile": profile}}
    if data["link"].get("profile") not in PROFILES:
        raise ConfigurationError("link.profile", data["link"].get("profile"), PROFILES)
    for name, device in data["devices"].items():
        if device.get("status") not in STATUSES:
            raise ConfigurationError(f"devices.{name}.status", device.get("status"), STATUSES)
    return HardwareMap(data)


def _board(hw: HardwareMap, board: str, header: Mapping[int, int], functions: Mapping[str, set[int]], out: list[Finding]) -> None:
    used: dict[int, str] = {}
    for name, spec in hw.data[board].items():
        if not isinstance(spec, Mapping):
            continue
        gpio = spec.get("gpio")
        if gpio not in header:
            out.append(Finding(f"{board}.{name}", "error", f"GPIO {gpio} is not on the header", "Correct configs/hardware.yaml."))
            continue
        if spec.get("pin") != header[gpio]:
            out.append(Finding(f"{board}.{name}", "error", f"GPIO {gpio} is header pin {header[gpio]}, the file says {spec.get('pin')}", "Correct the pin or the GPIO."))
        if name in functions and gpio not in functions[name]:
            out.append(Finding(f"{board}.{name}", "error", f"GPIO {gpio} cannot carry {name}", f"Possible pins: {sorted(functions[name])}."))
        if gpio in used:
            out.append(Finding(f"{board}.{name}", "error", f"GPIO {gpio} is already used by {used[gpio]}", "Give one of the two another pin."))
        used[gpio] = name


def validate(hw: HardwareMap) -> list[Finding]:
    """Conflicts (error), open questions (warn) and what was decided about the shared UART (ok)."""
    out: list[Finding] = []
    _board(hw, "pico", PICO_PIN, PICO_FUNCTION, out)
    _board(hw, "pi5", PI_PIN, PI_FUNCTION, out)
    pico_gpios = {s["gpio"]: n for n, s in hw.data["pico"].items() if isinstance(s, Mapping)}

    if hw.profile == "gnss_uart1":
        clash = [pico_gpios[g] for g in LEGACY_I2C0 if g in pico_gpios]
        if clash:
            out.append(Finding("Pico link", "error", f"L76K jumper position B needs GP4/GP5, but {', '.join(clash)} is there", "Move that device or choose another link profile."))
    messages = {
        "uart0_shared": ("warn", "L76K and Pi share GP0/GP1; the Pi's TXD is released, so nothing can be sent to the Pico (lights follow its local rule)",
                         "For both directions: set link.profile to usb (USB cable) or gnss_uart1 (L76K jumpers H1/H2 to B, GP4/GP5 free)."),
        "usb": ("ok", "both directions over USB; the L76K owns GP0/GP1 and the Pi's TXD is released", ""),
        "gnss_uart1": ("ok", "both directions on GP0/GP1; GNSS on GP4/GP5", ""),
        "gnss_isolated": ("ok", "both directions on GP0/GP1; no GNSS", "")}
    out.append(Finding("Pico link", *messages[hw.profile]))

    addresses: dict[tuple[str, int], str] = {}
    channels: dict[int, str] = {}
    for name, device in hw.data["devices"].items():
        if device["status"] == "absent":
            continue
        if "address" in device:                                   # a device behind the IMU bypass is on the IMU's bus and is checked with it
            address = int(device["address"])
            if not 0x08 <= address <= 0x77:
                out.append(Finding(name, "error", f"0x{address:02X} is not a usable 7-bit I2C address", "Correct the address."))
            key = (str(device["bus"]), address)
            if key in addresses:
                out.append(Finding(name, "error", f"same address 0x{address:02X} as {addresses[key]} on {device['bus']}", "Change one address."))
            addresses[key] = name
            board, bus = str(device["bus"]).split(".")
            if f"{bus}_sda" not in hw.data[board]:
                out.append(Finding(name, "error", f"bus {device['bus']} has no pins", "Add its SDA and SCL."))
        for channel in [device["pwm_channel"]] if "pwm_channel" in device else device.get("pwm_channels", []):
            if not 0 <= channel <= 15:
                out.append(Finding(name, "error", f"PCA9685 has no channel index {channel}", "Use 0 to 15."))
            if channel in channels:
                out.append(Finding(name, "error", f"PCA9685 channel {channel} is already used by {channels[channel]}", "Give one of the two another channel."))
            channels[channel] = name
    open_items = [n for n, d in hw.data["devices"].items() if d["status"] == "unconfirmed"]
    open_items += [f"{b}.{n}" for b in ("pico", "pi5") for n, s in hw.data[b].items() if isinstance(s, Mapping) and s["status"] == "unconfirmed"]
    if open_items:
        out.append(Finding("Unconfirmed hardware", "warn", ", ".join(open_items), "Check on the vehicle, then set the status in configs/hardware.yaml (docs/HARDWARE.md)."))
    if not any(f.status == "error" for f in out):
        out.append(Finding("Wiring", "ok", f"no pin, bus, address or channel conflict (pin map {hw.pinmap_hash()})"))
    return out


def pin_file(hw: HardwareMap) -> str:
    lines = ['"""Generated from configs/hardware.yaml by `python -m applications.RoboCar --export-firmware`. Do not edit."""']
    lines += [f"{key} = {value!r}" for key, value in hw.pico_pins().items()]
    return "\n".join([*lines, f"PINMAP_HASH = {hw.pinmap_hash()!r}", ""])


def export_firmware(hw: HardwareMap, target: Path) -> list[Path]:
    """Copy the MicroPython files to ``target`` together with a pin file for this wiring."""
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for source in sorted(FIRMWARE_DIR.glob("*.py")):
        if source.name not in ("__init__.py", "rc_pins.py"):
            written.append(Path(shutil.copyfile(source, target / source.name)))
    (target / "rc_pins.py").write_text(pin_file(hw), encoding="utf-8")
    return [*written, target / "rc_pins.py"]


__all__ = ["HardwareMap", "load_hardware", "validate", "pin_file", "export_firmware", "PROFILES", "DEFAULT_HARDWARE"]
