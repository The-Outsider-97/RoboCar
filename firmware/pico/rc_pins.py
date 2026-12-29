"""Generated from configs/hardware.yaml by `python -m applications.RoboCar --export-firmware`. Do not edit."""
PROFILE = 'uart0_shared'
LINK_BAUD = 115200
LINK_UART = (0, 0, 1)
GNSS_UART = (0, 0, 1)
I2C0 = 0
I2C0_CANDIDATES = ((8, 9), (4, 5))
I2C1 = (1, 6, 7)
IMU_ADDRESS = 104
MAG_ADDRESS = 94
TOF_ADDRESS = 41
TOF_XSHUT = None
SONAR_FRONT = (10, 11)
SONAR_REAR = (14, 15)
HALL = 13
HALL_MIN_US = 1500
LEDS = {'white': 16, 'red': 18, 'front': 2, 'rear': 22}
PINMAP_HASH = 'c69e47d0'
