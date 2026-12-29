"""``python -m applications.RoboCar`` from the SLAI folder."""
from applications.RoboCar.app import main

if __name__ == "__main__":                       # the vehicle process imports this module again under another name and must not start the application
    raise SystemExit(main())
