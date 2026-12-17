"""Bench smoke test for a Julabo circulator.

Not collected by CI. Connect the bath before running. The default setpoint is
25.0 °C; pass ``--target`` to use another value. The script reads the version,
status, and bath temperature, writes the setpoint, and turns the circulator
on. If that start succeeded, a ``finally`` block turns it off. The original
setpoint is restored when this script changed it.
"""

import argparse

from poulet_py import LOGGER, setup_logging
from poulet_py.hardware.stimulator.julabo import JulaboChiller

SAFE_TARGET_C = 25.0


def main() -> None:
    """Query the bath, set the smoke-test setpoint, and pulse the circulator."""
    parser = argparse.ArgumentParser(description="Julabo bench smoke test. Not part of CI.")
    parser.add_argument(
        "--port",
        default=None,
        help="Serial port. When omitted, JulaboChiller reads CHILLER_PORT.",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=SAFE_TARGET_C,
        help="Working-temperature setpoint in degrees Celsius.",
    )
    args = parser.parse_args()
    setup_logging(LOGGER, level="info")

    if args.port:
        chiller = JulaboChiller(port=args.port)
    else:
        chiller = JulaboChiller()

    with chiller:
        LOGGER.info(f"version: {chiller.check_version()}")
        LOGGER.info(f"status: {chiller.check_status()}")
        LOGGER.info(f"bath temperature: {chiller.get_temperature()}")
        original = chiller.get_target_temperature()
        LOGGER.info(f"original setpoint: {original}")
        changed = False
        started = False
        try:
            LOGGER.info(f"setting setpoint to {args.target:.1f} C")
            chiller.set_temperature(args.target)
            changed = True
            LOGGER.info(f"setpoint readback: {chiller.get_target_temperature()}")
            chiller.start()
            started = True
            LOGGER.info(f"circulator: {chiller.check_started()}")
        finally:
            if started:
                chiller.stop()
                LOGGER.info(f"status after stop: {chiller.check_status()}")
            if changed and original is not None:
                chiller.set_temperature(float(original))
                LOGGER.info(f"restored setpoint: {original}")


if __name__ == "__main__":
    main()
