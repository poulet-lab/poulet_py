try:
    from typing import Any

    from pydantic import Field

    from poulet_py.hardware.stimulator.julabo.commands import JulaboCommand
    from poulet_py.stimulus import BaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'stim' module. Install options:
- Dedicated:    pip install poulet_py[julabo]
- Module:       pip install poulet_py[stim]
- Full:         pip install poulet_py[all]
""") from e


class JulaboStimulus(BaseStimulus):
    """Working-temperature setpoint held for ``duration`` milliseconds.

    The active phase sends ``OUT_SP_00``. The pump is not started or stopped.
    The setpoint is left in place when the phase ends.
    """

    target: float = Field(..., description="Working-temperature setpoint in degrees Celsius")

    def build(self, *args: Any, **kwargs: Any) -> str:
        """Return the ``OUT_SP_00`` command for this setpoint.

        Returns
        -------
        str
            Command text without the CR LF terminator.
        """
        return f"{JulaboCommand.SET_SETPOINT} {self.target:.1f}"
