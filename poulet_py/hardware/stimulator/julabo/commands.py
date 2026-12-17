from enum import StrEnum


class JulaboCommand(StrEnum):
    """Command stems the legacy Julabo driver already sends.

    ``SET_SETPOINT`` and ``CIRCULATOR`` are followed by a value. The other
    stems are sent alone. ``IN`` stems return one line; ``OUT`` stems do not.
    """

    SET_SETPOINT = "OUT_SP_00"
    READ_TEMPERATURE = "IN_PV_00"
    READ_SETPOINT = "IN_SP_00"
    CIRCULATOR = "OUT_MODE_05"
    READ_CIRCULATOR = "IN_MODE_05"
    VERSION = "VERSION"
    STATUS = "STATUS"
