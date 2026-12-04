try:
    from nidaqmx.constants import TerminalConfiguration
    from pydantic import BaseModel, Field


except ImportError as e:
    raise ImportError("""
Missing 'nidaq' module. Install options:
- Dedicated:    pip install poulet_py[nidaq]
- Submodule:    pip install poulet_py[daq]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e


class _NIBaseChannel(BaseModel):
    name: str = Field(..., description="Unique name to assign to the channel for identification.")


class NIAnalogInputChannel(_NIBaseChannel):
    number: int = Field(..., description="The AI channel number (e.g., 0 for ai0).")
    min_val: float = Field(..., description="Minimum expected voltage value in volts.")
    max_val: float = Field(..., description="Maximum expected voltage value in volts.")
    terminal_config: TerminalConfiguration = Field(
        default=TerminalConfiguration.RSE,
        description="Terminal configuration (RSE, NRSE, DIFF, PSEUDO_DIFF). Defaults to RSE.",
    )


class NIAnalogOutputChannel(_NIBaseChannel):
    number: int = Field(..., description="The AO channel number (e.g., 0 for ao0).")
    min_val: float = Field(..., description="Minimum output voltage value in volts.")
    max_val: float = Field(..., description="Maximum output voltage value in volts.")


class NIDigitalInputChannel(_NIBaseChannel):
    port: int = Field(..., description="The digital port number.")
    line: int = Field(..., description="The line number within the port.")


class NIDigitalOutputChannel(_NIBaseChannel):
    port: int = Field(..., description="The digital port number.")
    line: int = Field(..., description="The line number within the port.")
