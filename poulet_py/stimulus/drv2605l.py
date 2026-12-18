try:
    from typing import Any, Literal, Self

    from pydantic import Field, model_validator

    from poulet_py.stimulus import BaseStimulus

except ImportError as e:
    raise ImportError(
        """
Missing DRV2605L stimulus dependencies.

Install options:
- Dedicated: pip install poulet_py[stimulus]
- Module:    pip install poulet_py[io]
- Full:      pip install poulet_py[all]
"""
    ) from e

_RTP_DURATION_MIN_MS = 50
_RTP_DURATION_MAX_MS = 5000


class DRV2605Stimulus(BaseStimulus):
    """One RTP voltage or one ROM-library effect for a DRV2605L.

    ``duration`` is the active phase in milliseconds. RTP accepts 50 to 5000.
    ROM playback accepts 1 to 7000, and ``repeat_count`` must be 1 to 8.
    """

    mode: Literal["rtp", "play_waveform"] = Field(
        default="rtp",
        description="rtp holds a drive voltage. play_waveform runs a ROM effect.",
    )
    duration: int = Field(default=500, ge=1, le=7000, description="Active phase in milliseconds")
    drive_voltage: float = Field(
        default=2.0,
        gt=0.0,
        le=5.6,
        description="Commanded drive voltage in volts",
    )
    waveform: int = Field(default=16, ge=1, le=123, description="ROM waveform index, 1 to 123")
    repeat_count: int = Field(
        default=1,
        ge=0,
        le=8,
        description="ROM repeats. RTP ignores this. 0 is rejected for ROM playback.",
    )

    @model_validator(mode="after")
    def _validate_mode_fields(self) -> Self:
        """Apply the tighter RTP and ROM limits.

        Returns
        -------
        DRV2605Stimulus
            This stimulus, when the mode-specific limits hold.
        """
        if self.mode == "rtp" and not _RTP_DURATION_MIN_MS <= self.duration <= _RTP_DURATION_MAX_MS:
            raise ValueError("RTP duration must be between 50 and 5000 ms.")
        if self.mode == "play_waveform" and self.repeat_count == 0:
            raise ValueError("play_waveform requires repeat_count between 1 and 8.")
        return self

    def build(self, *args: Any, **kwargs: Any) -> dict[str, int | float | str]:
        """Return the playback fields the driver reads.

        Returns
        -------
        dict
            ``mode``, ``duration``, ``drive_voltage``, ``waveform``, and
            ``repeat_count``.
        """
        return {
            "mode": self.mode,
            "duration": self.duration,
            "drive_voltage": self.drive_voltage,
            "waveform": self.waveform,
            "repeat_count": self.repeat_count,
        }
