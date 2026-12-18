try:
    from collections.abc import Sequence
    from typing import Any

    from poulet_py import precise_sleep
    from poulet_py.hardware import SAMPLE_SPEC, AcquisitionType
    from poulet_py.hardware.stimulator.drv2605 import DRV2605, DRV2605CalibrationResult
    from poulet_py.hardware.stimulator.drv2605.registers import EDGE_FIELDS
    from poulet_py.io.sources.hardware import HardwareSource
    from poulet_py.stimulus import DRV2605Stimulus
    from poulet_py.stimulus.common import BaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'drv2605' module. Install options:
- Dedicated:    pip install poulet_py[drv2605] adafruit-blinka
- Module:       pip install poulet_py[stimulator] adafruit-blinka
- Full:         pip install poulet_py[all] adafruit-blinka
""") from e

_SOURCE_FIELDS = frozenset(
    {
        "name",
        "trial_filter",
        "buffer_size",
        "conversion_callback",
        "data_integrity_callback",
        "data_integrity_raise",
    }
)
_EDGE_POLL_S = 0.001

__all__ = ["DRV2605CalibrationResult", "DRV2605Source"]


def _require_finite(device: DRV2605) -> None:
    """Reject acquisition modes this flat edge buffer cannot publish."""
    if device.acquisition_type is AcquisitionType.FINITE:
        return
    mode = device.acquisition_type.value
    raise ValueError(
        f"DRV2605Source only records finite stimulus edges, not acquisition_type {mode!r}."
    )


class DRV2605Source(HardwareSource):
    """Session source that owns one :class:`DRV2605` driver.

    Constructor fields of :class:`DRV2605` are forwarded to ``device``,
    including a shared ``i2c`` bus. ``name``, ``buffer_size``, and the other
    source settings stay on this object. ``buffer_size`` sizes this source,
    not the driver ring. Attributes that are not source settings are read
    from the driver, so ``rated_voltage`` and ``loop_mode`` stay available.

    Samples written during a stimulus are the flat edge records the driver
    queues: timestamp, round-trip, mode, waveform, repeats, voltages, drive
    code, overdrive clamp, motor, loop, and resonance. Empty reads between
    those edges are waits, not dropped samples.

    Only finite acquisition is supported. The driver sample is a timestamp
    plus one nested record, and this buffer stores one flat edge per row.
    """

    def __init__(self, i2c: Any | None = None, **data: Any) -> None:
        """Build the source and its closed driver.

        Parameters
        ----------
        i2c : object or None, optional
            Open I2C bus shared with other devices. None lets the driver
            create a bus on ``open``.
        **data
            Source settings (``name``, ``buffer_size``) and driver settings
            (``address``, retry counts, calibration).

        Raises
        ------
        ValueError
            If ``acquisition_type`` is not finite.
        """
        if "i2c" in data:
            i2c = data.pop("i2c")
        source_data = {key: data.pop(key) for key in tuple(data) if key in _SOURCE_FIELDS}
        if "name" in source_data:
            data["name"] = source_data["name"]
        device = DRV2605(i2c=i2c, **data)
        _require_finite(device)
        super().__init__(device=device, **source_data)

    def __getattr__(self, name: str) -> Any:
        """Return a driver attribute that is not a source field.

        Parameters
        ----------
        name : str
            Attribute name. Private names are not forwarded.

        Returns
        -------
        object
            The value from ``device``.
        """
        parent_getattr = getattr(super(), "__getattr__", None)
        if parent_getattr is not None:
            try:
                return parent_getattr(name)
            except AttributeError:
                pass
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            device = object.__getattribute__(self, "device")
        except AttributeError:
            raise AttributeError(name) from None
        try:
            return getattr(device, name)
        except AttributeError:
            raise AttributeError(f"{type(self).__name__} has no attribute {name}") from None

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return list(EDGE_FIELDS)

    def _on_stimuli(self, stimuli: Sequence[BaseStimulus]) -> None:
        """Run the trial's motor effect and copy each edge into this buffer.

        Capture starts before the stimulus thread. Edges queued after that
        thread finishes are still copied.

        Parameters
        ----------
        stimuli : Sequence[BaseStimulus]
            Trial effects, with at most one :class:`DRV2605Stimulus`.

        Raises
        ------
        ValueError
            If the driver is no longer set to finite acquisition or if the
            trial contains multiple motor effects.
        """
        device = self.device
        matching = [stimulus for stimulus in stimuli if isinstance(stimulus, DRV2605Stimulus)]
        if not isinstance(device, DRV2605) or not matching:
            return
        _require_finite(device)
        device.start_capture()
        try:
            device.start_stimuli(matching)
            while device.stimulus_running:
                if not self._take_edge(device):
                    precise_sleep(_EDGE_POLL_S)
            while self._take_edge(device):
                continue
            device.wait_stimulus()
        finally:
            if device.is_capturing:
                device.stop_capture()

    def _take_edge(self, device: DRV2605) -> bool:
        row = device.read_sample()
        if row is None:
            return False
        self._write_edge(row)
        return True

    def _write_edge(self, row: Any) -> None:
        data = row["data"]
        self._write_sample(
            (
                int(row["timestamp"]),
                int(data["time_roundtrip"]),
                int(data["mode"]),
                int(data["waveform"]),
                int(data["repeat_count"]),
                float(data["drive_voltage"]),
                int(data["drive_value"]),
                float(data["maximum_voltage"]),
                int(data["od_clamp"]),
                int(data["motor_type"]),
                int(data["loop_mode"]),
                float(data["resonance_frequency_hz"]),
            )
        )
