"""Session source for an INA228 bus-voltage monitor."""

try:
    from typing import Any

    from numpy import dtype, ndarray, zeros
    from pydantic import PrivateAttr

    from poulet_py.hardware import SAMPLE_SPEC, AcquisitionType
    from poulet_py.hardware.sensor.ina228 import INA228 as _INA228
    from poulet_py.hardware.sensor.ina228 import AveragingCount, ConversionTime, Mode
    from poulet_py.io.sources.hardware import HardwareSource
except ImportError as error:
    if "INA228" in str(error):
        raise
    raise ImportError(
        """
Missing 'sources' module. Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
"""
    ) from error

__all__ = ["AveragingCount", "ConversionTime", "INA228Source", "Mode"]


def _split_settings(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Divide constructor kwargs between the device and the source."""
    device_fields = set(_INA228.model_fields)
    source_fields = set(HardwareSource.model_fields) - {"device", "name"}
    device_kwargs: dict[str, Any] = {}
    source_kwargs: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in device_fields:
            device_kwargs[key] = value
        if key in source_fields:
            source_kwargs[key] = value
        if key not in device_fields and key not in source_fields:
            device_kwargs[key] = value
    if "buffer_size" in device_kwargs and "buffer_size" not in source_kwargs:
        source_kwargs["buffer_size"] = device_kwargs["buffer_size"]
    elif "buffer_size" in source_kwargs and "buffer_size" not in device_kwargs:
        device_kwargs["buffer_size"] = source_kwargs["buffer_size"]
    return device_kwargs, source_kwargs


class INA228Source(HardwareSource):
    """Session source that samples one INA228.

    ``open`` opens the device. In continuous mode the source copies each
    chunk into its own buffer as ``timestamp`` and ``bus_voltage``. The
    device ring buffer calls that voltage ``data``. Passing ``device``
    uses that monitor; otherwise one is built from the remaining settings.
    ``sample_rate`` is the device field. ``sample_rate_Hz`` raises
    ``ValueError``. After repeated read failures the device stops capture
    and this source raises ``RuntimeError`` instead of an empty ring.

    Parameters
    ----------
    name : str
        Source name. Also used as the device name when this source builds one.
    device : INA228, optional
        Monitor to read. Device settings cannot be passed beside it.
    i2c : object, optional
        Shared bus for a monitor built here. Not closed by this source.
    """

    _device_buffer: ndarray[Any, dtype[Any]] = PrivateAttr()
    _renamed_buffer: ndarray[Any, dtype[Any]] = PrivateAttr()

    def __init__(
        self,
        name: str,
        *,
        device: _INA228 | None = None,
        i2c: object | None = None,
        **kwargs: Any,
    ) -> None:
        """Create a closed source around a new or existing INA228.

        Parameters
        ----------
        name : str
            Source name.
        device : INA228, optional
            Existing monitor. When omitted, ``i2c`` and ``kwargs`` build one.
        i2c : object, optional
            Shared I2C bus. Only used when ``device`` is omitted.
        **kwargs
            Device settings (``address``, ``sample_rate``, ``mode``, and so
            on) and source settings (``buffer_size``, ``trial_filter``).
            ``buffer_size`` is applied to both when this source builds the
            device. ``sample_rate_Hz`` is rejected.

        Raises
        ------
        ValueError
            ``sample_rate_Hz`` was passed, or an ``i2c`` bus or device
            setting was passed beside an existing device.
        """
        if "sample_rate_Hz" in kwargs:
            raise ValueError("sample_rate_Hz is not a setting. Use sample_rate.")
        if device is None:
            device_kwargs, source_kwargs = _split_settings(kwargs)
            device_kwargs.setdefault("name", name)
            device = _INA228(i2c=i2c, **device_kwargs)
        else:
            if i2c is not None:
                raise ValueError("Pass either an INA228 device or an i2c bus, not both.")
            device_only = set(_INA228.model_fields) - set(HardwareSource.model_fields)
            conflict = sorted(device_only.intersection(kwargs))
            if conflict:
                joined = ", ".join(conflict)
                raise ValueError(f"Device settings belong on the INA228, not beside it: {joined}")
            source_fields = set(HardwareSource.model_fields) - {"device", "name"}
            source_kwargs = {key: value for key, value in kwargs.items() if key in source_fields}
        super().__init__(name=name, device=device, **source_kwargs)

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        """Session column ``bus_voltage`` in volts."""
        return [("bus_voltage", "float32")]

    def _open(self) -> None:
        """Open the device and allocate the copy buffers."""
        self.device.open()
        device_spec = self.device._get_sample_spec()
        self._device_buffer = zeros(
            self.buffer_size,
            dtype=[("timestamp", "uint64"), *device_spec],
        )
        self._renamed_buffer = zeros(
            self.buffer_size,
            dtype=[("timestamp", "uint64"), *self._get_sample_spec()],
        )

    def _close(self) -> None:
        """Close the device. A shared bus stays open."""
        self.device.close()

    def _continuous_acquisition(self) -> None:
        """Copy samples already in the device ring into ``bus_voltage``.

        ``timeout=0`` so the publish thread is not held until the ring is
        full. A capture that stopped on read errors raises ``RuntimeError``.
        """
        if self.device.acquisition_type != AcquisitionType.CONTINUOUS:
            return
        self._raise_if_capture_failed()
        device_buffer = getattr(self, "_device_buffer", None)
        renamed = getattr(self, "_renamed_buffer", None)
        if device_buffer is None or renamed is None:
            return
        try:
            count = self.device.read_many_sample(data=device_buffer, timeout=0)
        except RuntimeError:
            self._raise_if_capture_failed()
            raise
        if count <= 0:
            self._raise_if_capture_failed()
            return
        renamed["timestamp"][:count] = device_buffer["timestamp"][:count]
        renamed["bus_voltage"][:count] = device_buffer["data"][:count]
        self._write_samples(renamed[:count])
        self._raise_if_capture_failed()

    def _raise_if_capture_failed(self) -> None:
        """Raise when repeated read errors have stopped the device."""
        device = self.device
        if not isinstance(device, _INA228):
            return
        error = device.read_error
        if error is None:
            return
        raise RuntimeError(
            f"INA228 {device.name} capture stopped after repeated read errors "
            f"at 0x{device.address:02X}: {error}"
        ) from error
