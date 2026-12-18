"""Session source for a MAX31856 thermocouple amplifier."""

from typing import Any

from numpy import ndarray, zeros
from pydantic import PrivateAttr

from poulet_py.hardware.common import SAMPLE_SPEC, AcquisitionType
from poulet_py.hardware.sensor.max31856 import MAX31856, ThermocoupleType
from poulet_py.io.sources.hardware import HardwareSource

__all__ = ["Max31856Source", "ThermocoupleType"]

_DEVICE_FIELDS = frozenset(
    {
        "acquisition_type",
        "averaging",
        "baud_rate",
        "cs_pin",
        "miso",
        "mosi",
        "reference_temperature_thresholds",
        "sclk",
        "spi",
        "temperature_thresholds",
        "thermocouple_type",
    }
)
_SOURCE_SPEC: SAMPLE_SPEC = [
    ("temperature", "float32"),
    ("reference", "float32"),
    ("faults", "uint8"),
]


class Max31856Source(HardwareSource):
    """Session source that opens and reads a :class:`MAX31856`.

    The device ring keeps a nested ``data`` record. This source publishes
    the flat session row ``timestamp``, ``temperature``, ``reference``,
    and ``faults``.

    Pass ``device``, or pass the amplifier settings directly. Those
    settings build the device, which is the constructor the previous
    ``Max31856Source`` accepted. ``buffer_size`` is kept on this source
    and copied onto a device this source builds. ``spi`` is forwarded
    when this source builds the device.

    Parameters
    ----------
    name : str
        Source name published with each chunk.
    device : MAX31856, optional
        Amplifier opened and closed with this source. Built from the
        other amplifier settings when omitted.
    buffer_size : int, optional
        Samples retained by this source. Also applied to a device built
        here. Default is 100.
    thermocouple_type, baud_rate, cs_pin, sclk, miso, mosi, averaging : optional
        Forwarded to :class:`MAX31856` when ``device`` is omitted.
    spi : object, optional
        Borrowed SPI bus forwarded to the device.
    temperature_thresholds, reference_temperature_thresholds : optional
        Fault windows forwarded to the device.
    acquisition_type : optional
        Must be continuous for a session source. Use MAX31856 directly for finite reads.
    """

    _device_rows: ndarray[Any, Any] = PrivateAttr()

    def __init__(
        self,
        name: str,
        device: MAX31856 | None = None,
        **settings: Any,
    ) -> None:
        """Build ``device`` from amplifier settings when it was not passed.

        Parameters
        ----------
        name : str
            Source name published with each chunk.
        device : MAX31856 or None, optional
            Amplifier to open with this source. Built from ``settings``
            when omitted.
        **settings : Any
            Source fields and, when ``device`` is omitted, amplifier
            settings. ``buffer_size`` is applied to both. ``spi`` is an
            amplifier setting.
        """
        device_settings: dict[str, Any] = {}
        for key in list(settings):
            if key in _DEVICE_FIELDS:
                device_settings[key] = settings.pop(key)
        if device is None:
            if "buffer_size" in settings:
                device_settings["buffer_size"] = settings["buffer_size"]
            device = MAX31856(**device_settings)
        elif device_settings:
            names = ", ".join(sorted(device_settings))
            raise ValueError(f"Max31856Source received device and amplifier settings: {names}")
        super().__init__(name=name, device=device, **settings)
        self._require_continuous()

    def _require_continuous(self) -> None:
        """Require the acquisition mode supported by the flat session buffer."""
        if self.device.acquisition_type is not AcquisitionType.CONTINUOUS:
            raise ValueError("Max31856Source requires continuous acquisition.")

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        """Return the flat session columns for one conversion."""
        return list(_SOURCE_SPEC)

    def _open(self) -> None:
        """Open the amplifier and a scratch buffer for its nested ring."""
        self._require_continuous()
        super()._open()
        spec = self.device._get_sample_spec()
        self._device_rows = zeros(
            self.buffer_size,
            dtype=[("timestamp", "uint64"), *spec],
        )

    def _continuous_acquisition(self) -> None:
        """Publish queued conversions as flat session rows.

        The device ring is read with ``timeout`` 0 so this thread takes
        samples that are already buffered.
        """
        if self.device.acquisition_type is not AcquisitionType.CONTINUOUS:
            return
        count = self.device.read_many_sample(data=self._device_rows, timeout=0)
        if count <= 0:
            return
        flat = zeros(count, dtype=[("timestamp", "uint64"), *_SOURCE_SPEC])
        rows = self._device_rows[:count]
        flat["timestamp"] = rows["timestamp"]
        flat["temperature"] = rows["data"]["temperature"]
        flat["reference"] = rows["data"]["reference"]
        flat["faults"] = rows["data"]["faults"]
        self._write_samples(flat)
