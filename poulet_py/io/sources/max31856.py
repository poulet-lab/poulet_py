"""Session source for a MAX31856 thermocouple amplifier."""

from typing import Any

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
        "temperature_thresholds",
        "thermocouple_type",
    }
)


class Max31856Source(HardwareSource):
    """Session source that opens and reads a :class:`MAX31856`.

    Pass ``device``, or pass the amplifier settings directly. Those
    settings build the device, which is the constructor the previous
    ``Max31856Source`` accepted. ``buffer_size`` is kept on this source
    and copied onto a device this source builds.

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
    temperature_thresholds, reference_temperature_thresholds : optional
        Fault windows forwarded to the device.
    acquisition_type : optional
        Forwarded to the device. The device default is continuous.
    """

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
            settings. ``buffer_size`` is applied to both.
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
