"""MAX31856 thermocouple-to-digital converter."""

from enum import Enum
from time import monotonic_ns
from typing import Any, Literal

from numpy import array, ndarray
from pydantic import Field, PrivateAttr, field_validator

from poulet_py import LOGGER, precise_sleep
from poulet_py.hardware.common import SAMPLE_SPEC, AcquisitionType, BaseHardware

SPI: Any = None
SCLK: Any = None
MOSI: Any = None
MISO: Any = None
DigitalInOut: Any = None
Direction: Any = None
_SPI_IMPORT_ERROR: BaseException | None = None

try:
    from board import MISO as _MISO
    from board import MOSI as _MOSI
    from board import SCLK as _SCLK
    from busio import SPI as _SPI
    from digitalio import DigitalInOut as _DigitalInOut
    from digitalio import Direction as _Direction
except (ImportError, NotImplementedError) as error:
    _SPI_IMPORT_ERROR = error
else:
    SPI = _SPI
    SCLK = _SCLK
    MOSI = _MOSI
    MISO = _MISO
    DigitalInOut = _DigitalInOut
    Direction = _Direction

_SPI_INSTALL_MESSAGE = """
Missing MAX31856 SPI library. Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
"""

_CR0_REG = 0x00
_CR0_AUTOCONVERT = 0x80
_CR0_1SHOT = 0x40
_CR0_OCFAULT0 = 0x10
_CR0_FILTER_50HZ = 0x01
_CR1_REG = 0x01
_CR1_AVG_MASK = 0x70
_CR1_TYPE_MASK = 0x0F
_CR1_RESERVED_MASK = 0x80
_MASK_REG = 0x02
_CJHF_REG = 0x03
_CJLF_REG = 0x04
_LTHFTH_REG = 0x05
_LTHFTL_REG = 0x06
_LTLFTH_REG = 0x07
_LTLFTL_REG = 0x08
_CJTH_REG = 0x0A
_LTCBH_REG = 0x0C
_SR_REG = 0x0F
_FAULT_CJRANGE = 0x80
_FAULT_TCRANGE = 0x40
_FAULT_CJHIGH = 0x20
_FAULT_CJLOW = 0x10
_FAULT_TCHIGH = 0x08
_FAULT_TCLOW = 0x04
_FAULT_OVUV = 0x02
_FAULT_OPEN = 0x01
_SPI_WRITE_BIT = 0x80
_SPI_ADDRESS_MASK = 0x7F
_BYTE_MASK = 0xFF
_HIGH_RES_SIGN_BIT = 0x40000
_HIGH_RES_SIGN_SPAN = 0x80000
_HIGH_RES_LSB_C = 0.0078125
_REFERENCE_DIVISOR = 256.0
_THRESHOLD_SCALE = 16.0
_REFERENCE_BYTES = 2
_LINEAR_BYTES = 3
_SAMPLE_INTERVAL_S = 0.1
_ONESHOT_POLL_S = 0.01
_SPI_LOCK_TIMEOUT_S = 0.5
_SPI_LOCK_POLL_S = 0.005
_CONVERSION_MARGIN_NUMERATOR = 3
_CONVERSION_MARGIN_DENOMINATOR = 2
_NS_PER_US = 1_000
_TCONV_MAX_US: dict[tuple[int, bool], int] = {
    (60, True): 155_000,
    (50, True): 185_000,
    (60, False): 90_000,
    (50, False): 110_000,
}
_AVERAGE_STEP_US: dict[tuple[int, bool], int] = {
    (60, True): 33_330,
    (50, True): 40_000,
    (60, False): 16_670,
    (50, False): 20_000,
}
_AVGSEL: dict[int, int] = {
    1: 0x00,
    2: 0x10,
    4: 0x20,
    8: 0x30,
    16: 0x40,
}
_DATA_SPEC: SAMPLE_SPEC = [
    ("temperature", "float32"),
    ("reference", "float32"),
    ("faults", "uint8"),
]
_FAULT_NAMES = (
    (_FAULT_CJRANGE, "cj_range"),
    (_FAULT_TCRANGE, "tc_range"),
    (_FAULT_CJHIGH, "cj_high"),
    (_FAULT_CJLOW, "cj_low"),
    (_FAULT_TCHIGH, "tc_high"),
    (_FAULT_TCLOW, "tc_low"),
    (_FAULT_OVUV, "voltage"),
    (_FAULT_OPEN, "open_tc"),
)


class _CaptureStoppedError(Exception):
    """A stop request ended a conversion or SPI lock wait."""


def _conversion_limit_ns(averaging: int, cr0: int) -> int:
    """Return the conversion deadline for ``cr0`` and ``averaging``.

    The MAX31856 datasheet maximum ``tCONV`` is 155 ms at 60 Hz or 185 ms
    at 50 Hz for a one-shot or the first automatic conversion, and 90 ms
    or 110 ms for later automatic conversions. Each extra average adds
    33.33 ms or 40 ms on a one-shot, and 16.67 ms or 20 ms in automatic
    mode. The deadline is that maximum plus a one-half margin. Bit 7 of
    ``cr0`` is automatic conversion. Bit 0 is the 50 Hz filter.

    Parameters
    ----------
    averaging : int
        Sample count programmed in CR1 bits 6:4.
    cr0 : int
        CR0 value for the conversion that is about to run.

    Returns
    -------
    int
        Deadline in nanoseconds.
    """
    automatic = bool(cr0 & _CR0_AUTOCONVERT)
    filter_hz = 50 if (cr0 & _CR0_FILTER_50HZ) else 60
    key = (filter_hz, not automatic)
    duration_us = _TCONV_MAX_US[key] + (averaging - 1) * _AVERAGE_STEP_US[key]
    margined_us = duration_us * _CONVERSION_MARGIN_NUMERATOR // _CONVERSION_MARGIN_DENOMINATOR
    return margined_us * _NS_PER_US


def _conversion_timeout_message(averaging: int, cr0: int, limit_ns: int) -> str:
    """Describe a conversion that exceeded ``limit_ns``."""
    automatic = bool(cr0 & _CR0_AUTOCONVERT)
    filter_hz = 50 if (cr0 & _CR0_FILTER_50HZ) else 60
    mode = "automatic" if automatic else "one-shot"
    limit_s = limit_ns / 1_000_000_000
    return (
        f"MAX31856 conversion timed out after {limit_s:.3f}s "
        f"(averaging={averaging}, {filter_hz} Hz, {mode})"
    )


class ThermocoupleType(int, Enum):
    """Thermocouple type field written to CR1.

    Values match the MAX31856 datasheet and Adafruit's ``ThermocoupleType``.
    ``G8`` and ``G32`` are the datasheet voltage-gain codes. ``MAX31856``
    rejects them for temperature reads.

    Members
    -------
    B, E, J, K, N, R, S, T, G8, G32
        Register codes. ``K`` is the operational default.
    """

    B = 0b0000
    E = 0b0001
    J = 0b0010
    K = 0b0011
    N = 0b0100
    R = 0b0101
    S = 0b0110
    T = 0b0111
    G8 = 0b1000
    G32 = 0b1100


def _require_temperature_type(value: ThermocoupleType) -> ThermocoupleType:
    """Return ``value`` or reject a voltage-mode code."""
    if value in (ThermocoupleType.G8, ThermocoupleType.G32):
        raise ValueError(
            "MAX31856 G8 and G32 select voltage modes, not temperatures in degrees Celsius"
        )
    return value


class MAX31856(BaseHardware):
    """SPI thermocouple amplifier.

    ``open`` writes the thermocouple type, the averaging field, and the
    fault thresholds, then reads one conversion at a time. Continuous
    acquisition is the default: the previous source started sampling
    inside ``open``, and ``BaseHardware`` only starts that thread for
    continuous mode.

    Each buffered sample has ``timestamp`` and ``data``. ``data`` contains
    ``temperature`` and ``reference`` in degrees Celsius, both ``float32``,
    and ``faults`` as the status byte read after that conversion.

    A conversion wait uses the datasheet maximum for the programmed
    average, mains filter, and one-shot or automatic mode, plus a margin.
    The SPI lock wait is bounded and ends early when capture stops.

    Parameters
    ----------
    acquisition_type : AcquisitionType, optional
        ``continuous`` samples in ``open``. ``finite`` samples in
        ``read_sample``. Default is continuous.
    buffer_size : int, optional
        Ring-buffer length. Default is 100.
    thermocouple_type : ThermocoupleType, optional
        CR1 thermocouple type. ``G8`` and ``G32`` are voltage modes and
        are rejected. Default is type K.
    baud_rate : int, optional
        SPI clock in Hz. Default is 500000.
    cs_pin, sclk, miso, mosi : object, optional
        Chip-select and SPI pins. Pin defaults are the board pins when
        the SPI library imported, and ``None`` when it did not.
    averaging : {1, 2, 4, 8, 16}, optional
        Samples averaged into each result. Written to CR1 bits 6:4 and
        read back. Default is 1.
    temperature_thresholds : tuple of float, optional
        Thermocouple low and high fault limits in degrees Celsius.
        Default is ``(-2.0, 40.0)``.
    reference_temperature_thresholds : tuple of float, optional
        Cold-junction low and high fault limits in degrees Celsius.
        Default is ``(-2.0, 40.0)``.
    spi : object, optional
        Borrowed SPI bus. Stored privately and left open on ``close``.
        When omitted, ``open`` builds ``busio.SPI`` from the configured
        pins and closes that bus.
    """

    acquisition_type: AcquisitionType = Field(
        default=AcquisitionType.CONTINUOUS,
        description="Type of data acquisition, continuous or finite",
    )
    thermocouple_type: ThermocoupleType = Field(
        default=ThermocoupleType.K,
        description="Type of thermocouple",
    )
    baud_rate: int = Field(default=500_000, description="SPI clock speed in Hz")
    cs_pin: Any = Field(default=None, description="SPI chip select pin")
    sclk: Any = Field(default=SCLK, description="SPI SCLK pin")
    miso: Any = Field(default=MISO, description="SPI MISO pin")
    mosi: Any = Field(default=MOSI, description="SPI MOSI pin")
    averaging: Literal[1, 2, 4, 8, 16] = Field(
        default=1,
        description="Samples averaged into each result. Written to CR1 bits 6:4.",
    )
    temperature_thresholds: tuple[float, float] = Field(
        default=(-2.0, 40.0),
        description="Thermocouple low/high fault threshold.",
    )
    reference_temperature_thresholds: tuple[float, float] = Field(
        default=(-2.0, 40.0),
        description="Cold junction low/high fault threshold.",
    )

    _spi: Any = PrivateAttr(default=None)
    _internal_spi: bool = PrivateAttr(default=False)
    _cs: Any = PrivateAttr(default=None)
    _internal_cs: bool = PrivateAttr(default=False)

    @field_validator("thermocouple_type")
    @classmethod
    def _temperature_type(cls, value: ThermocoupleType) -> ThermocoupleType:
        """Reject voltage-mode codes before a temperature acquisition."""
        return _require_temperature_type(value)

    def __init__(self, **data: Any) -> None:
        """Create the amplifier.

        Parameters
        ----------
        **data : Any
            Model fields, plus optional ``spi``. ``spi`` is a borrowed
            SPI bus. It is stored privately and is not closed by this
            device. When it is omitted, ``open`` builds a bus from the
            configured pins and closes that bus.
        """
        spi = data.pop("spi", None)
        super().__init__(**data)
        if spi is not None:
            self._spi = spi
            self._internal_spi = False

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        """Return the ``data`` fields stored for one conversion."""
        return [("data", _DATA_SPEC)]

    def _open(self) -> None:
        """Claim the SPI bus and write the chip configuration."""
        self._ensure_spi()
        self._ensure_chip_select()
        self._configure()

    def _close(self) -> None:
        """Release capture and any bus or chip select this device created."""
        self._is_capturing = False
        if self._internal_cs:
            chip_select = self._cs
            self._cs = None
            self._internal_cs = False
            deinit = getattr(chip_select, "deinit", None)
            if callable(deinit):
                deinit()
        if not self._internal_spi:
            return
        spi = self._spi
        self._spi = None
        self._internal_spi = False
        if spi is not None:
            spi.deinit()

    def _start_capture(self) -> None:
        """Conversions are requested per sample, so capture has no arming step."""

    def _stop_capture(self) -> None:
        """The acquisition thread stops itself; the chip is left idle."""

    def _acquire_samples(self) -> tuple[ndarray[Any, Any], ndarray[Any, Any]] | None:
        """Convert once and return timestamps and one structured sample.

        Returns
        -------
        tuple of ndarray or None
            ``(timestamp, data)`` for one sample, or ``None`` when capture
            is stopping before the conversion finishes.
        """
        if self._stop_acquisition_event.is_set():
            return None
        _require_temperature_type(self.thermocouple_type)
        try:
            self._perform_one_shot()
        except _CaptureStoppedError:
            return None
        faults = self._read_register(_SR_REG, 1)[0]
        timestamp = monotonic_ns()
        temperature = self._read_high_res_temperature()
        reference = self._read_reference_temperature()
        self._log_faults(faults)
        if (
            self.acquisition_type is AcquisitionType.CONTINUOUS
            and not self._stop_acquisition_event.is_set()
        ):
            precise_sleep(_SAMPLE_INTERVAL_S)
        sample = array(
            [(temperature, reference, faults)],
            dtype=_DATA_SPEC,
        )
        return array([timestamp], dtype="uint64"), sample

    def _ensure_spi(self) -> None:
        """Create ``busio.SPI`` when the constructor did not receive a bus."""
        if self._spi is not None:
            return
        if SPI is None:
            raise ImportError(_SPI_INSTALL_MESSAGE) from _SPI_IMPORT_ERROR
        self._spi = SPI(self.sclk, self.mosi, self.miso)
        self._internal_spi = True

    def _ensure_chip_select(self) -> None:
        """Create the chip-select output when ``cs_pin`` is set."""
        if self._cs is not None or self.cs_pin is None:
            return
        if DigitalInOut is None or Direction is None:
            raise ImportError(_SPI_INSTALL_MESSAGE) from _SPI_IMPORT_ERROR
        chip_select = DigitalInOut(self.cs_pin)
        chip_select.direction = Direction.OUTPUT
        chip_select.value = True
        self._cs = chip_select
        self._internal_cs = True

    def _configure(self) -> None:
        """Write the mask, open-circuit fault, thermocouple type, and limits."""
        self._write_u8(_MASK_REG, 0)
        self._write_u8(_CR0_REG, _CR0_OCFAULT0)
        self._write_thermocouple_type()
        self._write_temperature_thresholds()
        self._write_reference_thresholds()

    def _write_thermocouple_type(self) -> None:
        """Program the CR1 type and averaging bits, then check the average."""
        _require_temperature_type(self.thermocouple_type)
        config = self._read_u8(_CR1_REG) & _CR1_RESERVED_MASK
        config |= _AVGSEL[self.averaging]
        config |= int(self.thermocouple_type) & _CR1_TYPE_MASK
        self._write_u8(_CR1_REG, config)
        readback = self._read_u8(_CR1_REG) & _CR1_AVG_MASK
        expected = _AVGSEL[self.averaging]
        if readback != expected:
            raise RuntimeError(
                "MAX31856 averaging readback "
                f"{readback:#04x} does not match {self.averaging} samples ({expected:#04x})"
            )

    def _write_temperature_thresholds(self) -> None:
        """Write the thermocouple fault window in sixteenths of a degree."""
        low, high = self.temperature_thresholds
        int_low = int(low * _THRESHOLD_SCALE)
        int_high = int(high * _THRESHOLD_SCALE)
        self._write_u8(_LTHFTH_REG, int_high >> 8)
        self._write_u8(_LTHFTL_REG, int_high)
        self._write_u8(_LTLFTH_REG, int_low >> 8)
        self._write_u8(_LTLFTL_REG, int_low)

    def _write_reference_thresholds(self) -> None:
        """Write the cold-junction fault window in whole degrees."""
        low, high = self.reference_temperature_thresholds
        self._write_u8(_CJLF_REG, int(low))
        self._write_u8(_CJHF_REG, int(high))

    def _perform_one_shot(self) -> None:
        """Start one conversion and wait until the chip clears the bit.

        The wait is the datasheet maximum for the programmed mains filter,
        conversion mode, and average, plus a margin.

        Raises
        ------
        TimeoutError
            The one-shot bit stayed set past that deadline.
        _CaptureStoppedError
            Capture was asked to stop before the bit cleared.
        """
        config = self._read_u8(_CR0_REG)
        config &= ~_CR0_AUTOCONVERT
        config |= _CR0_1SHOT
        self._write_u8(_CR0_REG, config)
        programmed = config & ~_CR0_1SHOT
        limit_ns = _conversion_limit_ns(self.averaging, programmed)
        deadline = monotonic_ns() + limit_ns
        while self._read_u8(_CR0_REG) & _CR0_1SHOT:
            if self._stop_acquisition_event.is_set():
                raise _CaptureStoppedError
            if monotonic_ns() >= deadline:
                raise TimeoutError(
                    _conversion_timeout_message(self.averaging, programmed, limit_ns)
                )
            precise_sleep(_ONESHOT_POLL_S)

    def _read_high_res_temperature(self) -> float:
        """Return the linearized thermocouple temperature in degrees Celsius."""
        raw = self._read_register(_LTCBH_REG, _LINEAR_BYTES)
        combined = (raw[0] << 11) | (raw[1] << 3) | (raw[2] >> 5)
        if combined & _HIGH_RES_SIGN_BIT:
            combined -= _HIGH_RES_SIGN_SPAN
        return combined * _HIGH_RES_LSB_C

    def _read_reference_temperature(self) -> float:
        """Return the cold-junction temperature in degrees Celsius."""
        raw = self._read_register(_CJTH_REG, _REFERENCE_BYTES)
        return int.from_bytes(raw, "big", signed=True) / _REFERENCE_DIVISOR

    def _log_faults(self, faults: int) -> None:
        """Warn with the active status-register fault names."""
        if not faults:
            return
        names = [name for mask, name in _FAULT_NAMES if faults & mask]
        LOGGER.warning("MAX31856 faults: %s", ", ".join(names))

    def _read_u8(self, address: int) -> int:
        """Read one register byte."""
        return self._read_register(address, 1)[0]

    def _read_register(self, address: int, length: int) -> bytes:
        """Read ``length`` bytes starting at ``address``."""
        command = bytes((address & _SPI_ADDRESS_MASK,))
        return self._transfer(command, length)

    def _write_u8(self, address: int, value: int) -> None:
        """Write one register byte. Bit 7 of the address marks a write."""
        command = (address | _SPI_WRITE_BIT) & _BYTE_MASK
        self._transfer(bytes((command, value & _BYTE_MASK)))

    def _wait_for_spi_lock(self, spi: Any) -> None:
        """Wait until ``spi`` locks, stop is requested, or the wait times out.

        Raises
        ------
        TimeoutError
            The bus stayed locked for the lock timeout.
        _CaptureStoppedError
            Capture was asked to stop while the bus was locked.
        """
        deadline = monotonic_ns() + int(_SPI_LOCK_TIMEOUT_S * 1_000_000_000)
        while not spi.try_lock():
            if self._stop_acquisition_event.is_set():
                raise _CaptureStoppedError
            if monotonic_ns() >= deadline:
                raise TimeoutError(
                    "MAX31856 timed out waiting for the SPI bus lock held by another device"
                )
            precise_sleep(_SPI_LOCK_POLL_S)

    def _transfer(self, payload: bytes, read_length: int = 0) -> bytes:
        """Lock the bus, optional chip select, write, and optional read.

        Parameters
        ----------
        payload : bytes
            Bytes written while chip select is asserted.
        read_length : int, optional
            Number of bytes to read after the write. Default is 0.

        Returns
        -------
        bytes
            Bytes read from the device. Empty when ``read_length`` is 0.
        """
        spi = self._spi
        if spi is None:
            raise RuntimeError("MAX31856 SPI bus is not open")
        self._wait_for_spi_lock(spi)
        try:
            spi.configure(baudrate=self.baud_rate, polarity=0, phase=1)
            chip_select = self._cs
            if chip_select is not None:
                chip_select.value = False
            try:
                spi.write(bytearray(payload))
                if read_length <= 0:
                    return b""
                incoming = bytearray(read_length)
                spi.readinto(incoming)
                return bytes(incoming)
            finally:
                if chip_select is not None:
                    chip_select.value = True
        finally:
            spi.unlock()
