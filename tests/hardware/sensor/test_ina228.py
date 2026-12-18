"""INA228 on a fake I2C bus."""

from threading import Event, Lock, Thread
from time import monotonic

import pytest
from adafruit_ina228 import AveragingCount as DriverAveragingCount
from adafruit_ina228 import ConversionTime as DriverConversionTime
from adafruit_ina228 import Mode as DriverMode
from numpy import float32, zeros
from pydantic import ValidationError

from poulet_py import io as io_pkg
from poulet_py.hardware import AcquisitionType
from poulet_py.hardware import sensor as sensor_pkg
from poulet_py.hardware.sensor.ina228 import (
    INA228,
    AveragingCount,
    ConversionTime,
    Mode,
    _open_i2c_bus,
)
from poulet_py.io import sources as sources_pkg
from poulet_py.io.sources import ina228 as ina228_source_module
from poulet_py.io.sources.hardware import HardwareSource
from poulet_py.io.sources.ina228 import INA228Source

_VBUS_LSB_V = 195.3125e-6
_VBUS = 0x05
_ADC_CONFIG = 0x01
_MFG_ID = 0x3E
_DEVICE_ID = 0x3F
_FIVE_VOLT_RAW = 0x064000


class _Ftdi:
    def __init__(self, bus: "FakeI2C") -> None:
        self._bus = bus

    def set_latency_timer(self, milliseconds: int) -> None:
        """Record the latency the driver requested."""
        self._bus.latency_ms = milliseconds


class _Controller:
    def __init__(self, bus: "FakeI2C") -> None:
        self.ftdi = _Ftdi(bus)


class _BlinkaLayer:
    def __init__(self, bus: "FakeI2C") -> None:
        self._i2c = _Controller(bus)


class FakeI2C:
    """I2C controller with a register map the Adafruit driver can probe."""

    def __init__(
        self,
        addresses: tuple[int, ...] = (0x40,),
        *,
        with_ftdi: bool = True,
    ) -> None:
        self._lock = Lock()
        self._memory: dict[int, dict[int, bytearray]] = {}
        self.deinited = False
        self.latency_ms: int | None = None
        self.frequency: int | None = None
        self.fail_vbus = False
        self._i2c: _BlinkaLayer | None = _BlinkaLayer(self) if with_ftdi else None
        for address in addresses:
            self.add(address)

    def add(self, address: int) -> None:
        """Seed manufacturer ID, device ID, and a 5 V bus reading."""
        self._memory[address] = {
            _MFG_ID: bytearray((0x54, 0x49)),
            _DEVICE_ID: bytearray((0x22, 0x80)),
            _VBUS: bytearray((0x06, 0x40, 0x00)),
        }

    def register(self, address: int, number: int) -> bytes:
        """Return the last bytes written to one register."""
        return bytes(self._memory[address].get(number, bytearray()))

    def try_lock(self) -> bool:
        """Claim the bus."""
        return self._lock.acquire(blocking=False)

    def unlock(self) -> None:
        """Release the bus."""
        self._lock.release()

    def deinit(self) -> None:
        """Mark the controller closed."""
        self.deinited = True

    def writeto(
        self,
        address: int,
        buffer: bytes | bytearray | memoryview,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        """Store a register write. An empty probe is a no-op."""
        if end is None:
            end = len(buffer)
        payload = bytes(buffer[start:end])
        if not payload:
            return
        self._memory.setdefault(address, {})[payload[0]] = bytearray(payload[1:])

    def readfrom_into(
        self,
        address: int,
        buffer: bytearray,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        """Fill ``buffer`` with zeros. Used only by the probe fallback."""
        del address
        if end is None:
            end = len(buffer)
        buffer[start:end] = b"\x00" * (end - start)

    def writeto_then_readfrom(
        self,
        address: int,
        out_buffer: bytes | bytearray | memoryview,
        in_buffer: bytearray,
        *,
        out_start: int = 0,
        out_end: int | None = None,
        in_start: int = 0,
        in_end: int | None = None,
    ) -> None:
        """Read a register into ``in_buffer`` after the address write."""
        if out_end is None:
            out_end = len(out_buffer)
        if in_end is None:
            in_end = len(in_buffer)
        out = bytes(out_buffer[out_start:out_end])
        if not out:
            return
        register = out[0]
        if register == _VBUS and self.fail_vbus:
            raise OSError("vbus nack")
        stored = self._memory.get(address, {}).get(register, bytearray())
        length = in_end - in_start
        in_buffer[in_start:in_end] = bytes(stored[:length]).ljust(length, b"\x00")


def _expected_volts(raw: int = _FIVE_VOLT_RAW) -> float32:
    return float32((raw >> 4) * _VBUS_LSB_V)


@pytest.fixture
def quiet_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the driver's reset delay and the sample-period sleep."""
    monkeypatch.setattr("adafruit_ina228.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("poulet_py.hardware.sensor.ina228.precise_sleep", lambda _seconds: None)


@pytest.fixture
def bus(quiet_sleep: None) -> FakeI2C:
    """Shared fake controller at the default address."""
    del quiet_sleep
    return FakeI2C()


def test_defaults_and_validation() -> None:
    device = INA228()
    assert device.acquisition_type is AcquisitionType.CONTINUOUS
    assert device.address == 0x40
    assert device.sample_rate == 10
    assert device.mode is Mode.CONT_BUS
    assert device.averaging_count is AveragingCount.COUNT_1
    assert device.bus_voltage_conv_time is ConversionTime.TIME_50_US
    assert device.buffer_size == 100
    assert device.ftdi_latency_ms == 1
    assert device.skip_reset is False
    assert device.name == "ina228"
    assert not device.is_open
    assert INA228(ftdi_latency_ms=None).ftdi_latency_ms is None
    assert int(Mode.CONT_BUS) == 0x09
    assert int(Mode.CONTINUOUS) == int(Mode.CONT_TEMP_BUS_SHUNT)
    assert int(Mode.TRIGGERED) == int(Mode.TRIG_TEMP_BUS_SHUNT)


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"sample_rate": 0},),
        ({"sample_rate": 10001},),
        ({"bus_frequency": 0},),
        ({"bus_frequency": 1_000_001},),
        ({"ftdi_latency_ms": -1},),
        ({"ftdi_latency_ms": 256},),
        ({"buffer_size": 0},),
        ({"mode": 0x08},),
        ({"acquisition_type": "sideways"},),
    ],
)
def test_settings_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        INA228(**kwargs)


def test_enum_values_match_the_driver() -> None:
    assert int(ConversionTime.TIME_4120_US) == DriverConversionTime.TIME_4120_US
    assert int(AveragingCount.COUNT_1024) == DriverAveragingCount.COUNT_1024
    assert int(Mode.CONT_TEMP_BUS_SHUNT) == DriverMode.CONT_TEMP_BUS_SHUNT


def test_register_read_converts_bus_voltage(bus: FakeI2C) -> None:
    device = INA228(
        i2c=bus,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        mode=Mode.CONT_BUS,
        averaging_count=AveragingCount.COUNT_16,
        bus_voltage_conv_time=ConversionTime.TIME_150_US,
        shunt_voltage_conv_time=ConversionTime.TIME_50_US,
        temp_conv_time=ConversionTime.TIME_50_US,
    )
    device.open()
    try:
        assert bus.latency_ms == 1
        assert bus.register(0x40, _ADC_CONFIG) == bytes((0x94, 0x02))
        sample = device.read_sample()
        assert sample is not None
        assert float(sample["data"]) == pytest.approx(float(_expected_volts()))
        assert int(sample["timestamp"]) > 0
    finally:
        device.close()
    assert not bus.deinited
    assert not device.is_open


def test_close_then_reopen_finite_and_continuous(bus: FakeI2C) -> None:
    finite = INA228(
        i2c=bus,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
    )
    finite.open()
    try:
        assert finite.is_open
        assert not finite.is_capturing
        assert getattr(finite, "_acquisition_thread", None) is None
        first = finite.read_sample()
        assert first is not None
        with pytest.raises(RuntimeError, match="not capturing"):
            finite.read_many_sample(zeros(1, dtype=first.dtype), n=1, timeout=0)
        finite.start_capture()
        copied = zeros(1, dtype=first.dtype)
        assert finite.read_many_sample(copied, n=1, timeout=1) == 1
        assert float(copied["data"][0]) == pytest.approx(float(_expected_volts()))
        finite.open()
    finally:
        finite.close()
    assert not finite.is_capturing
    finite.close()
    finite.open()
    try:
        assert not finite.is_capturing
        again = finite.read_sample()
        assert again is not None
        assert float(again["data"]) == pytest.approx(float(_expected_volts()))
    finally:
        finite.close()

    continuous = INA228(i2c=bus, name="pad", sample_rate=10000, ftdi_latency_ms=None)
    continuous.open()
    try:
        assert continuous.is_capturing
        assert continuous._acquisition_thread.is_alive()
        sample = continuous.read_sample(timeout=1)
        assert sample is not None
        assert float(sample["data"]) == pytest.approx(float(_expected_volts()))
    finally:
        continuous.close()
    assert getattr(continuous, "_acquisition_thread", None) is None
    continuous.open()
    try:
        assert continuous.is_capturing
        reopened = continuous.read_sample(timeout=1)
        assert reopened is not None
    finally:
        continuous.close()
    assert not bus.deinited


def test_internal_bus_is_recreated(quiet_sleep: None, monkeypatch: pytest.MonkeyPatch) -> None:
    del quiet_sleep
    created: list[FakeI2C] = []

    def _factory(frequency: int) -> FakeI2C:
        bus = FakeI2C()
        bus.frequency = frequency
        created.append(bus)
        return bus

    monkeypatch.setattr("poulet_py.hardware.sensor.ina228._open_i2c_bus", _factory)
    device = INA228(
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
        bus_frequency=100_000,
    )
    device.open()
    device.close()
    assert created[0].deinited
    assert created[0].frequency == 100_000
    device.open()
    device.close()
    assert len(created) == 2
    assert created[1].deinited
    assert not device.is_open


def test_missing_ftdi_chain_closes(quiet_sleep: None) -> None:
    del quiet_sleep
    bus = FakeI2C(with_ftdi=False)
    device = INA228(i2c=bus, acquisition_type=AcquisitionType.FINITE, sample_rate=10000)
    with pytest.raises(RuntimeError, match="Failed to open"):
        device.open()
    assert not device.is_open
    assert not bus.deinited


def test_bad_manufacturer_id_closes(quiet_sleep: None) -> None:
    del quiet_sleep
    bus = FakeI2C()
    bus._memory[0x40][_MFG_ID] = bytearray((0x00, 0x00))
    device = INA228(
        i2c=bus,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
    )
    with pytest.raises(RuntimeError, match="Failed to open"):
        device.open()
    assert not device.is_open


def test_repeated_read_errors_stop_the_thread(bus: FakeI2C) -> None:
    bus.fail_vbus = True
    source = INA228Source(
        "ina228_mouse",
        i2c=bus,
        sample_rate=10000,
        ftdi_latency_ms=None,
        buffer_size=8,
    )
    source.open()
    device = source.device
    assert isinstance(device, INA228)
    try:
        thread = device._acquisition_thread
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert device.is_open
        assert not device.is_capturing
        assert device.read_error is not None
        assert "vbus nack" in str(device.read_error)
        with pytest.raises(RuntimeError, match="capture stopped"):
            source._continuous_acquisition()
    finally:
        source.close()
    assert device.read_error is None
    assert not device.is_capturing
    bus.fail_vbus = False
    source.open()
    try:
        assert device.is_open
        assert device.is_capturing
        assert device.read_error is None
        deadline = monotonic() + 2
        while source._buffer_idx == 0 and monotonic() < deadline:
            source._continuous_acquisition()
        assert source._buffer_idx > 0
    finally:
        source.close()


def test_blocking_read_reports_capture_failure(
    bus: FakeI2C, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = Event()
    read_bus = Event()
    original_wait = INA228._wait_for_samples
    errors: list[RuntimeError] = []

    def observe_wait(device: INA228, need: int, timeout: float | None) -> None:
        waiting.set()
        original_wait(device, need, timeout)

    def wait_to_read(_device: INA228) -> None:
        read_bus.wait()

    monkeypatch.setattr(INA228, "_wait_for_samples", observe_wait)
    monkeypatch.setattr(INA228, "_pace", wait_to_read)
    device = INA228(i2c=bus, ftdi_latency_ms=None)

    def read() -> None:
        rows = zeros(device.buffer_size, dtype=device._buffer.dtype)
        try:
            device.read_many_sample(rows)
        except RuntimeError as error:
            errors.append(error)

    reader = Thread(target=read, daemon=True)
    with device:
        try:
            reader.start()
            assert waiting.wait(2)
            bus.fail_vbus = True
        finally:
            read_bus.set()
        reader.join(timeout=2)
        unblocked = not reader.is_alive()
        capture_error = device.read_error
        assert not device.is_capturing

    with device._acquisition_condition:
        device._acquisition_condition.notify_all()
    reader.join(timeout=2)
    assert unblocked
    assert len(errors) == 1
    assert "capture stopped" in str(errors[0])
    assert errors[0].__cause__ is capture_error


def test_shared_bus_survives_one_close(quiet_sleep: None) -> None:
    del quiet_sleep
    bus = FakeI2C(addresses=(0x40, 0x41))
    mouse = INA228(
        i2c=bus,
        address=0x40,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
    )
    pad = INA228(
        i2c=bus,
        address=0x41,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
    )
    mouse.open()
    pad.open()
    mouse.close()
    try:
        assert not bus.deinited
        assert pad.is_open
        sample = pad.read_sample()
        assert sample is not None
    finally:
        pad.close()
    assert not bus.deinited


def test_internal_bus_install_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr("poulet_py.hardware.sensor.ina228.import_module", _missing)
    with pytest.raises(ImportError, match=r"adafruit-circuitpython-ina228"):
        _open_i2c_bus(400_000)


def test_source_wrapper_keeps_bus_voltage(bus: FakeI2C) -> None:
    source = INA228Source(
        "ina228_mouse",
        i2c=bus,
        address=0x40,
        buffer_size=8,
        ftdi_latency_ms=None,
    )
    assert isinstance(source, HardwareSource)
    assert isinstance(source.device, INA228)
    assert source.device.sample_rate == 10
    assert source.device.name == "ina228_mouse"
    assert source.buffer_size == 8
    assert source.device.buffer_size == 8
    assert source.device.acquisition_type is AcquisitionType.CONTINUOUS
    source.open()
    try:
        deadline = monotonic() + 2
        while source._buffer_idx == 0 and monotonic() < deadline:
            source._continuous_acquisition()
        assert source._buffer_idx > 0
        names = source._buffer.dtype.names
        assert names is not None
        assert "bus_voltage" in names
        assert float(source._buffer[0]["bus_voltage"]) == pytest.approx(float(_expected_volts()))
    finally:
        source.close()
    assert not source.is_open
    assert not source.device.is_open
    assert not bus.deinited
    source.open()
    source.close()


def test_sample_rate_hz_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"Use sample_rate"):
        INA228(sample_rate_Hz=50)
    with pytest.raises(ValueError, match=r"Use sample_rate"):
        INA228Source("ina228_mouse", sample_rate_Hz=50)
    device = INA228()
    with pytest.raises(ValueError, match=r"Use sample_rate"):
        INA228Source("ina228_mouse", device=device, sample_rate_Hz=50)


def test_source_accepts_an_existing_device(bus: FakeI2C) -> None:
    device = INA228(
        i2c=bus,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
    )
    source = INA228Source("vbus", device=device, buffer_size=4)
    assert source.device is device
    assert source.buffer_size == 4
    assert device.buffer_size == 100
    with pytest.raises(ValueError, match="not both"):
        INA228Source("vbus", device=device, i2c=bus)
    with pytest.raises(ValueError, match="address"):
        INA228Source("vbus", device=device, address=0x41)


def test_finite_source_does_not_stream(bus: FakeI2C) -> None:
    source = INA228Source(
        "vbus",
        i2c=bus,
        acquisition_type=AcquisitionType.FINITE,
        sample_rate=10000,
        ftdi_latency_ms=None,
        buffer_size=4,
    )
    source.open()
    try:
        assert not source.device.is_capturing
        source._continuous_acquisition()
        assert source._buffer_idx == 0
    finally:
        source.close()


def test_import_paths() -> None:
    assert sensor_pkg.INA228 is INA228
    assert io_pkg.INA228Source is INA228Source
    assert sources_pkg.INA228Source is INA228Source
    assert ina228_source_module.INA228Source is INA228Source
    assert ina228_source_module.Mode is Mode
    assert ina228_source_module.ConversionTime is ConversionTime
    assert ina228_source_module.AveragingCount is AveragingCount
