"""MAX31856 against an in-memory SPI register file."""

import logging
from collections.abc import Iterator
from threading import Thread
from time import monotonic, sleep
from typing import Any

import pytest
from numpy import dtype
from pydantic import ValidationError
from pytest import LogCaptureFixture, MonkeyPatch

from poulet_py.hardware import sensor as sensor_pkg
from poulet_py.hardware.common import AcquisitionType
from poulet_py.hardware.sensor import max31856 as max31856_module
from poulet_py.hardware.sensor.max31856 import MAX31856, ThermocoupleType
from poulet_py.io import Max31856Source as IoMax31856Source
from poulet_py.io import ThermocoupleType as IoThermocoupleType
from poulet_py.io.sources import Max31856Source as SourcesMax31856Source
from poulet_py.io.sources import ThermocoupleType as SourcesThermocoupleType
from poulet_py.io.sources.max31856 import Max31856Source
from poulet_py.io.sources.max31856 import ThermocoupleType as SourceThermocoupleType

_CR0 = 0x00
_WRITE_BIT = 0x80
_CR1_WRITE = 0x81
_ONESHOT = 0x40
_LINEAR = b"\x01\x90\x00"
_REFERENCE = b"\x19\x00"
_OPEN_TC = 0x01


class _FakeSpi:
    """Register file with the MAX31856 write bit and auto-increment reads."""

    def __init__(self) -> None:
        self.regs = bytearray(16)
        self.writes: list[bytes] = []
        self.deinit_count = 0
        self.baudrate = 0
        self.polarity = 0
        self.phase = 0
        self._locked = False
        self._read_at: int | None = None
        self.lock_held = False
        self.clear_oneshot = True
        self.fault_after_conversion: int | None = None

    def load_conversion(self, linear: bytes, reference: bytes, faults: int = 0) -> None:
        """Place one linearized temperature, cold junction, and status byte."""
        self.regs[0x0C:0x0F] = linear
        self.regs[0x0A:0x0C] = reference
        self.regs[0x0F] = faults

    def try_lock(self) -> bool:
        """Return False when this bus is already locked or held elsewhere."""
        if self.lock_held or self._locked:
            return False
        self._locked = True
        return True

    def unlock(self) -> None:
        """Release the bus lock."""
        self._locked = False
        self._read_at = None

    def configure(self, *, baudrate: int, polarity: int, phase: int) -> None:
        """Record the SPI mode requested by the device."""
        self.baudrate = baudrate
        self.polarity = polarity
        self.phase = phase

    def write(self, buffer: bytearray, start: int = 0, end: int | None = None) -> None:
        """Store a write, or remember the address of a following read."""
        stop = len(buffer) if end is None else end
        payload = bytes(buffer[start:stop])
        self.writes.append(payload)
        if not payload:
            return
        command = payload[0]
        if command & _WRITE_BIT:
            register = command & 0x7F
            for offset, value in enumerate(payload[1:]):
                self._store(register + offset, value)
            self._read_at = None
            return
        self._read_at = command & 0x7F

    def readinto(self, buffer: bytearray, start: int = 0, end: int | None = None) -> None:
        """Fill ``buffer`` from the latched register address."""
        if self._read_at is None:
            raise RuntimeError("SPI read without an address")
        stop = len(buffer) if end is None else end
        address = self._read_at
        for index in range(start, stop):
            buffer[index] = self.regs[address] if address < len(self.regs) else 0
            address += 1
        self._read_at = address

    def deinit(self) -> None:
        """Count releases of a bus the device created."""
        self.deinit_count += 1

    def _store(self, address: int, value: int) -> None:
        if address == _CR0 and value & _ONESHOT:
            if self.fault_after_conversion is not None:
                self.regs[0x0F] = self.fault_after_conversion & 0xFF
            if self.clear_oneshot:
                value &= ~_ONESHOT
        if 0 <= address < len(self.regs):
            self.regs[address] = value & 0xFF


class _DropAverageSpi(_FakeSpi):
    """Stores CR1 with the averaging bits cleared."""

    def _store(self, address: int, value: int) -> None:
        if address == 0x01:
            value &= ~0x70
        super()._store(address, value)


class _ChipSelect:
    """Records chip-select levels. Idle is high."""

    def __init__(self) -> None:
        self.history: list[bool] = []
        self._value = True

    @property
    def value(self) -> bool:
        return self._value

    @value.setter
    def value(self, new: bool) -> None:
        self._value = new
        self.history.append(new)


def _invalid(**kwargs: Any) -> MAX31856:
    return MAX31856(**kwargs)


def _bus(**kwargs: Any) -> tuple[MAX31856, _FakeSpi]:
    fake = _FakeSpi()
    fake.load_conversion(_LINEAR, _REFERENCE)
    device = MAX31856(spi=fake, **kwargs)
    return device, fake


def _owned_factory(created: list[_FakeSpi]) -> object:
    def factory(_clock: object, _mosi: object, _miso: object) -> _FakeSpi:
        bus = _FakeSpi()
        bus.load_conversion(_LINEAR, _REFERENCE)
        created.append(bus)
        return bus

    return factory


@pytest.fixture
def finite_pair() -> Iterator[tuple[MAX31856, _FakeSpi]]:
    device, fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=4)
    yield device, fake
    device.close()


def test_defaults_and_rejected_settings() -> None:
    device = MAX31856()
    assert device.acquisition_type is AcquisitionType.CONTINUOUS
    assert device.thermocouple_type is ThermocoupleType.K
    assert device.baud_rate == 500_000
    assert device.averaging == 1
    assert device.temperature_thresholds == (-2.0, 40.0)
    assert device.reference_temperature_thresholds == (-2.0, 40.0)
    assert not device.is_open

    with pytest.raises(ValidationError):
        _invalid(averaging=3)
    with pytest.raises(ValidationError):
        _invalid(thermocouple_type=9)
    with pytest.raises(ValidationError):
        _invalid(baud_rate="fast")
    with pytest.raises(ValidationError):
        _invalid(temperature_thresholds=(1.0,))


def test_missing_spi_library_names_the_sources_extra(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(max31856_module, "SPI", None)
    monkeypatch.setattr(max31856_module, "_SPI_IMPORT_ERROR", ImportError("board"))
    device = MAX31856(acquisition_type=AcquisitionType.FINITE)
    with pytest.raises(RuntimeError, match="Failed to open") as caught:
        device.open()
    cause = caught.value.__cause__
    assert isinstance(cause, ImportError)
    assert "poulet_py[sources]" in str(cause)
    assert "poulet_py[io]" in str(cause)
    assert "poulet_py[all]" in str(cause)
    assert not device.is_open


def test_register_read_converts_temperature_and_logs_faults(
    caplog: LogCaptureFixture,
) -> None:
    device, fake = _bus(
        acquisition_type=AcquisitionType.FINITE,
        buffer_size=4,
        baud_rate=125_000,
        thermocouple_type=ThermocoupleType.J,
    )
    fake.load_conversion(_LINEAR, _REFERENCE, _OPEN_TC)
    chip_select = _ChipSelect()
    device._cs = chip_select
    with caplog.at_level(logging.WARNING):
        device.open()
        sample = device.read_sample()
        device.close()

    assert sample is not None
    assert float(sample["data"]["temperature"]) == pytest.approx(25.0)
    assert float(sample["data"]["reference"]) == pytest.approx(25.0)
    assert int(sample["data"]["faults"]) == _OPEN_TC
    assert "open_tc" in caplog.text
    assert bytes((_CR1_WRITE, int(ThermocoupleType.J))) in fake.writes
    assert any(
        len(payload) == 2 and payload[0] == _WRITE_BIT and payload[1] & _ONESHOT
        for payload in fake.writes
    )
    assert fake.baudrate == 125_000
    assert fake.polarity == 0
    assert fake.phase == 1
    assert chip_select.history
    assert chip_select.history[0] is False
    assert chip_select.history[-1] is True
    assert fake.deinit_count == 0


def test_close_before_open_is_safe() -> None:
    device = MAX31856()
    device.close()
    assert not device.is_open


def test_close_then_reopen_keeps_a_borrowed_bus() -> None:
    device, fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    device.open()
    first = device.read_sample()
    device.close()
    assert not device.is_open
    assert fake.deinit_count == 0
    assert device._spi is fake
    device.open()
    second = device.read_sample()
    device.close()
    assert first is not None
    assert second is not None
    assert fake.deinit_count == 0


def test_close_then_reopen_replaces_an_owned_bus(monkeypatch: MonkeyPatch) -> None:
    created: list[_FakeSpi] = []
    monkeypatch.setattr(max31856_module, "SPI", _owned_factory(created))
    device = MAX31856(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    device.open()
    device.close()
    assert device._spi is None
    assert created[0].deinit_count == 1
    device.open()
    sample = device.read_sample()
    device.close()
    assert sample is not None
    assert float(sample["data"]["temperature"]) == pytest.approx(25.0)
    assert len(created) == 2
    assert created[1].deinit_count == 1


def test_continuous_capture_starts_in_open() -> None:
    device, _fake = _bus(buffer_size=4)
    device.open()
    try:
        assert device.acquisition_type is AcquisitionType.CONTINUOUS
        assert device.is_capturing
        sample = device.read_sample(timeout=1.0)
        assert sample is not None
    finally:
        device.close()
    assert not device.is_open
    assert not device.is_capturing


def test_finite_read_does_not_start_the_capture_thread(
    finite_pair: tuple[MAX31856, _FakeSpi],
) -> None:
    device, _fake = finite_pair
    device.open()
    assert device.is_open
    assert not device.is_capturing
    sample = device.read_sample()
    assert sample is not None
    assert not device.is_capturing


def test_source_wrapper_reads_continuous_samples() -> None:
    device, _fake = _bus(buffer_size=1)
    source = Max31856Source(name="max31856", device=device, buffer_size=1)
    source.open()
    try:
        deadline = monotonic() + 2.0
        while source._buffer_idx == 0 and monotonic() < deadline:
            sleep(0.02)
        assert source._buffer_idx > 0, device._error
        row = source._buffer[0]
        assert float(row["temperature"]) == pytest.approx(25.0)
        assert float(row["reference"]) == pytest.approx(25.0)
        assert "data" not in (source._buffer.dtype.names or ())
    finally:
        source.close()
    assert not source.is_open
    assert not device.is_open


def test_source_accepts_historical_settings() -> None:
    source = Max31856Source(
        name="tc",
        thermocouple_type=ThermocoupleType.T,
        baud_rate=250_000,
        averaging=8,
        buffer_size=3,
        temperature_thresholds=(-1.0, 30.0),
    )
    device = source.device
    assert isinstance(device, MAX31856)
    assert device.thermocouple_type is ThermocoupleType.T
    assert device.baud_rate == 250_000
    assert device.averaging == 8
    assert device.acquisition_type is AcquisitionType.CONTINUOUS
    assert device.buffer_size == 3
    assert source.buffer_size == 3
    assert device.temperature_thresholds == (-1.0, 30.0)
    built = MAX31856(baud_rate=111)
    with pytest.raises(ValueError, match="baud_rate"):
        Max31856Source(name="tc", device=built, baud_rate=10)
    assert built.baud_rate == 111


def test_source_rejects_noncontinuous_modes() -> None:
    for mode in (AcquisitionType.FINITE, AcquisitionType.NONE):
        with pytest.raises(ValueError, match="requires continuous acquisition"):
            Max31856Source(name="tc", acquisition_type=mode)
        with pytest.raises(ValueError, match="requires continuous acquisition"):
            Max31856Source(name="tc", device=MAX31856(acquisition_type=mode))


def test_existing_import_paths() -> None:
    assert IoMax31856Source is Max31856Source
    assert SourcesMax31856Source is Max31856Source
    assert IoThermocoupleType is ThermocoupleType
    assert SourcesThermocoupleType is ThermocoupleType
    assert SourceThermocoupleType is ThermocoupleType
    assert sensor_pkg.MAX31856 is MAX31856


def test_conversion_deadline_follows_datasheet_settings() -> None:
    cr0 = max31856_module._CR0_OCFAULT0
    one_shot_60 = max31856_module._conversion_limit_ns(1, cr0)
    one_shot_50 = max31856_module._conversion_limit_ns(1, cr0 | max31856_module._CR0_FILTER_50HZ)
    automatic_60 = max31856_module._conversion_limit_ns(1, cr0 | max31856_module._CR0_AUTOCONVERT)
    averaged = max31856_module._conversion_limit_ns(16, cr0)
    assert one_shot_60 == 232_500_000
    assert one_shot_50 == 277_500_000
    assert automatic_60 == 135_000_000
    assert averaged == 982_425_000
    assert one_shot_50 > one_shot_60 > automatic_60
    assert averaged > one_shot_60


def test_stuck_conversion_times_out() -> None:
    device, fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    fake.clear_oneshot = False
    device.open()
    elapsed = 0.0
    try:
        started = monotonic()
        with pytest.raises(TimeoutError, match="conversion") as caught:
            device.read_sample()
        elapsed = monotonic() - started
        message = str(caught.value)
        assert "averaging=1" in message
        assert "60 Hz" in message
        assert "one-shot" in message
    finally:
        device.close()
    assert 0.15 < elapsed < 1.0


def test_spi_lock_held_by_another_device_times_out() -> None:
    device, fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    device.open()
    fake.lock_held = True
    elapsed = 0.0
    try:
        started = monotonic()
        with pytest.raises(TimeoutError, match="another device"):
            device.read_sample()
        elapsed = monotonic() - started
    finally:
        device.close()
    assert 0.4 < elapsed < 1.5


def test_spi_lock_wait_observes_the_stop_event() -> None:
    device, fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    device.open()
    fake.lock_held = True

    def stop_soon() -> None:
        sleep(0.05)
        device._stop_acquisition_event.set()

    starter = Thread(target=stop_soon)
    starter.start()
    started = monotonic()
    try:
        sample = device.read_sample()
    finally:
        starter.join()
        device.close()
    assert sample is None
    assert monotonic() - started < 0.4


def test_averaging_is_programmed_in_cr1() -> None:
    cases = (
        (1, 0x00),
        (2, 0x10),
        (4, 0x20),
        (8, 0x30),
        (16, 0x40),
    )
    for samples, avgsel in cases:
        device, fake = _bus(
            acquisition_type=AcquisitionType.FINITE,
            buffer_size=2,
            thermocouple_type=ThermocoupleType.K,
            averaging=samples,
        )
        device.open()
        device.close()
        assert fake.regs[0x01] & 0x70 == avgsel
        assert fake.regs[0x01] & 0x0F == int(ThermocoupleType.K)


def test_averaging_readback_mismatch_raises() -> None:
    fake = _DropAverageSpi()
    fake.load_conversion(_LINEAR, _REFERENCE)
    device = MAX31856(
        spi=fake,
        acquisition_type=AcquisitionType.FINITE,
        averaging=16,
    )
    with pytest.raises(RuntimeError, match="Failed to open") as caught:
        device.open()
    cause = caught.value.__cause__
    assert isinstance(cause, RuntimeError)
    assert "averaging" in str(cause)
    assert not device.is_open


def test_voltage_modes_are_rejected_for_temperature_reads() -> None:
    for mode in (ThermocoupleType.G8, ThermocoupleType.G32):
        with pytest.raises(ValidationError, match="voltage"):
            _invalid(thermocouple_type=mode)


def test_source_dtype_is_the_flat_session_row() -> None:
    device, _fake = _bus(buffer_size=4)
    source = Max31856Source(name="max31856", device=device, buffer_size=4)
    source.open()
    try:
        sample_dtype = source._buffer.dtype
        assert sample_dtype.names == ("timestamp", "temperature", "reference", "faults")
        assert sample_dtype["timestamp"] == dtype("uint64")
        assert sample_dtype["temperature"] == dtype("float32")
        assert sample_dtype["reference"] == dtype("float32")
        assert sample_dtype["faults"] == dtype("uint8")
        assert device._buffer.dtype.names == ("timestamp", "data")
    finally:
        source.close()


def test_finite_reopen_after_armed_close_is_not_capturing() -> None:
    device, _fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    device.open()
    device.start_capture()
    assert device.is_capturing
    device.close()
    device.open()
    try:
        assert device.is_open
        assert not device.is_capturing
    finally:
        device.close()


def test_fault_status_is_read_after_the_conversion() -> None:
    device, fake = _bus(acquisition_type=AcquisitionType.FINITE, buffer_size=2)
    fake.regs[0x0F] = 0
    fake.fault_after_conversion = _OPEN_TC
    device.open()
    try:
        sample = device.read_sample()
    finally:
        device.close()
    assert sample is not None
    assert int(sample["data"]["faults"]) == _OPEN_TC


def test_source_forwards_a_borrowed_spi_bus() -> None:
    fake = _FakeSpi()
    source = Max31856Source(
        name="tc",
        spi=fake,
        buffer_size=2,
    )
    amplifier = source.device
    assert isinstance(amplifier, MAX31856)
    assert amplifier._spi is fake
    assert amplifier._internal_spi is False
