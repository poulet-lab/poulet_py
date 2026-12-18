import sys
from collections.abc import Iterator, Sequence
from math import isnan
from types import SimpleNamespace
from typing import Any

import busio
import pytest

import poulet_py
import poulet_py.hardware
import poulet_py.io
import poulet_py.io.sources
import poulet_py.stimulus
from poulet_py.hardware import AcquisitionType, BaseHardware, BaseStimulator
from poulet_py.hardware.stimulator.drv2605 import DRV2605, DRV2605CalibrationResult
from poulet_py.hardware.stimulator.drv2605.registers import (
    DRV2605_ADDR,
    ERM_OPEN_LOOP,
    LIBRARY_ERM_A,
    MODE_INTERNAL_TRIGGER,
    MODE_RTP,
    MODE_STANDBY,
    REG_CONTROL3,
    REG_GO,
    REG_LIBRARY,
    REG_MODE,
    REG_OD_CLAMP,
    REG_RATED_VOLTAGE,
    REG_RTP_INPUT,
    REG_WAVESEQ1,
    RTP_UNSIGNED,
)
from poulet_py.io.sources.drv2605l import DRV2605Source
from poulet_py.io.sources.hardware import HardwareSource
from poulet_py.stimulus import DRV2605Stimulus, EmptyStimulus
from poulet_py.stimulus.common import BaseStimulus
from poulet_py.utils.experiment import Trial

_RATED_CODE = 142
_CLAMP_CODE = 228
_RTP_2V = 170


class FakeBus:
    """I2C bus that stores DRV2605L registers and records writes."""

    def __init__(self) -> None:
        self.registers: dict[int, int] = {}
        self.writes: list[bytes] = []
        self.fail_payloads: set[bytes] = set()
        self.auto_clear_go = True
        self.closed = False
        self.locked = 0
        self.frequency: int | None = None
        self._i2c = SimpleNamespace(_i2c=SimpleNamespace(ftdi=_Latency()))

    def try_lock(self) -> bool:
        self.locked += 1
        return True

    def unlock(self) -> None:
        self.locked -= 1

    def deinit(self) -> None:
        self.closed = True

    def writeto(
        self,
        address: int,
        buffer: bytes,
        *,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        del address
        payload = _slice(buffer, start, end)
        self._reject(payload)
        self.writes.append(payload)
        if len(payload) < 2:
            return
        register = payload[0]
        for offset, value in enumerate(payload[1:]):
            self.registers[register + offset] = value

    def writeto_then_readfrom(
        self,
        address: int,
        out_buffer: bytes,
        in_buffer: bytearray,
        *,
        out_start: int = 0,
        out_end: int | None = None,
        in_start: int = 0,
        in_end: int | None = None,
    ) -> None:
        del address
        payload = _slice(out_buffer, out_start, out_end)
        self.writes.append(payload)
        if in_end is None:
            in_end = len(in_buffer)
        register = payload[0] if payload else 0
        for index in range(in_start, in_end):
            in_buffer[index] = self._read(register + index - in_start)

    def _read(self, register: int) -> int:
        if register == REG_GO and self.auto_clear_go:
            return 0
        return self.registers.get(register, 0) & 0xFF

    def _reject(self, payload: bytes) -> None:
        if payload in self.fail_payloads:
            raise OSError("nack")


class _Latency:
    def __init__(self) -> None:
        self.milliseconds: int | None = None

    def set_latency_timer(self, milliseconds: int) -> None:
        self.milliseconds = milliseconds


def _slice(buffer: bytes, start: int, end: int | None) -> bytes:
    if end is None:
        end = len(buffer)
    return bytes(buffer[start:end])


def _payloads(bus: FakeBus) -> list[bytes]:
    return [item for item in bus.writes if item]


@pytest.fixture
def bus() -> FakeBus:
    return FakeBus()


@pytest.fixture
def device(bus: FakeBus) -> DRV2605:
    """Closed driver bound to ``bus``."""
    return DRV2605(i2c=bus, ftdi_latency_ms=None, name="drv2605")


@pytest.fixture
def opened(device: DRV2605) -> Iterator[DRV2605]:
    device.open()
    try:
        yield device
    finally:
        device.close()


def test_public_types() -> None:
    assert issubclass(DRV2605, BaseHardware)
    assert issubclass(DRV2605, BaseStimulator)
    assert issubclass(DRV2605Source, HardwareSource)
    assert DRV2605_ADDR == 0x5A


def test_defaults_and_address(device: DRV2605) -> None:
    assert device.address == DRV2605_ADDR
    assert device.motor_type == "erm"
    assert device.loop_mode == "closed_loop"
    assert device.rated_voltage == pytest.approx(3.0)
    assert device.maximum_voltage == pytest.approx(5.0)
    assert device.acquisition_type == AcquisitionType.FINITE
    assert not device.is_open


def test_closed_loop_requires_maximum_above_rated() -> None:
    with pytest.raises(ValueError, match="maximum_voltage"):
        DRV2605(maximum_voltage=1.0, ftdi_latency_ms=None)


def test_closed_loop_requires_saved_calibration() -> None:
    with pytest.raises(ValueError, match="saved calibration"):
        DRV2605(auto_cal_comp=None, ftdi_latency_ms=None)


def test_voltage_must_match_saved_calibration() -> None:
    with pytest.raises(ValueError, match="differs from the saved"):
        DRV2605(rated_voltage=2.5, maximum_voltage=4.0, ftdi_latency_ms=None)


def test_calibration_requires_closed_loop() -> None:
    with pytest.raises(ValueError, match="closed_loop"):
        DRV2605(loop_mode="open_loop", calibrate=True, ftdi_latency_ms=None)


def test_open_loop_can_omit_calibration() -> None:
    device = DRV2605(
        loop_mode="open_loop",
        auto_cal_comp=None,
        auto_cal_bemf=None,
        bemf_gain=None,
        calibration_rated_voltage=None,
        calibration_maximum_voltage=None,
        ftdi_latency_ms=None,
    )
    assert device.loop_mode == "open_loop"


def test_stimulus_limits() -> None:
    with pytest.raises(ValueError, match="RTP duration"):
        DRV2605Stimulus(duration=40)
    DRV2605Stimulus(duration=50)
    DRV2605Stimulus(duration=5000)
    with pytest.raises(ValueError, match="repeat_count"):
        DRV2605Stimulus(mode="play_waveform", repeat_count=0)
    built = DRV2605Stimulus(drive_voltage=2.0, duration=50).build()
    assert built["mode"] == "rtp"
    assert built["drive_voltage"] == pytest.approx(2.0)


def test_open_writes_closed_loop_erm_block(opened: DRV2605, bus: FakeBus) -> None:
    payloads = _payloads(bus)
    assert bytes((REG_MODE, MODE_STANDBY)) in payloads
    assert bytes((REG_RATED_VOLTAGE, _RATED_CODE, _CLAMP_CODE, 0x05, 0xA5, 0x01)) in payloads
    assert bytes((REG_MODE, MODE_INTERNAL_TRIGGER)) in payloads
    assert bus.locked == 0
    assert not bus.closed
    assert opened.is_open


def test_open_loop_sets_the_open_loop_bit(bus: FakeBus) -> None:
    device = DRV2605(i2c=bus, loop_mode="open_loop", ftdi_latency_ms=None)
    device.open()
    try:
        assert bytes((REG_OD_CLAMP, _CLAMP_CODE)) in _payloads(bus)
        assert bytes((REG_CONTROL3, ERM_OPEN_LOOP)) in _payloads(bus)
    finally:
        device.close()


def test_ftdi_latency_defaults_to_1ms(bus: FakeBus) -> None:
    assert DRV2605(i2c=bus).ftdi_latency_ms == 1


def test_ftdi_latency_is_applied(bus: FakeBus) -> None:
    device = DRV2605(i2c=bus, ftdi_latency_ms=4, name="drv")
    device.open()
    try:
        assert bus._i2c._i2c.ftdi.milliseconds == 4
    finally:
        device.close()


def test_missing_ftdi_aborts_open(bus: FakeBus) -> None:
    bus._i2c = SimpleNamespace()
    device = DRV2605(i2c=bus)
    with pytest.raises(RuntimeError, match="Failed to open"):
        device.open()
    assert not device.is_open
    assert not bus.closed


def test_close_then_reopen(opened: DRV2605, bus: FakeBus) -> None:
    opened.close()
    assert not opened.is_open
    assert not opened.is_capturing
    assert not bus.closed
    standby_after_close = _payloads(bus).count(bytes((REG_MODE, MODE_STANDBY)))
    opened.open()
    try:
        assert opened.is_open
        assert not opened.is_capturing
        assert _payloads(bus).count(bytes((REG_MODE, MODE_STANDBY))) > standby_after_close
    finally:
        opened.close()


def test_shared_bus_stays_open_for_a_second_driver(bus: FakeBus) -> None:
    first = DRV2605(i2c=bus, ftdi_latency_ms=None, name="a")
    second = DRV2605(i2c=bus, ftdi_latency_ms=None, name="b", address=0x5B)
    first.open()
    second.open()
    first.close()
    second.close()
    assert not bus.closed


def test_internal_bus_is_created_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[FakeBus] = []

    def factory(*args: Any, **kwargs: Any) -> FakeBus:
        del args
        bus = FakeBus()
        frequency = kwargs.get("frequency")
        bus.frequency = frequency if isinstance(frequency, int) else None
        created.append(bus)
        return bus

    class _Board:
        def __init__(self) -> None:
            self.SCL = object()
            self.SDA = object()

    monkeypatch.setitem(sys.modules, "board", _Board())
    monkeypatch.setattr(busio, "I2C", factory)
    device = DRV2605(ftdi_latency_ms=None)
    device.open()
    try:
        assert created[0].frequency == 400_000
        assert device.is_open
    finally:
        device.close()
    assert created[0].closed


def test_commands_require_open(device: DRV2605) -> None:
    with pytest.raises(RuntimeError, match="not open"):
        device.start_stimuli([DRV2605Stimulus(duration=50)])


def test_register_conversions(device: DRV2605) -> None:
    assert device._rtp_register(2.0) == _RTP_2V
    assert device._rtp_register(3.0) == 255
    assert device._overdrive_register() == _CLAMP_CODE
    assert device._rated_voltage_register(0) == _RATED_CODE
    assert device._drive_time() == 0x13
    lra = DRV2605(motor_type="lra", loop_mode="open_loop", ftdi_latency_ms=None)
    assert lra._drive_time() == 24
    assert lra._frequency_to_period(175.0) == 58
    assert lra._period_to_frequency(58) == pytest.approx(1_000_000.0 / (58 * 98.46))


def test_rtp_start_and_stop(opened: DRV2605, bus: FakeBus) -> None:
    opened.start_capture()
    stimulus = DRV2605Stimulus(mode="rtp", drive_voltage=2.0, duration=50)
    opened.start_stimuli([stimulus], wait=True)
    payloads = _payloads(bus)
    assert bytes((REG_RTP_INPUT, _RTP_2V)) in payloads
    assert bytes((REG_MODE, MODE_RTP)) in payloads
    assert payloads.count(bytes((REG_MODE, MODE_INTERNAL_TRIGGER))) >= 1
    rows = _rows(opened)
    assert len(rows) == 4
    data = [item["data"] for item in rows]
    assert [float(item["drive_voltage"]) for item in data] == pytest.approx([0.0, 2.0, 2.0, 0.0])
    assert [int(item["drive_value"]) for item in data] == [0, _RTP_2V, _RTP_2V, 0]
    assert int(data[0]["time_roundtrip"]) == 0
    assert int(data[1]["time_roundtrip"]) >= 0
    assert int(rows[0]["timestamp"]) <= int(rows[1]["timestamp"])


def test_other_stimulus_is_ignored(opened: DRV2605, bus: FakeBus) -> None:
    before = len(bus.writes)
    opened.start_stimuli([EmptyStimulus(duration=20)], wait=True)
    assert len(bus.writes) == before


def test_erm_waveform_requires_open_loop(opened: DRV2605) -> None:
    stimulus = DRV2605Stimulus(mode="play_waveform", duration=20, repeat_count=1)
    with pytest.raises(ValueError, match="open_loop"):
        opened.start_stimuli([stimulus], wait=True)


def test_waveform_writes_library_and_go(bus: FakeBus) -> None:
    device = DRV2605(i2c=bus, loop_mode="open_loop", ftdi_latency_ms=None)
    device.open()
    try:
        device.start_capture()
        stimulus = DRV2605Stimulus(
            mode="play_waveform",
            waveform=16,
            repeat_count=1,
            duration=20,
        )
        device.start_stimuli([stimulus], wait=True)
        payloads = _payloads(bus)
        assert bytes((REG_LIBRARY, LIBRARY_ERM_A)) in payloads
        assert bytes((REG_WAVESEQ1, 16, 0, 0, 0, 0, 0, 0, 0)) in payloads
        assert bytes((REG_GO, 1)) in payloads
        assert bytes((REG_GO, 0)) in payloads
        assert bytes((REG_CONTROL3, ERM_OPEN_LOOP | RTP_UNSIGNED)) not in payloads
    finally:
        device.close()


def test_start_failure_can_continue(bus: FakeBus) -> None:
    bus.fail_payloads.add(bytes((REG_MODE, MODE_RTP)))
    device = DRV2605(
        i2c=bus,
        ftdi_latency_ms=None,
        i2c_retry_attempts=0,
        continue_on_i2c_error=True,
    )
    device.open()
    try:
        device.start_stimuli([DRV2605Stimulus(duration=50)], wait=True)
        assert device.is_open
    finally:
        device.close()


def test_start_failure_can_raise(bus: FakeBus) -> None:
    bus.fail_payloads.add(bytes((REG_MODE, MODE_RTP)))
    device = DRV2605(
        i2c=bus,
        ftdi_latency_ms=None,
        i2c_retry_attempts=0,
        continue_on_i2c_error=False,
    )
    device.open()
    try:
        with pytest.raises(RuntimeError, match="stimulus failed"):
            device.start_stimuli([DRV2605Stimulus(duration=50)], wait=True)
    finally:
        device.close()


def test_worker_failure_stops_playback_before_close(
    opened: DRV2605, bus: FakeBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_wait(_stimulus: DRV2605Stimulus) -> bool:
        assert bus._read(REG_MODE) == MODE_RTP
        raise ValueError("worker failed while playing")

    monkeypatch.setattr(DRV2605Stimulus, "wait_state_end", fail_wait)
    with pytest.raises(RuntimeError, match="stimulus failed") as failure:
        opened.start_stimuli([DRV2605Stimulus(duration=50)], wait=True)
    assert str(failure.value.__cause__) == "worker failed while playing"
    assert bus._read(REG_MODE) == MODE_STANDBY


def test_driver_rejects_multiple_and_overlapping_effects(opened: DRV2605) -> None:
    first = DRV2605Stimulus(pre_delay=10000, duration=50)
    second = DRV2605Stimulus(duration=50)
    with pytest.raises(ValueError, match="one motor effect"):
        opened.start_stimuli([first, second])
    assert not opened.stimulus_running

    opened.start_stimuli([first])
    with pytest.raises(RuntimeError, match="already running"):
        opened.start_stimuli([second])
    assert first.running
    assert not second.running
    opened.stop_stimulus()


def test_auto_calibration_reads_the_result(bus: FakeBus) -> None:
    bus.registers[0x18] = 0x11
    bus.registers[0x19] = 0x22
    bus.registers[0x1A] = 0x07
    device = DRV2605(i2c=bus, calibrate=True, ftdi_latency_ms=None, name="cal")
    device.open()
    try:
        result = device.calibration
        assert isinstance(result, DRV2605CalibrationResult)
        assert result.success
        assert result.auto_cal_comp == 0x11
        assert result.auto_cal_bemf == 0x22
        assert result.bemf_gain == 0x03
        assert device.y is result
        assert device.auto_cal_comp == 0x11
    finally:
        device.close()


def test_failed_calibration_aborts_open(bus: FakeBus) -> None:
    bus.registers[0x00] = 0x08
    device = DRV2605(i2c=bus, calibrate=True, ftdi_latency_ms=None)
    with pytest.raises(RuntimeError, match="Failed to open") as caught:
        device.open()
    assert caught.value.__cause__ is not None
    assert "auto calibration failed" in str(caught.value.__cause__)
    assert not device.is_open


def test_calibration_timeout(bus: FakeBus) -> None:
    bus.auto_clear_go = False
    bus.registers[REG_GO] = 1
    device = DRV2605(
        i2c=bus,
        calibrate=True,
        ftdi_latency_ms=None,
        auto_calibration_timeout_s=0.05,
        auto_calibration_poll_s=0.01,
    )
    with pytest.raises(RuntimeError, match="Failed to open") as caught:
        device.open()
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert not device.is_open


def test_context_manager_leaves_a_shared_bus_open(bus: FakeBus) -> None:
    with DRV2605(i2c=bus, ftdi_latency_ms=None) as device:
        assert device.is_open
    assert not device.is_open
    assert not bus.closed


def test_source_forwards_settings_and_keeps_the_bus(bus: FakeBus) -> None:
    source = DRV2605Source(
        name="drv2605",
        address=0x5A,
        i2c=bus,
        i2c_retry_attempts=10,
        i2c_retry_backoff_s=0.001,
        continue_on_i2c_error=True,
        buffer_size=1_000,
        ftdi_latency_ms=None,
    )
    assert isinstance(source.device, DRV2605)
    assert source.device.name == "drv2605"
    assert source.rated_voltage == pytest.approx(3.0)
    assert source.loop_mode == "closed_loop"
    assert source.buffer_size == 1_000
    assert source.device.buffer_size == 100
    assert source.device._i2c is bus
    source.open()
    try:
        assert source.is_open
        assert source.device.is_open
    finally:
        source.close()
    assert not source.is_open
    assert not source.device.is_open
    assert not bus.closed
    source.open()
    try:
        assert source.device.is_open
    finally:
        source.close()


def test_source_records_edges(bus: FakeBus) -> None:
    source = DRV2605Source(name="drv2605", i2c=bus, ftdi_latency_ms=None)
    source.open()
    try:
        stimulus = DRV2605Stimulus(drive_voltage=2.0, duration=50)
        assert source.start_trial(Trial(stimuli=stimulus))
        assert source.wait()
        assert source._buffer_idx == 4
        assert bus._read(REG_MODE) == MODE_INTERNAL_TRIGGER
        rows = source._buffer[:4]
        assert rows.dtype.names == (
            "timestamp",
            "time_roundtrip",
            "mode",
            "waveform",
            "repeat_count",
            "drive_voltage",
            "drive_value",
            "maximum_voltage",
            "od_clamp",
            "motor_type",
            "loop_mode",
            "resonance_frequency_hz",
        )
        assert [float(item) for item in rows["drive_voltage"]] == pytest.approx(
            [0.0, 2.0, 2.0, 0.0]
        )
        assert all(isnan(float(item)) for item in rows["resonance_frequency_hz"])
    finally:
        source.close()


def test_source_rejects_non_finite_acquisition(bus: FakeBus) -> None:
    finite = DRV2605Source(
        name="drv2605",
        i2c=bus,
        ftdi_latency_ms=None,
        acquisition_type=AcquisitionType.FINITE,
    )
    assert isinstance(finite.device, DRV2605)
    assert finite.device.acquisition_type is AcquisitionType.FINITE
    for mode in (AcquisitionType.CONTINUOUS, AcquisitionType.NONE):
        with pytest.raises(ValueError, match="finite"):
            DRV2605Source(
                name="drv2605",
                i2c=bus,
                ftdi_latency_ms=None,
                acquisition_type=mode,
            )


def test_source_drains_a_late_last_edge(bus: FakeBus) -> None:
    source = DRV2605Source(name="drv2605", i2c=bus, ftdi_latency_ms=None)
    source.open()
    device = source.device
    assert isinstance(device, DRV2605)
    order: list[str] = []
    start_capture = device.start_capture
    start_stimuli = device.start_stimuli
    original = device.read_sample

    def armed_capture() -> None:
        order.append("capture")
        start_capture()

    def armed_stimuli(stimuli: Sequence[BaseStimulus], *, wait: bool = False) -> None:
        order.append("stimulus")
        start_stimuli(stimuli, wait=wait)

    def read_sample(timeout: float | None = None) -> Any:
        if device.stimulus_running:
            return None
        return original(timeout)

    object.__setattr__(device, "start_capture", armed_capture)
    object.__setattr__(device, "start_stimuli", armed_stimuli)
    object.__setattr__(device, "read_sample", read_sample)
    try:
        source._on_stimuli([DRV2605Stimulus(drive_voltage=2.0, duration=50)])
        rows = source._buffer[:4]
        assert order == ["capture", "stimulus"]
        assert source._buffer_idx == 4
        assert [float(item) for item in rows["drive_voltage"]] == pytest.approx(
            [0.0, 2.0, 2.0, 0.0]
        )
        assert not device.is_capturing
    finally:
        object.__setattr__(device, "start_capture", start_capture)
        object.__setattr__(device, "start_stimuli", start_stimuli)
        object.__setattr__(device, "read_sample", original)
        source.close()


def test_source_keeps_the_last_edge_in_a_small_buffer(bus: FakeBus) -> None:
    source = DRV2605Source(
        name="drv2605",
        i2c=bus,
        ftdi_latency_ms=None,
        buffer_size=1,
    )
    source.open()
    try:
        device = source.device
        assert isinstance(device, DRV2605)
        source._on_stimuli([DRV2605Stimulus(drive_voltage=2.0, duration=50)])
        assert source._buffer_idx == 4
        assert float(source._buffer[0]["drive_voltage"]) == pytest.approx(0.0)
        assert int(source._buffer[0]["drive_value"]) == 0
        assert not device.is_capturing
    finally:
        source.close()


def test_legacy_import_paths() -> None:
    assert poulet_py.io.DRV2605Source is poulet_py.io.sources.DRV2605Source
    assert poulet_py.stimulus.DRV2605Stimulus is DRV2605Stimulus
    assert not hasattr(poulet_py, "DRV2605Source")
    assert not hasattr(poulet_py.hardware, "DRV2605")


def _rows(device: DRV2605) -> list[Any]:
    rows: list[Any] = []
    while True:
        sample = device.read_sample()
        if sample is None:
            return rows
        rows.append(sample)
