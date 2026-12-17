from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import serial
from numpy import zeros

from poulet_py.hardware import AcquisitionType, BaseHardware, BaseStimulator
from poulet_py.hardware.stimulator.julabo import JulaboChiller, JulaboCommand
from poulet_py.stimulus import EmptyStimulus, JulaboStimulus

_RESPONSES = {
    b"IN_PV_00\r\n": b"21.50",
    b"IN_SP_00\r\n": b"25.0",
    b"VERSION\r\n": b"JULABO",
    b"STATUS\r\n": b"OK",
    b"IN_MODE_05\r\n": b"1",
}


class _FakeReader:
    """Stand-in for ``serial.threaded.ReaderThread``."""

    def __init__(self, protocol: Any) -> None:
        self.protocol = protocol
        self.written: list[bytes] = []
        self.responses = dict(_RESPONSES)
        self.held: dict[bytes, bytes] = {}
        self.name = ""

    def start(self) -> None:
        pass

    def connect(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        self.written.append(data)
        held = self.held.get(data)
        if held is not None:
            return len(data)
        response = self.responses.get(data)
        if response is not None:
            self.protocol.data_received(response + b"\r\n")
        return len(data)

    def release(self, data: bytes) -> None:
        """Deliver a reply that ``write`` withheld."""
        response = self.held.pop(data)
        self.protocol.data_received(response + b"\r\n")


class _Rig:
    def __init__(self, serial_mock: MagicMock, sleep_mock: MagicMock) -> None:
        self.serial = serial_mock
        self.sleep = sleep_mock
        self.readers: list[_FakeReader] = []


@pytest.fixture
def rig() -> Iterator[_Rig]:
    """Patch ``serial.Serial`` and the Julabo reader thread."""
    holder = _Rig(MagicMock(), MagicMock())

    def _reader_factory(_serial: object, protocol_factory: Callable[[], Any]) -> _FakeReader:
        reader = _FakeReader(protocol_factory())
        holder.readers.append(reader)
        return reader

    with (
        patch("serial.Serial") as serial_mock,
        patch(
            "poulet_py.hardware.stimulator.julabo.chiller.ReaderThread",
            side_effect=_reader_factory,
        ),
        patch("poulet_py.hardware.stimulator.julabo.chiller.sleep") as sleep_mock,
    ):
        serial_mock.return_value.is_open = True
        holder.serial = serial_mock
        holder.sleep = sleep_mock
        yield holder


@pytest.fixture
def chiller(rig: _Rig) -> JulaboChiller:
    """Closed chiller bound to a fake port."""
    del rig
    return JulaboChiller(port="COM3", timeout=0.2)


@pytest.fixture
def opened(chiller: JulaboChiller) -> Iterator[JulaboChiller]:
    chiller.open()
    try:
        yield chiller
    finally:
        chiller.close()


def test_public_types() -> None:
    assert issubclass(JulaboChiller, BaseHardware)
    assert issubclass(JulaboChiller, BaseStimulator)
    assert JulaboCommand.READ_TEMPERATURE.value == "IN_PV_00"
    assert JulaboCommand.CIRCULATOR.value == "OUT_MODE_05"


def test_explicit_port_and_linux_device() -> None:
    assert JulaboChiller(port="COM3").port == "COM3"
    assert JulaboChiller(port="/dev/ttyACM0").port == "/dev/ttyACM0"
    device = JulaboChiller("COM6", 19200, 0.4)
    assert device.port == "COM6"
    assert device.baudrate == 19200
    assert device.timeout == pytest.approx(0.4)


def test_port_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHILLER_PORT", "COM8")
    with patch("poulet_py.hardware.stimulator.julabo.chiller.find_dotenv", return_value=""):
        assert JulaboChiller().port == "COM8"
        assert JulaboChiller(port=None).port == "COM8"


def test_port_loaded_from_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHILLER_PORT", raising=False)

    def _load(_path: str) -> bool:
        monkeypatch.setenv("CHILLER_PORT", "COM9")
        return True

    with (
        patch(
            "poulet_py.hardware.stimulator.julabo.chiller.find_dotenv",
            return_value="ignored.env",
        ),
        patch("poulet_py.hardware.stimulator.julabo.chiller.load_dotenv", side_effect=_load),
    ):
        assert JulaboChiller().port == "COM9"


def test_missing_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHILLER_PORT", raising=False)
    with (
        patch("poulet_py.hardware.stimulator.julabo.chiller.find_dotenv", return_value=""),
        pytest.raises(ValueError, match="No serial port specified"),
    ):
        JulaboChiller()


def test_open_uses_9600_8n1(rig: _Rig) -> None:
    device = JulaboChiller(port="COM4")
    device.open()
    try:
        rig.serial.assert_called_once_with(
            port="COM4",
            baudrate=9600,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1.0,
        )
        assert rig.readers[-1].name == "Julabo Reader Thread"
        assert device.is_open
        assert device.ser is rig.serial.return_value
    finally:
        device.close()
    rig.serial.return_value.close.assert_called_once()
    assert not device.is_open


def test_commands_require_open(chiller: JulaboChiller) -> None:
    with pytest.raises(RuntimeError, match="not open"):
        chiller.get_temperature()


def test_serial_open_failure(rig: _Rig) -> None:
    rig.serial.side_effect = OSError("no port")
    device = JulaboChiller(port="COM3")
    with pytest.raises(RuntimeError, match="Failed to open"):
        device.open()
    assert not device.is_open


def test_context_manager_and_close_port(rig: _Rig) -> None:
    with JulaboChiller(port="COM3") as device:
        assert device.is_open
        device.close_port()
        assert not device.is_open
    rig.serial.return_value.close.assert_called_once()


def test_query_commands(opened: JulaboChiller, rig: _Rig) -> None:
    assert opened.check_version() == "JULABO"
    assert opened.check_status() == "OK"
    assert opened.check_started() == "1"
    assert opened.get_target_temperature() == "25.0"
    assert opened.get_temperature() == "21.50"
    assert opened.latest_temperature == "21.50"
    reader = rig.readers[-1]
    assert b"VERSION\r\n" in reader.written
    assert b"STATUS\r\n" in reader.written
    assert b"IN_MODE_05\r\n" in reader.written
    assert b"IN_SP_00\r\n" in reader.written
    assert b"IN_PV_00\r\n" in reader.written


def test_setpoint_start_and_stop(opened: JulaboChiller, rig: _Rig) -> None:
    opened.set_temperature(19.26)
    opened.start()
    opened.stop()
    written = rig.readers[-1].written
    assert b"OUT_SP_00 19.3\r\n" in written
    assert b"OUT_MODE_05 1\r\n" in written
    assert b"OUT_MODE_05 0\r\n" in written


def test_guard_sleep(opened: JulaboChiller, rig: _Rig) -> None:
    rig.sleep.reset_mock()
    opened.set_temperature(25)
    assert rig.sleep.call_args_list == [call(0.1)]
    rig.sleep.reset_mock()
    opened.get_temperature()
    assert rig.sleep.call_count == 2
    assert all(item.args == (0.1,) for item in rig.sleep.call_args_list)


def test_relative_timestamp(opened: JulaboChiller) -> None:
    opened.set_timer(1000.0)
    with patch("poulet_py.hardware.stimulator.julabo.chiller.time", return_value=1000.25):
        opened.get_temperature()
    assert opened.latest_timestamp == pytest.approx(0.25)
    assert opened.start_time == pytest.approx(1000.0)


def test_delayed_reply_does_not_answer_the_next_query(
    opened: JulaboChiller, rig: _Rig
) -> None:
    reader = rig.readers[-1]
    reader.responses.pop(b"IN_PV_00\r\n")
    reader.held[b"IN_PV_00\r\n"] = b"21.4"
    opened.timeout = 0.05
    assert opened.get_temperature() is None
    reader.release(b"IN_PV_00\r\n")
    assert opened.check_status() == "OK"


def test_read_without_a_waiting_line(opened: JulaboChiller, rig: _Rig) -> None:
    rig.readers[-1].responses.clear()
    assert opened.read() is None


def test_finite_read_requires_capture(opened: JulaboChiller, rig: _Rig) -> None:
    assert opened.read_sample() is None
    assert b"IN_PV_00\r\n" not in rig.readers[-1].written
    buffer = zeros(2, dtype=[("timestamp", "uint64"), ("data", "float64")])
    with pytest.raises(RuntimeError, match="not capturing"):
        opened.read_many_sample(buffer, n=1)


def test_finite_capture_stops_across_reopen(opened: JulaboChiller, rig: _Rig) -> None:
    opened.start_capture()
    assert opened.is_capturing
    opened.close()
    assert not opened.is_open
    assert not opened.is_capturing
    opened.open()
    try:
        assert opened.is_open
        assert not opened.is_capturing
        assert rig.readers[-1].written == []
        assert opened.read_sample() is None
    finally:
        opened.close()


def test_finite_capture_sample(opened: JulaboChiller) -> None:
    opened.start_capture()
    sample = opened.read_sample()
    assert sample is not None
    assert float(sample["data"]) == pytest.approx(21.5)
    assert int(sample["timestamp"]) > 0
    buffer = zeros(2, dtype=[("timestamp", "uint64"), ("data", "float64")])
    count = opened.read_many_sample(buffer, n=1)
    assert count == 1
    assert float(buffer[0]["data"]) == pytest.approx(21.5)


def test_unparsed_temperature_is_dropped(opened: JulaboChiller, rig: _Rig) -> None:
    rig.readers[-1].responses[b"IN_PV_00\r\n"] = b"not-a-number"
    opened.start_capture()
    assert opened.read_sample() is None


def test_capture_times_out(opened: JulaboChiller, rig: _Rig) -> None:
    opened.timeout = 0.05
    rig.readers[-1].responses.pop(b"IN_PV_00\r\n")
    opened.start_capture()
    assert opened.read_sample() is None


def test_continuous_acquisition(rig: _Rig) -> None:
    device = JulaboChiller(
        port="COM3",
        acquisition_type=AcquisitionType.CONTINUOUS,
        timeout=0.2,
    )
    device.open()
    try:
        sample = device.read_sample(timeout=1)
        assert sample is not None
        assert float(sample["data"]) == pytest.approx(21.5)
    finally:
        device.close()
    assert rig.serial.return_value.close.called


def test_stimulus_sets_setpoint_without_stopping(opened: JulaboChiller, rig: _Rig) -> None:
    stimulus = JulaboStimulus(target=25, duration=30)
    assert stimulus.build() == "OUT_SP_00 25.0"
    opened.start_stimulus(stimulus, wait=True)
    written = rig.readers[-1].written
    assert written.count(b"OUT_SP_00 25.0\r\n") == 1
    assert b"OUT_MODE_05 0\r\n" not in written
    assert b"OUT_MODE_05 1\r\n" not in written


def test_other_stimulus_is_ignored(opened: JulaboChiller, rig: _Rig) -> None:
    opened.start_stimulus(EmptyStimulus(duration=20), wait=True)
    assert rig.readers[-1].written == []


def test_csv_log(tmp_path: Path, opened: JulaboChiller) -> None:
    opened.set_error_log_path(str(tmp_path), "err.log")
    assert opened.error_log_file == str(tmp_path / "err.log")
    opened.set_output_file(str(tmp_path), "run1")
    path = tmp_path / "julabo_chiller-run1.csv"
    opened.set_timer(1000.0)
    with patch("poulet_py.hardware.stimulator.julabo.chiller.time", return_value=1000.25):
        opened.get_temperature()
    opened.save_temperature(opened.latest_timestamp, opened.latest_temperature)
    opened.set_output_file(str(tmp_path), "run1")
    assert path.read_text(encoding="utf-8").splitlines() == [
        "timestamp,temperature",
        "0.25,21.50",
    ]


def test_save_without_output_file_logs(chiller: JulaboChiller) -> None:
    chiller.save_temperature(0.0, "21.50")
