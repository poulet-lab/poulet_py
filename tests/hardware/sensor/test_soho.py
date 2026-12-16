"""Soho against a local server that replays Ponemah frames."""

import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import Any, cast

import pytest
from numpy import ndarray
from pydantic import ValidationError

from poulet_py.hardware.common import AcquisitionType
from poulet_py.hardware.sensor import soho as soho_mod
from poulet_py.hardware.sensor.soho import (
    HOST,
    PORT,
    Soho,
    SohoSample,
    open_ponemah,
)
from poulet_py.hardware.sensor.soho import test_ponemah_connection as probe_ponemah
from tests.hardware.sensor.fake_ponemah import FakePonemah, encode_frame

_META_TEMP = "1;7;x;SUBJ;4;BodyTemp;analysis;ElapsedTime,RealTime,Event,Temperature"
_DATA_TEMP = "2;0;7;10.5,12:00:01,,36.5"
_META_HR = "1;8;x;SUBJ;5;HeartRate;analysis;ElapsedTime,RealTime,Event,BPM"
_DATA_HR = "2;0;8;10.5,12:00:01,,420"


@pytest.fixture
def ponemah() -> Iterator[FakePonemah]:
    server = FakePonemah()
    try:
        yield server
    finally:
        server.close()


def _wait_for_sample(device: Soho, timeout: float = 3.0) -> ndarray[Any, Any] | None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        sample = device.read_sample(timeout=0.1)
        if sample is not None:
            return sample
        sleep(0.02)
    return None


def _until(ready: Callable[[], bool], timeout: float = 6.0) -> bool:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if ready():
            return True
        sleep(0.02)
    return False


def _as_sample(sample: ndarray[Any, Any]) -> SohoSample:
    payload: Any = sample["data"]
    if not isinstance(payload, dict):
        payload = payload.item()
    assert isinstance(payload, dict)
    return cast("SohoSample", payload)


def test_defaults() -> None:
    device = Soho()
    assert device.host == HOST
    assert device.port == PORT
    assert device.acquisition_type == AcquisitionType.CONTINUOUS
    assert device.timeout == 1.0
    assert not device.is_open


def test_positional_constructor_is_host_then_port(ponemah: FakePonemah) -> None:
    device = Soho("127.0.0.1", ponemah.port)
    assert device.host == "127.0.0.1"
    assert device.port == ponemah.port
    assert not device.is_open


def test_port_must_be_in_range() -> None:
    with pytest.raises(ValidationError):
        Soho(port=0)


def test_long_frame_uses_big_endian_length(ponemah: FakePonemah) -> None:
    temperature = "9" * 300
    payload = f"2;0;7;5,12:00:00,mark,{temperature}"
    encoded = encode_frame(payload)
    assert encoded[0] != 0
    assert int.from_bytes(encoded[:2], "big") == len(encoded) - 2

    ponemah.add(_META_TEMP)
    ponemah.add(payload)
    with Soho("127.0.0.1", ponemah.port) as device:
        sample = _wait_for_sample(device)
    assert sample is not None
    assert int(sample["timestamp"]) > 0
    parsed = _as_sample(sample)
    assert parsed["parameters"]["Temperature"] == temperature
    assert parsed["event"] == "mark"


def test_continuous_read_merges_channels_and_saves(ponemah: FakePonemah, tmp_path: Path) -> None:
    ponemah.add(_META_TEMP)
    ponemah.add(_DATA_TEMP)
    ponemah.add(_META_HR)
    ponemah.add(_DATA_HR)
    device = Soho("127.0.0.1", ponemah.port, buffer_size=8)
    device.set_output_file(str(tmp_path), "mouse", "ponemah_output.csv")
    device.set_experiment_start_time(0.0)
    with device:
        sample = _wait_for_sample(device)
        assert sample is not None
        assert _as_sample(sample)["channel_label"] in {"BodyTemp", "HeartRate"}
    frame = device.data
    assert frame is not None
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row[("meta", "ElapsedTime")] == "10.5"
    assert row[("meta", "subject_id")] == "SUBJ"
    assert row[("BodyTemp", "Temperature")] == "36.5"
    assert row[("HeartRate", "BPM")] == "420"
    assert ("meta", "experiment_timestamp") in frame.columns
    assert not device.is_open

    device.save()
    csv_path = tmp_path / "mouse_ponemah_output.csv"
    text = csv_path.read_text(encoding="utf-8")
    assert "Temperature" in text
    assert "36.5" in text


def test_unknown_channel_and_short_frames_are_skipped(ponemah: FakePonemah) -> None:
    calls = {"n": 0}

    def _callback() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("callback failed")

    ponemah.add("1;only;three")
    ponemah.add("2;short")
    ponemah.add("2;0;missing;1,2,3,4")
    ponemah.add(_META_TEMP)
    ponemah.add(_DATA_TEMP)
    ponemah.add("2;0;7;11,12:00:02,note,37.0")
    device = Soho("127.0.0.1", ponemah.port)
    device.set_on_data_callback(_callback)
    with device:
        sample = _wait_for_sample(device)
        assert sample is not None
    assert calls["n"] == 2
    frame = device.data
    assert frame is not None
    assert len(frame) == 2


def test_finite_waits_for_start_capture(ponemah: FakePonemah) -> None:
    device = Soho(
        "127.0.0.1",
        ponemah.port,
        acquisition_type=AcquisitionType.FINITE,
    )
    device.open()
    try:
        assert device.is_open
        assert not device.is_capturing
        ponemah.add(_META_TEMP)
        sleep(0.3)
        assert device.read_sample(timeout=0.2) is None
        device.start_capture()
        assert device.is_capturing
        ponemah.add("2;0;7;12,12:00:03,go,35.0")
        sample = _wait_for_sample(device)
        assert sample is not None
        assert _as_sample(sample)["parameters"]["Temperature"] == "35.0"
    finally:
        device.close()
    frame = device.data
    assert frame is not None
    assert len(frame) == 1
    assert frame.iloc[0][("BodyTemp", "Temperature")] == "35.0"


def test_start_external_keyboard_then_stop(
    ponemah: FakePonemah, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(soho_mod, "_wait_for_space", lambda _prompt: None)
    ponemah.add(_META_TEMP)
    ponemah.add(_DATA_TEMP)
    device = Soho("127.0.0.1", ponemah.port)
    device.start(keyboard_handler="external")
    try:
        assert device._active
        assert not device._stop
        sample = _wait_for_sample(device)
        assert sample is not None
        with pytest.raises(RuntimeError):
            device.start(keyboard_handler="external")
    finally:
        device.stop()
        device.wait_for_completion()
    assert not device._active
    assert device._stop
    assert not device.is_open
    assert device.data is not None
    assert len(device.data) == 1


def test_pause_sets_stop_and_can_resume(
    ponemah: FakePonemah, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []

    async def _space(_prompt: str) -> None:
        seen.append(device._stop)

    async def _yes(_text: str, *, default: bool = True) -> bool:
        ponemah.clear()
        ponemah.add(_META_TEMP)
        ponemah.add("2;0;7;20,12:00:09,back,34.0")
        return default

    monkeypatch.setattr(soho_mod, "_wait_for_space_async", _space)
    monkeypatch.setattr(soho_mod, "_ptk_yes_no_async", _yes)
    monkeypatch.setattr(soho_mod, "test_ponemah_connection", lambda _host, _port: True)

    ponemah.add(_META_TEMP)
    ponemah.add(_DATA_TEMP)
    device = Soho("127.0.0.1", ponemah.port)
    device.open()
    try:
        assert _wait_for_sample(device) is not None
        device.pause_and_test_connection()
        assert device._active
        assert not device._stop
        assert device.is_open
        resumed = _wait_for_sample(device)
        assert resumed is not None
        assert _as_sample(resumed)["parameters"]["Temperature"] == "34.0"
    finally:
        device.close()
    assert seen
    assert seen[0] is True
    frame = device.data
    assert frame is not None
    assert set(frame[("BodyTemp", "Temperature")]) == {"36.5", "34.0"}


def test_save_without_output_file_keeps_running(tmp_path: Path) -> None:
    device = Soho()
    device.set_error_log_path(str(tmp_path), "ponemah_error.log")
    device.save()
    log_path = tmp_path / "ponemah_error.log"
    assert "Output file not set." in log_path.read_text(encoding="utf-8")


def test_connect_failure_is_logged(tmp_path: Path) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    port = int(listener.getsockname()[1])
    listener.close()
    device = Soho("127.0.0.1", port)
    device.set_error_log_path(str(tmp_path), "ponemah_error.log")
    with pytest.raises(RuntimeError):
        device.open()
    assert not device.is_open
    text = (tmp_path / "ponemah_error.log").read_text(encoding="utf-8")
    assert text.strip() != ""


def test_handshake_accepts_zero_marker() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])

    def _serve() -> None:
        conn, _ = listener.accept()
        with conn:
            conn.sendall(b"\x00;;0\xff")
        listener.close()

    Thread(target=_serve, daemon=True).start()
    assert probe_ponemah("127.0.0.1", port) is True


def test_open_ponemah_missing_executable(tmp_path: Path) -> None:
    missing = tmp_path / "missing-ponemah.exe"
    assert open_ponemah(str(missing), run_as_admin=False) is False


def test_context_manager_closes_after_connection_error() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    port = int(listener.getsockname()[1])
    listener.close()
    device = Soho("127.0.0.1", port)
    with pytest.raises(RuntimeError):
        with device:
            pass
    assert not device.is_open


def test_refused_start_ends_session_and_keeps_rows(
    ponemah: FakePonemah, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused start keeps accepted rows and leaves the device closed."""
    monkeypatch.setattr(soho_mod, "_wait_for_space", lambda _prompt: None)
    ponemah.add(_META_TEMP)
    ponemah.add(_DATA_TEMP)
    device = Soho("127.0.0.1", ponemah.port)
    device.start(keyboard_handler="external")
    try:
        assert _wait_for_sample(device) is not None
        device.stop()
        closed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        closed.bind(("127.0.0.1", 0))
        refused_port = int(closed.getsockname()[1])
        closed.close()
        device.port = refused_port
        device.start(keyboard_handler="external")
        assert not device._active
        assert device._stop
        assert not device.is_open
        assert not device.is_capturing
        frame = device.data
        assert frame is not None
        assert len(frame) == 1
        assert frame.iloc[0][("BodyTemp", "Temperature")] == "36.5"
    finally:
        device.close()


def test_peer_disconnect_ends_session_and_keeps_rows(
    ponemah: FakePonemah, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped peer ends the session, keeps the row, and can record again."""
    monkeypatch.setattr(soho_mod, "_wait_for_space", lambda _prompt: None)
    ponemah.add(_META_TEMP)
    ponemah.add(_DATA_TEMP)
    device = Soho("127.0.0.1", ponemah.port)
    device.start(keyboard_handler="external")
    try:
        assert _wait_for_sample(device) is not None
        assert device._active
        assert not device._stop
        ponemah.drop_clients()

        def _session_ended() -> bool:
            return (
                not device._active
                and device._stop
                and not device.is_open
                and not device.is_capturing
                and not device._reader_is_alive()
            )

        assert _until(_session_ended)
        frame = device.data
        assert frame is not None
        assert len(frame) == 1
        assert frame.iloc[0][("BodyTemp", "Temperature")] == "36.5"
        device.close()
        ponemah.clear()
        ponemah.add(_META_TEMP)
        ponemah.add("2;0;7;20.0,12:00:02,,34.0")
        device.start(keyboard_handler="external")
        assert device._active
        assert not device._stop
        assert device.is_open
        assert device.is_capturing
        sample = _wait_for_sample(device)
        assert sample is not None
        assert _as_sample(sample)["parameters"]["Temperature"] == "34.0"
        device.stop()
        resumed = device.data
        assert resumed is not None
        assert len(resumed) == 2
    finally:
        device.close()
