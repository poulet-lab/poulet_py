"""Oscilloscope packets, bins, and the queue, without a live window."""

from multiprocessing import get_context
from os import environ
from platform import system
from queue import Empty
from time import monotonic, sleep
from typing import Any

import numpy as np
import pytest
from dearpygui import dearpygui as dpg

from poulet_py.utils.visualizers.oscilloscope import Oscilloscope, SeriesPanel, Trace, _normalize


def _display_available() -> bool:
    if system() == "Windows":
        return True
    return bool(environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))


needs_display = pytest.mark.skipif(
    not _display_available(),
    reason="No display available for a Dear PyGui window",
)


def _scope(
    *,
    queue_size: int = 1000,
    split_traces: bool = True,
) -> Oscilloscope:
    return Oscilloscope(
        size=(320, 240),
        theme="dark",
        queue_size=queue_size,
        split_traces=split_traces,
    )


def _queued_packet(queue: Any) -> Any:
    """Read one packet once the queue's feeder thread has published it."""
    deadline = monotonic() + 2.0
    while True:
        try:
            packet = queue.get_nowait()[1]
        except Empty:
            if monotonic() >= deadline:
                raise
            sleep(0.01)
            continue
        return packet


def test_add_data_before_open_raises() -> None:
    with pytest.raises(RuntimeError, match="opened"):
        _scope().add_data({})


def test_queue_drops_the_oldest_packet() -> None:
    scope = _scope(queue_size=1)
    scope._started = True
    scope._queue = get_context("spawn").Queue(maxsize=1)
    scope._stop = get_context("spawn").Event()
    assert scope.add_data({"a": np.array([[0.0, 1.0]])}) is True
    assert scope.add_data({"a": np.array([[1.0, 2.0]])}) is True
    assert scope._dropped == 1
    queue = scope._queue
    assert queue is not None
    kept = _queued_packet(queue)["a"]
    assert kept[0, 0] == 1.0


def test_normalize_structured_and_plain() -> None:
    structured = np.array(
        [(0.0, 1.0, 2.0), (1.0, 3.0, 4.0)],
        dtype=[("t", "f8"), ("alpha", "f4"), ("beta", "f4")],
    )
    out = _normalize("eeg", structured)
    assert out is not None
    assert out.dtype.names == ("ts", "alpha", "beta")
    assert out["alpha"].tolist() == [1.0, 3.0]

    plain = np.array([[0.0, 5.0, 6.0], [1.0, 7.0, 8.0]])
    out = _normalize("eeg", plain)
    assert out is not None
    assert out.dtype.names == ("ts", "1", "2")
    assert out["2"].tolist() == [6.0, 8.0]


def test_normalize_gaps_and_unsorted_x() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [np.nan, 5.0],
            [1.0, np.inf],
            [2.0, 4.0],
        ]
    )
    out = _normalize("a", data)
    assert out is not None
    assert out["ts"].tolist() == [0.0, 1.0, 2.0]
    assert out["1"][0] == 1.0
    assert np.isnan(out["1"][1])
    assert out["1"][2] == 4.0

    unsorted = np.array([[2.0, 20.0], [0.0, 0.0], [1.0, 10.0]])
    out = _normalize("a", unsorted)
    assert out is not None
    assert out["ts"].tolist() == [0.0, 1.0, 2.0]
    assert out["1"].tolist() == [0.0, 10.0, 20.0]


def test_normalize_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="1 \\+ m"):
        _normalize("a", np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="1 \\+ m"):
        _normalize("a", np.zeros((4, 1)))
    with pytest.raises(ValueError, match="structured"):
        _normalize("a", np.array([(1.0,)], dtype=[("t", "f8")]))
    with pytest.raises(ValueError, match="ts"):
        _normalize("a", np.array([(1.0, 2.0)], dtype=[("x", "f8"), ("ts", "f4")]))
    assert _normalize("a", np.zeros((0, 2))) is None


def test_panel_names_follow_split_traces() -> None:
    split = _scope(split_traces=True)
    assert split._panel_names("eeg", ("a", "b")) == [
        ("eeg[a]", ["a"]),
        ("eeg[b]", ["b"]),
    ]
    assert split._panel_names("eeg", ("a",)) == [("eeg", ["a"])]
    joined = _scope(split_traces=False)
    assert joined._panel_names("eeg", ("a", "b")) == [("eeg", ["a", "b"])]


def test_trace_bins_minmax_wrap_and_nan_gap() -> None:
    trace = Trace(duration=10.0, n_bins=10)
    trace.add(np.array([0.1, 0.4]), np.array([1.0, 4.0], dtype=np.float32))
    _px, py = trace.xy()
    assert py.tolist() == [1.0, 4.0]

    wrapped = Trace(duration=8.0, n_bins=8)
    wrapped.add(np.array([0.1]), np.array([1.0], dtype=np.float32))
    wrapped.add(np.array([8.1]), np.array([9.0], dtype=np.float32))
    _px, py = wrapped.xy()
    assert py.tolist() == [9.0, 9.0]

    gap = Trace(duration=8.0, n_bins=8)
    gap.add(np.array([3.1]), np.array([1.0], dtype=np.float32))
    gap.add(np.array([10.1]), np.array([5.0], dtype=np.float32))
    _px, py = gap.xy()
    assert np.isnan(py).any()
    assert py[0] == 5.0
    assert py[-1] == 1.0

    missing = Trace(duration=10.0, n_bins=10)
    missing.add(np.array([0.1, 0.2]), np.array([np.nan, 3.0], dtype=np.float32))
    _px, py = missing.xy()
    assert py.tolist() == [3.0, 3.0]


@needs_display
def test_duration_and_x_label_reach_the_panel() -> None:
    scope = Oscilloscope(
        duration=12.5,
        x_label="Latency (s)",
        size=(320, 240),
        theme="dark",
    )
    dpg.create_context()
    try:
        scope._build_ui()
        assert scope._add_panel("eeg") is True
        panel = scope._panels["eeg"]
        assert isinstance(panel, SeriesPanel)
        assert panel.duration == 12.5
        assert panel.x_label == "Latency (s)"
    finally:
        dpg.destroy_context()
