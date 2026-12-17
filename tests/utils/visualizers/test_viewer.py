"""Viewer frame shapes, scaling, and the queue, without a live window."""

from multiprocessing import get_context
from multiprocessing.queues import Queue as MpQueue
from queue import Empty
from time import monotonic, sleep
from typing import Literal, cast

import numpy as np
import pytest

from poulet_py.utils.visualizers.viewer import Viewer, _Clip, _dtype_range, _to_texture


def _viewer(
    *,
    queue_size: int = 32,
    max_pixels: int = 2_500_000,
    value_range: tuple[float, float] | Literal["auto"] | None = None,
) -> Viewer:
    return Viewer(
        size=(320, 240),
        theme="dark",
        queue_size=queue_size,
        max_pixels=max_pixels,
        value_range=value_range,
    )


def test_add_data_before_open_returns_false() -> None:
    viewer = _viewer()
    assert viewer.title == "Viewer"
    assert viewer.add_data({}) is False
    with pytest.raises(ValueError, match="unsupported dtype"):
        viewer.add_data({"cam": np.zeros((4, 4), dtype=object)})


def test_value_range_must_increase() -> None:
    with pytest.raises(ValueError, match="lo < hi"):
        _viewer(value_range=(1.0, 1.0))
    assert _viewer(value_range=(0.0, 2.0)).value_range == (0.0, 2.0)
    assert _viewer(value_range="auto").value_range == "auto"
    assert _viewer(value_range=None).value_range is None


def test_dtype_range() -> None:
    assert _dtype_range(np.dtype("uint8")) == (0.0, 255.0)
    assert _dtype_range(np.dtype("float64")) == (0.0, 1.0)
    assert _dtype_range(np.dtype("bool")) == (0.0, 1.0)


def test_to_texture_scales_and_turns_nan_black() -> None:
    frame = np.array([[[0.0], [2.0]]], dtype=np.float32)
    rgb = np.zeros((1, 2, 3), dtype=np.float32)
    _to_texture(frame, rgb, 0.0, 4.0)
    assert rgb[0, 0, 0] == 0.0
    assert rgb[0, 1, 0] == pytest.approx(0.5)
    assert rgb[0, 1, 2] == pytest.approx(0.5)

    missing = np.array([[[np.nan]]], dtype=np.float32)
    rgb = np.ones((1, 1, 3), dtype=np.float32)
    _to_texture(missing, rgb, 0.0, 1.0)
    assert rgb[0, 0, 0] == 0.0


def test_normalize_four_shapes_and_channel_axis() -> None:
    viewer = _viewer(max_pixels=1_000_000)
    gray = viewer._normalize("cam", np.zeros((5, 6), dtype=np.float32))
    assert gray is not None
    assert gray.frames.shape == (1, 5, 6, 1)

    color = viewer._normalize("cam", np.zeros((5, 6, 3), dtype=np.uint8))
    assert color is not None
    assert color.frames.shape == (1, 5, 6, 3)

    single = viewer._normalize("cam", np.zeros((5, 6, 1), dtype=np.uint8))
    assert single is not None
    assert single.frames.shape == (1, 5, 6, 1)

    rgba = viewer._normalize("cam", np.zeros((5, 6, 4), dtype=np.uint8))
    assert rgba is not None
    assert rgba.frames.shape == (1, 5, 6, 4)

    stack = viewer._normalize("cam", np.zeros((4, 5, 8), dtype=np.uint8))
    assert stack is not None
    assert stack.frames.shape == (4, 5, 8, 1)

    video = viewer._normalize("cam", np.zeros((2, 5, 6, 3), dtype=np.uint8))
    assert video is not None
    assert video.frames.shape == (2, 5, 6, 3)


def test_normalize_rejects_channels_and_dtype() -> None:
    viewer = _viewer()
    with pytest.raises(ValueError, match="channel"):
        viewer._normalize("cam", np.zeros((2, 4, 4, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="dtype"):
        viewer._normalize("cam", np.zeros((4, 4), dtype=object))
    with pytest.raises(ValueError, match="expected"):
        viewer._normalize("cam", np.zeros((4,), dtype=np.float32))


def test_normalize_empty_and_stride() -> None:
    viewer = _viewer(max_pixels=100)
    assert viewer._normalize("cam", np.zeros((0, 4), dtype=np.float32)) is None
    assert viewer._normalize("cam", np.zeros((4, 0), dtype=np.float32)) is None
    assert viewer._normalize("cam", np.zeros((0, 4, 4, 1), dtype=np.float32)) is None
    clip = viewer._normalize("cam", np.zeros((100, 100), dtype=np.float32))
    assert clip is not None
    assert clip.step == 10
    assert clip.frames.shape == (1, 10, 10, 1)


def test_queue_drops_the_oldest_packet() -> None:
    viewer = _viewer(queue_size=1)
    viewer._is_open = True
    viewer._queue = get_context("spawn").Queue(maxsize=1)
    viewer._stop = get_context("spawn").Event()
    first = np.full((4, 4), 1.0, dtype=np.float32)
    second = np.full((4, 4), 2.0, dtype=np.float32)
    third = np.full((4, 4), 3.0, dtype=np.float32)
    assert viewer.add_data({"cam": first}) is True
    assert viewer.add_data({"cam": second}) is True
    assert viewer.add_data({"cam": third}) is True
    assert viewer.is_open is True
    assert viewer._dropped >= 1
    queue = viewer._queue
    assert queue is not None
    deadline = monotonic() + 2.0
    while True:
        try:
            kept = queue.get_nowait()[1]
            break
        except Empty:
            if monotonic() >= deadline:
                raise
            sleep(0.01)
    assert kept["cam"].frames[0, 0, 0, 0] == 3.0


class _ThenEmpty:
    """One queued item, then ``queue.Empty`` on every later read."""

    def __init__(self, item: tuple[int, dict[str, object]]) -> None:
        self._item: tuple[int, dict[str, object]] | None = item

    def get_nowait(self) -> tuple[int, dict[str, object]]:
        item = self._item
        if item is None:
            raise Empty
        self._item = None
        return item


def test_drain_treats_empty_as_no_more_data() -> None:
    viewer = _viewer()
    clip = viewer._normalize("cam", np.full((4, 4), 3.0, dtype=np.float32))
    assert clip is not None
    viewer._queue = cast(
        "MpQueue[tuple[int, dict[str, _Clip]]]",
        _ThenEmpty((0, {"cam": clip})),
    )
    drained = viewer._drain_queue()
    assert drained["cam"][0].frames[0, 0, 0, 0] == 3.0
    assert viewer._drain_queue() == {}
