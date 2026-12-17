"""Lifecycle of the shared visualizer process."""

from os import environ
from platform import system
from time import monotonic, sleep

import numpy as np
import pytest

from poulet_py.utils.visualizers.oscilloscope import Oscilloscope
from poulet_py.utils.visualizers.viewer import Viewer

_WINDOW = (360, 240)
_OPEN_TIMEOUT = 10.0
_RESET_TIMEOUT = 5.0


def _display_available() -> bool:
    if system() == "Windows":
        return True
    return bool(environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))


needs_display = pytest.mark.skipif(
    not _display_available(),
    reason="No display available for a Dear PyGui window",
)


class _FaultyOscilloscope(Oscilloscope):
    """Render process that fails before the window is shown."""

    def _run(self) -> None:
        """Fail startup on purpose."""
        raise RuntimeError("startup failed")


def test_link_axes_defaults_to_true() -> None:
    assert Oscilloscope(size=_WINDOW, theme="dark").link_axes is True
    assert Viewer(size=_WINDOW, theme="dark").link_axes is True


def _wait_until_reset_clears(scope: Oscilloscope | Viewer) -> None:
    deadline = monotonic() + _RESET_TIMEOUT
    while scope._reset_requested.is_set() and monotonic() < deadline:
        sleep(0.05)
    assert not scope._reset_requested.is_set()


@needs_display
def test_oscilloscope_open_reset_and_close() -> None:
    scope = Oscilloscope(size=_WINDOW, theme="dark", duration=4.0)
    scope.open(timeout=_OPEN_TIMEOUT)
    try:
        assert scope.is_open
        scope._ensure_open()
        packet = {"wave": np.array([[0.0, 1.0], [0.2, 0.5]])}
        assert scope.add_data(packet) is True
        scope.reset_view()
        _wait_until_reset_clears(scope)
        assert scope.is_open
    finally:
        scope.close()
    assert scope.is_open is False
    assert scope.add_data({"wave": np.array([[0.3, 0.0]])}) is False
    with pytest.raises(RuntimeError, match="not open"):
        scope._ensure_open()


@needs_display
def test_viewer_open_reset_and_close() -> None:
    viewer = Viewer(size=_WINDOW, theme="dark")
    viewer.open(timeout=_OPEN_TIMEOUT)
    try:
        assert viewer.is_open
        viewer._ensure_open()
        frame = np.zeros((16, 16), dtype=np.float32)
        assert viewer.add_data({"camera": frame}) is True
        viewer.reset_view()
        _wait_until_reset_clears(viewer)
        assert viewer.is_open
    finally:
        viewer.close()
    assert viewer.is_open is False
    assert viewer.add_data({"camera": np.zeros((8, 8), dtype=np.float32)}) is False
    with pytest.raises(RuntimeError, match="not open"):
        viewer._ensure_open()


@needs_display
def test_child_startup_error_is_reported() -> None:
    scope = _FaultyOscilloscope(size=_WINDOW, theme="dark")
    with pytest.raises(RuntimeError, match="startup failed"):
        scope.open(timeout=_OPEN_TIMEOUT)
    assert scope.is_open is False


@needs_display
def test_is_open_is_false_when_the_process_dies() -> None:
    scope = Oscilloscope(size=_WINDOW, theme="dark")
    scope.open(timeout=_OPEN_TIMEOUT)
    process = scope._process
    assert process is not None
    process.terminate()
    process.join(_RESET_TIMEOUT)
    try:
        assert scope.is_open is False
        with pytest.raises(RuntimeError, match="not open"):
            scope._ensure_open()
    finally:
        scope.close()


@needs_display
def test_close_then_open_again() -> None:
    windows = (
        Oscilloscope(size=_WINDOW, theme="dark", duration=4.0),
        Viewer(size=_WINDOW, theme="dark"),
    )
    for window in windows:
        window.open(timeout=_OPEN_TIMEOUT)
        window.close()
        assert window.is_open is False
        with pytest.raises(RuntimeError, match="not open"):
            window._ensure_open()
        window.open(timeout=_OPEN_TIMEOUT)
        try:
            assert window.is_open
            window._ensure_open()
        finally:
            window.close()
        assert window.is_open is False
