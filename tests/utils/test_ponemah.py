"""Ponemah launcher without starting the real executable."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from poulet_py.hardware.sensor.soho import open_ponemah


def test_open_ponemah_reports_an_existing_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """A running process with the executable's file name skips launch."""

    def process_iter(attrs: list[str]) -> list[SimpleNamespace]:
        assert attrs == ["name"]
        return [SimpleNamespace(info={"name": "launcher.exe"})]

    monkeypatch.setattr(
        "poulet_py.utils.ponemah.psutil_module",
        SimpleNamespace(process_iter=process_iter),
    )
    assert open_ponemah(r"C:\no\such\launcher.exe") is True


def test_open_ponemah_can_skip_admin_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_as_admin=False`` starts the executable directly."""
    executable = tmp_path / "launcher.exe"
    executable.write_bytes(b"")
    popen = Mock()
    monkeypatch.setattr("poulet_py.utils.ponemah.Popen", popen)
    assert open_ponemah(str(executable), wait_seconds=0, run_as_admin=False) is True
    popen.assert_called_once_with(str(executable))
