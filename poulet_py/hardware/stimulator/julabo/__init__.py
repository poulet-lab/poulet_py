"""Julabo circulator exports.

The stub uses absolute imports so ruff accepts it. ``lazy_loader`` only
parses relative stub imports, so this package resolves the names itself.
"""

import importlib
from typing import Any

_EXPORTS = {
    "JulaboChiller": "poulet_py.hardware.stimulator.julabo.chiller",
    "JulaboCommand": "poulet_py.hardware.stimulator.julabo.commands",
}

__all__ = ["JulaboChiller", "JulaboCommand"]


def __getattr__(name: str) -> Any:
    """Import one public name the first time it is used."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return the public Julabo names."""
    return sorted(__all__)
