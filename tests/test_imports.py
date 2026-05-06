"""Smoke test: every public submodule must be importable."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "paceline",
    "paceline.core",
    "paceline.core.physics",
    "paceline.core.constants",
    "paceline.data",
    "paceline.data.fit_loader",
    "paceline.data.gpx_loader",
    "paceline.calibration",
    "paceline.weather",
    "paceline.optim",
    "paceline.api",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module: str) -> None:
    importlib.import_module(module)


def test_version_string() -> None:
    import paceline

    assert isinstance(paceline.__version__, str)
    assert paceline.__version__.count(".") == 2
