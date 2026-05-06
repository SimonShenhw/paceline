"""Smoke test: every public submodule must be importable."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "paceline",
    "paceline.core",
    "paceline.core.physics",
    "paceline.core.dynamics",
    "paceline.core.constants",
    "paceline.data",
    "paceline.data.fit_loader",
    "paceline.data.gpx_loader",
    "paceline.data.segments",
    "paceline.calibration",
    "paceline.calibration.model",
    "paceline.calibration.fit",
    "paceline.calibration.synthetic",
    "paceline.calibration.plots",
    "paceline.pipeline",
    "paceline.weather",
    "paceline.weather.projection",
    "paceline.weather.open_meteo",
    "paceline.optim",
    "paceline.optim.drafting",
    "paceline.optim.peloton",
    "paceline.optim.plots",
    "paceline.api",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module: str) -> None:
    importlib.import_module(module)


def test_version_string() -> None:
    import paceline

    assert isinstance(paceline.__version__, str)
    assert paceline.__version__.count(".") == 2
