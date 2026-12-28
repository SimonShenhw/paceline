from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import httpx
import numpy as np
import pandas as pd
import pytest

from tests.test_segments import _synthetic_ride

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_real_ride.py"
spec = importlib.util.spec_from_file_location("calibrate_real_ride", SCRIPT)
assert spec and spec.loader
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def client(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(httpx, "Client", factory)
    return factory.return_value.__enter__.return_value


@pytest.fixture
def fit(monkeypatch, tmp_path):
    import arviz as az

    sampler = Mock()
    sampler.return_value.get_samples.return_value = {
        "cda": [0.3],
        "crr_surface": [[0.005]],
        "sigma": [20.0],
    }
    monkeypatch.setattr(cli, "fit_power_likelihood", sampler)
    monkeypatch.setattr(cli, "to_arviz", Mock())
    monkeypatch.setattr(cli, "plot_trace", Mock())
    monkeypatch.setattr(cli, "plot_posterior", Mock())
    monkeypatch.setattr(
        az, "summary", Mock(return_value=pd.DataFrame({"r_hat": [1], "ess_bulk": [500]}))
    )
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--out-dir", str(tmp_path)])
    return sampler


@pytest.mark.parametrize("unreadable", [True, False])
def test_skip_invalid_files_and_fit_next_ride(monkeypatch, capsys, fit, client, unreadable):
    ride = _synthetic_ride(n=750)
    if unreadable:
        inputs = [FileNotFoundError("missing.fit"), ValueError("invalid FIT header")]
        reasons = ["read", "read"]
    else:
        inputs = [
            ride.drop(columns="power"),
            ride.assign(speed=np.nan),
            ride.drop(columns="altitude"),
            ride.assign(position_lat=np.nan),
            ride.drop(columns="position_lon"),
        ]
        reasons = ["power", "speed", "altitude", "position_lat", "position_lon"]
    monkeypatch.setattr(cli, "load_fit", Mock(side_effect=[*inputs, ride]))
    sys.argv.extend(["--no-wind", *(f"{i}.fit" for i in range(len(inputs))), "good.fit"])
    cli.main()
    skips = [line for line in capsys.readouterr().out.splitlines() if "skipped:" in line]
    for line, reason in zip(skips, reasons, strict=True):
        assert reason in line
    fit.assert_called_once()
    client.get.assert_not_called()


def test_exit_when_no_ride_can_be_calibrated(monkeypatch, capsys, fit, client):
    ride = _synthetic_ride()
    ride.loc[ride.index[1:], "position_lon"] = np.nan
    monkeypatch.setattr(cli, "load_fit", Mock(return_value=ride))
    sys.argv.append("one-fix.fit")
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code not in (None, 0)
    assert "no rides" in (capsys.readouterr().out + str(exc.value)).lower()
    fit.assert_not_called()
    client.get.assert_not_called()


def _weather(speeds: tuple[int | None, ...] = (5, 5)) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "hourly": {
                "time": ["2025-06-01T12:00", "2025-06-01T13:00"],
                "wind_speed_10m": list(speeds),
                "wind_direction_10m": [90, 90],
                "temperature_2m": [20, 20],
                "surface_pressure": [1010, 1010],
            }
        },
    )


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("timeout"),
        httpx.Response(200, text="bad JSON"),
        httpx.Response(200, json={"hourly": None}),
        _weather(speeds=(5, None)),  # hours without data
    ],
)
def test_weather_retries_forecast(client, failure):
    client.get.side_effect = [failure, _weather()]
    wx = cli.fetch_weather(40, -105, "2025-06-01", "2025-06-01")
    assert [call.args[0] for call in client.get.call_args_list] == [
        cli.ARCHIVE_URL,
        cli.FORECAST_URL,
    ]
    assert wx["wind_speed_ms"].tolist() == [5, 5]


def test_weather_failure_skips_only_that_ride(monkeypatch, capsys, fit, client):
    monkeypatch.setattr(cli, "load_fit", Mock(return_value=_synthetic_ride(n=750)))
    sys.argv.extend(["first.fit", "second.fit"])
    client.get.side_effect = [
        httpx.ConnectError("offline"),
        httpx.Response(200, text="?"),
        _weather(),
    ]
    cli.main()
    out = capsys.readouterr().out
    assert "skipped:" in out and "weather" in out and "--no-wind" in out
    fit.assert_called_once()
    assert np.all(fit.call_args.kwargs["winds"] > 0)
