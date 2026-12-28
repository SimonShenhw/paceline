from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from paceline.data import fit_loader


def test_load_fit_enhanced_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = Mock()
    monkeypatch.setattr(fit_loader, "FitFile", Mock(return_value=fit))
    enhanced = [
        SimpleNamespace(name="enhanced_speed", value=8.5),
        SimpleNamespace(name="enhanced_altitude", value=110),
    ]
    fit.get_messages.return_value = [enhanced]
    ride = fit_loader.load_fit("enhanced.fit")
    assert ride.to_dict("records") == [{"speed": 8.5, "altitude": 110}]

    plain = [SimpleNamespace(name="speed", value=8), SimpleNamespace(name="altitude", value=100)]
    fit.get_messages.return_value = [plain + enhanced, plain]
    ride = fit_loader.load_fit("mixed.fit")
    assert ride["speed"].tolist() == [8.5, 8]
    assert ride["altitude"].tolist() == [110, 100]
