"""Screening robustness against isolated narrow photopeaks."""

import numpy as np

from irrad_spectroscopy.compton import backscatter_energy, compton_edge_energy
from irrad_spectroscopy.compton_response import (
    _screen,
    response_templates,
    review_detector_response,
)


def _setup():
    x = np.arange(20, 350, 0.2)
    edge = compton_edge_energy(320.2)
    back = backscatter_energy(320.2)
    parent = {"parent_id": "parent", "energy": 320.2, "sigma": 0.5}
    return x, edge, back, parent


def _peak(x, mu, height, sigma=0.5):
    return height * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def test_narrow_peaks_do_not_trigger_edge_or_backscatter_indicators():
    x, edge, _, parent = _setup()
    y = 60 + 350 - x
    y += _peak(x, edge - 3, 5000, 1.0) + _peak(x, edge + 9, 5000, 1.0)
    y += _peak(x, 0.55 * edge, 50000, 0.5)
    original = y.copy()
    scores, indicators = _screen(x, y, np.full_like(y, 3), parent, 0.5, {})
    assert indicators == ["continuum"]
    assert scores["edge"] < 4
    assert scores["backscatter"] < 4
    assert np.array_equal(y, original)


def test_linear_background_with_narrow_peaks_does_not_auto_trigger():
    x, edge, _, _ = _setup()
    y = 60 + 350 - x
    y += _peak(x, edge - 3, 5000, 0.5) + _peak(x, edge + 9, 5000, 0.5)
    found = {"parent": {"peak_fit": {"popt": (320.2, 0.5, 5000), "perr": (0.01, 0.003, 5)}}}
    result = review_detector_response(x, y, np.full_like(y, 3), found, [], 0.5, {"mode": "auto"})
    assert result["status"] == "not_triggered"
    assert result["screening"][0]["indicators"] == ["continuum"]


def test_broad_compton_shapes_and_edge_survive_narrow_peaks():
    x, edge, back, parent = _setup()
    y = 60 + 350 - x
    shapes = response_templates(x, 320.2, 0.5, {})
    y += 80000 * shapes["single"] + 26000 * shapes["backscatter"] + 15000 * shapes["multiple"]
    y += _peak(x, edge - 3, 5000, 0.5) + _peak(x, 0.55 * edge, 5000, 0.5)
    scores, indicators = _screen(x, y, np.full_like(y, 3), parent, 0.5, {})
    assert set(indicators) == {"continuum", "edge", "backscatter"}
    assert scores["edge"] > 40

    broad = 60 + 350 - x + 26000 * shapes["backscatter"]
    scores, indicators = _screen(x, broad, np.full_like(broad, 3), parent, 0.5, {})
    assert "backscatter" in indicators
    assert back < x[np.argmax(broad)]
