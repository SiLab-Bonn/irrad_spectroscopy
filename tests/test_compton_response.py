"""Global detector-response diagnostics, independent of production identification."""

import json

import numpy as np
import pytest

from irrad_spectroscopy.compton import backscatter_energy, compton_edge_energy
from irrad_spectroscopy.compton_response import (
    response_templates,
    review_detector_response,
)


def _peak(mu, height, sigma=0.5):
    return {"peak_fit": {"popt": (mu, sigma, height), "perr": (0.01, 0.003, 5)}}


def _case():
    x = np.arange(20, 350, 0.2)
    y = 60 + 5000 * np.exp(-0.5 * ((x - 320.2) / 0.5) ** 2)
    return x, y, {"parent": _peak(320.2, 5000)}


def test_template_kinematics_and_normalisation():
    x, _, _ = _case()
    shapes = response_templates(x, 320.2, 0.5, {})
    for values in shapes.values():
        assert values.sum() == pytest.approx(1)
        assert np.all(values >= 0)
    edge = compton_edge_energy(320.2)
    single = shapes["single"]
    assert edge - 0.3 < x[np.argmin(np.gradient(single))] < edge + 0.3
    assert single[x > edge + 3].max() == 0
    assert shapes["multiple"][x > edge + 3].max() > 0
    back = backscatter_energy(320.2)
    assert back < x[np.argmax(shapes["backscatter"])] < back + 10


def test_trigger_and_joint_recovery_with_narrow_peak_on_edge():
    x, y, found = _case()
    edge = compton_edge_energy(320.2)
    found["line"] = _peak(edge, 240)
    line = 240 * np.exp(-0.5 * ((x - edge) / 0.5) ** 2)
    y += line
    settings = {"backscatter_tail_keV": 7.0}
    for key, shape in response_templates(x, 320.2, 0.5, settings).items():
        y += {"single": 80000, "backscatter": 26000, "multiple": 15000}[key] * shape
    y += np.random.default_rng(42).normal(0, 3, x.size)
    original = y.copy()
    cfg = {"mode": "auto", "response": {"detectors": {"D1": settings}}}
    result = review_detector_response(x, y, np.full_like(x, 3), found, [], 0.5, cfg, "D1")
    json.dumps(result, allow_nan=False)
    assert result["status"] == "fitted"
    assert result["baseline_chi2"] > 10 * result["chi2"]
    selected = [s for s in result["screening"] if s["selected"]]
    assert [s["parent_id"] for s in selected] == ["parent"]
    assert set(selected[0]["indicators"]) == {"edge", "continuum", "backscatter"}
    assert result["component_counts"]["parent single"] == pytest.approx(80000, rel=0.03)
    assert result["component_counts"]["parent backscatter"] == pytest.approx(26000, rel=0.03)
    assert result["lines"][1]["area_counts"] == pytest.approx(line.sum(), rel=0.05)
    plot = result["plot"]
    assert np.allclose(np.sum(list(plot["components"].values()), axis=0), plot["total"], atol=0.004)
    assert np.array_equal(y, original)


def test_screen_does_not_trigger_on_slope_and_peak_alone():
    x, y, found = _case()
    y += 350 - x
    args = (x, y, np.ones_like(y), found, [], 0.5)
    auto = review_detector_response(*args, {"mode": "auto"})
    assert auto["status"] == "not_triggered"
    assert auto["screening"][0]["indicators"] == ["continuum"]
    assert review_detector_response(*args, {"mode": "force"})["status"] == "fitted"
    for config in ({"mode": "off"}, {"mode": "annotate"}, {"mode": "force", "shadow_fit": False}):
        assert review_detector_response(*args, config) is None


def test_joint_parents_are_ranked_and_local_line_conflicts_are_flagged():
    x, y, found = _case()
    found["second"] = _peak(245.0, 3400)
    y += 3400 * np.exp(-0.5 * ((x - 245) / 0.5) ** 2)
    # Deliberately retain a conflicting local candidate absent from the data.
    found["suspect"] = _peak(174.76, 120)
    for energy in (245, 320.2):
        y += 30000 * response_templates(x, energy, 0.5, {})["single"]
    result = review_detector_response(
        x,
        y,
        np.full_like(y, 4),
        found,
        [],
        0.5,
        {"mode": "force", "response": {"max_parents": 2}},
    )
    assert result["status"] == "poor_fit"
    assert result["line_conflicts_keV"] == [174.76]
    for name in ("parent", "second"):
        assert result["component_counts"][f"{name} single"] == pytest.approx(30000, rel=0.01)
    assert found["suspect"]["peak_fit"]["popt"][2] == 120


def test_force_still_requires_parents_and_adequate_data():
    x, y, found = _case()
    cfg = {"mode": "force"}
    assert (
        review_detector_response(x, y, np.ones_like(y), {}, [], 0.5, cfg)["status"]
        == "not_triggered"
    )
    assert (
        review_detector_response(x, y, np.zeros_like(y), found, [], 0.5, cfg)["status"]
        == "unavailable"
    )
    r = review_detector_response(x[:1505], y[:1505], np.ones(1505), found, [], 0.5, cfg)
    assert r["status"] == "unavailable"
    assert "coverage" in r["reason"]
