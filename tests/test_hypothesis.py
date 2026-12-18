import numpy as np

from irrad_spectroscopy.hypothesis import solve_isotope_hypotheses


def test_global_hypothesis_solver_recovers_shared_peak():
    gamma_table = {
        "1_X": {"lines": [(100.0, 0.5, "1_X_0"), (200.0, 0.5, "1_X_1")]},
        "2_Y": {"lines": [(150.0, 1.0, "2_Y_0"), (400.0, 1.0, "2_Y_1")]},
    }
    eff = lambda e: 1e-2
    live = 1000.0
    # Activities: X=10 Bq, Y=2 Bq -> expected counts 50, 20 at 100 and 150 keV
    peaks = [
        {"energy": 100.0, "net_area": 50.0, "net_area_err": 5.0, "label": "1_X_0"},
        {"energy": 150.0, "net_area": 20.0, "net_area_err": 5.0, "label": "2_Y_0"},
        {"energy": 200.0, "net_area": 50.0, "net_area_err": 5.0, "label": "1_X_1"},
        {"energy": 400.0, "net_area": 20.0, "net_area_err": 5.0, "label": "2_Y_1"},
    ]
    res = solve_isotope_hypotheses(
        peaks, ["1_X", "2_Y"], gamma_table, eff, live,
        energy_range=(50, 500), min_relative_probability=0.0,
    )
    assert abs(res["activities"]["1_X"]["activity"] - 10.0) < 1.0
    assert abs(res["activities"]["2_Y"]["activity"] - 2.0) < 0.5
    assert res["activities"]["1_X"]["significant"]
    assert res["activities"]["2_Y"]["significant"]


def test_global_hypothesis_rejects_isotope_with_missing_strong_lines():
    gamma_table = {
        "1_REAL": {"lines": [(100.0, 1.0, "1_REAL_0"), (200.0, 1.0, "1_REAL_1")]},
        # isotope only has one weak observed line and one strong absent line
        "2_FAKE": {"lines": [(300.0, 1.0, "2_FAKE_0"), (500.0, 1.0, "2_FAKE_1")]},
    }
    eff = lambda e: 1e-2
    live = 1000.0
    peaks = [
        {"energy": 100.0, "net_area": 100.0, "net_area_err": 5.0},
        {"energy": 200.0, "net_area": 100.0, "net_area_err": 5.0},
        {"energy": 300.0, "net_area": 2.0, "net_area_err": 5.0},
    ]
    res = solve_isotope_hypotheses(
        peaks, ["1_REAL", "2_FAKE"], gamma_table, eff, live,
        energy_range=(50, 600), min_relative_probability=0.0,
    )
    assert res["activities"]["1_REAL"]["significant"]
    assert abs(res["activities"]["1_REAL"]["activity"] - 10.0) < 1.0
    assert not res["activities"]["2_FAKE"]["significant"]


def test_iaea_gamma_probabilities_are_fractions():
    from irrad_spectroscopy.spec_utils import get_isotope_info
    # multi-gamma emitters can have emission probability > 1 per decay (e.g. 2x511 keV)
    na_probs = get_isotope_info(info="probability", iso_filter="22_Na")
    assert any(abs(v - 0.9994) < 1e-3 for v in na_probs.values())
    lu_probs = get_isotope_info(info="probability", iso_filter="177_Lu")
    assert any(abs(v - 0.1041) < 1e-3 for v in lu_probs.values())
