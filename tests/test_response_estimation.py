"""Response-aware production paths; no external detector data required."""

import json

import numpy as np
import pytest

from irrad_spectroscopy.analyse import analyse_measurement
from irrad_spectroscopy.config import load_config, reset_config
from irrad_spectroscopy.hypothesis import solve_isotope_hypotheses
from irrad_spectroscopy.physics import calculate_activity_and_dose, gamma_dose_rate
from irrad_spectroscopy.response_calibration import build_calibration
from irrad_spectroscopy.response_estimation import apply_local_decisions, calibrated_estimate
from tests.test_compton_pipeline import _write_gcal, _write_spe


def test_local_refit_propagates_area_and_uncertainty_and_excludes_only_decided_candidates():
    fit = {
        "popt": (320.08, 0.5, 85),
        "perr": (0.01, 0.01, 2),
        "int_lims": (318, 322),
        "chi2_red": 1,
    }
    found = {"51_Cr_0": {"peak_fit": fit}, "broad": {}}
    unassigned = [{"energy": 145}, {"energy": 150}]
    decisions = [
        {"peak_id": "51_Cr_0", "action": "refit", "area_counts": 101, "area_error_counts": 11},
        {"peak_id": "broad", "action": "suppress", "energy_keV": 178},
        {"peak_id": "unassigned_0", "action": "suppress", "energy_keV": 145},
    ]
    remaining, windows = apply_local_decisions(found, unassigned, decisions, 0.5)
    assert remaining == [{"energy": 150}]
    assert windows == [(177, 179), (144, 146)]
    assert list(found) == ["51_Cr_0"]
    acts, doses, _, _ = calculate_activity_and_dose(found, lambda e: 0.01, 100, 30)
    actual = acts["51_Cr_0"]
    assert actual["activity"] == pytest.approx(101 / 0.0991)
    old_area = 85 * 0.5 * np.sqrt(2 * np.pi)
    assert actual["activity_err"] == pytest.approx(np.hypot(11, 101 - old_area) / 0.0991)
    assert doses["51_Cr_0"] == pytest.approx(gamma_dose_rate(320.08, 0.0991, 101 / 0.0991, 30))
    assert fit["popt"] == (320.08, 0.5, 85)


def test_unmatched_raw_cluster_cannot_restore_continuum():
    x = np.arange(400.0)
    y = np.where(abs(x - 178) < 3, 5000.0, 0.0)
    result = solve_isotope_hypotheses(
        [{"energy": 320, "net_area": 120, "net_area_err": 5}],
        ["X"],
        {"X": {"lines": [(320.0, 1.0, "X_1"), (178.0, 1.0, "X_2")]}},
        lambda e: 1.0,
        1.0,
        spectrum_energies=x,
        net_counts=y,
        spectrum_err=np.ones_like(y),
        continuum_windows=[(177, 179)],
    )
    assert result["n_rows"] == 1
    assert result["activities"]["X"]["activity"] == pytest.approx(120)


def test_hiskp_full_spectrum_fallback_and_acceptance(tmp_path):
    folder = tmp_path / "measurement"
    folder.mkdir()
    x = np.arange(2000) * 0.5
    energy = 320.0824
    peak = 3000 * np.exp(-0.5 * ((x - energy) / 0.65) ** 2)
    signal = peak + 6 * (x < 178)
    _write_spe(folder / "sample_D1.Spe", np.rint(signal + 20).astype(int))
    gcal = tmp_path / "test.gcal"
    _write_gcal(gcal)
    gcal.with_suffix(".geff").write_text(
        "<root><POINT>50 0.01</POINT><POINT>999 0.01</POINT></root>"
    )
    path = tmp_path / "test.response.json"
    photons = peak.sum() / 0.01
    ref = {
        "energy_keV": energy,
        "net_counts": signal * 50,
        "errors": np.sqrt(signal * 50 + 1),
        "emitted_photons": photons * 50,
        "relative_uncertainty": 0.02,
        "sigma_keV": 0.65,
    }
    calibration = build_calibration("D1", 30.0, x, [ref], "synthetic")

    def run():
        return analyse_measurement(
            folder,
            calibration_path=gcal,
            detector="D1",
            isotope_labels=["51_Cr"],
            auto_background=False,
        )

    load_config()
    try:
        baseline = run()
        assert baseline["response_estimation"]["status"] == "fallback"
        path.write_text(json.dumps(calibration))
        rejected = run()
        assert rejected["response_estimation"]["status"] == "fallback"
        assert rejected["iso_activity"] == baseline["iso_activity"]
        calibration["validated"] = True  # known synthetic truth, not a physical calibration
        path.write_text(json.dumps(calibration))
        accepted = run()
    finally:
        reset_config()
    estimate = accepted["response_estimation"]
    assert estimate["method"] == "full_spectrum", estimate
    assert estimate["calibration_id"] == "synthetic"
    info = accepted["iso_activity"]["51_Cr"]
    assert info["activity"] == pytest.approx(photons / (0.0991 * 100), rel=0.01)
    assert info["activity_err"] >= info["activity"] * 0.019
    assert accepted["strl_results"]["51_Cr"]["activity"] == pytest.approx(info["activity"])
    assert accepted["strl_results"]["51_Cr"]["ratio_Bq_g_err"] == pytest.approx(
        accepted["strl_results"]["51_Cr"]["ratio_Bq_g"] * info["activity_err"] / info["activity"]
    )
    html = accepted["report_file"].read_text()
    report = json.loads(next(line[len("const REPORT = "):-1] for line in html.splitlines()
                             if line.startswith("const REPORT = ")))
    assert report["strl"][0]["ratio_err"] == pytest.approx(
        accepted["strl_results"]["51_Cr"]["ratio_Bq_g_err"]
    )
    assert report["strl_sum_err"] == pytest.approx(report["strl"][0]["ratio_err"])
    assert "Ratio ± error" in html
    assert "strl_sum_err" in html
    assert accepted["iso_dose"]["51_Cr"] == pytest.approx(
        gamma_dose_rate(energy, 0.0991, info["activity"], 30)
    )
    assert accepted["activities"] == baseline["activities"]
    assert "synthetic" in accepted["report_file"].read_text()


def test_absent_efficiency_does_not_report_regulatory_pass(tmp_path):
    folder = tmp_path / 'measurement'
    folder.mkdir()
    x = np.arange(2000) * 0.5
    _write_spe(folder / 'sample_D1.Spe', np.rint(20 + 3000 * np.exp(-0.5 * ((x - 320.0824) / 0.65) ** 2)).astype(int))
    gcal = tmp_path / 'test.gcal'
    _write_gcal(gcal)
    load_config()
    try:
        result = analyse_measurement(folder, calibration_path=gcal, detector='D1',
                                     isotope_labels=['51_Cr'], auto_background=False)
    finally:
        reset_config()
    html = result['report_file'].read_text()
    report = json.loads(next(line[len('const REPORT = '):-1] for line in html.splitlines()
                             if line.startswith('const REPORT = ')))
    assert report['strl_pass'] is None
    assert report['strl_sum'] is None


def test_local_decision_reaches_activity_and_report(monkeypatch, tmp_path):
    import irrad_spectroscopy.analyse as analysis

    folder = tmp_path / 'measurement'
    folder.mkdir()
    x = np.arange(2000) * 0.5
    peak = 3000 * np.exp(-0.5 * ((x - 320.0824) / 0.65) ** 2)
    _write_spe(folder / 'sample_D1.Spe', np.rint(peak + 20).astype(int))
    gcal = tmp_path / 'test.gcal'
    _write_gcal(gcal)
    gcal.with_suffix('.geff').write_text('<root><POINT>50 0.01</POINT><POINT>999 0.01</POINT></root>')
    load_config()
    kwargs = dict(calibration_path=gcal, detector='D1', isotope_labels=['51_Cr'], auto_background=False)
    try:
        baseline = analyse_measurement(folder, **kwargs)
        def decision(_features, found, _unassigned, _sigma, _config):
            mu, sigma, height = found['51_Cr_0']['peak_fit']['popt']
            area = height * sigma * np.sqrt(2 * np.pi) / 0.5
            return [{'peak_id': '51_Cr_0', 'energy_keV': mu, 'action': 'refit',
                     'area_counts': area * 0.9, 'area_error_counts': 10.,
                     'edge_keV': mu, 'reason': 'synthetic accepted edge'}]
        monkeypatch.setattr(analysis, 'response_decisions', decision)
        corrected = analyse_measurement(folder, **kwargs)
    finally:
        reset_config()
    assert corrected['activities']['51_Cr_0']['net_area'] == pytest.approx(
        baseline['activities']['51_Cr_0']['net_area'] * 0.9)
    assert corrected['iso_activity']['51_Cr']['activity'] == pytest.approx(
        baseline['iso_activity']['51_Cr']['activity'] * 0.9)
    assert corrected['strl_results']['51_Cr']['activity'] == pytest.approx(
        corrected['iso_activity']['51_Cr']['activity'])
    record = corrected['response_estimation']['local_decisions'][0]
    assert record['reported_area_error_counts'] > record['area_error_counts']
    assert 'synthetic accepted edge' in corrected['report_file'].read_text()


def test_efficiency_mismatch_rejects_before_fitting(monkeypatch, tmp_path):
    from irrad_spectroscopy import full_spectrum, response_calibration, spec_utils

    path = tmp_path / "cal.json"
    path.touch()
    monkeypatch.setattr(
        response_calibration,
        "load_calibration",
        lambda *args: {
            "calibration_id": "synthetic",
            "lines": [{"energy_keV": 320.0, "peak_efficiency": 0.5}],
        },
    )
    monkeypatch.setattr(spec_utils, "read_geff", lambda *args: (lambda e: 0.01, [100.0, 500.0], []))
    monkeypatch.setattr(
        full_spectrum, "fit_full_spectrum", lambda *args: pytest.fail("must not fit")
    )
    values = {"X": {"activity": 100.0, "activity_err": 1.0}}
    out = calibrated_estimate(
        {"calibration_file": path},
        "D1",
        30,
        path,
        False,
        [],
        [],
        [],
        100,
        {"X": {"lines": []}},
        values,
        {"X": 1.0},
    )
    assert out["status"] == "fallback" and "efficiency disagree" in out["reason"]
    assert values["X"]["activity"] == 100.0


def test_disagreement_is_atomic(monkeypatch, tmp_path):
    from irrad_spectroscopy import full_spectrum, response_calibration, spec_utils

    path = tmp_path / "cal.json"
    path.touch()
    monkeypatch.setattr(
        response_calibration,
        "load_calibration",
        lambda *args: {"calibration_id": "synthetic", "lines": []},
    )
    monkeypatch.setattr(spec_utils, "read_geff", lambda *args: (lambda e: 0.01, [], []))

    def fit(*args):
        return {
            "status": "accepted",
            "activities": {
                key: {"activity": a, "activity_err": 1.0, "significant": True}
                for key, a in [("X", 101.0), ("Y", 500.0)]
            },
        }

    monkeypatch.setattr(full_spectrum, "fit_full_spectrum", fit)
    values = {k: {"activity": 100.0, "activity_err": 1.0} for k in ("X", "Y")}
    doses = {"X": 1.0, "Y": 2.0}
    table = {k: {"lines": [(320.0, 0.5, k)]} for k in values}
    out = calibrated_estimate(
        {"calibration_file": path}, "D1", 30, path, False, [], [], [], 100, table, values, doses
    )
    assert out["status"] == "fallback" and "disagreement" in out["reason"]
    assert values["X"]["activity"] == 100.0 and doses == {"X": 1.0, "Y": 2.0}
