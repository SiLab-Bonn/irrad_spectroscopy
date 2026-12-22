"""Tests for Compton prediction and annotation core."""

import json

import numpy as np
import pytest

from irrad_spectroscopy.compton import (
    M_ELECTRON_KEV,
    backscatter_energy,
    compton_edge_energy,
    review_compton_features,
)


def _found(energy, sigma=0.65, height=1000.0, perr=(0.01, 0.01, 20.0), **extra):
    peak = {
        "peak_fit": {
            "popt": (energy, sigma, height),
            "perr": perr,
        }
    }
    peak.update(extra)
    return peak


def _unassigned(energy, sigma=0.65, net_area=1000.0, net_area_err=20.0, **extra):
    peak = {
        "energy": energy,
        "sigma": sigma,
        "net_area": net_area,
        "net_area_err": net_area_err,
        "significance": net_area / net_area_err,
    }
    peak.update(extra)
    return peak


def _spectrum(low=0.0, high=600.0, step=1.0):
    energies = np.arange(low, high + 0.5 * step, step)
    net_counts = np.zeros_like(energies)
    errors = np.ones_like(energies)
    return energies, net_counts, errors


def test_kinematics_known_values_and_invariant():
    assert compton_edge_energy(320.0) == pytest.approx(177.93, abs=0.01)
    assert backscatter_energy(511.0) == pytest.approx(170.33, abs=0.01)
    for energy in (50.0, 146.0, 511.0, 1460.83):
        assert compton_edge_energy(energy) + backscatter_energy(energy) == pytest.approx(
            energy, rel=1e-12
        )


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None, "x"])
def test_kinematics_reject_invalid_energy(bad):
    with pytest.raises(ValueError):
        backscatter_energy(bad)
    with pytest.raises(ValueError):
        compton_edge_energy(bad)


def test_review_basic_prediction_and_observation():
    energies, counts, errors = _spectrum()
    found = {"annihilation_511": _found(511.0)}
    unassigned = [_unassigned(170.0, sigma=0.7)]
    records = review_compton_features(energies, counts, errors, found, unassigned, 0.65, {})
    assert len(records) == 2  # edge 340.67 and backscatter 170.33 do not overlap
    by_kind = {}
    for record in records:
        assert set(record) == {
            "low_keV",
            "high_keV",
            "predictions",
            "observations",
            "state",
            "reason",
        }
        for pred in record["predictions"]:
            assert set(pred) == {
                "kind",
                "parent_id",
                "parent_energy_keV",
                "energy_keV",
                "half_width_keV",
            }
            by_kind[pred["kind"]] = (record, pred)
    edge_record, edge_pred = by_kind["edge"]
    back_record, back_pred = by_kind["backscatter"]
    assert edge_pred["energy_keV"] == pytest.approx(compton_edge_energy(511.0))
    assert back_pred["energy_keV"] == pytest.approx(backscatter_energy(511.0))
    assert edge_record["observations"] == []
    assert edge_record["state"] == "predicted"
    assert back_record["state"] == "predicted"
    assert len(back_record["observations"]) == 1
    obs = back_record["observations"][0]
    assert obs["prediction_index"] == 0
    assert back_pred["half_width_keV"] == pytest.approx(5.95)
    assert obs["peak_id"] == "unassigned_0"
    assert obs["sigma_ratio"] == pytest.approx(0.7 / 0.65)
    assert obs["offset_keV"] == pytest.approx(170.0 - backscatter_energy(511.0))
    # Search half-width: 3 * 0.65 + margin.
    assert back_record["low_keV"] == pytest.approx(backscatter_energy(511.0) - (3.0 * 0.65 + 4.0))
    assert back_record["high_keV"] == pytest.approx(backscatter_energy(511.0) + (3.0 * 0.65 + 4.0))


def test_parent_significance_uses_fitted_units():
    energies, counts, errors = _spectrum()
    # height is counts/bin, perr height counts/bin, sigma and perr sigma keV.
    good = {"good": _found(511.0, sigma=0.65, height=100.0, perr=(0.01, 0.01, 5.0))}
    records = review_compton_features(
        energies, counts, errors, good, [], 0.65, {"shadow_fit": False}
    )
    assert records  # area / propagated error about 19 > 10
    bad = {"bad": _found(511.0, sigma=0.65, height=100.0, perr=(0.01, 0.01, 20.0))}
    assert review_compton_features(energies, counts, errors, bad, [], 0.65, {}) == []


def test_low_significance_and_broad_parents_rejected():
    energies, counts, errors = _spectrum()
    low = [_unassigned(511.0, net_area=100.0, net_area_err=20.0)]  # sig 5
    assert review_compton_features(energies, counts, errors, {}, low, 0.65, {}) == []
    broad = {"broad": _found(511.0, sigma=4.0)}
    assert review_compton_features(energies, counts, errors, broad, [], 0.65, {}) == []
    too_narrow = {"narrow": _found(511.0, sigma=0.2)}
    assert review_compton_features(energies, counts, errors, too_narrow, [], 0.65, {}) == []
    too_wide = {"wide": _found(511.0, sigma=1.2)}
    assert review_compton_features(energies, counts, errors, too_wide, [], 0.65, {}) == []
    at_bound = {"bound": _found(511.0)}
    at_bound["bound"]["peak_fit"]["sigma_at_bound"] = True
    assert review_compton_features(energies, counts, errors, at_bound, [], 0.65, {}) == []


def test_out_of_range_predictions_are_omitted():
    energies, counts, errors = _spectrum(low=100.0, high=600.0, step=1.0)
    # Parent 170 -> edge 68 (below 100) and backscatter 102 (in range).
    records = review_compton_features(
        energies, counts, errors, {"p170": _found(170.0)}, [], 0.65, {}
    )
    preds = [p for r in records for p in r["predictions"]]
    assert [p["kind"] for p in preds] == ["backscatter"]


def test_duplicate_fits_are_deduplicated_and_freeze_parent_list():
    energies, counts, errors = _spectrum()
    # Two fits converged onto the same physical peak; keep the stronger one.
    found = {
        "weaker_511": _found(511.0, perr=(0.01, 0.02, 30.0)),
        "stronger_511": _found(511.05, perr=(0.01, 0.01, 10.0)),
    }
    records = review_compton_features(energies, counts, errors, found, [], 0.65, {})
    parent_ids = {p["parent_id"] for r in records for p in r["predictions"]}
    assert parent_ids == {"stronger_511"}


def test_overlapping_windows_retain_all_predictions_and_flag_ambiguity():
    energies, counts, errors = _spectrum()
    found = {
        "ag_280": _found(280.54),
        "ag_344": _found(344.61),
    }
    # 144.74 sits in both the 280.54 edge and 344.61 backscatter windows.
    unassigned = [_unassigned(144.74, sigma=1.5)]
    records = review_compton_features(energies, counts, errors, found, unassigned, 0.65, {})
    overlap = [r for r in records if r["low_keV"] <= 144.74 <= r["high_keV"]]
    assert len(overlap) == 1
    record = overlap[0]
    assert any(
        p["kind"] == "edge" and p["parent_energy_keV"] == pytest.approx(280.54)
        for p in record["predictions"]
    )
    assert any(
        p["kind"] == "backscatter" and p["parent_energy_keV"] == pytest.approx(344.61)
        for p in record["predictions"]
    )
    assert record["state"] == "ambiguous"
    assert record["reason"] == "competing_predictions"
    assert len(record["observations"]) == 1


@pytest.mark.parametrize(
    "obs, reason",
    [
        (_unassigned(170.0, sigma=2.31), "broad_observation"),
        (_unassigned(170.0, sigma=0.65, sigma_at_bound=True), "width_at_bound"),
        (_unassigned(170.0, sigma=0.65, chi2_red=12.0), "poor_fit_quality"),
    ],
)
def test_ambiguous_observation_flags(obs, reason):
    energies, counts, errors = _spectrum()
    records = review_compton_features(
        energies, counts, errors, {"ann": _found(511.0)}, [obs], 0.65, {}
    )
    back = [
        r
        for r in records
        if any(
            p["kind"] == "backscatter" and p["parent_energy_keV"] == pytest.approx(511.0)
            for p in r["predictions"]
        )
    ][0]
    assert back["state"] == "ambiguous"
    assert back["reason"] == reason


def test_shadow_fit_called_per_edge_and_does_not_change_state(monkeypatch):
    energies, counts, errors = _spectrum()
    calls = []

    def fake_fit(e, n, err, edge, sigma, peaks):
        calls.append((e, n, err, edge, sigma, peaks))
        return {"state": "continuum_only", "reason": "fake"}

    import irrad_spectroscopy.compton_fit as compton_fit

    monkeypatch.setattr(compton_fit, "fit_edge_region", fake_fit)
    found = {"ann": _found(511.0), "other": _found(400.0)}
    unassigned = [_unassigned(170.0, sigma=0.7)]
    records = review_compton_features(
        energies,
        counts,
        errors,
        found,
        unassigned,
        0.65,
        {"shadow_fit": True},
    )
    edge_preds = [p for r in records for p in r["predictions"] if p["kind"] == "edge"]
    assert len(calls) == len(edge_preds)
    assert all(p["shadow"] == {"state": "continuum_only", "reason": "fake"} for p in edge_preds)
    assert all(
        "shadow" not in p for r in records for p in r["predictions"] if p["kind"] == "backscatter"
    )
    # Shadow output must not alter the review state.
    for record in records:
        assert record["state"] in {"predicted", "ambiguous"}
        assert record["reason"] != "fake"
    # Observations passed for the matching edge region only.
    for record in records:
        edge = [p for p in record["predictions"] if p["kind"] == "edge"]
        if not edge:
            continue
        expected_peaks = [o["energy_keV"] for o in record["observations"]]
        matching_calls = [c for c in calls if c[3] == pytest.approx(edge[0]["energy_keV"])]
        assert matching_calls
        assert matching_calls[0][5] == pytest.approx(expected_peaks)


def test_output_is_json_safe_without_shadow():
    energies, counts, errors = _spectrum()
    found = {"ann": _found(511.0)}
    unassigned = [_unassigned(170.0, sigma=0.7)]
    records = review_compton_features(energies, counts, errors, found, unassigned, 0.65, {})
    text = json.dumps(records, allow_nan=False)
    assert json.loads(text) == records
