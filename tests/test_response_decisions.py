"""Synthetic tests for conservative local response decisions."""

import copy
import json

import numpy as np
import pytest

from irrad_spectroscopy.compton_fit import _edge_template, _peak_template, fit_edge_region
from irrad_spectroscopy.response_decisions import response_decisions

EDGE = 177.32
SIGMA = 2.0
BW = 0.5


def _spectrum(step=0.0, peaks=(), seed=3, n_side=20.0):
    rng = np.random.default_rng(seed)
    x = np.arange(EDGE - n_side, EDGE + n_side + 0.5 * BW, BW)
    y = 10.0 - 0.2 * (x - EDGE)
    if step:
        y = y + step * _edge_template(x, EDGE, SIGMA)
    for centre, amp in peaks:
        y = y + amp * _peak_template(x, centre, SIGMA)
    return x, y + rng.normal(0.0, 1.0, x.size), np.ones(x.size)


def _refit_shadow():
    x, y, e = _spectrum(step=25.0, peaks=[(EDGE, 18.0)], seed=3)
    return fit_edge_region(x, y, e, EDGE, SIGMA, [])


def _suppress_shadow():
    x, y, e = _spectrum(step=30.0, seed=5)
    return fit_edge_region(x, y, e, EDGE, SIGMA, [EDGE])


def _record(shadow, energy=EDGE, kind="edge", predictions=None, observations=None):
    if predictions is None:
        predictions = [
            {
                "kind": kind,
                "parent_id": "parent",
                "parent_energy_keV": 320.082,
                "half_width_keV": 8.0,
                "energy_keV": EDGE,
                "shadow": shadow,
            }
        ]
    if observations is None:
        observations = [
            {
                "peak_id": "unassigned_0",
                "energy_keV": energy,
                "sigma_ratio": 1.0,
                "prediction_index": 0,
                "offset_keV": 0.0,
            }
        ]
    return {
        "low_keV": EDGE - 8.0,
        "high_keV": EDGE + 8.0,
        "predictions": predictions,
        "observations": observations,
        "state": "ambiguous",
        "reason": "test",
    }


def _unassigned(energy=EDGE, sigma=SIGMA, net_area=180.0, net_area_err=10.0, chi2_red=1.0, **extra):
    peak = {
        "energy": energy,
        "sigma": sigma,
        "height": net_area * BW / (sigma * np.sqrt(2 * np.pi)),
        "net_area": net_area,
        "net_area_err": net_area_err,
        "significance": net_area / net_area_err,
        "chi2_red": chi2_red,
        "sigma_at_bound": False,
    }
    peak.update(extra)
    return peak


def _json_roundtrip(decisions):
    return json.loads(json.dumps(decisions, allow_nan=False))


def test_refit_supported_unassigned_line_uses_joint_area_and_error():
    shadow = _refit_shadow()
    assert shadow["state"] == "peak_on_continuum"
    decisions = response_decisions(
        [_record(shadow)], {}, [_unassigned()], SIGMA, {"max_chi2_red": 2.0}
    )
    result = _json_roundtrip(decisions)
    assert len(result) == 1
    item = result[0]
    assert set(item) == {
        "peak_id",
        "energy_keV",
        "action",
        "area_counts",
        "area_error_counts",
        "reason",
        "edge_keV",
    }
    assert item["peak_id"] == "unassigned_0"
    assert item["action"] == "refit"
    assert item["energy_keV"] == pytest.approx(EDGE)
    assert item["edge_keV"] == pytest.approx(EDGE)
    assert item["reason"] == "response_plus_narrow_component_supported"
    # Joint covariance includes background terms; area must match the template.
    joint = shadow["diagnostics"]["models"]["background_plus_response_plus_narrow"]
    peak = [t for t in joint["templates"] if t["kind"] == "peak"][0]
    assert item["area_counts"] == pytest.approx(peak["area_counts"])
    assert item["area_error_counts"] == pytest.approx(peak["area_error_counts"])
    assert item["area_counts"] > 0
    assert item["area_error_counts"] > 0


def test_refit_supported_found_peak_uses_bin_width_from_shadow():
    found = {
        "parent_320": {
            "peak_fit": {
                "popt": (EDGE, SIGMA, 18.0),
                "perr": (0.01, 0.05, 0.5),
                "chi2_red": 1.0,
                "sigma_at_bound": False,
            }
        }
    }
    decisions = response_decisions([_record(_refit_shadow())], found, [], SIGMA, {})
    assert len(decisions) == 1
    assert decisions[0]["peak_id"] == "parent_320"
    assert decisions[0]["action"] == "refit"


def test_refit_rejected_with_multiple_local_peaks_in_8_sigma_window():
    # Second line lies outside the matched search half-width but inside 8 sigma.
    unassigned = [_unassigned(), _unassigned(energy=EDGE + 6.0, net_area=50.0)]
    assert response_decisions([_record(_refit_shadow())], {}, unassigned, SIGMA, {}) == []


def test_refit_rejected_when_any_condition_fails(monkeypatch):
    base = _refit_shadow()
    assert response_decisions([_record(base)], {}, [_unassigned()], SIGMA, {}) != []

    # Joint fit quality above configured maximum.
    assert (
        response_decisions([_record(base)], {}, [_unassigned()], SIGMA, {"max_chi2_red": 0.5}) == []
    )

    # Area disagreement with the existing fit.
    assert response_decisions([_record(base)], {}, [_unassigned(net_area=500.0)], SIGMA, {}) == []
    # Observed width not near the detector resolution.
    assert response_decisions([_record(base)], {}, [_unassigned(sigma=4.0)], SIGMA, {}) == []
    # Width hit the fitter bound.
    found = {
        "line": {
            "peak_fit": {
                "popt": (EDGE, SIGMA, 18.0),
                "perr": (0.01, 0.05, 0.5),
                "chi2_red": 1.0,
                "sigma_at_bound": True,
            }
        }
    }
    assert response_decisions([_record(base)], found, [], SIGMA, {}) == []

    # Weak narrow-component SNR and zero/ill-defined template area.
    for mutate in ("weak_snr", "zero_area", "zero_error"):
        shadow = copy.deepcopy(base)
        joint = shadow["diagnostics"]["models"]["background_plus_response_plus_narrow"]
        peak = [t for t in joint["templates"] if t["kind"] == "peak"][0]
        if mutate == "weak_snr":
            peak["snr"] = 5.0
        elif mutate == "zero_area":
            peak["area_counts"] = 0.0
        else:
            peak["area_error_counts"] = 0.0
        assert response_decisions([_record(shadow)], {}, [_unassigned()], SIGMA, {}) == []


def test_refit_rejected_with_competing_prediction_or_extra_observation():
    shadow = _refit_shadow()
    record = _record(shadow)
    # Competing prediction in the same group.
    other_pred = {
        "kind": "edge",
        "parent_id": "other",
        "parent_energy_keV": 400.0,
        "half_width_keV": 8.0,
        "energy_keV": EDGE + 1.0,
        "shadow": copy.deepcopy(shadow),
    }
    assert (
        response_decisions(
            [_record(shadow, predictions=[record["predictions"][0], other_pred])],
            {},
            [_unassigned()],
            SIGMA,
            {},
        )
        == []
    )
    # Overlapping prediction from another feature.
    second = _record(shadow, energy=EDGE + 1.0)
    assert response_decisions([record, second], {}, [_unassigned()], SIGMA, {}) == []
    # Shadow recorded more than one observation.
    two_obs = list(record["observations"]) + [dict(record["observations"][0], energy_keV=EDGE)]
    assert (
        response_decisions([_record(shadow, observations=two_obs)], {}, [_unassigned()], SIGMA, {})
        == []
    )


def test_suppress_broad_poor_candidate_supported_by_continuum_only():
    shadow = _suppress_shadow()
    assert shadow["state"] == "continuum_only"
    decisions = response_decisions(
        [_record(shadow)],
        {},
        [_unassigned(sigma=5.0, net_area=120.0, net_area_err=10.0, chi2_red=4.0)],
        SIGMA,
        {"max_chi2_red": 2.0},
    )
    result = _json_roundtrip(decisions)
    assert len(result) == 1
    item = result[0]
    assert item["peak_id"] == "unassigned_0"
    assert item["action"] == "suppress"
    assert item["area_counts"] is None and item["area_error_counts"] is None
    assert item["reason"] == "response_supported_no_significant_narrow_component"
    assert item["edge_keV"] == pytest.approx(EDGE)


def test_suppression_rejected_for_narrow_close_or_good_candidate():
    shadow = _suppress_shadow()

    def decide(peaks, shadows=None, config=None):
        return response_decisions([_record(shadows or shadow)], {}, peaks, SIGMA, config or {})

    broad = _unassigned(sigma=5.0, net_area=120.0, chi2_red=4.0)
    # Not broad.
    assert decide([_unassigned(sigma=2.0, net_area=120.0, chi2_red=4.0)]) == []
    # Broad but acceptable single-line fit, not a "poor" candidate.
    assert decide([_unassigned(sigma=5.0, net_area=120.0, chi2_red=1.5)]) == []
    # Close to another observed line inside 8 sigma.
    assert (
        decide([broad, _unassigned(energy=EDGE + 6.0, sigma=5.0, net_area=120.0, chi2_red=4.0)])
        == []
    )
    # Narrow component present in the joint shadow (either flag or template).
    narrow_flag = copy.deepcopy(shadow)
    narrow_flag["diagnostics"]["comparisons"]["narrow_supported"] = True
    assert decide([broad], shadows=narrow_flag) == []
    narrow_template = copy.deepcopy(shadow)
    joint = narrow_template["diagnostics"]["models"]["background_plus_response_plus_narrow"]
    peak = [t for t in joint["templates"] if t["kind"] == "peak"][0]
    peak.update(amplitude=10.0, snr=8.0)
    assert decide([broad], shadows=narrow_template) == []


def test_flags_missing_shadow_and_wrong_kind_fallback_to_empty():
    shadow = _refit_shadow()
    line = _unassigned()
    assert response_decisions([_record(shadow)], {}, [line], SIGMA, {"enabled": False}) == []
    assert response_decisions([_record(shadow)], {}, [line], SIGMA, {"local_refit": False}) == []
    broad = _unassigned(sigma=5.0, net_area=120.0, chi2_red=4.0)
    assert (
        response_decisions(
            [_record(_suppress_shadow())],
            {},
            [broad],
            SIGMA,
            {"suppress_continuum": False},
        )
        == []
    )
    no_shadow = _record(shadow)
    no_shadow["predictions"][0]["shadow"] = None
    assert response_decisions([no_shadow], {}, [line], SIGMA, {}) == []
    assert response_decisions([_record(shadow, kind="backscatter")], {}, [line], SIGMA, {}) == []
    assert response_decisions([], {}, [line], SIGMA, {}) == []
    assert response_decisions([_record(shadow)], {}, [line], 0.0, {}) == []
