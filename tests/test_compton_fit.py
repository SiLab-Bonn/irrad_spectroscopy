"""Synthetic tests for the shadow-only local edge response model."""

import json
import math

import numpy as np
import pytest

from irrad_spectroscopy.compton_fit import _edge_template, _peak_template, fit_edge_region


def _spectrum(
    edge=177.32,
    sigma=2.0,
    n_side=20.0,
    bin_width=0.5,
    step=0.0,
    peaks=(),
    seed=1,
    errors=1.0,
    slope=-0.2,
):
    rng = np.random.default_rng(seed)
    energies = np.arange(edge - n_side, edge + n_side + 0.5 * bin_width, bin_width)
    truth = 10.0 + slope * (energies - edge)
    if step:
        truth = truth + step * _edge_template(energies, edge, sigma)
    for centre, amp in peaks:
        truth = truth + amp * _peak_template(energies, centre, sigma)
    net_counts = truth + rng.normal(0.0, errors, size=energies.size)
    err = np.full(energies.size, errors)
    return energies, net_counts, err


def _peak(result, name_part):
    templates = []
    for model in result["diagnostics"]["models"].values():
        if model is None:
            continue
        templates.extend(t for t in model["templates"] if name_part in t["name"])
    return templates


def _json_roundtrip(result):
    text = json.dumps(result, allow_nan=False)
    return json.loads(text)


def test_pure_edge_is_continuum_only_and_json_safe():
    x, y, e = _spectrum(step=30.0, seed=2)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert result["state"] == "continuum_only"
    assert result["diagnostics"]["edge_peak_test_added"] is True
    models = result["diagnostics"]["models"]
    edge = models["background_plus_response"]["templates"][0]
    assert edge["amplitude"] == pytest.approx(30.0, abs=3.0 * edge["amplitude_error"])
    # No significant narrow component should be claimed at the edge.
    edge_peak = [
        t
        for t in models["background_plus_response_plus_narrow"]["templates"]
        if t["kind"] == "peak"
    ][0]
    assert edge_peak["amplitude"] < 5.0 * edge_peak["amplitude_error"]
    assert result["diagnostics"]["comparisons"]["edge_supported"] is True
    assert result["diagnostics"]["comparisons"]["narrow_supported"] is False


def test_narrow_peak_directly_on_edge_is_peak_on_continuum():
    x, y, e = _spectrum(step=25.0, peaks=[(177.32, 18.0)], seed=3)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert result["state"] == "peak_on_continuum"
    diag = result["diagnostics"]
    assert diag["comparisons"]["edge_supported"] is True
    assert diag["comparisons"]["narrow_supported"] is True
    joint = diag["models"]["background_plus_response_plus_narrow"]
    peak = [t for t in joint["templates"] if t["kind"] == "peak"][0]
    assert peak["amplitude"] == pytest.approx(18.0, abs=3.5 * peak["amplitude_error"])
    edge = [t for t in joint["templates"] if t["kind"] == "edge"][0]
    assert edge["amplitude"] == pytest.approx(25.0, abs=3.5 * edge["amplitude_error"])


def test_narrow_peak_far_from_edge_found_in_residual_scan():
    # No expected candidates: the edge test is added, the real line at +8 keV is
    # too far to be covered by it and must be found by the residual search.
    x, y, e = _spectrum(step=20.0, peaks=[(185.32, 22.0)], seed=4)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    diag = result["diagnostics"]
    assert diag["edge_peak_test_added"] is True
    assert len(diag["residual_peaks"]) == 1
    assert diag["residual_peaks"][0]["energy_keV"] == pytest.approx(185.32, abs=0.6)
    assert result["state"] == "peak_on_continuum"
    joint = diag["models"]["background_plus_response_plus_narrow"]
    found = [t for t in joint["templates"] if t["kind"] == "peak" and t["energy_keV"] > 180.0][0]
    assert found["amplitude"] == pytest.approx(22.0, abs=3.5 * found["amplitude_error"])


def test_narrow_peak_without_response_is_no_response():
    x, y, e = _spectrum(step=0.0, peaks=[(185.32, 25.0)], seed=5)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert result["state"] == "no_response"
    assert result["reason"] == "narrow_peak_only_no_response_support"
    diag = result["diagnostics"]
    assert diag["comparisons"]["narrow_supported"] is True
    assert diag["comparisons"]["edge_supported"] is False


def test_expected_nearby_candidate_suppresses_edge_peak_test():
    x, y, e = _spectrum(step=0.0, peaks=[(178.32, 25.0)], seed=6)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, [178.32]))
    diag = result["diagnostics"]
    assert diag["edge_peak_test_added"] is False
    labels = [p["source"] for p in diag["peak_tests"]]
    assert labels == ["expected"]
    assert result["state"] == "no_response"
    expected_peak = [
        t for t in diag["models"]["background_plus_narrow"]["templates"] if t["kind"] == "peak"
    ][0]
    assert expected_peak["amplitude"] == pytest.approx(
        25.0, abs=3.5 * expected_peak["amplitude_error"]
    )
    bin_width = 0.5
    factor = 2.0 * math.sqrt(2.0 * math.pi) / bin_width
    assert expected_peak["area_counts"] == pytest.approx(expected_peak["amplitude"] * factor)
    assert expected_peak["area_counts"] == pytest.approx(
        25.0 * factor, abs=3.5 * expected_peak["area_error_counts"]
    )


def test_duplicate_and_out_of_range_peaks_are_cleaned():
    x, y, e = _spectrum(step=20.0, seed=7)
    result = _json_roundtrip(
        fit_edge_region(x, y, e, 177.32, 2.0, [177.4, 177.5, 500.0, float("nan")])
    )
    diag = result["diagnostics"]
    reasons = sorted(d["reason"] for d in diag["expected_peaks_dropped"])
    assert reasons == ["duplicate_within_resolution", "non_finite", "outside_region"]
    assert diag["edge_peak_test_added"] is False
    assert len(diag["peak_tests"]) == 1


def test_background_only_is_no_response():
    x, y, e = _spectrum(step=0.0, seed=8)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert result["state"] == "no_response"
    assert result["reason"] == "background_only"
    assert result["diagnostics"]["comparisons"]["edge_supported"] is False


def test_covariance_is_propagated_with_background():
    x, y, e = _spectrum(step=25.0, peaks=[(177.32, 18.0)], seed=9)
    result = fit_edge_region(x, y, e, 177.32, 2.0, [])
    diag = result["diagnostics"]
    joint = diag["models"]["background_plus_response_plus_narrow"]
    cov = np.array(joint["covariance"])
    names = joint["parameter_order"]
    assert cov.shape == (len(names), len(names))
    assert np.allclose(cov, cov.T, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert {"background_at_edge", "background_slope_per_sigma", "edge_amplitude"} <= set(names)
    # Marginal peak-area variance from the joint fit must exceed the naive
    # variance that ignores background/response covariance.
    peak = [t for t in joint["templates"] if t["kind"] == "peak"][0]
    g = _peak_template(x, peak["energy_keV"], 2.0)
    naive_error = 1.0 / math.sqrt(np.sum((g / e) ** 2))
    assert peak["amplitude_error"] > naive_error
    assert 0.0 <= diag["comparisons"]["edge_peak_blend_correlation"] <= 1.0


def test_inadequate_sidebands_is_ambiguous():
    x, y, e = _spectrum(step=25.0, seed=10)
    keep = x > 177.32 + 1.0
    result = _json_roundtrip(fit_edge_region(x[keep], y[keep], e[keep], 177.32, 2.0, []))
    assert result["state"] == "ambiguous"
    assert result["reason"] == "inadequate_sidebands"


def test_insufficient_bins_and_under_sampled_resolution_are_ambiguous():
    x, y, e = _spectrum(step=25.0, seed=11)
    result = _json_roundtrip(fit_edge_region(x[:6], y[:6], e[:6], 177.32, 2.0, []))
    assert result["state"] == "ambiguous"
    assert result["reason"] in {"insufficient_bins", "inadequate_sidebands"}
    x2, y2, e2 = _spectrum(step=25.0, bin_width=4.0, n_side=40.0, sigma=1.0, seed=12)
    result2 = _json_roundtrip(fit_edge_region(x2, y2, e2, 177.32, 0.5, []))
    assert result2["state"] == "ambiguous"
    assert result2["reason"] == "resolution_under_sampled"


def test_poor_fit_quality_is_ambiguous():
    x, y, e = _spectrum(step=25.0, seed=13)
    e = np.full_like(e, 0.05)  # underestimated errors -> unacceptable reduced chi2
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert result["state"] == "ambiguous"
    assert result["reason"] == "poor_fit_quality"


def test_marginal_edge_evidence_is_ambiguous():
    # Very weak step: below the 5-sigma support threshold but above marginal.
    x, y, e = _spectrum(step=0.0, seed=14, errors=1.0)
    y = y + 4.0 * _edge_template(x, 177.32, 2.0)
    result = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert result["state"] == "ambiguous"
    assert result["reason"] == "marginal_response_evidence"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"errors": None},
        {"edge": -1.0},
        {"sigma": 0.0},
        {"mismatch": True},
        {"duplicate": True},
    ],
)
def test_invalid_inputs_raise(kwargs):
    x, y, e = _spectrum(step=0.0, seed=15)
    mid = len(x) // 2
    if "errors" in kwargs:
        e = e.copy()
        e[mid] = 0.0
    if kwargs.get("duplicate"):
        x = x.copy()
        x[mid + 1] = x[mid]
    if kwargs.get("mismatch"):
        y = y[:-1]
    edge = kwargs.get("edge", 177.32)
    sigma = kwargs.get("sigma", 2.0)
    with pytest.raises(ValueError):
        fit_edge_region(x, y, e, edge, sigma, [])


def test_deterministic_output():
    x, y, e = _spectrum(step=25.0, peaks=[(177.32, 15.0)], seed=16)
    first = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    second = _json_roundtrip(fit_edge_region(x, y, e, 177.32, 2.0, []))
    assert first == second


def test_full_spectrum_is_sliced_before_validation():
    x, y, e = _spectrum(step=25.0, peaks=[(177.32, 18.0)], n_side=80.0, seed=20)
    e_full = e.copy()
    e_full[np.abs(x - 177.32) > 8.0 * 2.0] = 0.0  # invalid outside window must be ignored
    result = _json_roundtrip(fit_edge_region(x, y, e_full, 177.32, 2.0, []))
    diag = result["diagnostics"]
    assert diag["n_bins_total"] == x.size
    assert diag["window_keV"] == [177.32 - 16.0, 177.32 + 16.0]
    assert diag["n_bins_window"] < x.size
    assert result["state"] == "peak_on_continuum"
    assert result["diagnostics"]["comparisons"]["edge_supported"] is True
