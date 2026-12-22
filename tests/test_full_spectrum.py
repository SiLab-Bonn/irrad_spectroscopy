"""Synthetic tests for the simultaneous full-spectrum NNLS fitter."""

import json
import math

import numpy as np
import pytest

from irrad_spectroscopy.full_spectrum import fit_full_spectrum


def _response(energies, center, amplitude=0.02, width=4.0, noise=0.0):
    r = amplitude * np.exp(-0.5 * ((energies - center) / width) ** 2)
    if noise:
        r = r + noise * np.sin(energies * 0.37) / max(len(energies), 1)
    return r


def _calibration(energies, specs, rel=0.02, error_scale=1e-4):
    lines = []
    for center, amplitude in specs:
        r = _response(energies, center, amplitude)
        lines.append(
            {
                "energy_keV": center,
                "response": r.tolist(),
                "errors": (error_scale * np.maximum(np.abs(r), 1e-6)).tolist(),
                "relative_uncertainty": rel,
            }
        )
    return {"lines": lines}


def _setup(energies, xs, ys, rel=0.02, background=(10.0, 2.0), live=100.0):
    table = {
        "X": {"lines": [(300.0, 0.5, "X_0"), (700.0, 0.2, "X_1")]},
        "Y": {"lines": [(600.0, 0.8, "Y_0")]},
    }
    specs = [(300.0, 0.02), (700.0, 0.02), (600.0, 0.02)]
    cal = _calibration(energies, specs, rel=rel)
    u = (energies - energies.min()) / (energies.max() - energies.min())
    y = background[0] + background[1] * u
    for iso, activity in xs.items():
        for energy, probability, _ in table[iso]["lines"]:
            y = y + activity * live * probability * _response(energies, energy, 0.02)
    for iso, activity in ys.items():
        for energy, probability, _ in table[iso]["lines"]:
            y = y + activity * live * probability * _response(energies, energy, 0.02)
    errors = np.sqrt(np.maximum(y, 1.0))
    return table, cal, y, errors


def test_accepted_multi_isotope_fit_is_json_safe_and_propagates_normalisation():
    energies = np.linspace(100.0, 1000.0, 901)
    table, cal, y, errors = _setup(energies, {"X": 50.0}, {"Y": 20.0}, rel=0.02)
    result = fit_full_spectrum(energies, y, errors, 100.0, ["X", "Y"], table, cal, {})
    assert result["status"] == "accepted", result["reason"]
    assert result["chi2_red"] <= 2.0
    assert set(result["activities"]) == {"X", "Y"}
    assert result["activities"]["X"]["activity"] == pytest.approx(50.0, rel=1e-5)
    assert result["activities"]["Y"]["activity"] == pytest.approx(20.0, rel=1e-5)
    assert result["activities"]["X"]["significant"] is True
    assert result["activities"]["Y"]["significant"] is True
    assert result["activities"]["X"]["activity_err"] >= 0.02 * 50.0 * (1 - 1e-5)
    assert result["activities"]["Y"]["activity_err"] >= 0.02 * 20.0 * (1 - 1e-5)
    json.dumps(result, allow_nan=False)
    assert type(result["chi2_red"]) is float

    table0, cal0, y0, errors0 = _setup(energies, {"X": 50.0}, {"Y": 20.0}, rel=0.0)
    out0 = fit_full_spectrum(energies, y0, errors0, 100.0, ["X", "Y"], table0, cal0, {})
    assert out0["status"] == "accepted"
    assert out0["activities"]["X"]["activity_err"] < result["activities"]["X"]["activity_err"]


def test_zero_probability_lines_are_skipped_but_all_positive_lines_are_required():
    energies = np.linspace(100.0, 1000.0, 901)
    table, cal, y, errors = _setup(energies, {"X": 50.0}, {})
    table["X"]["lines"].append((1500.0, 0.0, "X_skip"))
    accepted = fit_full_spectrum(energies, y, errors, 100.0, ["X"], table, cal, {})
    assert accepted["status"] == "accepted", accepted["reason"]

    table["X"]["lines"] = [(300.0, 0.5, "X_0"), (1500.0, 0.1, "X_missing")]
    rejected = fit_full_spectrum(energies, y, errors, 100.0, ["X"], table, cal, {})
    assert rejected["status"] == "rejected"
    assert "incomplete calibration" in rejected["reason"]

    # A calibration line just outside the 0.05 keV window does not match.
    off = _calibration(energies, [(300.06, 0.02)], rel=0.02)
    table["X"]["lines"] = [(300.0, 0.5, "X_0")]
    assert (
        fit_full_spectrum(energies, y, errors, 100.0, ["X"], table, off, {})["status"] == "rejected"
    )

    # Two calibration lines within tolerance make the match ambiguous.
    dup = _calibration(energies, [(300.0, 0.02), (300.04, 0.02)], rel=0.02)
    ambiguous = fit_full_spectrum(energies, y, errors, 100.0, ["X"], table, dup, {})
    assert ambiguous["status"] == "rejected"
    assert "ambiguous calibration" in ambiguous["reason"]


def test_rejects_invalid_inputs_non_convergence_singular_and_weak_or_bad_fits():
    energies = np.linspace(100.0, 1000.0, 901)
    table, cal, y, errors = _setup(energies, {"X": 50.0}, {"Y": 20.0})
    base = lambda **kw: fit_full_spectrum(
        kw.get("e", energies),
        kw.get("y", y),
        kw.get("err", errors),
        kw.get("live", 100.0),
        kw.get("isos", ["X", "Y"]),
        kw.get("table", table),
        kw.get("cal", cal),
        kw.get("config", {}),
    )
    assert base(err=errors.copy())["status"] == "accepted"

    bad = errors.copy()
    bad[5] = 0.0
    assert base(err=bad)["status"] == "rejected"
    bad[5] = np.nan
    assert "non-finite" in base(err=bad)["reason"]
    unsorted = energies.copy()
    unsorted[10] = unsorted[9]
    assert "strictly increasing" in base(e=unsorted)["reason"]
    assert "live time" in base(live=0.0)["reason"]
    assert "no isotopes" in base(isos=[])["reason"]
    assert "invalid calibration" in base(cal={})["reason"]
    assert "no lines" in base(table={"X": {"lines": []}})["reason"]

    # Identical isotope columns are singular after column normalisation.
    twin = {"A": {"lines": [(300.0, 0.5, "A")]}, "B": {"lines": [(300.0, 0.2, "B")]}}
    twin_cal = _calibration(energies, [(300.0, 0.02)])
    assert (
        "singular"
        in base(isos=["A", "B"], table=twin, cal=twin_cal, y=np.zeros_like(y), err=np.ones_like(y))[
            "reason"
        ]
    )

    # Unmodelled extra peak produces a bad reduced chi2.
    extra = y + 200.0 * _response(energies, 450.0, 1.0)
    bad_chi2 = base(y=extra)
    assert bad_chi2["status"] == "rejected" and "chi2" in bad_chi2["reason"]
    assert "chi2_red" in bad_chi2 and bad_chi2["chi2_red"] > 2.0

    # An isotope with no supporting counts must not be silently dropped.
    weak_table = dict(table)
    weak_table["W"] = {"lines": [(850.0, 0.5, "W_0")]}
    weak_cal = _calibration(energies, [(300.0, 0.02), (700.0, 0.02), (600.0, 0.02), (850.0, 0.02)])
    weak = fit_full_spectrum(energies, y, errors, 100.0, ["X", "Y", "W"], weak_table, weak_cal, {})
    assert weak["status"] == "rejected"
    assert "weak isotope" in weak["reason"] and "W" in weak["reason"]
    assert weak["activities"] == {}
    assert "chi2_red" in weak


def test_chi2_threshold_is_configurable_and_noisy_signed_response_is_supported():
    energies = np.linspace(100.0, 1000.0, 901)
    table = {"X": {"lines": [(300.0, 0.5, "X_0")]}}
    r = _response(energies, 300.0, 0.02, noise=0.5)
    cal = {
        "lines": [
            {
                "energy_keV": 300.0,
                "response": r.tolist(),
                "errors": (1e-4 * np.maximum(np.abs(r), 1e-6)).tolist(),
                "relative_uncertainty": 0.01,
            }
        ]
    }
    y = 40.0 * 100.0 * 0.5 * r + 5.0
    errors = np.sqrt(np.maximum(y, 1.0))
    y = y + 0.4 * errors * np.cos(np.arange(energies.size) * 0.7)
    accepted = fit_full_spectrum(energies, y, errors, 100.0, ["X"], table, cal, {})
    assert accepted["status"] == "accepted", accepted["reason"]
    assert accepted["activities"]["X"]["activity"] == pytest.approx(40.0, rel=2e-3)

    # A tiny threshold rejects the same statistically acceptable fit.
    rejected = fit_full_spectrum(
        energies, y, errors, 100.0, ["X"], table, cal, {"max_chi2_red": 1e-9}
    )
    assert rejected["status"] == "rejected"
    assert "chi2" in rejected["reason"]
