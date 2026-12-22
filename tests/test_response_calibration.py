import json

import numpy as np
import pytest

from irrad_spectroscopy.response_calibration import build_calibration, load_calibration

ENERGIES = np.arange(1.0, 201.0, 2.0)


def _reference(energy=100.0, sigma=2.0, emitted=10000.0, rel=0.02):
    counts = np.zeros_like(ENERGIES)
    peak = np.abs(ENERGIES - energy) <= 3 * sigma
    counts[peak] = np.array([5.0, 20.0, 200.0, 400.0, 200.0, 20.0, 5.0])[: peak.sum()]
    # Signed background-subtraction noise away from the peak.
    counts[~peak] = -0.25
    errors = np.ones_like(ENERGIES)
    return {
        "energy_keV": energy,
        "sigma_keV": sigma,
        "net_counts": counts,
        "errors": errors,
        "emitted_photons": emitted,
        "relative_uncertainty": rel,
    }


def _build(**kwargs):
    ref = kwargs.pop("ref", _reference())
    args = {
        "detector": "D1",
        "distance_cm": 25.0,
        "energies": ENERGIES,
        "references": [ref],
        "calibration_id": "CAL-1",
    }
    args.update(kwargs)
    return build_calibration(**args)


def test_build_calibration_formulas_and_serialization():
    ref = _reference()
    result = _build(ref=ref)
    assert set(result) == {
        "detector",
        "distance_cm",
        "calibration_id",
        "energies_keV",
        "validated",
        "lines",
    }
    assert result["detector"] == "D1"
    assert result["distance_cm"] == 25.0
    assert result["calibration_id"] == "CAL-1"
    assert result["validated"] is False
    assert result["energies_keV"] == ENERGIES.tolist()
    line = result["lines"][0]
    assert set(line) == {
        "energy_keV",
        "response",
        "errors",
        "relative_uncertainty",
        "peak_efficiency",
        "continuum_to_peak",
    }
    counts = np.asarray(ref["net_counts"])
    emitted, rel = ref["emitted_photons"], ref["relative_uncertainty"]
    mask = np.abs(ENERGIES - ref["energy_keV"]) <= 3 * ref["sigma_keV"]
    np.testing.assert_allclose(line["response"], counts / emitted)
    np.testing.assert_allclose(line["errors"], ref["errors"] / emitted)
    # Signed noise is preserved in response and can make continuum negative.
    assert min(line["response"]) < 0
    peak = counts[mask].sum()
    continuum = counts[~mask].sum()
    assert line["peak_efficiency"] == pytest.approx(peak / emitted)
    assert line["continuum_to_peak"] == pytest.approx(continuum / peak)
    assert line["continuum_to_peak"] < 0
    assert line["relative_uncertainty"] == pytest.approx(rel)
    json.dumps(result)


def test_build_calibration_allows_zero_and_negative_grid_centres():
    energies = np.arange(-10.0, 191.0, 2.0)
    ref = _reference()
    ref["net_counts"] = np.interp(energies, ENERGIES, ref["net_counts"])
    ref["errors"] = np.ones_like(energies)
    result = build_calibration("D1", 25.0, energies, [ref], "CAL-1")
    assert result["energies_keV"][0] == -10.0
    assert result["lines"][0]["energy_keV"] == 100.0


def test_build_calibration_multiple_lines_in_order():
    refs = [_reference(100.0), _reference(60.0, sigma=1.5)]
    result = _build(references=refs)
    assert [line["energy_keV"] for line in result["lines"]] == [100.0, 60.0]
    assert all(len(line["response"]) == ENERGIES.size for line in result["lines"])


def test_build_calibration_accepts_list_inputs():
    ref = _reference()
    ref["net_counts"] = list(ref["net_counts"])
    ref["errors"] = list(ref["errors"])
    result = _build(energies=list(ENERGIES), ref=ref)
    assert result["lines"][0]["energy_keV"] == 100.0


@pytest.mark.parametrize(
    "change, match",
    [
        ({"detector": ""}, "detector"),
        ({"calibration_id": "  "}, "calibration_id"),
        ({"distance_cm": 0}, "distance"),
        ({"distance_cm": float("nan")}, "distance"),
        ({"energies": np.array([1.0, 1.0, 2.0])}, "increasing"),
        ({"energies": np.array([2.0, 1.0, 3.0])}, "increasing"),
        ({"energies": np.ones((2, 2))}, "dimensions"),
        ({"energies": np.array([1.0, 2.0, np.inf])}, "non-finite"),
        ({"references": []}, "non-empty"),
        ({"references": ["not a dict"]}, "dict"),
    ],
)
def test_build_rejects_invalid_metadata_and_grid(change, match):
    with pytest.raises(ValueError, match=match):
        _build(**change)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"energy_keV": float("nan")}, "finite"),
        ({"energy_keV": -5.0}, "invalid reference"),
        ({"energy_keV": 500.0}, "does not cover"),
        ({"sigma_keV": 0.0}, "invalid"),
        ({"sigma_keV": float("inf")}, "finite"),
        ({"emitted_photons": 0.0}, "normalization"),
        ({"emitted_photons": -5.0}, "normalization"),
        ({"relative_uncertainty": -0.1}, "normalization"),
        ({"relative_uncertainty": float("nan")}, "finite"),
        ({"errors": -np.ones_like(ENERGIES)}, "non-negative"),
        ({"errors": np.zeros_like(ENERGIES)}, "positive"),
        ({"errors": np.ones(ENERGIES.size - 1)}, "dimensions"),
        ({"net_counts": np.ones(ENERGIES.size - 1)}, "dimensions"),
        ({"net_counts": np.full(ENERGIES.size, np.nan)}, "non-finite"),
    ],
)
def test_build_rejects_invalid_reference_values(change, match):
    ref = _reference()
    ref.update(change)
    with pytest.raises(ValueError, match=match):
        _build(ref=ref)


def test_build_rejects_flat_negative_and_insignificant_peaks():
    flat = _reference()
    flat["net_counts"] = np.zeros_like(ENERGIES)
    with pytest.raises(ValueError, match="positive and significant"):
        _build(ref=flat)
    negative = _reference()
    negative["net_counts"] = -np.abs(negative["net_counts"])
    with pytest.raises(ValueError, match="positive and significant"):
        _build(ref=negative)
    weak = _reference()
    peak = np.abs(ENERGIES - weak["energy_keV"]) <= 3 * weak["sigma_keV"]
    weak["net_counts"] = np.zeros_like(ENERGIES)
    weak["net_counts"][peak] = 1.0
    weak["errors"] = np.full_like(ENERGIES, 10.0)
    with pytest.raises(ValueError, match="positive and significant"):
        _build(ref=weak)


def test_build_rejects_duplicate_reference_energies():
    with pytest.raises(ValueError, match="duplicate"):
        _build(references=[_reference(100.0), _reference(100.0)])


def _write_valid(tmp_path, result=None):
    data = _build() if result is None else result
    data["validated"] = True
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data))
    return path, data


def test_load_calibration_roundtrip(tmp_path):
    path, data = _write_valid(tmp_path)
    loaded = load_calibration(path, "D1", data["distance_cm"], data["energies_keV"])
    assert loaded == data
    assert loaded["validated"] is True


def test_load_calibration_accepts_tolerance_and_list_grid(tmp_path):
    path, data = _write_valid(tmp_path)
    loaded = load_calibration(path, "D1", 25.0 + 5e-6, np.asarray(ENERGIES) + 5e-6)
    assert loaded["calibration_id"] == "CAL-1"
    grid = np.arange(-10.0, 191.0, 2.0)
    ref = _reference()
    ref["net_counts"] = np.interp(grid, ENERGIES, ref["net_counts"])
    ref["errors"] = np.ones_like(grid)
    built = build_calibration("D1", 25.0, grid, [ref], "CAL-NEG")
    built["validated"] = True
    path.write_text(json.dumps(built))
    loaded = load_calibration(path, "D1", 25.0, grid)
    assert loaded["energies_keV"][0] == -10.0


def test_load_calibration_requires_explicit_boolean_validation(tmp_path):
    path, data = _write_valid(tmp_path)
    data["validated"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="validated"):
        load_calibration(path, "D1", 25.0, ENERGIES)
    data["validated"] = "true"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="validated"):
        load_calibration(path, "D1", 25.0, ENERGIES)
    del data["validated"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="validated"):
        load_calibration(path, "D1", 25.0, ENERGIES)


def test_load_calibration_rejects_geometry_or_detector_mismatch(tmp_path):
    path, data = _write_valid(tmp_path)
    with pytest.raises(ValueError, match="detector"):
        load_calibration(path, "D2", 25.0, ENERGIES)
    with pytest.raises(ValueError, match="distance"):
        load_calibration(path, "D1", 25.0 + 1e-4, ENERGIES)
    with pytest.raises(ValueError, match="grid does not match"):
        load_calibration(path, "D1", 25.0, ENERGIES + 1e-4)
    with pytest.raises(ValueError, match="shape"):
        load_calibration(path, "D1", 25.0, ENERGIES[:-1])
    with pytest.raises(ValueError, match="detector|distance|grid"):
        load_calibration(path, "D1", -1.0, ENERGIES)


def test_load_calibration_rejects_bad_files_and_values(tmp_path):
    with pytest.raises(ValueError, match="valid JSON"):
        load_calibration(tmp_path / "missing.json", "D1", 25.0, ENERGIES)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="valid JSON"):
        load_calibration(bad, "D1", 25.0, ENERGIES)
    bad.write_text("[]")
    with pytest.raises(ValueError, match="object"):
        load_calibration(bad, "D1", 25.0, ENERGIES)

    path, data = _write_valid(tmp_path)
    cases = [
        (lambda d: d["lines"][0].__setitem__("energy_keV", 0), "energy_keV"),
        (lambda d: d["lines"][0].__setitem__("errors", [-1.0] * len(ENERGIES)), "non-negative"),
        (lambda d: d["lines"][0].__setitem__("errors", [1.0] * (len(ENERGIES) - 1)), "dimensions"),
        (
            lambda d: d["lines"][0].__setitem__("response", [float("nan")] * len(ENERGIES)),
            "non-finite",
        ),
        (lambda d: d["lines"][0].__setitem__("relative_uncertainty", -1.0), "non-negative"),
        (lambda d: d["lines"][0].__setitem__("peak_efficiency", 0.0), "positive"),
        (lambda d: d["lines"][0].__setitem__("continuum_to_peak", float("inf")), "finite"),
        (lambda d: d["lines"][0].pop("response"), "invalid calibration line"),
        (lambda d: d.__setitem__("lines", []), "non-empty"),
        (lambda d: d["lines"].append(dict(d["lines"][0])), "duplicate"),
        (lambda d: d.__setitem__("distance_cm", "25"), "finite"),
        (lambda d: d.__setitem__("energies_keV", [1.0, 1.0] + ENERGIES[2:].tolist()), "invalid"),
    ]
    for mutate, match in cases:
        candidate = json.loads(json.dumps(data))
        mutate(candidate)
        path.write_text(json.dumps(candidate))
        with pytest.raises(ValueError, match=match):
            load_calibration(path, "D1", 25.0, ENERGIES)
