"""Integration and parity tests for Compton annotation in analyse_measurement."""

import math

import numpy as np
import pytest

import irrad_spectroscopy.analyse as analyse_mod
from irrad_spectroscopy.analyse import analyse_measurement
from irrad_spectroscopy.config import load_config, reset_config


def _write_spe(path, counts, live=100.0, date="06/15/2026 12:00:00"):
    lines = [
        "$SPEC_REM:",
        "DET# 1",
        "$DATE_MEA:",
        date,
        "$MEAS_TIM:",
        f"{live} {live}",
        "$DATA:",
        f"0 {len(counts) - 1}",
    ]
    vals = [str(int(c)) for c in counts]
    for i in range(0, len(vals), 10):
        lines.append(" ".join(vals[i : i + 10]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_gcal(path):
    path.write_text(
        "<root><ENERGY><COEFFICIENTS>0 0.5 0</COEFFICIENTS></ENERGY></root>",
        encoding="utf-8",
    )


@pytest.fixture(name="synthetic_measurement")
def synthetic_measurement_fixture(tmp_path):
    """A clean 344.61 keV parent peak on a flat continuum (0.5 keV/ch)."""
    n_ch = 6000
    channels = np.arange(n_ch)
    energies = 0.5 * channels
    sigma_keV = 0.65
    counts = np.full(n_ch, 20.0)
    counts += 3000.0 * np.exp(-0.5 * ((energies - 344.61) / sigma_keV) ** 2)
    folder = tmp_path / "meas"
    folder.mkdir()
    spe = folder / "sample_D1.Spe"
    _write_spe(spe, np.round(counts).astype(int))
    gcal = tmp_path / "cal.gcal"
    _write_gcal(gcal)
    return folder, gcal


PARITY_KEYS = (
    "found_peaks",
    "unassigned_peaks",
    "hidden_background_peaks",
    "auto_identified_isotopes",
    "activities",
    "dose_rates",
    "iso_activity",
    "iso_dose",
    "expected_lines",
    "retried_peaks",
    "hypothesis_result",
)


def _canonical(value):
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        arr = np.asarray(value, dtype=float)
        return ("array", arr.shape, np.round(arr, 6).tolist())
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return round(val, 6) if math.isfinite(val) else str(val)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if callable(value):
        return getattr(value, "__name__", "callable")
    return value


def _run(folder, gcal, mode, output_dir, **kwargs):
    load_config(
        None,
        overrides={
            "compton": {
                "mode": mode,
                "shadow_fit": False,
                "min_parent_significance": 10.0,
                "n_sigma": 3.0,
                "margin_keV": {"edge": 2.0, "backscatter": 4.0},
            }
        },
    )
    try:
        return analyse_measurement(
            folder,
            calibration_path=gcal,
            output_dir=output_dir,
            auto_background=False,
            **kwargs,
        )
    finally:
        reset_config()


@pytest.mark.parametrize("preset", [None, "generic", "hiskp"])
def test_compton_defaults(preset):
    cfg = load_config(preset)
    try:
        compton = cfg["compton"]
        assert compton["mode"] == "auto"
        assert compton["shadow_fit"] is True
        assert compton["min_parent_significance"] == 10.0
        assert compton["n_sigma"] == 3.0
        assert compton["margin_keV"] == {"edge": 2.0, "backscatter": 4.0}
    finally:
        reset_config()


def test_correct_mode_rejected_clearly(tmp_path):
    load_config(None, overrides={"compton": {"mode": "correct"}})
    try:
        with pytest.raises(ValueError, match=r"correct.*pending validation"):
            analyse_measurement(tmp_path, output_dir=tmp_path / "out")
    finally:
        reset_config()


def test_off_vs_annotate_analysis_parity(synthetic_measurement, tmp_path):
    folder, gcal = synthetic_measurement
    off = _run(folder, gcal, "off", tmp_path / "out_off", isotope_labels=["105_Ag"])
    annotate = _run(folder, gcal, "annotate", tmp_path / "out_annotate", isotope_labels=["105_Ag"])

    assert off["compton_features"] == []
    features = annotate["compton_features"]
    assert isinstance(features, list) and features
    kinds = {p["kind"] for rec in features for p in rec.get("predictions", [])}
    assert kinds == {"edge", "backscatter"}
    assert all("state" in rec and "reason" in rec for rec in features)
    assert "Compton Review" in (annotate["report_file"]).read_text(encoding="utf-8")

    for key in PARITY_KEYS:
        assert _canonical(off[key]) == _canonical(annotate[key]), key


def test_refit_replaces_compton_records(monkeypatch, synthetic_measurement, tmp_path):
    folder, gcal = synthetic_measurement
    calls = []

    def fake_review(energies, net_counts, errors, found_peaks, unassigned_peaks, sigma_keV, config):
        calls.append(config)
        return [{"pass": len(calls), "state": "predicted", "reason": "kinematics_only"}]

    def fake_identify(unassigned, *args, **kwargs):
        out = []
        for peak in unassigned:
            peak = dict(peak)
            peak["candidates"] = [
                {
                    "isotope": "105_Ag",
                    "line_energy": 344.61,
                    "probability": 0.95,
                    "n_corroborating": 2,
                    "confidence": "strong",
                }
            ]
            out.append(peak)
        return out

    monkeypatch.setattr(analyse_mod, "review_compton_features", fake_review)
    monkeypatch.setattr(analyse_mod, "identify_unassigned_peaks", fake_identify)
    result = _run(
        folder, gcal, "annotate", tmp_path / "out_refit", isotope_labels=[], auto_identify=True
    )
    assert len(calls) == 2
    assert result["compton_features"] == [
        {"pass": 2, "state": "predicted", "reason": "kinematics_only"}
    ]
