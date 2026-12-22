import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_response_calibration.py"
    spec = importlib.util.spec_from_file_location("build_response_calibration", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_line_csv(path: Path, energies: np.ndarray, mean: float, sigma: float):
    counts = 1000.0 * np.exp(-0.5 * ((energies - mean) / sigma) ** 2)
    errors = np.sqrt(np.maximum(counts, 1.0))
    lines = ["energy_keV,net_counts,errors"]
    lines += [f"{e:.6f},{c:.6f},{err:.6f}" for e, c, err in zip(energies, counts, errors)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(tmp_path: Path, refs, **overrides):
    manifest = {
        "detector": "HPGe-test",
        "distance_cm": 25.0,
        "calibration_id": "test-cal-1",
        "references": refs,
    }
    manifest.update(overrides)
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return path


def _ref(energy, csv_name, **extra):
    ref = {
        "energy_keV": energy,
        "sigma_keV": 2.0,
        "emitted_photons": 1.0e5,
        "relative_uncertainty": 0.01,
        "spectrum_csv": csv_name,
    }
    ref.update(extra)
    return ref


def test_cli_builds_unvalidated_calibration_from_gaussian_line(tmp_path):
    script = _load_script()
    energies = np.arange(650.0, 675.0, 0.5)
    _write_line_csv(tmp_path / "line1.csv", energies, 661.657, 2.0)
    _write_line_csv(tmp_path / "line2.csv", energies, 674.0, 2.0)
    manifest = _write_manifest(
        tmp_path,
        [_ref(661.657, "line1.csv"), _ref(674.0, "line2.csv")],
    )
    output = tmp_path / "out" / "calibration.json"

    assert script.main([str(manifest), str(output)]) == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["validated"] is False
    assert data["detector"] == "HPGe-test"
    assert data["distance_cm"] == pytest.approx(25.0)
    assert data["calibration_id"] == "test-cal-1"
    assert data["energies_keV"] == pytest.approx(energies.tolist())
    assert len(data["lines"]) == 2
    first = data["lines"][0]
    assert first["energy_keV"] == pytest.approx(661.657)
    assert first["peak_efficiency"] > 0
    assert 0.0 <= first["continuum_to_peak"] < 0.01
    assert len(first["response"]) == len(energies)
    assert len(first["errors"]) == len(energies)


def test_cli_rejects_existing_output(tmp_path, capsys):
    script = _load_script()
    energies = np.arange(650.0, 675.0, 0.5)
    _write_line_csv(tmp_path / "line.csv", energies, 661.657, 2.0)
    manifest = _write_manifest(tmp_path, [_ref(661.657, "line.csv")])
    output = tmp_path / "calibration.json"
    output.write_text("keep me", encoding="utf-8")

    assert script.main([str(manifest), str(output)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "keep me"


def test_grid_mismatch_is_rejected(tmp_path, capsys):
    script = _load_script()
    energies = np.arange(650.0, 675.0, 0.5)
    _write_line_csv(tmp_path / "line1.csv", energies, 661.657, 2.0)
    _write_line_csv(tmp_path / "line2.csv", np.arange(650.0, 675.0, 0.25), 674.0, 2.0)
    manifest = _write_manifest(
        tmp_path,
        [_ref(661.657, "line1.csv"), _ref(674.0, "line2.csv")],
    )

    assert script.main([str(manifest), str(tmp_path / "out.json")]) == 1
    assert "energy grid" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


def test_missing_required_reference_key_is_rejected(tmp_path, capsys):
    script = _load_script()
    energies = np.arange(650.0, 675.0, 0.5)
    _write_line_csv(tmp_path / "line.csv", energies, 661.657, 2.0)
    ref = _ref(661.657, "line.csv")
    del ref["emitted_photons"]
    manifest = _write_manifest(tmp_path, [ref])

    assert script.main([str(manifest), str(tmp_path / "out.json")]) == 1
    assert "emitted_photons" in capsys.readouterr().err
