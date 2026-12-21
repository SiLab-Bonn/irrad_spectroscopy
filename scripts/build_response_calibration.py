#!/usr/bin/env python3
"""Build an unvalidated detector response calibration JSON from a YAML manifest.

The manifest describes a detector, a source distance and one or more
background-subtracted monoenergetic reference spectra:

    detector: HPGe-1
    distance_cm: 25.0
    calibration_id: HPGe-1_cal_2026-01
    references:
      - energy_keV: 661.657
        sigma_keV: 1.0
        emitted_photons: 1.0e6
        relative_uncertainty: 0.01
        spectrum_csv: cs137.csv

Each CSV path is resolved relative to the manifest directory and must contain
the columns ``energy_keV,net_counts,errors``.  All spectra must share the same
energy grid.  The result is always written with ``"validated": false``; there
is deliberately no switch to mark it validated.

Usage:
    python scripts/build_response_calibration.py manifest.yaml output.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from irrad_spectroscopy.response_calibration import build_calibration

_REQUIRED_REF_KEYS = (
    "energy_keV",
    "sigma_keV",
    "emitted_photons",
    "relative_uncertainty",
    "spectrum_csv",
)
_CSV_COLUMNS = ("energy_keV", "net_counts", "errors")


def _read_spectrum_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"{path}: missing CSV header")
            fields = [name.strip() for name in reader.fieldnames]
            if tuple(fields) != _CSV_COLUMNS:
                raise ValueError(f"{path}: expected CSV header {','.join(_CSV_COLUMNS)}")
            rows = list(reader)
    except OSError as exc:
        raise ValueError(f"cannot read spectrum CSV {path}: {exc}") from exc

    if not rows:
        raise ValueError(f"{path}: spectrum CSV has no data rows")
    energies, counts, errors = [], [], []
    for index, row in enumerate(rows, start=2):
        try:
            values = [float(row[name]) for name in _CSV_COLUMNS]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{index}: non-numeric CSV value") from exc
        if not all(np.isfinite(v) for v in values):
            raise ValueError(f"{path}:{index}: non-finite CSV value")
        energies.append(values[0])
        counts.append(values[1])
        errors.append(values[2])
    return (
        np.asarray(energies, dtype=float),
        np.asarray(counts, dtype=float),
        np.asarray(errors, dtype=float),
    )


def load_manifest(manifest_path: Path) -> dict:
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = yaml.safe_load(handle)
    except OSError as exc:
        raise ValueError(f"cannot read manifest {manifest_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a YAML mapping")
    for key in ("detector", "distance_cm", "calibration_id", "references"):
        if key not in manifest:
            raise ValueError(f"manifest missing required key: {key}")
    references = manifest["references"]
    if not isinstance(references, list) or not references:
        raise ValueError("manifest references must be a non-empty list")

    base_dir = manifest_path.parent
    energy_grid = None
    prepared_refs = []
    for index, ref in enumerate(references):
        if not isinstance(ref, dict):
            raise ValueError(f"references[{index}] must be a mapping")
        for key in _REQUIRED_REF_KEYS:
            if key not in ref:
                raise ValueError(f"references[{index}] missing required key: {key}")
        csv_path = Path(str(ref["spectrum_csv"]))
        if not csv_path.is_absolute():
            csv_path = base_dir / csv_path
        energies, counts, errors = _read_spectrum_csv(csv_path)
        if energy_grid is None:
            energy_grid = energies
        elif energies.shape != energy_grid.shape or not np.allclose(
            energies, energy_grid, rtol=0.0, atol=1e-9
        ):
            raise ValueError(f"references[{index}] energy grid does not match the first spectrum")
        prepared_refs.append(
            {
                "energy_keV": ref["energy_keV"],
                "sigma_keV": ref["sigma_keV"],
                "emitted_photons": ref["emitted_photons"],
                "relative_uncertainty": ref["relative_uncertainty"],
                "net_counts": counts.tolist(),
                "errors": errors.tolist(),
            }
        )

    return {
        "detector": manifest["detector"],
        "distance_cm": manifest["distance_cm"],
        "calibration_id": manifest["calibration_id"],
        "energies": energy_grid.tolist(),
        "references": prepared_refs,
    }


def build_from_manifest(manifest_path: Path) -> dict:
    prepared = load_manifest(manifest_path)
    calibration = build_calibration(
        prepared["detector"],
        prepared["distance_cm"],
        prepared["energies"],
        prepared["references"],
        prepared["calibration_id"],
    )
    if not isinstance(calibration, dict):
        raise ValueError("build_calibration did not return a JSON object")
    calibration["validated"] = False
    return calibration


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Build an unvalidated detector response calibration JSON from a "
            "YAML manifest of monoenergetic reference spectra."
        )
    )
    parser.add_argument("manifest", type=Path, help="input YAML manifest")
    parser.add_argument("output", type=Path, help="output JSON path (must not exist)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.output.exists():
        print(f"error: output already exists: {args.output}", file=sys.stderr)
        return 1
    try:
        calibration = build_from_manifest(args.manifest)
        text = json.dumps(calibration, indent=2, allow_nan=False)
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
    except FileExistsError:
        print(f"error: output already exists: {args.output}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot write output {args.output}: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote unvalidated calibration to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
