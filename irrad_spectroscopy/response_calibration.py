"""Stage 4 response calibration from isolated monoenergetic references.

Energies are keV bin centres (zero and negative centres are allowed); net
counts retain signed background noise; errors are per-bin counting-statistics
uncertainties and relative_uncertainty is the source normalization uncertainty.
Peaks use +/-3 sigma_keV around the nominal line.  build_calibration never
marks a calibration validated; load requires explicit validated true.
"""

import json
import math
from pathlib import Path

import numpy as np

_PEAK_CUT = 3.0
_MIN_PEAK_SIGNIFICANCE = 3.0
_MATCH_ATOL = 1e-5
_LINE_KEYS = (
    "energy_keV",
    "response",
    "errors",
    "relative_uncertainty",
    "peak_efficiency",
    "continuum_to_peak",
)


def _finite(value, name):
    if isinstance(value, (bool, str)) or value is None:
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _vector(values, name, size):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim != 1 or (size is not None and arr.size != size):
        raise ValueError(f"{name} has invalid dimensions")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _energies(values):
    arr = _vector(values, "energies_keV", None)
    if arr.size < 2 or np.any(np.diff(arr) <= 0):
        raise ValueError("energies_keV must be increasing and 1-D")
    return arr


def _line_result(energies, ref):
    counts = _vector(ref.get("net_counts"), "net_counts", energies.size)
    errors = _vector(ref.get("errors"), "errors", energies.size)
    if np.any(errors <= 0):
        raise ValueError("errors must be positive, not merely non-negative")
    nominal = _finite(ref.get("energy_keV"), "energy_keV")
    sigma = _finite(ref.get("sigma_keV"), "sigma_keV")
    emitted = _finite(ref.get("emitted_photons"), "emitted_photons")
    rel = _finite(ref.get("relative_uncertainty"), "relative_uncertainty")
    if nominal <= 0 or sigma <= 0 or emitted <= 0 or rel < 0:
        raise ValueError("invalid reference energy, width or normalization")
    mask = np.abs(energies - nominal) <= _PEAK_CUT * sigma
    if not mask.any():
        raise ValueError("reference peak does not cover any energy bin")
    peak_counts = float(np.sum(counts[mask]))
    peak_stat = float(np.sqrt(np.sum(errors[mask] ** 2)))
    if peak_counts <= 0 or peak_counts <= _MIN_PEAK_SIGNIFICANCE * peak_stat:
        raise ValueError("reference peak must be positive and significant")
    continuum_counts = float(np.sum(counts[~mask]))
    return {
        "energy_keV": nominal,
        "response": (counts / emitted).tolist(),
        "errors": (errors / emitted).tolist(),
        "relative_uncertainty": rel,
        "peak_efficiency": peak_counts / emitted,
        "continuum_to_peak": continuum_counts / peak_counts,
    }


def build_calibration(detector, distance_cm, energies, references, calibration_id):
    """Build an unvalidated calibration from isolated monoenergetic spectra."""
    if not isinstance(detector, str) or not detector.strip():
        raise ValueError("detector must be a non-empty string")
    if not isinstance(calibration_id, str) or not calibration_id.strip():
        raise ValueError("calibration_id must be a non-empty string")
    distance = _finite(distance_cm, "distance_cm")
    if distance <= 0:
        raise ValueError("distance_cm must be positive")
    grid = _energies(energies)
    if not isinstance(references, (list, tuple)) or not references:
        raise ValueError("references must be a non-empty list")
    lines, seen = [], []
    for ref in references:
        if not isinstance(ref, dict):
            raise ValueError("each reference must be a dict")
        line = _line_result(grid, ref)
        if any(abs(line["energy_keV"] - e) <= 1e-9 for e in seen):
            raise ValueError("duplicate reference energy_keV")
        seen.append(line["energy_keV"])
        lines.append(line)
    return {
        "detector": detector,
        "distance_cm": distance,
        "calibration_id": calibration_id,
        "energies_keV": grid.tolist(),
        "validated": False,
        "lines": lines,
    }


def _load_number(value, name, positive=False):
    out = _finite(value, name)
    if positive and out <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def load_calibration(path, detector, distance_cm, energies):
    """Load and validate a JSON calibration for an explicit detector/geometry."""
    if not isinstance(detector, str) or not detector.strip():
        raise ValueError("detector must be a non-empty string")
    distance = _load_number(distance_cm, "distance_cm", positive=True)
    requested = _energies(energies)
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("calibration file is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("calibration JSON must be an object")
    if data.get("validated") is not True:
        raise ValueError("calibration must be explicitly validated")
    if data.get("detector") != detector:
        raise ValueError("calibration detector does not match")
    if not isinstance(data.get("calibration_id"), str) or not data["calibration_id"].strip():
        raise ValueError("calibration_id must be a non-empty string")
    stored_distance = _load_number(data.get("distance_cm"), "distance_cm", positive=True)
    if not np.isclose(stored_distance, distance, rtol=0.0, atol=_MATCH_ATOL):
        raise ValueError("calibration distance does not match")
    try:
        stored_grid = np.asarray(data.get("energies_keV"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("energies_keV must be numeric") from exc
    if stored_grid.ndim != 1 or stored_grid.shape != requested.shape:
        raise ValueError("calibration energy grid shape does not match")
    if not np.isfinite(stored_grid).all() or np.any(np.diff(stored_grid) <= 0):
        raise ValueError("calibration energy grid is invalid")
    if not np.allclose(stored_grid, requested, rtol=0.0, atol=_MATCH_ATOL):
        raise ValueError("calibration energy grid does not match")
    lines = data.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ValueError("calibration lines must be a non-empty list")
    energies_seen = []
    for line in lines:
        if not isinstance(line, dict) or any(k not in line for k in _LINE_KEYS):
            raise ValueError("invalid calibration line")
        energy = _load_number(line["energy_keV"], "energy_keV", positive=True)
        if any(abs(energy - e) <= 1e-9 for e in energies_seen):
            raise ValueError("duplicate calibration line energy_keV")
        energies_seen.append(energy)
        response = _vector(line["response"], "response", stored_grid.size)
        line_errors = _vector(line["errors"], "errors", stored_grid.size)
        if np.any(line_errors <= 0):
            raise ValueError("line errors must be positive, not merely non-negative")
        rel = _load_number(line["relative_uncertainty"], "relative_uncertainty")
        if rel < 0:
            raise ValueError("relative_uncertainty must be non-negative")
        _load_number(line["peak_efficiency"], "peak_efficiency", positive=True)
        _load_number(line["continuum_to_peak"], "continuum_to_peak")
    return data
