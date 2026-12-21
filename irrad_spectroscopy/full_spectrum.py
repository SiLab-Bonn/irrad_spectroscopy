"""Simultaneous full-spectrum NNLS fit using an absolute detector response."""

import math
import numpy as np
from scipy.optimize import nnls

_MATCH_KEV = 0.05
_MAX_ITER = 20
_COND_LIMIT = 1e12


def _rejected(reason, chi2_red=None):
    out = {"status": "rejected", "reason": str(reason), "activities": {}}
    if chi2_red is not None and math.isfinite(float(chi2_red)):
        out["chi2_red"] = float(chi2_red)
    return out


def _vector(values, name, size):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size != size or not np.isfinite(arr).all():
        raise ValueError(f"{name} has invalid or non-finite values")
    return arr


def _calibration(calibration, size):
    if not isinstance(calibration, dict) or not isinstance(calibration.get("lines"), list):
        raise ValueError("calibration lines missing")
    parsed = []
    for raw in calibration["lines"]:
        if not isinstance(raw, dict):
            raise ValueError("calibration line must be an object")
        try:
            energy, rel = float(raw["energy_keV"]), float(raw["relative_uncertainty"])
            response = _vector(raw["response"], "response", size)
            errors = _vector(raw["errors"], "errors", size)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid calibration line: {exc}") from exc
        if (
            not math.isfinite(energy)
            or energy <= 0
            or not math.isfinite(rel)
            or rel < 0
            or np.any(errors <= 0)
        ):
            raise ValueError("invalid calibration line energy or uncertainty")
        parsed.append((energy, response, errors, rel))
    if not parsed:
        raise ValueError("calibration has no lines")
    return parsed


def _solve(design, data, sigma):
    weighted = design / sigma[:, None]
    scales = np.linalg.norm(weighted, axis=0)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("singular design matrix: zero column")
    matrix = weighted / scales
    try:
        singular = np.linalg.svd(matrix, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular design matrix") from exc
    cutoff = max(matrix.shape) * np.finfo(float).eps * singular[0]
    if singular[0] <= 0 or singular[-1] <= cutoff or singular[0] / singular[-1] > _COND_LIMIT:
        raise ValueError("singular or ill-conditioned design matrix")
    try:
        normalized, _ = nnls(matrix, data / sigma, maxiter=max(1000, 10 * design.shape[1]))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError("NNLS fit failed") from exc
    coef = normalized / scales
    if not np.isfinite(coef).all():
        raise ValueError("NNLS returned non-finite parameters")
    return coef, weighted


def fit_full_spectrum(
    energies, net_counts, errors, live_time, isotopes, gamma_table, calibration, config
):
    """Fit all isotope activities jointly with a nuisance linear background."""
    config = config or {}
    try:
        energy, counts, err = (np.asarray(v, dtype=float) for v in (energies, net_counts, errors))
    except (TypeError, ValueError):
        return _rejected("invalid input arrays")
    if energy.ndim != 1 or counts.ndim != 1 or err.ndim != 1:
        return _rejected("input arrays must be one-dimensional")
    size = energy.size
    if size == 0 or counts.size != size or err.size != size:
        return _rejected("input arrays must have equal non-zero length")
    if not (np.isfinite(energy).all() and np.isfinite(counts).all() and np.isfinite(err).all()):
        return _rejected("non-finite input data")
    if np.any(err <= 0):
        return _rejected("input errors must be positive")
    if np.any(np.diff(energy) <= 0):
        return _rejected("energy grid must be strictly increasing")
    try:
        live = float(live_time)
    except (TypeError, ValueError):
        return _rejected("invalid live time")
    if not math.isfinite(live) or live <= 0:
        return _rejected("invalid live time")
    if not isinstance(isotopes, (list, tuple)) or not isotopes:
        return _rejected("no isotopes requested")
    names = [str(iso) for iso in isotopes]
    if len(set(names)) != len(names) or not isinstance(gamma_table, dict):
        return _rejected("invalid gamma table or duplicate isotope requested")
    try:
        cal_lines = _calibration(calibration, size)
    except ValueError as exc:
        return _rejected(f"invalid calibration: {exc}")
    columns, line_infos = [], []
    for iso in names:
        entry = gamma_table.get(iso)
        if not isinstance(entry, dict) or not entry.get("lines"):
            return _rejected(f"gamma table has no lines for {iso}")
        column, info = np.zeros(size), []
        for triple in entry["lines"]:
            try:
                line_energy, probability = float(triple[0]), float(triple[1])
            except (TypeError, ValueError):
                return _rejected(f"invalid gamma line for {iso}")
            if not (math.isfinite(line_energy) and line_energy > 0):
                return _rejected(f"invalid gamma energy for {iso}")
            if not math.isfinite(probability) or probability < 0:
                return _rejected(f"invalid gamma probability for {iso}")
            if probability == 0:
                continue
            matches = [
                idx
                for idx, (e, _r, _e, _u) in enumerate(cal_lines)
                if abs(e - line_energy) <= _MATCH_KEV + 1e-12
            ]
            if not matches:
                return _rejected(f"incomplete calibration: no match for {iso} at {line_energy} keV")
            if len(matches) > 1:
                return _rejected(
                    f"ambiguous calibration: multiple matches for {iso} at {line_energy} keV"
                )
            _ce, response, cal_err, rel = cal_lines[matches[0]]
            column += probability * response * live
            info.append((probability, response, cal_err, rel))
        if not info:
            return _rejected(f"no positive-probability lines for {iso}")
        if not np.isfinite(column).all():
            return _rejected(f"non-finite model column for {iso}")
        columns.append(column)
        line_infos.append(info)
    design_iso = np.column_stack(columns)
    u = (energy - energy.min()) / (energy.max() - energy.min())
    design = np.column_stack([design_iso, 1.0 - u, u])
    n_iso, n_param = len(names), design.shape[1]
    if size <= n_param:
        return _rejected("singular fit: insufficient degrees of freedom")
    sigma, base_var = err.copy(), err * err
    coef = weighted = None
    converged = False
    try:
        for _ in range(_MAX_ITER):
            coef, weighted = _solve(design, counts, sigma)
            model_var = np.zeros(size)
            for j, info in enumerate(line_infos):
                scale = float(coef[j]) * live
                for probability, response, cal_err, rel in info:
                    factor = scale * probability
                    # Reference source normalization is common across bins,
                    # not independent per-channel noise. Account for it once
                    # in activity uncertainty, not in chi-square weights.
                    model_var += (factor * cal_err) ** 2
            updated = np.sqrt(base_var + model_var)
            if not np.isfinite(updated).all() or np.any(updated <= 0):
                return _rejected("non-finite bin uncertainties")
            if np.allclose(updated, sigma, rtol=1e-7, atol=0.0):
                sigma, converged = updated, True
                break
            sigma = updated
        if not converged:
            return _rejected("IRLS did not converge")
        weighted = design / sigma[:, None]
    except ValueError as exc:
        return _rejected(str(exc))
    try:
        covariance = np.linalg.inv(weighted.T @ weighted)
    except np.linalg.LinAlgError:
        return _rejected("singular covariance matrix")
    if not np.isfinite(covariance).all():
        return _rejected("non-finite covariance matrix")
    minimum = float(config.get("min_significance", 3.0))
    if not math.isfinite(minimum) or minimum <= 0:
        minimum = 3.0
    fitted, weak = {}, []
    for j, iso in enumerate(names):
        activity, variance = float(coef[j]), float(covariance[j, j])
        if not math.isfinite(activity) or not math.isfinite(variance) or variance < -1e-12:
            return _rejected(f"invalid covariance or activity for {iso}")
        weight_sum = sys_sum = 0.0
        for probability, response, _cal_err, rel in line_infos[j]:
            weight = probability * float(np.linalg.norm(response))
            weight_sum += weight
            sys_sum += weight * rel
        # Conservative when normalizations may be correlated across lines.
        rel_sys = max((info[3] for info in line_infos[j]), default=0.0)
        total_var = max(variance, 0.0) + (rel_sys * abs(activity)) ** 2
        activity_err = math.sqrt(max(total_var, 0.0))
        if not math.isfinite(activity_err):
            return _rejected(f"non-finite activity uncertainty for {iso}")
        sig = activity / activity_err if activity_err > 0 else 0.0
        significant = bool(activity > 0 and sig >= minimum)
        fitted[iso] = {
            "activity": activity,
            "activity_err": float(activity_err),
            "significant": significant,
        }
        if not significant:
            weak.append(iso)
    residual = counts - design @ coef
    chi2_red = float(np.sum((residual / sigma) ** 2)) / (size - n_param)
    if not math.isfinite(chi2_red):
        return _rejected("non-finite reduced chi2")
    max_chi2 = float(config.get("max_chi2_red", 2.0))
    if not math.isfinite(max_chi2) or max_chi2 <= 0:
        max_chi2 = 2.0
    if chi2_red > max_chi2:
        return _rejected(f"reduced chi2 {chi2_red:.4g} exceeds {max_chi2:.4g}", chi2_red)
    if weak:
        return _rejected(f"weak isotope fit below {minimum:g} sigma: {', '.join(weak)}", chi2_red)
    return {
        "status": "accepted",
        "reason": "full-spectrum fit consistent",
        "activities": fitted,
        "chi2_red": float(chi2_red),
    }
