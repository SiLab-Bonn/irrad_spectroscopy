"""Shadow-only local Compton-edge response model (plan section 3).
Slices full-spectrum input to +-8 sigma around the predicted edge before any
validation, fit or search. Compares weighted linear models (background,
+narrow, +edge, +edge+narrow) on identical bins/errors with non-negative,
fixed-centre template amplitudes; Gaussian areas are reported in counts using
the bin width. Covariance comes from the full joint normal matrix (background
included). Thresholds are provisional shadow values, not validated for
correction mode.
"""

import math
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import erfc

WINDOW_SIGMA, NEAR_EDGE_SIGMA, DEDUP_SIGMA = 8.0, 2.0, 0.5
EDGE_DELTA_CHI2, NARROW_DELTA_CHI2, MIN_SNR = 25.0, 25.0, 5.0
MARGINAL_DELTA_CHI2, MARGINAL_SNR = 12.5, 3.5
RESIDUAL_SNR, MAX_RESIDUAL_PEAKS, RESIDUAL_EXCLUDE_SIGMA = 6.0, 2, 2.5
MAX_REDUCED_CHI2, MAX_CONDITION, MIN_SIDEBAND_BINS, MIN_SIDEBAND_SPAN_SIGMA, MIN_BINS = (
    5.0,
    1e12,
    2,
    1.0,
    8,
)


class _FitError(Exception):
    pass


def _edge_template(x, edge, sigma):
    return 0.5 * erfc((x - edge) / (math.sqrt(2.0) * sigma))


def _peak_template(x, centre, sigma):
    return np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in list(value)]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value if value is None or isinstance(value, str) else str(value)


def _fit(x, y, err, edge, sigma, bin_width, peak_centres, include_edge):
    """Bounded WLS fit; returns chi2, templates and full covariance."""
    z = (x - edge) / sigma
    cols, names = [np.ones_like(x), z], ["background_at_edge", "background_slope_per_sigma"]
    kinds, centres = ["background", "background"], [None, None]
    if include_edge:
        cols.append(_edge_template(x, edge, sigma))
        names.append("edge_amplitude")
        kinds.append("edge")
        centres.append(edge)
    for centre, label in peak_centres:
        cols.append(_peak_template(x, centre, sigma))
        names.append(label)
        kinds.append("peak")
        centres.append(centre)
    design = np.column_stack(cols)
    n_params = design.shape[1]
    if x.size <= n_params:
        raise _FitError("too_few_bins")
    weighted = design / err[:, None]
    bounds = ([-np.inf, -np.inf] + [0.0] * (n_params - 2), [np.inf] * n_params)
    try:
        res = lsq_linear(weighted, y / err, bounds=bounds, method="bvls", tol=1e-10, max_iter=1000)
    except Exception as exc:  # pragma: no cover - defensive
        raise _FitError(f"solver_failed:{type(exc).__name__}") from exc
    if not res.success or not np.all(np.isfinite(res.x)):
        raise _FitError("solver_did_not_converge")
    params = res.x
    residual = y - design @ params
    chi2 = float(np.sum((residual / err) ** 2))
    dof = x.size - n_params
    reduced = chi2 / dof
    normal = weighted.T @ weighted
    try:
        condition, rank = float(np.linalg.cond(normal)), int(np.linalg.matrix_rank(normal))
    except np.linalg.LinAlgError as exc:
        raise _FitError("singular_normal_matrix") from exc
    if not math.isfinite(condition) or rank < n_params or condition > MAX_CONDITION:
        raise _FitError("ill_conditioned_design")
    cov = np.linalg.inv(normal) * max(1.0, reduced)  # background covariance included
    if not np.all(np.isfinite(cov)):
        raise _FitError("non_finite_covariance")
    param_err = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    area_scale = sigma * math.sqrt(2.0 * math.pi) / bin_width
    templates = []
    for idx in range(2, n_params):
        amp, ae = float(params[idx]), float(param_err[idx])
        peak = kinds[idx] == "peak"
        templates.append(
            {
                "name": names[idx],
                "kind": kinds[idx],
                "energy_keV": float(centres[idx]),
                "amplitude": amp,
                "amplitude_error": ae,
                "snr": amp / ae if amp > 0 and ae > 0 else 0.0,
                "area_counts": amp * area_scale if peak else None,
                "area_error_counts": ae * area_scale if peak else None,
            }
        )
    return {
        "chi2": chi2,
        "dof": int(dof),
        "reduced_chi2": float(reduced),
        "aic": float(chi2 + 2.0 * n_params),
        "condition_number": condition,
        "background": {
            "intercept_at_edge": float(params[0]),
            "slope_per_keV": float(params[1] / sigma),
        },
        "templates": templates,
        "parameter_order": names,
        "covariance": cov,
        "residual": residual,
    }


def _search_residuals(x, residual, err, sigma, existing, bin_width):
    """Matched-filter scan of a residual for missed fixed-width narrow peaks."""
    step = max(sigma / 10.0, bin_width / 4.0)
    grid = np.arange(x[0], x[-1] + 0.5 * step, step)
    if grid.size == 0 or grid.size > 20000:
        return []
    weights = 1.0 / (err**2)
    kernel = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / sigma) ** 2)
    denom = np.sum(kernel**2 * weights[None, :], axis=1)
    amp = np.where(
        denom > 0, (kernel @ (residual * weights)) / np.where(denom > 0, denom, 1.0), 0.0
    )
    snr = np.where(amp > 0, amp * np.sqrt(denom), 0.0)
    blocked = np.zeros_like(grid, dtype=bool)
    for centre in existing:
        blocked |= np.abs(grid - centre) < RESIDUAL_EXCLUDE_SIGMA * sigma
    found = []
    while len(found) < MAX_RESIDUAL_PEAKS:
        candidates = np.where((~blocked) & (snr >= RESIDUAL_SNR))[0]
        if not candidates.size:
            break
        best = candidates[np.argmax(snr[candidates])]
        centre = float(grid[best])
        found.append(
            {
                "energy_keV": centre,
                "snr": float(snr[best]),
                "amplitude_estimate": float(amp[best]),
                "source": "residual",
            }
        )
        blocked |= np.abs(grid - centre) < RESIDUAL_EXCLUDE_SIGMA * sigma
    return found


def _clean_peaks(peak_energies, x_min, x_max, sigma, edge, dropped):
    cleaned = []
    for value in list(peak_energies or []):
        if not _finite(value):
            dropped.append({"energy_keV": None, "reason": "non_finite"})
            continue
        centre = float(value)
        if centre < x_min or centre > x_max:
            dropped.append({"energy_keV": centre, "reason": "outside_region"})
        elif any(abs(centre - other[0]) < DEDUP_SIGMA * sigma for other in cleaned):
            dropped.append({"energy_keV": centre, "reason": "duplicate_within_resolution"})
        else:
            cleaned.append((centre, "expected", f"peak_expected@{centre:.3f}"))
    added = not any(abs(c - edge) < NEAR_EDGE_SIGMA * sigma for c, _, _ in cleaned)
    if added:
        cleaned.append((edge, "edge_test", f"peak_edge_test@{edge:.3f}"))
    return cleaned, added


def fit_edge_region(energies, net_counts, errors, edge_keV, sigma_keV, peak_energies):
    """Fit local edge-response models; see module docstring for conventions.
    Returns JSON-safe ``{"state", "reason", "diagnostics"}`` with ``state`` one
    of ``continuum_only``, ``peak_on_continuum``, ``no_response`` or
    ``ambiguous``. Shadow-only: never changes production results.
    """
    try:
        energies, net_counts, errors = [
            np.asarray(v, dtype=float) for v in (energies, net_counts, errors)
        ]
    except (TypeError, ValueError) as exc:
        raise ValueError("arrays must be numeric") from exc
    if any(a.ndim != 1 for a in (energies, net_counts, errors)):
        raise ValueError("energies, net_counts and errors must be one-dimensional")
    if not (energies.size == net_counts.size == errors.size):
        raise ValueError("energies, net_counts and errors must have the same length")
    if not _finite(edge_keV) or float(edge_keV) <= 0:
        raise ValueError("edge_keV must be finite and positive")
    if not _finite(sigma_keV) or float(sigma_keV) <= 0:
        raise ValueError("sigma_keV must be finite and positive")
    edge, sigma = float(edge_keV), float(sigma_keV)
    # Slice local window before validation, fitting or residual search.
    mask = np.abs(energies - edge) <= WINDOW_SIGMA * sigma
    n_total = int(energies.size)
    energies, net_counts, errors = energies[mask], net_counts[mask], errors[mask]
    diag = {
        "window_keV": [edge - WINDOW_SIGMA * sigma, edge + WINDOW_SIGMA * sigma],
        "n_bins_total": n_total,
        "n_bins_window": int(energies.size),
        "edge_keV": edge,
        "sigma_keV": sigma,
        "residual_peaks": [],
        "models": {},
        "comparisons": {},
    }

    def out(state, reason):
        return _json_safe({"state": state, "reason": reason, "diagnostics": diag})

    if energies.size < 2:
        return out("ambiguous", "insufficient_bins")
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(net_counts)):
        raise ValueError("energies and net_counts must be finite")
    if not np.all(np.isfinite(errors)) or np.any(errors <= 0):
        raise ValueError("errors must be finite and strictly positive")
    order = np.argsort(energies)
    energies, net_counts, errors = energies[order], net_counts[order], errors[order]
    if np.any(np.diff(energies) <= 0):
        raise ValueError("energies must be strictly increasing (no duplicate bins)")
    bin_width = float(np.median(np.diff(energies)))
    diag["bin_width_keV"] = bin_width
    if sigma < 0.5 * bin_width:
        return out("ambiguous", "resolution_under_sampled")
    if energies.size < MIN_BINS:
        return out("ambiguous", "insufficient_bins")
    below, above = energies < edge - 0.5 * sigma, energies > edge + 0.5 * sigma
    sb = {
        "below_bins": int(np.sum(below)),
        "above_bins": int(np.sum(above)),
        "span_below_keV": float(max(0.0, edge - energies.min())),
        "span_above_keV": float(max(0.0, energies.max() - edge)),
    }
    diag["sidebands"] = sb
    if (
        sb["below_bins"] < MIN_SIDEBAND_BINS
        or sb["above_bins"] < MIN_SIDEBAND_BINS
        or sb["span_below_keV"] < MIN_SIDEBAND_SPAN_SIGMA * sigma
        or sb["span_above_keV"] < MIN_SIDEBAND_SPAN_SIGMA * sigma
        or not (energies.min() < edge < energies.max())
    ):
        return out("ambiguous", "inadequate_sidebands")
    dropped = []
    tests, edge_peak_added = _clean_peaks(
        peak_energies, float(energies.min()), float(energies.max()), sigma, edge, dropped
    )
    fit = lambda centres, with_edge: _fit(
        energies, net_counts, errors, edge, sigma, bin_width, centres, with_edge
    )
    try:
        fit_bg, fit_edge = fit([], False), fit([], True)
    except _FitError as exc:
        return out("ambiguous", str(exc))
    residual_peaks = _search_residuals(
        energies, fit_edge["residual"], errors, sigma, [c for c, _, _ in tests], bin_width
    )
    diag["residual_peaks"] = residual_peaks
    final_tests = list(tests)
    for item in residual_peaks:
        centre = item["energy_keV"]
        if not any(abs(centre - other[0]) < DEDUP_SIGMA * sigma for other in final_tests):
            final_tests.append((centre, "residual", f"peak_residual@{centre:.3f}"))
    diag["peak_tests"] = [
        {"energy_keV": float(c), "source": s, "label": l} for c, s, l in final_tests
    ]
    diag["expected_peaks_dropped"], diag["edge_peak_test_added"] = dropped, edge_peak_added
    peak_centres = [(c, l) for c, _, l in final_tests]
    try:
        fit_peak, fit_joint = fit(peak_centres, False), fit(peak_centres, True)
    except _FitError as exc:
        return out("ambiguous", str(exc))
    fits = {
        "background": fit_bg,
        "background_plus_narrow": fit_peak,
        "background_plus_response": fit_edge,
        "background_plus_response_plus_narrow": fit_joint,
    }
    diag["models"] = {
        name: _json_safe(
            {
                k: f[k]
                for k in (
                    "chi2",
                    "dof",
                    "reduced_chi2",
                    "aic",
                    "condition_number",
                    "background",
                    "templates",
                    "parameter_order",
                    "covariance",
                )
            }
        )
        for name, f in fits.items()
    }
    # Edge evidence must come from the joint fit (edge-only is biased by nearby lines).
    joint = fit_joint["templates"]
    edge_t = [t for t in joint if t["kind"] == "edge"][0]
    peaks = [t for t in joint if t["kind"] == "peak"]
    max_peak = max(peaks, key=lambda t: t["snr"]) if peaks else None
    delta_edge = fit_peak["chi2"] - fit_joint["chi2"]
    delta_narrow = fit_edge["chi2"] - fit_joint["chi2"]
    edge_supported = bool(
        delta_edge >= EDGE_DELTA_CHI2 and edge_t["amplitude"] > 0 and edge_t["snr"] >= MIN_SNR
    )
    narrow_supported = bool(
        max_peak is not None
        and max_peak["amplitude"] > 0
        and max_peak["snr"] >= MIN_SNR
        and delta_narrow >= NARROW_DELTA_CHI2
    )
    edge_marginal = (not edge_supported) and (
        delta_edge >= MARGINAL_DELTA_CHI2 or edge_t["snr"] >= MARGINAL_SNR
    )
    narrow_marginal = (not narrow_supported) and (
        delta_narrow >= MARGINAL_DELTA_CHI2
        or (max_peak is not None and max_peak["snr"] >= MARGINAL_SNR)
    )
    names, cov = fit_joint["parameter_order"], fit_joint["covariance"]
    e_idx = names.index("edge_amplitude")
    blend_corr = 0.0
    for offset, tmpl in enumerate(joint):
        if tmpl["kind"] != "peak":
            continue
        p_idx = offset + 2
        denom = math.sqrt(max(cov[e_idx, e_idx] * cov[p_idx, p_idx], 0.0))
        if denom > 0:
            blend_corr = max(blend_corr, abs(float(cov[e_idx, p_idx])) / denom)
    best_single = min(fit_edge, fit_peak, key=lambda f: f["chi2"])
    best_fit = min(fits.values(), key=lambda f: f["chi2"])
    diag["comparisons"] = {
        "delta_chi2_edge": float(delta_edge),
        "delta_chi2_narrow": float(delta_narrow),
        "delta_chi2_narrow_no_edge": float(fit_bg["chi2"] - fit_peak["chi2"]),
        "joint_vs_best_single_delta_chi2": float(best_single["chi2"] - fit_joint["chi2"]),
        "best_model": min(fits, key=lambda name: fits[name]["chi2"]),
        "edge_amplitude": edge_t["amplitude"],
        "edge_amplitude_error": edge_t["amplitude_error"],
        "edge_snr": edge_t["snr"],
        "max_peak_snr": max_peak["snr"] if max_peak else 0.0,
        "edge_peak_blend_correlation": blend_corr,
        "edge_supported": edge_supported,
        "narrow_supported": narrow_supported,
    }
    if best_fit["reduced_chi2"] > MAX_REDUCED_CHI2:
        return out("ambiguous", "poor_fit_quality")
    if edge_supported and narrow_supported and blend_corr > 0.98:
        return out("ambiguous", "unresolved_blend")
    if edge_supported:
        if narrow_supported:
            if best_single["chi2"] - fit_joint["chi2"] < 6.0:
                return out("ambiguous", "competing_explanations")
            return out("peak_on_continuum", "response_plus_narrow_component_supported")
        if narrow_marginal:
            return out("ambiguous", "marginal_narrow_evidence")
        return out("continuum_only", "response_supported_no_significant_narrow_component")
    if edge_marginal:
        return out("ambiguous", "marginal_response_evidence")
    if narrow_supported:
        return out("no_response", "narrow_peak_only_no_response_support")
    if narrow_marginal:
        return out("ambiguous", "marginal_narrow_evidence")
    return out("no_response", "background_only")
