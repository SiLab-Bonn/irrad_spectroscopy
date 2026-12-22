"""Global isotope-hypothesis fitting for overlapping gamma lines.

Instead of assigning each fitted peak to one isotope line at a time, all
observed peaks and all candidate isotopes are evaluated simultaneously:

    y_i  ~=  sum_k M_ik * A_k ,      A_k >= 0

where ``y_i`` is the net peak area of observed peak ``i`` and ``M_ik`` is the
expected counts per Bq of isotope ``k`` contributing to that peak (efficiency
x gamma probability x live time x spatial response, summed over lines of the
isotope near the peak energy).  Expected lines that were *not* observed are
added as zero-observation rows with a detection-limit uncertainty, so an
isotope that predicts strong missing lines is penalised automatically.

The linear system is solved with non-negative least squares (NNLS).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from irrad_spectroscopy.spatial import rectangle_factor_from_config


def solve_isotope_hypotheses(
    observed_peaks,
    candidate_isotopes,
    gamma_table,
    eff_func,
    sig_live,
    energy_range=None,
    match_tolerance_keV=1.2,
    match_tolerance_frac=0.002,
    min_relative_probability=0.0,
    min_energy=20.0,
    max_energy=3000.0,
    spatial_cfg=None,
    spatial_size=None,
    spatial_distance=None,
    spatial_offset=(0.0, 0.0),
    background_energies=None,
    background_counts=None,
    background_half_keV=2.0,
    min_significance=2.0,
    spectrum_energies=None,
    net_counts=None,
    spectrum_err=None,
    continuum_windows=(),
):
    """Solve isotope activities globally from observed peak areas.

    Parameters
    ----------
    observed_peaks : list of dict
        Each entry needs ``energy``, ``net_area`` and ``net_area_err`` (counts);
        optional ``label``.
    candidate_isotopes : iterable of str
        Isotope labels as used in the gamma table (e.g. ``252_Cf``).
    gamma_table : dict
        Result of :func:`irrad_spectroscopy.analyse._load_full_gamma_table`
        (probabilities should already be normalised to fractions).
    eff_func : callable
        Efficiency calibration function E (keV) -> efficiency.
    sig_live : float
        Live time in seconds.
    energy_range : (min, max), optional
        Measured energy range used to filter expected lines.
    spatial_cfg, spatial_size, spatial_distance, spatial_offset :
        Optional spatial response configuration and object geometry; when
        given, the response is multiplied by ``G(E)`` for the rectangle.
    background_energies, background_counts :
        Optional background spectrum used to estimate detection-limit
        uncertainties for absent lines (variance ~ background counts in the
        line window).
    spectrum_energies, net_counts, spectrum_err :
        Optional net spectrum.  Expected lines not matched to a fitted peak are
        grouped into local energy clusters and their actual measured net sums
        are used as observations instead of assuming zero, so a peak missed by
        the first fitter still contributes to the isotope hypothesis.
    continuum_windows : sequence of (low_keV, high_keV)
        Omit unmatched raw-count constraints overlapping confirmed continuum.
        Resolved narrow-line observations are retained.
    min_significance : float
        Isotopes with fitted activity below this multiple of their standard
        uncertainty are marked as not significant.

    Returns
    -------
    dict with keys ``activities`` (isotope -> dict activity/activity_err/
    significance/significant), ``model_counts`` (per observed peak),
    ``peak_contributions`` (list of dicts isotope -> counts contribution),
    ``residuals`` (per observed peak), ``chi2``, ``n_rows``, ``n_columns``.
    """
    if energy_range is not None:
        min_energy = max(min_energy, float(energy_range[0]))
        max_energy = min(max_energy, float(energy_range[1]))

    peaks = []
    for p in observed_peaks:
        try:
            e = float(p["energy"])
            y = float(p.get("net_area", 0.0))
            sy = float(
                p.get(
                    "net_area_err",
                    np.sqrt(max(y, 1.0)),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(e) and np.isfinite(y) and np.isfinite(sy)):
            continue
        sy = max(sy, 1.0)
        peaks.append({"energy": e, "net_area": y, "net_area_err": sy, "label": p.get("label")})

    isotopes = [str(iso) for iso in candidate_isotopes if str(iso) in gamma_table]
    # keep order deterministic and unique
    seen = set()
    isotopes = [iso for iso in isotopes if not (iso in seen or seen.add(iso))]
    if not peaks or not isotopes:
        return {
            "activities": {},
            "model_counts": np.zeros(len(peaks)),
            "peak_contributions": [{} for _ in peaks],
            "residuals": np.zeros(len(peaks)),
            "chi2": 0.0,
            "n_rows": 0,
            "n_columns": 0,
        }

    Eobs = np.array([p["energy"] for p in peaks], dtype=float)
    y = np.array([p["net_area"] for p in peaks], dtype=float)
    sy = np.maximum(np.array([p["net_area_err"] for p in peaks], dtype=float), 1.0)

    def line_tolerance(energy):
        return max(match_tolerance_keV, match_tolerance_frac * float(energy))

    def spatial_factor(energy):
        if (spatial_cfg is None or spatial_size is None or spatial_distance is None):
            return 1.0
        try:
            return float(
                rectangle_factor_from_config(
                    spatial_cfg,
                    spatial_size[0],
                    spatial_size[1],
                    spatial_distance,
                    energy=energy,
                    u0=spatial_offset[0],
                    v0=spatial_offset[1],
                )
            )
        except Exception:
            return 1.0

    bg_E = None if background_energies is None else np.asarray(background_energies, dtype=float)
    bg_C = None if background_counts is None else np.asarray(background_counts, dtype=float)

    def detection_limit(energy):
        if bg_E is None or bg_C is None or bg_E.size == 0 or bg_E.size != bg_C.size:
            return 3.0
        m = np.abs(bg_E - energy) <= background_half_keV
        if not np.any(m):
            return 3.0
        bkg = float(bg_C[m].sum())
        return max(3.0 * np.sqrt(max(bkg, 1.0)), 3.0)

    # Build response matrix: observed peak rows first, then clusters of
    # expected lines that were not matched to a fitted peak.
    rows = []  # (y, sigma, list of (col, response))
    for i in range(len(peaks)):
        rows.append([y[i], sy[i], []])  # list of (col, response)

    unmatched = []  # (energy, col, response) for lines not matched to a peak
    col = 0
    for iso in isotopes:
        entry = gamma_table.get(iso) or {}
        lines = []
        for e_l, p_l, key in entry.get("lines", []):
            try:
                ef = float(e_l)
                pf = float(p_l)
            except (TypeError, ValueError):
                continue
            if pf > 0 and min_energy <= ef <= max_energy:
                lines.append((ef, pf, key))
        if not lines:
            col += 1
            continue
        pmax = max(p for _, p, _ in lines)
        for ef, pf, key in lines:
            if pf < min_relative_probability * pmax:
                continue
            eff = float(eff_func(ef))
            if not np.isfinite(eff) or eff <= 0:
                eff = 1e-12
            response = eff * pf * float(sig_live) * spatial_factor(ef)
            tol = line_tolerance(ef)
            dists = np.abs(Eobs - ef)
            if dists.size and np.min(dists) <= tol:
                i_match = int(np.argmin(dists))
                rows[i_match][2].append((col, response))
            else:
                unmatched.append((ef, col, response))
        col += 1

    # Group unmatched expected lines that are close in energy into shared
    # observation clusters (an un-fitted peak can be shared by several lines).
    unmatched.sort(key=lambda x: x[0])
    clusters = []
    for ef, c_idx, response in unmatched:
        if clusters and abs(ef - clusters[-1]["energy"]) <= max(
            match_tolerance_keV, match_tolerance_frac * ef
        ):
            cl = clusters[-1]
            # response-weighted mean energy
            total_r = sum(r for _, r in cl["columns"]) + response
            cl["energy"] = (
                cl["energy"] * sum(r for _, r in cl["columns"]) + ef * response
            ) / total_r if total_r > 0 else 0.5 * (cl["energy"] + ef)
            cl["columns"].append((c_idx, response))
        else:
            clusters.append({"energy": ef, "columns": [(c_idx, response)]})

    spec_E = None if spectrum_energies is None else np.asarray(spectrum_energies, dtype=float)
    spec_net = None if net_counts is None else np.asarray(net_counts, dtype=float)
    spec_err = None if spectrum_err is None else np.asarray(spectrum_err, dtype=float)
    have_spectrum = (
        spec_E is not None
        and spec_net is not None
        and spec_err is not None
        and spec_E.size
        and spec_E.size == spec_net.size == spec_err.size
    )

    cluster_rows = []
    for cl in clusters:
        ef = float(cl["energy"])
        if any(lo - background_half_keV <= ef <= hi + background_half_keV
               for lo, hi in continuum_windows):
            # Neither a raw continuum sum nor a precise zero measures a line.
            continue
        if have_spectrum:
            m = np.abs(spec_E - ef) <= background_half_keV
            if np.any(m):
                y_cl = float(np.sum(spec_net[m]))
                var_cl = float(np.sum(np.maximum(spec_err[m], 1.0) ** 2))
                s_cl = max(float(np.sqrt(max(var_cl, 1.0))), 1.0)
            else:
                y_cl, s_cl = 0.0, detection_limit(ef)
        else:
            y_cl, s_cl = 0.0, detection_limit(ef)
        cluster_rows.append((y_cl, s_cl, cl["columns"]))

    n_rows = len(rows) + len(cluster_rows)
    n_cols = len(isotopes)
    M = np.zeros((n_rows, n_cols), dtype=float)
    yy = np.zeros(n_rows, dtype=float)
    ss = np.ones(n_rows, dtype=float)
    for i in range(len(peaks)):
        yy[i] = rows[i][0]
        ss[i] = rows[i][1]
        for c, r in rows[i][2]:
            M[i, c] += r
    for j, (y_cl, s_cl, cols) in enumerate(cluster_rows):
        ri = len(peaks) + j
        yy[ri] = y_cl
        ss[ri] = s_cl
        for c, r in cols:
            M[ri, c] += r

    # Weighted non-negative least squares with column scaling for numerical
    # stability.
    A = M / ss[:, None]
    b = yy / ss
    col_scale = np.linalg.norm(A, axis=0)
    col_scale[col_scale <= 0] = 1.0
    A_scaled = A / col_scale[None, :]
    try:
        x_scaled, _ = nnls(A_scaled, b, maxiter=max(1000, 10 * n_cols))
        sol = x_scaled / col_scale
    except Exception:
        sol = np.zeros(n_cols)

    # Rough parameter uncertainties from the linear covariance (unscaled by
    # reduced chi2 because the model intentionally leaves unexplained peaks).
    try:
        cov_scaled = np.linalg.pinv(A_scaled.T @ A_scaled)
        perr = np.sqrt(np.maximum(np.diag(cov_scaled), 0.0)) / col_scale
    except Exception:
        perr = np.full(n_cols, np.inf)

    activities = {}
    for ci, iso in enumerate(isotopes):
        act = float(sol[ci])
        err = float(perr[ci]) if np.isfinite(perr[ci]) else np.inf
        sig = act / err if (err > 0 and np.isfinite(err)) else (np.inf if act > 0 else 0.0)
        activities[iso] = {
            "activity": act,
            "activity_err": err,
            "significance": sig,
            "significant": bool(act > 0 and sig >= min_significance),
        }

    model_counts = M[: len(peaks)] @ sol
    residuals = y - model_counts
    peak_contributions = []
    for i in range(len(peaks)):
        contrib = {}
        for ci, iso in enumerate(isotopes):
            val = float(M[i, ci] * sol[ci])
            if val > 0:
                contrib[iso] = val
        peak_contributions.append(contrib)
    chi2 = float(np.sum((residuals / sy) ** 2))

    return {
        "activities": activities,
        "model_counts": model_counts,
        "peak_contributions": peak_contributions,
        "residuals": residuals,
        "chi2": chi2,
        "n_rows": n_rows,
        "n_columns": n_cols,
        "isotopes": isotopes,
    }
