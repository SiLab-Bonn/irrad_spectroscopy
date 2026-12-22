"""Core analysis functions for gamma spectroscopy."""

import os
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from irrad_spectroscopy.compton import review_compton_features
from irrad_spectroscopy.compton_response import review_detector_response
from irrad_spectroscopy.response_decisions import response_decisions
from irrad_spectroscopy.response_estimation import apply_local_decisions, calibrated_estimate
from irrad_spectroscopy.config import DEFAULT_CONFIG, get_config
from irrad_spectroscopy.hypothesis import solve_isotope_hypotheses
from irrad_spectroscopy.physics import calculate_activity_and_dose, combine_mda_bq, gamma_dose_rate
from irrad_spectroscopy.report import generate_peak_report
from irrad_spectroscopy.spec_utils import (
    detect_detector,
    detector_mismatch,
    find_background_near,
    find_best_calibration,
    find_spe_files,
    get_calibration_date,
    get_isotope_info,
    get_measurement_date,
    read_gcal,
    read_sample_distance,
    read_sample_mass,
    read_metadata_reference_paths,
    read_geff,
    read_spe,
    rough_calibration_from_peaks,
)
from irrad_spectroscopy.spatial import (
    configured_rectangle_factors,
    rectangle_factor_from_config,
    spatial_models_from_config,
    spatial_section_for_detector,
)
from irrad_spectroscopy.spectroscopy import (
    fit_peak,
    interpolate_bkg,
    subtract_background,
)
from irrad_spectroscopy.strlschv import check_strlschv, strlschv_sum_error

# Default lists kept as module constants for backwards compatibility.  The
# active values are read from the config (see ``config.py`` / ``--config``).
NATURAL_BACKGROUND = dict(DEFAULT_CONFIG["isotopes"]["natural_background"])

# Common natural background / X-ray lines used only to avoid misidentifying
# residual background peaks as sample isotopes during auto-identification.
NATURAL_BACKGROUND_LINES = dict(
    DEFAULT_CONFIG["isotopes"]["natural_background_lines"]
)

DEFAULT_ISOTOPES = [
    "48_V",
    "40_K",
    "137_Cs",
    "214_Bi",
    "214_Pb",
    "208_Tl",
    "22_Na",
    "54_Mn",
    "60_Co",
    "65_Zn",
    "59_Fe",
    "56_Co",
    "57_Co",
    "58_Co",
    "85_Sr",
    "108m_Ag",
    "110m_Ag",
    "134_Cs",
    "7_Be",
    "79_Kr",
    "82_Br",
    "122_Sb",
]  # kept for backwards compatibility; active default is config isotopes.search


def background_consistency_warning(sig_counts, bg_scaled, ratio_min=0.67, ratio_max=1.5):
    """Return (warning_or_none, median_ratio) for signal vs scaled background.

    The median of per-channel ``signal / scaled background`` is robust against
    sharp sample peaks.  Channels where either value is zero/non-finite are
    ignored.
    """
    if sig_counts is None or bg_scaled is None:
        return None, None
    sig_arr = np.asarray(sig_counts, dtype=float)
    bg_arr = np.asarray(bg_scaled, dtype=float)
    if sig_arr.shape != bg_arr.shape or sig_arr.size == 0:
        return None, None
    mask = (
        np.isfinite(sig_arr)
        & np.isfinite(bg_arr)
        & (sig_arr > 0)
        & (bg_arr > 0)
    )
    if not np.any(mask):
        return None, None
    ratio = float(np.median(sig_arr[mask] / bg_arr[mask]))
    if ratio < ratio_min or ratio > ratio_max:
        warning = (
            f"Scaled background differs strongly from signal: median count "
            f"ratio signal/background = {ratio:.2f} (expected roughly 1 in "
            f"peak-free continuum). Check detector, background selection and "
            f"sample self-absorption/Compton contribution."
        )
        return warning, ratio
    return None, ratio


def is_background_dominated_peak(
    mu,
    sigma,
    sig_energies,
    sig_counts,
    bg_scaled,
    factor=None,
):
    """Check whether a peak is just a residual background line.

    True if the scaled background has a significant local peak within the
    detector resolution of ``mu`` and the signal peak height is not more than
    ``factor`` times the background peak height.
    """
    if bg_scaled is None:
        return False
    cfg = get_config().get("background_filter", {})
    if factor is None:
        factor = cfg.get("max_signal_ratio", 1.5)
    sigma_window = cfg.get("sigma_window", 3.0)
    min_window = cfg.get("min_window_keV", 1.5)
    prom_sigma = cfg.get("prominence_sigma", 3.0)
    sideband_sigma = cfg.get("sideband_sigma", 6.0)
    sideband_min = cfg.get("sideband_min_keV", 4.0)

    E = np.asarray(sig_energies, dtype=float)
    sig = np.asarray(sig_counts, dtype=float)
    bg = np.asarray(bg_scaled, dtype=float)
    sigma = max(abs(float(sigma)), 0.3)
    win_half = max(sigma_window * sigma, min_window)
    m = np.abs(E - mu) <= win_half
    if not np.any(m):
        return False

    bg_win = bg[m]
    idx_local = int(np.argmax(bg_win))
    bg_peak = float(bg_win[idx_local])
    e_bg = float(E[m][idx_local])

    side = (np.abs(E - mu) > win_half) & (
        np.abs(E - mu) <= max(sideband_sigma * sigma, sideband_min)
    )
    baseline = float(np.median(bg[side])) if np.any(side) else 0.0
    prominence = bg_peak - baseline
    noise = np.sqrt(max(bg_peak, baseline, 1.0))
    if prominence < prom_sigma * noise:
        return False

    ms = np.abs(E - e_bg) <= max(2.0 * sigma, 1.0)
    if not np.any(ms):
        return False
    sig_peak = float(sig[ms].max())
    return sig_peak <= factor * bg_peak


def filter_background_dominated_peaks(
    found_peaks, sig_energies, sig_counts, bg_scaled, factor=None
):
    """Split fitted peaks into kept and background-dominated (hidden) peaks."""
    kept = {}
    hidden = []
    for name, pk in found_peaks.items():
        popt = pk["peak_fit"]["popt"]
        mu, sigma = float(popt[0]), abs(float(popt[1]))
        if is_background_dominated_peak(
            mu, sigma, sig_energies, sig_counts, bg_scaled, factor=factor
        ):
            hidden.append({"name": name, "energy": round(mu, 2)})
        else:
            kept[name] = pk
    return kept, hidden


def filter_background_unassigned(
    unassigned, sig_energies, sig_counts, bg_scaled, factor=None
):
    return [
        p
        for p in unassigned
        if not is_background_dominated_peak(
            p["energy"],
            p.get("sigma", get_config().get("fitting", {}).get("sigma_keV", 0.65)),
            sig_energies,
            sig_counts,
            bg_scaled,
            factor=factor,
        )
    ]


def collect_expected_peaks(isotope_labels=None):
    """Collect expected peak energies from isotope database and natural background.

    Parameters
    ----------
    isotope_labels : list of str, optional
        Isotope labels to search for. If None, uses DEFAULT_ISOTOPES.

    Returns
    -------
    dict
        Dictionary mapping peak names to energies (keV)
    """
    cfg = get_config().get("isotopes", {})
    if isotope_labels is None:
        isotope_labels = cfg.get("search", DEFAULT_ISOTOPES)

    expected_peaks = {}
    for iso_label in isotope_labels:
        try:
            iso_lines = get_isotope_info(iso_filter=iso_label, info="lines")
            expected_peaks.update(iso_lines)
        except ValueError:
            pass

    # Add natural background isotopes
    for name, energy in cfg.get("natural_background", NATURAL_BACKGROUND).items():
        if name not in expected_peaks:
            expected_peaks[name] = energy

    return expected_peaks


_FULL_GAMMA_TABLE = None


def _load_full_gamma_table():
    """Load the complete gamma table grouped by isotope.

    Returns a dict: isotope_label -> {'lines': [(energy, probability, key)],
    'half_life': seconds or None}.
    """
    global _FULL_GAMMA_TABLE
    if _FULL_GAMMA_TABLE is not None:
        return _FULL_GAMMA_TABLE

    lines = get_isotope_info(info="lines")
    probs = get_isotope_info(info="probability")
    half_lives = get_isotope_info(info="half_life")
    table = {}
    for key, energy in lines.items():
        iso = key.rsplit("_", 1)[0]
        entry = table.setdefault(
            iso, {"lines": [], "half_life": half_lives.get(iso)}
        )
        try:
            prob = float(probs.get(key, 0.0))
        except (TypeError, ValueError):
            prob = 0.0
        entry["lines"].append((float(energy), prob, key))
    _FULL_GAMMA_TABLE = table
    return table


_XRAY_LINES = None
_XRAY_BY_ELEMENT = None


def _load_xray_lines():
    """Load X-ray emission lines from the bundled x-ray table.

    Returns a list of dicts with element, shell transition (e.g. ``Kα1``) and
    energy in keV. Source table: ``tables/xray_table.yaml`` (Harvard JPNM
    X-ray emission energies).
    """
    global _XRAY_LINES, _XRAY_BY_ELEMENT
    if _XRAY_LINES is not None:
        return _XRAY_LINES
    from irrad_spectroscopy import element_table, xray_table

    # Exclude elements that do not occur in normal shielding/construction
    # materials (radioactive or purely synthetic elements) to avoid absurd
    # matches such as At/Rn/Po fluorescence.
    z_map = element_table.get("Z", {})
    excluded_z = {43, 61, 84, 85, 86, 87, 88, 89, 91}

    lines = []
    for key, value in (xray_table.get("xrays") or {}).items():
        try:
            energy = float(value)
        except (TypeError, ValueError):
            continue
        parts = key.split("_")
        element = parts[0]
        z = z_map.get(element)
        if z is None or z > 92 or z in excluded_z:
            continue
        if len(parts) >= 3:
            shell = parts[1]
            sub = "".join(parts[2:])
            sub = sub.replace("a", "α").replace("b", "β").replace("g", "γ")
            transition = f"{shell}{sub}"
        else:
            transition = "_".join(parts[1:]) or "X"
        lines.append(
            {
                "element": element,
                "transition": transition,
                "shell": transition[:1],
                "energy": energy,
                "key": key,
            }
        )
    _XRAY_LINES = lines
    by_el = {}
    for line in lines:
        by_el.setdefault(line["element"], []).append(line)
    _XRAY_BY_ELEMENT = by_el
    return _XRAY_LINES


def match_xray_lines(energy, max_matches=12):
    """Return X-ray fluorescence lines near ``energy`` (keV).

    Uses the same energy tolerance as gamma-line matching; the result is
    sorted by distance to the observed peak energy.
    """
    if _XRAY_LINES is None:
        _load_xray_lines()
    cfg = get_config().get("auto_identify", {})
    tol = max(
        cfg.get("match_tolerance_keV", 0.8),
        cfg.get("match_tolerance_frac", 0.0008) * float(energy),
    )
    matches = []
    for line in _XRAY_LINES:
        delta = float(energy) - line["energy"]
        if abs(delta) <= tol:
            matches.append(
                {
                    "element": line["element"],
                    "transition": line["transition"],
                    "line_energy": round(line["energy"], 4),
                    "delta_keV": round(delta, 3),
                }
            )
    matches.sort(key=lambda m: abs(m["delta_keV"]))
    return matches[:max_matches]


def identify_xray_fluorescence(energy, line_present=None, max_candidates=4):
    """Match an observed peak to X-ray fluorescence lines with co-line checks.

    ``line_present(line_energy)`` is an optional callable that reports whether
    another line of the same element (e.g. Pb Kα2 or Pb Kβ1) is visible in the
    spectrum. Candidates with corroborating sibling lines are ranked first.
    """
    matches = match_xray_lines(energy)
    if not matches:
        return []
    if _XRAY_BY_ELEMENT is None:
        _load_xray_lines()

    out = []
    seen = set()
    for m in matches:
        element = m["element"]
        transition = m["transition"]
        if (element, transition) in seen:
            continue
        seen.add((element, transition))
        siblings = [
            ln
            for ln in _XRAY_BY_ELEMENT.get(element, [])
            if ln["shell"] == transition[:1] and ln["transition"] != transition
        ]
        present = []
        absent = []
        for ln in siblings:
            if line_present is None:
                continue
            try:
                ok = bool(line_present(ln["energy"]))
            except Exception:
                ok = False
            if ok:
                present.append(round(ln["energy"], 2))
            else:
                absent.append(round(ln["energy"], 2))
        n_sib = len(present)
        if line_present is None:
            confidence = "unverified"
        elif n_sib >= 1:
            confidence = "strong" if n_sib >= 2 else "likely"
        else:
            confidence = "tentative"
        out.append(
            {
                "name": f"{element} {transition}",
                "element": element,
                "transition": transition,
                "line_energy": m["line_energy"],
                "delta_keV": m["delta_keV"],
                "n_corroborating": n_sib,
                "n_expected": len(siblings),
                "corroborating_energies": present,
                "absent_energies": absent,
                "confidence": confidence,
            }
        )
    out.sort(
        key=lambda c: (
            -c["n_corroborating"],
            abs(c["delta_keV"]),
        )
    )
    return out[:max_candidates]


def find_unassigned_peaks(
    sig_energies,
    sig_counts,
    bg_scaled,
    net_counts,
    found_peaks,
    min_significance=None,
    sigma_keV=None,
    min_energy=None,
):
    """Search the net spectrum for significant peaks not covered by fitted peaks.

    Returns a list of dicts with energy, net_area, significance and fit info.
    """
    cfg = get_config()
    ai_cfg = cfg.get("auto_identify", {})
    if min_significance is None:
        min_significance = ai_cfg.get("min_significance", 4.0)
    if sigma_keV is None:
        sigma_keV = cfg.get("fitting", {}).get("sigma_keV", 0.65)
    if min_energy is None:
        min_energy = ai_cfg.get("min_energy_keV", 20.0)
    E = np.asarray(sig_energies, dtype=float)
    net = np.asarray(net_counts, dtype=float)
    sig = np.asarray(sig_counts, dtype=float)
    bg = (
        np.asarray(bg_scaled, dtype=float)
        if bg_scaled is not None
        else np.zeros_like(net)
    )
    if len(E) < 10:
        return []

    step = float(np.median(np.diff(E)))
    if step <= 0:
        return []

    # Smooth over roughly one sigma so weak peaks stand out from bin noise.
    w = max(3, int(round(sigma_keV / step)) | 1)
    sm = uniform_filter1d(net, size=w)
    noise = np.sqrt(np.maximum(sig + bg, 1.0))
    noise_sm = uniform_filter1d(noise, size=w) / np.sqrt(w)
    # Exclude regions already explained by fitted peaks.
    excluded = []
    for pk in found_peaks.values():
        popt = pk["peak_fit"]["popt"]
        mu, sigma = float(popt[0]), abs(float(popt[1]))
        excluded.append((mu - max(3 * sigma, 1.5), mu + max(3 * sigma, 1.5)))

    idx, _ = find_peaks(
        sm,
        distance=max(2, int(3 * sigma_keV / step)),
        prominence=0,
    )

    candidates = []
    yerr_unassigned = np.sqrt(np.maximum(sig + bg, 1.0))
    prefilter_sigma = max(abs(sigma_keV), 0.3)
    for j in idx:
        if E[j] < min_energy:
            continue
        if any(lo <= E[j] <= hi for lo, hi in excluded):
            continue
        if sm[j] < 2.5 * noise_sm[j]:
            continue
        # Cheap local pre-significance check before running a full curve fit.
        m_pre = np.abs(E - E[j]) <= max(2.0 * prefilter_sigma, 1.0)
        if not np.any(m_pre):
            continue
        s_pre = float(sig[m_pre].sum())
        b_pre = float(bg[m_pre].sum())
        sig_pre = (s_pre - b_pre) / np.sqrt(max(s_pre + b_pre, 1.0))
        if sig_pre < 0.7 * min_significance:
            continue
        mu_est = float(E[j])
        result = fit_peak(E, net, mu_est, sigma_keV, 0.0, yerr=yerr_unassigned)
        if result is None:
            continue
        mu, sigma, height = result["popt"]
        mu, sigma, height = float(mu), abs(float(sigma)), float(height)
        if abs(mu - mu_est) > 2.0 or height <= 0:
            continue
        local_step = float(np.interp(mu, E[:-1], np.diff(E)))
        if local_step <= 0:
            continue
        net_area = height * sigma * np.sqrt(2 * np.pi) / local_step
        m = (E >= mu - 2 * sigma) & (E <= mu + 2 * sigma)
        if not np.any(m):
            continue
        s_sum = float(sig[m].sum())
        b_sum = float(bg[m].sum())
        net_excess = s_sum - b_sum
        net_area_err = np.sqrt(max(s_sum + b_sum, 1.0))
        significance = (
            net_excess / net_area_err if net_area_err > 0 else 0.0
        )
        if significance < min_significance or net_area <= 0:
            continue
        if any(abs(mu - c["energy"]) < 3.0 for c in candidates):
            continue
        bkg_popt = result.get("background", {}).get("popt", [0.0, 0.0])
        energy_val = round(mu, 2)
        bkg_slope = float(bkg_popt[0])
        bkg_level = float(bkg_slope * energy_val + bkg_popt[1])
        int_lims = result.get("int_lims", (mu - 3 * sigma, mu + 3 * sigma))
        candidates.append(
            {
                "energy": energy_val,
                "sigma": round(sigma, 3),
                "height": round(height, 1),
                "net_area": round(net_area, 1),
                "net_area_err": round(net_area_err, 1),
                "significance": round(significance, 1),
                "sigma_at_bound": bool(result.get("sigma_at_bound", False)),
                "chi2_red": round(float(result.get("chi2_red", 0.0)), 2),
                "int_lims": [round(float(int_lims[0]), 2), round(float(int_lims[1]), 2)],
                "bkg_slope": round(bkg_slope, 8),
                "bkg_level": round(bkg_level, 3),
            }
        )

    return candidates


def identify_unassigned_peaks(
    unassigned,
    sig_energies,
    sig_counts,
    bg_scaled,
    found_peaks,
    max_candidates=None,
    continuum_windows=(),
):
    """Match unassigned peak energies against the full gamma table.

    Candidates are ranked using line probability and corroborating co-lines
    (other gamma lines of the same isotope that are also visible in the
    spectrum). Returns the unassigned list enriched with a 'candidates' key.
    """
    cfg = get_config()
    ai_cfg = cfg.get("auto_identify", {})
    tol_min = ai_cfg.get("match_tolerance_keV", 0.8)
    tol_frac = ai_cfg.get("match_tolerance_frac", 0.0008)
    corr_prob_min = ai_cfg.get("corroboration_probability_min", 0.02)
    corr_frac = ai_cfg.get("corroboration_fraction", 0.1)
    sl_prob_min = ai_cfg.get("single_line_probability_min", 0.05)
    sl_min_sig = ai_cfg.get("single_line_min_significance", 10.0)
    sl_tol_kev = ai_cfg.get("single_line_tolerance_keV", 0.5)
    sl_tol_frac = ai_cfg.get("single_line_tolerance_frac", 0.0005)
    if max_candidates is None:
        max_candidates = ai_cfg.get("max_candidates", 5)
    nat_lines = cfg.get("isotopes", {}).get(
        "natural_background_lines", NATURAL_BACKGROUND_LINES
    )
    table = _load_full_gamma_table()
    E = np.asarray(sig_energies, dtype=float)
    sig = np.asarray(sig_counts, dtype=float)
    bg = (
        np.asarray(bg_scaled, dtype=float)
        if bg_scaled is not None
        else np.zeros_like(sig)
    )

    fitted = [
        (float(pk["peak_fit"]["popt"][0]), abs(float(pk["peak_fit"]["popt"][1])))
        for pk in found_peaks.values()
    ]
    unassigned_energies = [p["energy"] for p in unassigned]

    def tolerance(energy):
        return max(tol_min, tol_frac * energy)

    def line_present(line_energy, own_energy):
        tol = tolerance(line_energy)
        for mu, _sig in fitted:
            if abs(mu - line_energy) <= tol:
                return True
        for e in unassigned_energies:
            if abs(e - own_energy) < 0.5:
                continue
            if abs(e - line_energy) <= tol:
                return True
        if any(lo - tol <= line_energy <= hi + tol for lo, hi in continuum_windows):
            return False
        m = np.abs(E - line_energy) <= tol
        if not np.any(m):
            return False
        # Require an actual peak-like local excess, not just a positive sum
        # over a window (which is easily faked by continuum fluctuations).
        excess = sig[m] - bg[m]
        noise = np.sqrt(np.maximum(sig[m] + bg[m], 1.0))
        if excess.size == 0:
            return False
        j = int(np.argmax(excess))
        return bool(excess[j] > 3.0 * noise[j] and excess[j] > 0)

    enriched = []
    for peak in unassigned:
        e0 = float(peak["energy"])
        tol0 = tolerance(e0)

        # X-ray fluorescence lines (e.g. Pb/Bi K-alpha from shielding) often
        # fall in the low-energy region of a gamma spectrum and can look like
        # weak sample lines. Check them against the bundled X-ray table using
        # sibling lines (K-alpha / K-beta) as corroboration.
        xray_candidates = identify_xray_fluorescence(
            e0,
            line_present=lambda le: line_present(le, e0),
        )

        # Mark residual natural-background lines instead of proposing
        # a sample isotope for them.
        nat_label = None
        for nat_e, label in nat_lines.items():
            if abs(float(nat_e) - e0) <= tolerance(float(nat_e)):
                nat_label = label
                break
        if nat_label is not None:
            peak = dict(peak)
            peak["natural_background"] = nat_label
            peak["candidates"] = []
            if xray_candidates:
                peak["xray_candidates"] = xray_candidates
            enriched.append(peak)
            continue

        candidates = []
        for iso, entry in table.items():
            matched = None
            for le, prob, key in entry["lines"]:
                if abs(le - e0) <= tol0:
                    if matched is None or prob > matched[1]:
                        matched = (le, prob, key)
            if matched is None or matched[1] <= 0:
                continue
            le, prob, key = matched

            # Important co-lines: strong relative to the matched line.
            imp_thresh = max(corr_prob_min, corr_frac * prob)
            others = sorted(
                [x for x in entry["lines"] if x[2] != key and x[1] >= imp_thresh],
                key=lambda x: -x[1],
            )[:8]
            present = []
            absent = []
            for oe, oprob, _okey in others:
                if line_present(oe, e0):
                    present.append(round(oe, 2))
                else:
                    absent.append(round(oe, 2))

            n_present = len(present)
            n_expected = len(others)
            energy_residual = abs(float(e0) - float(le))
            score = prob * (1.0 + 2.0 * n_present) * (0.8 ** len(absent))
            # Naturally single-line nuclides (no other library line above the
            # corroboration threshold) cannot provide co-line evidence.  Give
            # them their own confidence class instead of permanently marking
            # them "tentative"; the auto-identify gate applies stricter
            # significance and energy-match requirements for them.
            if n_expected == 0:
                confidence = "single_line"
            elif n_present >= 2:
                confidence = "strong"
            elif n_present >= 1:
                confidence = "likely"
            else:
                confidence = "tentative"

            candidates.append(
                {
                    "isotope": iso,
                    "line_energy": round(le, 3),
                    "probability": round(prob, 4),
                    "n_corroborating": n_present,
                    "n_expected": n_expected,
                    "corroborating_energies": present,
                    "absent_energies": absent,
                    "energy_residual": round(energy_residual, 4),
                    "score": round(float(score), 4),
                    "confidence": confidence,
                    "half_life": entry.get("half_life"),
                }
            )

        candidates.sort(
            key=lambda c: (
                -c["score"],
                -c["probability"],
                c.get("energy_residual", 0.0),
            )
        )
        peak = dict(peak)
        peak["candidates"] = candidates[:max_candidates]
        if xray_candidates:
            peak["xray_candidates"] = xray_candidates
        enriched.append(peak)

    return enriched


def fit_peaks(
    sig_energies,
    net_counts,
    expected_peaks,
    cal_coeffs,
    energy_cal,
    bkg_vals=None,
    sigma_keV=None,
    yerr=None,
):
    """Fit expected gamma lines using local maxima discovered in the spectrum.

    Instead of fitting every expected line independently (which lets nearby
    dense lines steal each other's peaks and get suppressed by the duplicate
    check), the spectrum is searched for local maxima first.  Each expected
    line is associated with the nearest local maximum within the search
    tolerance; each physical peak is fitted only once and assigned to the most
    appropriate expected line.

    Parameters
    ----------
    sig_energies : ndarray
        Energy values (keV)
    net_counts : ndarray
        Net counts
    expected_peaks : dict
        Expected peak energies
    cal_coeffs : list
        Calibration coefficients [c0, c1, c2]
    energy_cal : callable
        Energy calibration function
    bkg_vals : ndarray, optional
        Background values per channel
    sigma_keV : float
        Initial sigma estimate in keV
    yerr : ndarray, optional
        Statistical uncertainty of the net counts per channel

    Returns
    -------
    dict
        Dictionary of found peaks with fit results.
    """
    cfg = get_config()
    fit_cfg = cfg.get("fitting", {})
    _ai_cfg = cfg.get("auto_identify", {})
    if sigma_keV is None:
        sigma_keV = fit_cfg.get("sigma_keV", 0.65)
    mu_tol = float(fit_cfg.get("mu_tolerance_keV", 3.0))
    mu_tol_fit = float(fit_cfg.get("mu_tolerance_fit_keV", min(mu_tol, 1.5)))
    line_tol_kev = float(
        fit_cfg.get(
            "line_match_tolerance_keV",
            _ai_cfg.get("match_tolerance_keV", 0.8),
        )
    )
    line_tol_frac = float(
        fit_cfg.get(
            "line_match_tolerance_frac",
            _ai_cfg.get("match_tolerance_frac", 0.0008),
        )
    )
    line_tol_sigma = float(fit_cfg.get("line_match_sigma", 2.0))
    search_half = float(fit_cfg.get("peak_search_keV", mu_tol))
    height_sig = float(fit_cfg.get("peak_height_significance", 3.0))

    E = np.asarray(sig_energies, dtype=float)
    net = np.asarray(net_counts, dtype=float)
    n_ch = len(E)
    if n_ch < 5:
        return {}
    if bkg_vals is None:
        bkg_arr = np.zeros_like(E)
    else:
        bkg_arr = np.asarray(bkg_vals, dtype=float)
        if len(bkg_arr) != n_ch:
            bkg_arr = np.zeros_like(E)
    if yerr is None:
        yerr_arr = np.sqrt(np.maximum(net, 1.0))
    else:
        yerr_arr = np.asarray(yerr, dtype=float)
        if len(yerr_arr) != n_ch:
            yerr_arr = np.sqrt(np.maximum(net, 1.0))

    step = float(np.median(np.abs(np.diff(E)))) if n_ch > 1 else 1.0
    if not np.isfinite(step) or step <= 0:
        return {}

    # Smooth over roughly one resolution sigma to suppress bin-to-bin noise
    # before locating local maxima.
    w = max(3, int(round(abs(sigma_keV) / step)) | 1)
    if w % 2 == 0:
        w += 1
    sm = uniform_filter1d(net, size=w, mode="nearest")

    is_local = np.zeros(n_ch, dtype=bool)
    if n_ch >= 3:
        is_local[1:-1] = (sm[1:-1] >= sm[:-2]) & (sm[1:-1] >= sm[2:])
        is_local[0] = sm[0] >= sm[1]
        is_local[-1] = sm[-1] >= sm[-2]
    else:
        is_local[:] = True

    try:
        probs = get_isotope_info(info="probability")
    except Exception:
        probs = {}

    # Associate each expected line with the nearest local maximum within the
    # search tolerance. Multiple expected lines may map to the same local max
    # (unresolved doublets); that physical peak will be fitted once.
    candidates = {}
    for name, ep in sorted(expected_peaks.items(), key=lambda kv: float(kv[1])):
        ep = float(ep)
        if ep < E[0] - search_half or ep > E[-1] + search_half:
            continue
        m = np.abs(E - ep) <= search_half
        if not np.any(m):
            continue
        idxs = np.flatnonzero(m & is_local)
        if idxs.size == 0:
            continue
        # nearest local maximum to the tabulated line energy
        j = int(idxs[np.argmin(np.abs(E[idxs] - ep))])
        try:
            prob = float(probs.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            prob = 0.0
        candidates.setdefault(j, []).append((name, ep, prob))

    cand_fits = []
    for j, entries in candidates.items():
        mu_est = float(E[j])
        bkg_est = float(bkg_arr[j]) if np.isfinite(bkg_arr[j]) else 0.0
        result = fit_peak(
            E,
            net,
            mu_est,
            sigma_keV,
            bkg_est,
            yerr=yerr_arr,
            mu_tol=mu_tol_fit,
        )
        if result is None:
            continue
        mu_fit = float(result["popt"][0])
        sigma_fit = abs(float(result["popt"][1]))
        h_fit = float(result["popt"][-1])
        bkg_threshold = max(bkg_est, 1.0)
        if h_fit <= height_sig * np.sqrt(bkg_threshold):
            continue
        cand_fits.append(
            {
                "mu": mu_fit,
                "sigma": sigma_fit,
                "height": h_fit,
                "result": result,
                "entries": list(entries),
            }
        )

    # Merge fits that converged onto the same physical peak (local maxima or
    # fit drift can yield several candidates for one peak).
    cand_fits.sort(key=lambda x: -x["height"])
    merged = []
    for fit in cand_fits:
        duplicate = None
        for kept in merged:
            tol_merge = max(0.35, 0.4 * (fit["sigma"] + kept["sigma"]))
            if abs(fit["mu"] - kept["mu"]) <= tol_merge:
                duplicate = kept
                break
        if duplicate is not None:
            existing = {ent[0] for ent in duplicate["entries"]}
            duplicate["entries"].extend(
                ent for ent in fit["entries"] if ent[0] not in existing
            )
        else:
            merged.append(fit)

    found_peaks = {}
    for fit in merged:
        mu_fit = fit["mu"]
        # Only accept expected lines whose tabulated energy agrees with the
        # fitted centroid within the calibration-aware tolerance.  This window
        # is deliberately wider than the 0.8 keV candidate tolerance because
        # this calibration can sit ~1-2 keV off low-energy table values, so it
        # does NOT by itself reject e.g. Ag-105 319.24 for a 320.2 keV peak.
        # Protection against that misassignment is layered: when Cr-51 is
        # active the closest line (Cr-51 320.08) wins here, the single-line
        # auto-identification gates add Cr-51, and the global line-consistency
        # check demotes a grossly inconsistent assignment if no closer line is
        # active.
        line_tol = min(
            mu_tol,
            max(
                line_tol_kev,
                line_tol_frac * abs(mu_fit),
                line_tol_sigma * abs(float(fit["sigma"])),
            ),
        )
        eligible = [
            ent
            for ent in fit["entries"]
            if abs(ent[1] - mu_fit) <= line_tol
        ]
        if not eligible:
            continue
        eligible.sort(key=lambda ent: (abs(ent[1] - mu_fit), -ent[2]))
        chosen_name = eligible[0][0]
        if chosen_name in found_peaks:
            continue
        found_peaks[chosen_name] = {
            "peak_fit": fit["result"],
            "background": fit["result"]["background"],
            "shared_lines": [ent[0] for ent in eligible],
        }

    return found_peaks

def analyse_measurement(
    folder,
    calibration_path=None,
    background_path=None,
    distance=None,
    mass=None,
    isotope_labels=None,
    rough_calibration=False,
    output_dir=None,
    calibration_offset=0.0,
    calibration_slope=0.0,
    bg_calibration_offset=0.0,
    bg_calibration_slope=0.0,
    background_dir=None,
    auto_background=True,
    auto_identify=False,
    calibration_dir=None,
    detector=None,
    object_size=None,
    object_offset=None,
    quick=False,
):
    """Analyse a measurement folder.

    Parameters
    ----------
    folder : str or Path
        Path to measurement folder
    calibration_path : str or Path, optional
        Path to calibration file. Auto-detected if None.
    background_path : str or Path, optional
        Path to background file. Auto-detected if None.
    distance : float or None
        Source-detector distance in cm. If None, it is read from
        ``metadata.yaml`` in the measurement folder (created from a matching
        GammaVision .gxml if absent), then falls back to
        ``geometry.distance_cm`` from the active configuration.
    mass : float or None
        Sample mass in g. If None, the mass is read from ``metadata.yaml`` in
        the measurement folder (created from a matching .gxml if absent),
        then from GammaVision metadata (.gxml, text report, or Excel sheet);
        if no mass information is found, 100.0 g is used.
    isotope_labels : list of str, optional
        Isotope labels to search for
    rough_calibration : bool
        Use rough calibration from annihilation and K-40 peaks
    output_dir : str or Path, optional
        Output directory. Default: <folder>/output
    calibration_offset : float
        Calibration offset (keV) to apply to energy axis. Default 0.0.
    calibration_slope : float
        Calibration slope (dimensionless) to apply to energy axis. Default 0.0.
        Corrected energy = E * (1 + calibration_slope) + calibration_offset
    bg_calibration_offset : float
        Calibration offset (keV) to apply to the background energy axis.
    bg_calibration_slope : float
        Calibration slope (dimensionless) to apply to the background energy
        axis. The background is resampled onto the signal energy grid with these
        corrections before subtraction, so signal and background peaks align.
    background_dir : str or Path, optional
        Directory with background spectra to search when none is found in the
        measurement folder. Default: ``Untergrund/`` next to/above the folder.
    auto_background : bool
        If True (default), fall back to the closest-in-time background found
        next to or above the measurement folder.
    auto_identify : bool
        If True, detect significant peaks not covered by the expected isotope
        lines, match them against the full gamma table, and automatically add
        confidently identified isotopes to the fit.
    calibration_dir : str or Path, optional
        Additional directory searched for detector calibrations.
    detector : str, optional
        Explicit detector name; overrides detection from filename/header.
    object_size : (width, height), optional
        If given, apply the spatial response correction (``spatial_response``
        in the active configuration) for a centred rectangular object of size
        ``width x height`` cm in the plane at the measurement distance.  Peak
        activities and dose rates are multiplied by ``1 / G(energy, width,
        height, distance)``.
    object_offset : (u, v), optional
        Lateral offset of the object centre in cm (default: centred on axis).

    Returns
    -------
    dict
        Analysis results including found_peaks, activities, dose_rates, etc.
    """
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a directory")

    cfg = get_config()
    geom_cfg = cfg.get("geometry", {})
    compton_cfg = cfg.get("compton") or {}
    if not isinstance(compton_cfg, dict):
        raise ValueError("compton configuration must be a mapping")
    # YAML 1.1 also parses an unquoted off as False.
    mode = compton_cfg.get("mode", "off")
    compton_mode = "off" if mode is False else str(mode).strip().lower()
    if compton_mode == "correct":
        raise ValueError(
            "compton.mode='correct' is not supported pending validation; "
            "use 'off' or 'annotate'"
        )
    if compton_mode not in ("off", "annotate", "auto", "force"):
        raise ValueError(
            f"Unsupported compton.mode={compton_mode!r}; supported modes are "
            "'off', 'annotate', 'auto' and 'force' (correction is pending validation)"
        )
    # Find files
    signal_path, bg_detected = find_spe_files(folder)
    (
        metadata_calibration,
        metadata_efficiency,
        metadata_background,
        metadata_background_defined,
    ) = read_metadata_reference_paths(signal_path)

    # Resolve distance: explicit argument > folder metadata > config default
    distance_source = None
    if distance is None:
        detected_distance, detected_distance_source = read_sample_distance(
            signal_path
        )
        if detected_distance is not None:
            distance = detected_distance
            distance_source = detected_distance_source
        else:
            distance = float(geom_cfg.get("distance_cm", 30.0))
    else:
        distance = float(distance)
        distance_source = "explicitly specified"

    # Resolve sample mass: explicit argument > folder metadata > config default
    default_mass = float(geom_cfg.get("default_mass_g", 100.0))
    if mass is None:
        detected_mass, detected_source = read_sample_mass(signal_path)
        if detected_mass is not None:
            mass = detected_mass
            mass_source = detected_source
        else:
            mass = default_mass
            mass_source = f"default ({default_mass:.0f} g)"
    else:
        mass_source = "explicitly specified"

    background_auto = False
    background_delta_days = None
    background_info = None
    if background_path is None and metadata_background_defined:
        # Metadata is authoritative: a path fixes the background; null/none
        # explicitly requests no background subtraction.
        if metadata_background is not None:
            if not metadata_background.is_file():
                raise FileNotFoundError(
                    f"Metadata background file does not exist: {metadata_background}"
                )
            background_path = str(metadata_background)
            background_info = "from metadata.yaml"
        bg_detected = None
    elif background_path is None and bg_detected is not None:
        background_path = str(bg_detected)
    elif background_path is None and auto_background:
        search_roots = [folder]
        if background_dir is not None:
            search_roots.insert(0, Path(background_dir))
        bg_found, bg_delta, bg_info = find_background_near(
            signal_path, search_roots=search_roots
        )
        if bg_found is not None:
            background_path = str(bg_found)
            background_delta_days = bg_delta
            background_info = bg_info
            background_auto = True

    # Detect detector (header serial is authoritative; filename only fallback)
    if detector is None:
        detector = detect_detector(signal_path)
    detector_warning = detector_mismatch(signal_path, detector)
    if background_path is not None:
        bg_detector = detect_detector(background_path)
        if detector and bg_detector and bg_detector != detector:
            msg = (
                f"Background detector {bg_detector} differs from signal "
                f"detector {detector}."
            )
            detector_warning = (
                f"{detector_warning} {msg}" if detector_warning else msg
            )
    meas_date = get_measurement_date(signal_path)

    # Auto-detect calibration
    geff_path = None
    if calibration_path is None and metadata_calibration is not None:
        if not metadata_calibration.is_file():
            raise FileNotFoundError(
                f"Metadata calibration file does not exist: {metadata_calibration}"
            )
        calibration_path = str(metadata_calibration)
        if metadata_efficiency is not None:
            if not metadata_efficiency.is_file():
                raise FileNotFoundError(
                    f"Metadata efficiency file does not exist: {metadata_efficiency}"
                )
            geff_path = metadata_efficiency
        else:
            geff_files = list(metadata_calibration.parent.glob("*.geff"))
            if geff_files:
                geff_path = geff_files[0]
    elif calibration_path is None and not rough_calibration:
        # Search configured calibration directory names in cwd and near package.
        calib_names = cfg.get("paths", {}).get(
            "calibration_dirs", ["Caliibrations", "Calibration"]
        )
        search_dirs = []
        if calibration_dir is not None:
            search_dirs.append(Path(calibration_dir))
        package_dir = Path(__file__).parent
        for name in calib_names:
            for candidate in (
                Path.cwd() / name,
                package_dir.parent.parent / name,
                package_dir.parent / name,
                package_dir / name,
            ):
                if candidate not in search_dirs:
                    search_dirs.append(candidate)

        found = False
        for calib_dir in search_dirs:
            if not calib_dir.exists():
                continue
            if detector:
                gcal_path, geff_path = find_best_calibration(
                    calib_dir, detector, meas_date
                )
                if gcal_path:
                    calibration_path = str(gcal_path)
                    found = True
                    break
        if not found:
            rough_calibration = True
    elif calibration_path is not None:
        # Manual calibration specified, look for matching .geff in same directory
        if geff_path is None and metadata_efficiency is not None:
            geff_path = metadata_efficiency if metadata_efficiency.is_file() else None
        gcal_dir = Path(calibration_path).parent
        geff_files = list(gcal_dir.glob("*.geff"))
        if geff_files:
            geff_path = geff_files[0]

    # Flag stale reference measurements/calibrations without blocking analysis.
    if background_delta_days is None and background_path is not None and meas_date is not None:
        bg_date = get_measurement_date(background_path)
        if bg_date is not None:
            background_delta_days = (bg_date - meas_date).total_seconds() / 86400.0
    calibration_delta_days = None
    if calibration_path is not None and not rough_calibration and meas_date is not None:
        cal_date = get_calibration_date(calibration_path)
        if cal_date is not None:
            calibration_delta_days = (cal_date - meas_date).total_seconds() / 86400.0
    try:
        warning_days = float(cfg.get("report", {}).get("reference_warning_days", 30.0))
    except (TypeError, ValueError):
        warning_days = 30.0
    if not np.isfinite(warning_days) or warning_days < 0:
        warning_days = 30.0
    reference_warnings = []
    for kind, delta in (
        ("background", background_delta_days),
        ("calibration", calibration_delta_days),
    ):
        if delta is not None and abs(delta) > warning_days:
            relation = "before" if delta < 0 else "after"
            label = "Background" if kind == "background" else "Calibration"
            reference_warnings.append({
                "source": kind,
                "delta_days": float(delta),
                "message": (f"{label} is {abs(delta):.1f} days {relation} the measurement "
                            f"(more than {warning_days:g} days)"),
            })

    # Output directory
    if output_dir is None:
        output_dir = folder / "output"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load signal
    sig_channels, sig_counts, sig_live, sig_real = read_spe(signal_path)

    # Load or compute calibration
    if rough_calibration:
        rough_peaks = cfg.get("calibration", {}).get(
            "rough_peaks", [511.062, 1460.8]
        )
        result = rough_calibration_from_peaks(
            sig_counts,
            e_peak1=float(rough_peaks[0]),
            e_peak2=float(rough_peaks[1]),
        )
        if result is None:
            raise RuntimeError("Could not find calibration peaks")
        energy_cal, cal_coeffs, ch1, ch2 = result
        geff_path = None
    else:
        energy_cal, cal_coeffs = read_gcal(calibration_path)

    sig_energies = energy_cal(sig_channels) * (1 + calibration_slope) + calibration_offset

    # Background subtraction. Resample the (live-time scaled) background onto the
    # signal energy grid first, using the background's own calibration correction,
    # so that signal and background peaks at the same true energy are subtracted
    # from each other instead of being misaligned by gain drift between runs.
    bg_counts = None
    bg_live = None
    scale = 1.0
    bg_scaled = None
    if background_path is not None:
        bg_channels, bg_counts, bg_live, bg_real = read_spe(background_path)
        if sig_live is not None and bg_live is not None and bg_live > 0:
            scale = sig_live / bg_live
        bg_scaled_raw = bg_counts.astype(float) * scale
        bg_energies = (
            energy_cal(bg_channels) * (1 + bg_calibration_slope)
            + bg_calibration_offset
        )
        bg_scaled = np.interp(sig_energies, bg_energies, bg_scaled_raw)
        if sig_live is not None and bg_live is not None and bg_live > 0:
            net_counts = np.round(
                np.clip(sig_counts.astype(float) - bg_scaled, 0, None)
            ).astype(int)
        else:
            net_counts = sig_counts
        bg_scaled = np.round(bg_scaled).astype(int)
    else:
        net_counts = sig_counts

    # Statistical uncertainty of the net counts per channel. For a background
    # subtracted spectrum sigma^2 = N_sig + scale * N_bg_scaled (both Poisson),
    # otherwise sigma^2 = N_sig.
    if background_path is not None:
        _var_net = sig_counts.astype(float) + bg_scaled.astype(float) * float(scale)
    else:
        _var_net = sig_counts.astype(float)
    net_counts_err = np.sqrt(np.maximum(_var_net, 1.0))

    bg_mismatch_cfg = cfg.get("report", {}).get("background_mismatch", {})
    if not isinstance(bg_mismatch_cfg, dict):
        bg_mismatch_cfg = {}
    background_warning, background_ratio = background_consistency_warning(
        sig_counts if background_path is not None else None,
        bg_scaled if background_path is not None else None,
        ratio_min=float(bg_mismatch_cfg.get("ratio_min", 0.67)),
        ratio_max=float(bg_mismatch_cfg.get("ratio_max", 1.5)),
    )

    if quick:
        return {
            "folder": folder,
            "signal_path": signal_path,
            "background_path": background_path,
            "background_auto": background_auto,
            "background_delta_days": background_delta_days,
            "calibration_delta_days": calibration_delta_days,
            "reference_warnings": reference_warnings,
            "background_info": background_info,
            "background_warning": background_warning,
            "background_ratio": background_ratio,
            "detector": detector,
            "detector_warning": detector_warning,
            "measurement_date": meas_date,
            "geff_path": geff_path,
            "energy_cal": energy_cal,
            "cal_coeffs": cal_coeffs,
            "calibration_slope": calibration_slope,
            "calibration_offset": calibration_offset,
            "bg_calibration_slope": bg_calibration_slope,
            "bg_calibration_offset": bg_calibration_offset,
            "sig_live": sig_live,
            "distance_cm": float(distance),
            "mass_g": float(mass),
            "mass_source": mass_source,
            "sig_energies": sig_energies,
            "sig_counts": sig_counts,
            "net_counts": net_counts,
            "bg_scaled": bg_scaled,
            "scale": scale,
            "compton_features": [],
            "detector_response": None,
            "response_estimation": None,
        }

    # Interpolate background - use corrected energy calibration if offset is applied
    if calibration_offset != 0 or calibration_slope != 0:
        corrected_energy_cal = lambda ch: energy_cal(ch) * (1 + calibration_slope) + calibration_offset
        bkg = interpolate_bkg(
            counts=net_counts, channels=sig_channels, energy_cal=corrected_energy_cal
        )
    else:
        bkg = interpolate_bkg(
            counts=net_counts, channels=sig_channels, energy_cal=energy_cal
        )
    bkg_vals = bkg(sig_energies)

    # Collect expected peaks and fit
    default_isotopes = cfg.get("isotopes", {}).get("search", DEFAULT_ISOTOPES)
    active_isotopes = (
        list(isotope_labels) if isotope_labels is not None else list(default_isotopes)
    )
    expected_peaks = collect_expected_peaks(active_isotopes)
    found_peaks = fit_peaks(
        sig_energies, net_counts, expected_peaks, cal_coeffs, energy_cal, bkg_vals,
        yerr=net_counts_err,
    )

    # Hide residual background peaks: background line within the resolution and
    # signal peak not larger than ~1.5x the scaled background peak.
    found_peaks, hidden_peaks = filter_background_dominated_peaks(
        found_peaks, sig_energies, sig_counts, bg_scaled
    )
    hidden_background_peaks = list(hidden_peaks)

    # Look for significant peaks that are not covered by the expected lines and
    # try to identify them against the complete gamma table.
    estimation = compton_cfg.get('estimation', {})
    use_response = (compton_mode in ('auto', 'force') and compton_cfg.get('shadow_fit', True)
                    and estimation.get('enabled', False))
    sigma_detector = cfg.get('fitting', {}).get('sigma_keV', 0.65)

    def review_pass(fitted):
        unassigned = find_unassigned_peaks(
            sig_energies, sig_counts, bg_scaled, net_counts, fitted
        )
        features = []
        if compton_mode != "off":
            features = review_compton_features(
                sig_energies, net_counts, net_counts_err, fitted, unassigned,
                sigma_detector, compton_cfg,
            )
        decisions = (response_decisions(features, fitted, unassigned, sigma_detector, estimation)
                     if use_response else [])
        unassigned, windows = apply_local_decisions(fitted, unassigned, decisions, sigma_detector)
        identified = identify_unassigned_peaks(
            unassigned, sig_energies, sig_counts, bg_scaled, fitted, continuum_windows=windows
        )
        return filter_background_unassigned(
            identified, sig_energies, sig_counts, bg_scaled
        ), features, decisions, windows

    unassigned_peaks, compton_features, decisions, continuum_windows = review_pass(found_peaks)
    auto_identified_isotopes = []
    single_line_identified_isotopes = []
    ai_cfg = cfg.get("auto_identify", {})
    ai_prob_min = ai_cfg.get("line_probability_min", 0.05)
    ai_min_co_lines = ai_cfg.get("min_co_lines", 2)
    ai_min_energy_add = ai_cfg.get("min_auto_add_energy_keV", 100.0)
    sl_prob_min = float(ai_cfg.get("single_line_probability_min", 0.05))
    sl_min_sig = float(ai_cfg.get("single_line_min_significance", 10.0))
    sl_tol_kev = float(ai_cfg.get("single_line_tolerance_keV", 0.5))
    sl_tol_frac = float(ai_cfg.get("single_line_tolerance_frac", 0.0005))
    add_all_passing = bool(ai_cfg.get("add_all_passing_candidates", True))
    if auto_identify:
        for peak in unassigned_peaks:
            if peak.get("natural_background") or not peak["candidates"]:
                continue
            candidates = peak["candidates"] if add_all_passing else peak["candidates"][:1]
            peak_sig = float(peak.get("significance", 0.0) or 0.0)
            for cand in candidates:
                iso = cand.get("isotope")
                if iso in active_isotopes:
                    continue
                conf = cand.get("confidence")
                prob = float(cand.get("probability", 0.0) or 0.0)
                line_e = float(cand.get("line_energy", 0.0) or 0.0)
                if line_e < ai_min_energy_add or prob <= 0:
                    continue
                is_strong = (
                    conf == "strong"
                    and cand.get("n_corroborating", 0) >= max(1, ai_min_co_lines - 1)
                    and prob >= ai_prob_min
                )
                energy_residual = float(
                    cand.get(
                        "energy_residual",
                        abs(float(peak.get("energy", 0.0)) - line_e),
                    )
                    or 0.0
                )
                sl_tol = max(sl_tol_kev, sl_tol_frac * line_e)
                is_single_line = (
                    conf == "single_line"
                    and prob >= max(ai_prob_min, sl_prob_min)
                    and peak_sig >= sl_min_sig
                    and energy_residual <= sl_tol
                )
                if is_strong or is_single_line:
                    active_isotopes.append(iso)
                    auto_identified_isotopes.append(iso)
                    if is_single_line and not is_strong:
                        single_line_identified_isotopes.append(iso)
                    cand["auto_added"] = True
                    if not add_all_passing:
                        break
        if auto_identified_isotopes:
            expected_peaks = collect_expected_peaks(active_isotopes)
            found_peaks = fit_peaks(
                sig_energies,
                net_counts,
                expected_peaks,
                cal_coeffs,
                energy_cal,
                bkg_vals,
                yerr=net_counts_err,
            )
            found_peaks, hidden_peaks = filter_background_dominated_peaks(
                found_peaks, sig_energies, sig_counts, bg_scaled
            )
            hidden_background_peaks.extend(hidden_peaks)
            hidden_background_peaks = list(
                {h["name"]: h for h in hidden_background_peaks}.values()
            )
            unassigned_peaks, compton_features, decisions, continuum_windows = review_pass(found_peaks)

    # Snapshot provisional fits before isotope rejection or retries. Never feed
    # these diagnostic amplitudes back to the production analysis.
    detector_response = review_detector_response(
        sig_energies, net_counts, net_counts_err, found_peaks, unassigned_peaks,
        cfg.get("fitting", {}).get("sigma_keV", 0.65),
        {**compton_cfg, "mode": compton_mode}, detector,
    )

    # Activity and dose rate
    has_efficiency = geff_path is not None and geff_path.exists()
    activities = {}
    dose_rates = {}

    if has_efficiency:
        eff_func, eff_energies, eff_values = read_geff(geff_path)
        activities, dose_rates, iso_activity, iso_dose = calculate_activity_and_dose(
            found_peaks,
            eff_func,
            sig_live,
            distance,
            counts=net_counts,
            energies=sig_energies,
            background_counts=bg_scaled,
        )

        # Failed peak fits that coincide with X-ray fluorescence lines (e.g.
        # Pb/Bi K-alpha from shielding) are not trustworthy isotope lines.
        # Move them to the unassigned significant peaks list with their X-ray
        # identification instead of showing them as isotope peaks.
        sig_arr = np.asarray(sig_counts, dtype=float)
        bg_arr = (
            np.asarray(bg_scaled, dtype=float)
            if bg_scaled is not None
            else np.zeros_like(sig_arr)
        )
        E_arr = np.asarray(sig_energies, dtype=float)
        tol_min = cfg.get("auto_identify", {}).get("match_tolerance_keV", 0.8)
        tol_frac = cfg.get("auto_identify", {}).get("match_tolerance_frac", 0.0008)

        def _xray_line_present(le):
            tol = max(tol_min, tol_frac * float(le))
            for pk in found_peaks.values():
                if abs(float(pk["peak_fit"]["popt"][0]) - le) <= tol:
                    return True
            for u in unassigned_peaks:
                if abs(float(u["energy"]) - le) <= tol:
                    return True
            if any(lo - tol <= le <= hi + tol for lo, hi in continuum_windows):
                return False
            m = np.abs(E_arr - le) <= tol
            if not np.any(m):
                return False
            s_sum = float(sig_arr[m].sum())
            b_sum = float(bg_arr[m].sum())
            excess = s_sum - b_sum
            err = np.sqrt(max(s_sum + b_sum, 1.0))
            return excess > 3.0 * err and excess > 0.0

        for name, act_info in list(activities.items()):
            q = act_info.get("quality", {})
            if q.get("pass", False):
                continue
            mu = float(act_info.get("energy", 0.0))
            xray = identify_xray_fluorescence(
                mu,
                line_present=lambda le: _xray_line_present(le),
            )
            # Only demote if at least no conflicting strong gamma corroboration?
            # Here: any X-ray match of a failed fit is reported as unassigned.
            if not xray:
                continue
            pk = found_peaks.pop(name, None)
            activities.pop(name, None)
            dose_rates.pop(name, None)
            if any(abs(float(u.get("energy", 0.0)) - mu) < 0.5 for u in unassigned_peaks):
                continue
            sigma_val = (
                abs(float(pk["peak_fit"]["popt"][1]))
                if pk is not None
                else float(act_info.get("sigma", 0.3))
            )
            height_val = (
                float(pk["peak_fit"]["popt"][-1])
                if pk is not None
                else 0.0
            )
            energy_val = round(mu, 2)
            bkg_popt = (
                pk.get("background", {}).get("popt", [0.0, 0.0])
                if pk is not None
                else [0.0, 0.0]
            )
            bkg_slope = float(bkg_popt[0])
            bkg_level = float(bkg_slope * energy_val + bkg_popt[1])
            int_lims = (
                pk.get("peak_fit", {}).get(
                    "int_lims", (mu - 3 * sigma_val, mu + 3 * sigma_val)
                )
                if pk is not None
                else (mu - 3 * sigma_val, mu + 3 * sigma_val)
            )
            chi2_val = float(
                act_info.get(
                    "chi2_red",
                    (pk or {}).get("peak_fit", {}).get("chi2_red", 0.0),
                )
            )
            unassigned_peaks.append(
                {
                    "energy": energy_val,
                    "sigma": round(sigma_val, 3),
                    "height": round(height_val, 1),
                    "net_area": round(float(act_info.get("net_area", 0.0)), 1),
                    "net_area_err": round(float(act_info.get("net_area_err", 0.0)), 1),
                    "significance": round(float(act_info.get("significance", 0.0)), 1),
                    "sigma_at_bound": bool(act_info.get("sigma_at_bound", False)),
                    "chi2_red": round(chi2_val, 2),
                    "int_lims": [round(float(int_lims[0]), 2), round(float(int_lims[1]), 2)],
                    "bkg_slope": round(bkg_slope, 8),
                    "bkg_level": round(bkg_level, 3),
                    "xray_candidates": xray,
                    "candidates": [],
                }
            )

    # Optional spatial response correction for a rectangular extended object.
    spatial_correction = None
    spatial_cfg_applied = None
    spatial_size_applied = None
    spatial_offset_applied = (0.0, 0.0)
    if object_size is not None:
        try:
            width_obj, height_obj = float(object_size[0]), float(object_size[1])
        except (TypeError, ValueError, IndexError):
            raise ValueError("object_size must be a pair (width_cm, height_cm)")
        if width_obj <= 0 or height_obj <= 0:
            raise ValueError("object_size width and height must be positive")
        if object_offset is None:
            u0_obj, v0_obj = 0.0, 0.0
        else:
            u0_obj, v0_obj = float(object_offset[0]), float(object_offset[1])
        spatial_cfg = spatial_section_for_detector(
            cfg.get("spatial_response"), detector=detector
        )
        # Validate configuration and compute summary factors per configured model
        models = spatial_models_from_config(spatial_cfg)
        factors_by_energy = {
            f"{energy:g}": float(factor)
            for energy, factor in configured_rectangle_factors(
                spatial_cfg,
                width_obj,
                height_obj,
                float(distance),
                u0=u0_obj,
                v0=v0_obj,
            )
        }
        spatial_cfg_applied = spatial_cfg
        spatial_size_applied = (width_obj, height_obj)
        spatial_offset_applied = (u0_obj, v0_obj)
        spatial_correction = {
            "detector": detector,
            "width_cm": width_obj,
            "height_cm": height_obj,
            "u0_cm": u0_obj,
            "v0_cm": v0_obj,
            "distance_cm": float(distance),
            "factors": factors_by_energy,
            "model_energies_keV": [float(e) for e, _ in models],
        }
        if activities:
            for name, act_info in list(activities.items()):
                mu = float(act_info.get("energy", 0.0))
                g = rectangle_factor_from_config(
                    spatial_cfg,
                    width_obj,
                    height_obj,
                    float(distance),
                    energy=mu,
                    u0=u0_obj,
                    v0=v0_obj,
                )
                if not np.isfinite(g) or g <= 0:
                    raise ValueError(
                        f"Invalid spatial response factor G={g} for peak {name} at {mu} keV"
                    )
                corr = 1.0 / g
                act_info["activity"] = float(act_info.get("activity", 0.0)) * corr
                act_info["activity_err"] = float(act_info.get("activity_err", 0.0)) * corr
                if act_info.get("mda_bq") is not None:
                    act_info["mda_bq"] = float(act_info["mda_bq"]) * corr
                act_info["spatial_factor"] = corr
                act_info["spatial_G"] = g
                if name in dose_rates:
                    dose_rates[name] = float(dose_rates[name]) * corr

    # Global isotope-hypothesis fit: evaluate all fitted/unassigned peaks
    # jointly, including absence constraints for expected lines that were not
    # observed.  This allows one peak to be shared among isotope hypotheses and
    # suppresses isotopes whose strong lines are missing.
    hypothesis_result = None
    gamma_table = _load_full_gamma_table()
    if has_efficiency and activities:
        obs_peaks = []
        for _name, _act in activities.items():
            _net = float(_act.get("net_area", 0.0))
            _err = float(
                _act.get("net_area_err", np.sqrt(max(abs(_net), 1.0)))
            )
            obs_peaks.append(
                {
                    "energy": float(_act.get("energy", 0.0)),
                    "net_area": _net,
                    "net_area_err": _err,
                    "label": _name,
                }
            )
        for _u in unassigned_peaks:
            _net = float(_u.get("net_area", 0.0))
            _err = float(
                _u.get("net_area_err", np.sqrt(max(abs(_net), 1.0)))
            )
            obs_peaks.append(
                {
                    "energy": float(_u.get("energy", 0.0)),
                    "net_area": _net,
                    "net_area_err": _err,
                    "label": None,
                }
            )
        _solver_isotopes = [
            iso for iso in active_isotopes if iso in gamma_table
        ]
        # also include isotopes present in the fit but perhaps not in the
        # search list (e.g. auto-identified or natural background candidates)
        for _name in activities:
            _iso = "_".join(_name.split("_")[:-1])
            if _iso in gamma_table and _iso not in _solver_isotopes:
                _solver_isotopes.append(_iso)
        # Keep competing hypotheses alive: add plausible candidates from the
        # unassigned peaks to the joint NNLS pool so that the global fit (with
        # missing-line penalties) can arbitrate instead of committing early.
        _hyp_cfg = cfg.get("hypothesis", {})
        if bool(_hyp_cfg.get("include_candidate_pool", True)):
            _pool_min_sig = float(_hyp_cfg.get("candidate_min_significance", 10.0))
            _sl_prob_min = float(ai_cfg.get("single_line_probability_min", 0.05))
            _sl_tol_kev = float(ai_cfg.get("single_line_tolerance_keV", 0.5))
            _sl_tol_frac = float(ai_cfg.get("single_line_tolerance_frac", 0.0005))
            _ai_prob_min = float(ai_cfg.get("line_probability_min", 0.05))
            for _u in unassigned_peaks:
                if _u.get("natural_background"):
                    continue
                _u_sig = float(_u.get("significance", 0.0) or 0.0)
                for _cand in _u.get("candidates", []) or []:
                    _ci = _cand.get("isotope")
                    if _ci not in gamma_table or _ci in _solver_isotopes:
                        continue
                    _cconf = _cand.get("confidence")
                    _cprob = float(_cand.get("probability", 0.0) or 0.0)
                    _cline = float(_cand.get("line_energy", 0.0) or 0.0)
                    _cres = float(
                        _cand.get(
                            "energy_residual",
                            abs(float(_u.get("energy", 0.0)) - _cline),
                        )
                        or 0.0
                    )
                    _include = False
                    if _cconf in ("strong", "likely") and _cprob >= _ai_prob_min:
                        _include = True
                    elif (
                        _cconf == "single_line"
                        and _cprob >= max(_ai_prob_min, _sl_prob_min)
                        and _u_sig >= _pool_min_sig
                        and _cres <= max(_sl_tol_kev, _sl_tol_frac * _cline)
                    ):
                        _include = True
                    if _include:
                        _solver_isotopes.append(_ci)
        _bg_E = sig_energies if bg_scaled is not None else None
        _bg_C = bg_scaled if bg_scaled is not None else None
        hypothesis_result = solve_isotope_hypotheses(
            obs_peaks,
            _solver_isotopes,
            gamma_table,
            eff_func,
            sig_live,
            energy_range=(float(np.min(sig_energies)), float(np.max(sig_energies))),
            spatial_cfg=spatial_cfg_applied,
            spatial_size=spatial_size_applied,
            spatial_distance=float(distance) if spatial_cfg_applied is not None else None,
            spatial_offset=spatial_offset_applied,
            background_energies=_bg_E,
            background_counts=_bg_C,
            spectrum_energies=sig_energies,
            net_counts=net_counts,
            spectrum_err=net_counts_err,
            continuum_windows=continuum_windows,
        )

    # Per-isotope activity summary and regulatory check (needed for the HTML report)
    regulatory_backend = cfg.get("regulatory", {}).get("backend", "strlschv_de")
    strl_results = {}
    sum_bg_ratio = 0.0
    iso_activity_filtered = {}
    iso_dose_filtered = {}
    if has_efficiency and activities:
        natural_bg = cfg.get("isotopes", {}).get(
            "natural_background", NATURAL_BACKGROUND
        )
        natural_bases = {k.rsplit("_", 1)[0] for k in natural_bg}

        hyp_acts = (hypothesis_result or {}).get("activities") or {}
        used_hypothesis = bool(hyp_acts)
        if used_hypothesis:
            for iso, hinfo in sorted(hyp_acts.items()):
                if not hinfo.get("significant", False):
                    continue
                if float(hinfo.get("activity", 0.0)) <= 0:
                    continue
                # Observed lines of this isotope from passed peak fits
                lines = [
                    name
                    for name, act_info in activities.items()
                    if "_".join(name.split("_")[:-1]) == iso
                    and act_info.get("quality", {}).get("pass", False)
                    and iso not in natural_bases
                ]
                if iso in natural_bases or not lines:
                    continue
                coeff = 0.0
                for name in lines:
                    a_line = float(activities[name].get("activity", 0.0))
                    if a_line > 0:
                        coeff += float(dose_rates.get(name, 0.0)) / a_line
                iso_activity_filtered[iso] = {
                    "activity": float(hinfo["activity"]),
                    "activity_err": float(
                        hinfo.get("activity_err", 0.0)
                        if np.isfinite(hinfo.get("activity_err", 0.0))
                        else 0.0
                    ),
                    "lines": lines,
                }
                iso_dose_filtered[iso] = float(hinfo["activity"]) * coeff

            def _demote_peak_to_unassigned(_name, _reason="hypothesis"):
                """Move a fitted peak from the isotope tables to unassigned."""
                _pk = found_peaks.pop(_name, None)
                _act_info = activities.pop(_name, None)
                dose_rates.pop(_name, None)
                if _act_info is None:
                    return None
                _mu = float(_act_info.get("energy", 0.0))
                if any(abs(float(u.get("energy", 0.0)) - _mu) < 0.5 for u in unassigned_peaks):
                    return _mu
                _sigma_val = (
                    abs(float(_pk["peak_fit"]["popt"][1]))
                    if _pk is not None else 0.3
                )
                _height_val = (
                    float(_pk["peak_fit"]["popt"][-1])
                    if _pk is not None else 0.0
                )
                _energy_val = round(_mu, 2)
                _bkg_popt = (
                    _pk.get("background", {}).get("popt", [0.0, 0.5])
                    if _pk is not None else [0.0, 0.0]
                )
                _bkg_slope = float(_bkg_popt[0])
                _bkg_level = float(_bkg_slope * _energy_val + _bkg_popt[1])
                _int_lims = (
                    _pk.get("peak_fit", {}).get(
                        "int_lims", (_mu - 3 * _sigma_val, _mu + 3 * _sigma_val)
                    )
                    if _pk is not None else (_mu - 3 * _sigma_val, _mu + 3 * _sigma_val)
                )
                _chi2_val = float(
                    _act_info.get(
                        "chi2_red",
                        (_pk or {}).get("peak_fit", {}).get("chi2_red", 0.0),
                    )
                )
                unassigned_peaks.append(
                    {
                        "energy": _energy_val,
                        "sigma": round(_sigma_val, 3),
                        "height": round(_height_val, 1),
                        "net_area": round(float(_act_info.get("net_area", 0.0)), 1),
                        "net_area_err": round(float(_act_info.get("net_area_err", 0.0)), 1),
                        "significance": round(float(_act_info.get("significance", 0.0)), 1),
                        "sigma_at_bound": bool(_act_info.get("sigma_at_bound", False)),
                        "chi2_red": round(_chi2_val, 2),
                        "int_lims": [round(float(_int_lims[0]), 2), round(float(_int_lims[1]), 2)],
                        "bkg_slope": round(_bkg_slope, 8),
                        "bkg_level": round(_bkg_level, 3),
                        "candidates": [],
                        "demoted_reason": _reason,
                    }
                )
                return _mu

            # Peaks fitted under an isotope rejected by the global hypothesis
            # fit are demoted to unassigned peaks instead of remaining in the
            # isotope/peak tables.
            accepted_isos = set(iso_activity_filtered)
            for _name in list(found_peaks.keys()):
                _iso = "_".join(_name.split("_")[:-1])
                if _iso in accepted_isos or _iso in natural_bases:
                    continue
                _demote_peak_to_unassigned(_name, "isotope rejected")

            # Line-consistency check: if one line's individual activity is
            # grossly incompatible with the isotope activity from the joint
            # fit, that line is likely misassigned (e.g. a strong contaminant
            # peak labelled as a weak line of a different isotope).  Demote it.
            consistency_factor = float(
                cfg.get("hypothesis", {}).get("line_consistency_factor", 10.0)
            )
            consistency_sigma = float(
                cfg.get("hypothesis", {}).get("line_consistency_sigma", 5.0)
            )
            for _name in list(found_peaks.keys()):
                _iso = "_".join(_name.split("_")[:-1])
                if _iso not in iso_activity_filtered:
                    continue
                _line_info = activities.get(_name) or {}
                _a_line = float(_line_info.get("activity", 0.0) or 0.0)
                _e_line = float(_line_info.get("activity_err", 0.0) or 0.0)
                _a_iso = float(iso_activity_filtered[_iso].get("activity", 0.0) or 0.0)
                _e_iso = float(iso_activity_filtered[_iso].get("activity_err", 0.0) or 0.0)
                if _a_line <= 0 or _a_iso <= 0:
                    continue
                _ratio = max(_a_line / _a_iso, _a_iso / _a_line)
                _diff = abs(_a_line - _a_iso)
                _sig_diff = np.hypot(_e_line, _e_iso)
                if (
                    _ratio > consistency_factor
                    and _diff > consistency_sigma * max(_sig_diff, 1e-12)
                ):
                    _demote_peak_to_unassigned(_name, "line inconsistency")
                    _lines = iso_activity_filtered[_iso].get("lines", [])
                    if _name in _lines:
                        _lines.remove(_name)
                    if not _lines:
                        iso_activity_filtered.pop(_iso, None)
                        iso_dose_filtered.pop(_iso, None)
                    else:
                        _coeff = 0.0
                        for _ln in _lines:
                            _al = float(activities.get(_ln, {}).get("activity", 0.0) or 0.0)
                            if _al > 0:
                                _coeff += float(dose_rates.get(_ln, 0.0)) / _al
                        iso_dose_filtered[_iso] = _a_iso * _coeff

        if not iso_activity_filtered:
            # Fallback / no efficiency-independent path: weighted mean of
            # per-line activities.
            _agg = {}
            for name, act_info in activities.items():
                q = act_info.get("quality", {})
                if not q.get("pass", False):
                    continue
                iso = "_".join(name.split("_")[:-1])
                if iso in natural_bases:
                    continue
                if iso not in _agg:
                    _agg[iso] = {
                        "sum_w": 0.0,
                        "sum_wx": 0.0,
                        "dose_coeff": 0.0,
                        "lines": [],
                    }
                _act = float(act_info["activity"])
                _err = float(act_info.get("activity_err", 0.0) or 0.0)
                _w = 1.0 / (_err * _err) if (_err > 0 and np.isfinite(_err)) else 1.0
                _agg[iso]["sum_w"] += _w
                _agg[iso]["sum_wx"] += _w * _act
                if _act > 0:
                    _agg[iso]["dose_coeff"] += dose_rates.get(name, 0.0) / _act
                _agg[iso]["lines"].append(name)
            for iso, _d in _agg.items():
                _sw = _d["sum_w"]
                _act = float(_d["sum_wx"] / _sw) if _sw > 0 else 0.0
                _err = float(np.sqrt(1.0 / _sw)) if _sw > 0 else 0.0
                iso_activity_filtered[iso] = {
                    "activity": _act,
                    "activity_err": _err,
                    "lines": _d["lines"],
                }
                iso_dose_filtered[iso] = _act * _d.get("dose_coeff", 0.0)

    # Retry fitting expected lines of accepted isotopes that are missing but
    # have a significant predicted peak (based on the global hypothesis
    # activity).  This can recover weak peaks that the first peak-finding pass
    # missed.
    retried_peaks = []
    retry_attempted_keys = set()
    if has_efficiency and activities and iso_activity_filtered:
        fit_cfg = cfg.get("fitting", {})
        _tol_min = cfg.get("auto_identify", {}).get("match_tolerance_keV", 0.8)
        _tol_frac = cfg.get("auto_identify", {}).get("match_tolerance_frac", 0.0008)
        _mu_tol_cfg = float(fit_cfg.get("mu_tolerance_keV", 3.0))
        _sigma_k = float(fit_cfg.get("sigma_keV", 0.65))
        _retry_height_sig = float(fit_cfg.get("retry_height_significance", 2.0))
        _retry_exp_sig = float(fit_cfg.get("retry_expected_sigma", 3.0))
        _retry_mu_tol = float(fit_cfg.get("retry_mu_tolerance_keV", min(_mu_tol_cfg, 2.0)))
        E_arr_r = np.asarray(sig_energies, dtype=float)
        net_r = np.asarray(net_counts, dtype=float)
        yerr_r = np.asarray(net_counts_err, dtype=float)
        e_min_r = float(np.min(E_arr_r)) if E_arr_r.size else 0.0
        e_max_r = float(np.max(E_arr_r)) if E_arr_r.size else 3000.0
        fitted_energies_r = []
        fitted_sigmas_r = []
        for _pk in found_peaks.values():
            try:
                fitted_energies_r.append(float(_pk["peak_fit"]["popt"][0]))
                fitted_sigmas_r.append(abs(float(_pk["peak_fit"]["popt"][1])))
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        shared_keys_r = set()
        for _pk in found_peaks.values():
            for _sh in _pk.get("shared_lines", []) or []:
                shared_keys_r.add(_sh)
        unassigned_energies_r = [float(u.get("energy", 0.0)) for u in unassigned_peaks]
        hidden_energies_r = []
        for _h in hidden_background_peaks:
            if isinstance(_h, dict):
                try:
                    hidden_energies_r.append(float(_h.get("energy", 0.0)))
                except (TypeError, ValueError):
                    pass

        for _iso, _info in sorted(iso_activity_filtered.items()):
            if _iso in natural_bases:
                continue
            _act_iso = float(_info.get("activity", 0.0))
            if _act_iso <= 0:
                continue
            _entry = gamma_table.get(_iso) or {}
            for _E_l, _p_l, _key in _entry.get("lines", []):
                try:
                    _Ef = float(_E_l)
                    _pf = float(_p_l)
                except (TypeError, ValueError):
                    continue
                if _pf <= 0 or _key in found_peaks or _key in shared_keys_r:
                    continue
                if not (e_min_r <= _Ef <= e_max_r):
                    continue
                _tol = max(_tol_min, _tol_frac * _Ef)
                if any(lo <= _Ef <= hi for lo, hi in continuum_windows):
                    continue
                # skip lines already covered by fitted/unassigned/hidden peaks
                _covered = False
                for _mu_f, _sig_f in zip(fitted_energies_r, fitted_sigmas_r):
                    if abs(_mu_f - _Ef) <= max(_tol, 2.0 * _sig_f):
                        _covered = True
                        break
                if _covered:
                    continue
                if any(abs(_e_u - _Ef) <= _tol for _e_u in unassigned_energies_r):
                    continue
                if any(abs(_e_h - _Ef) <= _tol for _e_h in hidden_energies_r):
                    continue
                try:
                    _eff = float(eff_func(_Ef))
                except Exception:
                    _eff = 0.0
                if not np.isfinite(_eff) or _eff <= 0:
                    continue
                _g = 1.0
                if spatial_cfg_applied is not None and spatial_size_applied is not None:
                    try:
                        _g = float(
                            rectangle_factor_from_config(
                                spatial_cfg_applied,
                                spatial_size_applied[0],
                                spatial_size_applied[1],
                                float(distance),
                                energy=_Ef,
                                u0=spatial_offset_applied[0],
                                v0=spatial_offset_applied[1],
                            )
                        )
                    except Exception:
                        _g = 1.0
                _expected_counts = _act_iso * _pf * _eff * float(sig_live) * _g
                # detection-limit estimate from the scaled background spectrum
                _bg_win = 1.0
                if bg_scaled is not None:
                    _m_bg = np.abs(E_arr_r - _Ef) <= 2.0
                    if np.any(_m_bg):
                        _bg_win = max(float(np.sum(bg_scaled[_m_bg])), 1.0)
                else:
                    _m_bg = np.abs(E_arr_r - _Ef) <= 2.0
                    if np.any(_m_bg):
                        _bg_win = max(float(np.median(net_r[_m_bg])) * max(int(_m_bg.sum()), 1), 1.0)
                _det_threshold = max(5.0, _retry_exp_sig * np.sqrt(_bg_win))
                if _expected_counts < _det_threshold:
                    continue
                # Attempt a fit at the expected line energy.
                retry_attempted_keys.add(_key)
                _j = int(np.argmin(np.abs(E_arr_r - _Ef)))
                _bkg_est = float(bkg_vals[_j]) if _j < len(bkg_vals) else 0.0
                _res = fit_peak(
                    E_arr_r,
                    net_r,
                    _Ef,
                    _sigma_k,
                    _bkg_est,
                    yerr=yerr_r,
                    mu_tol=_retry_mu_tol,
                )
                if _res is None:
                    continue
                _mu_fit = float(_res["popt"][0])
                if any(lo <= _mu_fit <= hi for lo, hi in continuum_windows):
                    continue
                _sig_fit = abs(float(_res["popt"][1]))
                _h_fit = float(_res["popt"][-1])
                if abs(_mu_fit - _Ef) > max(_retry_mu_tol, _tol):
                    continue
                _bp = _res.get("background", {}).get("popt", [0.0, 0.0])
                _lvl = float(_bp[0] * _mu_fit + _bp[1])
                if _h_fit <= _retry_height_sig * np.sqrt(max(_lvl, _bkg_est, 1.0)):
                    continue
                # do not add a duplicate of an existing physical peak
                _is_dup = False
                for _mu_f, _sig_f in zip(fitted_energies_r, fitted_sigmas_r):
                    if abs(_mu_f - _mu_fit) <= max(0.5, 0.5 * (_sig_f + _sig_fit)):
                        _is_dup = True
                        break
                if _is_dup:
                    continue
                found_peaks[_key] = {
                    "peak_fit": _res,
                    "background": _res["background"],
                    "shared_lines": [_key],
                }
                fitted_energies_r.append(_mu_fit)
                fitted_sigmas_r.append(_sig_fit)
                try:
                    _new_act, _new_dose, _, _ = calculate_activity_and_dose(
                        {_key: found_peaks[_key]},
                        eff_func,
                        sig_live,
                        distance,
                        counts=net_counts,
                        energies=sig_energies,
                        background_counts=bg_scaled,
                    )
                except Exception:
                    found_peaks.pop(_key, None)
                    continue
                if spatial_correction is not None:
                    _corr = 1.0 / _g if _g > 0 else 1.0
                    if _key in _new_act:
                        _new_act[_key]["activity"] = float(_new_act[_key].get("activity", 0.0)) * _corr
                        _new_act[_key]["activity_err"] = float(_new_act[_key].get("activity_err", 0.0)) * _corr
                        if _new_act[_key].get("mda_bq") is not None:
                            _new_act[_key]["mda_bq"] = float(_new_act[_key]["mda_bq"]) * _corr
                        _new_act[_key]["spatial_factor"] = _corr
                        _new_act[_key]["spatial_G"] = _g
                    if _key in _new_dose:
                        _new_dose[_key] = float(_new_dose[_key]) * _corr
                activities.update(_new_act)
                dose_rates.update(_new_dose)
                _info["lines"].append(_key)
                if _key in _new_act and float(_new_act[_key].get("activity", 0.0)) > 0:
                    _coeff_line = float(_new_dose.get(_key, 0.0)) / float(_new_act[_key]["activity"])
                    iso_dose_filtered[_iso] = float(iso_dose_filtered.get(_iso, 0.0)) + _act_iso * _coeff_line
                retried_peaks.append(_key)

    # Once an isotope activity is inferred, every catalogue gamma emission
    # contributes to its source dose, even if a line was not fitted. Never add
    # the observed Compton counts as another emission. Use the same coefficient
    # for the photopeak and full-spectrum activity methods.
    for _iso, _info in iso_activity_filtered.items():
        _lines = gamma_table.get(_iso, {}).get('lines', [])
        _coeff = sum(gamma_dose_rate(float(_energy), float(_prob), 1.0, distance)
                     for _energy, _prob, _key in _lines if float(_prob) > 0)
        iso_dose_filtered[_iso] = float(_info['activity']) * _coeff

    # Keep line-level measurements and hypothesis diagnostics separate from
    # the final isotope estimate. Regulatory and dose outputs use one solution.
    response_estimation = None
    if use_response:
        extended = object_size is not None or (object_offset is not None and any(object_offset))
        response_estimation = calibrated_estimate(
            estimation, detector, distance, geff_path, extended, sig_energies,
            net_counts, net_counts_err, sig_live, gamma_table, iso_activity_filtered,
            iso_dose_filtered,
        )
        response_estimation['local_decisions'] = decisions
    if regulatory_backend == 'strlschv_de' and has_efficiency and activities:
        strl_results, sum_bg_ratio = check_strlschv(iso_activity_filtered, mass)

    def _isotope_mda_bq(lines):
        """Inverse-quadrature combined per-line MDA among fitted lines."""
        mdas = []
        for line_name in lines or []:
            act_info = activities.get(line_name) or {}
            mda = act_info.get("mda_bq")
            try:
                mda = float(mda)
            except (TypeError, ValueError):
                continue
            if np.isfinite(mda) and mda > 0:
                mdas.append(mda)
        return combine_mda_bq(mdas)

    iso_summary = []
    for iso in sorted(iso_activity_filtered):
        info = iso_activity_filtered[iso]
        iso_mda = _isotope_mda_bq(info["lines"])
        iso_activity = float(info["activity"])
        iso_summary.append(
            {
                "isotope": iso,
                "n_lines": len(info["lines"]),
                "activity": iso_activity,
                "activity_err": float(info["activity_err"]),
                "mda_bq": iso_mda,
                "below_mda": bool(iso_mda is not None and iso_activity < iso_mda),
                "dose": float(iso_dose_filtered.get(iso, 0.0)),
                # Activity-only uncertainty; dose coefficients and geometry
                # have additional uncertainties not represented here.
                "dose_err": (float(iso_dose_filtered.get(iso, 0.0))
                             * float(info.get("activity_err", 0.0))
                             / float(info["activity"]) if float(info["activity"]) > 0 else None),
                "half_life": gamma_table.get(iso, {}).get("half_life"),
                "lines": info["lines"],
            }
        )

    # Expected gamma lines of identified (contributing) isotopes, with status
    # observed / failed / background / unassigned / missing.
    rep_el_cfg = cfg.get("report", {}).get("expected_lines", {})
    if not isinstance(rep_el_cfg, dict):
        rep_el_cfg = {}
    min_rel_prob = float(rep_el_cfg.get("min_relative_probability", 0.05))
    tol_min = cfg.get("auto_identify", {}).get("match_tolerance_keV", 0.8)
    tol_frac = cfg.get("auto_identify", {}).get("match_tolerance_frac", 0.0008)
    E_range = np.asarray(sig_energies, dtype=float)
    e_min_meas = float(np.min(E_range)) if E_range.size else 0.0
    e_max_meas = float(np.max(E_range)) if E_range.size else 3000.0
    fitted_peak_energies = []
    fitted_peak_sigma = {}
    shared_line_map = {}
    for _pk_name, _pk in found_peaks.items():
        try:
            _pk_mu = float(_pk["peak_fit"]["popt"][0])
            _pk_sigma = abs(float(_pk["peak_fit"]["popt"][1]))
            fitted_peak_energies.append((_pk_name, _pk_mu))
            fitted_peak_sigma[_pk_name] = _pk_sigma
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        for _shared in _pk.get("shared_lines", []) or []:
            if _shared != _pk_name:
                shared_line_map[_shared] = _pk_name
    hidden_peak_energies = []
    for _h in hidden_background_peaks:
        if isinstance(_h, dict):
            try:
                hidden_peak_energies.append(
                    (_h.get("name"), float(_h.get("energy", 0.0)))
                )
            except (TypeError, ValueError):
                pass
    unassigned_peak_energies = []
    for _u in unassigned_peaks:
        try:
            unassigned_peak_energies.append(float(_u.get("energy", 0.0)))
        except (TypeError, ValueError):
            pass

    expected_lines = []
    for iso in sorted(iso_activity_filtered):
        entry = gamma_table.get(iso)
        if not entry:
            continue
        _iso_info = iso_activity_filtered.get(iso, {})
        iso_activity = float(_iso_info.get("activity", 0.0))
        iso_activity_err = float(_iso_info.get("activity_err", 0.0))
        lines = []
        for _e, _p, _key in entry.get("lines", []):
            try:
                _ef = float(_e)
                _pf = float(_p)
            except (TypeError, ValueError):
                continue
            if _pf > 0 and e_min_meas <= _ef <= e_max_meas:
                lines.append((_ef, _pf, _key))
        if not lines:
            continue
        pmax = max(_p for _, _p, _ in lines)
        if pmax <= 0:
            continue
        for energy, prob, key in sorted(lines, key=lambda x: -x[1]):
            tol = max(tol_min, tol_frac * energy)
            status = "missing"
            observed_peak = None
            if key in found_peaks:
                q = activities.get(key, {}).get("quality", {})
                status = "observed" if q.get("pass", False) else "failed"
                observed_peak = key
            elif key in shared_line_map:
                status = "blended"
                observed_peak = shared_line_map[key]
            else:
                match = next(
                    (
                        n
                        for n, e in fitted_peak_energies
                        if abs(e - energy)
                        <= max(tol, 2.0 * fitted_peak_sigma.get(n, 0.0))
                    ),
                    None,
                )
                if match is not None:
                    status = "blended"
                    observed_peak = match
                else:
                    hidden_match = next(
                        (n for n, e in hidden_peak_energies if abs(e - energy) <= tol),
                        None,
                    )
                    if hidden_match is not None or key in {
                        n for n, _ in hidden_peak_energies
                    }:
                        status = "background"
                        observed_peak = hidden_match or key
                    elif any(abs(e - energy) <= tol for e in unassigned_peak_energies):
                        status = "unassigned"
            _line_act = activities.get(key) if key in found_peaks else None
            observed_activity = None
            observed_activity_err = None
            if _line_act is not None:
                try:
                    observed_activity = float(_line_act.get("activity", 0.0))
                    observed_activity_err = float(_line_act.get("activity_err", 0.0))
                except (TypeError, ValueError):
                    observed_activity = None
                    observed_activity_err = None
            # Activity in this particular gamma peak = isotope activity
            # multiplied by the line's branching probability.
            if observed_activity is not None:
                observed_activity = observed_activity * prob
                observed_activity_err = (
                    observed_activity_err * prob
                    if observed_activity_err is not None else None
                )
            expected_activity = iso_activity * prob
            expected_activity_err = iso_activity_err * prob
            if prob < min_rel_prob * pmax and status == "missing":
                continue
            expected_lines.append(
                {
                    "isotope": iso,
                    "key": key,
                    "energy": round(energy, 2),
                    "probability": round(prob, 5),
                    "relative_probability": round(prob / pmax, 3),
                    "status": status,
                    "observed_peak": observed_peak,
                    "observed_activity": observed_activity,
                    "observed_activity_err": observed_activity_err,
                    "expected_activity": expected_activity,
                    "expected_activity_err": expected_activity_err,
                    "retry_attempted": bool(key in retry_attempted_keys),
                }
            )

    expected_counts = {}
    for el in expected_lines:
        iso_key = el.get("isotope")
        expected_counts[iso_key] = expected_counts.get(iso_key, 0) + 1
    for entry in iso_summary:
        entry["n_expected_lines"] = int(expected_counts.get(entry["isotope"], 0))

    strl_rows = []
    strl_unlisted = False
    for iso in sorted(strl_results):
        r = strl_results[iso]
        if r["activity"] <= 0:
            continue
        if not r["in_table"]:
            status = "NOT LISTED"
            strl_unlisted = True
        elif r["Bq_g_limit"] == float("inf"):
            status = "OK"
        else:
            status = "FAIL" if r["ratio_Bq_g"] > 1.0 else "OK"
        bq_g_limit = r["Bq_g_limit"]
        if bq_g_limit == float("inf"):
            bq_g_limit = None
        iso_lines = list(iso_activity_filtered.get(iso, {}).get("lines", []))
        iso_mda = _isotope_mda_bq(iso_lines)
        mass_g = float(mass)
        iso_mda_bq_g = (
            float(iso_mda) / mass_g
            if iso_mda is not None and mass_g > 0
            else None
        )
        strl_rows.append(
            {
                "isotope": iso,
                "activity": float(r["activity"]),
                "activity_err": float(
                    iso_activity_filtered.get(iso, {}).get("activity_err", 0.0)
                ),
                "mda_bq": iso_mda,
                "mda_bq_g": iso_mda_bq_g,
                "below_mda": bool(
                    iso_mda is not None and float(r["activity"]) < iso_mda
                ),
                "bq_g": float(r["Bq_g"]),
                "bq_g_limit": None if bq_g_limit is None else float(bq_g_limit),
                "ratio": None if r["ratio_Bq_g"] is None else float(r["ratio_Bq_g"]),
                "ratio_err": (None if r.get("ratio_Bq_g_err") is None
                              else float(r["ratio_Bq_g_err"])),
                "in_table": bool(r["in_table"]),
                "status": status,
                "lines": iso_lines,
            }
        )

    total_dose = float(sum(iso_dose_filtered.values()))
    contact_cm = float(geom_cfg.get("contact_distance_cm", 1.0))
    annual_hours = float(geom_cfg.get("annual_hours", 8760.0))
    r_contact = contact_cm / 100.0
    r_measured = distance / 100.0
    contact_dose = (
        total_dose * (r_measured / r_contact) ** 2
        if r_measured > r_contact
        else None
    )

    summary_data = {
        "title": f"{folder.name} Analysis Report",
        "folder": str(folder),
        "folder_display": os.path.relpath(str(folder)),
        "signal_file": Path(signal_path).name,
        "background_file": Path(background_path).name if background_path else None,
        "background_auto": bool(background_auto),
        "background_info": background_info,
        "detector": detector,
        "detector_warning": detector_warning,
        "background_warning": background_warning,
        "background_ratio": background_ratio,
        "measurement_date": (
            meas_date.strftime("%Y-%m-%d %H:%M") if meas_date else None
        ),
        "distance_cm": float(distance),
        "mass_g": float(mass),
        "mass_source": mass_source,
        "sig_live_s": float(sig_live) if sig_live is not None else None,
        "bg_live_s": float(bg_live) if bg_live is not None else None,
        "background_scale": float(scale),
        "cal_coeffs": [float(c) for c in cal_coeffs],
        "has_efficiency": bool(has_efficiency),
        "isotopes": iso_summary,
        "total_dose": total_dose,
        "contact_dose": contact_dose,
        "annual_dose_uSv": total_dose * annual_hours,
        "strl": strl_rows,
        "strl_sum": float(sum_bg_ratio) if strl_results else None,
        "strl_sum_err": strlschv_sum_error(strl_results) if strl_results else None,
        # A missing efficiency or absence of evaluated nuclides is not a pass.
        "strl_pass": (bool(sum_bg_ratio < 1.0 and not strl_unlisted)
                      if regulatory_backend == "strlschv_de" and strl_results else None),
        "strl_unlisted": bool(strl_unlisted),
        "background_delta_days": background_delta_days,
        "calibration_delta_days": calibration_delta_days,
        "reference_warning_days": warning_days,
        "reference_warnings": reference_warnings,
        "hidden_peaks": hidden_background_peaks,
        "auto_identified_isotopes": auto_identified_isotopes,
        "single_line_identified_isotopes": single_line_identified_isotopes,
        "regulatory_backend": regulatory_backend,
        "spatial_correction": spatial_correction,
        "expected_lines": expected_lines,
        "expected_lines_min_relative_probability": min_rel_prob,
        "retried_peaks": retried_peaks,
        "detector_response": detector_response,
        "response_estimation": response_estimation,
    }

    # Generate report
    report_file = output_dir / f"{folder.name}_peak_review.html"
    generate_peak_report(
        found_peaks,
        activities,
        dose_rates,
        sig_energies.astype(float),
        net_counts.astype(float),
        report_file,
        title=f"{folder.name} Peak Review",
        sig_counts=sig_counts.astype(float),
        bg_scaled=bg_scaled.astype(float) if bg_scaled is not None else None,
        scale=scale,
        unassigned_peaks=unassigned_peaks,
        summary=summary_data,
        compton_features=compton_features,
    )

    return {
        "folder": folder,
        "signal_path": signal_path,
        "background_path": background_path,
        "background_auto": background_auto,
        "background_delta_days": background_delta_days,
        "calibration_delta_days": calibration_delta_days,
        "reference_warnings": reference_warnings,
        "background_info": background_info,
        "detector": detector,
        "detector_warning": detector_warning,
        "background_warning": background_warning,
        "background_ratio": background_ratio,
        "measurement_date": meas_date,
        "geff_path": geff_path,
        "energy_cal": energy_cal,
        "cal_coeffs": cal_coeffs,
        "calibration_slope": calibration_slope,
        "calibration_offset": calibration_offset,
        "bg_calibration_slope": bg_calibration_slope,
        "bg_calibration_offset": bg_calibration_offset,
        "sig_live": sig_live,
        "distance_cm": float(distance),
        "regulatory_backend": regulatory_backend,
        "mass_g": float(mass),
        "mass_source": mass_source,
        "sig_energies": sig_energies,
        "sig_counts": sig_counts,
        "net_counts": net_counts,
        "bg_scaled": bg_scaled,
        "scale": scale,
        "found_peaks": found_peaks,
        "unassigned_peaks": unassigned_peaks,
        "hidden_background_peaks": hidden_background_peaks,
        "auto_identified_isotopes": auto_identified_isotopes,
        "single_line_identified_isotopes": single_line_identified_isotopes,
        "activities": activities,
        "dose_rates": dose_rates,
        "has_efficiency": has_efficiency,
        "report_file": report_file,
        "output_dir": output_dir,
        "strl_results": strl_results,
        "sum_bg_ratio": sum_bg_ratio,
        "spatial_correction": spatial_correction,
        "expected_lines": expected_lines,
        "retried_peaks": retried_peaks,
        "compton_features": compton_features,
        "detector_response": detector_response,
        "response_estimation": response_estimation,
        "iso_activity": iso_activity_filtered,
        "iso_dose": iso_dose_filtered,
        "hypothesis_result": hypothesis_result,
    }
