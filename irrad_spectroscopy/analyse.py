"""Core analysis functions for gamma spectroscopy."""

import os
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from irrad_spectroscopy.config import DEFAULT_CONFIG, get_config
from irrad_spectroscopy.physics import calculate_activity_and_dose
from irrad_spectroscopy.report import generate_peak_report
from irrad_spectroscopy.spec_utils import (
    detect_detector,
    find_background_near,
    find_best_calibration,
    find_spe_files,
    get_isotope_info,
    get_measurement_date,
    read_gcal,
    read_sample_mass,
    read_geff,
    read_spe,
    rough_calibration_from_peaks,
)
from irrad_spectroscopy.spectroscopy import (
    fit_peak,
    interpolate_bkg,
    subtract_background,
)
from irrad_spectroscopy.strlschv import check_strlschv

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
    for j in idx:
        if E[j] < min_energy:
            continue
        if any(lo <= E[j] <= hi for lo, hi in excluded):
            continue
        if sm[j] < 2.5 * noise_sm[j]:
            continue
        mu_est = float(E[j])
        yerr_unassigned = np.sqrt(np.maximum(sig + bg, 1.0))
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
        m = np.abs(E - line_energy) <= tol
        if not np.any(m):
            return False
        s_sum = float(sig[m].sum())
        b_sum = float(bg[m].sum())
        excess = s_sum - b_sum
        err = np.sqrt(max(s_sum + b_sum, 1.0))
        return excess > 3.0 * err and excess > 0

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
            score = prob * (1.0 + 2.0 * n_present) * (0.8 ** len(absent))
            if n_present >= 2:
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
                    "score": round(float(score), 4),
                    "confidence": confidence,
                    "half_life": entry.get("half_life"),
                }
            )

        candidates.sort(key=lambda c: (-c["score"], -c["probability"]))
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
    """Fit all expected peaks in the spectrum.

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

    Returns
    -------
    dict
        Dictionary of found peaks with fit results
    """
    if bkg_vals is None:
        bkg_vals = np.zeros_like(sig_energies)
    cfg = get_config()
    fit_cfg = cfg.get("fitting", {})
    if sigma_keV is None:
        sigma_keV = fit_cfg.get("sigma_keV", 0.65)
    mu_tol = fit_cfg.get("mu_tolerance_keV", 3.0)
    height_sig = fit_cfg.get("peak_height_significance", 3.0)

    found_peaks = {}
    n_ch = len(sig_energies)
    energies_arr = np.asarray(sig_energies, dtype=float)

    for name, ep_energy in sorted(expected_peaks.items(), key=lambda x: x[1]):
        # Find the closest channel using the full (possibly quadratic) energy
        # calibration grid rather than assuming a strictly linear calibration.
        if energies_arr[0] <= energies_arr[-1]:
            ch_est = int(np.searchsorted(energies_arr, ep_energy))
            if ch_est >= n_ch:
                ch_est = n_ch - 1
            if ch_est > 0 and abs(energies_arr[ch_est - 1] - ep_energy) < abs(
                energies_arr[ch_est] - ep_energy
            ):
                ch_est -= 1
        else:
            ch_est = int(np.argmin(np.abs(energies_arr - ep_energy)))
        if ch_est < 0 or ch_est >= n_ch:
            continue

        bkg_est = bkg_vals[ch_est]
        result = fit_peak(
            sig_energies.astype(float),
            net_counts.astype(float),
            ep_energy,
            sigma_keV,
            bkg_est,
            yerr=yerr,
        )

        if result is not None:
            mu_fit = result["popt"][0]
            h_fit = result["popt"][-1]

            # Check if peak already found (within the configured tolerance)
            already_found = any(
                abs(mu_fit - v["peak_fit"]["popt"][0]) < mu_tol
                for v in found_peaks.values()
            )

            # Check if peak is significant (height > threshold * sqrt(bkg))
            if not already_found and h_fit > height_sig * np.sqrt(max(bkg_est, 1)):
                found_peaks[name] = {
                    "peak_fit": result,
                    "background": result["background"],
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
        Source-detector distance in cm. Defaults to ``geometry.distance_cm``
        from the active configuration.
    mass : float or None
        Sample mass in g. If None, the mass is read from GammaVision metadata
        in the measurement folder (.gxml, text report, or Excel sheet); if no
        mass information is found, 100.0 g is used.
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
    if distance is None:
        distance = float(geom_cfg.get("distance_cm", 30.0))

    # Find files
    signal_path, bg_detected = find_spe_files(folder)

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
    if background_path is None and bg_detected is not None:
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

    # Detect detector
    if detector is None:
        detector = detect_detector(signal_path)
    meas_date = get_measurement_date(signal_path)

    # Auto-detect calibration
    geff_path = None
    if calibration_path is None and not rough_calibration:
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
        gcal_dir = Path(calibration_path).parent
        geff_files = list(gcal_dir.glob("*.geff"))
        if geff_files:
            geff_path = geff_files[0]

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
    unassigned_peaks = find_unassigned_peaks(
        sig_energies, sig_counts, bg_scaled, net_counts, found_peaks
    )
    unassigned_peaks = identify_unassigned_peaks(
        unassigned_peaks, sig_energies, sig_counts, bg_scaled, found_peaks
    )
    unassigned_peaks = filter_background_unassigned(
        unassigned_peaks, sig_energies, sig_counts, bg_scaled
    )
    auto_identified_isotopes = []
    ai_cfg = cfg.get("auto_identify", {})
    ai_prob_min = ai_cfg.get("line_probability_min", 0.05)
    ai_min_co_lines = ai_cfg.get("min_co_lines", 2)
    ai_min_energy_add = ai_cfg.get("min_auto_add_energy_keV", 100.0)
    if auto_identify:
        for peak in unassigned_peaks:
            if peak.get("natural_background") or not peak["candidates"]:
                continue
            top = peak["candidates"][0]
            if (
                top["confidence"] == "strong"
                and top["n_corroborating"] >= max(1, ai_min_co_lines - 1)
                and top["probability"] >= ai_prob_min
                and top["line_energy"] >= ai_min_energy_add
                and top["isotope"] not in active_isotopes
            ):
                active_isotopes.append(top["isotope"])
                auto_identified_isotopes.append(top["isotope"])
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
            unassigned_peaks = find_unassigned_peaks(
                sig_energies, sig_counts, bg_scaled, net_counts, found_peaks
            )
            unassigned_peaks = identify_unassigned_peaks(
                unassigned_peaks, sig_energies, sig_counts, bg_scaled, found_peaks
            )
            unassigned_peaks = filter_background_unassigned(
                unassigned_peaks, sig_energies, sig_counts, bg_scaled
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

    # Per-isotope activity summary and regulatory check (needed for the HTML report)
    regulatory_backend = cfg.get("regulatory", {}).get("backend", "strlschv_de")
    strl_results = {}
    sum_bg_ratio = 0.0
    iso_activity_filtered = {}
    iso_dose_filtered = {}
    if has_efficiency and activities:
        # Filter to passed peaks. Natural-background lines (214Bi, 214Pb, 208Tl,
        # annihilation, ...) are background indicators, not sample isotopes, and
        # have no gamma-table probability for activity quantification.
        natural_bg = cfg.get("isotopes", {}).get(
            "natural_background", NATURAL_BACKGROUND
        )
        natural_bases = {k.rsplit("_", 1)[0] for k in natural_bg}
        for name, act_info in activities.items():
            q = act_info.get("quality", {})
            if not q.get("pass", False):
                continue
            iso = "_".join(name.split("_")[:-1])
            if iso in natural_bases:
                continue
            if iso not in iso_activity_filtered:
                iso_activity_filtered[iso] = {
                    "activity": 0.0,
                    "activity_err_sq": 0.0,
                    "lines": [],
                }
                iso_dose_filtered[iso] = 0.0
            iso_activity_filtered[iso]["activity"] += act_info["activity"]
            iso_activity_filtered[iso]["activity_err_sq"] += (
                act_info["activity_err"] ** 2
            )
            iso_activity_filtered[iso]["lines"].append(name)
            iso_dose_filtered[iso] += dose_rates.get(name, 0.0)
        for iso in iso_activity_filtered:
            iso_activity_filtered[iso]["activity_err"] = float(
                np.sqrt(iso_activity_filtered[iso]["activity_err_sq"])
            )

        if regulatory_backend == "strlschv_de":
            strl_results, sum_bg_ratio = check_strlschv(
                iso_activity_filtered, mass
            )

    gamma_table = _load_full_gamma_table()
    iso_summary = []
    for iso in sorted(iso_activity_filtered):
        info = iso_activity_filtered[iso]
        iso_summary.append(
            {
                "isotope": iso,
                "n_lines": len(info["lines"]),
                "activity": float(info["activity"]),
                "activity_err": float(info["activity_err"]),
                "dose": float(iso_dose_filtered.get(iso, 0.0)),
                "half_life": gamma_table.get(iso, {}).get("half_life"),
                "lines": info["lines"],
            }
        )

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
        strl_rows.append(
            {
                "isotope": iso,
                "activity": float(r["activity"]),
                "activity_err": float(
                    iso_activity_filtered.get(iso, {}).get("activity_err", 0.0)
                ),
                "bq_g": float(r["Bq_g"]),
                "bq_g_limit": None if bq_g_limit is None else float(bq_g_limit),
                "ratio": None if r["ratio_Bq_g"] is None else float(r["ratio_Bq_g"]),
                "in_table": bool(r["in_table"]),
                "status": status,
                "lines": list(iso_activity_filtered.get(iso, {}).get("lines", [])),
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
        "strl_sum": float(sum_bg_ratio),
        "strl_pass": bool(
            regulatory_backend != "none"
            and sum_bg_ratio < 1.0
            and not strl_unlisted
        ),
        "strl_unlisted": bool(strl_unlisted),
        "hidden_peaks": hidden_background_peaks,
        "auto_identified_isotopes": auto_identified_isotopes,
        "regulatory_backend": regulatory_backend,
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
    )

    return {
        "folder": folder,
        "signal_path": signal_path,
        "background_path": background_path,
        "background_auto": background_auto,
        "background_delta_days": background_delta_days,
        "background_info": background_info,
        "detector": detector,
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
        "activities": activities,
        "dose_rates": dose_rates,
        "has_efficiency": has_efficiency,
        "report_file": report_file,
        "output_dir": output_dir,
        "strl_results": strl_results,
        "sum_bg_ratio": sum_bg_ratio,
    }
