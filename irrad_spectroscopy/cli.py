#!/usr/bin/env python3
"""Generic gamma spectroscopy analysis script.

Usage:
    python analyse_folder.py /path/to/measurement/folder
    python analyse_folder.py /path/to/folder --distance 20 --mass 50

The background spectrum is detected automatically: first inside the measurement
folder (``Untergrund*.Spe``), otherwise the closest-in-time file from an
``Untergrund/`` folder next to or above it (same detector preferred, see
``--background-dir`` / ``--no-background``).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from irrad_spectroscopy.analyse import analyse_measurement, DEFAULT_ISOTOPES, NATURAL_BACKGROUND
from irrad_spectroscopy.physics import combine_mda_bq
from irrad_spectroscopy.plotting import plot_signal_vs_background, plot_fitted, plot_raw, plot_net, plot_combined
from irrad_spectroscopy.utils import Tee
from irrad_spectroscopy.spec_utils import read_spe
from irrad_spectroscopy.config import get_config, load_config


def verify_calibration_peaks(sig_counts, bg_counts, sig_live, bg_live, energy_cal, tolerance_prop=0.01):
    """Verify calibration by comparing peak positions in signal and background.

    Finds significant peaks in both signal and background (scaled to same livetime),
    then matches peaks that appear in both. If calibration is correct, common
    natural peaks (e.g. K-40 at 1461 keV, Tl-208 at 2614 keV) should align.

    Uses iterative outlier rejection to estimate calibration offset from only
    well-matched peaks, then re-matches with corrected calibration.

    Matching tolerance is energy-proportional: tolerance = max(3 keV, energy * tolerance_prop)

    Returns dict with matched peaks, corrected matches, and calibration offset.
    """
    from scipy.signal import find_peaks
    from scipy.ndimage import uniform_filter1d

    min_tolerance = 3.0
    outlier_threshold = 5.0

    if bg_live is None or bg_live <= 0:
        return None

    scale = sig_live / bg_live
    bg_scaled = bg_counts.astype(float) * scale

    channels = np.arange(len(sig_counts))
    energies = energy_cal(channels)

    sig_smooth = uniform_filter1d(sig_counts.astype(float), size=5)
    bg_smooth = uniform_filter1d(bg_scaled, size=5)

    noise_sig = np.std(sig_smooth[sig_smooth > 0]) if np.any(sig_smooth > 0) else 1
    noise_bg = np.std(bg_smooth[bg_smooth > 0]) if np.any(bg_smooth > 0) else 1

    sig_peaks_idx, _ = find_peaks(sig_smooth, prominence=noise_sig * 3, distance=20)
    bg_peaks_idx, _ = find_peaks(bg_smooth, prominence=noise_bg * 3, distance=20)

    if len(sig_peaks_idx) < 2 or len(bg_peaks_idx) < 2:
        return None

    sig_energies_orig = energy_cal(sig_peaks_idx)
    bg_energies_orig = energy_cal(bg_peaks_idx)

    def find_target_peak(smooth_counts, target_energy, window_half_width_kev=45):
        expected_ch = np.argmin(np.abs(energy_cal(np.arange(len(smooth_counts))) - target_energy))
        slope_approx = (energy_cal(expected_ch + 100) - energy_cal(expected_ch)) / 100
        width_ch = int(window_half_width_kev / slope_approx)
        
        start_ch = max(0, expected_ch - width_ch)
        end_ch = min(len(smooth_counts), expected_ch + width_ch)
        
        sub_range = np.arange(start_ch, end_ch)
        if len(sub_range) == 0:
            return None
            
        max_idx = sub_range[np.argmax(smooth_counts[sub_range])]
        
        win_size = 12
        win = np.arange(max(0, max_idx - win_size), min(len(smooth_counts), max_idx + win_size + 1))
        y = smooth_counts[win]
        y_bg = np.linspace(y[0], y[-1], len(win))
        y_net = np.maximum(y - y_bg, 0)
        if np.sum(y_net) > 0:
            centroid = np.sum(win * y_net) / np.sum(y_net)
            return centroid
        return float(max_idx)

    # Locate known peaks precisely in the signal. These serve as anchor points
    # with known true energies for a robust (multi-point) linear calibration.
    cal_cfg = get_config().get("calibration", {})
    anchor_cfg = cal_cfg.get(
        "anchors",
        [
            {"name": "K40", "energy": 1460.83},
            {"name": "Tl208", "energy": 2614.53},
            {"name": "Annih", "energy": 511.0},
        ],
    )
    if isinstance(anchor_cfg, dict):
        anchor_true = {k: float(v) for k, v in anchor_cfg.items()}
    else:
        anchor_true = {
            a.get("name", f"anchor_{i}"): float(a["energy"])
            for i, a in enumerate(anchor_cfg)
        }
    anchors = []  # list of (true_energy, measured_energy_cal)
    for _name, true_e in anchor_true.items():
        ch = find_target_peak(sig_smooth, true_e)
        if ch is None:
            continue
        E_meas = energy_cal(ch)
        if abs(E_meas - true_e) < 80:
            anchors.append((true_e, E_meas))

    use_anchor_cal = len(anchors) >= 2
    if use_anchor_cal:
        # Solve  true = (1 + delta_b) * E_meas + delta_a  in a least-squares sense.
        xs = np.array([[E_meas, 1.0] for _, E_meas in anchors])
        ys = np.array([true_e for true_e, _ in anchors])
        sol, _, _, _ = np.linalg.lstsq(xs, ys, rcond=None)
        delta_b = sol[0] - 1.0
        delta_a = sol[1]

    # Do the same anchor calibration for the background spectrum. Background
    # and signal are usually taken months apart, so gain drift leaves their
    # common lines (K-40, Tl-208, annihilation) at different energies. Without
    # correcting the background too, subtraction creates fake net peaks at
    # those lines (e.g. shifted Tl-208 at 2614 keV).
    bg_anchors = []  # list of (true_energy, measured_energy_cal)
    for _name, true_e in anchor_true.items():
        ch = find_target_peak(bg_smooth, true_e)
        if ch is None:
            continue
        E_meas = energy_cal(ch)
        if abs(E_meas - true_e) < 80:
            bg_anchors.append((true_e, E_meas))

    if len(bg_anchors) >= 2:
        xs_bg = np.array([[E_meas, 1.0] for _, E_meas in bg_anchors])
        ys_bg = np.array([true_e for true_e, _ in bg_anchors])
        sol_bg, _, _, _ = np.linalg.lstsq(xs_bg, ys_bg, rcond=None)
        bg_delta_b = sol_bg[0] - 1.0
        bg_delta_a = sol_bg[1]
    else:
        bg_delta_b = 0.0
        bg_delta_a = 0.0

    def match_peaks(sig_energies, bg_energies):
        matches = []
        matched_sig = set()
        matched_bg = set()
        for i, se in enumerate(sig_energies):
            for j, be in enumerate(bg_energies):
                if j in matched_bg:
                    continue
                diff = abs(se - be)
                tolerance = max(min_tolerance, se * tolerance_prop)
                if diff < tolerance:
                    matches.append((se, be, diff))
                    matched_sig.add(i)
                    matched_bg.add(j)
                    break
        return matches, matched_sig, matched_bg

    def fit_linear_calibration(matches):
        if len(matches) < 2:
            return 0.0, 0.0, matches

        A = np.array([[se, 1.0] for se, be, diff in matches])
        y = np.array([be for se, be, diff in matches])

        x, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        m = x[0]
        c = x[1]

        delta_b = m - 1.0
        delta_a = c
        return delta_b, delta_a, matches

    def compute_linear_calibration_with_outlier_rejection(matches, max_iterations=5, outlier_threshold=5.0):
        if not matches:
            return 0.0, 0.0, matches

        for _ in range(max_iterations):
            delta_b, delta_a, _ = fit_linear_calibration(matches)

            residuals = np.array([be - (se * (1 + delta_b) + delta_a) for se, be, diff in matches])

            inliers = [(se, be, diff) for (se, be, diff), res in zip(matches, residuals)
                       if abs(res) <= max(outlier_threshold, 0.01 * max(se, be))]

            if len(inliers) == len(matches) or len(inliers) < 2:
                break
            matches = inliers

        final_delta_b, final_delta_a, _ = fit_linear_calibration(matches)
        return final_delta_b, final_delta_a, matches

    matches, _, _ = match_peaks(sig_energies_orig, bg_energies_orig)

    if not use_anchor_cal:
        k40_match_idx = None
        for idx, (se, be, diff) in enumerate(matches):
            if abs(se - 1472) < 30 and se > 1000:
                k40_match_idx = idx
                break

        if k40_match_idx is not None:
            se_k40, be_k40, diff_k40 = matches[k40_match_idx]
            matches_true_k40 = matches.copy()
            matches_true_k40[k40_match_idx] = (se_k40, TRUE_K40, abs(se_k40 - TRUE_K40))
            delta_b, delta_a, matches_clean = compute_linear_calibration_with_outlier_rejection(matches_true_k40)
        else:
            delta_b, delta_a, matches_clean = compute_linear_calibration_with_outlier_rejection(matches)

    def corrected_energy_cal(ch):
        return energy_cal(ch) * (1 + delta_b) + delta_a

    sig_energies_corr = corrected_energy_cal(sig_peaks_idx)
    # Background peaks should NOT be corrected using the signal's drift parameters
    bg_energies_corr = bg_energies_orig

    matches_corr, _, _ = match_peaks(sig_energies_corr, bg_energies_corr)

    return {
        'sig_peaks': [(float(e),) for e in sig_energies_orig],
        'bg_peaks': [(float(e),) for e in bg_energies_orig],
        'matches': [(se, be, diff) for (se, be, diff) in matches],
        'matches_corrected': [(se, be, diff) for (se, be, diff) in matches_corr],
        'slope': delta_b,
        'offset': delta_a,
        'bg_slope': bg_delta_b,
        'bg_offset': bg_delta_a,
        'n_bg_anchors': len(bg_anchors),
        'tolerance_prop': tolerance_prop,
        'n_sig_peaks': len(sig_peaks_idx),
        'n_bg_peaks': len(bg_peaks_idx),
        'n_matches': len(matches),
        'n_matches_corrected': len(matches_corr),
    }


def discover_measurement_folders(root):
    """Find measurement folders containing .Spe files under *root*.

    If *root* itself contains .Spe files it is returned as the only folder;
    otherwise subdirectories are searched recursively while skipping
    background, calibration, output and virtualenv directories.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    if any(p.is_file() and p.suffix.lower() == ".spe" for p in root.iterdir()):
        return [root]
    cfg = get_config()
    paths_cfg = cfg.get("paths", {})
    skip_dirs = {d.lower() for d in paths_cfg.get("background_dirs", [])}
    skip_dirs |= {d.lower() for d in paths_cfg.get("calibration_dirs", [])}
    skip_dirs |= {"output", "__pycache__", ".git", "venv", ".venv"}
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d.lower() not in skip_dirs
            and not d.lower().startswith("calib")
            and not d.startswith(".")
        )
        if any(f.lower().endswith(".spe") for f in filenames):
            found.append(Path(dirpath))
    return sorted(found)


def _process_folder_worker(folder_str, args_dict):
    """Worker entry point for parallel folder analysis."""
    import contextlib
    import io

    buf = io.StringIO()
    try:
        load_config(args_dict.get("config"))
        sub_args = argparse.Namespace(**args_dict)
        with contextlib.redirect_stdout(buf):
            _process_folder(Path(folder_str), sub_args)
        return {"folder": folder_str, "ok": True, "output": buf.getvalue(), "error": None}
    except BaseException as exc:  # catch SystemExit from _process_folder too
        return {
            "folder": folder_str,
            "ok": False,
            "output": buf.getvalue(),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _process_folder(folder, args):
    folder = Path(folder).resolve()
    if not folder.is_dir():
        print(f"ERROR: {folder} is not a directory")
        sys.exit(1)

    # Output directory
    output_dir = Path(args.output) if args.output else folder / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup tee for logging
    tee = Tee(output_dir / "analysis_log.txt", sys.stdout)
    sys.stdout = tee

    try:
        print(f"Analysing {folder.name} ...", flush=True)
        if args.no_fit:
            # Just plot raw spectrum
            sig_channels, sig_counts, sig_live, sig_real = read_spe(
                list(folder.glob("*.Spe"))[0]
            )
            from irrad_spectroscopy.spec_utils import rough_calibration_from_peaks
            rp = get_config().get("calibration", {}).get(
                "rough_peaks", [511.062, 1460.8]
            )
            result = rough_calibration_from_peaks(
                sig_counts, e_peak1=float(rp[0]), e_peak2=float(rp[1])
            )
            if result is None:
                print("ERROR: Could not determine calibration")
                sys.exit(1)
            energy_cal, _, _, _ = result
            sig_energies = energy_cal(sig_channels)
            plot_file = output_dir / f"{folder.name}_spectrum.pdf"
            plot_raw(sig_energies, sig_counts, plot_file, show=args.show, title=folder.name)
            return

        # Run full analysis
        results = analyse_measurement(
            folder=folder,
            calibration_path=args.calibration,
            background_path=args.background,
            distance=args.distance,
            mass=args.mass,
            isotope_labels=args.isotope,
            rough_calibration=args.rough_calibration,
            output_dir=output_dir,
            calibration_offset=0.0,
            background_dir=args.background_dir,
            auto_background=not args.no_background,
            auto_identify=args.auto_identify,
            calibration_dir=args.calibration_dir,
            detector=args.detector,
            object_size=args.object_size,
            object_offset=args.object_offset,
            quick=True,
        )

        # Print results
        prefix = folder.name
        print(f"\nMeasurement folder: {prefix}")
        print(f"  Signal: {results['signal_path'].name}")
        if results['background_path']:
            bg_name = Path(results['background_path']).name
            if results.get('background_auto'):
                print(f"  Background: {bg_name}  (auto-selected, {results.get('background_info')})")
            else:
                print(f"  Background: {bg_name}")
        print(f"  Detector: {results['detector'] or 'unknown'}")
        if results.get('detector_warning'):
            print(f"  WARNING: {results['detector_warning']}")
        if results.get('background_ratio') is not None:
            print(
                "  Background ratio (median signal/scaled bg): "
                f"{results['background_ratio']:.3f}"
            )
        if results.get('background_warning'):
            print(f"  WARNING: {results['background_warning']}")
        if results.get('background_auto') and not results['detector']:
            print("  WARNING: detector could not be detected from the file name — background was")
            print("           selected by measurement date only; check it with --background/-b")
        if results['measurement_date']:
            print(f"  Date: {results['measurement_date'].strftime('%Y-%m-%d %H:%M')}")
        for warning in results.get('reference_warnings', []):
            print(f"  WARNING: {warning['message']}")

        # Calibration info
        if results['cal_coeffs'][2] != 0:
            print(f"\nEnergy calibration:")
            print(f"  E = {results['cal_coeffs'][0]:.4f} + {results['cal_coeffs'][1]:.6f} * ch + {results['cal_coeffs'][2]:.2e} * ch^2")
        else:
            print(f"\nRough calibration:")
            print(f"  E = {results['cal_coeffs'][0]:.4f} + {results['cal_coeffs'][1]:.6f} * ch")

        print(f"  Energy range: {results['sig_energies'][0]:.1f} - {results['sig_energies'][-1]:.1f} keV")

        sc = results.get("spatial_correction")
        if sc:
            factors = ", ".join(
                f"G({k} keV)={float(v):.3f}"
                for k, v in (sc.get("factors") or {}).items()
            )
            offset_txt = ""
            if sc.get("u0_cm") or sc.get("v0_cm"):
                offset_txt = f", offset (u={sc.get('u0_cm'):g}, v={sc.get('v0_cm'):g}) cm"
            print(
                f"\nSpatial response correction: {sc['width_cm']:g} x "
                f"{sc['height_cm']:g} cm object at {sc['distance_cm']:g} cm"
                f"{offset_txt}"
            )
            if factors:
                print(f"  {factors} -> activities and dose rates multiplied by 1/G")

        # Verify calibration: compare peak positions in signal and background
        cal_check = None
        if results['background_path'] and results['energy_cal'] is not None:
            _, bg_counts_raw, bg_live_raw, _ = read_spe(results['background_path'])
            cal_check = verify_calibration_peaks(
                results['sig_counts'], bg_counts_raw,
                results['sig_live'], bg_live_raw,
                results['energy_cal'],
                tolerance_prop=float(
                    get_config().get("calibration", {}).get("tolerance_prop", 0.05)
                ),
            )
            if cal_check and cal_check['n_matches'] >= 2:
                print(f"\n  Calibration check (signal vs background peaks):")
                print(f"    Found {cal_check['n_sig_peaks']} signal peaks, "
                      f"{cal_check['n_bg_peaks']} background peaks")
                print(f"    Estimated calibration offset: {cal_check['offset']:.2f} keV")
                print(f"    Background calibration correction: slope={cal_check['bg_slope']:.6f}, offset={cal_check['bg_offset']:.2f} keV ({cal_check['n_bg_anchors']} anchors)")
                print(f"    Initial: {cal_check['n_matches']} peaks matched within 1% tolerance")
                print(f"    Corrected: {cal_check['n_matches_corrected']} peaks matched after applying offset")
                if cal_check['n_matches_corrected'] > cal_check['n_matches']:
                    print(f"    -> Found {cal_check['n_matches_corrected'] - cal_check['n_matches']} additional peaks after calibration correction")
                print(f"\n    Corrected peak matches:")
                print(f"    {'Signal E (keV)':>14s} {'Background E (keV)':>18s} {'Diff (keV)':>12s}")
                print(f"    {'-'*14} {'-'*18} {'-'*12}")
                for se, be, diff in cal_check['matches_corrected']:
                    status = "OK" if abs(diff) < 2.0 else "WARN"
                    print(f"    {se:14.2f} {be:18.2f} {diff:12.2f}  {status}")
            elif cal_check:
                print(f"\n  Calibration check: only {cal_check['n_matches']} matched peaks found (need >= 2)")
            else:
                print(f"\n  Calibration check: could not perform peak comparison")

        # Signal info
        print(f"\nLoaded signal: {len(results['sig_counts'])} channels")
        if results['sig_live'] is not None:
            print(f"  Live time: {results['sig_live']:.1f} s ({results['sig_live'] / 3600:.2f} h)")

        # Background info
        if results['background_path']:
            print(f"\nLoaded background")
            if results['scale'] != 1.0:
                print(f"  Background scale factor: {results['scale']:.4f}")

        # Full analysis (once) with any required calibration correction; the
        # first pass above was the cheap quick look used only to determine the
        # alignment correction.
        bg_slope = cal_check['bg_slope'] if cal_check else 0.0
        bg_offset = cal_check['bg_offset'] if cal_check else 0.0
        needs_corr = bool(
            cal_check
            and cal_check['n_matches'] >= 2
            and (
                abs(cal_check['offset']) > 0.1
                or abs(cal_check['slope']) > 1e-4
                or abs(bg_offset) > 0.1
                or abs(bg_slope) > 1e-4
            )
        )
        slope = cal_check['slope'] if needs_corr else 0.0
        offset = cal_check['offset'] if needs_corr else 0.0
        if not needs_corr:
            bg_slope = 0.0
            bg_offset = 0.0
        if needs_corr:
            print(f"\n  Running full analysis with linear calibration correction (signal slope={slope:.6f}, offset={offset:.2f} keV; background slope={bg_slope:.6f}, offset={bg_offset:.2f} keV) ...")
        results = analyse_measurement(
            folder=folder,
            calibration_path=args.calibration,
            background_path=results['background_path'],
            distance=args.distance,
            mass=args.mass,
            isotope_labels=args.isotope,
            rough_calibration=args.rough_calibration,
            output_dir=output_dir,
            calibration_offset=offset,
            calibration_slope=slope,
            bg_calibration_offset=bg_offset,
            bg_calibration_slope=bg_slope,
            background_dir=args.background_dir,
            auto_background=not args.no_background,
            auto_identify=args.auto_identify,
            calibration_dir=args.calibration_dir,
            detector=args.detector,
            object_size=args.object_size,
            object_offset=args.object_offset,
        )
        sig_energies = results['sig_energies']
        net_counts = results['net_counts']
        if needs_corr:
            print(f"  Report and plots regenerated with corrected energies")

        # Get background live time from background file
        bg_live = None
        if results['background_path']:
            _, _, bg_live, _ = read_spe(results['background_path'])

        plot_svbg = output_dir / f"{prefix}_signal_vs_background.pdf"
        if results['bg_scaled'] is not None:
            plot_signal_vs_background(
                sig_energies, results['sig_counts'], results['bg_scaled'], net_counts,
                results['sig_live'], bg_live, results['scale'], plot_svbg, show=args.show,
            )
        else:
            print("\n*** WARNING: No background spectrum found — "
                  "signal-vs-background plot skipped (net = signal) ***")

        plot_file_raw = output_dir / f"{prefix}_raw.pdf"
        plot_raw(sig_energies, results['sig_counts'], plot_file_raw, show=args.show, title=f"{prefix} Raw Spectrum")

        plot_file_net = output_dir / f"{prefix}_net.pdf"
        plot_net(sig_energies, net_counts, plot_file_net, show=args.show, title=f"{prefix} Background-Subtracted")

        plot_file_combined = output_dir / f"{prefix}_signal_background_combined.pdf"
        plot_combined(
            sig_energies, results['sig_counts'], results['bg_scaled'],
            plot_file_combined, show=args.show,
            title=f"{prefix} Signal + Background",
            found_peaks=results['found_peaks'], scale=results['scale'],
            activities=results.get('activities'),
        )

        # Print peaks
        found_peaks = results['found_peaks']
        print(f"\nFound {len(found_peaks)} peaks")
        for name, pk in sorted(found_peaks.items(), key=lambda x: x[1]["peak_fit"]["popt"][0]):
            mu = pk["peak_fit"]["popt"][0]
            h = pk["peak_fit"]["popt"][-1]
            sig = pk["peak_fit"]["popt"][1]
            mu_err = pk["peak_fit"]["perr"][0]
            print(f"  {name:<20s} E={mu:8.2f} +/- {mu_err:.2f} keV  sigma={sig:.2f} keV  h={h:.0f}")

        hidden = results.get('hidden_background_peaks') or []
        if hidden:
            hidden_str = ', '.join(
                f"{h['name']}@{h['energy']:.1f}" for h in hidden
            )
            print(f"\nHidden {len(hidden)} background-dominated peak(s) "
                  f"(bg peak within resolution, signal <= 1.5x bg): {hidden_str}")

        if results.get('auto_identified_isotopes'):
            print(f"\nAuto-identified isotopes added to fit: "
                  f"{', '.join(results['auto_identified_isotopes'])}")

        unassigned = results.get('unassigned_peaks') or []
        if unassigned:
            print(f"\nUnassigned significant peaks: {len(unassigned)}")
            for p in unassigned:
                parts = []
                xr = p.get('xray_candidates') or []
                if xr:
                    parts.append('X-ray: ' + "; ".join(
                        f"{x['name']} @ {x['line_energy']:.2f} keV ({x['confidence']})"
                        for x in xr[:3]
                    ))
                if p.get('natural_background'):
                    parts.append(f"natural background: {p['natural_background']}")
                else:
                    cands = p.get('candidates') or []
                    cand_str = "; ".join(
                        f"{c['isotope']} @ {c['line_energy']:.2f} keV "
                        f"(p={c['probability']:.2f}, {c['confidence']}, "
                        f"{c['n_corroborating']}/{c['n_expected']} co-lines)"
                        for c in cands[:3]
                    )
                    if cand_str:
                        parts.append(cand_str)
                cand_str = " | ".join(parts) or "no gamma-table match"
                net_area = p.get('net_area', 0.0)
                print(f"  E={p['energy']:8.2f} keV  net={net_area:8.1f}  "
                      f"signif={p['significance']:4.1f}σ  -> {cand_str}")
        else:
            print("\nNo unassigned significant peaks found.")

        compton_features = results.get('compton_features') or []
        if compton_features:
            print(f"\nCompton review: {len(compton_features)} region(s) — predictions, "
                  f"not detections (see HTML Peak Review)")

        response = results.get('detector_response')
        if response:
            parents = ', '.join(f"{p['energy']:.2f} keV" for p in response['screening']
                                if p['selected'])
            detail = response.get('reason') or parents
            print(f"Detector response (diagnostic only): {response['status']}"
                  + (f" — {detail}" if detail else ""))

        estimate = results.get('response_estimation')
        if estimate:
            print(f"Activity estimation: {estimate['method']} — {estimate['reason']} "
                  f"({len(estimate['local_decisions'])} local continuum decisions)")

        exp_lines = results.get('expected_lines') or []
        if exp_lines:
            n_missing = sum(1 for el in exp_lines if el.get('status') == 'missing')
            n_listed = len(exp_lines)
            print(
                f"\nExpected gamma lines of identified isotopes: "
                f"{n_listed} considered, {n_listed - n_missing} observed/covered, "
                f"{n_missing} not observed"
            )
            print("  (see HTML report tab 'Expected Gamma Lines')")

        # Fitted plot
        from irrad_spectroscopy.spectroscopy import interpolate_bkg
        if results.get('calibration_slope', 0.0) != 0.0 or results.get('calibration_offset', 0.0) != 0.0:
            _slope = results['calibration_slope']
            _offset = results['calibration_offset']
            corrected_energy_cal = lambda ch: results['energy_cal'](ch) * (1 + _slope) + _offset
            bkg = interpolate_bkg(counts=net_counts, channels=np.arange(len(net_counts)), energy_cal=corrected_energy_cal)
        else:
            bkg = interpolate_bkg(counts=net_counts, channels=np.arange(len(net_counts)), energy_cal=results['energy_cal'])
        plot_file_fit = output_dir / f"{prefix}_fitted.pdf"
        plot_fitted(
            sig_energies, net_counts, found_peaks, bkg, plot_file_fit,
            show=args.show, title=f"{prefix} — Background-Subtracted Spectrum with Peak Fits",
            activities=results.get('activities'),
        )

        print(f"\nInteractive peak review: {os.path.relpath(results['report_file'])}")

        try:
            lz_cfg = get_config().get("report", {}).get("laufzettel", {}) or {}
        except Exception:
            lz_cfg = {}
        if lz_cfg.get("enabled"):
            from irrad_spectroscopy.laufzettel import generate_laufzettel

            try:
                laufzettel_path = generate_laufzettel(
                    results,
                    output_path=output_dir / f"{prefix}_Laufzettel.tex",
                    config=get_config(),
                )
                print(
                    f"Freimessung Laufzettel: "
                    f"{os.path.relpath(laufzettel_path)}"
                )
                pdf_path = laufzettel_path.with_suffix(".pdf")
                if pdf_path.is_file():
                    print(
                        f"Freimessung Laufzettel PDF: "
                        f"{os.path.relpath(pdf_path)}"
                    )
            except Exception as exc:
                print(f"  WARNING: could not generate Freimessung Laufzettel: {exc}")

        # Activity and dose results
        if results['has_efficiency']:
            activities = results['activities']
            dose_rates = results['dose_rates']

            print(f"\n{'='*100}")
            print(f"  ACTIVITY AND DOSE RATE ESTIMATES  (distance: {results['distance_cm']:.0f} cm)")
            print(f"{'='*100}")
            print(f"  {'Peak':<22s} {'E (keV)':>8s} {'Fit':>10s} {'Count':>10s} {'Ratio':>6s} {'Signif':>7s} "
                  f"{'χ²':>6s} {'Quality':>9s} {'Activity (Bq)':>15s} {'MDA (Bq)':>12s} {'Dose (uSv/h)':>14s} {'Fit status':>10s}")
            print(f"  {'-'*22} {'-'*8} {'-'*10} {'-'*10} {'-'*6} {'-'*7} {'-'*6} {'-'*9} {'-'*15} {'-'*12} {'-'*14} {'-'*10}")

            for name in sorted(activities.keys(), key=lambda x: activities[x]['energy']):
                a = activities[name]
                d = dose_rates[name]
                if a['activity'] > 0:
                    ratio = a['net_area'] / a['counting_net'] if a['counting_net'] > 0 else 0
                    q = a.get('quality', {})
                    q_str = f"χ{'✓' if q.get('chi2') else '✗'}σ{'✓' if q.get('sigma') else '✗'}R{'✓' if q.get('ratio') else '✗'}S{'✓' if q.get('significance') else '✗'}"
                    status = "PASS" if q.get('pass', False) else "FAIL"
                    mda = a.get('mda_bq')
                    mda_str = f"{mda:12.2e}" if mda is not None else f"{'n/a':>12s}"
                    print(f"  {name:<22s} {a['energy']:8.2f} {a['net_area']:10.0f} "
                          f"{a['counting_net']:10.0f} {ratio:6.2f} {a['significance']:7.1f} "
                          f"{a.get('chi2_red', 0):6.2f} {q_str:>9s} "
                          f"{a['activity']:10.2e} +/- {a['activity_err']:.2e} "
                          f"{mda_str} {d:14.6f} {status:>10s}")

            # Isotopes: prefer the global hypothesis-fit result computed by
            # analyse_measurement; fall back to weighted per-line mean.
            natural_bases = {k.rsplit('_', 1)[0] for k in NATURAL_BACKGROUND}
            iso_activity_filtered = results.get('iso_activity')
            iso_dose_filtered = results.get('iso_dose')
            if iso_activity_filtered is None or iso_dose_filtered is None:
                iso_activity_filtered = {}
                iso_dose_filtered = {}
                _agg = {}
                for name, act_info in activities.items():
                    q = act_info.get('quality', {})
                    if not q.get('pass', False):
                        continue
                    iso = '_'.join(name.split('_')[:-1])
                    if iso in natural_bases:
                        continue
                    if iso not in _agg:
                        _agg[iso] = {'sum_w': 0.0, 'sum_wx': 0.0, 'dose_coeff': 0.0, 'lines': []}
                    _act = float(act_info['activity'])
                    _err = float(act_info.get('activity_err', 0.0) or 0.0)
                    _w = 1.0 / (_err * _err) if (_err > 0 and np.isfinite(_err)) else 1.0
                    _agg[iso]['sum_w'] += _w
                    _agg[iso]['sum_wx'] += _w * _act
                    if _act > 0:
                        _agg[iso]['dose_coeff'] += dose_rates.get(name, 0.0) / _act
                    _agg[iso]['lines'].append(name)
                for iso, _d in _agg.items():
                    _sw = _d['sum_w']
                    _act = float(_d['sum_wx'] / _sw) if _sw > 0 else 0.0
                    _err = float(np.sqrt(1.0 / _sw)) if _sw > 0 else 0.0
                    iso_activity_filtered[iso] = {'activity': _act, 'activity_err': _err, 'lines': _d['lines']}
                    iso_dose_filtered[iso] = _act * _d.get('dose_coeff', 0.0)

            n_pass = sum(1 for a in activities.values() if a.get('quality', {}).get('pass', False))
            n_fail = len(activities) - n_pass
            print(f"\n  (Using {n_pass} peaks whose peak fit passed the quality checks for isotope "
                  f"summation and Freigabeberechnung, {n_fail} failed peaks excluded)")

            print(f"\n{'='*90}")
            print(f"  ISOTOPES (global hypothesis fit / weighted line combination)")
            print(f"{'='*90}")
            print(f"  {'Isotope':<20s} {'Lines':>6s} {'Activity (Bq)':>25s} {'Dose Rate (uSv/h)':>20s} {'Half-life':>15s}")
            print(f"  {'-'*20} {'-'*6} {'-'*25} {'-'*20} {'-'*15}")

            try:
                from irrad_spectroscopy.spec_utils import get_isotope_info
                half_lives = get_isotope_info(info='half_life')
            except Exception:
                half_lives = {}

            total_dose = 0.0
            for iso in sorted(iso_activity_filtered.keys()):
                a = iso_activity_filtered[iso]
                d = iso_dose_filtered[iso]
                total_dose += d
                if a['activity'] > 0:
                    hl_raw = half_lives.get(iso)
                    if hl_raw is not None:
                        hl_days = hl_raw / 86400.0
                        if hl_days < 1:
                            hl_str = f"{hl_days * 24:.1f} h"
                        elif hl_days < 365:
                            hl_str = f"{hl_days:.1f} d"
                        else:
                            hl_str = f"{hl_days / 365.25:.1f} y"
                    else:
                        hl_str = "n/a"
                    n_found = len(a.get('lines', []))
                    print(f"  {iso:<20s} {n_found:2d}/- {a['activity']:10.2e} +/- {a['activity_err']:.2e}  "
                          f"{d:20.6f} {hl_str:>15s}")

            print(f"\n  TOTAL DOSE RATE at {results['distance_cm']:.0f} cm: {total_dose:.6f} uSv/h")
            _geom = get_config().get("geometry", {})
            contact_cm = float(_geom.get("contact_distance_cm", 1.0))
            annual_hours = float(_geom.get("annual_hours", 8760.0))
            R_CONTACT = contact_cm / 100.0
            R_MEASURED = results['distance_cm'] / 100.0
            if R_MEASURED > R_CONTACT:
                total_dose_contact = total_dose * (R_MEASURED / R_CONTACT) ** 2
                print(f"  Contact dose rate ({contact_cm:.0f} cm): {total_dose_contact:.6f} uSv/h  "
                      f"(inverse square law from {results['distance_cm']:.0f}cm)")
            if total_dose > 0:
                print(f"  Annual dose (x{annual_hours:.0f} h): {total_dose * annual_hours:.2f} uSv/y = {total_dose * annual_hours / 1000:.4f} mSv/y")

            backend = results.get("regulatory_backend", "strlschv_de")
            if backend == "none" or not results.get("strl_results"):
                print(f"\n  Regulatory check skipped (regulatory.backend = {backend})")
            else:
                # StrlSchV
                strl_results = results['strl_results']
                sum_bg_ratio = results['sum_bg_ratio']
    
                print(f"\n{'='*90}")
                print(f"  STRLSCHV ANLAGE 4 — FREIGABEBERECHNUNG")
                print(f"  Sample mass: {results['mass_g']:.1f} g ({results.get('mass_source', 'unknown')})")
                print(f"{'='*90}")
                print(f"  {'Isotope':<14s} {'Activity ± err (Bq)':>25s} {'Bq/g':>12s} "
                      f"{'MDA/g':>10s} {'FG Bq/g':>10s} {'Ratio':>8s} {'Status':>10s}")
                print(f"  {'-'*14} {'-'*25} {'-'*12} {'-'*10} {'-'*10} {'-'*8} {'-'*10}")
    
                for iso in sorted(strl_results.keys()):
                    r = strl_results[iso]
                    if r['activity'] <= 0:
                        continue
                    act_err = iso_activity_filtered.get(iso, {}).get('activity_err', 0)
                    # Recompute isotope MDA/g from the same per-line definition
                    # used by the HTML report.
                    mdas = []
                    for line_name in iso_activity_filtered.get(iso, {}).get('lines', []):
                        mda = (activities.get(line_name) or {}).get('mda_bq')
                        try:
                            mda = float(mda)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(mda) and mda > 0:
                            mdas.append(mda)
                    iso_mda = combine_mda_bq(mdas)
                    mda_per_g = (
                        iso_mda / float(results['mass_g'])
                        if iso_mda is not None and float(results['mass_g']) > 0
                        else None
                    )
                    mda_g_str = f"{mda_per_g:10.2e}" if mda_per_g is not None else f"{'n/a':>10s}"
                    act_str = f"{r['activity']:10.2e} +/- {act_err:.2e}"
                    if not r['in_table']:
                        print(f"  {iso:<14s} {act_str:>25s} {r['Bq_g']:12.2e} "
                              f"{mda_g_str} {'n/a':>10s} {'n/a':>8s} {'NOT LISTED':>10s}")
                    else:
                        fg_bg = f"{r['Bq_g_limit']:.1e}" if r['Bq_g_limit'] != float('inf') else "UL"
                        if r['Bq_g_limit'] == float('inf'):
                            status = 'OK'
                        elif r['ratio_Bq_g'] > 1.0:
                            status = 'FAIL'
                        else:
                            status = 'OK'
                        print(f"  {iso:<14s} {act_str:>25s} {r['Bq_g']:12.2e} "
                              f"{mda_g_str} {fg_bg:>10s} {r['ratio_Bq_g']:8.4f} {status:>10s}")
    
                unlisted = any(
                    (not r['in_table']) and r['activity'] > 0
                    for r in strl_results.values()
                )
                print(f"\n  Summenformel (Bq/g): sum(Ci / FGi) = {sum_bg_ratio:.6f}")
                if unlisted:
                    print("  RESULT: MANUAL ASSESSMENT REQUIRED — isotope(s) not listed "
                          "in StrlSchV Anlage 4")
                elif sum_bg_ratio < 1.0:
                    print(f"  RESULT: PASS — Summe < 1, uneingeschränkte Freigabe möglich")
                else:
                    print(f"  RESULT: FAIL — Summe >= 1")
        else:
            print(f"\n*** WARNING: No .geff efficiency file found — skipping activity/dose calculation ***")

            print(f"\n{'='*100}")
            print(f"  PEAK ANALYSIS (no efficiency file — activity/dose not calculated)")
            print(f"{'='*100}")
            print(f"  {'Peak':<22s} {'E (keV)':>8s} {'Fit':>10s} {'Count':>10s} {'Ratio':>6s} {'Signif':>7s} {'χ²':>6s}")
            print(f"  {'-'*22} {'-'*8} {'-'*10} {'-'*10} {'-'*6} {'-'*7} {'-'*6}")

            for name in sorted(found_peaks.keys(), key=lambda x: found_peaks[x]['peak_fit']['popt'][0]):
                pk = found_peaks[name]
                popt = pk['peak_fit']['popt']
                mu = popt[0]
                height = popt[2]

                low_e, high_e = pk['peak_fit']['int_lims']
                ch_range = np.where((sig_energies >= low_e) & (sig_energies <= high_e))[0]
                net_area = float(np.sum(net_counts[ch_range]))
                print(f"  {name:<22s} {mu:8.2f} {net_area:10.0f} {'-':>10s} {'-':>6s} {height:7.1f} "
                      f"{pk['peak_fit'].get('chi2_red', 0):6.2f}")

        print(f"\nHTML report: {Path(results['report_file']).resolve()}")

    finally:
        sys.stdout = tee.orig
        tee.file.close()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyse a measurement folder containing GammaVision .Spe files. "
            "If the path contains no .Spe files directly, measurement folders "
            "are discovered recursively."
        )
    )
    parser.add_argument(
        "folder",
        help="Path to a measurement folder or a parent directory containing measurement folders",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML configuration file or bundled preset name (hiskp, generic). "
             "Default: bundled hiskp preset; custom YAML and generic start from "
             "the neutral built-in defaults",
    )
    parser.add_argument(
        "--detector",
        default=None,
        help="Detector name (overrides filename/header detection)",
    )
    parser.add_argument(
        "--calibration-dir",
        default=None,
        help="Additional directory to search for detector calibrations",
    )
    parser.add_argument(
        "--background",
        "-b",
        default=None,
        help="Path to background .Spe file (auto-detected from background_dirs if not given)",
    )
    parser.add_argument(
        "--background-dir",
        default=None,
        help="Directory to search for background spectra (default: configured background_dirs "
             "next to or above the measurement folder)",
    )
    parser.add_argument(
        "--no-background",
        action="store_true",
        help="Do not use any background spectrum (no subtraction)",
    )
    parser.add_argument(
        "--calibration",
        "-c",
        default=None,
        help="Path to .gcal calibration file (auto-detected if not given)",
    )
    parser.add_argument(
        "--rough-calibration",
        "-r",
        action="store_true",
        help="Use rough calibration from annihilation (511 keV) and K-40 (1461 keV) peaks",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output directory (default: <folder>/output)",
    )
    parser.add_argument(
        "--distance",
        "-d",
        type=float,
        default=None,
        help="Source-detector distance in cm (default: geometry.distance_cm from config, 30 cm)",
    )
    parser.add_argument(
        "--object-size",
        "--object-dimensions",
        nargs=2,
        type=float,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Apply spatial response correction for a uniformly emitting "
             "centred rectangular object of size WIDTH x HEIGHT cm in front of "
             "the detector (requires spatial_response in the active config, "
             "e.g. --config hiskp or a custom config)",
    )
    parser.add_argument(
        "--object-offset",
        nargs=2,
        type=float,
        metavar=("U", "V"),
        default=None,
        help="Lateral offset of the object centre in cm (default: centred on axis)",
    )
    parser.add_argument(
        "--no-fit",
        action="store_true",
        help="Skip peak fitting, only plot raw spectrum",
    )
    parser.add_argument(
        "--auto-identify",
        action="store_true",
        help="Detect unexplained peaks and automatically add confidently "
             "identified isotopes from the full gamma table",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show plots interactively instead of just saving",
    )
    parser.add_argument(
        "--isotope",
        "-i",
        nargs="*",
        default=None,
        help="Isotope labels to look for (default: isotopes.search from config)",
    )
    parser.add_argument(
        "--mass",
        "-m",
        type=float,
        default=None,
        help="Sample mass in g for Bq/g calculation (default: read from folder metadata, else 100 g)",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel worker processes when analysing multiple "
             "measurement folders (default: 1; use 0 for all CPU cores)",
    )
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"Could not load configuration: {exc}")


    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        print(f"ERROR: {folder} is not a directory")
        sys.exit(1)

    folders = discover_measurement_folders(folder)
    if not folders:
        print(f"ERROR: No measurement folders containing .Spe files found under {folder}")
        sys.exit(1)

    if len(folders) > 1:
        print(f"Discovered {len(folders)} measurement folder(s) under {folder}")

    failed = []
    jobs = int(args.jobs or 0)
    if jobs <= 0:
        jobs = min(len(folders), os.cpu_count() or 1)
    jobs = max(1, min(jobs, len(folders)))

    tasks = []
    for sub in folders:
        sub_args = args
        if len(folders) > 1 and args.output:
            sub_args = argparse.Namespace(**vars(args))
            sub_args.output = str(Path(args.output) / sub.name)
        tasks.append((sub, sub_args))

    if jobs > 1 and len(tasks) > 1:
        if args.show:
            parser.error("--show cannot be combined with --jobs > 1")
        from concurrent.futures import ProcessPoolExecutor

        print(f"Running {len(tasks)} measurement folders with {jobs} worker(s)...")
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            future_map = {
                executor.submit(
                    _process_folder_worker, str(sub), dict(vars(sub_args))
                ): sub
                for sub, sub_args in tasks
            }
            from concurrent.futures import as_completed

            for fut in as_completed(future_map):
                sub = future_map[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    failed.append((sub, exc))
                    print(f"ERROR analysing {sub}: {exc}", file=sys.stderr)
                    continue
                if res.get("output"):
                    print(res["output"], end="")
                if not res.get("ok"):
                    exc = RuntimeError(res.get("error") or "unknown error")
                    failed.append((sub, exc))
                    print(f"ERROR analysing {sub}: {res.get('error')}", file=sys.stderr)
    else:
        for sub, sub_args in tasks:
            try:
                _process_folder(sub, sub_args)
            except Exception as exc:
                failed.append((sub, exc))
                print(f"ERROR analysing {sub}: {exc}", file=sys.stderr)

    if failed:
        print(f"\n{len(failed)} of {len(folders)} measurement folder(s) failed:")
        for sub, exc in failed:
            print(f"  {sub}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
