"""Apply supported local response decisions and select a calibrated activity estimate."""

from pathlib import Path

import numpy as np

from .physics import gamma_dose_rate


def apply_local_decisions(found, unassigned, decisions, sigma):
    """Filter only explicitly identified candidates. Preserve the source fits for review."""
    by_id = {d["peak_id"]: d for d in decisions}
    # Block the raw count fallback only where a local narrow-line test has
    # already been performed. Existing resolved photopeaks still take priority.
    windows = []
    for key, peak in list(found.items()):
        decision = by_id.get(key)
        if not decision:
            continue
        if decision["action"] == "suppress":
            del found[key]
        else:
            found[key] = {**peak, "response_area": decision}
    kept = []
    for i, peak in enumerate(unassigned):
        decision = by_id.get(f"unassigned_{i}")
        if decision:
            if decision["action"] == "suppress":
                continue
            area, err = decision["area_counts"], decision["area_error_counts"]
            previous = float(peak["net_area"])
            err = float(np.hypot(max(err, float(peak["net_area_err"])), area - previous))
            decision["reported_area_error_counts"] = err
            peak = {
                **peak,
                "net_area": area,
                "net_area_err": err,
                "significance": area / err,
                "response_area": decision,
            }
        kept.append(peak)
    for decision in decisions:
        if decision["action"] == "suppress":
            center = decision["energy_keV"]
            half_width = 2 * max(float(decision.get("sigma_keV", sigma)), sigma)
            windows.append((center - half_width, center + half_width))
    return kept, windows


def calibrated_estimate(
    config,
    detector,
    distance,
    geff_path,
    extended,
    energies,
    counts,
    errors,
    live_time,
    gamma_table,
    activities,
    doses,
):
    """Replace isotope totals atomically, never add response counts to photopeak counts.

    Per-line measurements and the original hypothesis remain available for
    audit. If any isotope fails, retain the entire photopeak solution.
    """
    from .full_spectrum import fit_full_spectrum
    from .response_calibration import load_calibration
    from .spec_utils import read_geff

    result = {"method": "photopeaks", "status": "fallback"}
    if not config.get("full_spectrum", True):
        return {**result, "status": "disabled", "reason": "full-spectrum fitting disabled"}
    if not activities:
        return {**result, "reason": "no accepted photopeak activities"}
    if set(activities) != set(doses):
        return {**result, "reason": "incomplete photopeak dose estimates"}
    if extended:
        return {**result, "reason": "no response calibration for extended or offset source"}
    path = config.get("calibration_file")
    if not path and geff_path:
        path = Path(geff_path).with_suffix(".response.json")
    if not path or not Path(path).is_file():
        return {**result, "reason": "no validated absolute response calibration"}
    if not detector:
        return {**result, "reason": "unknown detector"}
    try:
        calibration = load_calibration(path, detector, distance, energies)
        result["calibration_id"] = calibration["calibration_id"]
        if geff_path is None:
            return {**result, "reason": "no independent photopeak efficiency calibration"}
        efficiency, eff_energies, _ = read_geff(geff_path)
        tolerance = float(config.get("max_efficiency_relative_difference", 0.2))
        if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
            return {**result, "reason": "invalid efficiency comparison tolerance"}
        for line in calibration["lines"]:
            if not min(eff_energies) <= line["energy_keV"] <= max(eff_energies):
                return {
                    **result,
                    "reason": "reference energy outside photopeak efficiency calibration",
                }
            expected = float(efficiency(line["energy_keV"]))
            measured = float(line["peak_efficiency"])
            if (
                expected <= 0
                or not np.isfinite(expected)
                or abs(measured / expected - 1) > tolerance
            ):
                return {
                    **result,
                    "reason": f"response and photopeak efficiency disagree at {line['energy_keV']:.2f} keV",
                }
        fit = fit_full_spectrum(
            energies,
            counts,
            errors,
            live_time,
            sorted(activities),
            gamma_table,
            calibration,
            config,
        )
        result["fit"] = fit
        if fit["status"] != "accepted":
            return {**result, "reason": fit["reason"]}
        estimates = fit["activities"]
        if set(estimates) != set(activities):
            return {**result, "reason": "incomplete isotope coverage"}
        updates = {}
        for iso, previous in activities.items():
            candidate = estimates[iso]
            a, da = float(candidate["activity"]), float(candidate["activity_err"])
            old, err = float(previous["activity"]), float(previous["activity_err"])
            if (
                not np.isfinite([a, da, old, err]).all()
                or min(a, da, old, err) <= 0
                or not candidate["significant"]
            ):
                return {**result, "reason": f"{iso}: unreliable activity or uncertainty"}
            # Both estimates use the same spectrum. This is a conservative
            # consistency veto, not an independent-measurements significance.
            if abs(a - old) > config.get("max_activity_pull", 3.0) * max(da, err):
                return {**result, "reason": f"{iso}: disagreement with photopeak estimate"}
            # Emissions, not detector outcomes, determine dose. All catalogue
            # lines used in the absolute response contribute exactly once.
            coeff = sum(
                gamma_dose_rate(float(e), float(p), 1.0, distance)
                for e, p, _ in gamma_table[iso]["lines"]
                if p > 0
            )
            if not np.isfinite(coeff) or coeff <= 0:
                return {**result, "reason": f"{iso}: invalid dose coefficient"}
            updates[iso] = (a, da, coeff)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RuntimeError,
        np.linalg.LinAlgError,
    ) as exc:
        return {**result, "reason": f"calibration or fit rejected: {exc}"}

    result["photopeaks"] = {
        iso: {
            "activity": float(info["activity"]),
            "activity_err": float(info["activity_err"]),
            "dose": float(doses[iso]),
        }
        for iso, info in activities.items()
    }
    for iso, (a, da, coeff) in updates.items():
        activities[iso].update(
            activity=a, activity_err=da, method="full_spectrum", dose_err=da * coeff
        )
        doses[iso] = a * coeff
    return {
        **result,
        "method": "full_spectrum",
        "status": "accepted",
        "reason": "validated absolute response and consistent photopeaks",
    }
