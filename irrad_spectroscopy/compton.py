"""Compton review core: found_peaks with popt/perr are parents; unassigned are observations only."""

import math

import numpy as np

M_ELECTRON_KEV = 510.999
DEFAULT_SIGMA_KEV = 0.65
DEFAULT_MIN_PARENT_SIGNIFICANCE = 10.0
DEFAULT_N_SIGMA = 3.0
DEFAULT_MARGIN_KEV = {"edge": 2.0, "backscatter": 4.0}
PARENT_SIGMA_RATIO_MIN = 0.45
PARENT_SIGMA_RATIO_MAX = 1.6


def _positive_finite(value):
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("energy_keV must be a finite positive number") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError("energy_keV must be a finite positive number")
    return val


def backscatter_energy(energy_keV):
    """Photon energy after 180 degree Compton scattering, in keV."""
    energy = _positive_finite(energy_keV)
    return energy * M_ELECTRON_KEV / (M_ELECTRON_KEV + 2.0 * energy)


def compton_edge_energy(energy_keV):
    """Maximum single-scatter deposit (Compton edge), in keV."""
    energy = _positive_finite(energy_keV)
    return 2.0 * energy * energy / (M_ELECTRON_KEV + 2.0 * energy)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value if value is None or isinstance(value, str) else str(value)


def _finite(value):
    try:
        val = float(value)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _as_array(values):
    try:
        return np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _config_values(config):
    config = config or {}
    margins = config.get("margin_keV") if isinstance(config.get("margin_keV"), dict) else {}
    min_sig = _finite(config.get("min_parent_significance", DEFAULT_MIN_PARENT_SIGNIFICANCE))
    n_sigma = _finite(config.get("n_sigma", DEFAULT_N_SIGMA))
    edge_m = _finite(margins.get("edge", DEFAULT_MARGIN_KEV["edge"]))
    back_m = _finite(margins.get("backscatter", DEFAULT_MARGIN_KEV["backscatter"]))
    max_obs = _finite(config.get("max_observation_sigma_ratio", 2.5))
    max_chi2 = _finite(config.get("max_chi2_red", 5.0))
    return {
        "min_parent_significance": max(
            0.0, DEFAULT_MIN_PARENT_SIGNIFICANCE if min_sig is None else min_sig
        ),
        "n_sigma": max(0.0, DEFAULT_N_SIGMA if n_sigma is None else n_sigma),
        "margin_keV": {
            "edge": max(0.0, DEFAULT_MARGIN_KEV["edge"] if edge_m is None else edge_m),
            "backscatter": max(
                0.0, DEFAULT_MARGIN_KEV["backscatter"] if back_m is None else back_m
            ),
        },
        "max_observation_sigma_ratio": 2.5 if max_obs is None else max_obs,
        "max_chi2_red": 5.0 if max_chi2 is None else max_chi2,
    }


def _found_parents(found_peaks, sigma_keV, cfg):
    """Select parents from real found_peaks (dict name -> {'peak_fit': ...}).

    fit_peak works in energy space: height is counts/bin, sigma is keV. The
    approximate area relative error is hypot(dsigma/sigma, dheight/height)
    (the fit does not expose the width-height covariance);
    bin width cancels, so area SNR = 1 / rel_err.
    """
    candidates = []
    for peak_id, entry in (found_peaks or {}).items():
        fit = entry.get("peak_fit") if isinstance(entry, dict) else None
        if not isinstance(fit, dict):
            continue
        popt, perr = fit.get("popt"), fit.get("perr")
        if popt is None or perr is None or len(popt) < 3 or len(perr) < 3:
            continue
        mu, sigma, height = _finite(popt[0]), _finite(popt[1]), _finite(popt[2])
        dsigma, dheight = _finite(perr[1]), _finite(perr[2])
        if None in (mu, sigma, height, dsigma, dheight):
            continue
        sigma = abs(sigma)
        if mu <= 0 or sigma <= 0 or height <= 0 or fit.get("sigma_at_bound", False):
            continue
        if not (PARENT_SIGMA_RATIO_MIN <= sigma / sigma_keV <= PARENT_SIGMA_RATIO_MAX):
            continue
        if dsigma <= 0 or dheight <= 0:
            continue
        rel_err = math.hypot(dsigma / sigma, dheight / height)
        if not math.isfinite(rel_err) or rel_err <= 0:
            continue
        significance = 1.0 / rel_err
        if significance < cfg["min_parent_significance"]:
            continue
        candidates.append(
            {"parent_id": str(peak_id), "energy": mu, "sigma": sigma, "significance": significance}
        )
    candidates.sort(key=lambda p: -p["significance"])
    parents = []
    for cand in candidates:
        if any(
            abs(cand["energy"] - kept["energy"]) <= max(0.35, 0.4 * (cand["sigma"] + kept["sigma"]))
            for kept in parents
        ):
            continue
        parents.append(cand)
    parents.sort(key=lambda p: p["energy"])
    return parents


def _collect_observations(found_peaks, unassigned_peaks):
    observations = []
    for peak_id, entry in (found_peaks or {}).items():
        fit = entry.get("peak_fit") if isinstance(entry, dict) else None
        if not isinstance(fit, dict):
            continue
        popt = fit.get("popt")
        if popt is None or len(popt) < 2:
            continue
        energy, sigma = _finite(popt[0]), _finite(popt[1])
        if energy is None or sigma is None:
            continue
        observations.append(
            {
                "peak_id": str(peak_id),
                "energy_keV": energy,
                "sigma": abs(sigma),
                "sigma_at_bound": bool(fit.get("sigma_at_bound", False)),
                "chi2_red": _finite(fit.get("chi2_red")),
            }
        )
    for index, entry in enumerate(unassigned_peaks or []):
        if not isinstance(entry, dict):
            continue
        energy = _finite(entry.get("energy"))
        if energy is None:
            continue
        sigma = _finite(entry.get("sigma"))
        observations.append(
            {
                "peak_id": str(entry.get("peak_id", entry.get("id", f"unassigned_{index}"))),
                "energy_keV": energy,
                "sigma": abs(sigma) if sigma is not None else None,
                "sigma_at_bound": bool(entry.get("sigma_at_bound", False)),
                "chi2_red": _finite(entry.get("chi2_red")),
            }
        )
    return observations


def review_compton_features(
    energies, net_counts, errors, found_peaks, unassigned_peaks, sigma_keV, config
):
    """Return JSON-safe Compton review records for one fit pass."""
    config = config or {}
    energy_arr = _as_array(energies)
    finite = energy_arr[np.isfinite(energy_arr)]
    if finite.size == 0:
        return []
    low_range, high_range = float(finite.min()), float(finite.max())
    sigma = _finite(sigma_keV)
    sigma = sigma if sigma and sigma > 0 else DEFAULT_SIGMA_KEV
    cfg = _config_values(config)
    predictions = []
    for parent in _found_parents(found_peaks, sigma, cfg):
        for kind, predicted in (
            ("edge", compton_edge_energy(parent["energy"])),
            ("backscatter", backscatter_energy(parent["energy"])),
        ):
            if low_range <= predicted <= high_range:
                predictions.append(
                    {
                        "kind": kind,
                        "parent_id": parent["parent_id"],
                        "parent_energy_keV": parent["energy"],
                        "energy_keV": predicted,
                        "_half_width_keV": cfg["n_sigma"] * sigma + cfg["margin_keV"][kind],
                    }
                )
    if not predictions:
        return []
    predictions.sort(key=lambda p: (p["energy_keV"] - p["_half_width_keV"], p["energy_keV"]))
    groups = []
    for pred in predictions:
        lo = pred["energy_keV"] - pred["_half_width_keV"]
        hi = pred["energy_keV"] + pred["_half_width_keV"]
        if groups and lo <= groups[-1]["high"] + 1e-12:
            groups[-1]["predictions"].append(pred)
            groups[-1]["high"] = max(groups[-1]["high"], hi)
        else:
            groups.append({"low": lo, "high": hi, "predictions": [pred]})

    observations = _collect_observations(found_peaks, unassigned_peaks)
    records = []
    for group in groups:
        preds = group["predictions"]
        matched = []
        for obs in observations:
            hits = [
                p for p in preds if abs(obs["energy_keV"] - p["energy_keV"]) <= p["_half_width_keV"]
            ]
            if hits:
                matched.append(
                    (obs, min(hits, key=lambda p: abs(obs["energy_keV"] - p["energy_keV"])))
                )
        matched.sort(key=lambda item: (item[0]["energy_keV"], item[0]["peak_id"]))
        out_obs = []
        for obs, nearest in matched:
            ratio = obs["sigma"] / sigma if obs["sigma"] and obs["sigma"] > 0 else None
            out_obs.append(
                {
                    "peak_id": obs["peak_id"],
                    "energy_keV": float(obs["energy_keV"]),
                    "sigma_ratio": ratio,
                    "sigma_at_bound": obs["sigma_at_bound"],
                    "chi2_red": obs["chi2_red"],
                    "prediction_index": preds.index(nearest),
                    "offset_keV": float(obs["energy_keV"] - nearest["energy_keV"]),
                }
            )
        state, reason = "predicted", "kinematics_only" if not matched else "narrow_observation"
        if matched:
            if len(preds) > 1:
                state, reason = "ambiguous", "competing_predictions"
            elif any(obs["sigma_at_bound"] for obs, _ in matched):
                state, reason = "ambiguous", "width_at_bound"
            elif any(
                obs["sigma"] and obs["sigma"] / sigma > cfg["max_observation_sigma_ratio"]
                for obs, _ in matched
            ):
                state, reason = "ambiguous", "broad_observation"
            elif any(
                obs["chi2_red"] is not None and obs["chi2_red"] > cfg["max_chi2_red"]
                for obs, _ in matched
            ):
                state, reason = "ambiguous", "poor_fit_quality"
            elif any(obs["sigma"] is None or obs["sigma"] <= 0 for obs, _ in matched):
                state, reason = "ambiguous", "insufficient_data"
        record = {
            "low_keV": float(group["low"]),
            "high_keV": float(group["high"]),
            "predictions": [
                {
                    "kind": p["kind"],
                    "parent_id": p["parent_id"],
                    "parent_energy_keV": p["parent_energy_keV"],
                    "half_width_keV": p["_half_width_keV"],
                    "energy_keV": float(p["energy_keV"]),
                }
                for p in preds
            ],
            "observations": out_obs,
            "state": state,
            "reason": reason,
        }
        if config.get("shadow_fit", False):
            from .compton_fit import fit_edge_region

            for prediction in record["predictions"]:
                if prediction["kind"] != "edge":
                    continue
                try:
                    prediction["shadow"] = fit_edge_region(
                        energy_arr,
                        net_counts,
                        errors,
                        prediction["energy_keV"],
                        sigma,
                        [o["energy_keV"] for o in out_obs],
                    )
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    prediction["shadow"] = {
                        "state": "ambiguous",
                        "reason": "shadow_fit_failed",
                        "error": str(exc),
                    }
        records.append(record)
    return _json_value(records)
