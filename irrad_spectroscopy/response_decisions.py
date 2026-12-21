"""Conservative local response decisions (stages 2 and 3).

Only isolated, well-constrained local edge shadows produced by
``compton_fit.fit_edge_region`` are used. A resolved line supported by a
``peak_on_continuum`` shadow may be refitted to the joint-fit area; a broad,
poor candidate explained by a ``continuum_only`` shadow may be suppressed.
Anything missing, ambiguous or poorly constrained returns no decision.
"""

import math

DEFAULT_MAX_CHI2_RED = 2.0
DEFAULT_MIN_SNR = 5.0
DEFAULT_MAX_CONDITION = 1e6
DEFAULT_MAX_BLEND_CORR = 0.9
DEFAULT_WIDTH_RATIO_MIN = 0.45
DEFAULT_WIDTH_RATIO_MAX = 1.6
DEFAULT_BROAD_RATIO = 2.0
DEFAULT_AREA_RATIO_MIN = 0.5
DEFAULT_AREA_RATIO_MAX = 2.0
DEFAULT_AREA_PULL = 3.0
DEFAULT_ISOLATION_SIGMA = 8.0


def _finite(value):
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _bool(value, default=True):
    return value if isinstance(value, bool) else default


def _config(config):
    config = config if isinstance(config, dict) else {}

    def num(key, default):
        val = _finite(config.get(key))
        return default if val is None else val

    return {
        "enabled": _bool(config.get("enabled"), True),
        "local_refit": _bool(config.get("local_refit"), True),
        "suppress_continuum": _bool(config.get("suppress_continuum"), True),
        "max_chi2_red": max(0.0, num("max_chi2_red", DEFAULT_MAX_CHI2_RED)),
        "min_snr": max(0.0, num("min_snr", DEFAULT_MIN_SNR)),
        "max_condition": max(1.0, num("max_condition", DEFAULT_MAX_CONDITION)),
        "max_blend_corr": min(1.0, max(0.0, num("max_blend_corr", DEFAULT_MAX_BLEND_CORR))),
        "width_ratio_min": max(0.0, num("width_ratio_min", DEFAULT_WIDTH_RATIO_MIN)),
        "width_ratio_max": num("width_ratio_max", DEFAULT_WIDTH_RATIO_MAX),
        "broad_ratio": num("broad_ratio", DEFAULT_BROAD_RATIO),
        "area_ratio_min": max(0.0, num("area_ratio_min", DEFAULT_AREA_RATIO_MIN)),
        "area_ratio_max": num("area_ratio_max", DEFAULT_AREA_RATIO_MAX),
        "area_pull": max(0.0, num("area_pull", DEFAULT_AREA_PULL)),
        "isolation_sigma": max(0.0, num("isolation_sigma", DEFAULT_ISOLATION_SIGMA)),
    }


def _json_value(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _observations(found_peaks, unassigned_peaks):
    observations = []
    for peak_id, entry in (found_peaks or {}).items():
        fit = entry.get("peak_fit") if isinstance(entry, dict) else None
        if not isinstance(fit, dict):
            continue
        popt = fit.get("popt")
        if popt is None or len(popt) < 2:
            continue
        energy, sigma = _finite(popt[0]), _finite(popt[1])
        if energy is None or sigma is None or abs(sigma) <= 0:
            continue
        perr = fit.get("perr")
        height = _finite(popt[2]) if len(popt) >= 3 else None
        dsigma = _finite(perr[1]) if perr is not None and len(perr) >= 2 else None
        dheight = _finite(perr[2]) if perr is not None and len(perr) >= 3 else None
        observations.append(
            {
                "peak_id": str(peak_id),
                "energy_keV": energy,
                "sigma": abs(sigma),
                "sigma_at_bound": bool(fit.get("sigma_at_bound", False)),
                "chi2_red": _finite(fit.get("chi2_red")),
                "net_area": _finite(entry.get("net_area")),
                "net_area_err": _finite(entry.get("net_area_err")),
                "height": height,
                "dsigma": dsigma,
                "dheight": dheight,
            }
        )
    for index, entry in enumerate(unassigned_peaks or []):
        if not isinstance(entry, dict):
            continue
        energy = _finite(entry.get("energy"))
        sigma = _finite(entry.get("sigma"))
        if energy is None or sigma is None or abs(sigma) <= 0:
            continue
        observations.append(
            {
                "peak_id": f"unassigned_{index}",
                "energy_keV": energy,
                "sigma": abs(sigma),
                "sigma_at_bound": bool(entry.get("sigma_at_bound", False)),
                "chi2_red": _finite(entry.get("chi2_red")),
                "net_area": _finite(entry.get("net_area")),
                "net_area_err": _finite(entry.get("net_area_err")),
                "height": _finite(entry.get("height")),
                "dsigma": _finite(entry.get("dsigma")),
                "dheight": _finite(entry.get("dheight")),
            }
        )
    return observations


def _area(obs, bin_width):
    """Existing line area and uncertainty, using reported values or fit params."""
    if obs["net_area"] is not None and obs["net_area_err"] is not None:
        return obs["net_area"], obs["net_area_err"]
    height, sigma = obs["height"], obs["sigma"]
    if height is None or height <= 0 or not bin_width or bin_width <= 0:
        return None, None
    area = height * sigma * math.sqrt(2.0 * math.pi) / bin_width
    dsigma, dheight = obs["dsigma"], obs["dheight"]
    if dsigma is None or dheight is None or dsigma <= 0 or dheight <= 0:
        return area, None
    return area, area * math.hypot(dsigma / sigma, dheight / height)


def _local_observations(observations, edge, sigma, cfg):
    half = cfg["isolation_sigma"] * sigma
    return [obs for obs in observations if abs(obs["energy_keV"] - edge) <= half + 1e-12]


def _record_matches(record, obs, sigma):
    """Require the local shadow to describe exactly this one observation."""
    recorded = record.get("observations")
    if not isinstance(recorded, list) or len(recorded) != 1:
        return False
    item = recorded[0]
    if not isinstance(item, dict):
        return False
    energy = _finite(item.get("energy_keV"))
    if energy is None or abs(energy - obs["energy_keV"]) > max(0.5 * sigma, 1e-6):
        return False
    index = item.get("prediction_index", 0)
    return index == 0


def _isolated(features, record_index, prediction_index, edge, half_width, sigma, cfg):
    if len(features[record_index].get("predictions", [])) != 1:
        return False
    limit = max(cfg["isolation_sigma"] * sigma, half_width or 0.0)
    for fi, record in enumerate(features):
        if not isinstance(record, dict):
            continue
        for pi, prediction in enumerate(record.get("predictions", []) or []):
            if (fi, pi) == (record_index, prediction_index) or not isinstance(prediction, dict):
                continue
            energy = _finite(prediction.get("energy_keV"))
            if energy is not None and abs(energy - edge) <= limit + 1e-12:
                return False
    return True


def _joint(features, record, cfg):
    predictions = record.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != 1:
        return None
    prediction = predictions[0]
    if not isinstance(prediction, dict) or prediction.get("kind") != "edge":
        return None
    shadow = prediction.get("shadow")
    if not isinstance(shadow, dict):
        return None
    state = shadow.get("state")
    if state not in ("peak_on_continuum", "continuum_only"):
        return None
    diagnostics = shadow.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return None
    models = diagnostics.get("models")
    comparisons = diagnostics.get("comparisons")
    if not isinstance(models, dict) or not isinstance(comparisons, dict):
        return None
    joint = models.get("background_plus_response_plus_narrow")
    if not isinstance(joint, dict):
        return None
    reduced = _finite(joint.get("reduced_chi2"))
    if reduced is None or reduced < 0.0 or reduced > cfg["max_chi2_red"]:
        return None
    dof = _finite(joint.get("dof"))
    if dof is not None and dof <= 0:
        return None
    condition = _finite(joint.get("condition_number"))
    if condition is None or condition <= 0.0 or condition > cfg["max_condition"]:
        return None
    covariance = joint.get("covariance")
    if isinstance(covariance, list) and covariance:
        size = len(covariance)
        for i, row in enumerate(covariance):
            if not isinstance(row, (list, tuple)) or len(row) != size:
                return None
            for value in row:
                if _finite(value) is None:
                    return None
            diag = _finite(row[i])
            if diag is None or diag <= 0.0:
                return None
    templates = [t for t in joint.get("templates", []) or [] if isinstance(t, dict)]
    edges = [t for t in templates if t.get("kind") == "edge"]
    if len(edges) != 1:
        return None
    edge = edges[0]
    if not _positive_constrained(edge):
        return None
    if _finite(comparisons.get("edge_supported")) is None:
        return None
    if not comparisons.get("edge_supported"):
        return None
    blend = _finite(comparisons.get("edge_peak_blend_correlation"))
    if blend is not None and abs(blend) > cfg["max_blend_corr"]:
        return None
    peaks = [t for t in templates if t.get("kind") == "peak"]
    return {
        "prediction": prediction,
        "shadow": shadow,
        "state": state,
        "joint": joint,
        "comparisons": comparisons,
        "edge": edge,
        "peaks": peaks,
        "bin_width": _finite(diagnostics.get("bin_width_keV")),
    }


def _positive_constrained(template):
    amp = _finite(template.get("amplitude"))
    err = _finite(template.get("amplitude_error"))
    snr = _finite(template.get("snr"))
    return amp is not None and amp > 0 and err is not None and err > 0 and snr is not None


def _peak_present(template, min_snr):
    amp = _finite(template.get("amplitude"))
    snr = _finite(template.get("snr"))
    return amp is not None and amp > 0 and snr is not None and snr >= min_snr


def _refit(context, obs, record, cfg, features, record_index, prediction_index):
    edge_energy = _finite(context["prediction"].get("energy_keV"))
    if edge_energy is None:
        return None
    comparisons = context["comparisons"]
    if not comparisons.get("narrow_supported"):
        return None
    ratio = obs["sigma"] / context["sigma_keV"]
    if not (cfg["width_ratio_min"] <= ratio <= cfg["width_ratio_max"]):
        return None
    if obs["sigma_at_bound"]:
        return None
    peaks = context["peaks"]
    if not peaks:
        return None
    chosen = min(
        peaks, key=lambda t: abs((_finite(t.get("energy_keV")) or 0.0) - obs["energy_keV"])
    )
    chosen_energy = _finite(chosen.get("energy_keV"))
    if (
        chosen_energy is None
        or abs(chosen_energy - obs["energy_keV"]) > context["sigma_keV"] + 1e-9
    ):
        return None
    if not _positive_constrained(chosen):
        return None
    snr = _finite(chosen.get("snr"))
    if snr is None or snr <= cfg["min_snr"]:
        return None
    for other in peaks:
        if other is not chosen and _peak_present(other, cfg["min_snr"]):
            return None
    area = _finite(chosen.get("area_counts"))
    area_err = _finite(chosen.get("area_error_counts"))
    if area is None or area <= 0.0 or area_err is None or area_err <= 0.0:
        return None
    existing, existing_err = _area(obs, context["bin_width"])
    if existing is None or existing <= 0.0 or existing_err is None or existing_err <= 0.0:
        return None
    area_ratio = area / existing
    if not (cfg["area_ratio_min"] <= area_ratio <= cfg["area_ratio_max"]):
        return None
    combined = math.hypot(area_err, existing_err)
    if combined <= 0.0 or abs(area - existing) / combined > cfg["area_pull"]:
        return None
    return {
        "peak_id": obs["peak_id"],
        "energy_keV": _json_value(float(obs["energy_keV"])),
        "action": "refit",
        "area_counts": _json_value(float(area)),
        "area_error_counts": _json_value(float(area_err)),
        "reason": str(context["shadow"].get("reason", "peak_on_continuum")),
        "edge_keV": _json_value(float(edge_energy)),
    }


def _suppress(context, obs, cfg):
    edge_energy = _finite(context["prediction"].get("energy_keV"))
    if edge_energy is None:
        return None
    comparisons = context["comparisons"]
    if comparisons.get("narrow_supported"):
        return None
    if any(_peak_present(t, cfg["min_snr"]) for t in context["peaks"]):
        return None
    max_peak_snr = _finite(comparisons.get("max_peak_snr"))
    if max_peak_snr is not None and max_peak_snr >= cfg["min_snr"]:
        return None
    ratio = obs["sigma"] / context["sigma_keV"]
    if ratio <= cfg["broad_ratio"]:
        return None
    chi2 = obs["chi2_red"]
    if chi2 is None or chi2 <= cfg["max_chi2_red"]:
        return None
    existing, _ = _area(obs, context["bin_width"])
    if existing is None or existing <= 0.0:
        return None
    return {
        "peak_id": obs["peak_id"],
        "energy_keV": _json_value(float(obs["energy_keV"])),
        "action": "suppress",
        "sigma_keV": float(obs["sigma"]),
        "area_counts": None,
        "area_error_counts": None,
        "reason": str(context["shadow"].get("reason", "continuum_only")),
        "edge_keV": _json_value(float(edge_energy)),
    }


def response_decisions(features, found_peaks, unassigned_peaks, sigma_keV, config):
    """Return JSON-safe local refit/suppress decisions; empty on any doubt."""
    cfg = _config(config)
    if not cfg["enabled"] or not isinstance(features, list) or not features:
        return []
    sigma = _finite(sigma_keV)
    if sigma is None or sigma <= 0.0:
        return []
    observations = _observations(found_peaks, unassigned_peaks)
    if not observations:
        return []
    decisions = []
    for record_index, record in enumerate(features):
        if not isinstance(record, dict):
            continue
        context = _joint(features, record, cfg)
        if context is None:
            continue
        context["sigma_keV"] = sigma
        edge = _finite(context["prediction"].get("energy_keV"))
        if edge is None or edge <= 0.0:
            continue
        half_width = _finite(context["prediction"].get("half_width_keV"))
        if not _isolated(features, record_index, 0, edge, half_width, sigma, cfg):
            continue
        local = _local_observations(observations, edge, sigma, cfg)
        if len(local) != 1:
            continue
        obs = local[0]
        if not _record_matches(record, obs, sigma):
            continue
        if context["state"] == "peak_on_continuum" and cfg["local_refit"]:
            decision = _refit(context, obs, record, cfg, features, record_index, 0)
        elif context["state"] == "continuum_only" and cfg["suppress_continuum"]:
            decision = _suppress(context, obs, cfg)
        else:
            decision = None
        if decision is not None:
            decisions.append(decision)
    decisions.sort(key=lambda d: (d["edge_keV"], d["peak_id"]))
    return decisions
