"""Diagnostic semi-empirical detector response; never modifies production peak fits."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.stats import exponnorm

from .compton import (
    M_ELECTRON_KEV,
    _collect_observations,
    _config_values,
    _found_parents,
    backscatter_energy,
    compton_edge_energy,
)


def response_templates(energies, parent, sigma, settings):
    """Unit-area shapes on the observed grid (keV); amplitudes are in-window counts."""
    x = np.asarray(energies, dtype=float)
    if (
        x.ndim != 1
        or x.size < 2
        or not np.isfinite(x).all()
        or np.any(np.diff(x) <= 0)
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError("response requires increasing energies and a positive resolution")
    width = np.gradient(x)
    edge = compton_edge_energy(parent)
    back = backscatter_energy(parent)
    # Klein-Nishina dσ/dΩ times |d cos(theta)/dT|. The photon-energy
    # ratio squared cancels the Jacobian's inverse square in deposit space.
    t = np.clip(x, 0, edge)
    ratio = (parent - t) / parent
    cosine = 1 - M_ELECTRON_KEV * t / (parent * (parent - t))
    kn = ratio + 1 / ratio - (1 - cosine**2)
    # Fractional endpoint bins avoid stepping the cutoff by a full channel.
    kn *= np.clip((edge - x) / width + 0.5, 0, 1) * (x >= 0)
    single = gaussian_filter1d(kn, sigma / np.median(width), mode="nearest")

    # External scattering through angles <180° raises the returning photon energy.
    broadening = float(settings.get("backscatter_sigma_keV", 3.0))
    tail = float(settings.get("backscatter_tail_keV", 10.0))
    power = float(settings.get("multiple_power", 2.0))
    if (
        not np.isfinite([broadening, tail, power]).all()
        or broadening < 0
        or tail <= 0
        or power <= 0
    ):
        raise ValueError("invalid backscatter width, tail or multiple-scatter power")
    spread = np.hypot(sigma, broadening)
    backscatter = exponnorm.pdf(x, tail / spread, loc=back, scale=spread)
    # Phenomenological multiple-scatter shoulder, not a second sharp edge.
    # Its maximum is at the single-scatter edge; taper to zero at full energy.
    u = (x - edge) / np.where(x < edge, edge, parent - edge)
    multiple = np.clip(1 - np.abs(u), 0, 1) ** power
    shapes = {"single": single, "backscatter": backscatter, "multiple": multiple}
    for key, shape in shapes.items():
        area = np.sum(shape * width)
        if not np.isfinite(area) or area <= 0:
            raise ValueError(f"unusable {key} template")
        shapes[key] = shape * width / area
    return shapes


def _screen(x, y, err, parent, sigma, settings):
    """Robust band contrasts. Scores are screening heuristics, not p-values."""
    from scipy.signal import find_peaks

    x, y, err = (np.asarray(a, dtype=float) for a in (x, y, err))
    energy = parent["energy"]
    edge, back = compton_edge_energy(energy), backscatter_energy(energy)
    half = max(2 * sigma, 1.5)

    # Replace isolated narrow photopeaks by sideband interpolation so they
    # cannot bias band medians, while broad Compton shapes are left untouched.
    if sigma > 0 and x.size >= 8:
        dx = float(np.median(np.diff(x)))
        if np.isfinite(dx) and dx > 0:
            # A quiet high-energy tail can dominate the global median error.
            # Use channel-specific uncertainty and require a resolved width.
            peaks, props = find_peaks(
                y, prominence=5.0 * err, width=(0.8 * sigma / dx, 6 * sigma / dx)
            )
            mask = np.zeros(x.size, dtype=bool)
            for idx, width, prominence in zip(peaks, props["widths"], props["prominences"]):
                peak_sigma = max(width / 2.3548, 1.0)
                cut = np.sqrt(2.0 * np.log(prominence / err[idx]))
                reach = int(np.ceil(min(cut * peak_sigma, 3.0 * width))) + 1
                mask[max(0, idx - reach) : min(x.size, idx + reach + 1)] = True
            if mask.any() and (~mask).sum() >= 4:
                y = y.copy()
                y[mask] = np.interp(x[mask], x[~mask], y[~mask])

    def contrast(bands):
        value = variance = 0.0
        for center, radius, weight in bands:
            mask = np.abs(x - center) < radius
            if mask.sum() < 4:
                return None
            median = np.median(y[mask])
            scatter = 1.4826 * np.median(np.abs(y[mask] - median))
            noise = max(scatter, np.median(err[mask]))
            value += weight * median
            variance += (weight * 1.253 * noise) ** 2 / mask.sum()
        return float(value / np.sqrt(variance))

    scores = {
        "continuum": contrast([(0.55 * edge, 0.15 * edge, 1)]),
        # Cancel a linear slope using two outer bands; a simple left-right
        # contrast would trigger on any sufficiently intense declining spectrum.
        "edge": contrast(
            [(edge + i * half, half, w) for i, w in [(-6, -0.5), (-2, 1.5), (2, -1.5), (6, 0.5)]]
        ),
        "backscatter": contrast([(back + 4, 4, 1), (back - 10, 4, -0.5), (back + 18, 4, -0.5)]),
    }
    indicators = [
        name
        for name, score in scores.items()
        if score is not None
        and score >= settings.get(f"min_{name}_significance", 5 if name == "continuum" else 4)
    ]
    return scores, indicators


def _solve(design, y, err):
    # Robust reweighting limits the leverage of omitted lines and shape mismatch.
    weights = 1 / err
    for _ in range(4):
        matrix = design * weights[:, None]
        norms = np.linalg.norm(matrix, axis=0)
        if np.any(norms == 0):
            raise ValueError("empty component")
        scaled = matrix / norms
        amplitudes = nnls(scaled, y * weights)[0] / norms
        residual = (y - design @ amplitudes) / err
        weights = 1 / (err * np.sqrt(np.maximum(1, np.abs(residual) / 3)))
    if np.linalg.cond(scaled) > 1e6:
        raise ValueError("indistinguishable components")
    return amplitudes, residual


def _fit(x, y, err, parents, observations, sigma, settings, reference_lines):
    low = max(x[0], float(settings.get("min_energy_keV", 20)))
    high = max(p["energy"] for p in parents) + 8 * sigma
    mask = (x >= low) & (x <= high)
    x, y, err = x[mask], y[mask], err[mask]
    if len(x) < 40 or x[-1] < high - 4 * sigma or np.median(np.diff(x)) > sigma:
        raise ValueError("insufficient coverage or resolution")
    width = np.gradient(x)
    if width.max() / width.min() > 1.1:
        raise ValueError("response requires approximately uniform channel spacing")
    # Nonnegative endpoint values allow either sign of the residual slope.
    z = (x - x[0]) / (x[-1] - x[0])
    columns = [1 - z, z]
    lines = []
    for obs in observations:
        mu, s = obs["energy_keV"], obs["sigma"]
        if not (x[0] <= mu <= x[-1] and s and 0.35 * sigma <= s <= 1.6 * sigma):
            continue
        if any(abs(mu - line["energy_keV"]) < 0.6 * s for line in lines):
            continue
        profile = width * np.exp(-0.5 * ((x - mu) / s) ** 2)
        columns.append(profile / profile.sum())
        lines.append({"peak_id": obs["peak_id"], "energy_keV": mu})
    if len(lines) > 150 or len(lines) + 3 * len(parents) + 2 >= x.size:
        raise ValueError("too many unresolved lines")
    base = len(columns)
    labels = []
    for parent in parents:
        for kind, profile in response_templates(x, parent["energy"], sigma, settings).items():
            columns.append(profile)
            labels.append(f"{parent['parent_id']} {kind}")
    design = np.column_stack(columns)
    _, baseline = _solve(design[:, :base], y, err)
    amplitudes, residual = _solve(design, y, err)
    if not np.isfinite(residual).all() or not np.isfinite(baseline).all():
        raise ValueError("non-finite fit")
    # Compare against independently modelled local backgrounds. A vanished
    # narrow line is a warning about this model, NOT evidence against the line.
    references = {p["parent_id"]: p for p in reference_lines}
    conflicts = []
    for line, area in zip(lines, amplitudes[2:base]):
        line["area_counts"] = float(area)
        ref = references.get(line["peak_id"])
        if ref is not None:
            line["local_area_counts"] = ref["local_area_counts"]
            if not 0.5 <= area / ref["local_area_counts"] <= 2:
                conflicts.append(line["energy_keV"])
    components = {
        label: col * amp for label, col, amp in zip(labels, columns[base:], amplitudes[base:])
    }
    components["Residual background"] = design[:, :2] @ amplitudes[:2]
    components["Narrow peaks"] = design[:, 2:base] @ amplitudes[2:base]
    total = sum(components.values())
    dof = x.size - len(columns)
    chi2_red = float(residual @ residual / dof)
    return {
        "status": "poor_fit" if chi2_red > 5 or conflicts else "fitted",
        "line_conflicts_keV": conflicts,
        "chi2_red": chi2_red,
        "baseline_chi2": float(baseline @ baseline),
        "chi2": float(residual @ residual),
        "lines": lines,
        "component_counts": {name: float(values.sum()) for name, values in components.items()},
        "plot": {
            "energy_keV": x.round(4).tolist(),
            "net": y.round(3).tolist(),
            "total": total.round(3).tolist(),
            "residual": residual.round(3).tolist(),
            "components": {name: v.round(3).tolist() for name, v in components.items()},
        },
    }


def review_detector_response(
    energies, net_counts, errors, found, unassigned, sigma, config, detector=None
):
    """Screen the final fit pass and optionally run a joint, shadow-only response fit."""
    mode = config.get("mode", "auto")
    if mode not in ("auto", "force") or not config.get("shadow_fit", True):
        return None
    screening = config.get("screening", {})
    settings = config.get("response", {})
    settings = {**settings, **settings.get("detectors", {}).get(detector, {})}
    x, y, err = (np.asarray(a, dtype=float) for a in (energies, net_counts, errors))
    result = {"status": "not_triggered", "mode": mode, "screening": [], "detector": detector}
    if (
        not np.isfinite(sigma)
        or sigma <= 0
        or x.ndim != 1
        or x.shape != y.shape
        or x.shape != err.shape
        or len(x) < 2
        or not np.isfinite([x, y, err]).all()
        or np.any(err <= 0)
        or np.any(np.diff(x) <= 0)
    ):
        return {**result, "status": "unavailable", "reason": "invalid spectrum"}
    total = max(1.0, np.maximum(y, 0).sum())
    widths = np.gradient(x)
    selected = []
    reference_lines = _found_parents(found, sigma, _config_values(config))
    for p in reference_lines:
        mu = p["energy"]
        height = found[p["parent_id"]]["peak_fit"]["popt"][2]
        p["local_area_counts"] = float(
            height * p["sigma"] * np.sqrt(2 * np.pi) / np.interp(mu, x, widths)
        )
        fraction = float(p["local_area_counts"] / total)
        strong = p["significance"] >= screening.get(
            "min_parent_significance", 30
        ) and fraction >= screening.get("min_parent_count_fraction", 0.05)
        scores, indicators = _screen(x, y, err, p, sigma, screening)
        covered = (
            min(compton_edge_energy(mu), backscatter_energy(mu))
            > max(x[0], settings.get("min_energy_keV", 20)) + 4 * sigma
        )
        trigger = covered and (
            mode == "force"
            or (strong and len(indicators) >= screening.get("min_supporting_indicators", 2))
        )
        row = {
            **p,
            "count_fraction": fraction,
            "scores": scores,
            "indicators": indicators,
            "strong": strong,
            "covered": bool(covered),
            "selected": False,
        }
        result["screening"].append(row)
        if trigger:
            selected.append(row)
    selected.sort(key=lambda p: -p["count_fraction"])
    selected = selected[: max(0, int(settings.get("max_parents", 3)))]
    if not selected:
        return result
    for row in selected:
        row["selected"] = True
    observations = _collect_observations(found, unassigned)
    try:
        result.update(_fit(x, y, err, selected, observations, sigma, settings, reference_lines))
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        result.update(status="unavailable", reason=str(exc))
    return result
