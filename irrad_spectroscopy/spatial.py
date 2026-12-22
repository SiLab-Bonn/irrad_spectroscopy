"""Spatial response calibration for extended gamma sources.

The routines here model the response of a detector to a point source as a
function of its position relative to the detector axis,

    R(d, u, v) = K * (d + a)^q / ((d + a)^2 + u^2 + v^2)^((2 + q) / 2),

where ``d`` is the axial distance, ``u`` the horizontal lateral offset and
``v`` the vertical lateral offset (all in cm).  The model is fitted to a
spatial-variability measurement (a point source moved over a grid) and can be
integrated over a rectangular area to obtain the effective efficiency
correction for a uniformly emitting extended object.

The input data are described by a manifest (CSV, TSV or JSON) with columns

    path, d, u, v, group (optional)

``path`` may point to a ``.Spe`` file or a directory containing one.  ``d``,
``u`` and ``v`` are coordinates in cm.  ``group`` is an optional plane/group
label; when fitting group offsets, one vertical offset per non-reference group
is adjusted (e.g. to compensate uncertain vertical positions of measurement
planes).
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from irrad_spectroscopy.spec_utils import read_spe


@dataclass
class SpatialRecord:
    path: Path
    group: str
    d: float
    u: float
    v: float
    rate: float
    live: float
    net_counts: float
    energy: float
    v_effective: float = 0.0


@dataclass
class SpatialModel:
    k: float
    a: float
    q: float
    group_v: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    rms_log: float = 0.0
    n_points: int = 0
    energy: float = 0.0

    def response(self, d, u, v):
        """Point-source response in the fitted (arbitrary) units."""
        d = np.asarray(d, dtype=float)
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        deff = d + self.a
        r2 = deff ** 2 + u ** 2 + v ** 2
        return self.k * deff ** self.q / r2 ** ((2.0 + self.q) / 2.0)

    def _reference_response(self):
        ref = self.reference
        return self.response(ref["d"], ref["u"], ref["v"])

    def rectangle_factor(self, width, height, d, u0=0.0, v0=0.0, n=None):
        """Area-averaged response / reference point-source response.

        A uniformly emitting centred (or offset) rectangle of size
        ``width x height`` (cm) in the plane at axial distance ``d`` (cm).
        The result is relative to the fitted response at the reference point
        (see :func:`fit_spatial_model`).
        """
        width = float(width)
        height = float(height)
        if width <= 0 or height <= 0:
            raise ValueError("rectangle width and height must be positive")
        if n is None:
            n = max(40, int(max(width, height) * 2))
        us = (np.arange(n) + 0.5) / n * width - width / 2.0 + float(u0)
        vs = (np.arange(n) + 0.5) / n * height - height / 2.0 + float(v0)
        U, V = np.meshgrid(us, vs, indexing="ij")
        vals = self.response(d, U, V)
        return float(vals.mean() / self._reference_response())


def read_energy_calibration(spe_path):
    """Read the energy calibration from a GammaVision .Spe header."""
    text = Path(spe_path).read_text(encoding="latin1", errors="ignore")
    m = re.search(r"\$ENER_FIT:\s*\r?\n\s*([^\r\n]+)", text)
    if m:
        vals = [float(v) for v in m.group(1).split()]
        if len(vals) >= 2:
            return vals[0], vals[1], (vals[2] if len(vals) >= 3 else 0.0)
    m = re.search(r"\$MCA_CAL:\s*\r?\n\s*\d+\s*\r?\n\s*([^\r\n]+)", text)
    if m:
        vals = [float(v) for v in m.group(1).split()]
        if len(vals) >= 2:
            return vals[0], vals[1], (vals[2] if len(vals) >= 3 else 0.0)
    raise ValueError(f"No energy calibration found in {spe_path}")


def extract_line_rate(
    spe_path,
    energy,
    search_keV=12.0,
    half_keV=2.0,
    bg_inner_keV=4.0,
    bg_outer_keV=9.0,
):
    """Extract the net count rate of a gamma line from a .Spe spectrum.

    The peak is located as the maximum within ``energy +- search_keV`` so
    small calibration offsets between measurements do not matter.  The net
    peak integral is taken within ``+/- half_keV`` around the found peak
    centre, with a linear background estimated from sidebands
    ``bg_inner_keV..bg_outer_keV`` on both sides.
    """
    _, counts, live, _ = read_spe(spe_path)
    a0, a1, a2 = read_energy_calibration(spe_path)
    channels = np.arange(len(counts))
    energies = a0 + a1 * channels + a2 * channels ** 2
    m = np.abs(energies - float(energy)) <= search_keV
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return 0.0, 0.0, float(live or 0.0)
    peak_idx = idx[int(np.argmax(counts[idx]))]
    e_peak = float(energies[peak_idx])
    m2 = np.abs(energies - e_peak) <= half_keV
    peak = float(counts[m2].sum())
    sl = (energies >= e_peak - bg_outer_keV) & (energies <= e_peak - bg_inner_keV)
    sr = (energies >= e_peak + bg_inner_keV) & (energies <= e_peak + bg_outer_keV)
    if sl.any() and sr.any():
        bkg = (counts[sl].mean() + counts[sr].mean()) / 2.0 * m2.sum()
        peak -= float(bkg)
    live_val = float(live) if live else 1.0
    return peak / live_val, peak, live_val


def discover_spe_files(data_dir):
    """Return all .Spe files under ``data_dir`` (case-insensitive)."""
    data_dir = Path(data_dir)
    return sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".spe"
    )


def _resolve_spe_path(raw_path, manifest_path, data_dir):
    candidates = []
    p = Path(str(raw_path)).expanduser()
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(Path(manifest_path).resolve().parent / p)
        candidates.append(Path(data_dir) / p)
        candidates.append(p)
    for c in candidates:
        if c.is_file() and c.suffix.lower() == ".spe":
            return c
        if c.is_dir():
            sp = sorted(q for q in c.rglob("*") if q.is_file() and q.suffix.lower() == ".spe")
            if sp:
                return sp[0]
    raise FileNotFoundError(
        f"Could not resolve spectrum path '{raw_path}' "
        f"(tried manifest directory and data directory)"
    )


def _row_value(row, *names, default=None):
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for name in names:
        if name in lowered and lowered[name] not in (None, ""):
            return lowered[name]
    return default


def load_manifest(manifest_path, data_dir):
    """Load a CSV/TSV/JSON manifest of spatial measurement coordinates.

    Required columns: ``path``, ``d``, ``u``, ``v``.
    Optional: ``group`` (plane/row label).
    """
    manifest_path = Path(manifest_path)
    suffix = manifest_path.suffix.lower()
    if suffix == ".json":
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = obj["measurements"] if isinstance(obj, dict) else obj
    else:
        delimiter = "\t" if suffix == ".tsv" else ";"
        text = manifest_path.read_text(encoding="utf-8")
        # Sniff comma vs semicolon vs tab; default to comma
        sample = text.splitlines()[0] if text.splitlines() else ""
        if "\t" in sample:
            delimiter = "\t"
        elif ";" in sample and sample.count(";") > sample.count(","):
            delimiter = ";"
        elif "," in sample:
            delimiter = ","
        rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))

    parsed = []
    for i, row in enumerate(rows):
        raw_path = _row_value(row, "path", "file", "spe", "spectrum")
        if raw_path is None:
            raise ValueError(f"Manifest row {i + 1} has no 'path' column")
        d = _row_value(row, "d", "distance", "distance_cm")
        u = _row_value(row, "u", "x", "u_cm")
        v = _row_value(row, "v", "y", "v_cm", default=0.0)
        group = _row_value(row, "group", "plane", "row", "level", default="")
        if d is None or u is None:
            raise ValueError(
                f"Manifest row {i + 1} needs numeric 'd' and 'u' columns"
            )
        parsed.append(
            {
                "path": _resolve_spe_path(raw_path, manifest_path, data_dir),
                "group": str(group).strip() if group is not None else "",
                "d": float(d),
                "u": float(u),
                "v": float(v),
            }
        )
    return parsed


def load_spatial_records(data_dir, manifest_path, energy, **extract_kwargs):
    """Extract line count rates for all spectra listed in a manifest."""
    entries = load_manifest(manifest_path, data_dir)
    records = []
    for entry in entries:
        rate, net, live = extract_line_rate(entry["path"], energy, **extract_kwargs)
        records.append(
            SpatialRecord(
                path=entry["path"],
                group=entry["group"],
                d=entry["d"],
                u=entry["u"],
                v=entry["v"],
                v_effective=entry["v"],
                rate=float(rate),
                live=live,
                net_counts=float(net),
                energy=float(energy),
            )
        )
    return records


def _select_reference(records, reference=None):
    if reference is not None:
        rd, ru, rv = [float(x) for x in reference]
        idx = min(
            range(len(records)),
            key=lambda i: (
                abs(records[i].d - rd),
                abs(records[i].u - ru),
                abs(records[i].v - rv),
            ),
        )
        return idx
    # Default: closest to the detector axis at the smallest distance.
    idx = min(
        range(len(records)),
        key=lambda i: (
            abs(records[i].u) + abs(records[i].v),
            records[i].d,
        ),
    )
    return idx


def fit_spatial_model(
    records,
    fit_group_offsets=False,
    reference=None,
    reference_rate_points=True,
):
    """Fit the point-source spatial response model to measured records.

    Parameters
    ----------
    records : list of SpatialRecord
    fit_group_offsets : bool
        Fit one effective vertical offset per non-reference ``group`` in
        addition to the global shape parameters.  Nominal ``v`` values from
        the manifest are used as starting values, and the reference group is
        kept fixed.
    reference : tuple(d, u, v), optional
        Reference point for the fitted response.  By default the record
        closest to the detector axis at the smallest distance is used.
    reference_rate_points : bool
        If multiple records share the reference geometry/group, average their
        rates for normalization.

    Returns
    -------
    SpatialModel
    """
    if not records:
        raise ValueError("No spatial records to fit")
    valid = [r for r in records if np.isfinite(r.rate) and r.rate > 0]
    if len(valid) < 4:
        raise ValueError("Need at least 4 positive-rate measurements to fit")

    ref_idx = _select_reference(valid, reference)
    ref = valid[ref_idx]
    if reference_rate_points:
        ref_group = ref.group
        ref_rates = [
            r.rate
            for r in valid
            if abs(r.d - ref.d) < 1e-6
            and abs(r.u - ref.u) < 1e-6
            and r.group == ref_group
        ]
        ref_rate = float(np.mean(ref_rates))
    else:
        ref_rate = ref.rate

    d = np.array([r.d for r in valid], dtype=float)
    u = np.array([r.u for r in valid], dtype=float)
    v_nom = np.array([r.v for r in valid], dtype=float)
    y = np.array([r.rate / ref_rate for r in valid], dtype=float)

    groups = sorted({r.group for r in valid}) if fit_group_offsets else []
    if fit_group_offsets:
        if not groups or all(g == "" for g in groups):
            raise ValueError("--fit-group-offsets needs a 'group' column in the manifest")
        ref_group = ref.group
        # Keep the reference group's vertical coordinate fixed at its nominal v.
        fit_groups = [g for g in groups if g != ref_group]
        group_delta_map = {g: i for i, g in enumerate(fit_groups)}
    else:
        ref_group = ref.group
        fit_groups = []
        group_delta_map = {}

    def _effective_v(values, deltas):
        v = values.copy()
        if fit_group_offsets:
            for i, r in enumerate(valid):
                if r.group in group_delta_map:
                    v[i] += deltas[group_delta_map[r.group]]
        return v

    def _model_from_params(params, dd, uu, vv):
        ln_k, a, q = params[0], params[1], params[2]
        deff = dd + a
        r2 = deff ** 2 + uu ** 2 + vv ** 2
        return np.exp(ln_k) * deff ** q / r2 ** ((2.0 + q) / 2.0)

    n_delta = len(fit_groups)
    if n_delta:
        p0 = [0.0, 2.0, 1.0] + [0.0] * n_delta
        lb = [-20.0, -50.0, -3.0] + [-200.0] * n_delta
        ub = [20.0, 100.0, 5.0] + [200.0] * n_delta
    else:
        p0 = [0.0, 2.0, 1.0]
        lb = [-20.0, -50.0, -3.0]
        ub = [20.0, 100.0, 5.0]

    def residuals(params):
        deltas = params[3:] if n_delta else np.array([])
        v_eff = _effective_v(v_nom, deltas)
        pred = _model_from_params(params, d, u, v_eff)
        return np.log(np.maximum(pred, 1e-12)) - np.log(y)

    res = least_squares(residuals, p0, bounds=(lb, ub))
    params = res.x
    ln_k, a, q = float(params[0]), float(params[1]), float(params[2])
    deltas = params[3:] if n_delta else np.array([])

    # Effective vertical coordinate for each group (nominal v + fitted delta)
    group_v = {}
    for g in groups:
        idxs = [i for i, r in enumerate(valid) if r.group == g]
        nominal = float(np.mean(v_nom[idxs])) if idxs else 0.0
        if g in group_delta_map:
            group_v[g] = nominal + float(deltas[group_delta_map[g]])
        else:
            group_v[g] = nominal

    v_eff_all = _effective_v(v_nom, deltas)
    for r, ve in zip(valid, v_eff_all):
        r.v_effective = float(ve)

    # Effective vertical coordinate of the reference group (delta fixed 0)
    ref_v_eff = ref.v
    model = SpatialModel(
        k=float(np.exp(ln_k)),
        a=a,
        q=q,
        group_v=group_v,
        reference={
            "d": ref.d,
            "u": ref.u,
            "v": ref_v_eff,
            "group": ref.group,
            "rate": ref_rate,
        },
        rms_log=float(np.sqrt(np.mean(res.fun ** 2))),
        n_points=len(valid),
        energy=ref.energy,
    )
    return model


def rectangle_factor(model, width, height, d, u0=0.0, v0=0.0, n=None):
    """Convenience wrapper around :meth:`SpatialModel.rectangle_factor`."""
    return model.rectangle_factor(width, height, d, u0=u0, v0=v0, n=n)


def spatial_models_from_config(spatial_cfg):
    """Build :class:`SpatialModel` objects from the ``spatial_response`` config.

    Accepted configuration forms::

        spatial_response:
          reference: {d: 30.0, u: 0.0, v: 0.0}
          models:
            - {energy_keV: 344.28, k: 1068, a: 3.34, q: 0.767}
            - {energy_keV: 1408.0, k: 1093, a: 3.93, q: 0.359}

    ``models`` may also be a mapping ``{energy_keV: {k: ..., a: ..., q: ...}}``.
    A single model can be given directly in the section with ``a``, ``q`` and
    optional ``energy_keV``/``k``/``reference`` keys.

    Returns a list of ``(energy_keV, SpatialModel)`` sorted by energy.
    """
    if not spatial_cfg or not isinstance(spatial_cfg, dict):
        raise ValueError("Configuration has no usable 'spatial_response' section")
    ref_cfg = spatial_cfg.get("reference")
    if not isinstance(ref_cfg, dict) or "d" not in ref_cfg:
        raise ValueError(
            "spatial_response.reference must contain at least 'd' "
            "(and optionally 'u', 'v')"
        )
    ref_d = float(ref_cfg["d"])
    ref_u = float(ref_cfg.get("u", 0.0))
    ref_v = float(ref_cfg.get("v", 0.0))
    ref = {"d": ref_d, "u": ref_u, "v": ref_v, "group": ""}

    raw_models = spatial_cfg.get("models")
    if raw_models is None:
        if "a" in spatial_cfg and "q" in spatial_cfg:
            m = dict(spatial_cfg)
            m.setdefault("energy_keV", 0.0)
            raw_models = [m]
        else:
            raise ValueError("spatial_response.models is missing")

    if isinstance(raw_models, dict):
        model_items = []
        for energy, params in raw_models.items():
            p = dict(params or {})
            p.setdefault("energy_keV", float(energy))
            model_items.append(p)
    elif isinstance(raw_models, (list, tuple)):
        model_items = [dict(p) for p in raw_models]
    else:
        raise ValueError("spatial_response.models must be a list or mapping")

    models = []
    for p in model_items:
        if "a" not in p or "q" not in p:
            raise ValueError("Each spatial_response model needs 'a' and 'q'")
        energy = float(p.get("energy_keV", p.get("energy", 0.0)))
        models.append(
            (
                energy,
                SpatialModel(
                    k=float(p.get("k", 1.0)),
                    a=float(p["a"]),
                    q=float(p["q"]),
                    reference=dict(ref),
                    rms_log=float(p.get("rms_log", 0.0)),
                    n_points=int(p.get("n_points", 0)),
                    energy=energy,
                ),
            )
        )
    if not models:
        raise ValueError("spatial_response contains no model entries")
    models.sort(key=lambda item: item[0])
    return models


def configured_rectangle_factors(spatial_cfg, width, height, d, u0=0.0, v0=0.0):
    """Return ``[(energy_keV, G), ...]`` for all configured response models."""
    return [
        (energy, model.rectangle_factor(width, height, d, u0=u0, v0=v0))
        for energy, model in spatial_models_from_config(spatial_cfg)
    ]


def rectangle_factor_from_config(
    spatial_cfg, width, height, d, energy=None, u0=0.0, v0=0.0
):
    """Rectangle response factor G at a given gamma energy.

    If several energy models are configured, G is linearly interpolated in
    energy and clamped to the closest configured energy outside the range.
    """
    factors = configured_rectangle_factors(
        spatial_cfg, width, height, d, u0=u0, v0=v0
    )
    if energy is None or len(factors) == 1:
        return float(factors[0][1])
    energies = np.array([e for e, _ in factors], dtype=float)
    values = np.array([g for _, g in factors], dtype=float)
    return float(np.interp(float(energy), energies, values))


def spatial_section_for_detector(spatial_cfg, detector=None):
    """Select the spatial_response config section for a detector.

    Accepts either a direct section containing ``models``/``reference`` or a
    mapping keyed by detector name (e.g. ``spatial_response: {D1: {...}}``).
    """
    if not spatial_cfg or not isinstance(spatial_cfg, dict):
        raise ValueError(
            "No spatial_response configuration available (use e.g. "
            "--config hiskp or provide a spatial_response section in your config)"
        )
    if any(k in spatial_cfg for k in ("models", "reference", "a")):
        return spatial_cfg
    if detector is not None:
        if detector in spatial_cfg:
            return spatial_cfg[detector]
        # case-insensitive match, e.g. d1 vs D1
        for key, value in spatial_cfg.items():
            if str(key).lower() == str(detector).lower():
                return value
        raise ValueError(
            f"No spatial_response calibration for detector '{detector}' "
            f"(configured: {', '.join(map(str, spatial_cfg.keys()))})"
        )
    if len(spatial_cfg) == 1:
        return next(iter(spatial_cfg.values()))
    raise ValueError(
        "Could not determine detector for spatial_response calibration "
        f"(configured: {', '.join(map(str, spatial_cfg.keys()))}); "
        "specify the detector explicitly with --detector"
    )
