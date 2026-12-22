#!/usr/bin/env python3
"""Fit a spatial response model from a point-source scan and predict rectangles.

The input is a measurement directory plus a manifest file (CSV, TSV or JSON)
describing the three-dimensional source positions of the spectra:

    path,d,u,v,group
    Standartebene/C1/C1_18032026-Callib.Spe,30,0,0,Standartebene
    Obereebene/C1O/C1O_19062026-Callib.Spe,30,0,12.5,Obereebene
    ...

``path`` may point to a .Spe file or to a directory containing one.  ``d``,
``u`` and ``v`` are the axial distance and horizontal/vertical lateral offsets
in centimetres.  ``group`` is optional and is used with
``--fit-group-offsets`` to fit an effective vertical offset per plane/group.

The fitted point-source response is

    R(d,u,v) = K * (d+a)^q / ((d+a)^2 + u^2 + v^2)^((2+q)/2)

and the effective response of a uniformly emitting rectangle of size x * y at
distance d is its area average relative to the reference point source.

Usage:
    python scripts/analyse_spatial_response.py DATA_DIR --manifest coords.csv
    python scripts/analyse_spatial_response.py DATA_DIR -m coords.csv -E 344.28 \\
        --fit-group-offsets -o spatial_response.png \\
        --rect 40 30 30 --rect 60 60 30

If no manifest is given, common names (spatial_manifest.csv, manifest.csv,
coordinates.csv) in DATA_DIR are tried automatically.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from irrad_spectroscopy.spatial import (
    discover_spe_files,
    fit_spatial_model,
    load_spatial_records,
)

MANIFEST_NAMES = ("spatial_manifest.csv", "manifest.csv", "coordinates.csv")


def _find_manifest(data_dir, manifest_arg):
    if manifest_arg:
        return Path(manifest_arg)
    for name in MANIFEST_NAMES:
        candidate = Path(data_dir) / name
        if candidate.is_file():
            return candidate
    return None


def _plot(model, records, energy, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [r for r in records if np.isfinite(r.rate) and r.rate > 0]
    d_plot = model.reference["d"]
    groups = sorted({r.group for r in valid})

    def _group_label(g):
        return g if g else "unlabelled"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cmap = plt.get_cmap("tab10")

    # 1) Lateral profiles at the reference distance
    ax = axes[0]
    for gi, g in enumerate(groups):
        color = cmap(gi % 10)
        grp = [r for r in valid if r.group == g and abs(r.d - d_plot) < 1e-6]
        if not grp:
            continue
        v_eff = float(np.mean([r.v_effective for r in grp]))
        norm = float(model.response(d_plot, 0.0, v_eff))
        if norm <= 0:
            continue
        unique_u = sorted({r.u for r in grp})
        vals = []
        for uu in unique_u:
            rr = [r.rate / norm for r in grp if abs(r.u - uu) < 1e-6]
            vals.append(float(np.mean(rr)))
        ax.plot(unique_u, vals, "o", color=color, label=_group_label(g))
        umax = max(abs(u) for u in unique_u) if unique_u else 20.0
        ug = np.linspace(-umax, umax, 121)
        ax.plot(
            ug,
            model.response(d_plot, ug, v_eff) / norm,
            "-",
            color=color,
            alpha=0.7,
        )
    ax.set_xlabel("horizontal offset u (cm)")
    ax.set_ylabel("response / on-axis (at reference distance)")
    ax.set_title(f"Lateral profiles at d={d_plot:g} cm")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.1)

    # 2) Model response map at the reference distance with measured points
    ax = axes[1]
    umax = max(20.0, 1.3 * max(abs(r.u) for r in valid))
    vmax = max(20.0, 1.3 * max(abs(r.v_effective) for r in valid))
    ug = np.linspace(-umax, umax, 101)
    vg = np.linspace(-vmax, vmax, 101)
    U, V = np.meshgrid(ug, vg)
    center = float(model.response(d_plot, 0.0, 0.0))
    Z = model.response(d_plot, U, V) / center if center > 0 else model.response(d_plot, U, V)
    im = ax.imshow(
        Z,
        origin="lower",
        extent=[ug[0], ug[-1], vg[0], vg[-1]],
        aspect="equal",
        cmap="viridis",
    )
    ax.scatter(
        [r.u for r in valid if abs(r.d - d_plot) < 1e-6],
        [r.v_effective for r in valid if abs(r.d - d_plot) < 1e-6],
        c="white",
        s=20,
        edgecolor="k",
        linewidth=0.5,
    )
    fig.colorbar(im, ax=ax, label="relative response")
    ax.set_xlabel("horizontal u (cm)")
    ax.set_ylabel("vertical v (cm)")
    ax.set_title(f"Model response map d={d_plot:g} cm")

    # 3) Rectangle correction vs size
    ax = axes[2]
    distances = sorted({r.d for r in valid})
    sizes = np.array([5, 10, 15, 20, 30, 40, 50, 60, 80], dtype=float)
    for di, dist in enumerate(distances):
        vals = [model.rectangle_factor(float(s), float(s), dist) for s in sizes]
        ax.plot(
            sizes,
            vals,
            "o-",
            color=cmap(di % 10),
            label=f"d={dist:g} cm (square)",
        )
    ax.set_xlabel("square side x=y (cm)")
    ax.set_ylabel("area-averaged response G")
    ax.set_title("Rectangle correction relative to reference point")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"Plot saved to {output}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("data_dir", help="Directory containing the .Spe spectra")
    parser.add_argument(
        "-m", "--manifest",
        default=None,
        help="Coordinate manifest (CSV/TSV/JSON with columns path,d,u,v[,group]). "
             "Defaults to spatial_manifest.csv / manifest.csv / coordinates.csv "
             "inside DATA_DIR.",
    )
    parser.add_argument(
        "-E", "--energy",
        type=float,
        default=344.28,
        help="Gamma-line energy in keV used for the response (default: 344.28, 152Eu)",
    )
    parser.add_argument(
        "--fit-group-offsets",
        action="store_true",
        help="Fit an effective vertical offset per non-reference group/plane",
    )
    parser.add_argument(
        "--reference",
        nargs=3,
        type=float,
        metavar=("D", "U", "V"),
        default=None,
        help="Reference point (d u v in cm) used for normalisation; default is "
             "the measured point closest to the detector axis at the smallest distance",
    )
    parser.add_argument(
        "--rect",
        action="append",
        nargs=3,
        type=float,
        metavar=("X", "Y", "D"),
        default=None,
        help="Print the rectangle response factor for width X, height Y at distance D "
             "(cm). May be repeated. If omitted, a default square-size table is shown.",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Optional path for a summary plot (PNG/PDF)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered .Spe spectra and exit",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        parser.error(f"{data_dir} is not a directory")

    if args.list:
        spe_files = discover_spe_files(data_dir)
        for f in spe_files:
            print(f.relative_to(data_dir))
        print(f"{len(spe_files)} spectrum(s) found")
        return

    manifest = _find_manifest(data_dir, args.manifest)
    if manifest is None or not manifest.is_file():
        spe_files = discover_spe_files(data_dir)
        parser.error(
            "No manifest found. Pass --manifest with columns path,d,u,v[,group]. "
            f"({len(spe_files)} .Spe files found under {data_dir}; use --list to list them.)"
        )

    records = load_spatial_records(data_dir, manifest, energy=args.energy)
    model = fit_spatial_model(
        records,
        fit_group_offsets=args.fit_group_offsets,
        reference=tuple(args.reference) if args.reference else None,
    )

    print(f"Loaded {len(records)} spectra at {args.energy:.2f} keV from {manifest}")
    print(
        f"Fit: K={model.k:.4g}, a={model.a:.2f} cm, q={model.q:.3f}, "
        f"rms(log)={model.rms_log * 100:.1f}% ({model.n_points} points)"
    )
    ref = model.reference
    print(
        f"Reference: d={ref['d']:g} cm, u={ref['u']:g} cm, v={ref['v']:g} cm"
        + (f", group={ref['group']}" if ref.get("group") else "")
    )
    if model.group_v:
        offsets = ", ".join(
            f"{g if g else '(none)'}={v:+.2f} cm"
            for g, v in model.group_v.items()
        )
        print(f"Effective vertical group positions: {offsets}")

    if args.rect:
        print("\nRequested rectangle response G (relative to the reference point source):")
        print(f"{'size (cm)':>12s} {'d (cm)':>8s} {'G':>10s}")
        for x, y, d in args.rect:
            g = model.rectangle_factor(x, y, d)
            print(f"{f'{x:g}x{y:g}':>12s} {d:8g} {g:10.3f}")
    else:
        distances = sorted({r.d for r in records})
        print("\nRectangle response G (squares) relative to the reference point source:")
        sizes = (10, 20, 40, 60)
        header = f"{'size (cm)':>12s} " + " ".join(f"{'d=' + format(d, 'g'):>8s}" for d in distances)
        print(header)
        for s in sizes:
            vals = [model.rectangle_factor(s, s, d) for d in distances]
            print(f"{f'{s}x{s}':>12s} " + " ".join(f"{v:8.3f}" for v in vals))

    if args.output:
        _plot(model, records, args.energy, args.output)


if __name__ == "__main__":
    main()
