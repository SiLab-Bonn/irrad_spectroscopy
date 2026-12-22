#!/usr/bin/env python3
"""Generate the bundled gamma-line isotope table.

Data source
-----------
By default this script fetches the **IAEA LiveChart / Nuclear Data Services**
decay-radiation data (``nds.iaea.org/relnsd/v1/data``): ground states are
used for half-lives/decay modes and gamma radiation intensities are fetched per
nuclide.  The legacy KAERI HTML table can still be used with ``--source kaeri``
or ``--input-html FILE`` (e.g. from a saved/cached copy).

Filtering rule
--------------
Originally only nuclides with a half-life above 1 day were included.  That
excluded short-lived daughters of the natural decay chains (e.g. 214Pb, 214Bi,
208Tl, 228Ac, 212Pb, 212Bi), even though they are permanently present in
secular equilibrium.  This generator includes a nuclide when

    half_life_days >= --half-life-min-days
    OR (element, A) belongs to the natural U-238 / U-235 / Th-232 decay chains

Isomers / metastable states (mass numbers like ``60m`` or element symbols with
a comma) are skipped.

Usage
-----
    python scripts/generate_gamma_table.py
    python scripts/generate_gamma_table.py --input-html saved_table.html \
        --out irrad_spectroscopy/tables/gamma_table.yaml
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import OrderedDict
from html.parser import HTMLParser
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

KAERI_URL = (
    "http://atom.kaeri.re.kr:8080/cgi-bin/readgam"
    "?xmin={e_min}&xmax={e_max}&h=0&i={n_lines}&l=100000"
)
IAEA_BASE_URL = "https://nds.iaea.org/relnsd/v1/data"
IAEA_HEADERS = {"User-Agent": "Mozilla/5.0 (irrad_spectroscopy gamma-table generator)"}

# Natural decay-chain nuclides (U-238, U-235, Th-232 series). Short-lived
# members with useful gamma lines are included regardless of half-life.
DECAY_CHAIN_NUCLIDES = {
    # U-238 series
    ("U", 238), ("Th", 234), ("Pa", 234), ("U", 234), ("Th", 230),
    ("Ra", 226), ("Rn", 222), ("Po", 218), ("Pb", 214), ("Bi", 214),
    ("Po", 214), ("Pb", 210), ("Bi", 210), ("Po", 210), ("Pb", 206),
    # U-235 series (actinium series)
    ("U", 235), ("Th", 231), ("Pa", 231), ("Ac", 227), ("Th", 227),
    ("Fr", 223), ("Ra", 223), ("Rn", 219), ("Po", 215), ("Pb", 211),
    ("Bi", 211), ("Tl", 207),
    # Th-232 series
    ("Th", 232), ("Ra", 228), ("Ac", 228), ("Th", 228), ("Ra", 224),
    ("Rn", 220), ("Po", 216), ("Pb", 212), ("Bi", 212), ("Po", 212),
    ("Tl", 208),
}

HALF_LIFE_FACTORS = {
    "D": 24.0 * 3600.0,
    "H": 3600.0,
    "Y": 365.0 * 24.0 * 3600.0,
    "M": 60.0,
    "S": 1.0,
}


class _TableParser(HTMLParser):
    """Minimal HTML table parser returning a list of rows of cell texts."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(c.strip() for c in self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def parse_gamma_html(html_text):
    """Parse the gamma table HTML into a list of (energy, probability, meta) rows."""
    parser = _TableParser()
    parser.feed(html_text)
    rows = []
    for row in parser.rows:
        if len(row) < 3:
            continue
        e_raw, p_raw, meta = row[0], row[1], row[2]
        if not re.match(r"\s*\d", e_raw):
            continue  # header row
        rows.append((e_raw, p_raw, meta))
    return rows


def _parse_half_life(meta_parts):
    try:
        value = float(meta_parts[2])
        unit = meta_parts[3].strip().upper()[0]
        return value * HALF_LIFE_FACTORS[unit], value * HALF_LIFE_FACTORS[unit] / 86400.0
    except (IndexError, ValueError, KeyError):
        return None, None


def _http_get_text(url, timeout=60):
    from urllib.request import Request, urlopen

    req = Request(url, headers=IAEA_HEADERS)
    with urlopen(req, timeout=timeout) as response:
        return response.read().decode("latin-1", errors="ignore")


def fetch_iaea_ground_states():
    """Fetch all IAEA LiveChart ground states as a list of dict rows."""
    import csv
    import io

    url = f"{IAEA_BASE_URL}?fields=ground_states&nuclides=all"
    text = _http_get_text(url, timeout=120)
    return list(csv.DictReader(io.StringIO(text)))


def select_iaea_nuclides(
    ground_rows,
    half_life_min_days=1.0,
    include_decay_chains=True,
):
    """Select nuclides passing the half-life / natural-decay-chain rule."""
    selected = []
    for row in ground_rows:
        try:
            z = int(row.get("z", ""))
            n = int(row.get("n", ""))
            symbol = row.get("symbol", "").strip()
            half_life_s = float(row.get("half_life_sec", ""))
        except (TypeError, ValueError):
            continue
        if not symbol:
            continue
        mass = z + n
        in_chain = include_decay_chains and (symbol, mass) in DECAY_CHAIN_NUCLIDES
        if not in_chain and half_life_s / 86400.0 < half_life_min_days:
            continue
        decay_mode = (row.get("decay_1") or "").strip()
        selected.append(
            {
                "z": z,
                "n": n,
                "symbol": symbol,
                "A": mass,
                "half_life_s": half_life_s,
                "decay_mode": decay_mode,
            }
        )
    return selected


def fetch_iaea_decay_rads(nuclide_list, workers=8, cache_dir=None):
    """Fetch gamma decay-radiation rows for selected nuclides from IAEA."""
    import csv
    import io
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache = Path(cache_dir) if cache_dir else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)

    def fetch_one(info):
        label = f"{info['A']}{info['symbol']}"
        target_hl = float(info.get("half_life_s") or 0.0)
        cache_file = cache / f"{label}.csv" if cache is not None else None
        if cache_file is not None and cache_file.is_file():
            text = cache_file.read_text(encoding="latin-1", errors="ignore")
        else:
            url = f"{IAEA_BASE_URL}?fields=decay_rads&nuclides={label}&rad_types=g"
            try:
                text = _http_get_text(url, timeout=60)
            except Exception:
                return label, []
            if cache_file is not None:
                cache_file.write_text(text, encoding="latin-1")
        rows = []
        if not text.lstrip().startswith("energy"):
            return label, rows
        for row in csv.DictReader(io.StringIO(text)):
            try:
                energy = float(row.get("energy", ""))
                intensity = float(row.get("intensity", ""))  # percent
            except (TypeError, ValueError):
                continue
            # Ignore rows belonging to an isomer instead of the requested
            # ground state (IAEA returns both if present).
            try:
                row_hl = float(row.get("half_life_sec", ""))
            except (TypeError, ValueError):
                row_hl = None
            if row_hl is not None and target_hl > 0:
                if abs(row_hl - target_hl) / max(target_hl, 1.0) > 0.05:
                    continue
            # Keep nuclear gamma transitions; IAEA also lists atomic X-rays and
            # annihilation radiation with blank multipolarity/level fields.
            # Annihilation (511 keV) is handled separately via natural_background.
            multipolarity = (row.get("multipolarity") or "").strip()
            start_level = (row.get("start_level_energy") or "").strip()
            if not (multipolarity or start_level):
                continue
            rows.append((energy, intensity / 100.0))
        return label, rows

    rads = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = [executor.submit(fetch_one, info) for info in nuclide_list]
        for fut in as_completed(futures):
            label, rows = fut.result()
            rads[label] = rows
    return rads


def build_library_from_iaea(
    nuclide_list,
    rads_by_nuclide,
    element_table,
    e_min=1.0,
    e_max=20000.0,
    half_life_min_days=1.0,
    n_lines=10,
    prob_lim=1e-2,
):
    """Build the gamma-table dict from IAEA ground states + decay radiation."""
    isotopes = {}
    for info in nuclide_list:
        label = f"{info['A']}{info['symbol']}"
        rows = rads_by_nuclide.get(label, [])
        lines = [
            (e, p)
            for e, p in rows
            if e_min <= e <= e_max and p >= prob_lim
        ]
        if not lines:
            continue
        lines.sort(key=lambda x: -x[1])
        lines = lines[:n_lines]
        symbol = info["symbol"]
        if symbol not in element_table["Z"]:
            continue
        entry = isotopes.setdefault(
            symbol,
            {
                "name": element_table["names"].get(symbol, symbol),
                "Z": int(element_table["Z"][symbol]),
                "A": OrderedDict(),
            },
        )
        entry["A"][info["A"]] = {
            "reaction": None,
            "cross_section": None,
            "half_life": float(info["half_life_s"]),
            "decay_mode": info["decay_mode"] or None,
            "lines": [float(e) for e, _ in lines],
            "probability": [float(p) for _, p in lines],
        }
    ordered = OrderedDict()
    for symbol, entry in sorted(isotopes.items(), key=lambda kv: kv[1]["Z"]):
        entry["A"] = OrderedDict(sorted(entry["A"].items()))
        ordered[symbol] = entry
    meta = (
        f"Automated library created on {time.asctime()} from IAEA LiveChart/NDS "
        f"decay-radiation data. Contains gammas with energies between {e_min} keV "
        f"and {e_max} keV with half-life greater than {half_life_min_days} days; "
        f"short-lived members of the natural U-238, U-235 and Th-232 decay chains "
        f"are included regardless of half-life. The {n_lines} most prominent "
        f"lines with probabilities above {prob_lim * 100:g} % are included."
    )
    return OrderedDict([("meta_data", meta), ("isotopes", ordered)])


def _to_plain(obj):
    """Recursively convert OrderedDict / tuple values to plain YAML-safe types."""
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def build_library(
    rows,
    element_table,
    e_min=1.0,
    e_max=20000.0,
    half_life_min_days=1.0,
    n_lines=10,
    prob_lim=1e-2,
    include_decay_chains=True,
):
    """Apply filtering rules and build the gamma-table dict."""
    isotopes = {}

    for e_raw, p_raw, meta in rows:
        try:
            energy = float(e_raw.split("(")[0])
            prob = float(p_raw.replace("%", "")) / 100.0
            parts = meta.split()
            iso_label = parts[0]
            decay_mode = parts[1].strip("()")
            symbol = iso_label.split("-")[0]
            mass_str = iso_label.split("-")[1]
            mass_number = int(mass_str)
            half_life_s, half_life_days = _parse_half_life(parts)
        except (ValueError, IndexError):
            continue  # isomers / malformed rows

        if "," in symbol or "," in iso_label:
            continue  # isomers are not included
        if symbol not in element_table["Z"]:
            continue
        if not (e_min <= energy <= e_max):
            continue
        if prob < prob_lim:
            continue
        in_chain = include_decay_chains and (symbol, mass_number) in DECAY_CHAIN_NUCLIDES
        if not in_chain and (half_life_days is None or half_life_days < half_life_min_days):
            continue

        entry = isotopes.setdefault(
            symbol,
            {
                "name": element_table["names"][symbol],
                "Z": int(element_table["Z"][symbol]),
                "A": OrderedDict(),
            },
        )
        iso = entry["A"].setdefault(
            mass_number,
            {
                "reaction": None,
                "cross_section": None,
                "half_life": half_life_s,
                "decay_mode": decay_mode,
                "lines": [],
                "probability": [],
            },
        )
        iso["lines"].append(energy)
        iso["probability"].append(prob)

    # keep the n_lines strongest lines per isotope, sorted by probability desc
    for entry in isotopes.values():
        for iso in entry["A"].values():
            pairs = sorted(
                zip(iso["lines"], iso["probability"]),
                key=lambda x: -x[1],
            )[:n_lines]
            iso["lines"] = [float(e) for e, _ in pairs]
            iso["probability"] = [float(p) for _, p in pairs]

    # sort elements by Z and nuclei by A
    ordered = OrderedDict()
    for symbol, entry in sorted(isotopes.items(), key=lambda kv: kv[1]["Z"]):
        entry["A"] = OrderedDict(sorted(entry["A"].items()))
        ordered[symbol] = entry

    meta = (
        f"Automated library created on {time.asctime()}. Contains gammas "
        f"with energies between {e_min} keV and {e_max} keV with half-life "
        f"greater than {half_life_min_days} days; short-lived members of the "
        f"natural U-238, U-235 and Th-232 decay chains are included regardless "
        f"of half-life. The {n_lines} most prominent lines with probabilities "
        f"above {prob_lim * 100:g} % are included."
    )
    return OrderedDict([("meta_data", meta), ("isotopes", ordered)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["iaea", "kaeri"],
        default="iaea",
        help="Gamma-table source (default: iaea LiveChart/NDS)",
    )
    parser.add_argument(
        "--url",
        default=KAERI_URL,
        help="KAERI source URL template with {e_min}, {e_max}, {n_lines} placeholders",
    )
    parser.add_argument("--input-html", default=None, help="Parse a saved KAERI-style HTML table instead of downloading")
    parser.add_argument("--e-min", type=float, default=1.0)
    parser.add_argument("--e-max", type=float, default=20000.0)
    parser.add_argument("--half-life-min-days", type=float, default=1.0)
    parser.add_argument("--n-lines", type=int, default=10)
    parser.add_argument("--prob-lim", type=float, default=0.01)
    parser.add_argument("--no-decay-chains", action="store_true")
    parser.add_argument("--iaea-workers", type=int, default=8)
    parser.add_argument("--cache-dir", default=None, help="Optional directory to cache IAEA CSV responses")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "irrad_spectroscopy" / "tables" / "gamma_table.yaml"),
    )
    args = parser.parse_args()

    element_table_path = REPO_ROOT / "irrad_spectroscopy" / "tables" / "element_table.yaml"
    element_table = yaml.safe_load(element_table_path.read_text(encoding="utf-8"))

    if args.input_html:
        html_text = Path(args.input_html).read_text(encoding="utf-8", errors="ignore")
        rows = parse_gamma_html(html_text)
        if not rows:
            raise SystemExit("No gamma-table rows parsed from source HTML")
        library = build_library(
            rows,
            element_table,
            e_min=args.e_min,
            e_max=args.e_max,
            half_life_min_days=args.half_life_min_days,
            n_lines=args.n_lines,
            prob_lim=args.prob_lim,
            include_decay_chains=not args.no_decay_chains,
        )
    elif args.source == "iaea":
        print("Fetching IAEA LiveChart ground states ...")
        ground_rows = fetch_iaea_ground_states()
        nuclides = select_iaea_nuclides(
            ground_rows,
            half_life_min_days=args.half_life_min_days,
            include_decay_chains=not args.no_decay_chains,
        )
        print(
            f"Fetching IAEA decay radiation for {len(nuclides)} nuclide(s) "
            f"with {args.iaea_workers} worker(s) ..."
        )
        rads = fetch_iaea_decay_rads(
            nuclides,
            workers=args.iaea_workers,
            cache_dir=args.cache_dir,
        )
        library = build_library_from_iaea(
            nuclides,
            rads,
            element_table,
            e_min=args.e_min,
            e_max=args.e_max,
            half_life_min_days=args.half_life_min_days,
            n_lines=args.n_lines,
            prob_lim=args.prob_lim,
        )
    else:
        from urllib.request import urlopen

        url = args.url.format(
            e_min=args.e_min, e_max=args.e_max, n_lines=args.n_lines
        )
        print(f"Downloading gamma table from {url} ...")
        with urlopen(url, timeout=60) as response:
            html_text = response.read().decode("utf-8", errors="ignore")
        rows = parse_gamma_html(html_text)
        if not rows:
            raise SystemExit("No gamma-table rows parsed from source")
        library = build_library(
            rows,
            element_table,
            e_min=args.e_min,
            e_max=args.e_max,
            half_life_min_days=args.half_life_min_days,
            n_lines=args.n_lines,
            prob_lim=args.prob_lim,
            include_decay_chains=not args.no_decay_chains,
        )

    out_path = Path(args.out)
    out_path.write_text(
        yaml.safe_dump(_to_plain(library), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    n_iso = len(library["isotopes"])
    n_nuc = sum(len(e["A"]) for e in library["isotopes"].values())
    print(f"Wrote {out_path} ({n_iso} elements, {n_nuc} nuclides)")


if __name__ == "__main__":
    main()
