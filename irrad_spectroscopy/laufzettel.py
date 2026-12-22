"""Prefill the HISKP Freimessung Laufzettel LaTeX protocol.

Only values that are actually produced by the spectroscopy analysis are filled
in.  Procedural/legal entries (Erfassungsnummer, signatures, checkboxes,
contamination wiping results, material thickness, correction factors, ...)
remain blank for manual completion.
"""
from __future__ import annotations

import datetime as _dt
import math
import re
import shutil
import subprocess
from pathlib import Path

from irrad_spectroscopy.config import get_config
from irrad_spectroscopy.physics import combine_mda_bq

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE = _TEMPLATE_DIR / "hiskp" / "Freimessung-Laufzettel.tex"

_FIELD_KEYS = (
    "MEASUREMENT_DATE",
    "DETECTOR_SERIAL",
    "MEASUREMENT_LIVE_TIME",
    "DISTANCE",
    "BACKGROUND",
)

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def default_template_path():
    """Return the bundled HISKP Laufzettel template path."""
    return DEFAULT_TEMPLATE


def latex_escape(value):
    """Escape arbitrary text for safe insertion into LaTeX."""
    text = "" if value is None else str(value)
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def format_isotope(label):
    """Format an internal isotope label (``60_Co``) as ``Co-60``."""
    text = str(label or "").strip()
    if not text:
        return ""
    if "_" in text:
        mass, element = text.split("_", 1)
    elif "-" in text:
        element, mass = text.split("-", 1)
    else:
        return latex_escape(text)
    if not mass or not mass[0].isdigit():
        return latex_escape(text)
    if mass.endswith("m") and mass[:-1].isdigit():
        mass = mass[:-1] + "m"
    return latex_escape(f"{element}-{mass}")


def _num_tex(value, sig=3):
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value):
        return ""
    if value == 0:
        return "0"
    av = abs(value)
    if av >= 1e3 or av < 1e-2:
        exp = int(math.floor(math.log10(av)))
        mant = value / (10.0 ** exp)
        return f"{mant:.{sig - 1}f}\\times10^{{{exp}}}"
    return f"{value:.{sig}g}"


def _fmt_activity(activity, activity_err=None):
    num = _num_tex(activity)
    if not num:
        return ""
    err = _num_tex(activity_err)
    if err and err != "0":
        return f"${num} \\pm {err}$ Bq"
    return f"${num}$ Bq"


def _fmt_quantity(value, unit):
    num = _num_tex(value)
    return f"${num}$ {unit}" if num else ""


def _fmt_date(value):
    if value is None or value == "":
        return ""
    if isinstance(value, _dt.datetime):
        return value.strftime("%d.%m.%Y")
    if isinstance(value, _dt.date):
        return value.strftime("%d.%m.%Y")
    text = str(value).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d.%m.%Y"):
        try:
            return _dt.datetime.strptime(text, fmt).strftime("%d.%m.%Y")
        except ValueError:
            pass
    return latex_escape(text)


def _fmt_distance(value):
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value):
        return ""
    return f"{value:g}\\,cm"


def _fmt_live_time(value):
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value) or value < 0:
        return ""
    if value < 10:
        return f"{value:.1f}\\,s"
    return f"{value:.0f}\\,s"



def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _isotope_mda(result, iso, info=None):
    """Return the inverse-quadrature combined per-line MDA, or None."""
    info = info or {}
    direct = _finite_float(info.get("mda_bq"))
    if direct is not None and direct >= 0:
        return direct
    iso_activity = result.get("iso_activity") or {}
    lines = info.get("lines")
    if not lines:
        lines = (iso_activity.get(iso) or {}).get("lines") or []
    if not lines:
        for entry in result.get("isotopes") or result.get("strl") or []:
            if isinstance(entry, dict) and entry.get("isotope") == iso:
                direct = _finite_float(entry.get("mda_bq"))
                if direct is not None and direct >= 0:
                    return direct
                lines = entry.get("lines") or []
                break
    activities = result.get("activities") or {}
    mdas = []
    for line_name in lines:
        act = activities.get(line_name) or {}
        mda = _finite_float(act.get("mda_bq"))
        if mda is not None and mda > 0:
            mdas.append(mda)
    return combine_mda_bq(mdas)


def _strl_limits_by_iso(result):
    """Map isotope label -> (Bq_g_limit, in_table) from the result payload."""
    limits = {}
    strl_results = result.get("strl_results")
    if isinstance(strl_results, dict) and strl_results:
        for iso, row in strl_results.items():
            if not isinstance(row, dict):
                continue
            limits[iso] = (
                row.get("Bq_g_limit", row.get("bq_g_limit")),
                row.get("in_table", True),
            )
        return limits
    for entry in result.get("strl") or []:
        if isinstance(entry, dict) and entry.get("isotope"):
            limits[entry["isotope"]] = (
                entry.get("bq_g_limit"),
                entry.get("in_table", True),
            )
    return limits


def _should_report_laufzettel(activity, mda_bq, limit_bq_g, in_table, mass_g):
    """Include detected rows or rows whose MDA/g cannot clear the limit.

    A row is kept if its measured activity is above the MDA, or if its
    specific-activity MDA exceeds the unrestricted release limit (so the
    non-detection does not prove compliance).  Missing MDA/limit information
    is kept rather than silently dropped.
    """
    if mda_bq is None:
        return True
    activity = _finite_float(activity)
    if activity is not None and activity > mda_bq:
        return True
    if in_table is False:
        return True
    if limit_bq_g is None:
        return True
    try:
        limit = float(limit_bq_g)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(limit):
        # "Unbeschränkt" limit: no finite MDA/g can exceed it.
        return False
    mass_g = _finite_float(mass_g)
    if mass_g is None or mass_g <= 0:
        return True
    return (mda_bq / mass_g) > limit


def _isotope_rows(result, cfg):
    """Return rows for the gamma-spectroscopy table (Nuklid, Linie, Activity)."""
    activities = result.get("activities") or {}
    iso_activity = result.get("iso_activity")
    if iso_activity is None:
        iso_activity = {}
        for iso in result.get("isotopes") or []:
            if isinstance(iso, dict) and iso.get("isotope"):
                iso_activity[iso["isotope"]] = {
                    "activity": iso.get("activity"),
                    "activity_err": iso.get("activity_err"),
                    "mda_bq": iso.get("mda_bq"),
                    "lines": iso.get("lines") or [],
                }
    strl_limits = _strl_limits_by_iso(result)
    mass_g = result.get("mass_g")

    rows = []
    for iso in sorted(iso_activity):
        info = iso_activity.get(iso) or {}
        activity = info.get("activity")
        activity_err = info.get("activity_err")
        iso_mda = _isotope_mda(result, iso, info)
        limit, in_table = strl_limits.get(iso, (None, None))
        if not _should_report_laufzettel(
            activity, iso_mda, limit, in_table, mass_g
        ):
            continue
        line_energy = None
        line_mda = None
        best_score = None
        for line_name in info.get("lines") or []:
            act = activities.get(line_name) or {}
            energy = act.get("energy")
            prob = act.get("probability", 0.0)
            try:
                energy = float(energy)
            except (TypeError, ValueError):
                continue
            try:
                prob = float(prob)
            except (TypeError, ValueError):
                prob = 0.0
            score = (prob, energy)
            if best_score is None or score > best_score:
                best_score = score
                line_energy = energy
                line_mda = act.get("mda_bq")
        line_text = f"${line_energy:.1f}$ keV" if line_energy is not None else ""
        # Korrektur, max. Akt., max. spez. Akt. need manual/absorption
        # information not produced by the analysis.
        rows.append(
            [
                format_isotope(iso),
                line_text,
                _fmt_quantity(line_mda, "Bq"),
                _fmt_activity(activity, activity_err),
                None,
                None,
                None,
            ]
        )
    return rows


def _freigabe_rows(result, cfg):
    """Return rows for the summary/release table.

    Only the isotope name, the unrestricted specific-activity limit (Bq/g) and
    the measured specific activity are filled.  Contamination limits, other
    release routes, checkboxes and legal decisions stay manual.
    """
    strl_results = result.get("strl_results")
    iso_activity = result.get("iso_activity") or {}
    mass_g = result.get("mass_g")
    items = []
    if isinstance(strl_results, dict) and strl_results:
        for iso in sorted(strl_results):
            r = strl_results.get(iso) or {}
            if not isinstance(r, dict):
                continue
            activity = r.get("activity")
            if activity is not None and activity <= 0:
                continue
            lines_info = iso_activity.get(iso) or {}
            iso_mda = _isotope_mda(result, iso, lines_info)
            items.append(
                {
                    "isotope": iso,
                    "activity": activity,
                    "bq_g": r.get("Bq_g"),
                    "limit": r.get("Bq_g_limit"),
                    "in_table": r.get("in_table", True),
                    "mda_bq": iso_mda,
                }
            )
    else:
        for entry in result.get("strl") or result.get("isotopes") or []:
            if not isinstance(entry, dict) or not entry.get("isotope"):
                continue
            iso = entry["isotope"]
            items.append(
                {
                    "isotope": iso,
                    "activity": entry.get("activity"),
                    "bq_g": entry.get("bq_g"),
                    "limit": entry.get("bq_g_limit"),
                    "in_table": entry.get("in_table", True),
                    "mda_bq": entry.get("mda_bq")
                    if entry.get("mda_bq") is not None
                    else _isotope_mda(result, iso, entry),
                }
            )
    rows = []
    for item in items:
        if not _should_report_laufzettel(
            item.get("activity"),
            item.get("mda_bq"),
            item.get("limit"),
            item.get("in_table"),
            mass_g,
        ):
            continue
        limit = item.get("limit")
        if limit == float("inf"):
            limit_text = "unbeschränkt"
        else:
            limit_text = _fmt_quantity(limit, "Bq/g")
        rows.append(
            [
                format_isotope(item["isotope"]),
                None,
                limit_text,
                None,
                None,
                None,
                _fmt_quantity(item.get("bq_g"), "Bq/g"),
            ]
        )
    return rows


def _latex_rows(rows, n_columns):
    out = []
    for row in rows:
        cells = []
        for idx in range(n_columns):
            content = row[idx] if idx < len(row) else None
            if content:
                cells.append(r"\lzcell{\linewidth}{" + str(content) + "}")
            else:
                cells.append(r"\lzcellblank{\linewidth}")
        out.append("\t" + "&".join(cells) + r"\\")
    return "\n".join(out) + ("\n" if out else "")


def _replace_block(text, name, body):
    start = f"% BEGIN_LAUFZETTEL:{name}"
    end = f"% END_LAUFZETTEL:{name}"
    pattern = re.compile(
        re.escape(start) + r"[^\n]*\n.*?" + re.escape(end),
        re.DOTALL,
    )
    replacement = f"{start}\n{body}{end}"
    new_text, count = pattern.subn(lambda _m: replacement, text, count=1)
    if count != 1:
        raise ValueError(f"Laufzettel template is missing block markers: {name}")
    return new_text


def _replace_field(text, key, value):
    pattern = re.compile(
        r"\\lzstextfield\{" + re.escape(key) + r"\}\{([^{}]*)\}"
    )
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"Laufzettel template is missing field: {key}")
    if not value:
        return text
    width = match.group(1)
    replacement = r"\lzfilled{" + width + "}{" + str(value) + "}"
    return pattern.sub(lambda _m: replacement, text, count=1)


def render_laufzettel(result, template_path=None, config=None):
    """Return the prefilled Laufzettel LaTeX source for an analysis result."""
    cfg = config if config is not None else get_config()
    template_path = template_path or (
        (cfg.get("report", {}).get("laufzettel", {}) or {}).get("template")
    )
    path = Path(template_path).expanduser() if template_path else default_template_path()
    if not path.is_file():
        raise FileNotFoundError(f"Laufzettel template not found: {path}")
    text = path.read_text(encoding="utf-8")

    detector = result.get("detector")
    detectors_cfg = cfg.get("detectors") or {}
    detector_serial = ""
    if detector and isinstance(detectors_cfg.get(detector), dict):
        detector_serial = detectors_cfg[detector].get("serial") or ""

    background = result.get("background_path") or result.get("background_file") or ""
    background_text = latex_escape(Path(str(background)).name) if background else ""

    live_time = result.get("sig_live")
    if live_time is None:
        live_time = result.get("sig_live_s")

    fields = {
        "MEASUREMENT_DATE": _fmt_date(result.get("measurement_date")),
        "DETECTOR_SERIAL": latex_escape(detector_serial),
        "MEASUREMENT_LIVE_TIME": _fmt_live_time(live_time),
        "DISTANCE": _fmt_distance(result.get("distance_cm")),
        "BACKGROUND": background_text,
    }
    for key in _FIELD_KEYS:
        text = _replace_field(text, key, fields.get(key))

    gamma_rows = _isotope_rows(result, cfg)
    while len(gamma_rows) < 6:
        gamma_rows.append([None] * 7)
    text = _replace_block(text, "GAMMA_ROWS", _latex_rows(gamma_rows, 7))

    freigabe_rows = _freigabe_rows(result, cfg)
    while len(freigabe_rows) < 6:
        freigabe_rows.append([None] * 7)
    text = _replace_block(text, "FREIGABE_ROWS", _latex_rows(freigabe_rows, 7))
    return text


def generate_laufzettel(result, output_path=None, template_path=None, config=None):
    """Write the prefilled Laufzettel ``.tex`` and return its path.

    If ``output_path`` is a directory or omitted, the filename is derived from
    the measurement folder name plus ``_Laufzettel.tex``.
    """
    cfg = config if config is not None else get_config()
    if output_path is None:
        folder = Path(result.get("folder") or "measurement")
        ofd = result.get("output_dir")
        out_dir = Path(ofd) if ofd else folder / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{folder.name}_Laufzettel.tex"
    else:
        output_path = Path(output_path)
        if output_path.exists() and output_path.is_dir():
            folder = Path(result.get("folder") or "measurement")
            output_path = output_path / f"{folder.name}_Laufzettel.tex"
        elif output_path.suffix != ".tex":
            output_path.mkdir(parents=True, exist_ok=True)
            folder = Path(result.get("folder") or "measurement")
            output_path = output_path / f"{folder.name}_Laufzettel.tex"
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)

    tex = render_laufzettel(result, template_path=template_path, config=cfg)
    output_path.write_text(tex, encoding="utf-8")

    compile_pdf = bool(
        (cfg.get("report", {}).get("laufzettel", {}) or {}).get("compile_pdf", True)
    )
    if compile_pdf:
        pdflatex = shutil.which("pdflatex")
        if pdflatex:
            _compile_latex(pdflatex, output_path)
    return output_path


def _compile_latex(pdflatex, tex_path):
    """Compile a Laufzettel with pdflatex, cleaning temporary files on success."""
    cmd = [
        pdflatex,
        "-interaction=nonstopmode",
        "-halt-on-error",
        tex_path.name,
    ]
    cwd = str(tex_path.parent)
    ok = True
    for _ in range(2):  # second pass resolves references/bookmarks
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if proc.returncode != 0:
            ok = False
            print(f"WARNING: pdflatex failed for {tex_path.name}")
            tail = "\n".join((proc.stdout or "").splitlines()[-10:])
            if tail:
                print(tail)
            break
    if ok:
        for suffix in (".aux", ".out", ".log"):
            temp = tex_path.with_suffix(suffix)
            try:
                temp.unlink()
            except OSError:
                pass
