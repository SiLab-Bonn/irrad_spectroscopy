"""Tests for the HISKP Freimessung Laufzettel prefilling."""
import datetime

from irrad_spectroscopy.config import load_config, reset_config
from irrad_spectroscopy.laufzettel import (
    default_template_path,
    generate_laufzettel,
    latex_escape,
    render_laufzettel,
)


def _sample_result(folder):
    return {
        "folder": folder,
        "output_dir": folder / "output",
        "detector": "D1",
        "measurement_date": datetime.datetime(2026, 3, 12, 9, 30),
        "distance_cm": 30.0,
        "sig_live": 3600.0,
        "background_path": folder / "Untergrund_&_D1.Spe",
        "mass_g": 100.0,
        "activities": {
            "60_Co_0": {"energy": 1173.2, "probability": 0.999},
            "60_Co_1": {
                "energy": 1332.5,
                "probability": 0.9998,
                "mda_bq": 2.5,
            },
        },
        "iso_activity": {
            "60_Co": {
                "activity": 1230.0,
                "activity_err": 45.0,
                "lines": ["60_Co_0", "60_Co_1"],
            },
            "137_Cs": {
                "activity": 0.5,
                "activity_err": 0.1,
                "lines": [],
            },
        },
        "strl_results": {
            "60_Co": {
                "activity": 1230.0,
                "Bq_g": 12.3,
                "Bq_g_limit": 0.1,
                "surface_limit": 1.0,
                "ratio_Bq_g": 123.0,
                "in_table": True,
            },
            "Unlisted_999": {
                "activity": 0.5,
                "Bq_g": 0.005,
                "Bq_g_limit": None,
                "surface_limit": None,
                "ratio_Bq_g": None,
                "in_table": False,
            },
        },
    }


def test_hiskp_preset_enables_bundled_template():
    cfg = load_config("hiskp")
    lz = cfg["report"]["laufzettel"]
    assert lz["enabled"] is True
    assert lz["template"] == str(default_template_path())
    assert default_template_path().is_file()
    reset_config()


def test_generic_preset_disables_laufzettel():
    cfg = load_config("generic")
    lz = cfg["report"]["laufzettel"]
    assert lz["enabled"] is False
    assert lz["template"] is None
    reset_config()


def test_render_fills_analysis_fields_and_leaves_manual_fields_open(tmp_path):
    cfg = load_config("hiskp")
    result = _sample_result(tmp_path / "HZ-260312-01")
    text = render_laufzettel(result, config=cfg)

    assert "12.03.2026" in text
    assert "18066047" in text  # D1 serial from HISKP config
    assert "3600\\,s" in text
    assert "30\\,cm" in text
    # LaTeX-escaping of the background filename
    assert "Untergrund\\_\\&\\_D1.Spe" in text

    # Filled automatic fields replaced their placeholders
    assert r"\lzstextfield{MEASUREMENT_DATE}" not in text
    assert r"\lzstextfield{DETECTOR_SERIAL}" not in text
    # Untouched manual fields still use the original blank boxes
    assert r"{Mat.-Dicke: }\stextbox{.1\linewidth}" in text
    assert r"\SquareCheckBox{Messung erfolgt:}" in text

    # Gamma table: isotopes formatted, dominant line chosen, manual columns blank
    assert r"\lzcell{\linewidth}{Co-60}" in text
    assert "1332.5" in text
    assert "1.23\\times10^{3}" in text
    assert "45" in text
    assert r"\lzcell{\linewidth}{$2.5$ Bq}" in text

    # Release table: limits and specific activities, manual branches/checks open
    assert r"\lzcell{\linewidth}{Co-60}" in text
    assert "0.1" in text and "12.3" in text
    assert "Bq/g" in text
    assert r"\SquareCheckBox{\S 36 StrlSchV:}" in text
    assert "Kontamination" in text
    reset_config()


def test_generate_laufzettel_writes_tex_and_pdf_when_available(tmp_path):
    import shutil

    cfg = load_config("hiskp")
    result = _sample_result(tmp_path / "HZ-260312-02")
    out = generate_laufzettel(result, config=cfg)
    assert out.name == "HZ-260312-02_Laufzettel.tex"
    assert out.is_file()
    content = out.read_text(encoding="utf-8")
    assert r"\begin{document}" in content
    assert r"\end{document}" in content
    if shutil.which("pdflatex"):
        pdf = out.with_suffix(".pdf")
        assert pdf.is_file()
        assert pdf.stat().st_size > 1000
        assert not out.with_suffix(".aux").exists()
        assert not out.with_suffix(".log").exists()
    reset_config()


def test_generate_laufzettel_can_skip_pdf(tmp_path):
    cfg = load_config("hiskp")
    cfg["report"]["laufzettel"]["compile_pdf"] = False
    result = _sample_result(tmp_path / "HZ-260312-03")
    out = generate_laufzettel(result, config=cfg)
    assert out.is_file()
    assert not out.with_suffix(".pdf").exists()
    reset_config()


def test_latex_escape_handles_special_characters():
    assert latex_escape("a_b&c%d#e") == r"a\_b\&c\%d\#e"
    assert latex_escape("{x}\\y") == r"\{x\}\textbackslash{}y"


def test_render_filters_tex_rows_by_mda_or_mda_over_limit(tmp_path):
    cfg = load_config("hiskp")
    result = {
        "folder": tmp_path / "HZ-filter",
        "output_dir": tmp_path / "HZ-filter" / "output",
        "detector": "D1",
        "measurement_date": datetime.datetime(2026, 3, 12),
        "distance_cm": 30.0,
        "sig_live": 100.0,
        "background_path": None,
        "mass_g": 100.0,
        "activities": {
            "60_Co_0": {"energy": 1332.5, "probability": 0.9998, "mda_bq": 2.5},
            "137_Cs_0": {"energy": 661.7, "probability": 0.85, "mda_bq": 1.0},
            "22_Na_0": {"energy": 1274.5, "probability": 0.999, "mda_bq": 200.0},
            "7_Be_0": {"energy": 477.6, "probability": 0.10, "mda_bq": 50.0},
        },
        "iso_activity": {
            "60_Co": {"activity": 1230.0, "activity_err": 45.0, "lines": ["60_Co_0"]},
            "137_Cs": {"activity": 0.01, "activity_err": 0.005, "lines": ["137_Cs_0"]},
            "22_Na": {"activity": 0.01, "activity_err": 0.005, "lines": ["22_Na_0"]},
            "7_Be": {"activity": 0.01, "activity_err": 0.005, "lines": ["7_Be_0"]},
        },
        "strl_results": {
            "60_Co": {"activity": 1230.0, "Bq_g": 12.3, "Bq_g_limit": 0.1, "in_table": True},
            "137_Cs": {"activity": 0.01, "Bq_g": 1e-4, "Bq_g_limit": 1.0, "in_table": True},
            "22_Na": {"activity": 0.01, "Bq_g": 1e-4, "Bq_g_limit": 0.1, "in_table": True},
            "7_Be": {"activity": 0.01, "Bq_g": 1e-4, "Bq_g_limit": float("inf"), "in_table": True},
        },
    }
    text = render_laufzettel(result, config=cfg)
    assert r"\lzcell{\linewidth}{Co-60}" in text
    assert r"\lzcell{\linewidth}{Na-22}" in text
    assert r"\lzcell{\linewidth}{Cs-137}" not in text
    assert r"\lzcell{\linewidth}{Be-7}" not in text
    reset_config()
