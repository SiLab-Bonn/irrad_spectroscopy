"""Tests for the summary overview generator."""
import json

from irrad_spectroscopy.summary import generate_summary, scan_reports


def _write_report(path, name, isotopes, strl_pass=True, strl=None):
    summary = {
        "title": f"{name} Analysis Report",
        "folder": name,
        "detector": "D1",
        "measurement_date": "2026-03-16 16:52",
        "mass_g": 1800.0,
        "distance_cm": 30.0,
        "isotopes": isotopes,
        "total_dose": 1.4e-5,
        "strl": strl if strl is not None else [{"isotope": "134_Cs", "status": "OK"}],
        "strl_sum": 0.37,
        "strl_pass": strl_pass,
        "strl_unlisted": False,
        "regulatory_backend": "strlschv_de",
    }
    peaks = [{"name": "134_Cs_0", "quality": {"pass": True}}]
    html = (
        "<html><body><script>\n"
        f"const PEAKS = {json.dumps(peaks)};\n"
        f"const REPORT = {json.dumps(summary)};\n"
        "</script></body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def test_scan_and_generate_summary(tmp_path):
    _write_report(
        tmp_path / "HZ-1" / "output" / "HZ-1_peak_review.html",
        "HZ-1",
        [{"isotope": "134_Cs", "activity": 52.5, "activity_err": 2.41}],
    )
    _write_report(
        tmp_path / "sub" / "HZ#2" / "output" / "HZ#2_peak_review.html",
        "HZ#2",
        [{"isotope": "82_Br", "activity": 137.0, "activity_err": 23.6}],
    )
    entries = scan_reports(tmp_path)
    assert len(entries) == 2

    out, entries = generate_summary(tmp_path)
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "HZ-1" in text and "HZ#2" in text
    assert "134_Cs" in text and "82_Br" in text
    # '#' in a path must be URL-encoded in links
    assert "HZ%232" in text


def test_failing_isotope_highlighted(tmp_path):
    _write_report(
        tmp_path / "HZ-3" / "output" / "HZ-3_peak_review.html",
        "HZ-3",
        [
            {"isotope": "134_Cs", "activity": 52.5, "activity_err": 2.41},
            {"isotope": "152_Eu", "activity": 5.0, "activity_err": 0.3},
        ],
        strl_pass=False,
        strl=[
            {"isotope": "134_Cs", "status": "OK", "ratio": 0.2},
            {"isotope": "152_Eu", "status": "FAIL", "ratio": 1.7},
        ],
    )
    out, _ = generate_summary(tmp_path)
    text = out.read_text(encoding="utf-8")
    assert 'class="iso iso-fail" title="Fails StrlSchV Freigabe' in text
    # The failing span belongs to 152_Eu, the passing one stays plain
    assert 'class="iso">134_Cs:' in text
    assert 'iso-fail" title="Fails StrlSchV Freigabe (ratio Ci/FGi = 1.7)">152_Eu:' in text

