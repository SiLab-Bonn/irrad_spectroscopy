"""Tests for Compton review annotations in the HTML report and CLI."""

import numpy as np

from irrad_spectroscopy.report import generate_peak_report


def _write_report(tmp_path, name, compton_features=None, **kwargs):
    out = tmp_path / name
    energies = np.arange(0.0, 400.0, 1.0)
    counts = np.ones_like(energies)
    found_peaks = {}
    activities = {}
    if compton_features is not None:
        kwargs["compton_features"] = compton_features
    generate_peak_report(
        found_peaks,
        activities,
        {},
        energies,
        counts,
        out,
        title="Test Peak Review",
        **kwargs,
    )
    return out.read_text(encoding="utf-8")


def _record():
    return {
        "low_keV": 145.0,
        "high_keV": 176.0,
        "state": "ambiguous",
        "reason": "Broad fit; inspect region",
        "predictions": [
            {
                "kind": "edge",
                "parent_id": "105_Ag_280.54",
                "parent_energy_keV": 280.54,
                "energy_keV": 146.82,
                "shadow": {
                    "state": "ambiguous",
                    "reason": "wide Gaussian may absorb endpoint",
                },
            },
            {
                "kind": "backscatter",
                "parent_id": "annihilation_511",
                "parent_energy_keV": 511.0,
                "energy_keV": 170.33,
            },
        ],
        "observations": [
            {
                "peak_id": "151_Gd_2",
                "energy_keV": 174.38,
                "sigma_ratio": 3.55,
                "offset_keV": -2.94,
            }
        ],
    }


def test_report_without_compton_has_no_compton_ui(tmp_path):
    omitted = _write_report(tmp_path, "omitted.html")
    explicit_none = _write_report(tmp_path, "none.html", compton_features=None)
    explicit_empty = _write_report(tmp_path, "empty.html", compton_features=[])

    assert omitted == explicit_none == explicit_empty
    assert 'id="showComptonOverview"' not in omitted
    assert 'id="showComptonCombined"' not in omitted
    assert "const COMPTON = [];" in omitted


def test_report_with_compton_adds_toggle_predictions_and_markers(tmp_path):
    html = _write_report(tmp_path, "compton.html", compton_features=[_record()])

    # Toggles are present and unchecked by default to keep the overview uncluttered.
    assert 'id="showComptonOverview"' in html
    assert 'id="showComptonCombined"' in html
    toggle_ui = html[
        html.index('id="showComptonOverview"') - 40 : html.index('id="showComptonOverview"') + 120
    ]
    assert "checked" not in toggle_ui

    # Predictions are explicitly labelled as predictions, not detections.
    assert "Compton Review — predictions, not detections" in html
    assert "not detections" in html
    assert "Compton predictions (not detections)" in html
    assert "diamond-open" in html

    # Review data reaches both the review section and the overview-marker helper.
    for needle in (
        "146.82",
        "170.33",
        "280.54",
        "105_Ag_280.54",
        "annihilation_511",
        "151_Gd_2",
        "174.38",
        "3.55",
        "-2.94",
        "wide Gaussian may absorb endpoint",
        "Broad fit; inspect region",
    ):
        assert needle in html


def test_report_escapes_untrusted_compton_fields(tmp_path):
    evil = _record()
    evil["reason"] = "<script>alert('reason')</script>"
    evil["predictions"][0]["parent_id"] = '"><img src=x onerror=alert(1)>'
    evil["predictions"][0]["shadow"]["reason"] = "</script><script>alert(2)</script>"
    evil["observations"][0]["peak_id"] = "<b>peak&id</b>"

    html = _write_report(tmp_path, "escaped.html", compton_features=[evil])

    assert "<script>alert('reason')</script>" not in html
    assert "</script><script>alert(2)</script>" not in html
    assert "<img src=x onerror=alert(1)>" not in html
    assert "<b>peak&id</b>" not in html
    # JSON is embedded with HTML-significant characters escaped.
    assert "\\u003cscript\\u003e" in html
    assert "\\u003c/script\\u003e" in html
    # Rendering paths escape dynamic field values before building HTML.
    assert "_esc(rec.reason" in html
    assert "_esc(p.parent_id" in html
    assert "_esc(o.peak_id" in html
