"""Activity-uncertainty propagation for StrlSchV ratios and the Summenformel."""

import json

import numpy as np
import pytest

from irrad_spectroscopy.strlschv import check_strlschv, strlschv_sum_error
from irrad_spectroscopy.summary import generate_summary


def test_ratio_error_scales_with_relative_activity_uncertainty():
    results, total = check_strlschv(
        {"60_Co": {"activity": 10.0, "activity_err": 2.0}}, 100.0
    )
    row = results["60_Co"]
    assert row["ratio_Bq_g"] == pytest.approx(total)
    assert row["ratio_Bq_g_err"] == pytest.approx(row["ratio_Bq_g"] * 0.2)
    assert strlschv_sum_error(results) == pytest.approx(row["ratio_Bq_g_err"])


def test_sum_error_is_quadrature_and_unknown_when_required_error_missing():
    results, total = check_strlschv(
        {
            "60_Co": {"activity": 10.0, "activity_err": 2.0},
            "137_Cs": {"activity": 20.0, "activity_err": 4.0},
        },
        100.0,
    )
    errors = [results["60_Co"]["ratio_Bq_g_err"], results["137_Cs"]["ratio_Bq_g_err"]]
    assert total == pytest.approx(3.0)
    assert strlschv_sum_error(results) == pytest.approx(np.hypot(*errors))

    del results["60_Co"]["ratio_Bq_g_err"]
    assert strlschv_sum_error(results) is None
    results, _ = check_strlschv(
        {"Unlisted_999": {"activity": 10.0, "activity_err": 2.0}}, 100.0
    )
    assert strlschv_sum_error(results) is None
    assert strlschv_sum_error({}) is None


def test_summary_reports_sum_uncertainty(tmp_path):
    directory = tmp_path / "HZ-1" / "output"
    directory.mkdir(parents=True)
    summary = {
        "title": "HZ-1 Analysis Report",
        "folder": "HZ-1",
        "isotopes": [{"isotope": "60_Co", "activity": 10.0, "activity_err": 2.0}],
        "mass_g": 100.0,
        "distance_cm": 30.0,
        "total_dose": 0.1,
        "strl": [
            {
                "isotope": "60_Co",
                "ratio": 0.375,
                "ratio_err": 0.075,
                "status": "OK",
            }
        ],
        "strl_sum": 0.375,
        "strl_sum_err": 0.075,
        "strl_pass": True,
        "regulatory_backend": "strlschv_de",
    }
    html = (
        "<html><body><script>\nconst PEAKS = [];\n"
        f"const REPORT = {json.dumps(summary)};\n"
        "</script></body></html>"
    )
    (directory / "HZ-1_peak_review.html").write_text(html, encoding="utf-8")
    out, entries = generate_summary(tmp_path)
    assert entries[0]["strl_sum_err"] == pytest.approx(0.075)
    assert "0.375 ± 0.075" in out.read_text(encoding="utf-8")
