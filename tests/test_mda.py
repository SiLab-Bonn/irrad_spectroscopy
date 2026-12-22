"""Currie MDA calculation from local background counts."""
import numpy as np
import pytest

from irrad_spectroscopy.physics import calculate_activity_and_dose, combine_mda_bq, currie_mda_counts
from irrad_spectroscopy.spec_utils import get_isotope_info


def _peak():
    return {
        "51_Cr_0": {
            "peak_fit": {
                "popt": (320.0, 0.65, 100.0),
                "perr": (0.02, 0.01, 2.0),
                "int_lims": (315.0, 325.0),
                "chi2_red": 1.0,
            },
            "background": {"popt": [0.0, 50.0]},
        }
    }


def test_currie_mda_counts_formula():
    assert currie_mda_counts(0) == pytest.approx(2.71)
    assert currie_mda_counts(100) == pytest.approx(2.71 + 4.65 * 10.0)


def test_calculate_activity_uses_scaled_background_counts_for_mda():
    energies = np.arange(300.0, 340.0, 1.0)
    background = np.full_like(energies, 10.0)
    rates, _, _, _ = calculate_activity_and_dose(
        _peak(),
        lambda e: 0.01,
        100.0,
        30.0,
        counts=np.zeros_like(energies),
        energies=energies,
        background_counts=background,
    )
    act = rates["51_Cr_0"]
    # int_lims 315..325 inclusive -> 11 channels * 10 counts = 110
    assert act["background_counts"] == pytest.approx(110.0)
    assert act["mda_counts"] == pytest.approx(2.71 + 4.65 * np.sqrt(110.0))
    prob = get_isotope_info(iso_filter="51_Cr", info="probability")["51_Cr_0"]
    assert act["mda_bq"] == pytest.approx(act["mda_counts"] / (0.01 * prob * 100.0))


def test_calculate_activity_mda_falls_back_to_fitted_background_area():
    energies = np.arange(300.0, 340.0, 1.0)
    rates, _, _, _ = calculate_activity_and_dose(
        _peak(),
        lambda e: 0.01,
        100.0,
        30.0,
        counts=np.zeros_like(energies),
        energies=energies,
    )
    act = rates["51_Cr_0"]
    # linear background 50 counts/keV over 10 keV = 500 counts
    assert act["background_counts"] == pytest.approx(500.0)
    assert act["mda_counts"] == pytest.approx(2.71 + 4.65 * np.sqrt(500.0))


def test_mda_appears_in_peak_report_html(tmp_path):
    from irrad_spectroscopy.report import generate_peak_report

    energies = np.arange(300.0, 340.0, 1.0)
    activities = {
        "51_Cr_0": {
            "energy": 320.0,
            "net_area": 100.0,
            "counting_net": 100.0,
            "significance": 10.0,
            "probability": 0.0991,
            "activity": 10.0,
            "activity_err": 0.5,
            "mda_bq": 2.5,
            "mda_counts": 24.0,
            "bkg_area": 50.0,
            "chi2_red": 1.0,
            "quality": {"pass": True},
        }
    }
    out = tmp_path / "report.html"
    generate_peak_report(
        _peak(),
        activities,
        {"51_Cr_0": 0.01},
        energies,
        np.zeros_like(energies),
        out,
        summary={
            "isotopes": [
                {
                    "isotope": "51_Cr",
                    "n_lines": 1,
                    "n_expected_lines": 3,
                    "activity": 1.0,
                    "activity_err": 0.2,
                    "mda_bq": 2.5,
                    "below_mda": True,
                    "dose": 0.0,
                    "dose_err": None,
                    "half_life": None,
                    "lines": ["51_Cr_0"],
                }
            ],
            "strl": [
                {
                    "isotope": "51_Cr",
                    "activity": 1.0,
                    "activity_err": 0.2,
                    "mda_bq": 2.5,
                    "mda_bq_g": 0.025,
                    "below_mda": True,
                    "bq_g": 0.01,
                    "bq_g_limit": 0.1,
                    "ratio": 0.1,
                    "ratio_err": 0.02,
                    "status": "OK",
                    "lines": ["51_Cr_0"],
                }
            ],
            "strl_sum": 0.1,
            "strl_pass": True,
            "strl_unlisted": False,
            "regulatory_backend": "strlschv_de",
        },
    )
    html = out.read_text(encoding="utf-8")
    assert '"mda_bq":2.5' in html
    assert '"below_mda":true' in html
    assert "MDA (Bq)" in html
    assert "MDA (95%)" in html
    assert "report-below-mda" in html
    assert "Greyed-out rows are below the MDA" in html
    assert "MDA/g (Bq/g)" in html
    assert '"mda_bq_g":0.025' in html
    assert "Peaks above MDA" in html
    assert "#00bcd4" in html
    assert "function _aboveMdaTrace" in html
    assert "Lines (used / expected)" in html
    assert '"n_expected_lines":3' in html


def test_combine_mda_inverse_quadrature():
    assert combine_mda_bq([]) is None
    assert combine_mda_bq([4.164]) == pytest.approx(4.164)
    assert combine_mda_bq([4.164, 9.162]) == pytest.approx(
        1.0 / np.sqrt(1.0 / 4.164**2 + 1.0 / 9.162**2)
    )
    assert combine_mda_bq([4.0, None, float("inf"), 0.0]) == pytest.approx(4.0)
