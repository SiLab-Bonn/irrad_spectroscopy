"""End-to-end tests for the diagnostic semi-empirical detector response."""

import json
import re

from irrad_spectroscopy.analyse import analyse_measurement
from irrad_spectroscopy.config import load_config, reset_config
from tests.test_compton_pipeline import (  # noqa: F401
    PARITY_KEYS,
    _canonical,
    synthetic_measurement_fixture,
)


def _run(folder, gcal, output_dir, overrides=None):
    load_config(None, overrides=overrides)
    try:
        return analyse_measurement(
            folder,
            calibration_path=gcal,
            output_dir=output_dir,
            auto_background=False,
            isotope_labels=["105_Ag"],
        )
    finally:
        reset_config()


def _report_data(path):
    html = path.read_text(encoding="utf-8")
    match = re.search(r"^const REPORT = (.*);$", html, re.MULTILINE)
    assert match, "report JSON payload missing"
    return json.loads(match.group(1))


def test_force_vs_off_preserves_analysis_and_reports_diagnostics(synthetic_measurement, tmp_path):
    folder, gcal = synthetic_measurement
    off = _run(folder, gcal, tmp_path / "off", {"compton": {"mode": "off", "shadow_fit": True}})
    force = _run(
        folder, gcal, tmp_path / "force", {"compton": {"mode": "force", "shadow_fit": True}}
    )

    assert off["detector_response"] is None
    assert _report_data(off["report_file"])["detector_response"] is None

    resp = force["detector_response"]
    assert resp is not None and resp["mode"] == "force"
    assert resp["status"] == "fitted", resp.get("reason")
    assert resp["screening"] and all(p["selected"] for p in resp["screening"])
    components = set(resp["plot"]["components"])
    assert {"105_Ag_0 single", "105_Ag_0 backscatter", "105_Ag_0 multiple"} <= components
    assert {"Residual background", "Narrow peaks"} <= components

    reported = _report_data(force["report_file"])["detector_response"]
    assert reported == resp
    assert reported["mode"] == "force" and reported["screening"][0]["selected"] is True
    assert reported["plot"]["components"].keys() == components

    for key in PARITY_KEYS:
        assert _canonical(off[key]) == _canonical(force[key]), key


def test_default_auto_does_not_trigger_on_flat_continuum(synthetic_measurement, tmp_path):
    folder, gcal = synthetic_measurement
    result = _run(folder, gcal, tmp_path / "auto")
    resp = result["detector_response"]
    assert resp["mode"] == "auto"
    assert resp["status"] == "not_triggered"
    assert resp["screening"]
    assert all(p["selected"] is False for p in resp["screening"])
    assert all(p["indicators"] == ["continuum"] for p in resp["screening"])
    assert "plot" not in resp
    assert _report_data(result["report_file"])["detector_response"]["status"] == "not_triggered"


def test_shadow_disabled_skips_response_and_report_section(synthetic_measurement, tmp_path):
    folder, gcal = synthetic_measurement
    result = _run(
        folder, gcal, tmp_path / "disabled", {"compton": {"mode": "force", "shadow_fit": False}}
    )
    assert result["detector_response"] is None
    assert _report_data(result["report_file"])["detector_response"] is None
