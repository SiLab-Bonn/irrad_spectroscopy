"""Warnings when background or calibration measurements are more than 30 days old."""

import datetime
import json

import numpy as np

from irrad_spectroscopy.analyse import analyse_measurement
from irrad_spectroscopy.config import load_config, reset_config
from irrad_spectroscopy.spec_utils import get_calibration_date
from irrad_spectroscopy.summary import generate_summary
from tests.test_compton_pipeline import _write_gcal, _write_spe


def test_calibration_date_parsing(tmp_path):
    assert get_calibration_date(tmp_path / "Calib-260101-D1" / "cal.gcal") == datetime.datetime(2026, 1, 1)
    assert get_calibration_date(tmp_path / "no-date" / "cal.gcal") is None
    assert get_calibration_date(None) is None


def test_stale_background_and_calibration_warnings(tmp_path):
    folder = tmp_path / "measurement"
    folder.mkdir()
    x = np.arange(1200) * 0.5
    signal = np.rint(20 + 300 * np.exp(-0.5 * ((x - 320.0) / 0.65) ** 2)).astype(int)
    _write_spe(folder / "sample_D1.Spe", signal)
    background = tmp_path / "background.Spe"
    _write_spe(background, np.full_like(signal, 20), date="01/01/2026 12:00:00")
    cal_dir = tmp_path / "Calib-260101-D1"
    cal_dir.mkdir()
    gcal = cal_dir / "cal.gcal"
    _write_gcal(gcal)
    load_config()
    try:
        result = analyse_measurement(
            folder, calibration_path=gcal, background_path=background,
            auto_background=False, output_dir=tmp_path / "output",
            isotope_labels=["51_Cr"], detector="D1",
        )
    finally:
        reset_config()
    assert result["background_delta_days"] == -165.0
    assert result["calibration_delta_days"] == -165.5
    warnings = {w["source"]: w for w in result["reference_warnings"]}
    assert set(warnings) == {"background", "calibration"}
    assert "165.0 days before" in warnings["background"]["message"]
    assert "more than 30 days" in warnings["calibration"]["message"]
    html = result["report_file"].read_text(encoding="utf-8")
    report = json.loads(next(line[len("const REPORT = "):-1] for line in html.splitlines()
                             if line.startswith("const REPORT = ")))
    assert report["reference_warnings"] == result["reference_warnings"]
    assert "Reference date warning" in html
    summary_path, entries = generate_summary(tmp_path / "output")
    assert entries[0]["reference_warnings"] == result["reference_warnings"]
    assert "Stale background/calibration" in summary_path.read_text(encoding="utf-8")


def test_recent_references_do_not_warn(tmp_path):
    folder = tmp_path / "measurement"
    folder.mkdir()
    signal = np.full(1200, 20)
    _write_spe(folder / "sample_D1.Spe", signal)
    background = tmp_path / "background.Spe"
    _write_spe(background, signal, date="06/01/2026 12:00:00")
    cal_dir = tmp_path / "Calib-260530-D1"
    cal_dir.mkdir()
    gcal = cal_dir / "cal.gcal"
    _write_gcal(gcal)
    load_config()
    try:
        result = analyse_measurement(
            folder, calibration_path=gcal, background_path=background,
            auto_background=False, output_dir=tmp_path / "output", detector="D1",
        )
    finally:
        reset_config()
    assert result["reference_warnings"] == []
