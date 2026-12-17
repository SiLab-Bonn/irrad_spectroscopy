"""Tests for CLI measurement-folder discovery."""
from irrad_spectroscopy.cli import discover_measurement_folders


def test_discover_single_measurement_folder(tmp_path):
    (tmp_path / "sample.spe").write_text("dummy")
    assert discover_measurement_folders(tmp_path) == [tmp_path]


def test_discover_recursive_skips_background_and_calibration(tmp_path):
    for rel in [
        "2026/HZ-1/sample.Spe",
        "2026/HZ-2/sub/sample.Spe",
        "2026/HZ-2/output/old.Spe",
        "2026/Untergrund/D1/background.Spe",
        "2026/Calibration/D1/calib.Spe",
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("dummy")
    found = {p.relative_to(tmp_path).as_posix() for p in discover_measurement_folders(tmp_path)}
    assert found == {"2026/HZ-1", "2026/HZ-2/sub"}
