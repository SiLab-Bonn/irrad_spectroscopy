"""Tests for irrad_spectroscopy.spec_utils module."""
import pytest
import numpy as np
from pathlib import Path
from datetime import datetime
import tempfile
import os

# Add package to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from irrad_spectroscopy.spec_utils import (
    detect_detector,
    get_measurement_date,
    find_best_calibration,
    rough_calibration_from_peaks,
    find_spe_files,
    read_spe,
)


class TestDetectDetector:
    """Tests for detect_detector function."""

    def test_detect_d1(self, tmp_path):
        """Test detection of D1 detector."""
        spe_file = tmp_path / "SID-0072a_D1-30cm.Spe"
        spe_file.write_text("$DATA:\n0 100\n")
        assert detect_detector(spe_file) == "D1"

    def test_detect_d5(self, tmp_path):
        """Test detection of D5 detector."""
        spe_file = tmp_path / " measurement_D5_20cm.Spe"
        spe_file.write_text("$DATA:\n0 100\n")
        assert detect_detector(spe_file) == "D5"

    def test_detect_d1_with_hyphen(self, tmp_path):
        """Test detection of D1 with hyphen."""
        spe_file = tmp_path / "SID-0069-D1-30cm.Spe"
        spe_file.write_text("$DATA:\n0 100\n")
        assert detect_detector(spe_file) == "D1"

    def test_no_detector(self, tmp_path):
        """Test when no detector is found."""
        spe_file = tmp_path / "measurement.Spe"
        spe_file.write_text("$DATA:\n0 100\n")
        assert detect_detector(spe_file) is None


class TestGetMeasurementDate:
    """Tests for get_measurement_date function."""

    def test_valid_date(self, tmp_path):
        """Test extraction of valid date."""
        spe_file = tmp_path / "test.Spe"
        spe_file.write_text("$DATE_MEA:\n06/15/2026 15:46:26\n$DATA:\n0 100\n")
        result = get_measurement_date(spe_file)
        assert result == datetime(2026, 6, 15, 15, 46, 26)

    def test_invalid_date_format(self, tmp_path):
        """Test with invalid date format."""
        spe_file = tmp_path / "test.Spe"
        spe_file.write_text("$DATE_MEA:\n2026-06-15\n$DATA:\n0 100\n")
        result = get_measurement_date(spe_file)
        assert result is None

    def test_no_date_section(self, tmp_path):
        """Test when no date section exists."""
        spe_file = tmp_path / "test.Spe"
        spe_file.write_text("$DATA:\n0 100\n")
        result = get_measurement_date(spe_file)
        assert result is None


class TestFindBestCalibration:
    """Tests for find_best_calibration function."""

    def test_finds_calibration(self, tmp_path):
        """Test that calibration is found."""
        # Create calibration structure
        calib_dir = tmp_path / "Caliibrations" / "D1"
        cal_dir = calib_dir / "Calib-260318-D1"
        cal_dir.mkdir(parents=True)
        (cal_dir / "cal.gcal").write_text("<root><ENERGY><COEFFICIENTS>0 0.1 0</COEFFICIENTS></ENERGY></root>")
        (cal_dir / "cal.geff").write_text("<root><POINT>100 0.01</POINT></root>")

        meas_date = datetime(2026, 6, 15)
        gcal, geff = find_best_calibration(tmp_path / "Caliibrations", "D1", meas_date)

        assert gcal is not None
        assert geff is not None
        assert gcal.name == "cal.gcal"

    def test_no_calibration_found(self, tmp_path):
        """Test when no calibration is found."""
        calib_dir = tmp_path / "Caliibrations" / "D1"
        calib_dir.mkdir(parents=True)

        meas_date = datetime(2026, 6, 15)
        gcal, geff = find_best_calibration(tmp_path / "Caliibrations", "D1", meas_date)

        assert gcal is None
        assert geff is None

    def test_no_detector_dir(self, tmp_path):
        """Test when detector directory doesn't exist."""
        calib_dir = tmp_path / "Caliibrations"
        calib_dir.mkdir(parents=True)

        meas_date = datetime(2026, 6, 15)
        gcal, geff = find_best_calibration(calib_dir, "D1", meas_date)

        assert gcal is None
        assert geff is None


class TestRoughCalibrationFromPeaks:
    """Tests for rough_calibration_from_peaks function."""

    def test_calibration_with_peaks(self):
        """Test calibration when peaks are present."""
        # Create a spectrum with peaks at expected positions
        n_channels = 16384
        counts = np.zeros(n_channels, dtype=int)

        # Add annihilation peak at channel 2790 (511 keV)
        counts[2785:2795] = 100

        # Add K-40 peak at channel 7976 (1461 keV)
        counts[7970:7980] = 50

        result = rough_calibration_from_peaks(counts)

        assert result is not None
        energy_cal, coeffs, ch1, ch2 = result

        # Check calibration coefficients
        assert coeffs[2] == 0.0  # Linear only
        assert abs(energy_cal(ch1) - 511.062) < 1.0  # Within 1 keV
        assert abs(energy_cal(ch2) - 1460.8) < 1.0

    def test_calibration_no_peaks(self):
        """Test calibration when peaks are not found."""
        # Create empty spectrum
        counts = np.zeros(16384, dtype=int)

        result = rough_calibration_from_peaks(counts)

        assert result is None

    def test_calibration_weak_peaks(self):
        """Test calibration with weak peaks."""
        # Create spectrum with weak peaks
        n_channels = 16384
        counts = np.zeros(n_channels, dtype=int)

        # Add weak peaks (below threshold)
        counts[2790] = 5
        counts[7976] = 3

        result = rough_calibration_from_peaks(counts)

        # Should return None because peaks are too weak
        assert result is None


class TestFindSpeFiles:
    """Tests for find_spe_files function."""

    def test_finds_signal_and_background(self, tmp_path):
        """Test finding signal and background files."""
        # Create signal file
        signal = tmp_path / "SID-0072a_D1-30cm.Spe"
        signal.write_text("$DATA:\n0 100\n")

        # Create background file
        bg = tmp_path / "Untergrund-2026-06-10_D1.Spe"
        bg.write_text("$DATA:\n0 100\n")

        signal_path, bg_path = find_spe_files(tmp_path)

        assert signal_path == signal
        assert bg_path == bg

    def test_finds_only_signal(self, tmp_path):
        """Test when only signal file exists."""
        signal = tmp_path / "measurement.Spe"
        signal.write_text("$DATA:\n0 100\n")

        signal_path, bg_path = find_spe_files(tmp_path)

        assert signal_path == signal
        assert bg_path is None

    def test_no_spe_files(self, tmp_path):
        """Test when no .Spe files exist."""
        with pytest.raises(FileNotFoundError):
            find_spe_files(tmp_path)

    def test_prefers_larger_signal(self, tmp_path):
        """Test that larger file is preferred as signal."""
        # Create small signal file
        small = tmp_path / "small.Spe"
        small.write_text("$DATA:\n0 10\n")

        # Create larger file
        large = tmp_path / "large.Spe"
        large.write_text("$DATA:\n0 100\n" + "1\n" * 1000)

        signal_path, _ = find_spe_files(tmp_path)

        assert signal_path == large


class TestReadSpe:
    """Tests for read_spe function."""

    def test_read_valid_spe(self, tmp_path):
        """Test reading a valid .Spe file."""
        spe_file = tmp_path / "test.Spe"
        spe_file.write_text("""$MEAS_TIM:
1000.0 1100.0
$DATA:
0 9
10
20
30
40
50
60
70
80
90
100
""")

        channels, counts, live_time, real_time = read_spe(spe_file)

        assert len(channels) == 10
        assert len(counts) == 10
        assert live_time == 1000.0
        assert real_time == 1100.0
        assert counts[0] == 10
        assert counts[9] == 100

    def test_read_spe_no_timing(self, tmp_path):
        """Test reading .Spe file without timing."""
        spe_file = tmp_path / "test.Spe"
        spe_file.write_text("""$DATA:
0 4
10
20
30
40
""")

        channels, counts, live_time, real_time = read_spe(spe_file)

        assert live_time is None
        assert real_time is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestFolderMetadata:
    """Tests for metadata.yaml reading/creation from GammaVision gxml."""

    GXML = """<?xml version="1.0" encoding="utf-8"?>
<BGAMMA>
  <MEASUREMENT><START>2025-11-05T14:02:29</START><STOP>2025-11-06T14:43:30</STOP></MEASUREMENT>
  <EXPSETUP><SAM2DET>2.000000E+001</SAM2DET></EXPSETUP>
  <SAMPLE>1 1.000000E+000 3.000000E+001</SAMPLE>
  <SAMPLE>
    <ID>152Eu</ID>
    <DATE>2025-11-07T00:00:00</DATE>
    <DENSITY>4.500000E+000 0.000000E+000</DENSITY>
    <VOLUME UNIT="0">1.000000E+002 0.000000E+000</VOLUME>
    <MASS UNIT="1">4.500000E+002 0.000000E+000</MASS>
    <MATERIAL NAME="unknown"><COMPOSITION>unknown 100%</COMPOSITION></MATERIAL>
  </SAMPLE>
</BGAMMA>
"""

    def _make(self, tmp_path, gxml_text=None):
        spe = tmp_path / "HZ-1_D1_20cm.Spe"
        spe.write_text("$DATE_MEA:\n11/05/2025 14:02:29\n$DATA:\n0 100\n")
        if gxml_text is not None:
            (tmp_path / "HZ-1_D1_20cm.gxml").write_text(gxml_text)
        return spe

    def test_creates_metadata_yaml_from_gxml(self, tmp_path):
        import yaml
        from irrad_spectroscopy.spec_utils import read_sample_mass

        spe = self._make(tmp_path, self.GXML)
        mass, source = read_sample_mass(spe)
        assert mass == 450.0
        assert "metadata.yaml (created from HZ-1_D1_20cm.gxml)" == source
        meta_path = tmp_path / "metadata.yaml"
        assert meta_path.exists()
        data = yaml.safe_load(meta_path.read_text())
        assert data["mass_g"] == 450.0
        assert data["distance_cm"] == 20.0
        assert data["sample_id"] == "152Eu"
        assert data["material"] == "unknown"
        assert data["volume_cm3"] == 100.0
        assert data["density_g_cm3"] == 4.5
        # Values already present in the .Spe file are not duplicated
        text = meta_path.read_text()
        assert "START" not in text and "measurement_date" not in text

    def test_metadata_yaml_takes_precedence(self, tmp_path):
        import yaml
        from irrad_spectroscopy.spec_utils import read_sample_mass, read_sample_distance

        spe = self._make(tmp_path, self.GXML)
        (tmp_path / "metadata.yaml").write_text(
            yaml.safe_dump({"mass_g": 123.0, "distance_cm": 7.5})
        )
        mass, source = read_sample_mass(spe)
        assert mass == 123.0
        assert source == "metadata.yaml"
        dist, dsource = read_sample_distance(spe)
        assert dist == 7.5
        assert dsource == "metadata.yaml"

    def test_distance_read_from_gxml_when_yaml_missing(self, tmp_path):
        from irrad_spectroscopy.spec_utils import read_sample_distance

        spe = self._make(tmp_path, self.GXML)
        dist, source = read_sample_distance(spe)
        assert dist == 20.0
        assert "metadata.yaml (created from HZ-1_D1_20cm.gxml)" == source

    def test_metadata_calibration_background_references(self, tmp_path):
        import yaml
        from irrad_spectroscopy.spec_utils import read_metadata_reference_paths

        spe = self._make(tmp_path)
        cal_dir = tmp_path / "cal"
        cal_dir.mkdir()
        gcal = cal_dir / "x.gcal"
        geff = cal_dir / "x.geff"
        bg = tmp_path / "bg.Spe"
        for path in (gcal, geff, bg):
            path.touch()
        (tmp_path / "metadata.yaml").write_text(yaml.safe_dump({
            "calibration_file": "cal/x.gcal",
            "efficiency_file": "cal/x.geff",
            "background_file": "bg.Spe",
        }))
        calibration, efficiency, background, defined = read_metadata_reference_paths(spe)
        assert calibration == gcal.resolve()
        assert efficiency == geff.resolve()
        assert background == bg.resolve()
        assert defined is True

        (tmp_path / "metadata.yaml").write_text(yaml.safe_dump({"background_file": None}))
        _, _, background, defined = read_metadata_reference_paths(spe)
        assert background is None and defined is True

    def test_multi_spectra_metadata_mapping(self, tmp_path):
        import yaml
        from irrad_spectroscopy.spec_utils import read_sample_mass, read_sample_distance

        for stem, mass, dist in [("A_D1_20cm", 10.0, 20.0), ("B_D1_30cm", 25.0, 30.0)]:
            spe = tmp_path / f"{stem}.Spe"
            spe.write_text("$DATA:\n0 100\n")
            gxml = self.GXML.replace("4.500000E+002", f"{mass:.6E}").replace(
                "2.000000E+001", f"{dist:.6E}"
            )
            (tmp_path / f"{stem}.gxml").write_text(gxml)
        mass_a, _ = read_sample_mass(tmp_path / "A_D1_20cm.Spe")
        mass_b, _ = read_sample_mass(tmp_path / "B_D1_30cm.Spe")
        assert (mass_a, mass_b) == (10.0, 25.0)
        dist_a, _ = read_sample_distance(tmp_path / "A_D1_20cm.Spe")
        dist_b, _ = read_sample_distance(tmp_path / "B_D1_30cm.Spe")
        assert (dist_a, dist_b) == (20.0, 30.0)
        data = yaml.safe_load((tmp_path / "metadata.yaml").read_text())
        assert set(data["spectra"]) == {"A_D1_20cm", "B_D1_30cm"}


class TestBackgroundAndSignalSelection:
    """Regression tests for background/signal file selection."""

    def test_calibration_file_not_selected_as_signal(self, tmp_path):
        calib = tmp_path / "Calib-260508-Eu152P_D1-30cm.Spe"
        calib.write_text("$MEAS_TIM:\n1200.0 1300.0\n$DATA:\n0 100\n" + "1\n" * 200)
        sample = tmp_path / "HC-260512-01-MG-S_D1_25cm.Spe"
        sample.write_text("$MEAS_TIM:\n84921.0 85000.0\n$DATA:\n0 100\n")
        signal, background = find_spe_files(tmp_path)
        assert signal == sample
        assert background is None

    def test_prefers_earlier_background(self, tmp_path):
        from irrad_spectroscopy.spec_utils import find_background_near

        meas = tmp_path / "meas"
        meas.mkdir()
        signal = meas / "sample_D5.Spe"
        signal.write_text(
            "$DATE_MEA:\n01/10/2099 12:00:00\n$MEAS_TIM:\n100.0 100.0\n$DATA:\n0 100\n"
        )
        bg_dir = tmp_path / "Untergrund" / "D5"
        bg_dir.mkdir(parents=True)
        earlier = bg_dir / "Untergrund-2099-01-05_D5.Spe"
        earlier.write_text(
            "$DATE_MEA:\n01/05/2099 12:00:00\n$MEAS_TIM:\n100.0 100.0\n$DATA:\n0 100\n"
        )
        later = bg_dir / "Untergrund-2099-01-11_D5.Spe"
        later.write_text(
            "$DATE_MEA:\n01/11/2099 12:00:00\n$MEAS_TIM:\n100.0 100.0\n$DATA:\n0 100\n"
        )
        bg, delta, info = find_background_near(signal)
        assert bg == earlier
        assert delta < 0
        assert "from Untergrund/D5" in info


class TestDetectorHeaderAuthority:
    """Header serial wins over a misleading filename detector tag."""

    def test_header_serial_overrides_filename_tag(self, tmp_path):
        from irrad_spectroscopy.config import load_config, reset_config

        spe_file = tmp_path / "sample-D1-20cm.Spe"
        spe_file.write_text(
            "$SPEC_REM:\n"
            "DET# 6\n"
            "DETDESC# LAPTOP Model 928 SN 18066048\n"
            "$DATA:\n0 10\n"
        )
        load_config("hiskp")
        try:
            assert detect_detector(spe_file) == "D5"
            from irrad_spectroscopy.spec_utils import detector_mismatch

            msg = detector_mismatch(spe_file)
            assert "filename says D1" in msg
            assert "identifies D5" in msg
        finally:
            reset_config()

    def test_background_autodiscovery_uses_header_detector(self, tmp_path):
        from irrad_spectroscopy.config import load_config, reset_config
        from irrad_spectroscopy.spec_utils import find_background_near

        meas = tmp_path / "meas"
        meas.mkdir()
        signal = meas / "HZ-260205-D1-20cm.Spe"
        signal.write_text(
            "$SPEC_REM:\nDET# 6\n"
            "DETDESC# LAPTOP Model 928 SN 18066048\n"
            "$DATE_MEA:\n02/05/2026 17:15:25\n"
            "$MEAS_TIM:\n100.0 100.0\n$DATA:\n0 10\n"
        )
        d1 = tmp_path / "Untergrund" / "D1"
        d5 = tmp_path / "Untergrund" / "D5"
        d1.mkdir(parents=True)
        d5.mkdir(parents=True)
        (d1 / "bg_D1.Spe").write_text(
            "$SPEC_REM:\nDET# 5\n"
            "DETDESC# DESKTOP Model 928 SN 18066047\n"
            "$DATE_MEA:\n01/30/2026 16:05:21\n"
            "$MEAS_TIM:\n100.0 100.0\n$DATA:\n0 10\n"
        )
        (d5 / "bg_D5.Spe").write_text(
            "$SPEC_REM:\nDET# 6\n"
            "DETDESC# LAPTOP Model 928 SN 18066048\n"
            "$DATE_MEA:\n01/16/2026 16:10:35\n"
            "$MEAS_TIM:\n100.0 100.0\n$DATA:\n0 10\n"
        )
        load_config("hiskp")
        try:
            bg, delta, info = find_background_near(signal)
            assert bg.name == "bg_D5.Spe"
            assert "Untergrund/D5" in info
        finally:
            reset_config()
