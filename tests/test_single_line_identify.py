"""Tests for single-line identification, closest-line fitting and config defaults."""
import sys
from pathlib import Path

import numpy as np
import pytest

# Add package to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from irrad_spectroscopy.analyse import (
    identify_unassigned_peaks,
    fit_peaks,
)
from irrad_spectroscopy.config import DEFAULT_CONFIG


def _gaussian_spectrum(peak_energy, height=1000.0, sigma=0.6):
    """Return (energies, counts) for a flat zero background with one Gaussian."""
    energies = np.linspace(0, 3000, 3000)
    counts = height * np.exp(-0.5 * ((energies - peak_energy) / sigma) ** 2)
    return energies, counts


def _unassigned(energy, significance=100.0):
    return {
        "energy": energy,
        "net_area": 1000.0,
        "net_area_err": 10.0,
        "significance": significance,
    }


class TestIdentifyUnassignedSingleLine:
    """Tests for single-line handling in identify_unassigned_peaks."""

    def test_cr51_320_is_flagged_single_line(self):
        energies, counts = _gaussian_spectrum(320.20)
        bg_scaled = np.zeros_like(counts)
        unassigned = [_unassigned(320.20)]

        result = identify_unassigned_peaks(
            unassigned, energies, counts, bg_scaled, {}, max_candidates=10
        )

        assert len(result) == 1
        candidates = result[0]["candidates"]
        cr = [c for c in candidates if c["isotope"] == "51_Cr"]
        assert len(cr) == 1
        cand = cr[0]
        assert abs(cand["line_energy"] - 320.082) < 0.01
        assert cand["n_expected"] == 0
        assert cand["confidence"] == "single_line"
        assert cand["probability"] == pytest.approx(0.0991, abs=5e-4)

    def test_ag105_280_is_not_single_line(self):
        energies, counts = _gaussian_spectrum(280.50)
        bg_scaled = np.zeros_like(counts)
        unassigned = [_unassigned(280.50)]

        # Should not crash for a line belonging to a multi-line nuclide.
        result = identify_unassigned_peaks(
            unassigned, energies, counts, bg_scaled, {}, max_candidates=10
        )

        assert len(result) == 1
        candidates = result[0]["candidates"]
        ag = [c for c in candidates if c["isotope"] == "105_Ag"]
        assert len(ag) == 1
        assert ag[0]["confidence"] in ("tentative", "likely", "strong")
        assert ag[0]["confidence"] != "single_line"


class TestFitPeaksClosestLine:
    """Tests for closest-line-wins association in fit_peaks."""

    def test_closest_line_wins(self):
        energies, net_counts = _gaussian_spectrum(320.20)
        expected_peaks = {"51_Cr_0": 320.0824, "105_Ag_5": 319.231}

        found_peaks = fit_peaks(
            energies,
            net_counts,
            expected_peaks,
            cal_coeffs=[0, 1, 0],
            energy_cal=lambda x: x,
            bkg_vals=np.zeros_like(net_counts),
            sigma_keV=0.5,
        )

        assert "51_Cr_0" in found_peaks
        assert "105_Ag_5" not in found_peaks
        # The single physical peak must not be duplicated onto another line.
        assert len(found_peaks) == 1

    def test_line_3kev_away_is_not_fitted(self):
        energies, net_counts = _gaussian_spectrum(320.20)
        expected_peaks = {"far": 323.2}

        found_peaks = fit_peaks(
            energies,
            net_counts,
            expected_peaks,
            cal_coeffs=[0, 1, 0],
            energy_cal=lambda x: x,
            bkg_vals=np.zeros_like(net_counts),
            sigma_keV=0.5,
        )

        assert "far" not in found_peaks
        assert found_peaks == {}


class TestDefaultConfigSingleLine:
    """Tests for the new default configuration values."""

    def test_single_line_significance_default(self):
        assert DEFAULT_CONFIG["auto_identify"]["single_line_min_significance"] == 10.0

    def test_line_match_tolerance_default(self):
        assert DEFAULT_CONFIG["fitting"]["line_match_tolerance_keV"] == 2.0

    def test_line_consistency_factor_default(self):
        assert DEFAULT_CONFIG["hypothesis"]["line_consistency_factor"] == 100.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
