# Irrad Spectroscopy

[![Build Status](https://github.com/SiLab-Bonn/irrad_spectroscopy/actions/workflows/main.yml/badge.svg?branch=development)](https://github.com/SiLab-Bonn/irrad_spectroscopy/actions)

## Introduction

`irrad_spectroscopy` is a Python package for gamma and X-ray spectroscopy, including:

- Isotope identification
- Activity determination (Bq)
- Spectral dose calculations (µSv/h)
- StrlSchV Anlage 4 Freigabeberechnung
- Interactive HTML peak review reports

Originally developed for spectroscopic analysis of proton-irradiated semiconductor devices, it can analyze various samples from radioactive sources to activated machine parts.

## Installation

### Requirements

- Python 3.8+
- numpy
- scipy
- pyyaml
- matplotlib
- jupyter (for examples)
- pandas (for creating gamma library)
- pytest (for running tests)

### Install with venv

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[test,examples]"
```

> **Note (editable install from a parent folder):** If you run the CLI from a
> directory that contains the repository folder `irrad_spectroscopy/` (for
> example the `spectrum_check/` folder) and your `PYTHONPATH` contains the
> current directory, setuptools' default "lenient" editable finder can be
> shadowed by that folder. Use the compatibility editable mode instead:
>
> ```bash
> pip install -e ".[test,examples]" --config-settings editable_mode=compat
> ```

### Install with pip (from a wheel or source checkout)

```bash
pip install .
```

## Documentation

Detailed documentation is in the [`doc/`](doc/) folder:

- [Analysis workflow](doc/analysis-workflow.md)
- [Peak finding and isotope hypothesis fitting](doc/peak-finding.md)
- [Spatial response calibration](doc/spatial-response-calibration.md)
- [Using the package outside HISKP/Bonn](doc/using-outside-hiskp.md)

## Quick Start

### Analysis Script

After installation, the command-line analysis tool is available as
`irrad-analyse-folder`:

```bash
# Analyze a measurement folder (auto-detects calibration and background)
irrad-analyse-folder /path/to/measurement/folder

# With specific options
irrad-analyse-folder /path/to/folder --distance 20 --mass 50

# Use rough calibration from annihilation and K-40 peaks
irrad-analyse-folder /path/to/folder --rough-calibration

# Analyse all measurement folders under a parent directory in parallel
irrad-analyse-folder /path/to/parent --jobs 4
# or use all CPU cores
irrad-analyse-folder /path/to/parent --jobs 0

# Override background file
irrad-analyse-folder /path/to/folder --background /path/to/background.Spe

# Sample mass and distance are read from metadata.yaml (created from the
# matching GammaVision .gxml if absent) when --mass/--distance are omitted
irrad-analyse-folder /path/to/folder --auto-identify

# Discover all measurement folders below a parent directory (recursively)
irrad-analyse-folder /path/to/measurements/2026 --auto-identify
```

If the given path does not contain `.Spe` files directly, the CLI recursively
discovers measurement subfolders while skipping background (`Untergrund`),
calibration, `output`, cache and virtualenv directories. If several folders are
found, each is analysed independently (`<folder>/output` by default).

### Measurement Summary

After analyses have been run, create an HTML overview of all measurement
reports in a folder (e.g. `Messungen/`):

```bash
irrad-summarize-folder /path/to/Messungen
# optional: -o summary.html --title "My measurements"
```

It scans recursively for `*_peak_review.html`, extracts the summary data and
writes `<folder>/summary.html` with isotope activities, total dose, StrlSchV
result, peak pass counts and relative links to each detailed report and log.

### Folder metadata

Each measurement folder can contain a `metadata.yaml` with sample/geometry
values such as `mass_g`, `distance_cm`, `sample_id`, `material`, `volume_cm3`
and `density_g_cm3`. Values in `metadata.yaml` take precedence over GammaVision
metadata. If the file does not exist, it is created automatically from the
matching `.gxml` when the folder is analysed. Folders containing several
spectra store per-spectrum entries under `spectra: {<spe_stem>: {...}}`.
Data already present in the `.Spe` file (dates, live times, spectrum) is not
duplicated.

The script automatically:
- Detects detector type (D1/D5) from filename or GammaVision header
- Finds signal and background files
- Selects best calibration by date
- Generates PDF plots and interactive HTML report
- Calculates activity, dose rate, and StrlSchV compliance

### Configuration

The CLI and Python API default to the bundled **HISKP/Bonn** preset, including
German StrlSchV checks. For other sites use `--config generic` or a custom
YAML file. Explicit YAML files overlay the neutral base, not the HISKP preset.
To customise HISKP, copy `irrad_spectroscopy/configs/hiskp.yaml` and pass it via
`--config`:

```bash
irrad-analyse-folder /path/to/folder --config my_config.yaml
```

Bundled presets can be selected by name:

- `--config hiskp` — HISKP/Bonn setup (D1/D5/D3 registry, German StrlSchV
  Anlage 4, D1 spatial response).
- `--config generic` — commented template for other institutes.

The complete HISKP reference is `irrad_spectroscopy/configs/hiskp.yaml`; the
generic template is `irrad_spectroscopy/configs/generic.yaml`. Common overrides:

```yaml
detectors:
  D1: {serial: "18066047", detnum: "5"}
  HPGe2: {serial: "12345678"}

paths:
  calibration_dirs: [Caliibrations, Calibration]
  background_dirs: [Untergrund, background]

calibration:
  anchors:
    - {name: K40, energy: 1460.83}
    - {name: Tl208, energy: 2614.53}
    - {name: Annih, energy: 511.0}

isotopes:
  search: [48_V, 22_Na, 82_Br, 122_Sb]

fitting:
  sigma_keV: 0.65
  sigma_bounds_keV: [0.3, 2.5]
  quality: {chi2_max: 5.0, ratio_min: 0.15, ratio_max: 5.0, significance_min: 2.0}

geometry:
  distance_cm: 30

regulatory:
  backend: none          # "strlschv_de" for German StrlSchV Anlage 4 or "none"

report:
  reference_warning_days: 30.0  # warn if calibration/background differs by more
  plotly_js: https://cdn.plot.ly/plotly-2.35.0.min.js
```

For fully offline reports, point `report.plotly_js` at a local Plotly JS file;
it will be embedded into the generated HTML. Use `--detector`, `--distance`
and `--mass` for per-run overrides.

### Compton review

Full analyses include Compton edge and backscatter predictions in the HTML
Peak Review. The default settings are:

```yaml
compton:
  mode: auto  # off | annotate | auto | force
  shadow_fit: true
```

`auto` fits a semi-empirical detector response when a strong parent and at
least two spectral indicators support it. Open **Report → Detector Response**
for trigger reasons, fitted components and residuals. Use `force` to bypass
screening thresholds, `annotate` for local checks only, or `"off"` to disable
review. Set `shadow_fit: false` to keep predictions without fitting.

HISKP enables continuum-aware estimation. Supported local edge fits can
refine line areas or exclude a broad continuum candidate. The semi-empirical
plot is diagnostic, not an absolute calibration. Full-spectrum isotope totals
require a validated, matching `.response.json` alongside the `.geff` or in
`compton.estimation.calibration_file`. Otherwise the analysis uses photopeak
activities and reports why. Check **Report → Activity estimation** or
`result["response_estimation"]`. Set `compton.estimation.enabled: false` to
retain the diagnostic fits only. See the [calibration and validation guide](doc/compton-handling-plan.md).

### Folder Structure

The script expects measurement folders with `.Spe` files:

```
measurement_folder/
├── measurement_D1-30cm.Spe    # Signal file
└── Untergrund_D1.Spe          # Background file (optional, auto-detected)
```

Background files are identified by keywords: `untergrund`, `bg`, `background`, `hintergrund`.

### Output

Results are saved in `<folder>/output/`:
- `*_raw.pdf` - Raw spectrum
- `*_net.pdf` - Background-subtracted spectrum
- `*_fitted.pdf` - Spectrum with peak fits
- `*_signal_vs_background.pdf` - Comparison plot
- `*_peak_review.html` - Interactive HTML report
- `analysis_log.txt` - Console output log

## Package Modules

### spec_utils

File I/O and calibration utilities:

```python
from irrad_spectroscopy.spec_utils import (
    read_spe, read_gcal, read_geff,
    detect_detector, get_measurement_date,
    find_best_calibration, rough_calibration_from_peaks,
    find_spe_files,
)

# Read a .Spe file
channels, counts, live_time, real_time = read_spe("measurement.Spe")

# Read energy calibration
energy_cal, coeffs = read_gcal("calibration.gcal")

# Read efficiency calibration
eff_func, energies, efficiencies = read_geff("efficiency.geff")

# Detect detector from filename
detector = detect_detector("measurement_D1-30cm.Spe")  # Returns "D1"

# Get measurement date
date = get_measurement_date("measurement.Spe")

# Auto-find best calibration
gcal, geff = find_best_calibration("Caliibrations/", "D1", measurement_date)

# Rough calibration from annihilation and K-40 peaks
result = rough_calibration_from_peaks(counts)

# Find signal and background files in folder
signal, background = find_spe_files("/path/to/folder")
```

### spectroscopy

Peak fitting and background subtraction:

```python
from irrad_spectroscopy.spectroscopy import (
    fit_peak, subtract_background, interpolate_bkg,
)

# Background subtraction
net_counts, scale = subtract_background(sig_counts, bg_counts, sig_live, bg_live)

# Fit a single peak
result = fit_peak(energies, counts, expected_energy, sigma_keV, bkg_estimate)
```

### physics

Activity and dose rate calculations:

```python
from irrad_spectroscopy.physics import (
    gamma_dose_rate, isotope_dose_rate,
    calculate_activity_and_dose, fluence_from_activity,
)

# Dose rate of a single gamma line
dose = gamma_dose_rate(energy=1115.546, probability=0.506,
                       activity=20e3, distance=100, material='air')

# Dose rate of an isotope
dose = isotope_dose_rate(isotope='65_Zn', activity=20e3,
                         distance=100, material='air')

# Fluence from activity
fluence = fluence_from_activity(isotope='48_V', activity=28e3,
                                cross_section=380, molar_mass=47.952,
                                sample_mass=11)
```

### strlschv

German StrlSchV Anlage 4 compliance checking:

```python
from irrad_spectroscopy.strlschv import (
    check_strlschv, load_strlschv_table, get_strlschv_limits,
)

# Check compliance
results, sum_ratio = check_strlschv(isotope_activities, sample_mass=100)
```

### plotting

Visualization functions:

```python
from irrad_spectroscopy.plotting import (
    plot_signal_vs_background, plot_fitted,
    plot_raw, plot_net,
)

# Plot signal vs background
plot_signal_vs_background(energies, sig, bg, net, sig_live, bg_live,
                          scale, output_path)

# Plot fitted peaks
plot_fitted(energies, net_counts, found_peaks, bkg_func, output_path)
```

### analyse

High-level analysis functions:

```python
from irrad_spectroscopy.analyse import (
    analyse_measurement, collect_expected_peaks, fit_peaks,
)

# Full analysis of a measurement folder
results = analyse_measurement(
    folder="/path/to/measurement",
    distance=30.0,
    mass=100.0,
    rough_calibration=False,
)

# Collect expected peaks
peaks = collect_expected_peaks(isotope_labels=["48_V", "40_K"])
```

## Default Isotopes

The analysis searches for these isotopes by default:

- **Activation products**: 48_V, 54_Mn, 56_Co, 57_Co, 58_Co, 60_Co, 65_Zn, 85_Sr
- **Fission products**: 134_Cs, 137_Cs
- **Contamination**: 108m_Ag, 110m_Ag
- **Natural background**: 40_K, 7_Be, 79_Kr, 214_Bi, 214_Pb, 208_Tl
- **Other**: 22_Na, 59_Fe
- **Annihilation**: 511 keV

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest irrad_spectroscopy/tests/ -v

# Run specific test module
python -m pytest irrad_spectroscopy/tests/test_spec_utils.py -v

# Run with coverage
python -m pytest irrad_spectroscopy/tests/ --cov=irrad_spectroscopy
```

## License

See [LICENSE](LICENSE) for details.
