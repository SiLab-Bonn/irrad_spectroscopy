# Analysis Workflow — How `irrad-analyse-folder` Works

This document describes the end-to-end analysis flow, from the command line to
the generated PDF/HTML outputs, and how the different stages interact. For
peak-finding details see [peak-finding.md](peak-finding.md); for the spatial
response model see [spatial-response-calibration.md](spatial-response-calibration.md).

## 1. Command-line entry point

```bash
irrad-analyse-folder /path/to/measurement/folder [options]
```

If the supplied path contains no `.Spe` files directly, the folder tree is
searched recursively for measurement folders (directories containing `.Spe`
files), skipping calibration/background/output directories. Multiple found
folders can be processed in parallel:

```bash
irrad-analyse-folder /path/to/parent --jobs 4
irrad-analyse-folder /path/to/parent --jobs 0   # all CPU cores
```

Each measurement folder gets its own output directory (default:
`<folder>/output`, or `<output-root>/<folder-name>` with `--output`).

## 2. Configuration

The active configuration is built from institution-neutral built-in defaults,
optionally overridden by a YAML file or preset passed via `--config`. Bundled
presets are `hiskp` (HISKP/Bonn setup) and `generic` (commented template);
see [using-outside-hiskp.md](using-outside-hiskp.md).

Main sections:

| section | purpose |
|---|---|
| `detectors` | serial/detnum registry for detector detection from filenames/headers |
| `paths` | detector regex, calibration/background directory names |
| `calibration` | anchor peaks (K-40, Tl-208, annihilation), rough peaks, tolerance |
| `isotopes.search` | isotope labels used as expected lines in the fit |
| `isotopes.natural_background` | natural background lines always included |
| `fitting` | peak-fit window, width bounds, thresholds, retry settings |
| `auto_identify` | criteria for automatically adding isotopes from unassigned peaks |
| `background_filter` | criteria for hiding background-dominated peaks |
| `regulatory` | regulatory backend (`strlschv_de`) |
| `geometry` | default distance, mass, contact distance, annual hours |
| `report` | Plotly script URL, expected-lines probability threshold |
| `spatial_response` | fitted detector spatial response keyed by detector |

## 3. Per-folder pipeline

The CLI performs two conceptual passes: a **quick pass** for calibration
alignment, followed by **one full analysis pass**. This avoids doing the
expensive peak finding/fitting twice.

### 3.1 Quick pass (`analyse_measurement(..., quick=True)`)

1. **Find signal and background files.** The signal is the `.Spe` in the
   measurement folder. The background is taken from the same folder if present
   (`Untergrund*.Spe`), otherwise the closest-in-time background found under
   `Untergrund/` next to/above the folder (preferred detector match).
2. **Detect detector, date and sample mass.** Detector from filename/header,
   measurement date from `.Spe`, mass from `.gxml`/report metadata or
   `geometry.default_mass_g`.
3. **Find calibration files.** Search configured calibration directories,
   selecting the `.gcal`/`.geff` pair closest in time for the detector. With
   `--rough-calibration`, the energy calibration is derived from the 511 keV
   and 1460.8 keV peaks instead.
4. **Read signal and background spectra** and load calibration.
5. **Scale and align the background.** Background counts are scaled by
   `sig_live / bg_live` and resampled onto the signal energy grid using the
   background energy calibration (optionally with a background calibration
   offset/slope).
6. **Compute net counts** `net = clip(sig - bg_scaled, 0, none)` and per-channel
   statistical uncertainties:
   - with background: `σ² = N_sig + scale · N_bg_scaled`
   - without background: `σ² = N_sig`
7. Return the basic loaded data.

### 3.2 Calibration alignment check

`verify_calibration_peaks` compares peak positions in signal and background:

- Finds significant peaks in both spectra.
- Locates known anchors (K-40 1460.83, Tl-208 2614.53, annihilation 511 keV)
  and estimates a linear energy-scale correction for signal and background
  (slope drift and offset).
- Matches common peaks within a proportional tolerance (configured
  `calibration.tolerance_prop`, default 5 %).
- If at least two matched peaks show a significant correction
  (`|offset| > 0.1 keV` or `|slope| > 1e-4`), the full analysis is run with
  these correction parameters so signal and background peaks line up.

The quick-pass result is discarded; the full analysis is run once with the
final correction values.

### 3.3 Full analysis pass

The full pass runs the complete pipeline described in
[peak-finding.md](peak-finding.md):

1. Background interpolation and expected-line collection.
2. Spectrum-driven peak detection and Gaussian + linear-background fitting.
3. Background-dominated peak filtering.
4. Unassigned peak search, gamma-table matching, X-ray fluorescence matching,
   and optional `--auto-identify` isotope additions + refit.
5. Per-peak activity/dose calculation using the `.geff` efficiency calibration.
6. Optional spatial response correction for a rectangular object:
   `--object-size WIDTH HEIGHT` (and optional `--object-offset U V`) multiplies
   peak activity, uncertainty and dose by `1/G(E)`.
7. **Global isotope-hypothesis fit** (`hypothesis.py`): all fitted and
   unassigned peaks are evaluated together with all candidate isotopes via
   weighted NNLS, including unmatched expected-line clusters measured from the
   spectrum. This allows peaks to be shared among isotopes and penalises strong
   predicted lines that are absent.
8. **Retry pass** for missing expected lines that have significant predicted
   counts: attempts a Gaussian fit at the expected energy and accepts it if a
   significant peak is found without duplicating an existing peak.
9. Isotope activity summation (inverse-variance weighted when falling back to
   per-line combination), dose rate calculation, StrlSchV Anlage 4 check.
10. Expected gamma-line status/activity table and HTML report generation.

## 4. Activity, dose and regulatory calculations

- **Per-peak net area** comes from the Gaussian fit parameters and local
  background; per-peak activity uses the `.geff` efficiency (`ε(E)`), the
  gamma branching probability `P` and live time `t`:
  `A = net_area / (ε(E) · P · t)`.
- **Spatial correction** multiplies by `1/G(E, width, height, distance)` when
  an object size is configured.
- **Dose rate** uses the gamma dose-rate calculation in `physics.py` and the
  configured distance; contact dose uses the inverse-square scaling from the
  configured contact distance.
- **StrlSchV Anlage 4** uses the isotope activities and sample mass to compute
  `Bq/g` and the sum formula `Σ(C_i / FG_i)`.
- The global hypothesis result overrides per-line activity sums for the isotope
  summary; rejected isotopes are demoted to unassigned peaks.

## 5. Expected Gamma Lines table

For each accepted isotope, gamma-table lines within the measured energy range
are listed with status:

- `observed` — fitted peak assigned to this line
- `blended` — shares a physical peak with another line/isotope
- `background-dominated` — hidden by the background filter
- `unassigned peak` — significant unassigned peak at this energy
- `fit failed` — fitted but failed quality checks
- `missing` — no peak found; hover/marker indicates whether a retry fit was
  attempted (`fit tried, not significant` vs `not fitted`)

The table includes probability, relative probability, observed peak activity
and expected peak activity (`A_isotope × P_line`). Lines are filtered to those
above `report.expected_lines.min_relative_probability` (default 5 % of the
isotope's strongest line), except observed/blended lines which are always
shown.

## 6. HTML report features

The standalone HTML report contains:

- **Overview (Net)** and **Signal + Background** spectrum views with:
  - histogram step rendering and optional **Rebin** factor
  - **Y: Log / Linear** toggle
  - Light/Dark theme
  - toggles for failed peaks, all peak fits, missing expected lines (purple
    position markers), and unassigned peaks (orange triangles)
- **Individual Peaks**: sortable fitted-peak table, unassigned significant peak
  table, per-peak previews (click any fitted or unassigned peak); histogram
  style and rebinning follow the header controls; fit curves follow rebinning
  by summing per-channel model values into bins.
- **Report** tab: measurement info, spatial correction summary, isotope and
  dose table, collapsible Expected Gamma Lines table (sortable, show missing
  only, peak-level observed/expected activities), StrlSchV table, full Peak Fits
  table, and notes.
- Report tables are sortable by clicking headers.
- Missing expected lines and unassigned peaks can be toggled in the spectrum
  views; hovering shows isotope/line/energy and whether a fit was tried.

## 7. Output files

For each analysed folder (default under `<folder>/output/`):

- `analysis_log.txt` — full console log (tee'd)
- `<name>_peak_review.html` — interactive report
- `<name>_fitted.pdf` — fitted spectrum with peak fits
- `<name>_raw.pdf`, `<name>_net.pdf`
- `<name>_signal_vs_background.pdf`
- `<name>_signal_background_combined.pdf`

## 8. Parallel processing

When multiple measurement folders are discovered and `--jobs > 1`, each folder
is analysed in a separate worker process via `ProcessPoolExecutor`. Workers
load the configuration independently, write their own logs/outputs, and return
their console output to the parent for orderly printing. `--show` is not
allowed with multiple jobs. Failures are collected and reported at the end.

## 9. Gamma table and spatial response generators

- `scripts/generate_gamma_table.py` regenerates
  `irrad_spectroscopy/tables/gamma_table.yaml`.
  - Default source: **IAEA LiveChart/NDS API** (`ground_states` +
    per-nuclide `decay_rads` gamma data).
  - Filters nuclear gamma transitions (excludes atomic X-rays/annihilation),
    excludes isomers, normalises probabilities as fractions.
  - Includes short-lived members of the U-238/U-235/Th-232 decay chains
    regardless of half-life.
  - Legacy KAERI HTML and saved HTML input are still supported
    (`--source kaeri`, `--input-html`), plus `--cache-dir` for IAEA CSV caching.
- `scripts/analyse_spatial_response.py` fits the point-source response model
  and rectangle correction from a spatial scan manifest; fitted parameters are
  stored in `configs/hiskp.yaml` under `spatial_response` (keyed by detector).
  See [spatial-response-calibration.md](spatial-response-calibration.md).

## 10. Tests

Run the test suite with:

```bash
pytest -q
```

The tests cover configuration, peak finding, global hypothesis fitting,
spectroscopy/activity/dose calculations, plotting, spatial response fitting,
CLI folder discovery and gamma-table generation.
