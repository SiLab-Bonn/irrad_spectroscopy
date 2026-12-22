# Using the Package Outside HISKP / Bonn

The CLI and Python API default to HISKP/Bonn. Select `generic` or an explicit
site YAML to avoid inheriting Bonn detector settings, activity estimation and
German regulatory checks. In Python, call `load_config("generic")` before analysis.

## Quick start for another site

1. Start with the generic template:

   ```bash
   irrad-analyse-folder /path/to/measurement --config generic
   ```

   or copy `irrad_spectroscopy/configs/generic.yaml` to your own YAML file and
   pass it via `--config my_config.yaml`.

2. Tell the package how to find your files:

   ```yaml
   paths:
     calibration_dirs: [Calibration, my_calibrations]
     background_dirs: [background, bg_spectra]
     background_keywords: [background, bg]
   ```

   `calibration_dirs` are searched relative to the working directory, the
   package location and the measurement tree; alternatively pass
   `--calibration file.gcal`, `--calibration-dir DIR`, `--background file.Spe`,
   `--background-dir DIR` or `--no-background` explicitly.

3. Calibration files use the GammaVision `.gcal` + `.geff` format. If you use
   a different calibration format, convert it or supply a rough calibration
   with `--rough-calibration` (511 keV and 1460.8 keV anchors) — anchors are
   configurable under `calibration.anchors` / `calibration.rough_peaks`.

4. Detector names: filename detection uses `paths.detector_name_regex`
   (default matches tags like `D1`, `D5`). For arbitrary names either change
   the regex or pass `--detector NAME` explicitly. If you want automatic
   header-serial mapping, add entries under `detectors`:

   ```yaml
   detectors:
     HPGe_A: {serial: "12345678", detnum: "1"}
   ```

5. Isotopes: set `isotopes.search` to the isotopes of interest for your
   application, or pass `--isotope 60_Co 137_Cs ...` per run. The gamma table
   contains all evaluated lines from IAEA LiveChart/NDS (including natural
   decay-chain isotopes). `--auto-identify` can add isotopes found from
   unassigned peaks.

6. Regulatory checks are jurisdiction-specific. The generic default is
   `regulatory.backend: none` (no Freigabeverechnung, no StrlSchV section).
   Set `regulatory.backend: strlschv_de` only for German StrlSchV Anlage 4.

7. Spatial response for large objects is optional and detector-specific. Add
   your own `spatial_response` models (see
   [spatial-response-calibration.md](spatial-response-calibration.md)); the
   D1 numbers are only in the `hiskp` preset.

8. Gamma table: the bundled table can be regenerated for a newer evaluation
   with `scripts/generate_gamma_table.py` (default source IAEA LiveChart/NDS;
   see `--help` and `--cache-dir`).

9. Reports/HTML are self-contained (Plotly from CDN by default). For offline
   use set `report.plotly_js` to a local Plotly JS file; it is embedded into the
   HTML report.

## Example: minimal generic config

```yaml
detectors: {}
paths:
  detector_name_regex: '(?:^|[_-])(HPGe\d+)(?:[_-]|$)'
  calibration_dirs: [Calibration]
  background_dirs: [background]
  background_keywords: [background, bg]
isotopes:
  search: [60_Co, 137_Cs, 22_Na, 152_Eu]
regulatory:
  backend: none
geometry:
  distance_cm: 25.0
```

Run:

```bash
irrad-analyse-folder /data/sample_HPGe1_25cm.Spe_folder     --config my_config.yaml --distance 25 --mass 120
```

## Reference-date warnings

The analysis warns when the selected background or calibration date differs
from the measurement date by more than `report.reference_warning_days`
(default 30 days). Warnings appear in the CLI output, report, and summary
overview; they do not block analysis. Date offsets are available as
`background_delta_days`, `calibration_delta_days`, and `reference_warnings`
in the analysis result.

## Bonn / HISKP preset

The default is equivalent to:

```bash
irrad-analyse-folder /path/to/folder --config hiskp
```

which loads D1/D5/D3 detector serials, HISKP calibration/background directory
names, German StrlSchV Anlage 4 backend, and the fitted D1 spatial response.
