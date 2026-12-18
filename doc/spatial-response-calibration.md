# Spatial Response Calibration for Extended Sources

When the source is comparable in size to the source–detector distance, the
standard point-source efficiency calibration overestimates the activity. The
detector sees off-axis parts of the object at a larger distance and smaller
solid angle. A **spatial response calibration** measures the detector response
to a point source at several positions and provides a model that can be
integrated over an extended source (e.g. a rectangular object of width `x` and
height `y`).

## 1. Point-source response model

The spatial response is modelled as

```text
R(d, u, v) = K * (d + a)^q / ((d + a)^2 + u^2 + v^2)^((2 + q) / 2)
```

with:

- `d` — axial source–detector distance (cm)
- `u` — horizontal lateral offset (cm)
- `v` — vertical lateral offset (cm)
- `K, a, q` — fitted normalisation, effective distance offset and angular
  exponent. For an ideal point-like detector `a ≈ 0`, `q = 1` (giving
  `cos θ / r²`); finite crystal size and penetration are absorbed in `a` and `q`.

The model is fitted in log space (`ln R` vs `ln observed rate`) with
`scipy.optimize.least_squares`.

### Reference point

All response factors are relative to a reference point source. By default the
measured point closest to the detector axis (`u = v = 0`) at the smallest
distance is used. It can be selected explicitly with `--reference D U V`.

For the D1 Eu-152 measurements the reference is `d = 30 cm, u = 0, v = 0`
(Standartebene, position C1).

## 2. Input data and manifest

The analysis is independent of the folder naming, detector and geometry: the
source positions are supplied by a **manifest file** in the measurement
directory.

Supported formats: CSV (comma or semicolon), TSV, JSON (list of objects or
`{"measurements": [...]}`).

Required columns:

| column | meaning |
|---|---|
| `path` | `.Spe` file or directory containing the spectrum (absolute, or relative to the manifest / data directory) |
| `d` | axial distance in cm |
| `u` | horizontal lateral offset in cm |
| `v` | vertical lateral offset in cm |

Optional column:

| column | meaning |
|---|---|
| `group` | plane/row label (e.g. `Standartebene`, `Obereebene`). With `--fit-group-offsets` an effective vertical position is fitted for each non-reference group. |

Example `spatial_manifest.csv`:

```csv
path,d,u,v,group
Standartebene/A1/A1_27052026-Callib.Spe,30,20,0,Standartebene
Standartebene/C1/C1_18032026-Callib.Spe,30,0,0,Standartebene
Obereebene/C1O/C1O_19062026-Callib.Spe,30,0,12.5,Obereebene
Untereebene/C1U/C1U_11082026-Callib.Spe,30,0,-12.5,Untereebene
```

Common manifest names (`spatial_manifest.csv`, `manifest.csv`,
`coordinates.csv`) are found automatically inside the data directory.
Alternatively pass `-m/--manifest`.

An example manifest for the D1 Eu-152 measurement is shipped as
`examples/example_data/spatial_manifest.csv`. Since its `path` entries are
relative to the D1 data folder, pass it explicitly when analysing that folder
with `--manifest examples/example_data/spatial_manifest.csv`.

### Spectrum line extraction

For each spectrum the script extracts the net count rate of a selected gamma
line (`-E/--energy`, default `344.28 keV` for Eu-152):

1. Read the spectrum and its energy calibration from the `$ENER_FIT` (or
   `$MCA_CAL`) header field.
2. Search the local maximum within `energy ± 12 keV` (so small calibration
   offsets between measurements, e.g. shifted `$ENER_FIT`, do not lose the peak).
3. Integrate the peak within `±2 keV` around the found peak centre.
4. Subtract a linear background from sidebands `4–9 keV` left and right.
5. Divide by live time to obtain counts/s.

Choose a strong isolated line of the calibration nuclide; for example
`-E 1408` for the 1408 keV line of Eu-152. Different energies can give
slightly different effective angular responses (higher-energy photons are more
penetrating and show a somewhat broader response).

## 3. Running the analysis

```bash
# List spectra found under a folder (to help create a manifest)
python scripts/analyse_spatial_response.py /path/to/data --list

# Fit the model using the automatic manifest and print default square table
python scripts/analyse_spatial_response.py /path/to/data

# Fit including effective vertical offsets per plane/group and create a plot
python scripts/analyse_spatial_response.py /path/to/data \
    --manifest spatial_manifest.csv --fit-group-offsets \
    -E 344.28 -o spatial_response_fit.png

# Request specific rectangle correction factors (width height distance in cm)
python scripts/analyse_spatial_response.py /path/to/data \
    --rect 40 30 30 --rect 60 60 30
```

The script prints the fitted parameters, reference point, effective group
positions (if fitted) and a table of rectangle response factors `G`.

The fitted model and rectangle integral are also available programmatically
from `irrad_spectroscopy.spatial`:

```python
from irrad_spectroscopy.spatial import load_spatial_records, fit_spatial_model

records = load_spatial_records("data_dir", "spatial_manifest.csv", energy=344.28)
model = fit_spatial_model(records, fit_group_offsets=True)
G = model.rectangle_factor(width=40, height=30, d=30)
```

## 4. Rectangle correction

For a uniformly emitting, thin planar rectangle of width `x` and height `y`,
centred at horizontal offset `u0` and vertical offset `v0` in the plane at
distance `d`, the area-averaged response relative to the reference point source
is

```text
G(x, y, d, u0, v0) =
    (1 / (x*y)) * ∫_{u0-x/2}^{u0+x/2} ∫_{v0-y/2}^{v0+y/2}
    R(d, u, v) / R(ref) du dv
```

The integral is evaluated numerically (`SpatialModel.rectangle_factor`).


## 4b. Automatic activity correction in `irrad-analyse-folder`

The fitted response is stored in the HISKP configuration
(`irrad_spectroscopy/configs/hiskp.yaml`) under `spatial_response`, keyed by
detector (the current calibration is for `D1`):

```yaml
spatial_response:
  D1:
    reference: {d: 30.0, u: 0.0, v: 0.0}
    models:
      - {energy_keV: 344.28, k: 1067.906, a: 3.3374, q: 0.7668, rms_log: 0.0332}
      - {energy_keV: 1408.0, k: 1093.417, a: 3.9297, q: 0.3590, rms_log: 0.0291}
```

Pass `--object-size WIDTH HEIGHT` (cm) to `irrad-analyse-folder` to apply the
correction automatically. Optionally pass `--object-offset U V` if the object
is not centred on the detector axis:

```bash
irrad-analyse-folder /path/to/folder \
    --config irrad_spectroscopy/configs/hiskp.yaml \
    --object-size 40 10
```

For every peak the script evaluates `G(energy, width, height, distance)` from
the configured detector model (linear interpolation between the configured
energies; clamped outside the configured energy range) and multiplies peak
activity, activity uncertainty and dose rate by `1/G`. Isotope sums, the
StrlSchV sum and the HTML report are then based on the corrected activities.
The object is assumed to lie in the plane at the measurement distance
(`--distance`, default 30 cm) and to have uniform activity.

### Applying the correction

If a point-source efficiency calibration at the reference geometry gives
efficiency `ε_ref` (for the chosen gamma line), and the rectangular object has
total activity `A` uniformly distributed over its area, then the expected count
rate is

```text
rate = A * ε_ref * G(x, y, d)
```

Equivalently, the activity estimated from a measurement is

```text
A = rate / (ε_ref * G(x, y, d))
```

The correction factor relative to the reference point source for the D1
dataset (344 keV, fitted with `--fit-group-offsets`) is:

| Rectangle | d = 30 cm | d = 40 cm | d = 50 cm |
|---|---:|---:|---:|
| 10 × 10 cm | 0.980 | 0.585 | 0.388 |
| 20 × 20 cm | 0.925 | 0.564 | 0.378 |
| 40 × 30 cm | 0.802 | 0.515 | 0.355 |
| 40 × 40 cm | 0.761 | 0.497 | 0.347 |
| 60 × 40 cm | 0.671 | 0.455 | 0.325 |
| 60 × 60 cm | 0.596 | 0.419 | 0.306 |

So, for example, a 60 × 60 cm uniformly emitting object at 30 cm produces about
60 % of the count rate that a point source of the same total activity at 30 cm
would produce (the activity would be underestimated by ~40 % without the
correction).

### D1 dataset fit result

The D1 spatial-variability measurement (45 spectra: 5 lateral positions × 3
distances × 3 vertical planes) gives for 344.28 keV:

- `a = 3.34 cm`, `q = 0.767`, RMS log residual `3.3 %`
- Effective vertical group positions from the free fit:
  Obereebene ≈ `+5.2 cm`, Standartebene = `0 cm`, Untereebene ≈ `-14.7 cm`
  (nominal manifest values were ±12.5 cm; the actual Untereebene height should
  be verified. Forcing the nominal ±12.5 cm positions gives ~6.6 % residual.)

Corresponding summary plot: `examples/example_data/spatial_response_fit.png`.

## 5. Limitations

- Assumes a **uniform, thin planar source** perpendicular to the detector axis
  and no self-absorption. For thick objects, inhomogeneous activity or strong
  self-attenuation, combine with an attenuation model / Monte Carlo.
- The fit extrapolates smoothly beyond the measured lateral grid; the D1 data
  cover roughly ±20 cm horizontally and the vertical range of the measured
  planes at 30–50 cm.
- The energy dependence of `a` and `q` should be checked for the nuclide/lines
  used (344 keV vs 1408 keV in the D1 data differ by a few percent for large
  objects).
- If the reference point is not the point-source geometry for which `ε_ref` was
  calibrated, convert accordingly using the model response ratio.
