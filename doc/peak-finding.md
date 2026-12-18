# Peak Finding and Isotope Assignment Pipeline

This document describes the current implementation of peak searching, peak
fitting, isotope assignment, and the expected-line table in
`irrad_spectroscopy`.

## 1. Input and background subtraction

1. The signal `.Spe` file is read (`read_spe`) together with its live time.
2. The background `.Spe` file is selected automatically (closest in time from
   the `Untergrund/` folder, preferred detector match) or passed explicitly.
3. Background counts are scaled by `sig_live / bg_live` and resampled onto the
   signal energy grid using the background's energy calibration (with optional
   calibration offset/slope correction).
4. Net counts per channel are computed:
   `net = clip(sig - bg_scaled, 0, None)`.
5. Per-channel statistical uncertainties are
   `σ² = N_sig + scale · N_bg_scaled` (or `N_sig` without background).
   These are used as weights in fits and in the hypothesis fit.

The energy calibration is read from the `.gcal` file or, with
`--rough-calibration`, from the 511 keV and 1460.8 keV peaks.

## 2. Expected gamma lines

`collect_expected_peaks()` builds the list of expected peak energies from the
active isotopes in the configuration (`isotopes.search`), natural background
isotopes (`isotopes.natural_background`), and any isotopes added by
`--auto-identify`. Each entry is named by the gamma-table key, e.g.
`252_Cf_8`.

`gamma_table.yaml` provides lines, probabilities and half-lives. Probabilities
are normalised per isotope to fractions; two legacy entries (`252_Cf`,
`248_Cm`) are stored as percentages and divided by 100 automatically.
Natural-background isotopes (`208_Tl`, `214_Bi`, `214_Pb`, `228_Ac`, `212_Pb`,
`212_Bi`, alongside `211_Pb`, `211_Bi` from the U-235 chain) are present in the
table and act as competing sources in the global fit. The table can be
regenerated with `scripts/generate_gamma_table.py` (default source: IAEA
LiveChart/NDS API; legacy KAERI HTML still available via `--source kaeri` or
`--input-html`); its filter keeps short-lived members of the natural
U-238/U-235/Th-232 decay chains regardless of half-life. IAEA responses can be
cached with `--cache-dir`.

## 3. Peak detection and fitting (`fit_peaks`)

The current version is **spectrum-driven** rather than fitting every expected
line independently:

1. The net spectrum is smoothed with a moving average of width about one
   resolution sigma (`fitting.sigma_keV`, default 0.65 keV, rounded to an odd
   number of channels).
2. Local maxima of the smoothed spectrum are located.
3. Each expected line is associated with the **nearest local maximum** within
   `fitting.peak_search_keV` (default `mu_tolerance_keV` = 3 keV). Lines with
   no local maximum in this window are not fitted in this pass.
4. Multiple expected lines that map to the same local maximum are fitted only
   **once** as one physical peak. All associated line names are stored as
   `shared_lines` and later reported as `blended / unresolved`.
5. Each candidate peak is fitted with `fit_peak` using a model consisting of
   a Gaussian plus a linear local background:
   `gauss(x; mu, sigma, h) + slope·(x - mu_est) + level`.
   - Fit window: starts at `max(fit_half_sigma·sigma_est,
     fit_half_min_keV)` and is adapted once to the fitted width
     (`fit_half_max_keV` cap).
   - Fit uncertainties use the statistical per-channel `yerr` with
     `absolute_sigma=True`.
   - Peak centre is constrained within `mu_tolerance_fit_keV` (default 1.5 keV)
     around the detected local maximum.
   - `sigma` is constrained to `fitting.sigma_bounds_keV` (default 0.3–2.5
     keV).
6. A fit is accepted as a peak when `h > peak_height_significance ·
   sqrt(max(bkg_est, 1))` (default 3σ). The reduced χ² is computed with the
   same statistical errors.
7. Fitted candidates that converged onto the same physical peak (centres within
   ~the fitted width) are merged, keeping the stronger fit and combining their
   shared line names.
8. Each physical peak is assigned the expected line closest to the fitted
   energy (higher probability breaks ties).

## 4. Background-dominated and residual peaks

- `filter_background_dominated_peaks` hides fitted peaks whose scaled
  background also has a significant peak nearby and whose signal is at most
  `background_filter.max_signal_ratio` (default 1.5) times that background
  peak. Hidden peaks are listed in the report notes.
- `find_unassigned_peaks` searches the remaining net spectrum for significant
  local maxima not covered by fitted peaks. For each candidate it fits a
  Gaussian + linear background, computes net area, significance and local
  shape, and keeps peaks above `auto_identify.min_significance`.
- Unassigned peaks are matched against the complete gamma table
  (`identify_unassigned_peaks`). A gamma line is considered present only if a
  local peak-like excess exists (`> 3σ` at a channel), not merely a positive
  sum over a window.
- X-ray fluorescence lines are checked against the bundled X-ray line table
  (`match_xray_lines`, `identify_xray_fluorescence`) using sibling-line
  corroboration. Matching peaks are labelled as X-ray fluorescence rather than
  sample isotopes.
- Failed fitted peaks that coincide with X-ray lines are demoted from the
  isotope peaks to the unassigned list.

## 5. Auto-identification

With `--auto-identify`, unassigned peaks are matched against the full gamma
table. A candidate isotope is added to the active search list when it has:
- a top candidate with strong confidence and sufficient corroborating co-lines,
- line probability above `auto_identify.line_probability_min`,
- energy above `auto_identify.min_auto_add_energy_keV`,
- and is not already active.

The peak fitting is then re-run with the enlarged isotope list.

## 6. Global isotope-hypothesis fit (`hypothesis.py`)

Per-line assignment is ambiguous when peaks overlap or when an isotope has
many expected lines. After peak fitting, all observed peaks (fitted and
unassigned) are evaluated simultaneously together with all candidate isotopes:

- For each observed peak `i` and isotope `k`, the response matrix entry
  `M_ik` is the expected counts per Bq contributed by all gamma lines of
  isotope `k` within the matching tolerance of peak `i`:
  `P_line · ε(E) · live_time · G(E)` (with spatial response `G` if an object
  size is configured).
- Expected lines not matched to a fitted peak are grouped into local energy
  clusters. The actual net spectrum sum in `±2 keV` around each cluster is
  used as an observation (with its statistical error), so peaks missed by the
  first peak finder can still contribute. Only when no spectrum is available
  does the solver fall back to a zero-observation row with a detection-limit
  uncertainty.
- The non-negative activities `A_k ≥ 0` are obtained by weighted NNLS:
  `y ≈ M · A`. One peak can therefore be shared among several isotope
  hypotheses.
- Activity uncertainties are estimated from the pseudo-inverse of the weighted
  normal matrix. Isotopes with `A_k < min_significance · σ(A_k)` (default 2σ)
  are rejected.
- Peaks fitted under rejected isotopes are demoted to unassigned peaks.
- Natural-background isotopes (`208_Tl`, `214_Bi`, `214_Pb`, ...) compete in
  the same fit but are filtered from the sample isotope summary; this lets
  e.g. the 583.19 keV 208Tl line share the 583 keV peak instead of forcing it
  onto 150Eu 584.27 keV.

## 7. Retry pass for missing significant expected lines

After the global fit, accepted isotopes are checked line by line:

1. Lines already observed, blended, or matched to unassigned/background peaks
   are skipped.
2. Expected counts are predicted from the hypothesis activity:
   `A_iso · P_line · ε(E) · live_time · G(E)`.
3. They are compared with a local detection threshold from the scaled
   background in `±2 keV`: `max(5, 3σ_bg)`.
4. If expected counts exceed the threshold, a new Gaussian + linear background
   fit is attempted at the expected line energy with a relaxed height
   requirement (`fitting.retry_height_significance`, default 2σ), rejecting
   duplicates of existing peaks.
5. Accepted retry peaks are added to the peak/activity tables and appear as
   observed lines in the Expected Gamma Lines table.

## 8. Activity and expected-line reporting

- Isotope activities from the global fit are used for the isotope tables,
  dose rates and StrlSchV calculation. Per-line activities in the Peak Fits
  table are still computed from the individual peak fit.
- For each accepted isotope, all gamma lines within the measured energy range
  and above `report.expected_lines.min_relative_probability` (default 5 % of
  the isotope's strongest line) are listed in the Expected Gamma Lines table.
- Status values:
  - `observed`: fitted line assigned to this isotope
  - `blended`: shares a physical peak with another line
  - `background-dominated`: hidden by the background filter
  - `unassigned peak`: a significant unassigned peak covers the energy
  - `fit failed`: peak fitted but failed quality checks
  - `missing`: no peak above threshold at this energy
- Resolved HQ values:
  - `Observed peak A (Bq)`: activity from the line's peak fit × branching
    probability.
  - `Expected peak A (Bq)`: hypothesis isotope activity × branching
    probability.

## 9. Quality checks

Each fitted peak receives quality flags in `physics.py`:
- `χ²`: reduced χ² below `fitting.quality.chi2_max`
- `σ`: fitted width not at its lower/upper bound
- `R`: fit/count area ratio within `ratio_min..ratio_max`
- `S`: significance above `significance_min`
- A peak passes when at most one check fails (`n_fail < 2`).

These flags control which peaks enter isotope activities.

## 10. Important configuration keys

```yaml
fitting:
  sigma_keV: 0.65
  sigma_bounds_keV: [0.3, 2.5]
  mu_tolerance_keV: 3.0
  mu_tolerance_fit_keV: 1.5
  peak_search_keV: 3.0
  fit_half_sigma: 8.0
  fit_half_min_keV: 10.0
  fit_half_max_keV: 50.0
  peak_height_significance: 3.0
  retry_expected_sigma: 3.0
  retry_height_significance: 2.0
  retry_mu_tolerance_keV: 2.0
  quality:
    chi2_max: 5.0
    ratio_min: 0.15
    ratio_max: 5.0
    significance_min: 2.0
report:
  expected_lines:
    min_relative_probability: 0.05
```
