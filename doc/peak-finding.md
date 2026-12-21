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
- strong confidence and sufficient corroborating co-lines
  (`auto_identify.min_co_lines`),
- line probability above `auto_identify.line_probability_min`,
- energy above `auto_identify.min_auto_add_energy_keV`,
- and is not already active.

With `auto_identify.add_all_passing_candidates: true` (default false) the
matcher consider **all** passing candidates of an unassigned peak, not only
the highest-scoring one. Competing isotopes therefore survive into the
peak-fitting retry and the global hypothesis fit (section 6), where the
observed co-lines and the NNLS solve decide between them instead of an early
pre-selection.

The peak fitting is then re-run with the enlarged isotope list.

### Single-line nuclides

Naturally single-line nuclides such as **Cr-51** (320.08 keV, ~10 %), Mn-54
(834.85 keV) or Zn-65 (1115.55 keV) have no second library line above the
corroboration threshold, so the usual co-line corroboration can never be
satisfied (`n_expected == 0`). Such candidates are not discarded; instead
they receive confidence `single_line` and are auto-added only when all of the
following hold:

- the unassigned peak is significant, `significance >=`
  `auto_identify.single_line_min_significance` (default 10.0),
- the line probability is at least `auto_identify.single_line_probability_min`
  (default 0.05),
- the energy agrees tightly:
  `|peak_energy - line_energy| <= max(single_line_tolerance_keV,
  single_line_tolerance_frac * E)` (defaults: 0.5 keV and 0.0005).

Because there is no independent co-line confirmation, these identifications
are marked as single-line in the report (Peak Review and isotope tables) so
they can be reviewed by eye; the tighter energy tolerance and the higher
significance requirement (10σ vs. 4σ for corroborated candidate peaks) are
the safeguard against misidentifying an unknown peak as, e.g., Cr-51.

### Line-to-peak matching tolerance

When deciding whether an expected line counts as observed, it must lie close
to a fitted peak. The tolerance

```
min(fitting.mu_tolerance_keV,
    max(fitting.line_match_tolerance_keV,
        fitting.line_match_tolerance_frac * E,
        fitting.line_match_sigma * sigma_fit))
```

(defaults: 2.0 keV, 0.001 · E, 2.0 · σ_fit) allows for calibration offsets of
a few keV at low energy while a broad fit can widen the window. When several
active lines fall inside the window, the line closest to the fitted centroid
wins. Because 2.0 keV is wider than the ~0.96 keV separation between Ag-105
319.24 and Cr-51 320.08, this tolerance alone does not reject Ag-105 if Cr-51
is not active; that case is covered by the single-line auto-identification
gate (which can add Cr-51) and by the global line-consistency check (which
demotes a gross activity mismatch such as 141 kBq in one weak Ag-105 line vs
~3 Bq from the other Ag-105 lines).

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
- With `hypothesis.include_candidate_pool: true` (default false; enable to test broader candidate hypotheses), plausible
  candidate isotopes from unassigned peaks are fed into the global NNLS
  solve even when they were not (or not yet) added to the active search list,
  provided the peak reaches `hypothesis.candidate_min_significance`
  (default 10.0). This extends `auto_identify.add_all_passing_candidates` to a joint
  hypothesis test: a candidate that matches a weak peak on its own can still
  gain support from co-lines that share peaks with other isotopes.
- Line consistency: after the global fit, each fitted line's individual
  activity is compared with the isotope activity from the global fit. If it
  differs by more than `hypothesis.line_consistency_factor` (default 100.0)
  **and** by more than `hypothesis.line_consistency_sigma` (default 5.0)
  sigma, the line is demoted from the isotope's accepted lines (e.g. a peak
  that is actually a blend and thus much more intense than the isotope's
  global activity would allow). This suppresses spurious lines that would
  otherwise be reported as `observed` for an accepted isotope.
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
  line_match_tolerance_keV: 2.0
  line_match_tolerance_frac: 0.001
  line_match_sigma: 2.0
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
auto_identify:
  min_significance: 4.0
  min_energy_keV: 20.0
  match_tolerance_keV: 0.8
  match_tolerance_frac: 0.0008
  line_probability_min: 0.05
  min_auto_add_energy_keV: 100.0
  min_co_lines: 2
  max_candidates: 5
  single_line_tolerance_keV: 0.5
  single_line_tolerance_frac: 0.0005
  single_line_probability_min: 0.05
  single_line_min_significance: 10.0
  add_all_passing_candidates: false
hypothesis:
  include_candidate_pool: false
  candidate_min_significance: 10.0
  line_consistency_factor: 100.0
  line_consistency_sigma: 5.0
report:
  expected_lines:
    min_relative_probability: 0.05
```
