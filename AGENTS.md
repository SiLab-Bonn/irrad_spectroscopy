# AGENTS.md

Guidance for coding agents working on **irrad_spectroscopy**: gamma-spectrum
analysis, peak fitting, isotope identification, activity/dose estimates, and
German StrlSchV Anlage 4 release checks.

## Start here

- Read `README.md`, `doc/analysis-workflow.md`, and the relevant topic guide
  (`doc/peak-finding.md`, `doc/compton-handling-plan.md`,
  `doc/using-outside-hiskp.md`) before changing analysis behaviour.
- Check `git status` first. Work may be in progress from another agent or user;
  do not overwrite or revert unrelated changes.
- Measurement data and calibration archives are often outside the repository.
  Never commit real spectra, reports, personal paths, or generated calibration
  output. Do not invent detector data or mark a response calibration validated.

## Environment and checks

Use the existing virtual environment:

```bash
venv/bin/python -m pytest -q
```

For focused work, run the relevant test modules first; run the full suite before
finishing. HTML tests use Node when available to check generated JavaScript.
Useful focused suites include `tests/test_analyse.py`, `tests/test_spec_utils.py`,
`tests/test_config.py`, `tests/test_compton*pipeline.py`,
`tests/test_response_*.py`, `tests/test_full_spectrum.py`,
`tests/test_detector_response_*.py`, `tests/test_strlschv_uncertainties.py`,
`tests/test_laufzettel.py`, and `tests/test_mda.py`.

Useful entry points:

```bash
irrad-analyse-folder /path/to/measurement --output /tmp/review
python -m irrad_spectroscopy.cli --help
python scripts/validate_compton_response.py
python scripts/build_response_calibration.py manifest.yaml output.response.json
```

When checking an existing measurement, write to a temporary output directory so
you do not overwrite the user's reference reports.

## Architecture and data ownership

- `spec_utils.py`: `.Spe`/`.gcal`/`.geff` readers, detector detection, dates,
  calibration/background discovery, measurement-date helpers.
- `spectroscopy.py`: single-peak fitting in energy space (`fit_peak`), peak
  search, background handling. Gaussian parameters are `(mu_keV, sigma_keV,
  height_per_bin)`; net area is height · sigma · √(2π) / local_bin_width.
- `analyse.py`: orchestrates the full analysis and assembles the result dict.
  Keep peak fits, unassigned peaks, isotope totals, dose and regulatory results
  consistent when adding pipeline stages.
- `hypothesis.py`: global NNLS isotope hypothesis. It uses fitted peak areas and
  can also use raw-count clusters for unmatched expected lines. Guard both
  paths when excluding a confirmed continuum region.
- `physics.py`: activity/dose calculations and MDA. Activity is based on net
  peak area, live time, efficiency `.geff`, and gamma probability.
- `strlschv.py`: release limits and Summenformel. Ratio/sum uncertainties are
  activity-only, quadrature, and assume independent estimates; do not present
  them as including calibration, mass, or threshold uncertainty.
- `config.py` and `configs/*.yaml`: configuration. `load_config(None)` and the
  CLI default load bundled `hiskp.yaml` over neutral built-in defaults.
  `load_config("generic")` and explicit custom YAML start from the neutral
  defaults, not HISKP. Add new default keys to `DEFAULT_CONFIG` and document
  them in `configs/generic.yaml` (and HISKP only when overridden there).
- `report.py` / `summary.py`: interactive HTML and overview reports. Treat all
  peak/feature names, strings, and numbers from analysis as untrusted when
  embedding in HTML/JS: use the existing `_json_for_script`/`_esc` helpers.
- `laufzettel.py` and `templates/hiskp/`: HISKP Freimessung Laufzettel `.tex`
  prefilling. Bundled templates must be included in `setup.py` package data and
  `MANIFEST.in`; keep site-specific templates under a site subdirectory and
  enable them through `report.laufzettel` in that site's config preset.
- `compton.py`, `compton_fit.py`, `compton_response.py`: kinematic predictions,
  local edge models, and semi-empirical detector-response diagnostics.
- `response_decisions.py`, `response_calibration.py`, `response_estimation.py`,
  `full_spectrum.py`: response-aware area decisions, absolute response
  calibration, single selected activity solution, and joint full-spectrum fit.
- `tables/`: generated gamma, X-ray and StrlSchV tables; update via the scripts
  in `scripts/` rather than hand-editing unless the task is specifically a table
  correction.

## Detector, background and MDA rules

- **Header serial is authoritative for detector identity.** `detect_detector()`
  must prefer the `.Spe` header `DETDESC# SN` mapping over the filename tag;
  filename tags are only a fallback. Surface filename/header conflicts and
  signal/background detector mismatches in results, CLI and HTML instead of
  silently proceeding.
- **Background autodiscovery must use the resolved detector**, and an explicit
  `background_file` in `metadata.yaml` is authoritative (including `null` to
  disable subtraction). Always report the median channel ratio
  `signal / live-time-scaled background` (`background_ratio`) and warn/highlight
  when it falls outside `report.background_mismatch.ratio_min/max`.
- **MDA is statistical Currie 95% only.** Per line:
  `L_D = 2.71 + 4.65 * sqrt(B)` using background counts in the peak integration
  window (scaled background spectrum, fallback fitted local continuum), then
  `MDA_Bq = L_D / (efficiency * probability * live_time)`. Isotope MDA combines
  independent per-line MDAs in inverse quadrature:
  `1 / sqrt(sum(1 / MDA_i²))`. Do not imply calibration, geometry or systematic
  uncertainties are included.
- **Below-MDA reporting.** Do not silently drop below-MDA isotopes from review
  reports. HTML de-emphasizes (greys) them; the `.tex` Laufzettel keeps an
  isotope if `activity > MDA` or `MDA/g > unrestricted release limit` (or if
  MDA/limit information is missing).

## Scientific invariants and safety rules

1. **Do not confuse predictions with detections.** A Compton/backscatter energy
   proximity or a poor Gaussian is a review flag, not proof that a feature is
   Compton scattering. Preserve resolved narrow photopeaks, including those
   sitting on a continuum or close to an edge.
2. **Compton response counts are alternative detection outcomes.** Never add
   continuum counts to photopeak activity or treat them as extra emitted gamma
   lines. Dose is based on isotope activity and all catalogue emissions once,
   not on detector response component areas.
3. **Fallback must be atomic and explicit.** Response-aware estimation applies
   local decisions only under strict fit/isolation/quality gates. Full-spectrum
   activity replaces the whole photopeak isotope solution only with a matching
   `validated: true` absolute response calibration and passing consistency,
   covariance, significance and χ² checks. Otherwise retain the complete
   photopeak solution and report why. Do not silently mix the two methods.
4. **Never fabricate absolute calibrations.** `scripts/build_response_calibration.py`
   always emits `validated: false`; validation is an independent scientific
   review, not a software flag to set casually. `.geff` peak efficiency alone is
   not a full detector response. Enforce detector, distance, energy-grid and
   provenance checks. Do not claim synthetic recovery proves real detector
   accuracy.
5. **Energy-line matching is deliberately conservative but layered.** The
   current `line_match_tolerance_keV` default is about 2 keV because some real
   calibrations have lines 1–2 keV off (e.g. Cs-137, Mn-54, Be-7). Do not tighten
   it casually; nearest-line selection, single-line gating and the global
   hypothesis consistency check protect close lines such as Ag-105 319.24 vs
   Cr-51 320.08. Keep those layers and document their limits.
6. **Uncertainties must reflect what is actually known.** Preserve propagated
   statistical and background covariance terms; include conservative model
   choice terms on local refits. Do not subtract an uncertain continuum and then
   treat it as exact. Keep normalization systematics from being counted twice.
   A skipped regulatory check is `None` / NOT EVALUATED, never PASS.
7. **Warnings do not block analysis unless explicitly specified.** For example,
   background/calibration date offsets over `report.reference_warning_days`
   (default 30 days) are surfaced in results, CLI, HTML and summary but analysis
   still runs. Missing dates do not warn.
8. **Full-spectrum calibration matching is strict.** All positive-probability
   gamma lines of a requested isotope must have exactly one matching calibration
   line (no extrapolation or silent omission). Lines with zero probability can
   be skipped. Keep matching tolerance intentional and tested.
9. **Keep old data and APIs usable.** Prefer backward-compatible additions to
   result dictionaries and function signatures. Existing reports may omit newly
   added optional fields; HTML/JS must safely handle missing fields. Add default
   fields where older JSON is loaded.
10. **Detection and width caveats matter.** Peak widths at a fit bound, failed
    quality checks, and broad Gaussians are review flags. Do not turn them into
    exclusions without local model support and the gates in
    `doc/compton-handling-plan.md`.

## Implementation conventions

- Keep changes focused and test the user-visible result path, not just helpers.
  Add unit tests for edge cases and at least one integration/report/CLI assertion
  when changing result fields.
- Use existing result keys and naming (`peak_fit`, `popt`, `perr`, `sigma_keV`,
  `net_area`, `net_area_err`, `background_delta_days`, `compton_features`,
  `detector_response`, `response_estimation`, `strl_results`, `strl_sum_err`).
- In HTML/JS templates, escape dynamic content with `_esc(...)`. Existing
  report tests use Node when available to render selected UI sections, plus
  checks of the embedded JSON payload; keep payloads strict JSON (`allow_nan=False`
  where serialising externally).
- Dates: parse `.Spe` timestamps and calibration folder names via helpers in
  `spec_utils.py`; keep signed day offsets (`background - signal`, `calibration -
  signal`) in result data and clearly word warnings.
- Preserve performance: full analysis can have thousands of bins and many peaks.
  Keep screening/template work vectorized or windowed; avoid expensive fits inside
  per-peak loops unless gated.
- Match the surrounding style; avoid unrelated whole-file reformatting and
  churn. If adding dependencies, justify them and update packaging appropriately.

## Before reporting completion

- Run the focused tests and the full `pytest` suite.
- Run a smoke check on a synthetic measurement or a relevant reference case in a
  temporary output directory; verify report generation and no unintended
  modifications to unrelated baseline results.
- Check `git diff --check` and `git status`; report files changed, tests passed,
  assumptions/limitations, and any work intentionally left out (for example,
  missing validated response calibrations).
