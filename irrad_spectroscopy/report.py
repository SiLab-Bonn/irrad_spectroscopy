"""Generate interactive HTML peak review reports using Plotly.js."""

import json
from pathlib import Path
import numpy as np

from irrad_spectroscopy.config import get_config


def _plotly_script_tag():
    """Return a script tag for Plotly using the configured URL or local file."""
    setting = get_config().get("report", {}).get(
        "plotly_js", "https://cdn.plot.ly/plotly-2.35.0.min.js"
    )
    if setting and setting != "cdn":
        candidate = Path(setting).expanduser()
        if candidate.is_file():
            return f"<script>{candidate.read_text(encoding='utf-8')}</script>"
    return f'<script src="{setting or "https://cdn.plot.ly/plotly-2.35.0.min.js"}"></script>'


def _compact_number_list(values, decimals=3):
    """Return a compact JSON-friendly list: ints when integral, else rounded."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return []
    if np.all(np.isfinite(arr)) and np.all(np.abs(arr - np.round(arr)) < 1e-6):
        return np.round(arr).astype(int).tolist()
    finite = np.where(np.isfinite(arr), arr, 0.0)
    return np.round(finite, decimals).tolist()


def _compact_energy_list(values):
    return _compact_number_list(values, decimals=3)


def generate_peak_report(
    found_peaks,
    activities,
    dose_rates,
    energies,
    counts,
    output_path,
    title="Peak Review",
    sig_counts=None,
    bg_scaled=None,
    scale=1.0,
    unassigned_peaks=None,
    summary=None,
):
    """Generate an interactive HTML page for reviewing peak fits.

    Parameters
    ----------
    found_peaks : dict
        Fitted peaks dictionary (as returned by fit_peak loop).
    activities : dict
        Per-peak activity info (from calculate_activity_and_dose).
    dose_rates : dict
        Per-peak dose rates.
    energies : ndarray
        Energy array for the spectrum.
    counts : ndarray
        Net (background-subtracted) counts.
    output_path : str or Path
        Path to write the HTML file.
    title : str
        Page title.
    sig_counts : ndarray, optional
        Raw signal counts (for combined plot).
    bg_scaled : ndarray, optional
        Scaled background counts (for combined plot).
    scale : float
        Background scale factor.
    """
    peaks_data = []
    for name in sorted(found_peaks.keys(), key=lambda x: activities.get(x, {}).get("energy", 0)):
        pk = found_peaks[name]
        act = activities.get(name, {})
        popt = pk["peak_fit"]["popt"]
        mu, sigma, height = popt
        int_lims = pk["peak_fit"]["int_lims"]
        bkg_popt = pk.get("background", {}).get("popt", [0, 0])

        # Spectrum data around the peak: reference a slice of the overview
        # arrays instead of duplicating x/y for every peak in the HTML.
        pad = max(5 * abs(sigma), 20)
        mask = (energies >= int_lims[0] - pad) & (energies <= int_lims[1] + pad)
        _idx = np.flatnonzero(mask)
        spec_start = int(_idx[0]) if _idx.size else 0
        spec_end = int(_idx[-1]) + 1 if _idx.size else 0

        # Fit polygons are reconstructed in the browser from the Gaussian
        # parameters and the linear background parameters.
        x_fit = np.linspace(int_lims[0] - pad, int_lims[1] + pad, 200)
        xfit_lo = float(x_fit[0])
        xfit_hi = float(x_fit[-1])
        energy_val = round(mu, 2)
        bkg_slope = float(bkg_popt[0])
        bkg_level = float(bkg_slope * energy_val + bkg_popt[1])

        # Sideband regions for background estimation
        side_left = (mu - 6 * abs(sigma), mu - 3 * abs(sigma))
        side_right = (mu + 3 * abs(sigma), mu + 6 * abs(sigma))

        ratio = act.get("net_area", 0) / act.get("counting_net", 1) if act.get("counting_net", 0) > 0 else 0
        quality = act.get("quality", {})

        peaks_data.append({
            "name": name,
            "energy": round(mu, 2),
            "sigma": round(abs(sigma), 3),
            "height": round(height, 1),
            "net_area": round(act.get("net_area", 0), 1),
            "counting_net": round(act.get("counting_net", 0), 1),
            "ratio": round(ratio, 2),
            "significance": round(act.get("significance", 0), 1),
            "probability": round(act.get("probability", 0) * 100, 2),
            "activity": act.get("activity", 0),
            "activity_err": act.get("activity_err", 0),
            "dose": dose_rates.get(name, 0),
            "bkg_area": round(act.get("bkg_area", 0), 1),
            "chi2_red": round(act.get("chi2_red", 0), 2),
            "sigma_at_bound": act.get("sigma_at_bound", False),
            "quality": quality,
            "int_lims": [round(int_lims[0], 2), round(int_lims[1], 2)],
            "side_left": [round(side_left[0], 2), round(side_left[1], 2)],
            "side_right": [round(side_right[0], 2), round(side_right[1], 2)],
            "spec_start": spec_start,
            "spec_end": spec_end,
            "xfit_lo": round(xfit_lo, 4),
            "xfit_hi": round(xfit_hi, 4),
            "bkg_slope": round(bkg_slope, 8),
            "bkg_level": round(bkg_level, 3),
        })

    # Full spectrum data for overview
    overview = {
        "x": _compact_energy_list(energies),
        "y": _compact_number_list(counts, decimals=2),
    }

    # Combined signal+background data
    combined = None
    if sig_counts is not None and bg_scaled is not None:
        combined = {
            "x": _compact_energy_list(energies),
            "sig": _compact_number_list(sig_counts, decimals=2),
            "bg": _compact_number_list(bg_scaled, decimals=2),
        }

    html = _build_html(
        peaks_data, overview, combined, title,
        unassigned_peaks=unassigned_peaks, summary=summary,
    )
    Path(output_path).write_text(html, encoding="utf-8")
    return output_path


def _build_html(peaks_data, overview, combined, title, unassigned_peaks=None, summary=None):
    plotly_script_tag = _plotly_script_tag()
    _dumps = lambda obj: json.dumps(obj, separators=(",", ":"))
    peaks_json = _dumps(peaks_data)
    overview_json = _dumps(overview)
    combined_json = _dumps(combined) if combined else "null"
    unassigned_json = _dumps(unassigned_peaks or [])
    summary_json = _dumps(summary or {})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
{plotly_script_tag}
<style>
  :root {{
    --bg-primary: #1a1a2e;
    --bg-secondary: #16213e;
    --bg-tertiary: #0f3460;
    --bg-hover: #1a3a5e;
    --bg-active: #0f3460;
    --bg-failed: #2a1a1a;
    --bg-failed-hover: #3a2a2a;
    --text-primary: #e0e0e0;
    --text-secondary: #888;
    --text-accent: #e94560;
    --text-ok: #4ecca3;
    --border: #0f3460;
    --grid: #2a2a4e;
    --plot-bg: #1a1a2e;
    --fill-integration: rgba(78,204,163,0.10);
    --fill-sideband: rgba(255,165,0,0.1);
    --line-integration: #4ecca3;
    --line-sideband: #ffa500;
    --line-background: #ffe066;
    --legend-bg: rgba(0,0,0,0.3);
    --trace-signal: #4fc3f7;
    --trace-fit: #4ecca3;
    --trace-fail: #666;
  }}
  .light {{
    --bg-primary: #f5f5f5;
    --bg-secondary: #ffffff;
    --bg-tertiary: #e0e0e0;
    --bg-hover: #e8e8e8;
    --bg-active: #d0d0d0;
    --bg-failed: #ffe0e0;
    --bg-failed-hover: #ffd0d0;
    --text-primary: #222222;
    --text-secondary: #666666;
    --text-accent: #c0392b;
    --text-ok: #27ae60;
    --border: #cccccc;
    --grid: #e0e0e0;
    --plot-bg: #ffffff;
    --fill-integration: rgba(39,174,96,0.12);
    --fill-sideband: rgba(211,84,0,0.1);
    --line-integration: #27ae60;
    --line-sideband: #d35400;
    --line-background: #a97400;
    --legend-bg: rgba(255,255,255,0.8);
    --trace-signal: #2980b9;
    --trace-fit: #27ae60;
    --trace-fail: #999;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: var(--bg-primary); color: var(--text-primary); overflow: hidden;
         display: flex; flex-direction: column; height: 100vh; }}
  .header, .tabs, .toggle-bar, .nav {{ flex: 0 0 auto; }}
  .view {{ flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }}
  .header {{ background: var(--bg-secondary); padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 16px; }}
  .header h1 {{ font-size: 1.4em; color: var(--text-accent); flex: 1; }}
  .header .subtitle {{ font-size: 0.85em; color: var(--text-secondary); margin-top: 4px; }}
  .tabs {{ display: flex; gap: 0; background: var(--bg-secondary); border-bottom: 1px solid var(--border); padding: 0 24px; }}
  .tab {{ padding: 10px 20px; cursor: pointer; color: var(--text-secondary); border-bottom: 2px solid transparent;
          font-size: 0.9em; transition: all 0.2s; }}
  .tab:hover {{ color: var(--text-primary); }}
  .tab.active {{ color: var(--text-accent); border-bottom-color: var(--text-accent); }}
  .container {{ flex: 1 1 auto; min-height: 0; display: flex; overflow: hidden; }}
  .sidebar {{ width: 470px; min-width: 240px; max-width: 70vw; background: var(--bg-secondary);
              border-right: 1px solid var(--border); overflow: auto; resize: horizontal;
              flex: 0 0 auto; }}
  .main {{ flex: 1 1 0; min-width: 0; display: flex; flex-direction: column; overflow: hidden; }}
  .plot-area {{ flex: 1; padding: 12px; overflow: hidden; }}
  #peakPlot, #overviewPlot, #combinedPlot {{ width: 100%; height: 100%; }}
  .info-bar {{ background: var(--bg-secondary); border-top: 1px solid var(--border); padding: 10px 20px;
               display: flex; gap: 24px; flex-wrap: wrap; font-size: 0.9em;
               flex: 0 0 auto; max-height: 32vh; overflow-y: auto; }}
  .info-bar .item {{ display: flex; gap: 6px; }}
  .info-bar .label {{ color: var(--text-secondary); }}
  .info-bar .value {{ color: var(--text-accent); font-weight: 600; }}
  .info-bar .ok {{ color: var(--text-ok); }}
  .info-bar .fail {{ color: var(--text-accent); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.78em; }}
  #summaryTable {{ width: auto; min-width: 100%; }}
  th {{ position: sticky; top: 0; background: var(--bg-tertiary); color: var(--text-primary); padding: 6px 6px;
        text-align: left; cursor: pointer; user-select: none; white-space: nowrap; z-index: 1; }}
  th:hover {{ background: #1a4a8a; }}
  th .arrow {{ font-size: 0.7em; margin-left: 3px; }}
  table.report-table th .sort-arrow {{ font-size: 0.7em; margin-left: 3px; }}
  table.report-table th.sortable-ready {{ cursor: pointer; user-select: none; }}
  table.report-table th.sortable-ready:hover {{ background: var(--bg-hover); }}
  td {{ padding: 6px 6px; border-bottom: 1px solid var(--bg-primary); white-space: nowrap; }}
  tr {{ cursor: pointer; }}
  tr:hover {{ background: var(--bg-hover); }}
  tr.active {{ background: var(--bg-active); border-left: 3px solid var(--text-accent); }}
  .nav {{ display: flex; gap: 8px; padding: 8px 12px; background: var(--bg-secondary); border-bottom: 1px solid var(--border); }}
  .nav button {{ background: var(--bg-tertiary); color: var(--text-primary); border: 1px solid #1a4a8a; padding: 6px 14px;
                border-radius: 4px; cursor: pointer; font-size: 0.85em; }}
  .nav button:hover {{ background: #1a4a8a; }}
  .nav .counter {{ padding: 6px 12px; color: var(--text-secondary); font-size: 0.85em; }}
  .hidden {{ display: none !important; }}
  tr.failed {{ background: var(--bg-failed); opacity: 0.5; }}
  tr.failed:hover {{ background: var(--bg-failed-hover); }}
  .toggle-bar {{ display: flex; gap: 16px; align-items: center; padding: 6px 24px;
                 background: var(--bg-secondary); border-bottom: 1px solid var(--border); font-size: 0.85em; }}
  .toggle-bar label {{ color: var(--text-secondary); cursor: pointer; display: flex; align-items: center; gap: 4px; }}
  .toggle-bar input[type=checkbox] {{ accent-color: var(--text-accent); }}
  .header-actions {{ margin-left: auto; display: flex; gap: 8px; align-items: center; }}
  .rebin-control {{ display: flex; align-items: center; gap: 4px; font-size: 0.85em; color: var(--text-secondary); }}
  .rebin-control input {{ width: 52px; background: var(--bg-tertiary); color: var(--text-primary);
                         border: 1px solid var(--border); border-radius: 4px; padding: 5px 6px; font-size: 0.9em; }}
  .theme-toggle {{ background: var(--bg-tertiary); color: var(--text-primary); border: 1px solid var(--border);
                   padding: 6px 14px; border-radius: 4px; cursor: pointer; font-size: 0.85em; }}
  .theme-toggle:hover {{ background: var(--bg-hover); }}
  .unassigned-panel {{ border-top: 2px solid var(--border); margin-top: 12px; }}
  .unassigned-panel h3 {{ font-size: 0.85em; color: var(--text-accent); padding: 8px 8px 4px; }}
  .unassigned-panel td {{ white-space: normal; font-size: 0.95em; }}
  .report-body {{ flex: 1 1 auto; min-height: 0; overflow: auto; padding: 20px 28px; }}
  .report-body h2 {{ color: var(--text-accent); font-size: 1.05em; margin: 18px 0 8px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
  .report-body h2:first-child {{ margin-top: 0; }}
  .report-grid {{ display: grid; grid-template-columns: max-content 1fr; gap: 3px 14px; font-size: 0.86em; }}
  .report-grid .k {{ color: var(--text-secondary); }}
  .report-table {{ width: auto; min-width: 50%; font-size: 0.84em; }}
  .report-table th {{ background: var(--bg-tertiary); position: static; }}
  .report-table td, .report-table th {{ white-space: nowrap; }}
  .report-note {{ font-size: 0.84em; color: var(--text-secondary); white-space: pre-wrap; }}
  .report-ok {{ color: var(--text-ok); font-weight: 600; }}
  .report-fail {{ color: var(--text-accent); font-weight: 600; }}
  .report-summary-box {{ display: inline-block; margin-top: 8px; padding: 8px 12px; border: 1px solid var(--border); border-radius: 4px; background: var(--bg-secondary); font-size: 0.9em; }}
  details.report-fold {{ margin: 18px 0 8px; }}
  details.report-fold > summary {{ color: var(--text-accent); font-size: 1.05em; cursor: pointer; border-bottom: 1px solid var(--border); padding-bottom: 4px; user-select: none; }}
  details.report-fold > summary::marker {{ content: ''; }}
  details.report-fold > summary::before {{ content: '▸ '; }}
  details.report-fold[open] > summary::before {{ content: '▾ '; }}
  details.report-fold[open] > summary {{ margin-bottom: 8px; }}
  .peak-link {{ color: var(--text-accent); text-decoration: underline; cursor: pointer; }}
  .clickable-row {{ cursor: pointer; }}
  .clickable-row:hover {{ background: var(--bg-hover); }}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>{title}</h1>
    <div class="subtitle" id="subtitle"></div>
  </div>
  <div class="header-actions">
    <label class="rebin-control" title="Sum adjacent channels into bins of this width (Overview and Signal + Background views)">
      Rebin <input type="number" id="rebinFactor" min="1" max="64" step="1" value="1" onchange="setRebin()">
    </label>
    <button class="theme-toggle" id="scaleToggle" onclick="toggleScale()">Y: Log</button>
    <button class="theme-toggle" onclick="toggleTheme()">Light / Dark</button>
  </div>
</div>
<div class="tabs">
  <div class="tab active" data-view="overview" onclick="switchView('overview')">Overview (Net)</div>
  <div class="tab" data-view="combined" onclick="switchView('combined')">Signal + Background</div>
  <div class="tab" data-view="peaks" onclick="switchView('peaks')">Individual Peaks</div>
  <div class="tab" data-view="report" onclick="switchView('report')">Report</div>
</div>

<div id="overviewView" class="view">
  <div class="toggle-bar">
    <label><input type="checkbox" id="showFailed" checked onchange="toggleFailed()"> Show failed peaks</label>
    <label><input type="checkbox" id="showOverviewPeaks" onchange="toggleOverviewPeaks()"> Show all peak fits</label>
    <label><input type="checkbox" id="showMissingOverview" onchange="toggleMissingOverview()"> Show missing expected lines</label>
  </div>
  <div style="flex:1 1 auto; min-height:0; padding: 12px;">
    <div id="overviewPlot" style="width:100%; height:100%;"></div>
  </div>
</div>

<div id="combinedView" class="view hidden">
  <div class="toggle-bar">
    <label><input type="checkbox" id="showCombinedPeaks" onchange="toggleCombinedPeaks()"> Show all peak fits</label>
    <label><input type="checkbox" id="showMissingCombined" onchange="toggleMissingCombined()"> Show missing expected lines</label>
    <label><input type="checkbox" id="showUnassignedCombined" checked onchange="toggleUnassignedCombined()"> Show unassigned peaks</label>
  </div>
  <div style="flex:1 1 auto; min-height:0; padding: 12px;">
    <div id="combinedPlot" style="width:100%; height:100%;"></div>
  </div>
</div>

<div id="reportView" class="view hidden">
  <div class="report-body" id="reportBody"></div>
</div>

<div id="peaksView" class="view hidden">
  <div class="container">
    <div class="sidebar">
      <table id="summaryTable">
        <thead>
          <tr>
            <th data-col="name">Isotope <span class="arrow"></span></th>
            <th data-col="energy">E (keV) <span class="arrow"></span></th>
            <th data-col="significance">Signif <span class="arrow"></span></th>
            <th data-col="ratio">F/C <span class="arrow"></span></th>
            <th data-col="chi2">χ² <span class="arrow"></span></th>
            <th data-col="quality">Qual <span class="arrow"></span></th>
            <th data-col="activity">Bq <span class="arrow"></span></th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
      <div class="unassigned-panel" id="unassignedPanel">
        <h3>Unassigned significant peaks</h3>
        <table>
          <thead>
            <tr><th>E (keV)</th><th>Signif</th><th>Candidate(s)</th></tr>
          </thead>
          <tbody id="unassignedBody"></tbody>
        </table>
      </div>
    </div>
    <div class="main">
      <div class="nav">
        <button onclick="navigate(-1)">&larr; Prev</button>
        <span class="counter" id="navCounter"></span>
        <button onclick="navigate(1)">Next &rarr;</button>
      </div>
      <div class="plot-area">
        <div id="peakPlot"></div>
      </div>
      <div class="info-bar" id="infoBar"></div>
    </div>
  </div>
</div>

<script>
const PEAKS = {peaks_json};
const OVERVIEW = {overview_json};
const COMBINED = {combined_json};
const UNASSIGNED = {unassigned_json};
const REPORT = {summary_json};
let currentIdx = 0;
let currentMode = 'peak';
let currentUnassignedIdx = 0;
let sortCol = 'energy';
let sortAsc = true;
let overviewDrawn = false;
let combinedDrawn = false;
let isDark = true;
let showAllOverviewPeaks = false;
let showAllCombinedPeaks = false;
let yScale = 'log';
let rebinFactor = 1;
let showMissingExpectedOnly = false;
let showMissingOverview = false;
let showMissingCombined = false;
let showUnassignedCombined = true;

function toggleTheme() {{
  isDark = !isDark;
  document.body.classList.toggle('light', !isDark);
  // Redraw active plots with new colors
  if (isDark) {{
    document.body.style.removeProperty('background');
  }}
  const activeView = document.querySelector('.tab.active').dataset.view;
  if (activeView === 'overview') {{
    overviewDrawn = false;
    drawOverview();
  }} else if (activeView === 'combined') {{
    combinedDrawn = false;
    drawCombined();
  }} else if (activeView === 'peaks') {{
    _redrawPeaksView();
  }}
}}

function toggleScale() {{
  yScale = yScale === 'log' ? 'linear' : 'log';
  document.getElementById('scaleToggle').textContent =
    'Y: ' + (yScale === 'log' ? 'Log' : 'Linear');
  const activeView = document.querySelector('.tab.active').dataset.view;
  if (activeView === 'overview') {{
    drawOverviewFiltered(document.getElementById('showFailed').checked);
  }} else if (activeView === 'combined') {{
    drawCombined();
  }} else if (activeView === 'peaks') {{
    _redrawPeaksView();
  }}
}}

function _redrawPeaksView() {{
  if (currentMode === 'unassigned' && UNASSIGNED.length) {{
    previewUnassigned(currentUnassignedIdx);
  }} else {{
    selectPeak(currentIdx);
  }}
}}

function setRebin() {{
  let v = parseInt(document.getElementById('rebinFactor').value, 10);
  if (!isFinite(v) || v < 1) v = 1;
  if (v > 64) v = 64;
  document.getElementById('rebinFactor').value = v;
  rebinFactor = v;
  const activeView = document.querySelector('.tab.active').dataset.view;
  if (activeView === 'overview') {{
    drawOverviewFiltered(document.getElementById('showFailed').checked);
  }} else if (activeView === 'combined') {{
    drawCombined();
  }} else if (activeView === 'peaks') {{
    _redrawPeaksView();
  }}
}}

function toggleExpectedLines(cb) {{
  showMissingExpectedOnly = !!cb.checked;
  document.querySelectorAll('#expectedLinesTable tr.el-row').forEach(tr => {{
    tr.classList.toggle('hidden', showMissingExpectedOnly && !tr.classList.contains('status-missing'));
  }});
}}

function toggleMissingOverview() {{
  showMissingOverview = document.getElementById('showMissingOverview').checked;
  drawOverviewFiltered(document.getElementById('showFailed').checked);
}}

function toggleMissingCombined() {{
  showMissingCombined = document.getElementById('showMissingCombined').checked;
  if (combinedDrawn && COMBINED) drawCombined();
}}

function toggleUnassignedCombined() {{
  showUnassignedCombined = document.getElementById('showUnassignedCombined').checked;
  if (combinedDrawn && COMBINED) drawCombined();
}}

// Sum adjacent channels into bins of `factor` channels. Returns bin-centre
// energies and one summed array per input array.
function rebinData(xs, ysList, factor) {{
  if (factor <= 1) return {{ x: xs, ys: ysList }};
  const n = xs.length;
  const rx = [], rys = ysList.map(() => []);
  for (let i = 0; i < n; i += factor) {{
    const end = Math.min(i + factor, n);
    let sx = 0;
    for (let j = i; j < end; j++) sx += xs[j];
    rx.push(sx / (end - i));
    ysList.forEach((ys, k) => {{
      let s = 0;
      for (let j = i; j < end; j++) s += ys[j];
      rys[k].push(s);
    }});
  }}
  return {{ x: rx, ys: rys }};
}}

function getPlotColors() {{
  const s = getComputedStyle(document.body);
  return {{
    bg: s.getPropertyValue('--plot-bg').trim(),
    grid: s.getPropertyValue('--grid').trim(),
    text: s.getPropertyValue('--text-primary').trim(),
    signal: s.getPropertyValue('--trace-signal').trim(),
    fit: s.getPropertyValue('--trace-fit').trim(),
    fail: s.getPropertyValue('--trace-fail').trim(),
    accent: s.getPropertyValue('--text-accent').trim(),
    ok: s.getPropertyValue('--text-ok').trim(),
    fillIntegration: s.getPropertyValue('--fill-integration').trim(),
    fillSideband: s.getPropertyValue('--fill-sideband').trim(),
    lineIntegration: s.getPropertyValue('--line-integration').trim(),
    lineSideband: s.getPropertyValue('--line-sideband').trim(),
    lineBackground: s.getPropertyValue('--line-background').trim(),
    legendBg: s.getPropertyValue('--legend-bg').trim(),
  }};
}}

function switchView(view) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.view === view));
  document.getElementById('overviewView').classList.toggle('hidden', view !== 'overview');
  document.getElementById('combinedView').classList.toggle('hidden', view !== 'combined');
  document.getElementById('peaksView').classList.toggle('hidden', view !== 'peaks');
  document.getElementById('reportView').classList.toggle('hidden', view !== 'report');
  if (view === 'overview' && !overviewDrawn) {{
    drawOverview();
    overviewDrawn = true;
  }}
  if (view === 'combined' && !combinedDrawn) {{
    drawCombined();
    combinedDrawn = true;
  }}
  if (view === 'peaks') {{
    setTimeout(() => Plotly.Plots.resize('peakPlot'), 50);
  }}
  if (view === 'report') {{
    renderReport();
  }}
}}

function ensurePeakArrays(p) {{
  if (p.x_fit) return p;
  const mu = p.energy;
  const sig = Math.abs(p.sigma) || 1e-6;
  const h = p.height || 0;
  const x0 = p.xfit_lo != null ? p.xfit_lo : (p.int_lims[0] - Math.max(5 * sig, 20));
  const x1 = p.xfit_hi != null ? p.xfit_hi : (p.int_lims[1] + Math.max(5 * sig, 20));
  const n = 200;
  const xs = new Array(n);
  for (let i = 0; i < n; i++) xs[i] = x0 + (x1 - x0) * i / (n - 1);
  p.x_fit = xs;
  p.y_fit = xs.map(x => h * Math.exp(-0.5 * Math.pow((x - mu) / sig, 2)));
  const slope = p.bkg_slope || 0;
  const level = p.bkg_level || 0;
  p.y_bkg = xs.map(x => level + slope * (x - mu));
  const s0 = p.spec_start != null ? p.spec_start : 0;
  const s1 = p.spec_end != null ? p.spec_end : 0;
  p.x_spec = OVERVIEW.x.slice(s0, s1);
  p.y_spec = OVERVIEW.y.slice(s0, s1);
  return p;
}}

function drawOverview() {{
  drawOverviewFiltered(true);
}}

function drawOverviewFiltered(showFailed) {{
  const c = getPlotColors();
  const isLog = yScale === 'log';
  const rb = rebinData(OVERVIEW.x, [OVERVIEW.y], rebinFactor);
  const ovX = rb.x, ovY = rb.ys[0];
  // Filter to positive counts for log scale; keep everything for linear
  const posIdx = [];
  for (let i = 0; i < ovY.length; i++) {{
    if (!isLog || ovY[i] > 0) posIdx.push(i);
  }}
  const xPos = posIdx.map(i => ovX[i]);
  const yPos = posIdx.map(i => ovY[i]);

  const yMax = Math.max(...yPos);
  const yMin = Math.min(...yPos);

  const dataTrace = {{
    x: xPos, y: yPos,
    mode: 'lines', name: 'Net counts',
    line: {{ color: c.signal, width: 1, shape: 'hvh' }},
    hovertemplate: 'Energy: %{{x:.2f}} keV<br>Counts: %{{y}}<extra></extra>',
  }};

  // Mark unassigned significant peaks in the overview
  const unassignedTrace = UNASSIGNED.length ? {{
    x: UNASSIGNED.map(p => p.energy),
    y: UNASSIGNED.map(p => {{
      let best = 0, bestD = Infinity;
      for (let i = 0; i < ovX.length; i++) {{
        const d = Math.abs(ovX[i] - p.energy);
        if (d < bestD) {{ bestD = d; best = ovY[i]; }}
      }}
      return Math.max(best, 1);
    }}),
    mode: 'markers', name: 'Unassigned peaks',
    marker: {{ color: '#ff9800', size: 9, symbol: 'triangle-up', line: {{ color: '#fff', width: 0.5 }} }},
    text: UNASSIGNED.map(p => {{
      const parts = [];
      const xr = p.xray_candidates || [];
      if (xr.length) parts.push('X-ray: ' + xr.slice(0, 3).map(x =>
        `${{x.name}} (${{x.line_energy}} keV, ${{x.confidence}})`).join(', '));
      if (p.natural_background) parts.push('natural background: ' + p.natural_background);
      const cs = (p.candidates || []).slice(0, 3).map(c => `${{c.isotope}} (${{c.line_energy}} keV, ${{c.confidence}})`).join(', ');
      if (cs) parts.push(cs);
      return `Unassigned ${{p.energy}} keV (${{p.significance}}σ): ${{parts.join(' | ') || 'no match'}}`;
    }}),
    hovertemplate: '%{{text}}<extra></extra>',
  }} : null;

  // Fit traces: full model (Gauss + linear local background), like the individual peak view
  // Passed in green, failed in dim
  const fitTraces = PEAKS.filter(p => showFailed || (p.quality && p.quality.pass)).map((p, i) => {{
    const passed = p.quality && p.quality.pass;
    const yTotal = p.y_fit.map((v, j) => (v + (p.y_bkg[j] || 0)) * rebinFactor);
    return {{
      x: p.x_fit, y: yTotal,
      mode: 'lines', name: p.name + (passed ? '' : ' [FAIL]') + ' (' + p.energy.toFixed(1) + ' keV)',
      line: {{ color: passed ? c.fit : c.fail, width: passed ? 1.5 : 1, dash: passed ? 'solid' : 'dot' }},
      visible: showAllOverviewPeaks ? true : 'legendonly',
    }};
  }});

  // Annotations: only for passed peaks (or all if showFailed)
  const visiblePeaks = PEAKS.filter(p => showFailed || (p.quality && p.quality.pass));
  const annotations = visiblePeaks.map(p => ({{
    x: p.energy, y: (p.height + (p.y_bkg[Math.floor(p.y_bkg.length / 2)] || 0)) * rebinFactor,
    text: p.name.replace('_', '-') + ((p.quality && !p.quality.pass) ? ' [FAIL]' : ''),
    showarrow: true, arrowhead: 2, arrowsize: 0.8, arrowwidth: 1,
    ax: 0, ay: -30 - Math.random() * 20,
    font: {{ size: 9, color: (p.quality && p.quality.pass) ? c.ok : c.accent }},
    bgcolor: c.legendBg, borderpad: 2,
  }}));

  // Vertical lines: green for passed, dim for failed, purple for missing expected lines
  const missingExpected = showMissingOverview
    ? (REPORT.expected_lines || []).filter(e => e.status === 'missing')
    : [];
  const shapes = visiblePeaks.map(p => ({{
    type: 'line', x0: p.energy, x1: p.energy, y0: 0, y1: 1,
    yref: 'paper', line: {{ color: (p.quality && p.quality.pass) ? c.ok : '#555',
                            width: (p.quality && p.quality.pass) ? 0.5 : 0.3, dash: 'dot' }},
  }})).concat(missingExpected.map(e => ({{
    type: 'line', x0: e.energy, x1: e.energy, y0: 0, y1: 1,
    yref: 'paper', line: {{ color: '#c792ea', width: 0.8, dash: 'dot' }},
  }})));

  const missingTrace = missingExpected.length ? {{
    x: missingExpected.map(e => e.energy),
    y: missingExpected.map(() => isLog ? yMax * 0.7 : yMax * 0.95),
    mode: 'markers', name: 'Missing expected lines',
    marker: {{ color: '#c792ea', size: 18, symbol: 'line-ns-open', line: {{ width: 1, color: '#c792ea' }} }},
    text: missingExpected.map(e =>
      `Missing: ${{e.isotope}} ${{e.key}} @ ${{e.energy.toFixed(2)}} keV` +
      (e.retry_attempted ? ' — fit tried, not significant' : ' — not fitted')),
    hovertemplate: '%{{text}}<extra></extra>',
  }} : null;

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: rebinFactor > 1 ? `Counts / bin (${{rebinFactor}} ch)` : 'Counts',
              gridcolor: c.grid, zeroline: false, type: yScale,
              range: isLog
                ? [Math.log10(Math.max(1, yMin * 0.5)), Math.log10(yMax * 3)]
                : [Math.min(0, yMin * 1.1), yMax * 1.1] }},
    title: {{ text: 'Spectrum Overview — click legend to show/hide fits', font: {{ size: 14, color: c.accent }} }},
    shapes: shapes,
    annotations: annotations,
    legend: {{ x: 1.02, y: 1, font: {{ size: 9 }} }},
  }};

  const traces = [dataTrace, ...fitTraces];
  if (unassignedTrace) traces.push(unassignedTrace);
  if (missingTrace) traces.push(missingTrace);
  Plotly.newPlot('overviewPlot', traces, layout, {{ responsive: true }});
}}

function drawCombined() {{
  if (!COMBINED) return;
  const c = getPlotColors();
  const isLog = yScale === 'log';
  const rb = rebinData(COMBINED.x, [COMBINED.sig, COMBINED.bg], rebinFactor);
  const cbX = rb.x, cbSig = rb.ys[0], cbBg = rb.ys[1];

  // Filter to positive counts for log scale; keep everything for linear
  const posIdx = [];
  for (let i = 0; i < cbSig.length; i++) {{
    if (!isLog || cbSig[i] > 0 || cbBg[i] > 0) posIdx.push(i);
  }}
  const xPos = posIdx.map(i => cbX[i]);
  const sigPos = posIdx.map(i => cbSig[i]);
  const bgPos = posIdx.map(i => cbBg[i]);

  const allVals = isLog ? [...sigPos, ...bgPos].filter(v => v > 0) : [...sigPos, ...bgPos];
  const yMax = Math.max(...allVals);
  const yMin = Math.min(...allVals);

  const sigTrace = {{
    x: xPos, y: sigPos,
    mode: 'lines', name: 'Signal',
    line: {{ color: c.signal, width: 1, shape: 'hvh' }},
    hovertemplate: 'Energy: %{{x:.2f}} keV<br>Signal: %{{y}}<extra></extra>',
  }};

  const bgTrace = {{
    x: xPos, y: bgPos,
    mode: 'lines', name: 'Background (scaled)',
    line: {{ color: '#ff9800', width: 1, shape: 'hvh' }},
    hovertemplate: 'Energy: %{{x:.2f}} keV<br>Background: %{{y}}<extra></extra>',
  }};

  // Fit traces: shifted up by background level, passed in green, failed in dim
  const fitTraces = PEAKS.filter(p => p.quality && p.quality.pass).map((p, i) => {{
    // Find the background offset at the peak center (from the net-fit background line)
    const bkgAtCenter = p.y_bkg[Math.floor(p.y_bkg.length / 2)] || 0;
    // The net fit is p.y_fit; to show on raw spectrum, we need to add the average background level
    // We use the sideband average as the background offset
    const sideLeftVals = [];
    const sideRightVals = [];
    for (let j = 0; j < COMBINED.x.length; j++) {{
      const e = COMBINED.x[j];
      if (e >= p.side_left[0] && e <= p.side_left[1]) sideLeftVals.push(COMBINED.sig[j]);
      if (e >= p.side_right[0] && e <= p.side_right[1]) sideRightVals.push(COMBINED.sig[j]);
    }}
    const avgBkg = (sideLeftVals.length && sideRightVals.length)
      ? (sideLeftVals.reduce((a,b)=>a+b,0)/sideLeftVals.length + sideRightVals.reduce((a,b)=>a+b,0)/sideRightVals.length) / 2
      : 0;
    // Full model: Gauss + linear local background, offset so the background
    // baseline matches the raw signal level (avgBkg from raw signal sidebands).
    const bkgMid = p.y_bkg[Math.floor(p.y_bkg.length / 2)] || 0;
    return {{
      x: p.x_fit, y: p.y_fit.map((v, j) => (v + (p.y_bkg[j] || 0) + (avgBkg - bkgMid)) * rebinFactor),
      mode: 'lines', name: p.name + ' (' + p.energy.toFixed(1) + ' keV)',
      line: {{ color: c.fit, width: 1.5 }},
      visible: showAllCombinedPeaks ? true : 'legendonly',
    }};
  }});

  const annotations = PEAKS.filter(p => p.quality && p.quality.pass).map(p => {{
    const sideLeftVals = [];
    const sideRightVals = [];
    for (let j = 0; j < COMBINED.x.length; j++) {{
      const e = COMBINED.x[j];
      if (e >= p.side_left[0] && e <= p.side_left[1]) sideLeftVals.push(COMBINED.sig[j]);
      if (e >= p.side_right[0] && e <= p.side_right[1]) sideRightVals.push(COMBINED.sig[j]);
    }}
    const avgBkg = (sideLeftVals.length && sideRightVals.length)
      ? (sideLeftVals.reduce((a,b)=>a+b,0)/sideLeftVals.length + sideRightVals.reduce((a,b)=>a+b,0)/sideRightVals.length) / 2
      : 0;
    return {{
      x: p.energy, y: (p.height + avgBkg) * rebinFactor,
      text: p.name.replace('_', '-') + ' ' + p.energy.toFixed(1),
      showarrow: true, arrowhead: 2, arrowsize: 0.8, arrowwidth: 1,
      ax: 0, ay: -30 - Math.random() * 20,
      font: {{ size: 9, color: c.ok }},
      bgcolor: c.legendBg, borderpad: 2,
    }};
  }});

  const missingExpectedCb = showMissingCombined
    ? (REPORT.expected_lines || []).filter(e => e.status === 'missing')
    : [];
  const shapes = PEAKS.filter(p => p.quality && p.quality.pass).map(p => ({{
    type: 'line', x0: p.energy, x1: p.energy, y0: 0, y1: 1,
    yref: 'paper', line: {{ color: c.ok, width: 0.5, dash: 'dot' }},
  }})).concat(missingExpectedCb.map(e => ({{
    type: 'line', x0: e.energy, x1: e.energy, y0: 0, y1: 1,
    yref: 'paper', line: {{ color: '#c792ea', width: 0.8, dash: 'dot' }},
  }})));

  const missingTraceCb = missingExpectedCb.length ? {{
    x: missingExpectedCb.map(e => e.energy),
    y: missingExpectedCb.map(() => isLog ? yMax * 0.7 : yMax * 0.95),
    mode: 'markers', name: 'Missing expected lines',
    marker: {{ color: '#c792ea', size: 18, symbol: 'line-ns-open', line: {{ width: 1, color: '#c792ea' }} }},
    text: missingExpectedCb.map(e =>
      `Missing: ${{e.isotope}} ${{e.key}} @ ${{e.energy.toFixed(2)}} keV` +
      (e.retry_attempted ? ' — fit tried, not significant' : ' — not fitted')),
    hovertemplate: '%{{text}}<extra></extra>',
  }} : null;

  const unassignedTraceCb = (showUnassignedCombined && UNASSIGNED.length) ? {{
    x: UNASSIGNED.map(p => p.energy),
    y: UNASSIGNED.map(p => {{
      let best = 0, bestD = Infinity;
      for (let i = 0; i < cbX.length; i++) {{
        const d = Math.abs(cbX[i] - p.energy);
        if (d < bestD) {{ bestD = d; best = cbSig[i]; }}
      }}
      return Math.max(best, 1);
    }}),
    mode: 'markers', name: 'Unassigned peaks',
    marker: {{ color: '#ff9800', size: 9, symbol: 'triangle-up', line: {{ color: '#fff', width: 0.5 }} }},
    text: UNASSIGNED.map(p => {{
      const parts = [];
      const xr = p.xray_candidates || [];
      if (xr.length) parts.push('X-ray: ' + xr.slice(0, 3).map(x =>
        `${{x.name}} (${{x.line_energy}} keV, ${{x.confidence}})`).join(', '));
      if (p.natural_background) parts.push('natural background: ' + p.natural_background);
      const cs = (p.candidates || []).slice(0, 3).map(c => `${{c.isotope}} (${{c.line_energy}} keV, ${{c.confidence}})`).join(', ');
      if (cs) parts.push(cs);
      return `Unassigned ${{p.energy}} keV (${{p.significance}}σ): ${{parts.join(' | ') || 'no match'}}`;
    }}),
    hovertemplate: '%{{text}}<extra></extra>',
  }} : null;

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: rebinFactor > 1 ? `Counts / bin (${{rebinFactor}} ch)` : 'Counts',
              gridcolor: c.grid, zeroline: false, type: yScale,
              range: isLog
                ? [Math.log10(Math.max(1, yMin * 0.5)), Math.log10(yMax * 3)]
                : [Math.min(0, yMin * 1.1), yMax * 1.1] }},
    title: {{ text: 'Signal + Background (scaled) — fits offset by sideband average', font: {{ size: 14, color: c.accent }} }},
    shapes: shapes,
    annotations: annotations,
    legend: {{ x: 1.02, y: 1, font: {{ size: 9 }} }},
  }};

  const tracesCb = [sigTrace, bgTrace, ...fitTraces];
  if (unassignedTraceCb) tracesCb.push(unassignedTraceCb);
  if (missingTraceCb) tracesCb.push(missingTraceCb);
  Plotly.newPlot('combinedPlot', tracesCb, layout, {{ responsive: true }});
}}

function renderUnassigned() {{
  const tbody = document.getElementById('unassignedBody');
  if (!UNASSIGNED.length) {{
    tbody.innerHTML = '<tr><td colspan="3" style="color:var(--text-secondary)">None</td></tr>';
    return;
  }}
  tbody.innerHTML = UNASSIGNED.map((p, i) => {{
    let candStr = '';
    const xr = p.xray_candidates || [];
    if (xr.length) {{
      candStr += '<span style="color:var(--text-ok)">X-ray fluorescence: ' +
        xr.slice(0, 3).map(x =>
          `${{x.name}} (${{x.line_energy.toFixed(2)}} keV, ${{x.confidence}}` +
          (x.n_corroborating ? `, ${{x.n_corroborating}}/${{x.n_expected}} co-lines` : '') +
          ')').join('; ') + '</span>';
    }}
    if (p.natural_background) {{
      candStr += (candStr ? '<br>' : '') + 'natural background: ' + p.natural_background;
    }} else {{
      const cs = p.candidates || [];
      if (cs.length) {{
        const gammaStr = cs.slice(0, 3).map(c =>
          `${{c.isotope}} @ ${{c.line_energy.toFixed(2)}} keV ` +
          `(p=${{c.probability.toFixed(2)}}, ${{c.confidence}}, ` +
          `${{c.n_corroborating}}/${{c.n_expected}} co-lines)`).join('<br>');
        candStr += (candStr ? '<br>' : '') + gammaStr;
      }} else if (!candStr) {{
        candStr = 'no gamma-table match';
      }}
    }}
    const active = (currentMode === 'unassigned' && currentUnassignedIdx === i) ? ' active' : '';
    return `<tr class="clickable-row${{active}}" data-uidx="${{i}}" onclick="previewUnassigned(${{i}})" title="Click to preview this peak">
      <td>${{p.energy.toFixed(2)}}</td><td>${{p.significance.toFixed(1)}}σ</td><td>${{candStr}}</td></tr>`;
  }}).join('');
}}

function _esc(v) {{
  return String(v == null ? '' : v)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}}

function _peakLink(name) {{
  return `<a href="#" class="peak-link" data-peak="${{_esc(name)}}" ` +
    `onclick="event.preventDefault();event.stopPropagation();selectPeakByName(this.dataset.peak)">${{_esc(name)}}</a>`;
}}

function _peakLinks(names) {{
  return (names || []).map(_peakLink).join(', ');
}}

function selectPeakByName(name) {{
  const idx = PEAKS.findIndex(p => p.name === name);
  if (idx < 0) return;
  switchView('peaks');
  selectPeak(idx);
}}

function _fmtSci(v) {{
  if (v == null || !isFinite(v)) return '—';
  if (v === 0) return '0';
  return (v >= 1000 || v < 0.01) ? v.toExponential(2) : v.toPrecision(3);
}}

function _fmtHalfLife(s) {{
  if (!s) return 'n/a';
  const d = s / 86400;
  if (d < 1) return (s / 3600).toFixed(1) + ' h';
  if (d < 36525) return d.toFixed(1) + ' d';
  return (d / 365.25).toFixed(1) + ' y';
}}

function renderReport() {{
  const el = document.getElementById('reportBody');
  const R = REPORT || {{}};
  let html = '';

  // Measurement info
  html += '<h2>Measurement</h2><div class="report-grid">';
  const kv = (k, v) => {{ html += `<div class="k">${{_esc(k)}}</div><div>${{v}}</div>`; }};
  if (R.folder) kv('Folder', _esc(R.folder_display || R.folder));
  if (R.signal_file) kv('Signal', _esc(R.signal_file));
  if (R.background_file) {{
    kv('Background', _esc(R.background_file) + (R.background_auto ? ' (auto-selected' + (R.background_info ? ': ' + _esc(R.background_info) : '') + ')' : ''));
  }}
  if (R.detector) kv('Detector', _esc(R.detector));
  if (R.measurement_date) kv('Date', _esc(R.measurement_date));
  if (R.sig_live_s != null) kv('Signal live time', (R.sig_live_s / 3600).toFixed(2) + ' h (' + R.sig_live_s.toFixed(1) + ' s)');
  if (R.bg_live_s != null) kv('Background live time', (R.bg_live_s / 3600).toFixed(2) + ' h');
  if (R.background_scale != null) kv('Background scale', R.background_scale.toFixed(4));
  if (R.distance_cm != null) kv('Distance', R.distance_cm.toFixed(1) + ' cm');
  if (R.mass_g != null) kv('Sample mass', R.mass_g.toFixed(1) + ' g' + (R.mass_source ? ' (' + _esc(R.mass_source) + ')' : ''));
  if (R.spatial_correction) {{
    const sc = R.spatial_correction;
    const fparts = Object.entries(sc.factors || {{}}).map(([e, g]) =>
      `G(${{e}} keV)=${{Number(g).toFixed(3)}}`).join(', ');
    let txt = `${{sc.width_cm}} × ${{sc.height_cm}} cm object at ${{sc.distance_cm}} cm`;
    if (sc.u0_cm || sc.v0_cm) txt += ` (offset u=${{sc.u0_cm}}, v=${{sc.v0_cm}} cm)`;
    if (fparts) txt += ` — ${{fparts}}; activities/doses ×1/G`;
    kv('Spatial correction', _esc(txt));
  }}
  if (R.cal_coeffs && R.cal_coeffs.length) {{
    const c = R.cal_coeffs;
    const cal = c[2] ? `E = ${{c[0].toFixed(4)}} + ${{c[1].toFixed(6)}}·ch + ${{c[2].toExponential(2)}}·ch²` : `E = ${{c[0].toFixed(4)}} + ${{c[1].toFixed(6)}}·ch`;
    kv('Calibration', cal);
  }}
  html += '</div>';

  // Isotopes / dose
  html += '<h2>Isotopes &amp; Dose Rate</h2>';
  if (R.has_efficiency === false) {{
    html += '<div class="report-note">No .geff efficiency file found — activity/dose not calculated.</div>';
  }} else if (R.isotopes && R.isotopes.length) {{
    html += '<table class="report-table"><thead><tr><th>Isotope</th><th>Lines</th><th>Peaks</th><th>Activity (Bq)</th><th>Dose (µSv/h)</th><th>Half-life</th></tr></thead><tbody>';
    for (const iso of R.isotopes) {{
      const lines = iso.lines || [];
      const rowAttrs = lines.length
        ? ` class="clickable-row" data-first-peak="${{_esc(lines[0])}}" onclick="selectPeakByName(this.dataset.firstPeak)"`
        : '';
      html += `<tr${{rowAttrs}}><td class="peak-link">${{_esc(iso.isotope)}}</td><td>${{iso.n_lines}}</td><td>${{_peakLinks(lines)}}</td>` +
        `<td>${{_fmtSci(iso.activity)}} ± ${{_fmtSci(iso.activity_err)}}</td>` +
        `<td>${{iso.dose.toExponential(3)}}</td><td>${{_fmtHalfLife(iso.half_life)}}</td></tr>`;
    }}
    html += '</tbody></table>';
    html += `<div class="report-summary-box">Total dose rate at ${{R.distance_cm != null ? R.distance_cm.toFixed(0) : '?'}} cm: <b>${{R.total_dose.toExponential(3)}} µSv/h</b>`;
    if (R.contact_dose != null) html += ` &nbsp;|&nbsp; Contact (1 cm): <b>${{R.contact_dose.toExponential(3)}} µSv/h</b>`;
    html += ` &nbsp;|&nbsp; Annual (×8760 h): <b>${{R.annual_dose_uSv.toFixed(2)}} µSv/y (${{(R.annual_dose_uSv / 1000).toFixed(4)}} mSv/y)</b></div>`;
  }} else {{
    html += '<div class="report-note">No isotope activity results.</div>';
  }}

  // Expected gamma lines of identified isotopes (including not observed)
  const EL = R.expected_lines || [];
  if (EL.length) {{
    const nMissing = EL.filter(e => e.status === 'missing').length;
    const minRel = (R.expected_lines_min_relative_probability != null
      ? R.expected_lines_min_relative_probability * 100 : 5).toFixed(0);
    html += '<details class="report-fold">';
    html += `<summary>Expected Gamma Lines — ${{nMissing}} of ${{EL.length}} not observed</summary>`;
    html += `<div class="report-note" style="margin-bottom:6px">All gamma lines of identified isotopes with table probability ≥ ${{minRel}} % of the isotope's strongest line within the measured energy range. <b>${{nMissing}}</b> of <b>${{EL.length}}</b> lines not observed.<br>` +
      `Observed A = activity in this peak (line emission activity from the peak fit); Expected A = isotope activity × line probability (expected activity in this peak).<br>` +
      `<label style="cursor:pointer"><input type="checkbox" ${{showMissingExpectedOnly ? 'checked' : ''}} onchange="toggleExpectedLines(this)"> Show missing only</label></div>`;
    const statusLabels = {{missing: 'missing', observed: 'observed', blended: 'blended / unresolved', failed: 'fit failed', background: 'background-dominated', unassigned: 'unassigned peak'}};
    const fmtAct = (v, e) => {{
      if (v == null || !isFinite(v)) return '—';
      let s = _fmtSci(v);
      if (e != null && isFinite(e) && e > 0) s += ' ± ' + _fmtSci(e);
      return s;
    }};
    html += '<table class="report-table" id="expectedLinesTable"><thead><tr><th>Isotope</th><th>Line</th><th>E (keV)</th><th>P</th><th>Rel. P</th><th>Status</th><th>Observed as</th><th>Observed peak A (Bq)</th><th>Expected peak A (Bq)</th></tr></thead><tbody>';
    for (const el of EL) {{
      const cls = el.status === 'missing' ? 'report-fail' : ((el.status === 'observed' || el.status === 'blended') ? 'report-ok' : '');
      const st = statusLabels[el.status] || el.status;
      const hiddenCls = (showMissingExpectedOnly && el.status !== 'missing') ? ' hidden' : '';
      html += `<tr class="el-row status-${{el.status}}${{hiddenCls}}">` +
        `<td>${{_esc(el.isotope)}}</td><td>${{_esc(el.key)}}</td><td>${{el.energy.toFixed(2)}}</td>` +
        `<td>${{el.probability}}</td><td>${{el.relative_probability}}</td>` +
        `<td class="${{cls}}">${{_esc(st)}}</td>` +
        `<td>${{el.observed_peak ? _esc(el.observed_peak) : '—'}}</td>` +
        `<td>${{fmtAct(el.observed_activity, el.observed_activity_err)}}</td>` +
        `<td>${{fmtAct(el.expected_activity, el.expected_activity_err)}}</td></tr>`;
    }}
    html += '</tbody></table>';
    html += '</details>';
  }}

  // StrlSchV
  if (R.strl && R.strl.length) {{
    html += '<h2>StrlSchV Anlage 4 — Freigabeverechnung</h2>';
    html += `<div class="report-note" style="margin-bottom:6px">Sample mass: ${{R.mass_g != null ? R.mass_g.toFixed(1) : '?'}} g${{R.mass_source ? ' (' + _esc(R.mass_source) + ')' : ''}}</div>`;
    html += '<table class="report-table"><thead><tr><th>Isotope</th><th>Peaks</th><th>Activity (Bq)</th><th>±</th><th>Bq/g</th><th>FG Bq/g</th><th>Ratio</th><th>Status</th></tr></thead><tbody>';
    for (const r of R.strl) {{
      const lim = r.bq_g_limit == null ? 'UL' : r.bq_g_limit.toExponential(1);
      const ratio = r.ratio == null ? '—' : r.ratio.toFixed(4);
      const cls = r.status === 'FAIL' ? 'report-fail' : (r.status === 'OK' ? 'report-ok' : '');
      const lines = r.lines || [];
      const rowAttrs = lines.length
        ? ` class="clickable-row" data-first-peak="${{_esc(lines[0])}}" onclick="selectPeakByName(this.dataset.firstPeak)"`
        : '';
      html += `<tr${{rowAttrs}}><td class="peak-link">${{_esc(r.isotope)}}</td><td>${{_peakLinks(lines)}}</td><td>${{_fmtSci(r.activity)}}</td><td>${{_fmtSci(r.activity_err)}}</td>` +
        `<td>${{_fmtSci(r.bq_g)}}</td><td>${{lim}}</td><td>${{ratio}}</td><td class="${{cls}}">${{_esc(r.status)}}</td></tr>`;
    }}
    html += '</tbody></table>';
    const pass = R.strl_pass;
    const unlisted = R.strl_unlisted;
    html += `<div class="report-summary-box">Summenformel (Bq/g): sum(Ci / FGi) = <b>${{R.strl_sum.toFixed(6)}}</b> &nbsp;—&nbsp; ` +
      (unlisted ? '<span class="report-fail">RESULT: MANUAL ASSESSMENT REQUIRED — isotope(s) not listed in StrlSchV Anlage 4</span>'
        : (pass ? '<span class="report-ok">RESULT: PASS — Summe &lt; 1, uneingeschränkte Freigabe möglich</span>'
                : '<span class="report-fail">RESULT: FAIL — Summe ≥ 1</span>')) + '</div>';
  }}

  // Peak fit table
  html += '<h2>Peak Fits</h2>';
  if (PEAKS.length) {{
    html += '<table class="report-table"><thead><tr><th>Peak</th><th>E (keV)</th><th>Fit area</th><th>Count area</th><th>F/C</th><th>Signif</th><th>χ²</th><th>Quality</th><th>Activity (Bq)</th><th>Dose (µSv/h)</th></tr></thead><tbody>';
    const sorted = [...PEAKS].sort((a, b) => a.energy - b.energy);
    for (const p of sorted) {{
      const q = p.quality || {{}};
      const qStr = `χ${{q.chi2 ? '✓' : '✗'}} σ${{q.sigma ? '✓' : '✗'}} R${{q.ratio ? '✓' : '✗'}} S${{q.significance ? '✓' : '✗'}} (${{q.n_fail || 0}} fail)`;
      const cls = q.pass ? 'report-ok' : 'report-fail';
      html += `<tr class="clickable-row" data-peak="${{_esc(p.name)}}" onclick="selectPeakByName(this.dataset.peak)">` +
        `<td class="peak-link">${{_esc(p.name)}}</td><td>${{p.energy.toFixed(2)}}</td><td>${{p.net_area.toFixed(1)}}</td>` +
        `<td>${{p.counting_net.toFixed(1)}}</td><td>${{p.ratio.toFixed(2)}}</td>` +
        `<td>${{p.significance.toFixed(1)}}σ</td><td>${{p.chi2_red.toFixed(2)}}</td>` +
        `<td class="${{cls}}">${{qStr}}</td>` +
        `<td>${{p.activity > 0 ? _fmtSci(p.activity) + ' ± ' + _fmtSci(p.activity_err) : '—'}}</td>` +
        `<td>${{p.dose ? p.dose.toExponential(3) : '—'}}</td></tr>`;
    }}
    html += '</tbody></table>';
  }} else {{
    html += '<div class="report-note">No fitted peaks.</div>';
  }}

  // Notes: hidden / unassigned / auto-identified
  const notes = [];
  if (R.auto_identified_isotopes && R.auto_identified_isotopes.length) {{
    notes.push('Auto-identified isotopes added to fit: ' + R.auto_identified_isotopes.join(', '));
  }}
  if (R.hidden_peaks && R.hidden_peaks.length) {{
    notes.push('Hidden background-dominated peaks (bg peak within resolution, signal ≤ 1.5× bg): ' +
      R.hidden_peaks.map(h => h.name + '@' + h.energy.toFixed(1) + ' keV').join(', '));
  }}
  if (UNASSIGNED.length) {{
    notes.push('Unassigned significant peaks:');
    for (const u of UNASSIGNED) {{
      const parts = [];
      const xr = u.xray_candidates || [];
      if (xr.length) parts.push('X-ray: ' + xr.slice(0, 3).map(x =>
        `${{x.name}} @ ${{x.line_energy.toFixed(2)}} keV (${{x.confidence}})`).join('; '));
      if (u.natural_background) parts.push('natural background: ' + u.natural_background);
      else {{
        const cand = (u.candidates || []).slice(0, 3).map(c =>
          `${{c.isotope}} @ ${{c.line_energy.toFixed(2)}} keV (${{c.probability.toFixed(2)}}, ${{c.confidence}}, ${{c.n_corroborating}}/${{c.n_expected}} co-lines)`).join('; ');
        if (cand) parts.push(cand);
      }}
      const cs = parts.join(' | ') || 'no gamma-table match';
      notes.push(`  E=${{u.energy.toFixed(2)}} keV  net=${{u.net_area ? u.net_area.toFixed(1) : '—'}}  signif=${{u.significance.toFixed(1)}}σ → ${{cs}}`);
    }}
  }}
  if (notes.length) {{
    html += '<h2>Notes</h2><div class="report-note">' + _esc(notes.join('\\n')) + '</div>';
  }}

  el.innerHTML = html;
  el.querySelectorAll('table.report-table').forEach(makeTableSortable);
}}

function _sortCellInfo(cell) {{
  const raw = cell.dataset.sortValue;
  if (raw !== undefined && raw !== '') {{
    const n = Number(raw);
    if (isFinite(n)) return {{ numeric: true, value: n }};
    return {{ numeric: false, value: String(raw).toLowerCase() }};
  }}
  const t = cell.textContent.trim();
  if (t === '' || t === '—' || t === '-') return {{ numeric: true, value: -Infinity }};
  const m = t.replace(/,/g, '').match(/^[<>]?\\s*[-+]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][-+]?\\d+)?/);
  if (m) {{
    const n = parseFloat(m[0].replace(/^[<>]\\s*/, ''));
    if (isFinite(n)) return {{ numeric: true, value: n }};
  }}
  return {{ numeric: false, value: t.toLowerCase() }};
}}

function makeTableSortable(table) {{
  if (!table || table.dataset.sortableReady) return;
  table.dataset.sortableReady = '1';
  const ths = Array.from(table.querySelectorAll('thead th'));
  ths.forEach((th, colIdx) => {{
    th.classList.add('sortable-ready');
    if (!th.querySelector('.sort-arrow')) {{
      const span = document.createElement('span');
      span.className = 'sort-arrow';
      th.appendChild(span);
    }}
    th.addEventListener('click', () => {{
      const dir = th.dataset.sortDir === 'asc' ? 'desc' : 'asc';
      ths.forEach(other => {{
        delete other.dataset.sortDir;
        const sp = other.querySelector('.sort-arrow');
        if (sp) sp.textContent = '';
      }});
      th.dataset.sortDir = dir;
      const sp = th.querySelector('.sort-arrow');
      if (sp) sp.textContent = dir === 'asc' ? ' ▲' : ' ▼';

      const tbody = table.tBodies && table.tBodies[0]
        ? table.tBodies[0] : table.querySelector('tbody');
      if (!tbody) return;
      const rows = Array.from(tbody.querySelectorAll('tr')).filter(r => r.cells.length > colIdx);
      rows.sort((a, b) => {{
        const ka = _sortCellInfo(a.cells[colIdx]);
        const kb = _sortCellInfo(b.cells[colIdx]);
        let cmp;
        if (ka.numeric && kb.numeric) {{
          cmp = ka.value - kb.value;
        }} else {{
          const sa = ka.numeric ? String(ka.value) : String(ka.value);
          const sb = kb.numeric ? String(kb.value) : String(kb.value);
          cmp = sa.localeCompare(sb);
        }}
        if (cmp === 0) return 0;
        return dir === 'asc' ? cmp : -cmp;
      }});
      rows.forEach(r => tbody.appendChild(r));
    }});
  }});
}}

function init() {{
  PEAKS.forEach(ensurePeakArrays);
  const nPass = PEAKS.filter(p => p.quality && p.quality.pass).length;
  const nFail = PEAKS.length - nPass;
  const unassignedNote = UNASSIGNED.length ? ` | ${{UNASSIGNED.length}} unassigned peak(s)` : '';
  document.getElementById('subtitle').textContent =
    `${{nPass}} passed, ${{nFail}} failed of ${{PEAKS.length}} peaks${{unassignedNote}} | Click row or use arrows to navigate`;
  renderTable();
  renderUnassigned();
  selectPeak(0);
  drawOverview();
  overviewDrawn = true;
}}

function toggleFailed() {{
  const show = document.getElementById('showFailed').checked;
  drawOverviewFiltered(show);
}}

function toggleOverviewPeaks() {{
  showAllOverviewPeaks = document.getElementById('showOverviewPeaks').checked;
  drawOverviewFiltered(document.getElementById('showFailed').checked);
}}

function toggleCombinedPeaks() {{
  showAllCombinedPeaks = document.getElementById('showCombinedPeaks').checked;
  if (!combinedDrawn || !COMBINED) return;
  // Fit traces are the 3rd..Nth traces in the combined plot (after Signal + Background)
  const nFit = PEAKS.filter(p => p.quality && p.quality.pass).length;
  const indices = [];
  for (let i = 2; i < 2 + nFit; i++) indices.push(i);
  Plotly.restyle('combinedPlot', {{visible: showAllCombinedPeaks ? true : 'legendonly'}}, indices);
}}

function renderTable() {{
  const sorted = [...PEAKS].sort((a, b) => {{
    let va = a[sortCol], vb = b[sortCol];
    if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});
  sorted.forEach((p, i) => p._idx = PEAKS.indexOf(p));

  const tbody = document.getElementById('tableBody');
  tbody.innerHTML = sorted.map(p => {{
    const act = p.activity > 0
      ? (p.activity >= 1000 || p.activity < 0.01 ? p.activity.toExponential(1) : p.activity.toPrecision(3))
      : '—';
    const ratStr = p.ratio > 0 ? p.ratio.toFixed(2) : '—';
    const q = p.quality || {{}};
    const qIcons = [
      q.chi2 ? 'χ' : '<span style="color:var(--text-accent)">χ</span>',
      q.sigma ? 'σ' : '<span style="color:var(--text-accent)">σ</span>',
      q.ratio ? 'R' : '<span style="color:var(--text-accent)">R</span>',
      q.significance ? 'S' : '<span style="color:var(--text-accent)">S</span>',
    ].join('');
    const qClass = q.pass ? 'ok' : 'fail';
    const rowCls = q.pass ? '' : ' failed';
    return `<tr onclick="selectPeak(${{p._idx}})" data-idx="${{p._idx}}" class="${{rowCls}}">
      <td>${{p.name}}</td>
      <td>${{p.energy}}</td>
      <td>${{p.significance}}</td>
      <td>${{ratStr}}</td>
      <td>${{p.chi2_red}}</td>
      <td class="${{qClass}}" title="χ² / σ / fit-to-count ratio / significance checks (${{q.n_fail || 0}} failed)">${{qIcons}} (${{q.n_fail || 0}})</td>
      <td>${{act}}</td>
    </tr>`;
  }}).join('');

  document.querySelectorAll('#tableBody tr').forEach(tr => {{
    tr.classList.toggle('active', parseInt(tr.dataset.idx) === currentIdx);
  }});

  document.querySelectorAll('#summaryTable th').forEach(th => {{
    const col = th.dataset.col;
    th.querySelector('.arrow').textContent = col === sortCol ? (sortAsc ? '▲' : '▼') : '';
  }});
}}

document.querySelectorAll('#summaryTable th').forEach(th => {{
  th.addEventListener('click', () => {{
    const col = th.dataset.col;
    if (sortCol === col) sortAsc = !sortAsc;
    else {{ sortCol = col; sortAsc = true; }}
    renderTable();
  }});
}});

// Rebin a peak's data and its Gaussian + linear-background model together:
// each bin's model value is the sum of the per-channel model values in that
// bin, so the fit follows the rebinning even for narrow peaks.
function _rebinPeakArrays(p, factor) {{
  const xs = p.x_spec || [];
  const ys = p.y_spec || [];
  const mu = p.energy;
  const sig = Math.abs(p.sigma) || 1e-6;
  const h = p.height || 0;
  const slope = p.bkg_slope || 0;
  const level = p.bkg_level || 0;
  const n = xs.length;
  const rx = [], rSpec = [], rFit = [], rBkg = [], rTotal = [];
  if (factor <= 1) {{
    for (let j = 0; j < n; j++) {{
      const x = xs[j];
      const b = level + slope * (x - mu);
      const g = h * Math.exp(-0.5 * Math.pow((x - mu) / sig, 2));
      rx.push(x);
      rSpec.push(ys[j]);
      rFit.push(g);
      rBkg.push(b);
      rTotal.push(g + b);
    }}
    return {{ x: rx, spec: rSpec, fit: rFit, bkg: rBkg, total: rTotal }};
  }}
  for (let i = 0; i < n; i += factor) {{
    const end = Math.min(i + factor, n);
    let sx = 0, sy = 0, sg = 0, sb = 0;
    for (let j = i; j < end; j++) {{
      const x = xs[j];
      sx += x;
      sy += ys[j];
      sb += level + slope * (x - mu);
      sg += h * Math.exp(-0.5 * Math.pow((x - mu) / sig, 2));
    }}
    const cnt = end - i;
    rx.push(sx / cnt);
    rSpec.push(sy);
    rFit.push(sg);
    rBkg.push(sb);
    rTotal.push(sg + sb);
  }}
  return {{ x: rx, spec: rSpec, fit: rFit, bkg: rBkg, total: rTotal }};
}}

function selectPeak(idx) {{
  currentMode = 'peak';
  currentIdx = idx;
  const p = ensurePeakArrays(PEAKS[idx]);
  renderTable();
  document.querySelectorAll('#unassignedBody tr').forEach(tr => tr.classList.remove('active'));
  const c = getPlotColors();

  const row = document.querySelector(`#tableBody tr[data-idx="${{idx}}"]`);
  if (row) row.scrollIntoView({{ block: 'nearest' }});

  const rb = _rebinPeakArrays(p, rebinFactor);
  const bx = rb.x, bSpec = rb.spec, bFit = rb.fit, bBkg = rb.bkg, bTotal = rb.total;
  const isLog = yScale === 'log';
  const maxY = Math.max(1, ...bSpec, ...bTotal, ...bBkg);
  const yTop = maxY * 1.1;
  const yMax = Math.max(yTop, 0);
  let yBot;
  if (isLog) {{
    const posVals = [...bSpec, ...bTotal].filter(v => v > 0);
    yBot = posVals.length ? Math.max(1, Math.min(...posVals) * 0.5) : 1;
  }} else {{
    yBot = Math.min(0, Math.min(0, ...bSpec) * 1.1);
  }}

  const traces = [
    {{
      x: [p.side_left[0], p.side_left[0], p.side_left[1], p.side_left[1]],
      y: [yBot, yTop, yTop, yBot],
      mode: 'lines', fill: 'toself', fillcolor: c.fillSideband,
      line: {{ color: c.lineSideband, width: 1, dash: 'dot' }},
      name: 'Sidebands (background estimate)', hoverinfo: 'skip', showlegend: true,
    }},
    {{
      x: [p.side_right[0], p.side_right[0], p.side_right[1], p.side_right[1]],
      y: [yBot, yTop, yTop, yBot],
      mode: 'lines', fill: 'toself', fillcolor: c.fillSideband,
      line: {{ color: c.lineSideband, width: 1, dash: 'dot' }},
      hoverinfo: 'skip', showlegend: false,
    }},
    {{
      x: [p.int_lims[0], p.int_lims[0], p.int_lims[1], p.int_lims[1]],
      y: [yBot, yTop, yTop, yBot],
      mode: 'lines', fill: 'toself', fillcolor: c.fillIntegration,
      line: {{ color: c.lineIntegration, width: 1, dash: 'dot' }},
      name: 'Fit / integration range', hoverinfo: 'skip', showlegend: true,
    }},
    {{
      x: bx, y: bBkg,
      mode: 'lines', name: 'Background (linear, from net counts)',
      line: {{ color: c.lineBackground, width: 2, dash: 'dash', shape: 'hvh' }},
    }},
    {{
      x: bx, y: bFit,
      mode: 'lines', name: 'Signal fit (Gauss only)',
      line: {{ color: c.accent, width: 2, shape: 'hvh' }},
    }},
    {{
      x: bx, y: bTotal,
      mode: 'lines', name: 'Signal + Background (fit + bkg)',
      line: {{ color: c.text, width: 1, dash: 'dashdot', shape: 'hvh' }},
    }},
    {{
      x: bx, y: bSpec,
      mode: 'lines', name: 'Signal − Background (data)',
      line: {{ color: c.signal, width: 1.5, shape: 'hvh' }},
    }},
  ];

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: 'Counts', gridcolor: c.grid, zeroline: false, type: yScale,
              range: isLog ? [Math.log10(yBot), Math.log10(Math.max(yMax, yBot * 10) * 1.1)] : undefined }},
    title: {{ text: `${{p.name}}  —  ${{p.energy}} keV`, font: {{ size: 14, color: c.accent }} }},
    legend: {{ x: 0.01, y: 0.99, bgcolor: c.legendBg, font: {{ size: 10 }} }},
    shapes: [{{
      type: 'line', x0: p.energy, x1: p.energy, y0: yBot, y1: yMax * 1.02,
      line: {{ color: c.ok, width: 1, dash: 'dot' }},
    }}],
  }};

  Plotly.react('peakPlot', traces, layout, {{ responsive: true, displayModeBar: true }});

  const ratioClass = (p.ratio > 1.5 || p.ratio < 0.5) ? 'fail' : 'ok';
  const sigClass = p.significance >= 3 ? 'ok' : 'fail';
  const q = p.quality || {{}};
  const qChi2 = q.chi2 ? 'ok' : 'fail';
  const qSigma = q.sigma ? 'ok' : 'fail';
  const qRatio = q.ratio ? 'ok' : 'fail';
  const qSig = q.significance ? 'ok' : 'fail';
  const overallClass = q.pass ? 'ok' : 'fail';
  document.getElementById('infoBar').innerHTML = `
    <div class="item"><span class="label">Net Area (fit):</span><span class="value">${{p.net_area}}</span></div>
    <div class="item"><span class="label">Net Area (count):</span><span class="value">${{p.counting_net}}</span></div>
    <div class="item"><span class="label">Fit/Count:</span><span class="value ${{ratioClass}}">${{p.ratio}}</span></div>
    <div class="item"><span class="label">Significance:</span><span class="value ${{sigClass}}">${{p.significance}}σ</span></div>
    <div class="item"><span class="label">χ²/ndf:</span><span class="value ${{qChi2}}">${{p.chi2_red}}</span></div>
    <div class="item"><span class="label">σ (keV):</span><span class="value ${{qSigma}}">${{p.sigma}}${{p.sigma_at_bound ? ' *' : ''}}</span></div>
    <div class="item"><span class="label">Quality:</span><span class="value ${{overallClass}}">χ${{q.chi2 ? '✓' : '✗'}} σ${{q.sigma ? '✓' : '✗'}} R${{q.ratio ? '✓' : '✗'}} S${{q.significance ? '✓' : '✗'}} (${{q.n_fail || 0}} fail)</span></div>
    <div class="item"><span class="label">Activity:</span><span class="value">${{p.activity.toExponential(2)}} ± ${{p.activity_err.toExponential(2)}} Bq</span></div>
    <div class="item"><span class="label">Dose:</span><span class="value">${{p.dose.toExponential(2)}} µSv/h</span></div>
  `;

  document.getElementById('navCounter').textContent = `${{idx + 1}} / ${{PEAKS.length}}`;
}}

function _findRange(xs, lo, hi) {{
  let a = 0, b = xs.length;
  while (a < b) {{ const m = (a + b) >> 1; if (xs[m] < lo) a = m + 1; else b = m; }}
  const start = a;
  b = xs.length;
  while (a < b) {{ const m = (a + b) >> 1; if (xs[m] <= hi) a = m + 1; else b = m; }}
  return [start, a];
}}

function previewUnassigned(idx) {{
  if (!UNASSIGNED.length) return;
  currentMode = 'unassigned';
  currentUnassignedIdx = idx;
  switchView('peaks');
  const p = UNASSIGNED[idx];
  const c = getPlotColors();
  const mu = p.energy;
  const sigma = Math.abs(p.sigma || 0.65);
  const int_lims = p.int_lims || [mu - 3 * sigma, mu + 3 * sigma];
  const side_left = [mu - 6 * sigma, mu - 3 * sigma];
  const side_right = [mu + 3 * sigma, mu + 6 * sigma];
  const pad = Math.max(5 * sigma, 20);
  const win_lo = int_lims[0] - pad;
  const win_hi = int_lims[1] + pad;
  const [s0, s1] = _findRange(OVERVIEW.x, win_lo, win_hi);
  const xs = OVERVIEW.x.slice(s0, s1);
  const ys = OVERVIEW.y.slice(s0, s1);

  const rb = _rebinPeakArrays({{
    x_spec: xs, y_spec: ys, energy: mu, sigma: sigma,
    height: p.height || 0, bkg_slope: p.bkg_slope || 0,
    bkg_level: p.bkg_level || 0,
  }}, rebinFactor);
  const bx = rb.x, bSpec = rb.spec, bFit = rb.fit, bBkg = rb.bkg, bTotal = rb.total;

  const isLog = yScale === 'log';
  const maxY = Math.max(1, ...bSpec, ...bTotal, ...bBkg);
  const yMax = maxY * 1.1;
  const yTop = yMax;
  let yBot;
  if (isLog) {{
    const posVals = bSpec.concat(bTotal).filter(v => v > 0);
    yBot = posVals.length ? Math.max(1, Math.min(...posVals) * 0.5) : 1;
  }} else {{
    yBot = Math.min(0, Math.min(0, ...bSpec) * 1.1);
  }}

  const traces = [
    {{
      x: [side_left[0], side_left[0], side_left[1], side_left[1]],
      y: [yBot, yTop, yTop, yBot],
      mode: 'lines', fill: 'toself', fillcolor: c.fillSideband,
      line: {{ color: c.lineSideband, width: 1, dash: 'dot' }},
      name: 'Sidebands (background estimate)', hoverinfo: 'skip', showlegend: true,
    }},
    {{
      x: [side_right[0], side_right[0], side_right[1], side_right[1]],
      y: [yBot, yTop, yTop, yBot],
      mode: 'lines', fill: 'toself', fillcolor: c.fillSideband,
      line: {{ color: c.lineSideband, width: 1, dash: 'dot' }},
      hoverinfo: 'skip', showlegend: false,
    }},
    {{
      x: [int_lims[0], int_lims[0], int_lims[1], int_lims[1]],
      y: [yBot, yTop, yTop, yBot],
      mode: 'lines', fill: 'toself', fillcolor: c.fillIntegration,
      line: {{ color: c.lineIntegration, width: 1, dash: 'dot' }},
      name: 'Fit / integration range', hoverinfo: 'skip', showlegend: true,
    }},
    {{
      x: bx, y: bBkg,
      mode: 'lines', name: 'Background (linear, from net counts)',
      line: {{ color: c.lineBackground, width: 2, dash: 'dash', shape: 'hvh' }},
    }},
    {{
      x: bx, y: bFit,
      mode: 'lines', name: 'Signal fit (Gauss only)',
      line: {{ color: c.accent, width: 2, shape: 'hvh' }},
    }},
    {{
      x: bx, y: bTotal,
      mode: 'lines', name: 'Signal + Background (fit + bkg)',
      line: {{ color: c.text, width: 1, dash: 'dashdot', shape: 'hvh' }},
    }},
    {{
      x: bx, y: bSpec,
      mode: 'lines', name: 'Signal − Background (data)',
      line: {{ color: c.signal, width: 1.5, shape: 'hvh' }},
    }},
  ];

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: 'Counts', gridcolor: c.grid, zeroline: false, type: yScale,
              range: isLog ? [Math.log10(yBot), Math.log10(Math.max(yMax, yBot * 10) * 1.1)] : undefined }},
    title: {{ text: `Unassigned peak  —  ${{mu.toFixed(2)}} keV`, font: {{ size: 14, color: c.accent }} }},
    legend: {{ x: 0.01, y: 0.99, bgcolor: c.legendBg, font: {{ size: 10 }} }},
    shapes: [{{
      type: 'line', x0: mu, x1: mu, y0: yBot, y1: yMax * 1.02,
      line: {{ color: c.ok, width: 1, dash: 'dot' }},
    }}],
  }};

  Plotly.react('peakPlot', traces, layout, {{ responsive: true, displayModeBar: true }});

  const candParts = [];
  const xr = p.xray_candidates || [];
  if (xr.length) {{
    candParts.push('<span style="color:var(--text-ok)">X-ray: ' + xr.slice(0, 3).map(x =>
      `${{_esc(x.name)}} (${{x.line_energy.toFixed(2)}} keV, ${{_esc(x.confidence)}})`).join('; ') + '</span>');
  }}
  if (p.natural_background) {{
    candParts.push('natural background: ' + _esc(p.natural_background));
  }}
  const cs = p.candidates || [];
  if (cs.length) {{
    candParts.push(cs.slice(0, 3).map(cd =>
      `${{_esc(cd.isotope)}} @ ${{cd.line_energy.toFixed(2)}} keV ` +
      `(p=${{cd.probability.toFixed(2)}}, ${{_esc(cd.confidence)}}, ` +
      `${{cd.n_corroborating}}/${{cd.n_expected}} co-lines)`).join('<br>'));
  }}

  document.getElementById('infoBar').innerHTML = `
    <div class="item"><span class="label">Unassigned peak:</span><span class="value">${{mu.toFixed(2)}} keV</span></div>
    <div class="item"><span class="label">Net Area (fit):</span><span class="value">${{p.net_area != null ? p.net_area : '—'}}</span></div>
    <div class="item"><span class="label">Significance:</span><span class="value">${{p.significance != null ? p.significance.toFixed(1) + 'σ' : '—'}}</span></div>
    <div class="item"><span class="label">σ (keV):</span><span class="value">${{p.sigma != null ? p.sigma : '—'}}${{p.sigma_at_bound ? ' *' : ''}}</span></div>
    <div class="item"><span class="label">χ²/ndf:</span><span class="value">${{p.chi2_red != null ? p.chi2_red : '—'}}</span></div>
    <div class="item" style="flex-basis:100%"><span class="label">Candidate(s):</span><span class="value">${{candParts.join(' | ') || 'none'}}</span></div>
  `;

  document.querySelectorAll('#tableBody tr').forEach(tr => tr.classList.remove('active'));
  document.querySelectorAll('#unassignedBody tr').forEach(tr => {{
    tr.classList.toggle('active', parseInt(tr.dataset.uidx, 10) === idx);
  }});
  const row = document.querySelector(`#unassignedBody tr[data-uidx="${{idx}}"]`);
  if (row) row.scrollIntoView({{ block: 'nearest' }});
  document.getElementById('navCounter').textContent = `Unassigned ${{idx + 1}} / ${{UNASSIGNED.length}}`;
}}

function navigate(dir) {{
  if (currentMode === 'unassigned' && UNASSIGNED.length) {{
    let next = currentUnassignedIdx + dir;
    if (next < 0) next = UNASSIGNED.length - 1;
    if (next >= UNASSIGNED.length) next = 0;
    previewUnassigned(next);
    return;
  }}
  let next = currentIdx + dir;
  if (next < 0) next = PEAKS.length - 1;
  if (next >= PEAKS.length) next = 0;
  selectPeak(next);
}}

document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowLeft') navigate(-1);
  if (e.key === 'ArrowRight') navigate(1);
}});

init();
</script>
</body>
</html>"""
