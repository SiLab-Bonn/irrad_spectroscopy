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

        # Spectrum data around the peak
        pad = max(5 * abs(sigma), 20)
        mask = (energies >= int_lims[0] - pad) & (energies <= int_lims[1] + pad)
        x_spec = energies[mask].tolist()
        y_spec = counts[mask].tolist()

        # Fitted Gaussian
        x_fit = np.linspace(int_lims[0] - pad, int_lims[1] + pad, 200)
        y_fit = (height * np.exp(-0.5 * ((x_fit - mu) / sigma) ** 2)).tolist()

        # Background line
        y_bkg = (bkg_popt[0] * x_fit + bkg_popt[1]).tolist()
        x_fit = x_fit.tolist()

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
            "x_spec": x_spec,
            "y_spec": y_spec,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "y_bkg": y_bkg,
        })

    # Full spectrum data for overview
    overview = {
        "x": energies.tolist(),
        "y": counts.tolist(),
    }

    # Combined signal+background data
    combined = None
    if sig_counts is not None and bg_scaled is not None:
        combined = {
            "x": energies.tolist(),
            "sig": sig_counts.tolist(),
            "bg": bg_scaled.tolist(),
        }

    html = _build_html(
        peaks_data, overview, combined, title,
        unassigned_peaks=unassigned_peaks, summary=summary,
    )
    Path(output_path).write_text(html, encoding="utf-8")
    return output_path


def _build_html(peaks_data, overview, combined, title, unassigned_peaks=None, summary=None):
    plotly_script_tag = _plotly_script_tag()
    peaks_json = json.dumps(peaks_data)
    overview_json = json.dumps(overview)
    combined_json = json.dumps(combined) if combined else "null"
    unassigned_json = json.dumps(unassigned_peaks or [])
    summary_json = json.dumps(summary or {})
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
  .theme-toggle {{ background: var(--bg-tertiary); color: var(--text-primary); border: 1px solid var(--border);
                   padding: 6px 14px; border-radius: 4px; cursor: pointer; font-size: 0.85em; margin-left: auto; }}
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
  <button class="theme-toggle" onclick="toggleTheme()">Light / Dark</button>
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
  </div>
  <div style="flex:1 1 auto; min-height:0; padding: 12px;">
    <div id="overviewPlot" style="width:100%; height:100%;"></div>
  </div>
</div>

<div id="combinedView" class="view hidden">
  <div class="toggle-bar">
    <label><input type="checkbox" id="showCombinedPeaks" onchange="toggleCombinedPeaks()"> Show all peak fits</label>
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
let sortCol = 'energy';
let sortAsc = true;
let overviewDrawn = false;
let combinedDrawn = false;
let isDark = true;
let showAllOverviewPeaks = false;
let showAllCombinedPeaks = false;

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
    selectPeak(currentIdx);
  }}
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

function drawOverview() {{
  drawOverviewFiltered(true);
}}

function drawOverviewFiltered(showFailed) {{
  const c = getPlotColors();
  // Filter to positive counts for log scale
  const posIdx = [];
  for (let i = 0; i < OVERVIEW.y.length; i++) {{
    if (OVERVIEW.y[i] > 0) posIdx.push(i);
  }}
  const xPos = posIdx.map(i => OVERVIEW.x[i]);
  const yPos = posIdx.map(i => OVERVIEW.y[i]);

  const yMax = Math.max(...yPos);
  const yMin = Math.min(...yPos);

  const dataTrace = {{
    x: xPos, y: yPos,
    mode: 'markers', name: 'Net counts',
    marker: {{ color: c.signal, size: 2 }},
  }};

  // Mark unassigned significant peaks in the overview
  const unassignedTrace = UNASSIGNED.length ? {{
    x: UNASSIGNED.map(p => p.energy),
    y: UNASSIGNED.map(p => {{
      let best = 0, bestD = Infinity;
      for (let i = 0; i < OVERVIEW.x.length; i++) {{
        const d = Math.abs(OVERVIEW.x[i] - p.energy);
        if (d < bestD) {{ bestD = d; best = OVERVIEW.y[i]; }}
      }}
      return Math.max(best, 1);
    }}),
    mode: 'markers', name: 'Unassigned peaks',
    marker: {{ color: '#ff9800', size: 9, symbol: 'triangle-up', line: {{ color: '#fff', width: 0.5 }} }},
    text: UNASSIGNED.map(p => {{
      if (p.natural_background) return `Unassigned ${{p.energy}} keV: natural ${{p.natural_background}}`;
      const cs = (p.candidates || []).slice(0, 3).map(c => `${{c.isotope}} (${{c.line_energy}} keV, ${{c.confidence}})`).join(', ');
      return `Unassigned ${{p.energy}} keV (${{p.significance}}σ): ${{cs || 'no match'}}`;
    }}),
    hovertemplate: '%{{text}}<extra></extra>',
  }} : null;

  // Fit traces: passed in green, failed in dim
  const fitTraces = PEAKS.filter(p => showFailed || (p.quality && p.quality.pass)).map((p, i) => {{
    const passed = p.quality && p.quality.pass;
    return {{
      x: p.x_fit, y: p.y_fit.map(v => v + (p.y_bkg[Math.floor(p.y_bkg.length / 2)] || 0)),
      mode: 'lines', name: p.name + (passed ? '' : ' [FAIL]') + ' (' + p.energy.toFixed(1) + ' keV)',
      line: {{ color: passed ? c.fit : c.fail, width: passed ? 1.5 : 1, dash: passed ? 'solid' : 'dot' }},
      visible: showAllOverviewPeaks ? true : 'legendonly',
    }};
  }});

  // Annotations: only for passed peaks (or all if showFailed)
  const visiblePeaks = PEAKS.filter(p => showFailed || (p.quality && p.quality.pass));
  const annotations = visiblePeaks.map(p => ({{
    x: p.energy, y: p.height + (p.y_bkg[Math.floor(p.y_bkg.length / 2)] || 0),
    text: p.name.replace('_', '-') + ((p.quality && !p.quality.pass) ? ' [FAIL]' : ''),
    showarrow: true, arrowhead: 2, arrowsize: 0.8, arrowwidth: 1,
    ax: 0, ay: -30 - Math.random() * 20,
    font: {{ size: 9, color: (p.quality && p.quality.pass) ? c.ok : c.accent }},
    bgcolor: c.legendBg, borderpad: 2,
  }}));

  // Vertical lines: green for passed, dim for failed
  const shapes = visiblePeaks.map(p => ({{
    type: 'line', x0: p.energy, x1: p.energy, y0: 0, y1: 1,
    yref: 'paper', line: {{ color: (p.quality && p.quality.pass) ? c.ok : '#555',
                            width: (p.quality && p.quality.pass) ? 0.5 : 0.3, dash: 'dot' }},
  }}));

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: 'Counts', gridcolor: c.grid, zeroline: false, type: 'log',
              range: [Math.log10(Math.max(1, yMin * 0.5)), Math.log10(yMax * 3)] }},
    title: {{ text: 'Spectrum Overview — click legend to show/hide fits', font: {{ size: 14, color: c.accent }} }},
    shapes: shapes,
    annotations: annotations,
    legend: {{ x: 1.02, y: 1, font: {{ size: 9 }} }},
  }};

  const traces = [dataTrace, ...fitTraces];
  if (unassignedTrace) traces.push(unassignedTrace);
  Plotly.newPlot('overviewPlot', traces, layout, {{ responsive: true }});
}}

function drawCombined() {{
  if (!COMBINED) return;
  const c = getPlotColors();

  // Filter to positive counts for log scale
  const posIdx = [];
  for (let i = 0; i < COMBINED.sig.length; i++) {{
    if (COMBINED.sig[i] > 0 || COMBINED.bg[i] > 0) posIdx.push(i);
  }}
  const xPos = posIdx.map(i => COMBINED.x[i]);
  const sigPos = posIdx.map(i => COMBINED.sig[i]);
  const bgPos = posIdx.map(i => COMBINED.bg[i]);

  const allVals = [...sigPos, ...bgPos].filter(v => v > 0);
  const yMax = Math.max(...allVals);
  const yMin = Math.min(...allVals);

  const sigTrace = {{
    x: xPos, y: sigPos,
    mode: 'markers', name: 'Signal',
    marker: {{ color: c.signal, size: 2 }},
  }};

  const bgTrace = {{
    x: xPos, y: bgPos,
    mode: 'markers', name: 'Background (scaled)',
    marker: {{ color: '#ff9800', size: 2 }},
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
    return {{
      x: p.x_fit, y: p.y_fit.map(v => v + avgBkg),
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
      x: p.energy, y: p.height + avgBkg,
      text: p.name.replace('_', '-') + ' ' + p.energy.toFixed(1),
      showarrow: true, arrowhead: 2, arrowsize: 0.8, arrowwidth: 1,
      ax: 0, ay: -30 - Math.random() * 20,
      font: {{ size: 9, color: c.ok }},
      bgcolor: c.legendBg, borderpad: 2,
    }};
  }});

  const shapes = PEAKS.filter(p => p.quality && p.quality.pass).map(p => ({{
    type: 'line', x0: p.energy, x1: p.energy, y0: 0, y1: 1,
    yref: 'paper', line: {{ color: c.ok, width: 0.5, dash: 'dot' }},
  }}));

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: 'Counts', gridcolor: c.grid, zeroline: false, type: 'log',
              range: [Math.log10(Math.max(1, yMin * 0.5)), Math.log10(yMax * 3)] }},
    title: {{ text: 'Signal + Background (scaled) — fits offset by sideband average', font: {{ size: 14, color: c.accent }} }},
    shapes: shapes,
    annotations: annotations,
    legend: {{ x: 1.02, y: 1, font: {{ size: 9 }} }},
  }};

  Plotly.newPlot('combinedPlot', [sigTrace, bgTrace, ...fitTraces], layout, {{ responsive: true }});
}}

function renderUnassigned() {{
  const tbody = document.getElementById('unassignedBody');
  if (!UNASSIGNED.length) {{
    tbody.innerHTML = '<tr><td colspan="3" style="color:var(--text-secondary)">None</td></tr>';
    return;
  }}
  tbody.innerHTML = UNASSIGNED.map(p => {{
    let candStr = '';
    if (p.natural_background) {{
      candStr = 'natural background: ' + p.natural_background;
    }} else {{
      const cs = p.candidates || [];
      candStr = cs.length ? cs.slice(0, 3).map(c =>
        `${{c.isotope}} @ ${{c.line_energy.toFixed(2)}} keV ` +
        `(p=${{c.probability.toFixed(2)}}, ${{c.confidence}}, ` +
        `${{c.n_corroborating}}/${{c.n_expected}} co-lines)`).join('<br>')
        : 'no gamma-table match';
    }}
    return `<tr><td>${{p.energy.toFixed(2)}}</td><td>${{p.significance.toFixed(1)}}σ</td><td>${{candStr}}</td></tr>`;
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
      let cs;
      if (u.natural_background) cs = 'natural background: ' + u.natural_background;
      else {{
        const cand = (u.candidates || []).slice(0, 3).map(c =>
          `${{c.isotope}} @ ${{c.line_energy.toFixed(2)}} keV (${{c.probability.toFixed(2)}}, ${{c.confidence}}, ${{c.n_corroborating}}/${{c.n_expected}} co-lines)`).join('; ');
        cs = cand || 'no gamma-table match';
      }}
      notes.push(`  E=${{u.energy.toFixed(2)}} keV  net=${{u.net_area.toFixed(1)}}  signif=${{u.significance.toFixed(1)}}σ → ${{cs}}`);
    }}
  }}
  if (notes.length) {{
    html += '<h2>Notes</h2><div class="report-note">' + _esc(notes.join('\\n')) + '</div>';
  }}

  el.innerHTML = html;
}}

function init() {{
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

function selectPeak(idx) {{
  currentIdx = idx;
  const p = PEAKS[idx];
  renderTable();
  const c = getPlotColors();

  const row = document.querySelector(`#tableBody tr[data-idx="${{idx}}"]`);
  if (row) row.scrollIntoView({{ block: 'nearest' }});

  const yTop = Math.max(...p.y_spec) * 1.1;
  const yBot = Math.min(0, Math.min(...p.y_spec) * 1.1);

  // Full model of the background-subtracted spectrum: Gauss (signal) + linear residual background
  const y_total = p.y_fit.map((v, i) => v + (p.y_bkg[i] || 0));
  const yMax = Math.max(yTop, ...y_total);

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
      x: p.x_fit, y: p.y_bkg,
      mode: 'lines', name: 'Background (linear, from net counts)',
      line: {{ color: c.lineBackground, width: 2, dash: 'dash' }},
    }},
    {{
      x: p.x_fit, y: p.y_fit,
      mode: 'lines', name: 'Signal fit (Gauss only)',
      line: {{ color: c.accent, width: 2 }},
    }},
    {{
      x: p.x_fit, y: y_total,
      mode: 'lines', name: 'Signal + Background (fit + bkg)',
      line: {{ color: c.text, width: 1, dash: 'dashdot' }},
    }},
    {{
      x: p.x_spec, y: p.y_spec,
      mode: 'markers', name: 'Signal − Background (data)',
      marker: {{ color: c.signal, size: 4 }},
    }},
  ];

  const layout = {{
    margin: {{ t: 40, r: 30, b: 50, l: 60 }},
    paper_bgcolor: c.bg, plot_bgcolor: c.bg,
    font: {{ color: c.text }},
    xaxis: {{ title: 'Energy (keV)', gridcolor: c.grid, zeroline: false }},
    yaxis: {{ title: 'Counts', gridcolor: c.grid, zeroline: false }},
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

function navigate(dir) {{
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
