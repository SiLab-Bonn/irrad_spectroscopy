"""Tests for detector response diagnostics in the HTML report."""

import shutil
import subprocess

import numpy as np
import pytest

from irrad_spectroscopy.report import generate_peak_report


def _write_report(tmp_path, name, response):
    out = tmp_path / name
    energies = np.arange(0.0, 400.0, 1.0)
    counts = np.ones_like(energies)
    generate_peak_report(
        {}, {}, {}, energies, counts, out, title="Test", summary={"detector_response": response}
    )
    return out


def _render(tmp_path, name, response):
    """Execute the report's responseReview JS against the embedded payload."""
    path = _write_report(tmp_path, name, response)
    html = path.read_text(encoding="utf-8")
    if not shutil.which("node"):
        pytest.skip("node is required to render the response diagnostics")
    script = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
const report = JSON.parse(html.match(/const REPORT = (.*);/)[1]);
const code = html.slice(html.indexOf('function _fmtNum(v, digits)'),
                      html.indexOf('function renderReport()'));
eval(code);
process.stdout.write(responseReview(report.detector_response));
"""
    result = subprocess.run(
        ["node", "-e", script, str(path)], capture_output=True, text=True, check=True
    )
    return result.stdout, html


def _response():
    return {
        "status": "fitted",
        "mode": "auto",
        "screening": [
            {
                "parent_id": "60_Co_1173.23",
                "energy": 1173.23,
                "significance": 120.0,
                "count_fraction": 0.3,
                "scores": {"continuum": 5.1, "edge": 2.2, "backscatter": 0.4},
                "indicators": ["continuum", "edge"],
                "selected": True,
                "covered": True,
                "strong": True,
            }
        ],
        "line_conflicts_keV": [174.382, 661.657],
        "chi2_red": 1.25,
        "baseline_chi2": 500.0,
        "chi2": 120.0,
        "component_counts": {"60_Co_1173.23 compton": 123.456, "Narrow peaks": 999.0},
        "plot": None,
    }


def test_response_diagnostics_and_no_plot_fallback(tmp_path):
    rendered, html = _render(tmp_path, "response.html", _response())

    assert 'id="responseReview"' in rendered
    assert "Line-area conflicts" in rendered
    assert "174.38" in rendered and "661.66" in rendered
    assert "factor 2" in rendered
    assert "not a basis for rejection" in rendered
    assert "χ² diagnostic" in rendered
    assert "baseline 500.00 vs joint 120.00" in rendered
    assert "reduced 1.25" in rendered
    assert "Diagnostic component counts" in rendered
    assert "60_Co_1173.23 compton" in rendered and "123.46" in rendered
    assert "Narrow peaks" in rendered and "999.00" in rendered
    # No plot means no plot container is emitted; the draw handler stays guarded.
    assert 'id="responsePlot"' not in rendered
    assert "drawResponse(R.detector_response.plot)" in html


def test_response_missing_optional_fields_is_safe(tmp_path):
    response = _response()
    for key in ("line_conflicts_keV", "component_counts", "baseline_chi2", "chi2", "chi2_red"):
        response.pop(key)
    rendered, _ = _render(tmp_path, "sparse.html", response)
    assert 'id="responseReview"' in rendered
    assert "Line-area conflicts" not in rendered
    assert "χ² diagnostic" not in rendered
    assert "Diagnostic component counts" not in rendered


def test_response_escapes_untrusted_fields(tmp_path):
    response = _response()
    response["status"] = '"><img src=x onerror=alert(1)>'
    response["reason"] = "</script><script>alert('reason')</script>"
    response["component_counts"] = {
        "<img src=x onerror=alert(2)>": 1.0,
        "</td><script>alert(3)</script>": 2.5,
    }
    rendered, html = _render(tmp_path, "escaped.html", response)

    for evil in (
        "<img src=x onerror=alert(1)>",
        "<img src=x onerror=alert(2)>",
        "<script>alert('reason')</script>",
        "<script>alert(3)</script>",
    ):
        assert evil not in rendered
        assert evil not in html
    assert "&lt;img src=x onerror=alert(2)&gt;" in rendered
    assert "&lt;/script&gt;&lt;script&gt;alert(&#39;reason&#39;)&lt;/script&gt;" in rendered
