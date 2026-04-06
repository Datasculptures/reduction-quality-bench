"""HTML and JSON report generation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import jinja2

if TYPE_CHECKING:
    from pathlib import Path

METRIC_GUIDE: dict[str, dict[str, str]] = {
    "trustworthiness": {
        "what": "Are the neighbours you see in the map genuine?",
        "good": ">0.9 is excellent, >0.8 is good.",
        "bad": "<0.5 means many projected neighbours are false.",
    },
    "continuity": {
        "what": "Are original neighbours still visible in the map?",
        "good": ">0.9 is excellent, >0.8 is good.",
        "bad": "<0.5 means many real neighbours are lost.",
    },
    "knn_preservation": {
        "what": "What fraction of each neighbourhood survived?",
        "good": ">0.7 is good for nonlinear methods.",
        "bad": "<0.3 means severe neighbourhood disruption.",
    },
    "shepard_goodness": {
        "what": "Is the overall distance ranking preserved?",
        "good": ">0.8 means global structure is well preserved.",
        "bad": "<0.4 means significant rank distortion.",
    },
    "normalised_stress": {
        "what": "How much total distance distortion is there?",
        "good": "<0.2 is low distortion.",
        "bad": ">0.8 means severe distortion.",
    },
    "distance_correlation": {
        "what": "Are raw distances linearly related across spaces?",
        "good": ">0.8 means strong linear distance preservation.",
        "bad": "<0.3 means weak or nonlinear relationship.",
    },
    "silhouette": {
        "what": "How well-separated are clusters in the projection?",
        "good": ">0.5 means clear cluster structure.",
        "bad": "<0 means clusters are overlapping.",
    },
    "local_structure_score": {
        "what": "Combined local neighbourhood quality.",
        "good": ">0.85 is excellent.",
        "bad": "<0.5 means poor local fidelity.",
    },
    "global_structure_score": {
        "what": "Combined global distance quality.",
        "good": ">0.7 is good.",
        "bad": "<0.3 means global shape is lost.",
    },
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RQB Report</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, sans-serif;
       max-width: 900px; margin: 2em auto; padding: 0 1em; color: #222; line-height: 1.5; }
h1 { border-bottom: 2px solid #2E86AB; padding-bottom: 0.3em; }
h2 { color: #2E86AB; margin-top: 2em; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; }
th, td { border: 1px solid #ccc; padding: 0.5em 0.8em; text-align: left; }
th { background: #f0f6fa; }
.good { color: #44AF69; font-weight: bold; }
.ok { color: #F8C630; font-weight: bold; }
.bad { color: #E84855; font-weight: bold; }
.meta { color: #666; font-size: 0.9em; }
img { max-width: 100%; height: auto; margin: 1em 0; }
.guide { background: #f8f9fa; padding: 0.8em; margin: 0.5em 0; border-left: 3px solid #2E86AB; }
</style>
</head>
<body>
<h1>Reduction Quality Bench Report</h1>
<p class="meta">Generated {{ timestamp }} by RQB v{{ version }}</p>

<h2>Data Summary</h2>
<table>
<tr><th>Property</th><th>Value</th></tr>
<tr><td>Points</td><td>{{ n_points }}</td></tr>
<tr><td>High-D dimensions</td><td>{{ d_high }}</td></tr>
<tr><td>Low-D dimensions</td><td>{{ d_low }}</td></tr>
<tr><td>Neighbourhood size (k)</td><td>{{ k }}</td></tr>
{% if method %}<tr><td>Method</td><td>{{ method }}</td></tr>{% endif %}
</table>

<h2>Metric Summary</h2>
<img src="data:image/png;base64,{{ chart_b64 }}" alt="Metric Summary Chart">

<table>
<tr><th>Metric</th><th>Value</th><th>Interpretation</th></tr>
{% for name, val in metrics.items() %}
<tr>
  <td>{{ name }}</td>
  <td>{% if name == "normalised_stress" %}
        {% if val < 0.2 %}<span class="good">
        {% elif val < 0.5 %}<span class="ok">
        {% else %}<span class="bad">{% endif %}
      {% else %}
        {% if val >= 0.8 %}<span class="good">
        {% elif val >= 0.5 %}<span class="ok">
        {% else %}<span class="bad">{% endif %}
      {% endif %}{{ "%.4f"|format(val) }}</span></td>
  <td>{% if name in guide %}{{ guide[name]["what"] }}{% endif %}</td>
</tr>
{% endfor %}
</table>

<h2>Shepard Diagram</h2>
<img src="data:image/png;base64,{{ shepard_b64 }}" alt="Shepard Diagram">

{% if preservation_b64 %}
<h2>Neighbourhood Preservation Map</h2>
<img src="data:image/png;base64,{{ preservation_b64 }}" alt="Neighbourhood Preservation">
{% endif %}

{% if ksens_b64 %}
<h2>k-Sensitivity</h2>
<img src="data:image/png;base64,{{ ksens_b64 }}" alt="k-Sensitivity">
{% endif %}

<h2>Interpretation Guide</h2>
{% for name, info in guide.items() %}
{% if name in metrics %}
<div class="guide">
<strong>{{ name }}</strong>: {{ info["what"] }}<br>
Good: {{ info["good"] }}<br>
Concern: {{ info["bad"] }}
</div>
{% endif %}
{% endfor %}

</body>
</html>"""


COMPARISON_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RQB Comparison Report</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, sans-serif;
       max-width: 1000px; margin: 2em auto; padding: 0 1em; color: #222; line-height: 1.5; }
h1 { border-bottom: 2px solid #2E86AB; padding-bottom: 0.3em; }
h2 { color: #2E86AB; margin-top: 2em; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; }
th, td { border: 1px solid #ccc; padding: 0.5em 0.8em; text-align: left; }
th { background: #f0f6fa; }
.meta { color: #666; font-size: 0.9em; }
img { max-width: 100%; height: auto; margin: 1em 0; }
.delta-pos { color: #44AF69; font-weight: bold; }
.delta-neg { color: #E84855; font-weight: bold; }
.delta-neu { color: #888; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 1em; }
.two-col img { width: 100%; }
</style>
</head>
<body>
<h1>Reduction Quality Bench — Comparison Report</h1>
<p class="meta">Generated {{ timestamp }} by RQB v{{ version }}</p>

<h2>Data Summary</h2>
<table>
<tr><th>Property</th><th>{{ label_a }}</th><th>{{ label_b }}</th></tr>
<tr><td>Points</td><td colspan="2">{{ n_points }}</td></tr>
<tr><td>High-D dimensions</td><td colspan="2">{{ d_high }}</td></tr>
<tr><td>Low-D dimensions</td><td>{{ d_low_a }}</td><td>{{ d_low_b }}</td></tr>
<tr><td>Neighbourhood size (k)</td><td colspan="2">{{ k }}</td></tr>
</table>

<h2>Metric Comparison</h2>
<img src="data:image/png;base64,{{ comparison_chart_b64 }}" alt="Metric Comparison Chart">

<table>
<tr><th>Metric</th><th>{{ label_a }}</th><th>{{ label_b }}</th><th>Delta (B &minus; A)</th></tr>
{% for name in metric_names %}
<tr>
  <td>{{ name }}</td>
  <td>{{ "%.4f"|format(metrics_a[name]) }}</td>
  <td>{{ "%.4f"|format(metrics_b[name]) }}</td>
  <td>{% set d = delta[name] %}
      {% if d > 0.001 %}<span class="delta-pos">+{{ "%.4f"|format(d) }}</span>
      {% elif d < -0.001 %}<span class="delta-neg">{{ "%.4f"|format(d) }}</span>
      {% else %}<span class="delta-neu">{{ "%.4f"|format(d) }}</span>{% endif %}</td>
</tr>
{% endfor %}
</table>

<h2>Shepard Diagrams</h2>
<div class="two-col">
  <div><p><strong>{{ label_a }}</strong></p>
       <img src="data:image/png;base64,{{ shepard_a_b64 }}" alt="Shepard Diagram A"></div>
  <div><p><strong>{{ label_b }}</strong></p>
       <img src="data:image/png;base64,{{ shepard_b_b64 }}" alt="Shepard Diagram B"></div>
</div>

{% if preservation_a_b64 or preservation_b_b64 %}
<h2>Neighbourhood Preservation</h2>
<div class="two-col">
  {% if preservation_a_b64 %}
  <div><p><strong>{{ label_a }}</strong></p>
       <img src="data:image/png;base64,{{ preservation_a_b64 }}" alt="Preservation A"></div>
  {% endif %}
  {% if preservation_b_b64 %}
  <div><p><strong>{{ label_b }}</strong></p>
       <img src="data:image/png;base64,{{ preservation_b_b64 }}" alt="Preservation B"></div>
  {% endif %}
</div>
{% endif %}

{% if ksens_a_b64 or ksens_b_b64 %}
<h2>k-Sensitivity</h2>
<div class="two-col">
  {% if ksens_a_b64 %}
  <div><p><strong>{{ label_a }}</strong></p>
       <img src="data:image/png;base64,{{ ksens_a_b64 }}" alt="k-Sensitivity A"></div>
  {% endif %}
  {% if ksens_b_b64 %}
  <div><p><strong>{{ label_b }}</strong></p>
       <img src="data:image/png;base64,{{ ksens_b_b64 }}" alt="k-Sensitivity B"></div>
  {% endif %}
</div>
{% endif %}

</body>
</html>"""


def generate_comparison_html(results: dict[str, Any], output_path: Path) -> Path:
    """Write a self-contained HTML comparison report.

    Args:
        results: Output of compare().
        output_path: Destination file path.

    Returns:
        The output path.
    """
    ra = results["result_a"]
    rb = results["result_b"]
    ma = results["result_a"]["metadata"]
    mb = results["result_b"]["metadata"]
    label_a = ma.get("method", "") or "A"
    label_b = mb.get("method", "") or "B"
    shared_metrics = [k for k in ra["metrics"] if k in rb["metrics"]]

    env = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined)
    template = env.from_string(COMPARISON_HTML_TEMPLATE)
    html = template.render(
        timestamp=ma["timestamp"],
        version=ma["rqb_version"],
        label_a=label_a,
        label_b=label_b,
        n_points=ma["n_points"],
        d_high=ma["d_high"],
        d_low_a=ma["d_low"],
        d_low_b=mb["d_low"],
        k=ma["k"],
        metric_names=shared_metrics,
        metrics_a=ra["metrics"],
        metrics_b=rb["metrics"],
        delta=results["delta"],
        comparison_chart_b64=results["plots"]["comparison_chart"],
        shepard_a_b64=ra["plots"]["shepard_diagram"],
        shepard_b_b64=rb["plots"]["shepard_diagram"],
        preservation_a_b64=ra["plots"].get("neighbourhood_preservation", ""),
        preservation_b_b64=rb["plots"].get("neighbourhood_preservation", ""),
        ksens_a_b64=ra["plots"].get("k_sensitivity", ""),
        ksens_b_b64=rb["plots"].get("k_sensitivity", ""),
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path


def generate_comparison_json(results: dict[str, Any], output_path: Path) -> Path:
    """Write machine-readable JSON comparison results.

    Args:
        results: Output of compare().
        output_path: Destination file path.

    Returns:
        The output path.
    """
    ra = results["result_a"]
    rb = results["result_b"]
    out: dict[str, Any] = {
        "mode": "comparison",
        "result_a": {
            "metadata": ra["metadata"],
            "metrics": ra["metrics"],
        },
        "result_b": {
            "metadata": rb["metadata"],
            "metrics": rb["metrics"],
        },
        "delta": results["delta"],
    }
    if "k_sensitivity" in ra:
        out["result_a"]["k_sensitivity"] = ra["k_sensitivity"]
    if "k_sensitivity" in rb:
        out["result_b"]["k_sensitivity"] = rb["k_sensitivity"]
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return output_path


def generate_html(
    results: dict[str, Any], output_path: Path,
) -> Path:
    """Write a self-contained HTML report."""
    env = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined)
    template = env.from_string(HTML_TEMPLATE)
    html = template.render(
        timestamp=results["metadata"]["timestamp"],
        version=results["metadata"]["rqb_version"],
        n_points=results["metadata"]["n_points"],
        d_high=results["metadata"]["d_high"],
        d_low=results["metadata"]["d_low"],
        k=results["metadata"]["k"],
        method=results["metadata"].get("method", ""),
        metrics=results["metrics"],
        chart_b64=results["plots"]["metric_summary"],
        shepard_b64=results["plots"]["shepard_diagram"],
        preservation_b64=results["plots"].get("neighbourhood_preservation", ""),
        ksens_b64=results["plots"].get("k_sensitivity", ""),
        guide=METRIC_GUIDE,
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path


def generate_json(results: dict[str, Any], output_path: Path) -> Path:
    """Write machine-readable JSON results (no plot data)."""
    out = {
        "metadata": results["metadata"],
        "metrics": results["metrics"],
    }
    if "k_sensitivity" in results:
        out["k_sensitivity"] = results["k_sensitivity"]
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return output_path
