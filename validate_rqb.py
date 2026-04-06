#!/usr/bin/env python3
"""RQB Dataset Validation Suite.

Runs RQB against well-understood datasets with multiple reduction methods
and produces a consolidated HTML validation report.

Usage:
    python validate_rqb.py
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime, timezone
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.datasets import fetch_openml, make_blobs, make_circles, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from rqb.api import evaluate

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

DatasetTuple = tuple[
    npt.NDArray[Any],        # X — high-dimensional data
    npt.NDArray[Any] | None, # labels (or None)
    str,                     # dataset name
    str,                     # one-line description
]

ResultEntry = dict[str, Any]

# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def load_swiss_roll() -> DatasetTuple:
    """DS-01: Swiss Roll — 3D manifold embedded in 3D."""
    X, t = make_swiss_roll(n_samples=2000, random_state=42)
    labels = np.digitize(t, np.linspace(t.min(), t.max(), 6)[:5]) - 1
    return (
        X.astype(np.float64),
        labels.astype(np.int64),
        "Swiss Roll",
        (
            "3D manifold embedded in 3D. PCA should fail to unroll it. "
            "A good nonlinear method should succeed."
        ),
    )


def load_concentric_circles() -> DatasetTuple:
    """DS-02: Concentric circles embedded in 10D."""
    X_2d, labels = make_circles(
        n_samples=1500, factor=0.5, noise=0.05, random_state=42
    )
    n = len(X_2d)
    rng = np.random.default_rng(42)
    X = np.hstack([X_2d, rng.standard_normal((n, 8)) * 0.3]).astype(np.float64)
    return (
        X,
        labels.astype(np.int64),
        "Concentric Circles",
        (
            "Two concentric circles in 2D, embedded in 10D by appending 8 Gaussian "
            "noise dimensions (std=0.3). Tests separation of non-linearly-separable structure."
        ),
    )


def load_clustered_gaussians() -> DatasetTuple:
    """DS-03: 6 Gaussian clusters in 20D."""
    X, labels = make_blobs(
        n_samples=2000, n_features=20, centers=6, cluster_std=1.5, random_state=42,
    )
    return (
        X.astype(np.float64),
        labels.astype(np.int64),
        "Clustered Gaussians",
        (
            "6 Gaussian clusters in 20D. Well-separated. Both PCA and t-SNE should "
            "perform reasonably."
        ),
    )


def load_mnist() -> DatasetTuple | None:
    """DS-04: MNIST digits, 5,000-point subset. Returns None if fetch fails."""
    try:
        data = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
        X_all: npt.NDArray[Any] = np.asarray(data.data, dtype=np.float64)
        y_all: npt.NDArray[Any] = np.asarray(data.target, dtype=int)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_all), 5000, replace=False)
        return (
            X_all[idx],
            y_all[idx],
            "MNIST Digits",
            (
                "5,000 handwritten digit images, 784 dimensions, 10 classes. "
                "The standard benchmark for dimensionality reduction."
            ),
        )
    except Exception as exc:
        print(f"  WARNING: MNIST fetch failed — {exc}. Skipping dataset.", flush=True)
        return None


def load_random_baseline() -> DatasetTuple:
    """DS-05: Random Gaussian data in 50D — no structure."""
    X = np.random.default_rng(42).standard_normal((2000, 50))
    return (
        X,
        None,
        "Random Baseline",
        (
            "Random Gaussian data in 50D. No structure. All methods should produce "
            "low quality scores."
        ),
    )


LOADERS = [
    load_swiss_roll,
    load_concentric_circles,
    load_clustered_gaussians,
    load_mnist,
    load_random_baseline,
]

# ---------------------------------------------------------------------------
# Reduction methods
# ---------------------------------------------------------------------------


def reduce_pca(X: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """RM-01: PCA to 2 dimensions."""
    result: npt.NDArray[Any] = PCA(n_components=2, random_state=42).fit_transform(X)
    return result


def reduce_tsne(X: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """RM-02: t-SNE to 2D. Applies PCA preprocessing for d > 50."""
    X_in: npt.NDArray[Any] = X
    if X.shape[1] > 50:
        X_in = PCA(n_components=50, random_state=42).fit_transform(X)
    result: npt.NDArray[Any] = TSNE(
        n_components=2,
        perplexity=30,
        random_state=42,
        init="pca",
        learning_rate="auto",
    ).fit_transform(X_in)
    return result


def reduce_random(X: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """RM-03: Random projection — negative control."""
    return np.random.default_rng(42).standard_normal((len(X), 2))


METHODS: list[tuple[str, Any]] = [
    ("PCA", reduce_pca),
    ("t-SNE", reduce_tsne),
    ("Random", reduce_random),
]

# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

_MNIST_FALLBACK_NAME = "MNIST Digits"
_MNIST_FALLBACK_DESC = (
    "5,000 handwritten digit images, 784 dimensions, 10 classes. "
    "The standard benchmark for dimensionality reduction."
)


def run_evaluation() -> list[ResultEntry]:
    """Run all (dataset, method) combinations. Returns a list of result entries."""
    results: list[ResultEntry] = []

    for loader in LOADERS:
        dataset = loader()

        if dataset is None:
            # Only load_mnist can return None.
            results.append({
                "dataset": _MNIST_FALLBACK_NAME,
                "dataset_description": _MNIST_FALLBACK_DESC,
                "method": None,
                "metrics": None,
                "n_points": 0,
                "d_high": 784,
                "d_low": 2,
                "dataset_skipped": True,
                "error": "Dataset failed to load (network unavailable or download error).",
            })
            continue

        X, labels, ds_name, ds_desc = dataset

        for method_name, method_fn in METHODS:
            print(f"Running: {ds_name} + {method_name}...", flush=True)
            entry: ResultEntry = {
                "dataset": ds_name,
                "dataset_description": ds_desc,
                "method": method_name,
                "metrics": None,
                "n_points": len(X),
                "d_high": X.shape[1],
                "d_low": 2,
                "dataset_skipped": False,
                "error": None,
            }

            try:
                X_low = method_fn(X)
                rqb_result = evaluate(
                    X, X_low,
                    k=10,
                    labels=labels,
                    method=method_name,
                    run_sensitivity=False,
                )
                entry["metrics"] = rqb_result["metrics"]
                m = rqb_result["metrics"]
                trust = m.get("trustworthiness", float("nan"))
                cont = m.get("continuity", float("nan"))
                shep = m.get("shepard_goodness", float("nan"))
                print(f"  trust={trust:.3f}  cont={cont:.3f}  shepard={shep:.3f}")
            except Exception as exc:
                entry["error"] = str(exc)
                print(f"  FAILED: {exc}", flush=True)
                traceback.print_exc(file=sys.stderr)

            results.append(entry)

    return results


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

METRIC_COLUMNS: list[tuple[str, str]] = [
    ("trustworthiness", "Trust."),
    ("continuity", "Cont."),
    ("knn_preservation", "kNN Pres."),
    ("shepard_goodness", "Shepard"),
    ("normalised_stress", "Stress"),
    ("silhouette", "Silhouette"),
]


def _cell_bg(metric_name: str, val: float) -> str:
    """Return a pale background colour for a metric value."""
    if metric_name == "normalised_stress":
        if val <= 0.2:
            return "#d4edda"
        if val <= 0.5:
            return "#fff3cd"
        return "#f8d7da"
    if metric_name == "silhouette":
        if val >= 0.5:
            return "#d4edda"
        if val >= 0.0:
            return "#fff3cd"
        return "#f8d7da"
    # higher-is-better metrics
    if val >= 0.8:
        return "#d4edda"
    if val >= 0.5:
        return "#fff3cd"
    return "#f8d7da"


def _metric_td(metric_name: str, val: float | None) -> str:
    if val is None:
        return "<td>&mdash;</td>"
    bg = _cell_bg(metric_name, val)
    return f'<td style="background-color:{bg}">{val:.4f}</td>'


def _summary_row(entry: ResultEntry) -> str:
    n_metric_cols = len(METRIC_COLUMNS)
    if entry["dataset_skipped"]:
        reason = entry.get("error", "unknown reason")
        return (
            f"<tr>"
            f"<td>{entry['dataset']}</td>"
            f"<td>&mdash;</td><td>&mdash;</td><td>&mdash;</td>"
            f'<td colspan="{n_metric_cols}" style="color:#856404;font-style:italic">'
            f"Skipped &mdash; {reason}</td>"
            f"</tr>"
        )
    if entry.get("error"):
        return (
            f"<tr>"
            f"<td>{entry['dataset']}</td>"
            f"<td>{entry['method']}</td>"
            f"<td>{entry['n_points']}</td>"
            f"<td>{entry['d_high']}</td>"
            f'<td colspan="{n_metric_cols}" '
            f'style="background-color:#f8d7da;color:#721c24;font-weight:bold">'
            f"FAILED</td>"
            f"</tr>"
        )
    m: dict[str, float] = entry["metrics"] or {}
    metric_cells = "".join(_metric_td(k, m.get(k)) for k, _ in METRIC_COLUMNS)
    return (
        f"<tr>"
        f"<td>{entry['dataset']}</td>"
        f"<td>{entry['method']}</td>"
        f"<td>{entry['n_points']}</td>"
        f"<td>{entry['d_high']}</td>"
        f"{metric_cells}"
        f"</tr>"
    )


def _dataset_row(entry: ResultEntry) -> str:
    """One row for the per-dataset table (no Dataset column)."""
    n_metric_cols = len(METRIC_COLUMNS)
    if entry.get("error"):
        return (
            f"<tr>"
            f"<td>{entry['method']}</td>"
            f"<td>{entry['n_points']}</td>"
            f"<td>{entry['d_high']}</td>"
            f'<td colspan="{n_metric_cols}" '
            f'style="background-color:#f8d7da;color:#721c24;font-weight:bold">'
            f"FAILED</td>"
            f"</tr>"
        )
    m: dict[str, float] = entry["metrics"] or {}
    metric_cells = "".join(_metric_td(k, m.get(k)) for k, _ in METRIC_COLUMNS)
    return (
        f"<tr>"
        f"<td>{entry['method']}</td>"
        f"<td>{entry['n_points']}</td>"
        f"<td>{entry['d_high']}</td>"
        f"{metric_cells}"
        f"</tr>"
    )


def _commentary(ds_entries: list[ResultEntry]) -> str:
    scored = [e for e in ds_entries if e["metrics"] is not None]
    if not scored:
        return "No scored results available."

    parts: list[str] = []

    best_trust = max(scored, key=lambda e: e["metrics"].get("trustworthiness", -1.0))
    tv = best_trust["metrics"].get("trustworthiness", 0.0)
    parts.append(
        f"<strong>{best_trust['method']}</strong> scored highest on trustworthiness ({tv:.3f})."
    )

    best_shep = max(scored, key=lambda e: e["metrics"].get("shepard_goodness", -1.0))
    sv = best_shep["metrics"].get("shepard_goodness", 0.0)
    parts.append(
        f"<strong>{best_shep['method']}</strong> scored highest on Shepard goodness ({sv:.3f})."
    )

    rand_entries = [e for e in scored if e["method"] == "Random"]
    real_entries = [e for e in scored if e["method"] != "Random"]
    if rand_entries and real_entries:
        rand_tv = rand_entries[0]["metrics"].get("trustworthiness", 0.0)
        best_real_tv = max(e["metrics"].get("trustworthiness", 0.0) for e in real_entries)
        if rand_tv < best_real_tv:
            parts.append(
                f"The random baseline scored lower than the best real method on "
                f"trustworthiness ({rand_tv:.3f} vs {best_real_tv:.3f}), as expected."
            )
        else:
            parts.append(
                f"&#9888; The random baseline ({rand_tv:.3f}) did not score clearly "
                f"lower than the best real method ({best_real_tv:.3f}) on trustworthiness. "
                f"This may indicate low intrinsic structure in this dataset."
            )

    return " ".join(parts)


def _dataset_section(ds_name: str, entries: list[ResultEntry]) -> str:
    ds_entries = [e for e in entries if e["dataset"] == ds_name]
    if not ds_entries:
        return ""

    desc = ds_entries[0]["dataset_description"]

    if ds_entries[0].get("dataset_skipped"):
        reason = ds_entries[0].get("error", "unknown reason")
        return (
            f"<h3>{ds_name}</h3>\n"
            f'<p class="desc">{desc}</p>\n'
            f'<p class="skipped">&#9888; Dataset skipped &mdash; {reason}</p>\n'
        )

    header_cells = "".join(f"<th>{label}</th>" for _, label in METRIC_COLUMNS)
    rows_html = "".join(_dataset_row(e) for e in ds_entries)
    table = (
        f"<table><thead>"
        f"<tr><th>Method</th><th>n</th><th>d</th>{header_cells}</tr>"
        f"</thead><tbody>{rows_html}</tbody></table>"
    )
    commentary = _commentary(ds_entries)

    return (
        f"<h3>{ds_name}</h3>\n"
        f'<p class="desc">{desc}</p>\n'
        f"{table}\n"
        f'<p class="commentary">{commentary}</p>\n'
    )


_CSS = """
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  max-width: 1000px;
  margin: 2em auto;
  padding: 0 1em;
  color: #222;
  line-height: 1.5;
}
h1 { border-bottom: 2px solid #2E86AB; padding-bottom: 0.3em; }
h2 { color: #2E86AB; margin-top: 2em; }
h3 { color: #444; margin-top: 1.5em; border-left: 3px solid #ccc; padding-left: 0.5em; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; font-size: 0.88em; }
th, td { border: 1px solid #ccc; padding: 0.4em 0.6em; text-align: left; }
th { background: #f0f6fa; font-weight: 600; }
.meta { color: #666; font-size: 0.9em; }
.desc { color: #555; font-style: italic; margin: 0.3em 0 0.8em; }
.commentary {
  background: #f8f9fa;
  padding: 0.6em 0.8em;
  border-left: 3px solid #2E86AB;
  margin: 0.5em 0 1.5em;
  font-size: 0.9em;
}
.skipped {
  color: #856404;
  background: #fff3cd;
  padding: 0.5em 0.8em;
  border-left: 3px solid #ffc107;
  margin: 0.5em 0 1.5em;
}
"""

_OBSERVATIONS = """
<p>The following properties are expected from a correctly-functioning metric suite:</p>
<ul>
  <li>The <strong>random baseline</strong> (RM-03) should score lowest on every metric
  for every structured dataset. If it does not, something is wrong with the metric
  or the data.</li>
  <li><strong>PCA</strong> should outperform the random baseline on all structured datasets.
  <strong>t-SNE</strong> should outperform PCA on the Swiss Roll and Concentric Circles
  datasets, where the relevant structure is nonlinear and PCA cannot capture it.</li>
  <li>On <strong>Clustered Gaussians</strong>, both PCA and t-SNE should score well &mdash;
  this dataset is intentionally easy and serves as a baseline sanity check.</li>
  <li><strong>MNIST</strong> is the hardest test. Published t-SNE trustworthiness at k=10
  on 5,000-point MNIST subsets typically falls in the 0.85&ndash;0.95 range. PCA on MNIST
  typically scores lower on local metrics (trustworthiness, continuity) but higher on
  global metrics (Shepard goodness).</li>
  <li>The <strong>random data baseline</strong> (DS-05) has no structure. All methods should
  produce low quality scores regardless of which method is used. A method scoring well on
  structureless data is a sign of a degenerate result.</li>
</ul>
"""


def generate_html_report(results: list[ResultEntry]) -> str:
    ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    header_cells = "".join(f"<th>{label}</th>" for _, label in METRIC_COLUMNS)
    summary_rows = "".join(_summary_row(e) for e in results)
    summary_table = (
        f"<table><thead>"
        f"<tr><th>Dataset</th><th>Method</th><th>n</th><th>d</th>{header_cells}</tr>"
        f"</thead><tbody>{summary_rows}</tbody></table>"
    )

    seen: set[str] = set()
    dataset_names: list[str] = []
    for e in results:
        if e["dataset"] not in seen:
            dataset_names.append(e["dataset"])
            seen.add(e["dataset"])

    per_dataset_html = "\n".join(_dataset_section(ds, results) for ds in dataset_names)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RQB Validation Report</title>
<style>{_CSS}</style>
</head>
<body>

<h1>RQB Validation Report</h1>
<p class="meta">Generated {ts}</p>

<h2>Summary</h2>
{summary_table}

<h2>Per-Dataset Results</h2>
{per_dataset_html}

<h2>Observations</h2>
{_OBSERVATIONS}

</body>
</html>"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    all_results = run_evaluation()
    html = generate_html_report(all_results)
    output_path = "validation_report.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nWritten: {output_path}")
    sys.exit(0)
