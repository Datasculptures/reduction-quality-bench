"""Public Python API for RQB."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import rqb
from rqb.distances import sampled_pairwise_distances
from rqb.metrics import (
    compute_silhouette,
    continuity,
    distance_correlation,
    global_structure_score,
    knn_preservation,
    local_structure_score,
    normalised_stress,
    per_point_knn_preservation,
    shepard_goodness,
    trustworthiness,
)
from rqb.plots import (
    comparison_metric_chart,
    k_sensitivity_plot,
    metric_summary_chart,
    neighbourhood_preservation_map,
    shepard_diagram,
)
from rqb.report import (
    generate_comparison_html,
    generate_comparison_json,
    generate_html,
    generate_json,
)
from rqb.sensitivity import k_sensitivity
from rqb.validation import validate_k, validate_labels, validate_pair

if TYPE_CHECKING:
    import numpy.typing as npt


def evaluate(
    x_high: npt.NDArray[Any],
    x_low: npt.NDArray[Any],
    k: int = 10,
    labels: npt.NDArray[Any] | None = None,
    method: str = "",
    max_rows: int = 50_000,
    run_sensitivity: bool = True,
) -> dict[str, Any]:
    """Evaluate the quality of a dimensionality reduction.

    Args:
        x_high: High-dimensional data, shape (n, d_high).
        x_low: Low-dimensional projection, shape (n, d_low).
        k: Neighbourhood size for local metrics.
        labels: Optional cluster/class labels for silhouette score.
        method: Optional name of the reduction method (for the report).
        max_rows: Maximum allowed data points.
        run_sensitivity: Whether to run k-sensitivity analysis.

    Returns:
        Results dictionary with keys: metadata, metrics, plots, k_sensitivity.
    """
    validate_pair(x_high, x_low, max_rows=max_rows)
    validate_k(k, x_high.shape[0])
    if labels is not None:
        validate_labels(labels, x_high.shape[0])

    n, d_h = x_high.shape
    d_l = x_low.shape[1]
    ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # --- Core metrics ---
    metrics: dict[str, float] = {
        "trustworthiness": trustworthiness(x_high, x_low, k),
        "continuity": continuity(x_high, x_low, k),
        "knn_preservation": knn_preservation(x_high, x_low, k),
        "shepard_goodness": shepard_goodness(x_high, x_low),
        "normalised_stress": normalised_stress(x_high, x_low),
        "distance_correlation": distance_correlation(x_high, x_low),
        "local_structure_score": local_structure_score(x_high, x_low, k),
        "global_structure_score": global_structure_score(x_high, x_low),
    }
    if labels is not None:
        metrics["silhouette"] = compute_silhouette(x_low, labels)

    # --- Plots ---
    d_high_arr, d_low_arr = sampled_pairwise_distances(x_high, x_low)
    pp_scores = per_point_knn_preservation(x_high, x_low, k)

    plots: dict[str, str] = {
        "metric_summary": metric_summary_chart(metrics),
        "shepard_diagram": shepard_diagram(d_high_arr, d_low_arr),
    }

    if d_l <= 2:
        plots["neighbourhood_preservation"] = neighbourhood_preservation_map(x_low, pp_scores)

    # --- k-sensitivity ---
    ksens: dict[str, Any] = {}
    if run_sensitivity:
        ksens = k_sensitivity(x_high, x_low)
        plots["k_sensitivity"] = k_sensitivity_plot(
            ksens["k_values"], ksens["trustworthiness"], ksens["continuity"],  # type: ignore[arg-type]
        )

    results: dict[str, Any] = {
        "metadata": {
            "n_points": n,
            "d_high": d_h,
            "d_low": d_l,
            "k": k,
            "method": method,
            "timestamp": ts,
            "rqb_version": rqb.__version__,
        },
        "metrics": metrics,
        "plots": plots,
    }
    if ksens:
        results["k_sensitivity"] = ksens

    return results


def compare(
    x_high: npt.NDArray[Any],
    x_low_a: npt.NDArray[Any],
    x_low_b: npt.NDArray[Any],
    k: int = 10,
    labels: npt.NDArray[Any] | None = None,
    method_a: str = "",
    method_b: str = "",
    max_rows: int = 50_000,
    run_sensitivity: bool = True,
) -> dict[str, Any]:
    """Compare two dimensionality reductions of the same high-D data.

    Runs evaluate() on each reduction independently, then computes a delta
    (B minus A) for every shared metric.

    Args:
        x_high: High-dimensional data, shape (n, d_high).
        x_low_a: First low-dimensional projection, shape (n, d_low_a).
        x_low_b: Second low-dimensional projection, shape (n, d_low_b).
        k: Neighbourhood size for local metrics.
        labels: Optional cluster/class labels for silhouette score.
        method_a: Display name for the first reduction.
        method_b: Display name for the second reduction.
        max_rows: Maximum allowed data points.
        run_sensitivity: Whether to run k-sensitivity analysis on each reduction.

    Returns:
        Dictionary with keys: mode, result_a, result_b, delta, plots.
        delta values are (B - A); positive means B is better for higher-is-better
        metrics and worse for normalised_stress.
    """
    result_a = evaluate(
        x_high, x_low_a, k=k, labels=labels, method=method_a,
        max_rows=max_rows, run_sensitivity=run_sensitivity,
    )
    result_b = evaluate(
        x_high, x_low_b, k=k, labels=labels, method=method_b,
        max_rows=max_rows, run_sensitivity=run_sensitivity,
    )

    metrics_a = result_a["metrics"]
    metrics_b = result_b["metrics"]
    delta = {key: metrics_b[key] - metrics_a[key] for key in metrics_a if key in metrics_b}

    plots: dict[str, str] = {
        "comparison_chart": comparison_metric_chart(
            metrics_a, metrics_b,
            label_a=method_a or "A",
            label_b=method_b or "B",
        ),
    }

    return {
        "mode": "comparison",
        "result_a": result_a,
        "result_b": result_b,
        "delta": delta,
        "plots": plots,
    }


def report(
    results: dict[str, Any],
    output_dir: str | Path = ".",
    fmt: str = "both",
) -> list[Path]:
    """Generate report file(s) from evaluation or comparison results.

    Args:
        results: Output of evaluate() or compare().
        output_dir: Directory for output files.
        fmt: 'html', 'json', or 'both'.

    Returns:
        List of paths to generated files.
    """
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    paths: list[Path] = []
    is_comparison = results.get("mode") == "comparison"

    if fmt in ("html", "both"):
        stem = "rqb_comparison" if is_comparison else "rqb_report"
        html_path = out / f"{stem}_{ts}.html"
        if is_comparison:
            generate_comparison_html(results, html_path)
        else:
            generate_html(results, html_path)
        paths.append(html_path)

    if fmt in ("json", "both"):
        stem = "rqb_comparison" if is_comparison else "rqb_results"
        json_path = out / f"{stem}_{ts}.json"
        if is_comparison:
            generate_comparison_json(results, json_path)
        else:
            generate_json(results, json_path)
        paths.append(json_path)

    return paths
