"""Diagnostic visualisations for RQB reports.

All plots use matplotlib Agg backend (no GUI). Returns base64-encoded PNGs
for embedding in HTML reports.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt


def _fig_to_base64(fig: matplotlib.figure.Figure) -> str:
    """Render a figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def shepard_diagram(
    d_high: npt.NDArray[Any], d_low: npt.NDArray[Any],
) -> str:
    """Shepard diagram: high-D distances vs low-D distances."""
    fig, ax = plt.subplots(figsize=(5, 5))
    n_plot = min(len(d_high), 5000)
    idx = np.linspace(0, len(d_high) - 1, n_plot, dtype=int)
    ax.scatter(d_high[idx], d_low[idx], alpha=0.15, s=4, color="#2E86AB", rasterized=True)
    lo = 0.0
    hi = float(max(np.max(d_high[idx]), np.max(d_low[idx])))
    ax.plot([lo, hi], [lo, hi], "--", color="#E84855", linewidth=1, label="perfect")
    ax.set_xlabel("High-D distance")
    ax.set_ylabel("Low-D distance")
    ax.set_title("Shepard Diagram")
    ax.legend(fontsize=8)
    return _fig_to_base64(fig)


def neighbourhood_preservation_map(
    x_low: npt.NDArray[Any], scores: npt.NDArray[Any],
) -> str:
    """Colour-mapped scatter of per-point kNN Jaccard on the 2D projection."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        x_low[:, 0], x_low[:, 1], c=scores, cmap="viridis",
        vmin=0.0, vmax=1.0, s=8, alpha=0.7, rasterized=True,
    )
    fig.colorbar(sc, ax=ax, label="kNN Jaccard")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_title("Neighbourhood Preservation")
    return _fig_to_base64(fig)


def metric_summary_chart(metrics: dict[str, float]) -> str:
    """Bar chart of normalised metrics with red/amber/green bands."""
    # Normalise: for stress (lower=better), show 1-stress clamped to [0,1]
    display: dict[str, float] = {}
    for name, val in metrics.items():
        if name == "normalised_stress":
            display["1 - stress"] = max(0.0, min(1.0, 1.0 - val))
        elif name in ("shepard_goodness", "distance_correlation"):
            display[name] = max(0.0, min(1.0, val))
        else:
            display[name] = max(0.0, min(1.0, val))

    names = list(display.keys())
    values = list(display.values())

    fig, ax = plt.subplots(figsize=(7, max(3, len(names) * 0.5)))
    colours = []
    for v in values:
        if v >= 0.8:
            colours.append("#44AF69")
        elif v >= 0.5:
            colours.append("#F8C630")
        else:
            colours.append("#E84855")

    y_pos = list(range(len(names)))
    ax.barh(y_pos, values, color=colours, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score (higher = better)")
    ax.set_title("Metric Summary")
    for i, v in enumerate(values):
        ax.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    return _fig_to_base64(fig)


def comparison_metric_chart(
    metrics_a: dict[str, float],
    metrics_b: dict[str, float],
    label_a: str = "A",
    label_b: str = "B",
) -> str:
    """Grouped bar chart comparing two reductions across all shared metrics.

    Args:
        metrics_a: Metric scores for reduction A.
        metrics_b: Metric scores for reduction B.
        label_a: Display name for reduction A.
        label_b: Display name for reduction B.

    Returns:
        Base64-encoded PNG string.
    """

    def _norm(name: str, val: float) -> float:
        if name == "normalised_stress":
            return max(0.0, min(1.0, 1.0 - val))
        return max(0.0, min(1.0, val))

    shared = [k for k in metrics_a if k in metrics_b]
    vals_a = [_norm(k, metrics_a[k]) for k in shared]
    vals_b = [_norm(k, metrics_b[k]) for k in shared]
    display_names = ["1 - stress" if k == "normalised_stress" else k for k in shared]

    n = len(shared)
    y_pos = np.arange(n)
    bar_h = 0.35

    fig, ax = plt.subplots(figsize=(8, max(4, n * 0.75)))
    ax.barh(y_pos - bar_h / 2, vals_a, height=bar_h, color="#2E86AB",
            label=label_a or "A", alpha=0.85)
    ax.barh(y_pos + bar_h / 2, vals_b, height=bar_h, color="#F5A623",
            label=label_b or "B", alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names, fontsize=9)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("Score (higher = better)")
    ax.set_title("Metric Comparison")
    ax.axvline(x=0.8, color="#44AF69", linestyle=":", alpha=0.5, linewidth=1)
    ax.axvline(x=0.5, color="#F8C630", linestyle=":", alpha=0.5, linewidth=1)
    ax.legend(fontsize=9, loc="lower right")

    for i, (va, vb) in enumerate(zip(vals_a, vals_b, strict=True)):
        ax.text(va + 0.02, i - bar_h / 2, f"{va:.3f}", va="center", fontsize=7)
        ax.text(vb + 0.02, i + bar_h / 2, f"{vb:.3f}", va="center", fontsize=7)

    fig.tight_layout()
    return _fig_to_base64(fig)


def k_sensitivity_plot(
    k_values: list[int],
    trust_values: list[float],
    cont_values: list[float],
) -> str:
    """Trustworthiness and continuity across a range of k values."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, trust_values, "o-", color="#2E86AB", label="Trustworthiness", markersize=4)
    ax.plot(k_values, cont_values, "s-", color="#E84855", label="Continuity", markersize=4)
    ax.set_xlabel("k (neighbourhood size)")
    ax.set_ylabel("Score")
    ax.set_title("k-Sensitivity")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return _fig_to_base64(fig)
