"""Core quality metrics for dimensionality reduction evaluation.

All functions are pure: accept arrays, return scalars, no I/O, deterministic.

References:
- Trustworthiness & Continuity: Venna & Kaski, 2006
- Shepard Goodness: Shepard, 1962 (Spearman rank correlation)
- Normalised Stress: Kruskal, 1964 (stress-1)
- kNN Preservation: standard Jaccard index
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score as sklearn_silhouette

from rqb.distances import (
    DEFAULT_DISTANCE_SAMPLE,
    DEFAULT_SEED,
    compute_knn_indices,
    sampled_pairwise_distances,
)


def trustworthiness(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any], k: int = 10,
) -> float:
    """Trustworthiness: are projected neighbours genuine? [0,1], 1=perfect."""
    n = x_high.shape[0]
    nn_high = compute_knn_indices(x_high, k)
    nn_low = compute_knn_indices(x_low, k)
    nn_high_full = compute_knn_indices(x_high, n - 1)

    penalty = 0.0
    for i in range(n):
        high_set = set(nn_high[i].tolist())
        rank_lookup: dict[int, int] = {}
        for rank_idx, idx in enumerate(nn_high_full[i].tolist()):
            rank_lookup[idx] = rank_idx
        for j in nn_low[i].tolist():
            if j not in high_set:
                penalty += rank_lookup[j] - k

    norm = n * k * (2 * n - 3 * k - 1) / 2.0 if n > 2 * k else 1.0
    if norm == 0.0:
        return 1.0
    return float(1.0 - (2.0 / norm) * penalty)


def continuity(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any], k: int = 10,
) -> float:
    """Continuity: are original neighbours preserved? [0,1], 1=perfect."""
    n = x_high.shape[0]
    nn_high = compute_knn_indices(x_high, k)
    nn_low = compute_knn_indices(x_low, k)
    nn_low_full = compute_knn_indices(x_low, n - 1)

    penalty = 0.0
    for i in range(n):
        low_set = set(nn_low[i].tolist())
        rank_lookup: dict[int, int] = {}
        for rank_idx, idx in enumerate(nn_low_full[i].tolist()):
            rank_lookup[idx] = rank_idx
        for j in nn_high[i].tolist():
            if j not in low_set:
                penalty += rank_lookup[j] - k

    norm = n * k * (2 * n - 3 * k - 1) / 2.0 if n > 2 * k else 1.0
    if norm == 0.0:
        return 1.0
    return float(1.0 - (2.0 / norm) * penalty)


def knn_preservation(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any], k: int = 10,
) -> float:
    """Mean per-point Jaccard index of kNN sets. [0,1], 1=perfect."""
    n = x_high.shape[0]
    nn_high = compute_knn_indices(x_high, k)
    nn_low = compute_knn_indices(x_low, k)
    total = 0.0
    for i in range(n):
        h = set(nn_high[i].tolist())
        lo = set(nn_low[i].tolist())
        union = len(h | lo)
        total += len(h & lo) / union if union > 0 else 0.0
    return float(total / n)


def per_point_knn_preservation(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any], k: int = 10,
) -> npt.NDArray[Any]:
    """Per-point Jaccard scores for neighbourhood preservation map."""
    n = x_high.shape[0]
    nn_high = compute_knn_indices(x_high, k)
    nn_low = compute_knn_indices(x_low, k)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        h = set(nn_high[i].tolist())
        lo = set(nn_low[i].tolist())
        union = len(h | lo)
        scores[i] = len(h & lo) / union if union > 0 else 0.0
    return scores


def shepard_goodness(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    n_samples: int = DEFAULT_DISTANCE_SAMPLE, seed: int = DEFAULT_SEED,
) -> float:
    """Spearman rank correlation of pairwise distances. [-1,1], 1=perfect."""
    d_high, d_low = sampled_pairwise_distances(x_high, x_low, n_samples, seed)
    if np.std(d_high) == 0.0 or np.std(d_low) == 0.0:
        return 0.0
    corr: float
    corr, _ = spearmanr(d_high, d_low)
    return float(corr)


def normalised_stress(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    n_samples: int = DEFAULT_DISTANCE_SAMPLE, seed: int = DEFAULT_SEED,
) -> float:
    """Kruskal stress-1. [0,inf), 0=perfect."""
    d_high, d_low = sampled_pairwise_distances(x_high, x_low, n_samples, seed)
    denom = float(np.sum(d_high ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sqrt(np.sum((d_high - d_low) ** 2) / denom))


def distance_correlation(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    n_samples: int = DEFAULT_DISTANCE_SAMPLE, seed: int = DEFAULT_SEED,
) -> float:
    """Pearson correlation between pairwise distances. [-1,1], 1=perfect."""
    d_high, d_low = sampled_pairwise_distances(x_high, x_low, n_samples, seed)
    if np.std(d_high) == 0.0 or np.std(d_low) == 0.0:
        return 0.0
    corr_matrix: npt.NDArray[Any] = np.corrcoef(d_high, d_low)
    return float(corr_matrix[0, 1])


def compute_silhouette(x_low: npt.NDArray[Any], labels: npt.NDArray[Any]) -> float:
    """Silhouette score on projected data. [-1,1], 1=perfect separation."""
    return float(sklearn_silhouette(x_low, labels))


def local_structure_score(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any], k: int = 10,
) -> float:
    """Mean of trustworthiness and continuity. [0,1]."""
    t = trustworthiness(x_high, x_low, k)
    c = continuity(x_high, x_low, k)
    return (t + c) / 2.0


def global_structure_score(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    n_samples: int = DEFAULT_DISTANCE_SAMPLE, seed: int = DEFAULT_SEED,
) -> float:
    """Mean of Shepard goodness and (1 - stress), clamped to [0,1]."""
    sg = shepard_goodness(x_high, x_low, n_samples, seed)
    ns = normalised_stress(x_high, x_low, n_samples, seed)
    stress_complement = max(0.0, 1.0 - ns)
    return (sg + stress_complement) / 2.0
