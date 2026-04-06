"""Distance computation utilities with sampling support."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors

DEFAULT_DISTANCE_SAMPLE: int = 5_000
DEFAULT_SEED: int = 42


def compute_knn_indices(x: npt.NDArray[Any], k: int) -> npt.NDArray[Any]:
    """Compute k-nearest neighbour indices for each point (excludes self)."""
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", metric="euclidean")
    nn.fit(x)
    indices: npt.NDArray[Any] = nn.kneighbors(x, return_distance=False)[:, 1:]
    return indices


def sampled_pairwise_distances(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    n_samples: int = DEFAULT_DISTANCE_SAMPLE, seed: int = DEFAULT_SEED,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Pairwise distances on a random sample of point pairs."""
    n = x_high.shape[0]
    total_pairs = n * (n - 1) // 2

    if total_pairs <= n_samples:
        d_high: npt.NDArray[Any] = pdist(x_high, metric="euclidean")
        d_low: npt.NDArray[Any] = pdist(x_low, metric="euclidean")
        return d_high, d_low

    rng = np.random.default_rng(seed)
    pair_indices = rng.choice(total_pairs, size=n_samples, replace=False)
    rows, cols = _linear_to_pair_indices(pair_indices, n)

    diff_high = x_high[rows] - x_high[cols]
    d_high_s: npt.NDArray[Any] = np.sqrt(np.sum(diff_high ** 2, axis=1))
    diff_low = x_low[rows] - x_low[cols]
    d_low_s: npt.NDArray[Any] = np.sqrt(np.sum(diff_low ** 2, axis=1))
    return d_high_s, d_low_s


def _linear_to_pair_indices(
    linear_indices: npt.NDArray[Any], n: int,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Convert condensed-form linear indices to (row, col) pairs."""
    b = 2.0 * n - 1.0
    k = linear_indices.astype(np.float64)
    i_float = np.floor((b - np.sqrt(b * b - 8.0 * k)) / 2.0)
    rows = i_float.astype(np.intp)
    cols = (linear_indices - (n * rows - rows * (rows + 1) // 2) + rows + 1).astype(np.intp)
    return rows, cols
