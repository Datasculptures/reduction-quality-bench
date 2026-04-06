"""Tests for distance utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist

from rqb.distances import _linear_to_pair_indices, compute_knn_indices, sampled_pairwise_distances


class TestKNN:
    def test_shape(self, small_high: npt.NDArray[Any]) -> None:
        idx = compute_knn_indices(small_high, 5)
        assert idx.shape == (100, 5)

    def test_no_self(self, small_high: npt.NDArray[Any]) -> None:
        idx = compute_knn_indices(small_high, 5)
        for i in range(idx.shape[0]):
            assert i not in idx[i]


class TestSampledDistances:
    def test_small_exact(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((10, 5))
        y = rng.standard_normal((10, 2))
        dh, _dl = sampled_pairwise_distances(x, y, n_samples=999)
        assert len(dh) == 10 * 9 // 2
        np.testing.assert_array_almost_equal(dh, pdist(x))

    def test_sampled_deterministic(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 10))
        y = rng.standard_normal((200, 2))
        dh1, _dl1 = sampled_pairwise_distances(x, y, n_samples=500, seed=7)
        dh2, _dl2 = sampled_pairwise_distances(x, y, n_samples=500, seed=7)
        np.testing.assert_array_equal(dh1, dh2)

    def test_sampled_count(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 10))
        y = rng.standard_normal((200, 2))
        dh, _dl = sampled_pairwise_distances(x, y, n_samples=500)
        assert len(dh) == 500


class TestLinearToPair:
    def test_known(self) -> None:
        # n=4: pairs are (0,1),(0,2),(0,3),(1,2),(1,3),(2,3) = indices 0..5
        rows, cols = _linear_to_pair_indices(np.arange(6), 4)
        expected_r = [0, 0, 0, 1, 1, 2]
        expected_c = [1, 2, 3, 2, 3, 3]
        np.testing.assert_array_equal(rows, expected_r)
        np.testing.assert_array_equal(cols, expected_c)
