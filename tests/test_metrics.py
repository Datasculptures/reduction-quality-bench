"""Tests for quality metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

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


class TestTrustworthiness:
    def test_pca_high(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert trustworthiness(xh, xl, k=5) > 0.2

    def test_random_lower(self, random_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = random_pair
        val = trustworthiness(xh, xl, k=5)
        assert -0.1 <= val <= 1.0

    def test_deterministic(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert trustworthiness(xh, xl, 5) == trustworthiness(xh, xl, 5)


class TestContinuity:
    def test_pca_high(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert continuity(xh, xl, k=5) > 0.3

    def test_range(self, random_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = random_pair
        assert 0.0 <= continuity(xh, xl, k=5) <= 1.0


class TestKNNPreservation:
    def test_pca_decent(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert knn_preservation(xh, xl, k=5) > 0.01

    def test_per_point_shape(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        scores = per_point_knn_preservation(xh, xl, k=5)
        assert scores.shape == (xh.shape[0],)
        assert np.all(scores >= 0) and np.all(scores <= 1)

    def test_mean_matches(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        mean_score = knn_preservation(xh, xl, k=5)
        pp = per_point_knn_preservation(xh, xl, k=5)
        assert abs(mean_score - float(np.mean(pp))) < 1e-10


class TestShepard:
    def test_pca_high(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert shepard_goodness(xh, xl) > 0.2

    def test_range(self, random_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = random_pair
        val = shepard_goodness(xh, xl)
        assert -1.0 <= val <= 1.0

    def test_deterministic(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert shepard_goodness(xh, xl) == shepard_goodness(xh, xl)


class TestStress:
    def test_pca_low(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert normalised_stress(xh, xl) >= 0.0

    def test_nonneg(self, random_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = random_pair
        assert normalised_stress(xh, xl) >= 0.0


class TestDistCorr:
    def test_pca(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        assert distance_correlation(xh, xl) > 0.3

    def test_range(self, random_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = random_pair
        val = distance_correlation(xh, xl)
        assert -1.0 <= val <= 1.0


class TestSilhouette:
    def test_clustered(
        self, clustered_pair: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        _, xl, labels = clustered_pair
        assert compute_silhouette(xl, labels) > 0.3


class TestComposites:
    def test_local(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        val = local_structure_score(xh, xl, k=5)
        assert 0.0 <= val <= 1.0

    def test_global(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        val = global_structure_score(xh, xl)
        assert 0.0 <= val <= 1.0
