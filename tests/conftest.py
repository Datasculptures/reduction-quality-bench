"""Shared test fixtures."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(seed=42)


@pytest.fixture
def small_high(rng: np.random.Generator) -> npt.NDArray[Any]:
    return rng.standard_normal((100, 50))


@pytest.fixture
def small_low(rng: np.random.Generator) -> npt.NDArray[Any]:
    return rng.standard_normal((100, 2))


@pytest.fixture
def pca_pair(rng: np.random.Generator) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Good reduction: PCA."""
    x = rng.standard_normal((200, 20))
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return x, xc @ vt[:2].T


@pytest.fixture
def random_pair(rng: np.random.Generator) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Bad reduction: random."""
    return rng.standard_normal((200, 20)), rng.standard_normal((200, 2))


@pytest.fixture
def clustered_pair(
    rng: np.random.Generator,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """3 well-separated clusters with PCA projection and labels."""
    centers = np.array([[0]*5, [10]*5, [-10]*5], dtype=float)
    parts, labs = [], []
    for i, c in enumerate(centers):
        parts.append(rng.standard_normal((50, 5)) + c)
        labs.extend([i] * 50)
    x = np.vstack(parts)
    labels = np.array(labs)
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return x, xc @ vt[:2].T, labels
