"""Tests for k-sensitivity analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rqb.sensitivity import k_sensitivity

if TYPE_CHECKING:
    import numpy.typing as npt


class TestKSensitivity:
    def test_default_k_values(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xl = pca_pair
        result = k_sensitivity(xh, xl)
        assert "k_values" in result
        assert "trustworthiness" in result
        assert "continuity" in result
        assert len(result["k_values"]) == len(result["trustworthiness"])

    def test_custom_k(self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]]) -> None:
        xh, xl = pca_pair
        result = k_sensitivity(xh, xl, k_values=[5, 10, 15])
        assert result["k_values"] == [5, 10, 15]
        assert len(result["trustworthiness"]) == 3

    def test_values_in_range(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xl = pca_pair
        result = k_sensitivity(xh, xl, k_values=[5, 10])
        for v in result["trustworthiness"]:
            assert 0.0 <= v <= 1.0  # type: ignore[operator]
        for v in result["continuity"]:
            assert 0.0 <= v <= 1.0  # type: ignore[operator]
