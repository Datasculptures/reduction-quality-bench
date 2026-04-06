"""Tests for report generation and the public API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rqb.api import evaluate, report

if TYPE_CHECKING:
    import numpy.typing as npt


class TestEvaluate:
    def test_returns_all_keys(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xl = pca_pair
        results = evaluate(xh, xl, k=5, run_sensitivity=False)
        assert "metadata" in results
        assert "metrics" in results
        assert "plots" in results
        assert "trustworthiness" in results["metrics"]
        assert results["metadata"]["k"] == 5

    def test_with_labels(
        self,
        clustered_pair: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xl, labels = clustered_pair
        results = evaluate(xh, xl, k=5, labels=labels, run_sensitivity=False)
        assert "silhouette" in results["metrics"]

    def test_with_sensitivity(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xl = pca_pair
        results = evaluate(xh, xl, k=5, run_sensitivity=True)
        assert "k_sensitivity" in results
        assert "k_sensitivity" in results["plots"]


class TestReport:
    def test_html_output(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]], tmp_path: Path,
    ) -> None:
        xh, xl = pca_pair
        results = evaluate(xh, xl, k=5, run_sensitivity=False)
        paths = report(results, output_dir=tmp_path, fmt="html")
        assert len(paths) == 1
        assert paths[0].suffix == ".html"
        content = paths[0].read_text()
        assert "Reduction Quality Bench" in content
        assert "trustworthiness" in content

    def test_json_output(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]], tmp_path: Path,
    ) -> None:
        xh, xl = pca_pair
        results = evaluate(xh, xl, k=5, run_sensitivity=False)
        paths = report(results, output_dir=tmp_path, fmt="json")
        assert len(paths) == 1
        data = json.loads(paths[0].read_text())
        assert "metrics" in data
        assert "metadata" in data

    def test_both_output(
        self, pca_pair: tuple[npt.NDArray[Any], npt.NDArray[Any]], tmp_path: Path,
    ) -> None:
        xh, xl = pca_pair
        results = evaluate(xh, xl, k=5, run_sensitivity=False)
        paths = report(results, output_dir=tmp_path, fmt="both")
        assert len(paths) == 2
        suffixes = {p.suffix for p in paths}
        assert ".html" in suffixes
        assert ".json" in suffixes
