"""Tests for comparative mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from rqb.api import compare, report
from rqb.cli import main

if TYPE_CHECKING:
    import numpy.typing as npt


@pytest.fixture
def compare_triple(
    rng: np.random.Generator,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """PCA projection (good) vs random noise (bad) from the same high-D data."""
    x = rng.standard_normal((100, 20))
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    x_pca = xc @ vt[:2].T
    x_rand = rng.standard_normal((100, 2))
    return x, x_pca, x_rand


class TestCompare:
    def test_result_keys(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, run_sensitivity=False)
        assert results["mode"] == "comparison"
        assert "result_a" in results
        assert "result_b" in results
        assert "delta" in results
        assert "plots" in results
        assert "comparison_chart" in results["plots"]

    def test_each_result_has_metrics(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, run_sensitivity=False)
        assert "trustworthiness" in results["result_a"]["metrics"]
        assert "trustworthiness" in results["result_b"]["metrics"]

    def test_delta_sign(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        """A=PCA (good), B=random (bad): delta should be negative for most metrics."""
        xh, x_pca, x_rand = compare_triple
        results = compare(xh, x_pca, x_rand, k=5, run_sensitivity=False)
        # trustworthiness of random < PCA, so delta (B-A) should be negative
        assert results["delta"]["trustworthiness"] < 0

    def test_delta_keys_match_shared_metrics(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, run_sensitivity=False)
        shared = set(results["result_a"]["metrics"]) & set(results["result_b"]["metrics"])
        assert set(results["delta"].keys()) == shared

    def test_method_labels_in_metadata(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, method_a="UMAP", method_b="t-SNE", run_sensitivity=False)
        assert results["result_a"]["metadata"]["method"] == "UMAP"
        assert results["result_b"]["metadata"]["method"] == "t-SNE"

    def test_with_sensitivity(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, run_sensitivity=True)
        assert "k_sensitivity" in results["result_a"]
        assert "k_sensitivity" in results["result_b"]
        assert "k_sensitivity" in results["result_a"]["plots"]
        assert "k_sensitivity" in results["result_b"]["plots"]


class TestCompareReport:
    def test_html_comparison_output(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
        tmp_path: Path,
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, method_a="UMAP", method_b="t-SNE", run_sensitivity=False)
        paths = report(results, output_dir=tmp_path, fmt="html")
        assert len(paths) == 1
        html_path = paths[0]
        assert "comparison" in html_path.name
        assert html_path.suffix == ".html"
        content = html_path.read_text()
        assert "Comparison Report" in content
        assert "UMAP" in content
        assert "t-SNE" in content
        assert "trustworthiness" in content

    def test_json_comparison_output(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
        tmp_path: Path,
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, run_sensitivity=False)
        paths = report(results, output_dir=tmp_path, fmt="json")
        assert len(paths) == 1
        data = json.loads(paths[0].read_text())
        assert data["mode"] == "comparison"
        assert "result_a" in data
        assert "result_b" in data
        assert "delta" in data
        assert "metrics" in data["result_a"]
        assert "metrics" in data["result_b"]

    def test_both_comparison_output(
        self,
        compare_triple: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
        tmp_path: Path,
    ) -> None:
        xh, xa, xb = compare_triple
        results = compare(xh, xa, xb, k=5, run_sensitivity=False)
        paths = report(results, output_dir=tmp_path, fmt="both")
        assert len(paths) == 2
        assert any(p.suffix == ".html" for p in paths)
        assert any(p.suffix == ".json" for p in paths)


class TestCompareCLI:
    def _save_triple(
        self, tmp_path: Path,
    ) -> tuple[Path, Path, Path]:
        rng = np.random.default_rng(7)
        xh = rng.standard_normal((50, 10))
        xc = xh - xh.mean(axis=0)
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        xa = xc @ vt[:2].T
        xb = rng.standard_normal((50, 2))
        hp = tmp_path / "hd.npy"
        ap = tmp_path / "ld_a.npy"
        bp = tmp_path / "ld_b.npy"
        np.save(hp, xh)
        np.save(ap, xa)
        np.save(bp, xb)
        return hp, ap, bp

    def test_comparison_mode_success(self, tmp_path: Path) -> None:
        hp, ap, bp = self._save_triple(tmp_path)
        out = tmp_path / "out"
        code = main([
            "--high", str(hp),
            "--low-a", str(ap),
            "--low-b", str(bp),
            "--output", str(out),
            "--k", "5",
            "--no-sensitivity",
            "--quiet",
        ])
        assert code == 0
        files = list(out.iterdir())
        assert any("comparison" in f.name and f.suffix == ".html" for f in files)
        assert any("comparison" in f.name and f.suffix == ".json" for f in files)

    def test_missing_low_b(self, tmp_path: Path) -> None:
        hp, ap, _ = self._save_triple(tmp_path)
        code = main([
            "--high", str(hp),
            "--low-a", str(ap),
            "--quiet",
        ])
        assert code == 1

    def test_low_and_low_a_conflict(self, tmp_path: Path) -> None:
        hp, ap, bp = self._save_triple(tmp_path)
        code = main([
            "--high", str(hp),
            "--low", str(ap),
            "--low-a", str(ap),
            "--low-b", str(bp),
            "--quiet",
        ])
        assert code == 1

    def test_no_low_flag(self, tmp_path: Path) -> None:
        hp, _, _ = self._save_triple(tmp_path)
        code = main(["--high", str(hp), "--quiet"])
        assert code == 1

    def test_method_labels_passed(self, tmp_path: Path) -> None:
        hp, ap, bp = self._save_triple(tmp_path)
        out = tmp_path / "out"
        code = main([
            "--high", str(hp),
            "--low-a", str(ap),
            "--low-b", str(bp),
            "--method-a", "UMAP",
            "--method-b", "t-SNE",
            "--output", str(out),
            "--format", "json",
            "--no-sensitivity",
            "--quiet",
        ])
        assert code == 0
        json_file = next(f for f in out.iterdir() if f.suffix == ".json")
        data = json.loads(json_file.read_text())
        assert data["result_a"]["metadata"]["method"] == "UMAP"
        assert data["result_b"]["metadata"]["method"] == "t-SNE"
