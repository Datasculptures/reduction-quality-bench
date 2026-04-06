"""Tests for the CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rqb.cli import main


class TestCLI:
    def _save_pair(self, tmp_path: Path) -> tuple[Path, Path]:
        rng = np.random.default_rng(99)
        xh = rng.standard_normal((50, 10))
        xc = xh - xh.mean(axis=0)
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        xl = xc @ vt[:2].T
        hp = tmp_path / "hd.npy"
        lp = tmp_path / "ld.npy"
        np.save(hp, xh)
        np.save(lp, xl)
        return hp, lp

    def test_success(self, tmp_path: Path) -> None:
        hp, lp = self._save_pair(tmp_path)
        out = tmp_path / "out"
        code = main([
            "--high", str(hp), "--low", str(lp),
            "--output", str(out), "--k", "5",
            "--no-sensitivity", "--quiet",
        ])
        assert code == 0
        files = list(out.iterdir())
        assert any(f.suffix == ".html" for f in files)
        assert any(f.suffix == ".json" for f in files)

    def test_missing_file(self, tmp_path: Path) -> None:
        code = main([
            "--high", str(tmp_path / "nope.npy"),
            "--low", str(tmp_path / "nope2.npy"),
            "--quiet",
        ])
        assert code == 1

    def test_json_only(self, tmp_path: Path) -> None:
        hp, lp = self._save_pair(tmp_path)
        out = tmp_path / "out"
        code = main([
            "--high", str(hp), "--low", str(lp),
            "--output", str(out), "--format", "json",
            "--no-sensitivity", "--quiet",
        ])
        assert code == 0
        files = list(out.iterdir())
        assert all(f.suffix == ".json" for f in files)
