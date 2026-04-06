"""Tests for the validation module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from rqb.validation import (
    ValidationError,
    check_constant_columns,
    load_array,
    validate_array,
    validate_file_size,
    validate_input_path,
    validate_k,
    validate_labels,
    validate_output_dir,
    validate_pair,
)


class TestValidateInputPath:
    def test_valid(self, tmp_path: Path) -> None:
        f = tmp_path / "d.npy"
        np.save(f, np.array([1,2,3]))
        assert validate_input_path(f).is_absolute()

    def test_missing(self) -> None:
        with pytest.raises(ValidationError, match="not found"):
            validate_input_path("/no/such/file.npy")

    def test_dir(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="regular file"):
            validate_input_path(tmp_path)

    def test_null(self) -> None:
        with pytest.raises(ValidationError, match="null"):
            validate_input_path("f\x00.npy")


class TestValidateOutputDir:
    def test_existing(self, tmp_path: Path) -> None:
        assert validate_output_dir(tmp_path).is_dir()

    def test_creates(self, tmp_path: Path) -> None:
        assert validate_output_dir(tmp_path / "a" / "b").is_dir()

    def test_file_not_dir(self, tmp_path: Path) -> None:
        f = tmp_path / "x"
        f.write_text("y")
        with pytest.raises(ValidationError, match="not a directory"):
            validate_output_dir(f)


class TestValidateFileSize:
    def test_ok(self, tmp_path: Path) -> None:
        f = tmp_path / "d.npy"
        np.save(f, np.zeros(10))
        validate_file_size(f)

    def test_big(self, tmp_path: Path) -> None:
        f = tmp_path / "d.npy"
        np.save(f, np.zeros(10))
        with pytest.raises(ValidationError, match="exceeds"):
            validate_file_size(f, max_bytes=10)

    def test_empty(self, tmp_path: Path) -> None:
        f = tmp_path / "d.npy"
        f.write_bytes(b"")
        with pytest.raises(ValidationError, match="empty"):
            validate_file_size(f)


class TestValidateArray:
    def test_ok(self) -> None:
        validate_array(np.zeros((10, 5)), "t")

    def test_not_np(self) -> None:
        with pytest.raises(ValidationError, match="NumPy"):
            validate_array([[1]], "t")  # type: ignore[arg-type]

    def test_1d(self) -> None:
        with pytest.raises(ValidationError, match="2D"):
            validate_array(np.array([1,2,3]), "t")

    def test_few_rows(self) -> None:
        with pytest.raises(ValidationError, match="at least"):
            validate_array(np.zeros((2, 3)), "t")

    def test_many_rows(self) -> None:
        with pytest.raises(ValidationError, match="exceeds"):
            validate_array(np.zeros((100, 3)), "t", max_rows=50)

    def test_nan(self) -> None:
        with pytest.raises(ValidationError, match="NaN"):
            validate_array(np.array([[1, np.nan], [2, 3], [4, 5]]), "t")

    def test_inf(self) -> None:
        with pytest.raises(ValidationError, match="Inf"):
            validate_array(np.array([[1, np.inf], [2, 3], [4, 5]]), "t")

    def test_non_numeric(self) -> None:
        with pytest.raises(ValidationError, match="numeric"):
            validate_array(np.array([["a","b"],["c","d"],["e","f"]]), "t")


class TestCheckConstant:
    def test_none(self) -> None:
        assert check_constant_columns(np.array([[1,2],[3,4],[5,6]], dtype=float), "t") == []

    def test_one(self) -> None:
        assert check_constant_columns(np.array([[1,5,3],[2,5,4],[3,5,5]], dtype=float), "t") == [1]


class TestValidatePair:
    def test_ok(self, small_high: npt.NDArray[Any], small_low: npt.NDArray[Any]) -> None:
        validate_pair(small_high, small_low)

    def test_row_mismatch(self) -> None:
        with pytest.raises(ValidationError, match="mismatch"):
            validate_pair(np.zeros((10, 5)), np.zeros((9, 2)))

    def test_cols(self) -> None:
        with pytest.raises(ValidationError, match="fewer"):
            validate_pair(np.zeros((10, 5)), np.zeros((10, 5)))


class TestValidateK:
    def test_ok(self) -> None:
        validate_k(10, 100)

    def test_zero(self) -> None:
        with pytest.raises(ValidationError):
            validate_k(0, 100)

    def test_too_big(self) -> None:
        with pytest.raises(ValidationError):
            validate_k(100, 100)


class TestValidateLabels:
    def test_ok(self) -> None:
        validate_labels(np.array([0,1,0,1]), 4)

    def test_wrong_len(self) -> None:
        with pytest.raises(ValidationError, match="entries"):
            validate_labels(np.array([0,1]), 4)

    def test_one_class(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            validate_labels(np.array([0,0,0]), 3)


class TestLoadArray:
    def test_npy(self, tmp_path: Path) -> None:
        a = np.array([[1.0,2],[3,4],[5,6]])
        f = tmp_path / "d.npy"
        np.save(f, a)
        np.testing.assert_array_equal(load_array(f), a)

    def test_csv(self, tmp_path: Path) -> None:
        a = np.array([[1.0,2],[3,4],[5,6]])
        f = tmp_path / "d.csv"
        np.savetxt(f, a, delimiter=",")
        np.testing.assert_array_almost_equal(load_array(f), a)

    def test_bad_format(self, tmp_path: Path) -> None:
        f = tmp_path / "d.xlsx"
        f.write_text("x")
        with pytest.raises(ValidationError, match="Unsupported"):
            load_array(f)

    def test_1d_reshaped(self, tmp_path: Path) -> None:
        f = tmp_path / "d.npy"
        np.save(f, np.array([1.0,2,3]))
        assert load_array(f).shape == (3, 1)

    def test_pickle_blocked(self, tmp_path: Path) -> None:
        f = tmp_path / "d.npy"
        np.save(f, np.array([1], dtype=object), allow_pickle=True)
        with pytest.raises(ValidationError, match="Failed"):
            load_array(f)
