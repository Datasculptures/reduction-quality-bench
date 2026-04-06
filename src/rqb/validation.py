"""Input validation and security checks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class ValidationError(Exception):
    """Raised when input validation fails."""


DEFAULT_MAX_ROWS: int = 50_000
DEFAULT_MAX_FILE_BYTES: int = 500 * 1024 * 1024
MIN_POINTS: int = 3
MIN_K: int = 1


def validate_input_path(path: str | Path) -> Path:
    """Resolve and validate an input file path."""
    if "\x00" in str(path):
        raise ValidationError("File path contains null bytes.")
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise ValidationError(f"File not found: {resolved.name}")
    if not resolved.is_file():
        raise ValidationError(f"Not a regular file: {resolved.name}")
    return resolved


def validate_output_dir(path: str | Path) -> Path:
    """Resolve and validate an output directory, creating it if needed."""
    if "\x00" in str(path):
        raise ValidationError("Output path contains null bytes.")
    resolved = Path(path).resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValidationError(f"Output path exists but is not a directory: {resolved.name}")
    if not resolved.exists():
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ValidationError(f"Cannot create output directory: {e}") from e
    if not os.access(resolved, os.W_OK):
        raise ValidationError(f"Output directory is not writable: {resolved.name}")
    return resolved


def validate_file_size(path: Path, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> None:
    """Check that a file does not exceed the size limit."""
    size = path.stat().st_size
    if size == 0:
        raise ValidationError("File is empty.")
    if size > max_bytes:
        raise ValidationError(
            f"File size ({size / 1048576:.1f} MB) exceeds limit ({max_bytes / 1048576:.1f} MB)."
        )


def validate_array(
    arr: npt.NDArray[Any], name: str,
    min_rows: int = MIN_POINTS, max_rows: int = DEFAULT_MAX_ROWS,
) -> None:
    """Validate a NumPy array for metric computation."""
    if not isinstance(arr, np.ndarray):
        raise ValidationError(f"{name}: expected a NumPy array, got {type(arr).__name__}.")
    if arr.ndim != 2:
        raise ValidationError(f"{name}: expected a 2D array, got {arr.ndim}D (shape {arr.shape}).")
    n_rows, n_cols = arr.shape
    if n_rows < min_rows:
        raise ValidationError(f"{name}: need at least {min_rows} rows, got {n_rows}.")
    if n_rows > max_rows:
        raise ValidationError(f"{name}: {n_rows} rows exceeds limit of {max_rows}.")
    if n_cols < 1:
        raise ValidationError(f"{name}: array has no columns.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValidationError(f"{name}: expected numeric data, got dtype {arr.dtype}.")
    nan_count = int(np.sum(np.isnan(arr)))
    if nan_count > 0:
        raise ValidationError(f"{name}: contains {nan_count} NaN value(s).")
    inf_count = int(np.sum(np.isinf(arr)))
    if inf_count > 0:
        raise ValidationError(f"{name}: contains {inf_count} Inf value(s).")


def check_constant_columns(arr: npt.NDArray[Any], name: str) -> list[int]:
    """Return indices of constant columns."""
    stds = np.std(arr, axis=0)
    return list(np.where(stds == 0.0)[0])


def validate_pair(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    max_rows: int = DEFAULT_MAX_ROWS,
) -> None:
    """Validate a compatible pair of high-D and low-D arrays."""
    validate_array(x_high, "High-dimensional data", max_rows=max_rows)
    validate_array(x_low, "Low-dimensional projection", max_rows=max_rows)
    if x_high.shape[0] != x_low.shape[0]:
        raise ValidationError(
            f"Row count mismatch: high-D has {x_high.shape[0]} rows, "
            f"low-D has {x_low.shape[0]} rows."
        )
    if x_low.shape[1] >= x_high.shape[1]:
        raise ValidationError(
            f"Low-D ({x_low.shape[1]} cols) must have fewer columns than high-D "
            f"({x_high.shape[1]} cols)."
        )


def validate_k(k: int, n_samples: int) -> None:
    """Validate the neighbourhood size parameter k."""
    if not isinstance(k, int) or k < MIN_K:
        raise ValidationError(f"k must be a positive integer, got {k}.")
    if k >= n_samples:
        raise ValidationError(f"k ({k}) must be less than n ({n_samples}).")


def validate_labels(labels: npt.NDArray[Any], n_samples: int) -> None:
    """Validate cluster/class labels."""
    if not isinstance(labels, np.ndarray):
        raise ValidationError(f"Labels: expected a NumPy array, got {type(labels).__name__}.")
    if labels.ndim != 1:
        raise ValidationError(f"Labels: expected 1D, got {labels.ndim}D (shape {labels.shape}).")
    if labels.shape[0] != n_samples:
        raise ValidationError(f"Labels have {labels.shape[0]} entries but data has {n_samples}.")
    if len(np.unique(labels)) < 2:
        raise ValidationError("Labels need at least 2 unique values.")


def load_array(path: Path) -> npt.NDArray[Any]:
    """Load an array from .npy, .csv, or .tsv (always returns 2D)."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".npy":
            arr: npt.NDArray[Any] = np.load(path, allow_pickle=False)
        elif suffix in (".csv", ".tsv"):
            delimiter = "\t" if suffix == ".tsv" else ","
            arr = np.loadtxt(path, delimiter=delimiter, dtype=np.float64)
        else:
            raise ValidationError(f"Unsupported file format: {suffix}. Use .npy, .csv, or .tsv.")
    except ValidationError:
        raise
    except Exception as e:
        raise ValidationError(f"Failed to load {path.name}: {e}") from e
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr
