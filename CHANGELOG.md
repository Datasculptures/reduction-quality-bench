# Changelog

All notable changes to RQB are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.1.0] — 2026-03-29

Initial release. Implements all Phase 0–4 deliverables.

### Added

**Core metrics** (`src/rqb/metrics.py`, `src/rqb/distances.py`)
- `trustworthiness(X_high, X_low, k)` — Venna & Kaski (2006) formulation, normalised
  to [0, 1].
- `continuity(X_high, X_low, k)` — dual of trustworthiness.
- `knn_preservation(X_high, X_low, k)` — mean Jaccard similarity of k-NN sets.
- `per_point_knn_preservation(X_high, X_low, k)` — per-point version for the
  neighbourhood preservation map.
- `shepard_goodness(X_high, X_low)` — Spearman rank correlation of sampled pairwise
  distances (Shepard, 1962).
- `normalised_stress(X_high, X_low)` — Kruskal stress-1 on sampled pairs (Kruskal, 1964).
- `distance_correlation(X_high, X_low)` — Pearson correlation of sampled distances.
- `compute_silhouette(X_low, labels)` — Rousseeuw (1987) silhouette score on the
  projection; requires labels.
- `local_structure_score(X_high, X_low, k)` — mean of trustworthiness and continuity.
- `global_structure_score(X_high, X_low)` — mean of Shepard goodness and 1 − stress.
- `sampled_pairwise_distances()` in `distances.py` — O(n²) sampling with fixed seed
  for reproducibility; full computation when n is small.

**k-Sensitivity analysis** (`src/rqb/sensitivity.py`)
- `k_sensitivity(X_high, X_low, k_values)` — trustworthiness and continuity across a
  configurable range of k values (default 5, 10, 15, …, 50).

**Visualisations** (`src/rqb/plots.py`)
- Shepard diagram.
- Neighbourhood preservation map (per-point kNN Jaccard on the 2D projection,
  viridis colourmap).
- Metric summary bar chart with red/amber/green quality bands.
- k-Sensitivity curve (trustworthiness and continuity vs k).
- Comparison metric chart (grouped bar chart for two reductions side by side).

**Report generation** (`src/rqb/report.py`)
- Self-contained HTML report: inline CSS, base64-encoded plot images, no external
  dependencies, no JavaScript. Includes plain-language interpretation guide for each
  metric.
- Machine-readable JSON output: metrics, metadata, k-sensitivity data.
- Comparison HTML report: side-by-side metrics table with delta column
  (colour-coded positive/negative), paired diagnostic plots.
- Comparison JSON output: both result sets, delta summary, shared metadata.

**Python API** (`src/rqb/api.py`)
- `evaluate(X_high, X_low, k, labels, method, max_rows, run_sensitivity)` — runs all
  metrics and generates plots; returns results dictionary.
- `compare(X_high, X_low_a, X_low_b, k, labels, method_a, method_b, ...)` — runs
  evaluate() on both reductions and computes B − A delta for all shared metrics.
- `report(results, output_dir, fmt)` — writes HTML and/or JSON reports; dispatches to
  comparison generators when `mode == "comparison"`. Filenames include timestamp.

**CLI** (`src/rqb/cli.py`)
- Single-reduction mode: `rqb --high PATH --low PATH [options]`.
- Comparison mode: `rqb --high PATH --low-a PATH --low-b PATH [options]`.
- Flags: `--output`, `--k`, `--labels`, `--method`, `--method-a`, `--method-b`,
  `--max-rows`, `--format`, `--no-sensitivity`, `--quiet`.
- Console summary table with quality indicators (ok / ~ / !!) for single mode;
  A / B / Delta columns for comparison mode.
- Exit code 0 on success, 1 on validation error, 2 on unexpected error.

**Input validation** (`src/rqb/validation.py`)
- Path safety: null-byte detection, existence and file-type checks.
- File size limit (default 500 MB) before loading.
- Array validation: shape, dtype, NaN/Inf detection, constant-column warning.
- Pair validation: row count match, dimensionality ordering.
- k validation: positive integer, less than n_samples.
- Label validation: correct length, at least two unique classes.
- `load_array()`: supports .npy (pickle blocked), .csv, .tsv; reshapes 1-D to 2-D.

**Documentation**
- `README.md`: full installation, quick start, CLI reference, metrics table, links.
- `docs/metrics_reference.md`: formal mathematical definitions, formulations, full
  bibliography.
- `docs/interpreting_results.md`: non-technical interpretation guide including
  Shepard diagram reading, neighbourhood preservation map, k-sensitivity curve,
  comparison report guide, and common pattern table.
- `SECURITY.md`: design principles, completed security audit checklist for v0.1.0.
- `CHANGELOG.md`: this file.

**Project infrastructure**
- `pyproject.toml` with setuptools build, pinned dependency ranges, ruff and mypy
  configuration, pytest configuration with coverage.
- `.gitignore`, `LICENSE` (MIT).
- Test suite: 86 tests across 7 modules, 91% coverage.
  All metrics independently tested with synthetic data (PCA = good, random = bad,
  known distortions). CLI tested end-to-end including comparison mode and all error
  paths.

### Security

- Zero network calls; verified by grep.
- NumPy `.npy` loading with `allow_pickle=False`.
- CSV parsing with `numpy.loadtxt` (no code execution).
- Jinja2 autoescape enabled; no JavaScript in HTML output.
- Output restricted to user-specified directory.
- See `SECURITY.md` for the full audit checklist.
