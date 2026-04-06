# Reduction Quality Bench (RQB)

RQB is a command-line tool that measures how faithfully a dimensionality reduction
preserves the structure of your original data. Give it your high-dimensional data and
its low-dimensional projection; it gives you back a one-page report with scores for
local accuracy, global accuracy, and diagnostic plots showing exactly where the
compression distorted the data and by how much.

## Installation

```bash
pip install rqb
```

Requires Python 3.10 or later. Dependencies: NumPy, SciPy, scikit-learn, Matplotlib, Jinja2.

## Quick Start

**CLI:**

```bash
rqb --high data_hd.npy --low data_ld.npy
```

This produces `rqb_report_YYYYMMDD_HHMMSS.html` and `rqb_results_YYYYMMDD_HHMMSS.json`
in the current directory.

**Python API:**

```python
import numpy as np
from rqb.api import evaluate, report

results = evaluate(np.load("data_hd.npy"), np.load("data_ld.npy"), k=10)
report(results, output_dir="./reports")
```

**Compare two reductions side by side:**

```bash
rqb --high data_hd.npy --low-a umap.npy --low-b tsne.npy --method-a UMAP --method-b t-SNE
```

## CLI Reference

### Single-reduction mode

```
rqb --high PATH --low PATH [options]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--high PATH` | required | High-dimensional data (.npy, .csv, .tsv) |
| `--low PATH` | required | Low-dimensional projection (.npy, .csv, .tsv) |
| `--output DIR` | `.` | Output directory |
| `--k INT` | `10` | Neighbourhood size for local metrics |
| `--labels PATH` | — | Cluster/class labels for silhouette score (.npy, .csv) |
| `--method NAME` | — | Reduction method name (for report label) |
| `--max-rows INT` | `50000` | Maximum data points |
| `--format` | `both` | Output format: `html`, `json`, or `both` |
| `--no-sensitivity` | off | Skip k-sensitivity analysis |
| `--quiet` | off | Suppress console output |

### Comparison mode

```
rqb --high PATH --low-a PATH --low-b PATH [options]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--low-a PATH` | required | First projection (.npy, .csv, .tsv) |
| `--low-b PATH` | required | Second projection (.npy, .csv, .tsv) |
| `--method-a NAME` | `A` | Name for first reduction |
| `--method-b NAME` | `B` | Name for second reduction |

All shared flags (`--output`, `--k`, `--labels`, etc.) apply to both reductions.

## Metrics

| Metric | Range | Perfect | What it measures |
|--------|-------|---------|-----------------|
| Trustworthiness | [0, 1] | 1.0 | Are projected neighbours genuine? |
| Continuity | [0, 1] | 1.0 | Are original neighbours preserved? |
| kNN Preservation | [0, 1] | 1.0 | Fraction of neighbourhood that survived |
| Shepard Goodness | [-1, 1] | 1.0 | Rank correlation of pairwise distances |
| Normalised Stress | [0, ∞) | 0.0 | Total distance distortion |
| Distance Correlation | [0, 1] | 1.0 | Linear relationship of distances |
| Silhouette Score | [-1, 1] | 1.0 | Cluster separation (requires labels) |
| Local Structure Score | [0, 1] | 1.0 | Mean of trustworthiness and continuity |
| Global Structure Score | [0, 1] | 1.0 | Mean of Shepard goodness and 1 − stress |

See [docs/metrics_reference.md](docs/metrics_reference.md) for formal definitions and citations.

## Input Formats

Both `.npy` (NumPy array) and `.csv` / `.tsv` files are accepted for data and labels.
Arrays must be two-dimensional; 1-D arrays are reshaped to (n, 1).
Files are checked for reasonable size (default 500 MB limit) before loading.

## Output

- **HTML report** — self-contained, no external dependencies, opens in any browser.
  Contains all metric scores, diagnostic plots, and a plain-language interpretation
  guide for each metric.
- **JSON results** — machine-readable file with all metric values, metadata
  (input dimensions, method name, k value, RQB version, timestamp), and
  k-sensitivity data.

## Security

RQB makes zero network calls. Your data never leaves your machine.
All inputs are validated before processing. HTML reports contain no JavaScript.
See [SECURITY.md](SECURITY.md) for the full security policy and audit results.

## Documentation

- [Metrics Reference](docs/metrics_reference.md) — formal definitions and citations
- [Interpreting Results](docs/interpreting_results.md) — non-technical guide to reading
  the report

## License

MIT
