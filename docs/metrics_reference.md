# Metrics Reference

This document gives the formal mathematical definition of every metric computed by RQB,
the specific formulation used in the implementation, and the original source. Where
multiple formulations exist in the literature, the choice made here is documented and
justified.

---

## Notation

| Symbol | Meaning |
|--------|---------|
| n | Number of data points |
| X | High-dimensional data, shape (n, d_high) |
| Y | Low-dimensional projection, shape (n, d_low) |
| k | Neighbourhood size (configurable, default 10) |
| r_i(j) | Rank of point j in the sorted distances from point i in **X** (1 = nearest) |
| ρ_i(j) | Rank of point j in the sorted distances from point i in **Y** |
| U_k(i) | k-nearest neighbours of point i in **X** |
| V_k(i) | k-nearest neighbours of point i in **Y** |

Ranks exclude the point itself (no self-distances). Euclidean distance is used throughout.

---

## Trustworthiness

**Range:** [0, 1]. **Perfect score:** 1.0. Higher is better.

**What it measures:** The fraction of apparent neighbours in the projection that are
genuine neighbours in the original space. A low score means the projection is introducing
false proximity — showing points as close that were actually far apart in high dimensions.

**Formulation** (Venna & Kaski, 2006):

```
T(k) = 1 - (2 / (n·k·(2n - 3k - 1))) · Σ_i Σ_{j ∈ V_k(i) \ U_k(i)} (r_i(j) - k)
```

The penalty term counts, for each point i, how far outside the k-NN set in X each
false neighbour j was — the farther, the larger the penalty. The normalisation constant
ensures T(k) ∈ [0, 1] for all valid k.

**Implementation:** Computed exactly over all n points. No sampling.
Uses `sklearn.neighbors.NearestNeighbors` with Euclidean metric.

**Reference:** Venna, J. & Kaski, S. (2006). Local multidimensional scaling.
*Neural Networks*, 19(6–7), 889–899.

---

## Continuity

**Range:** [0, 1]. **Perfect score:** 1.0. Higher is better.

**What it measures:** The fraction of original neighbours that are still neighbours in
the projection. A low score means the projection is tearing apart genuine local
structure — hiding relationships that exist in the original data.

**Formulation** (Venna & Kaski, 2006):

```
C(k) = 1 - (2 / (n·k·(2n - 3k - 1))) · Σ_i Σ_{j ∈ U_k(i) \ V_k(i)} (ρ_i(j) - k)
```

This is the dual of trustworthiness: the penalty applies to neighbours in X that are
missing from V_k(i), weighted by how far they were pushed in the projection.

**Implementation:** Same as trustworthiness, with high-D and low-D roles swapped.

**Reference:** Venna, J. & Kaski, S. (2006). As above.

---

## kNN Preservation (Jaccard)

**Range:** [0, 1]. **Perfect score:** 1.0. Higher is better.

**What it measures:** The mean Jaccard similarity between each point's k-nearest
neighbour set in X and its k-nearest neighbour set in Y. A value of 1.0 means every
point's neighbourhood is perfectly preserved; 0.0 means no overlap at all.

**Formulation:**

```
J_i(k) = |U_k(i) ∩ V_k(i)| / |U_k(i) ∪ V_k(i)|

kNN_preservation(k) = (1/n) · Σ_i J_i(k)
```

**Implementation:** Per-point scores are also available via `per_point_knn_preservation()`
for the neighbourhood preservation map visualisation.

**Reference:** Standard Jaccard similarity; no single originating paper.

---

## Shepard Goodness

**Range:** [-1, 1]. **Perfect score:** 1.0. Higher is better.

**What it measures:** The Spearman rank correlation between pairwise distances in X and
pairwise distances in Y. A score of 1.0 means the rank ordering of all distances is
perfectly preserved — the pair that was closest in X is closest in Y, and so on through
the entire ranking. This is a global measure: it is sensitive to whether the overall
shape of the point cloud is preserved, not just local neighbourhoods.

**Formulation:**

```
Shepard(X, Y) = Spearman(pdist(X)[sample], pdist(Y)[sample])
```

where `pdist` computes all pairwise Euclidean distances and `sample` is a random subset
of n_samples pairs (default 5000) drawn with a fixed seed for reproducibility.

**Implementation:** Sampling is applied when n(n−1)/2 > n_samples to keep runtime
tractable. Uses `scipy.stats.spearmanr`.

**Reference:** Shepard, R.N. (1962). The analysis of proximities: multidimensional
scaling with an unknown distance function. *Psychometrika*, 27(2), 125–140.

---

## Normalised Stress (Kruskal's Stress-1)

**Range:** [0, ∞). **Perfect score:** 0.0. Lower is better.

**What it measures:** The root-mean-squared relative distortion of pairwise distances.
Unlike Shepard goodness (which only cares about rank), stress is sensitive to the
magnitude of distance changes. A stress of 0 means all distances are perfectly
reproduced; a stress of 1 means the distortions are as large as the distances themselves.

**Formulation** (Kruskal, 1964):

```
stress(X, Y) = sqrt( Σ (d_X(i,j) - d_Y(i,j))² / Σ d_Y(i,j)² )
```

where the sums are over sampled pairs (i, j), d_X is Euclidean distance in X,
and d_Y is Euclidean distance in Y.

**Implementation:** Sampling applied as for Shepard goodness.
The metric summary bar chart displays 1 − stress (clamped to [0, 1]) so that higher
is always better visually; the raw stress value is reported in the table and JSON.

**Reference:** Kruskal, J.B. (1964). Multidimensional scaling by optimizing goodness
of fit to a nonmetric hypothesis. *Psychometrika*, 29(1), 1–27.

---

## Distance Correlation

**Range:** [0, 1] (after taking absolute value of Pearson r). **Perfect score:** 1.0.
Higher is better.

**What it measures:** The Pearson correlation between the sampled pairwise distances in
X and the sampled pairwise distances in Y. While Shepard goodness measures rank
preservation, distance correlation measures linear proportionality — whether the
distances scale together. A high value means you can predict the low-D distance from
the high-D distance using a linear model.

**Formulation:**

```
distance_corr(X, Y) = max(0, Pearson(pdist(X)[sample], pdist(Y)[sample]))
```

Negative correlations (which would imply distances are inverted) are clamped to 0.

**Implementation:** Uses the same random sample as Shepard goodness when called with
the same seed. Uses `numpy.corrcoef`.

---

## Silhouette Score

**Range:** [-1, 1]. **Perfect score:** 1.0. Higher is better.
**Requires:** Cluster/class labels.

**What it measures:** The quality of cluster separation in the projected space. For each
point, the silhouette coefficient compares the mean distance to points in the same
cluster (cohesion) against the mean distance to points in the nearest other cluster
(separation). A score near 1.0 means clusters are well-separated and compact in the
projection; near 0 means clusters overlap; negative means points may be assigned to
the wrong cluster.

**Formulation** (Rousseeuw, 1987):

```
s(i) = (b(i) - a(i)) / max(a(i), b(i))

silhouette = (1/n) · Σ_i s(i)
```

where a(i) is the mean intra-cluster distance and b(i) is the mean distance to the
nearest other cluster.

**Implementation:** Computed on Y (the projection) using `sklearn.metrics.silhouette_score`.

**Reference:** Rousseeuw, P.J. (1987). Silhouettes: a graphical aid to the
interpretation and validation of cluster analysis. *Journal of Computational and
Applied Mathematics*, 20, 53–65.

---

## Local Structure Score

**Range:** [0, 1]. **Perfect score:** 1.0. Higher is better.

**What it measures:** A summary of local neighbourhood quality, combining
trustworthiness and continuity.

**Formulation:**

```
local_structure_score(k) = (trustworthiness(k) + continuity(k)) / 2
```

**Note:** This is a composite convenience metric. Consult the individual trustworthiness
and continuity scores to understand *which* type of local error is present.

---

## Global Structure Score

**Range:** [0, 1]. **Perfect score:** 1.0. Higher is better.

**What it measures:** A summary of global distance preservation, combining Shepard
goodness and normalised stress.

**Formulation:**

```
global_structure_score = (shepard_goodness + (1 - normalised_stress)) / 2
```

Shepard goodness is clipped to [0, 1] before averaging; stress values above 1 are
treated as 1 (maximum distortion).

**Note:** This is a composite convenience metric. A high score requires both good rank
preservation (Shepard) and low magnitude distortion (stress).

---

## k-Sensitivity Analysis

Not a single metric but a diagnostic: trustworthiness and continuity are recomputed
across a range of k values (default: 5, 10, 15, …, 50, subject to n). The k-sensitivity
curve reveals whether the quality of a reduction depends strongly on the scale at which
you evaluate it. A flat curve indicates consistent behaviour across neighbourhood sizes.
A sharp drop at small k suggests local structure is poor; a drop at large k suggests
global structure problems.

---

## Interpretation Thresholds

These thresholds are heuristics used for the red/amber/green colouring in the report.
They are guidelines, not absolute standards — what counts as "good" depends on the
reduction method, the data, and the downstream use case.

| Metric | Good | Acceptable | Concern |
|--------|------|-----------|---------|
| Trustworthiness | ≥ 0.9 | ≥ 0.8 | < 0.5 |
| Continuity | ≥ 0.9 | ≥ 0.8 | < 0.5 |
| kNN Preservation | ≥ 0.7 | ≥ 0.4 | < 0.3 |
| Shepard Goodness | ≥ 0.8 | ≥ 0.6 | < 0.4 |
| Normalised Stress | ≤ 0.1 | ≤ 0.2 | > 0.5 |
| Distance Correlation | ≥ 0.8 | ≥ 0.5 | < 0.3 |
| Silhouette | ≥ 0.5 | ≥ 0.25 | < 0.0 |
| Local Structure Score | ≥ 0.85 | ≥ 0.7 | < 0.5 |
| Global Structure Score | ≥ 0.7 | ≥ 0.5 | < 0.3 |

---

## Full Bibliography

- Kruskal, J.B. (1964). Multidimensional scaling by optimizing goodness of fit to a
  nonmetric hypothesis. *Psychometrika*, 29(1), 1–27.
- Rousseeuw, P.J. (1987). Silhouettes: a graphical aid to the interpretation and
  validation of cluster analysis. *Journal of Computational and Applied Mathematics*,
  20, 53–65.
- Shepard, R.N. (1962). The analysis of proximities: multidimensional scaling with an
  unknown distance function. *Psychometrika*, 27(2), 125–140.
- Székely, G.J., Rizzo, M.L., & Bakirov, N.K. (2007). Measuring and testing dependence
  by correlation of distances. *Annals of Statistics*, 35(6), 2769–2794.
- Venna, J. & Kaski, S. (2006). Local multidimensional scaling. *Neural Networks*,
  19(6–7), 889–899.
