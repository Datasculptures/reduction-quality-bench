# Interpreting Your RQB Report

This guide is written for anyone who wants to understand what their RQB scores mean
without working through the mathematics. For formal definitions, see
[metrics_reference.md](metrics_reference.md).

---

## The Short Version

If your **local structure score** is above 0.85 and your **global structure score**
is above 0.7, your reduction is doing a good job. If either is below 0.5, be cautious
about drawing conclusions from the projected view.

When in doubt, read the scores in pairs: trustworthiness and continuity together tell
you about local structure; Shepard goodness and normalised stress together tell you
about global structure.

---

## What Each Metric Tells You

### Trustworthiness

Answers: "If two points look close in my map, were they actually close in the original
data?"

Low trustworthiness means your map is showing **false relationships** — pairs of points
appear near each other in the projection even though they were far apart in the original
space. This is a particular risk with methods like t-SNE, which can pull distant points
together to fill empty space.

**What to do if it is low:** Treat cluster membership in the projection with scepticism.
Two points in the same apparent cluster may not actually be similar.

### Continuity

Answers: "If two points were close in the original data, are they still close in my
map?"

Low continuity means your map is **hiding real relationships** — pairs of points that
were genuine neighbours in the original space have been pulled apart in the projection.
The map may look clean and well-separated, but it is omitting real structure.

**What to do if it is low:** Look for structure that the map may be hiding. Nearby
points in the projection are reliably similar; but similar points are not reliably
nearby.

### kNN Preservation

A direct count: of the k points closest to each point in the original space, what
fraction are still in the k closest in the projection? Averaged across all points.

This is the most direct measure of local structure fidelity. A value of 0.7 means
70% of each point's neighbourhood survived. Think of it as the "survival rate" of
local relationships.

### Shepard Goodness

Answers: "Is the overall distance ranking preserved?"

Two points that were the 100th-closest pair should still be roughly the 100th-closest
pair in the projection. Shepard goodness measures whether the order of distances
— from nearest to farthest — is consistent across the two spaces.

**What to do if it is low:** The global shape of your data has not been faithfully
reproduced. Distances between distant points are not meaningful in the projection.
Do not use the map to reason about which groups are "close to" or "far from" each
other at a global level.

### Normalised Stress

Answers: "How large are the distance distortions, in absolute terms?"

While Shepard goodness only cares about rank, stress cares about magnitude: it
measures how much the actual distances changed, not just whether their ordering was
preserved. A stress near 0 means distances are reproduced accurately; a stress above
0.2 means substantial magnitude distortion.

**What to do if it is high:** Distances in the projection are not proportional to
distances in the original space. Do not interpret the visual spacing between clusters
as reflecting their actual similarity.

### Distance Correlation

Measures how linearly related the distances in the two spaces are. A high value means
you could draw a straight line through the Shepard diagram (the scatter plot of
high-D vs low-D distances) and it would fit well. A low value means the relationship
is weak or nonlinear.

### Silhouette Score (only present if labels were provided)

Measures how cleanly separated your labelled clusters are in the projection. A high
score (> 0.5) means the projection has produced a clean, well-separated view of your
groups. A negative score means the groups are mixed together.

**Important caveat:** A high silhouette score on the projection does not mean the
original data has this cluster structure — only that the projection shows it. RQB
reports silhouette on the projection as a measure of projection quality, not as a
claim about the true cluster structure.

---

## Reading the Diagnostic Plots

### The Shepard Diagram

The scatter plot shows high-D distances (x-axis) vs low-D distances (y-axis), sampled
from all pairs of points. The red dashed line is the diagonal — where points would fall
if distances were perfectly preserved.

**How to read it:**
- Points near the diagonal: distances preserved well.
- Points above the diagonal: low-D distances are larger than high-D distances
  (distances inflated — points spread apart in the projection).
- Points below the diagonal: low-D distances are smaller than high-D distances
  (distances compressed — points pushed together in the projection).
- A curved pattern: the preservation is nonlinear. Typically t-SNE compresses large
  distances and expands small ones, producing a curved, sigmoid-like Shepard diagram.
- A fan shape: some distances are well preserved but others are not.

### The Neighbourhood Preservation Map

Each point in your projection is coloured by its per-point kNN Jaccard score —
how well its specific neighbourhood was preserved. Yellow/bright regions are
well-preserved; dark/purple regions are poorly preserved.

**How to use it:** Identify which regions of the projection you can trust. If a
cluster has uniformly dark points, the internal structure of that cluster is not
faithfully represented. If the poorly-preserved points are at the edges of clusters,
this suggests boundary effects rather than wholesale distortion.

### The Metric Summary Bar Chart

Displays all computed metrics as horizontal bars. Bars are coloured:
- **Green:** score is in the good range
- **Amber:** score is acceptable but worth watching
- **Red:** score indicates a problem

Normalised stress is displayed as 1 − stress so that longer bars always mean better
scores.

### The k-Sensitivity Curve

Shows trustworthiness and continuity computed at neighbourhood sizes k = 5, 10, 15,
…, 50 (up to the dataset size). The x-axis is k; the y-axis is the score.

**How to read it:**
- **Flat curve:** the reduction quality is consistent regardless of the scale at which
  you evaluate it. This is a good sign.
- **Curve rising with k:** the reduction is better at preserving large-scale structure
  than small-scale structure. Local details are distorted, but the overall shape is
  intact.
- **Curve falling with k:** local structure is preserved but global structure is not.
  Common in methods that optimise for local similarity (e.g., t-SNE with low
  perplexity).
- **Diverging trustworthiness and continuity:** the method is asymmetric in its errors.
  High trustworthiness / low continuity means the projection is pulling things apart;
  high continuity / low trustworthiness means it is pushing things together.

---

## Reading a Comparison Report

When you run RQB in comparison mode (`--low-a` and `--low-b`), the report shows both
reductions side by side. The delta column shows B − A for each metric.

**Positive delta (green):** Method B is better on this metric.
**Negative delta (red):** Method A is better on this metric.

For normalised stress, a positive delta means B has *higher* stress (worse). The delta
column reflects the raw B − A difference; for stress you need to read the sign in
reverse.

**When the comparison is ambiguous:** A reduction can score better on local metrics
(trustworthiness, continuity) but worse on global metrics (Shepard, stress), or vice
versa. This is a genuine trade-off, not a measurement error. Many methods sacrifice
global structure to improve local structure. Which trade-off is acceptable depends on
your use case.

---

## Common Patterns and What They Mean

| Pattern | Likely cause | What to consider |
|---------|-------------|-----------------|
| High trustworthiness, low continuity | Projection is tearing apart real clusters | Look for split clusters; two clusters that look separate may be one |
| Low trustworthiness, high continuity | Projection is merging unrelated groups | Points in the same apparent cluster may not actually be similar |
| Good local scores, poor global scores | Method optimises local structure (e.g., t-SNE) | Do not interpret inter-cluster distances; focus on intra-cluster patterns |
| Good global scores, poor local scores | Method optimises global shape (e.g., PCA, MDS) | Overall layout is trustworthy; fine-grained neighbourhood details may not be |
| All scores poor | Reduction failed to capture the data structure | Consider a different method, more dimensions, or different hyperparameters |
| All scores excellent | Either the data has low intrinsic dimensionality, or the reduction is nearly linear | Verify with the Shepard diagram — a tight diagonal confirms genuine good preservation |

---

## A Note on Context

No single score tells the full story. A trustworthiness of 0.75 may be entirely
acceptable for exploratory visualisation but unacceptable for a production system
that makes decisions based on cluster membership. RQB gives you the numbers; it is up
to you to decide what they mean for your application.

When in doubt, run the comparison mode with two or more reductions and choose the one
whose trade-off profile best fits your needs.
