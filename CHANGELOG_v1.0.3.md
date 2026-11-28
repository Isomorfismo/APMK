# Changelog — APMK Final Benchmark Driver v1.0.3

## Added

- Added `APMK-LloydMatched-ratio2/5`, a full point-assignment Lloyd reference
  with the same Ward initialization, maximum iteration count, absolute maximum
  center-shift stopping tolerance and empty-cluster retention policy as
  `APMK-Adaptive`.
- Added exact point/center distance-evaluation counts and matched-Lloyd
  convergence diagnostics.
- Extended `adaptive_partition_comparison.csv` to compare Adaptive with both
  conventional scikit-learn Lloyd and the matched full-point Lloyd reference.
- Added `n_stored_cf` to raw results and threshold diagnostics.

## Fixed

- BIRCH threshold selection now enforces the CF safety cap against the number
  of stored CF centroids (`len(subcluster_centers_)`), not only the number of
  distinct IDs returned by `Birch.predict(X)`. It also requires at least K
  predicted CF IDs for the PredictCF-Ward branches.
- A threshold attempt now records both stored and predicted CF counts and
  reports `above_stored_cf_cap` where appropriate.

## Statistical/reporting policy

- Matched Lloyd is marked `diagnostic_reference` and excluded from the primary
  Friedman/Wilcoxon families and leaderboard figures. It remains in raw and
  descriptive summaries to audit Adaptive's certificate.
- The conventional `APMK-Lloyd` scikit-learn comparator remains unchanged.

## Versioning

- Driver version: `1.0.3`.
- Frozen experimental protocol: `1.0`, with an implementation addendum for
  these correctness/safety controls.
- Use a new output directory for v1.0.3; do not resume a v1.0.2 run.
