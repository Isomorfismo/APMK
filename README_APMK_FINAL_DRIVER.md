# APMK Final Benchmark Driver v1.0.4

This is the executable benchmark driver for the frozen APMK evaluation protocol v1.0.
It includes synthetic and real dataset generation/loading, K-Means and BIRCH
baselines, APMK integration, metric collection, checkpointed results, and paired
statistical analysis.

## 1. Project layout

Place these files together in the project directory:

```text
project/
├── apmk_step1.py                 # Existing APMK core; do not overwrite
├── apmk_step10.py                # Historical benchmark; retained for reference
├── apmk_final_benchmark.py
├── apmk_final_adapter.py
├── test_apmk_final_benchmark.py
├── test_apmk_final_adapter.py
└── APMK_FINAL_EVALUATION_PROTOCOL_v1.md
```

The adapter imports the real `apmk_step1.py`. It does not modify Step 1 or rely
on the historical Step 10 script.

## 2. Environment

For Python 3.12 with `uv`:

```bash
uv add numpy pandas scipy scikit-learn threadpoolctl psutil matplotlib
uv add --dev pytest
```

Pendigits, Letter Recognition and Covertype require network access on their
first run. Downloads are cached below `data_cache/`.

## 3. APMK methods

For each microcluster ratio (2 and 5), the driver executes:

- `APMK-Ward`: MiniBatchKMeans builder + weighted Ward reduction + mapping of
  original microcluster memberships to K final clusters.
- `APMK-Lloyd`: the same builder and Ward initialization, followed by
  scikit-learn Lloyd (`n_init=1`) from the Ward centroids.
- `APMK-Adaptive`: the same builder and Ward initialization, followed by the
  original selective/certified refinement routine from Step 1.
- `APMK-LloydMatched`: a diagnostic full point-level Lloyd reference using the
  same Ward initialization and the same convergence semantics as Adaptive.

### Matched Lloyd reference (v1.0.3)

`APMK-LloydMatched` is not a new proposed clustering method and is not included
in primary Friedman/Wilcoxon comparisons or leaderboard figures. It is a
correctness control designed to isolate the effect of Adaptive's geometric
certificate.

It assigns every original point to every K center on every iteration, using:

- the same Ward initialization as Adaptive;
- the same maximum iteration count (`--apmk-adaptive-max-iter`);
- the same absolute maximum Euclidean center-shift stopping rule and tolerance
  (`--apmk-adaptive-tol`);
- the same policy of retaining the previous center for an empty cluster.

Unlike Adaptive, it does not skip any point-level assignments. Its exact
assignment-distance counter is `N * K * iterations`. The point loop is chunked
by `--apmk-matched-lloyd-batch-size` (default 4096) to bound temporary memory.
The comparison is recorded in `adaptive_partition_comparison.csv` alongside
the existing Adaptive-versus-scikit-learn-Lloyd comparison.

`APMK-Lloyd` remains the conventional scikit-learn Lloyd comparator. Its
stopping rule differs from Adaptive's, so it is not by itself a strict
correctness control for the geometric certificate.

### Adaptive diagnostics

- `certified_fraction`: point-weighted fraction assigned by whole-microcluster
  certificates on the final Adaptive iteration.
- `certified_microcluster_fraction`: fraction of microclusters certified on
  the final iteration; this can differ from the point-weighted fraction when
  microcluster populations are imbalanced.
- `fallback_fraction`: fraction of original points in microclusters requiring
  point-level distance evaluations on the final iteration.
- `distance_evaluations`: exact sum of point/center and microcluster/center
  comparisons instrumented by Step 1 across all Adaptive iterations.
- `lloyd_equivalent_distance_evaluations`: matched-iteration arithmetic
  reference `N * K * adaptive_iterations`; v1.0.3 additionally measures the
  corresponding full-assignment reference as `APMK-LloydMatched`.

The full APMK pipeline timer includes the builder, Ward, mapping/refinement and
adapter overhead. Metric computation is outside the timer.

## 4. BIRCH comparators and CF safety cap (v1.0.4)

The driver reports three distinct pipelines:

- `BIRCH-native`: Ward agglomeration over every stored BIRCH CF centroid,
  followed by the `Birch.predict` mapping.
- `BIRCH-PredictCF-Ward`: reconstruct exact CF sufficient statistics from
  final `Birch.predict(X)` memberships, then run weighted Ward.
- `BIRCH-PredictCF-Ward-Lloyd`: the same weighted-Ward initialization followed
  by unrestricted scikit-learn Lloyd.

The threshold grid is `threshold = multiplier * sqrt(n_features)` and is
fixed before labels are inspected. **All candidates in the ascending grid are
fitted and recorded**, then the first feasible threshold is selected using only
cluster counts and the fixed cap. The complete grid-search time is charged to
`birch_selection_seconds` and to `fit_pipeline_seconds`, as required by the
protocol. This makes the threshold-sensitivity table complete and keeps the
reported BIRCH pipeline timing conservative and reproducible.

**The safety cap now checks both counts:**

- `n_stored_cf = len(birch.subcluster_centers_)`, which controls the quadratic
  Ward stage in `BIRCH-native`;
- `n_predicted_cf = number of unique Birch.predict(X) IDs`, which controls the
  PredictCF-Ward variants.

A threshold is feasible only when `K <= n_predicted_cf`, `K <= n_stored_cf`
and `n_stored_cf <= --birch-max-cf`. The first feasible candidate is selected;
later feasible candidates are marked `feasible_not_selected`. Both counts,
feasibility, selection status and fit/predict time are written for **every**
candidate to `birch_threshold_selection.csv`. The candidate list must be
strictly increasing and unique. This prevents BIRCH-native from exceeding the
safety cap when stored CFs outnumber the CF IDs used by `predict`.

## 5. Tests and smoke run

Compile and test from the directory containing the real `apmk_step1.py`:

```bash
uv run python -m py_compile \
  apmk_step1.py apmk_step10.py \
  apmk_final_benchmark.py apmk_final_adapter.py \
  test_apmk_final_benchmark.py test_apmk_final_adapter.py

uv run python -m pytest -q
```

The adapter test suite uses an interface-compatible test core for isolated
unit tests. A second test automatically imports the real `apmk_step1.py` when
it is available in the project directory; run the suite there to exercise the
actual core.

Smoke test against the real core:

```bash
uv run python apmk_final_benchmark.py \
  --blocks main \
  --synthetic-n 3000 \
  --main-data-seeds 1101 \
  --run-seeds 42 \
  --no-warmup \
  --apmk-builder-max-iter 3 \
  --output-dir results/smoke_final_core_v104
```

The six main 2D conditions should each contain 14 method rows: six primary
APMK variants, two matched-Lloyd diagnostic references, three centroidal
baselines and three BIRCH variants. All expected rows should have `status=ok`.
Each BIRCH row should contain all six threshold candidates in its serialized
`threshold_attempts`; `birch_threshold_selection.csv` should therefore contain
six candidate rows per BIRCH run, not just the selected candidate.
Check `adaptive_partition_comparison.csv` for both Adaptive-vs-sklearn-Lloyd
and Adaptive-vs-matched-full-Lloyd results.

## 6. Full campaign

Only start this after the v1.0.4 smoke test succeeds and the APMK source is
frozen in Git:

```bash
uv run python apmk_final_benchmark.py \
  --blocks main dimensionality controls scale real \
  --synthetic-n 20000 \
  --scale-n 100000 \
  --main-data-seeds 1101 1102 1103 1104 1105 1106 1107 1108 1109 1110 \
  --dim-data-seeds 2101 2102 2103 2104 2105 \
  --control-data-seeds 3101 3102 3103 3104 3105 \
  --scale-data-seeds 4101 4102 4103 \
  --run-seeds 42 43 44 45 46 \
  --birch-threshold-multipliers 0.75 1.0 1.25 1.5 1.75 2.0 \
  --birch-max-cf 800 \
  --apmk-builder-max-iter 3 \
  --apmk-lloyd-max-iter 300 \
  --apmk-lloyd-tol 1e-4 \
  --apmk-adaptive-max-iter 30 \
  --apmk-adaptive-tol 1e-5 \
  --apmk-matched-lloyd-batch-size 4096 \
  --require-clean-git \
  --output-dir results/final_v104
```

The three `scale` datasets contain 100k Gaussian-separated points with K=32.
Covertype is sampled to 100k rows by default; `--include-full-covertype` adds
the complete 581,012-row dataset as a resource-intensive supplementary run.

## 7. Reproducibility and resume

- Do not change APMK source, driver code, protocol parameters or dependency
  versions during a campaign.
- `manifest.json` records command-line configuration, environment, data
  fingerprints, source hashes, Git revision and whether the Git tree was dirty.
- CPU model detection falls back to `/proc/cpuinfo` on Linux when optional
  `py-cpuinfo` is unavailable.
- Use `--require-clean-git` for the confirmatory campaign. It refuses to start
  unless the source is in a Git repository with a commit and no modified or
  untracked files. Keep generated `results/` and `data_cache/` outside version
  control.
- Every raw row is flushed to `raw_runs.csv` immediately.
- The driver refuses to reuse an output directory unless `--resume` or
  `--overwrite` is specified.
- `--resume` checks the frozen configuration, source hashes/Git revision and
  key environment versions before skipping completed dataset/method/seed rows.
- v1.0.4 changes BIRCH threshold selection from early-stop to full-grid
  evaluation and changes the manifest schema. Use a new output directory;
  do not resume v1.0.3 or earlier campaigns with this version.

## 8. Outputs

- `manifest.json`, `environment.txt`: configuration, software/hardware and
  source provenance.
- `raw_runs.csv`: one row per dataset × method × run seed. BIRCH runs are
  deterministic fits repeated for timing; their role is marked separately.
- `dataset_level_medians.csv`: medians over algorithm/timing repeats within
  each dataset.
- `condition_summary.csv`: descriptive summaries by scenario, dimension and K.
- `paired_effects.csv`: dataset-paired contrasts, bootstrap intervals, Wilcoxon
  tests, Holm corrections and pre-specified decision criteria. Diagnostic
  matched-Lloyd rows are excluded.
- `friedman_by_condition.csv`: complete-case Friedman tests and Kendall's W
  over primary competitors; diagnostic matched-Lloyd rows are excluded.
- `birch_threshold_selection.csv`: attempted thresholds, both stored/predicted
  CF counts, selection status and fit/predict time.
- `adaptive_diagnostics.csv`: certification, fallback, distance counts and
  APMK stage timings.
- `adaptive_partition_comparison.csv`: partition identity/ARI, SSE, iterations,
  assignment counts and times for Adaptive against conventional scikit-learn
  Lloyd and the matched full-point Lloyd control.
- `figures/`: primary-method ARI, SSE-ratio, Pareto, Adaptive and scalability
  plots. The matched-Lloyd control is omitted from leaderboard plots.

RSS is a best-effort per-run estimate from process sampling, not an isolated
process hard peak. The driver limits native numerical libraries to one thread.
Dataset generation/loading, downloads, preprocessing and metric computation
are outside the fit pipeline timer.

## 9. Statistical interpretation

1. Each independently generated dataset is the paired statistical unit.
   Repeated algorithm seeds are aggregated within that dataset and are not
   counted as independent datasets.
2. Labels are never used to fit, initialize or select BIRCH thresholds. They
   are used for K on labelled real datasets and for external metrics only.
3. The matched Lloyd comparator is a deterministic algorithmic control for
   Adaptive's certificate and stopping semantics, not an independent method
   family member for primary significance tests.
4. `BIRCH-PredictCF-Ward` is a strong comparator, not a claim of algorithmic
   novelty for APMK.
5. Peak RSS is sampled and can miss very brief allocation peaks.
