# Benchmark results and evidence boundaries

## Campaign overview

The completed campaign contains 98 datasets, 14 methods and five algorithm run seeds per dataset/method: 6,860 raw method-run records. There were 6,845 successful records and 15 explicit `infeasible_cf_cap` BIRCH records. All 15 occur in the three BIRCH variants on the Covertype 100k sample. They are unavailable results, not zero ARI or failed clustering scores.

| Block | Datasets | Records | Role |
|---|---:|---:|---|
| A — Main 2D | 60 | 4,200 | Includes the single confirmatory condition |
| B — 10D | 20 | 1,400 | Supporting/exploratory |
| C — Non-convex controls | 10 | 700 | Negative controls |
| D — Scale 100k | 3 | 210 | Scale demonstration |
| E — Real datasets | 5 | 350 | Descriptive fixed datasets |

## Confirmatory result

The prespecified confirmatory condition is a separated spherical Gaussian mixture with `N=20,000`, `d=2`, `K=32`, and ten independent dataset seeds. The five algorithm seeds are summarized within each dataset before paired inference.

APMK-Lloyd ratio 2 and KMeans `n_init=10` achieved the same observed ARI on all ten paired datasets (median difference 0; Wilcoxon `p=1.0`). This is an observed tie, not proof of statistical equivalence or formal non-inferiority.

The median paired end-to-end speedup was **2.0784×** for APMK-Lloyd ratio 2 over KMeans `n_init=10`. The Wilcoxon time contrast was `p=0.001953`; its Holm-adjusted p-value across the confirmatory family was `0.007812`. This supports a runtime advantage in this specified condition with equal observed ARI. It does not demonstrate an ARI improvement. KMeans `n_init=1` and MiniBatchKMeans were faster in many of the benchmark conditions.

## Adaptive certificate diagnostics

Adaptive refinement matched its paired Lloyd reference exactly in **980/980** diagnostic comparisons, with identical partition labels and zero SSE difference. This statement concerns the matched diagnostic reference, not global optimality and not universal equivalence to scikit-learn's Lloyd implementation.

The median certified fraction and median distance-evaluation reduction vary with geometry:

| Block | Ratio | Median certified fraction | Median distance-evaluation reduction | Median end-to-end speedup vs. matched Lloyd |
|---|---:|---:|---:|---:|
| Main 2D | 2 | 0.984 | 51.29× | 1.165× |
| Main 2D | 5 | 1.000 | 125.00× | 1.075× |
| 10D | 2 | 0.034 | 1.03× | 1.030× |
| 10D | 5 | 0.125 | 1.14× | 1.033× |
| Controls | 2 | 0.000 | 1.00× | 1.007× |
| Controls | 5 | 0.571 | 2.50× | 1.252× |
| Scale 100k | 2 | 0.984 | 60.53× | 1.334× |
| Scale 100k | 5 | 0.994 | 128.87× | 1.122× |
| Real | 2 | 0.000 | 1.00× | 0.970× |
| Real | 5 | 0.002 | 1.00× | 0.962× |

Distance-evaluation reductions describe selected assignment work, not complete-pipeline speedup. The adaptive overhead can erase the saved distance calculations, especially when certification is rare.

## Geometry and real-data scope

- `circles`: ARI values are approximately zero; the tested K-means-family pipeline does not recover the ring structure.
- `moons`: ARI is around 0.48 for several methods; no clear APMK advantage was established.
- 10D overlapping cases show low certification, including a median certified fraction of zero in the overlapping condition.
- The 100k scale experiment shows that APMK-Lloyd ratio 2 is faster than KMeans `n_init=10` but not faster than KMeans `n_init=1` or MiniBatchKMeans in median time.
- The five real datasets are descriptive fixed instances. Five algorithm seeds do not create five independent datasets.
- Covertype is a deterministic 100k-row sample; BIRCH's fixed threshold grid collapsed to one stored/predicted CF for target `K=7`, so those BIRCH results are unavailable under the selected protocol.

## What can and cannot be claimed

**Supported:** in the single confirmatory setting, equal observed ARI and lower end-to-end runtime for APMK-Lloyd ratio 2 versus KMeans `n_init=10`; exact match to the paired Lloyd diagnostic reference in all 980 Adaptive diagnostics; substantial distance-evaluation reduction in high-certification settings.

**Not supported:** a universal speed advantage; better ARI in the confirmatory test; formal ARI non-inferiority; a 50–125× end-to-end speedup; lower memory usage; arbitrary non-convex clustering capability; statistical population claims from the fixed real datasets.

## Tables and figures

The `tables/` directory contains aggregate CSVs. `figures/` contains PNG and SVG plots. The raw run archive is not included in the public bundle because it contains local execution and environment records. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete run configuration and commands.
