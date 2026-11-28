# Reproducing the APMK benchmark campaign

## Environment

The benchmark driver was developed for Python 3.12 and uses the dependency lockfile committed with the source repository. Use the project's `uv.lock` rather than resolving new dependency versions when attempting an exact reproduction. The public release does not publish local operating-system details, machine identifiers, hostnames, account names, absolute paths or raw environment snapshots.

```bash
uv sync --frozen
uv run python apmk_final_benchmark.py --help
uv run python -m pytest -q
```

Use a clean Git working tree when passing `--require-clean-git`. Do not run benchmark blocks simultaneously, do not modify source/dependencies mid-campaign, and do not reuse an output directory with `--overwrite`. Use `--resume` only with the exact same arguments and output directory.

## Campaign configuration

- Main synthetic sample size: 20,000.
- Scale sample size: 100,000.
- Main block data seeds: 1101–1110.
- Dimensionality seeds: 2101–2105.
- Control seeds: 3101–3105.
- Scale seeds: 4101–4103.
- Algorithm run seeds: 42, 43, 44, 45, 46.
- Builder maximum iterations: 3.
- BIRCH threshold multipliers: 0.75, 1.0, 1.25, 1.5, 1.75, 2.0.
- BIRCH CF cap: 800.
- BIRCH threshold choice: first feasible threshold, selected without labels.
- The full Covertype dataset is not included; the real-data block uses its deterministic 100,000-row sample.

## Exact block commands

Run each block from the repository root, sequentially. Output directories are intentionally separate.

### A. Main 2D confirmatory and supporting conditions

```bash
uv run python apmk_final_benchmark.py \
  --blocks main \
  --synthetic-n 20000 \
  --main-data-seeds 1101 1102 1103 1104 1105 1106 1107 1108 1109 1110 \
  --run-seeds 42 43 44 45 46 \
  --apmk-builder-max-iter 3 \
  --birch-threshold-multipliers 0.75 1.0 1.25 1.5 1.75 2.0 \
  --birch-max-cf 800 \
  --require-clean-git \
  --output-dir results/final_main_2d
```

### B. Dimensionality 10D

```bash
uv run python apmk_final_benchmark.py \
  --blocks dimensionality \
  --synthetic-n 20000 \
  --dim-data-seeds 2101 2102 2103 2104 2105 \
  --run-seeds 42 43 44 45 46 \
  --apmk-builder-max-iter 3 \
  --birch-threshold-multipliers 0.75 1.0 1.25 1.5 1.75 2.0 \
  --birch-max-cf 800 \
  --require-clean-git \
  --output-dir results/final_dimensionality_10d
```

### C. Non-convex controls

```bash
uv run python apmk_final_benchmark.py \
  --blocks controls \
  --synthetic-n 20000 \
  --control-data-seeds 3101 3102 3103 3104 3105 \
  --run-seeds 42 43 44 45 46 \
  --apmk-builder-max-iter 3 \
  --birch-threshold-multipliers 0.75 1.0 1.25 1.5 1.75 2.0 \
  --birch-max-cf 800 \
  --require-clean-git \
  --output-dir results/final_controls
```

### D. Scale to 100k observations

```bash
uv run python apmk_final_benchmark.py \
  --blocks scale \
  --scale-n 100000 \
  --scale-data-seeds 4101 4102 4103 \
  --run-seeds 42 43 44 45 46 \
  --apmk-builder-max-iter 3 \
  --birch-threshold-multipliers 0.75 1.0 1.25 1.5 1.75 2.0 \
  --birch-max-cf 800 \
  --require-clean-git \
  --output-dir results/final_scale_100k
```

### E. Real datasets

```bash
uv run python apmk_final_benchmark.py \
  --blocks real \
  --run-seeds 42 43 44 45 46 \
  --apmk-builder-max-iter 3 \
  --birch-threshold-multipliers 0.75 1.0 1.25 1.5 1.75 2.0 \
  --birch-max-cf 800 \
  --require-clean-git \
  --output-dir results/final_real
```

The real-data block may download OpenML datasets on its first run. Network access is required for that initial fetch. Dataset caches belong in the ignored `data_cache/` directory, not in Git.

## Dataset and statistical units

The complete campaign contains 98 datasets and 6,860 method-run records across 14 methods and five algorithm seeds. The five run seeds are nested technical repetitions within each dataset. For inference, they are first reduced to a median per dataset/method. In the main confirmatory condition there are ten independent datasets; in the 10D and geometric controls there are five per condition; the 100k scale block has three. The five real datasets are fixed instances with repeated runs, not independent samples from a real-data population.

The single confirmatory condition is `spherical_separated`, `N=20,000`, `d=2`, `K=32`. Other synthetic, control, scale and real-data blocks are supporting/descriptive. The real-data block contains Wine, Digits, Pendigits, Letter and a deterministic 100k sample of Covertype.

## Public vs. private run artifacts

The repository includes publication-oriented aggregate CSVs and figures. It deliberately excludes raw logs, local environment snapshots, absolute paths, user/host identifiers, and machine metadata. The original run directories can remain local and should be inspected for privacy before any separate publication. The aggregate CSVs in `tables/` are the public reporting layer.

## Statistical reproducibility caveat

The campaign was executed with SciPy 1.18.1. An independent cross-check using SciPy 1.17.0 found exact p-value differences in 93 of 1,144 non-confirmatory contrasts. The confirmatory primary contrasts and Holm-adjusted confirmatory p-values reproduced. Treat supporting-block p-values as exploratory until they have been revalidated under the project's locked SciPy 1.18.1 environment.
