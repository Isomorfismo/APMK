<div align="center">

# APMK
### Adaptive Progressive Microcluster K-Means

**Microcluster summaries · Ward-style aggregation · Lloyd refinement · Geometric certification**

[![Release](https://img.shields.io/badge/release-v0.1.0--alpha-blue)](https://github.com/Isomorfismo/APMK/releases/tag/v0.1.0-alpha)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Research status](https://img.shields.io/badge/status-research%20alpha-orange)](https://github.com/Isomorfismo/APMK)

*A K-means-family research method that uses compact microcluster summaries and a conservative geometric certificate to avoid selected distance calculations when assignments are provably unchanged.*

</div>

---

## Why APMK?

Classical Lloyd K-means repeatedly assigns individual observations to their nearest centre. APMK introduces a compact intermediate representation: **microclusters**. Their counts, centroids and within-microcluster dispersion support variance-aware aggregation and a geometric test that can certify some assignments without revisiting every point.

The goal is not to replace every clustering algorithm. It is to study when a structured microcluster pipeline can preserve a Lloyd-style partition while reducing assignment work.

## The pipeline

![APMK workflow animation](animations/apmk_workflow.gif)

1. **Build microclusters.** Compress local groups into sufficient statistics.
2. **Aggregate.** Apply Ward-style merge bookkeeping to obtain a target partition.
3. **Refine.** Apply Lloyd iterations to improve the centre-based objective.
4. **Certify adaptively.** Skip selected point-to-centre distance evaluations only when the geometric inequality proves that the assignment cannot change; otherwise fall back to exact evaluation.

The animations are schematic explanations. They do not depict a particular benchmark run or promise a performance level.

## The geometric certificate

For a microcluster with centroid \(\mu_i\), a valid radius upper bound \(R_i\), its current assigned centre \(c_a\), and any competing centre \(c_j\), the assignment is certified when

\[
\lVert\mu_i-c_j\rVert^2-\lVert\mu_i-c_a\rVert^2
> 2R_i\lVert c_j-c_a\rVert
\quad\text{for every }j\ne a.
\]

![Geometric certificate animation](animations/apmk_geometric_certificate.gif)

This is a sufficient condition. Failure to certify means **uncertain**, not incorrect: the implementation must perform the exact fallback for that microcluster. The radius must be a true upper bound; an underestimated radius invalidates the guarantee.

See [`docs/GEOMETRIC_CERTIFICATE.md`](docs/GEOMETRIC_CERTIFICATE.md) for the derivation and [`reference/geometry_certificate.py`](reference/geometry_certificate.py) for a small tested reference implementation.

## APMK vs. classical K-means

![APMK versus K-means animation](animations/apmk_vs_kmeans.gif)

## Reproducibility at a glance

![Reproducibility workflow animation](animations/apmk_reproducibility.gif)

| Aspect | Lloyd K-means | APMK pipeline |
|---|---|---|
| Assignment unit | Individual observations | Microcluster summaries plus exact fallback where needed |
| Intermediate representation | Usually no explicit microcluster layer | Count, centroid and dispersion summaries |
| Centre refinement | Lloyd updates | Lloyd-style refinement; optional adaptive certified path |
| Geometric guarantee | Nearest-centre assignment is evaluated directly | Certified microcluster assignments satisfy the stated sufficient inequality |
| Best use | Strong general baseline for centre-based partitions | Research setting where microcluster compression and certifiability are useful |

APMK remains a K-means-family method. It should not be presented as a density-based or arbitrary-shape clustering algorithm.

## What the benchmark actually found

The confirmatory experiment used ten independent synthetic datasets (`N=20,000`, `d=2`, `K=32`, separated spherical Gaussian mixtures), with five algorithm seeds summarized within each dataset.

- **Observed ARI:** APMK-Lloyd ratio 2 and KMeans `n_init=10` tied on all ten paired datasets (median difference 0; Wilcoxon `p=1.0`).
- **End-to-end time:** median paired speedup **2.078×** for APMK-Lloyd ratio 2 over KMeans `n_init=10`; Holm-adjusted confirmatory `p=0.007812`.
- **Interpretation:** this supports a runtime advantage in that specified condition with equal observed ARI. It does **not** establish higher ARI or formal non-inferiority.
- **Adaptive diagnostics:** exact partition and SSE agreement with its paired Lloyd reference in **980/980** diagnostic comparisons. Distance-evaluation savings were substantial in separated low-dimensional settings, but end-to-end gains were modest, absent, or negative in other blocks.

The full study includes 98 datasets and 6,860 method-run records. Non-convex controls, 10D tests, 100k scale tests and five real datasets are documented as supporting or descriptive evidence, not as replacements for the confirmatory experiment.

**Important limitations:** `moons` and `circles` do not support a general non-convex clustering claim; MiniBatchKMeans and KMeans `n_init=1` are faster in many settings; Covertype uses a deterministic 100k-row sample, and the configured BIRCH threshold grid was infeasible for its target cluster count. Real datasets are single fixed datasets with repeated algorithm runs, not independent dataset replicates.

See [`docs/RESULTS.md`](docs/RESULTS.md), [`tables/`](tables/) and the LaTeX manuscript [`paper/main.tex`](paper/main.tex).

## Quick start

The repository contains the APMK implementation and its locked research environment. From a fresh checkout:

```bash
git clone https://github.com/Isomorfismo/APMK.git
cd APMK
uv sync --frozen

# Inspect the benchmark CLI and available options.
uv run python apmk_final_benchmark.py --help

# Run the repository test suite.
uv run python -m pytest -q
```

A minimal smoke run should use the smoke instructions in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). OpenML-backed datasets in the real-data block require network access on first download; keep their cache outside version control.

## Reproduce the benchmark campaign

The confirmatory and supporting blocks are reproduced using the exact predeclared commands in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Do not change seeds, ratios, thresholds or methods after examining the outcomes and still call the result confirmatory.

The repository includes the curated aggregate CSV tables and publication figures. Local machine snapshots, absolute paths, raw execution logs and machine identifiers are intentionally excluded from the public release.

## Generate the animations and diagrams

```bash
python -m pip install -r scripts/requirements-visuals.txt
python scripts/generate_gifs.py --output-dir animations
python scripts/generate_certificate_diagram.py --output-dir figures
```

The GIF generation code is fully included. It uses Matplotlib, NumPy and Pillow and is deterministic for its fixed illustrative examples.

## Documentation map

- [`docs/ALGORITHM.md`](docs/ALGORITHM.md) — pipeline, microcluster statistics, Ward merge identity and implementation notes.
- [`docs/GEOMETRIC_CERTIFICATE.md`](docs/GEOMETRIC_CERTIFICATE.md) — proof sketch, radius requirements and fallback semantics.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — exact campaign commands, seeds and statistical units.
- [`docs/es/README.md`](docs/es/README.md) — index of Spanish-language scientific documentation.
- [`docs/implementation/benchmark-driver.md`](docs/implementation/benchmark-driver.md) — benchmark driver options and implementation details.
- [`docs/research/statistical-revalidation.md`](docs/research/statistical-revalidation.md) — version-specific statistical revalidation note.
- [`docs/research/benchmark-protocol-v1.md`](docs/research/benchmark-protocol-v1.md) — predeclared benchmark design and evaluation protocol.
- [`docs/RESULTS.md`](docs/RESULTS.md) — concise English results and evidence limits.
- [`docs/es/scientific-results.md`](docs/es/scientific-results.md) — detailed scientific results in Spanish.
- [`docs/es/methods-and-reproducibility.md`](docs/es/methods-and-reproducibility.md) — methods in Spanish.
- [`docs/FAQ.md`](docs/FAQ.md) — concise answers for users and research assistants.
- [`paper/main.tex`](paper/main.tex) — complementary LaTeX manuscript draft.
- [`llms.txt`](llms.txt) — structured project index for AI-assisted discovery.

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). There is no DOI or peer-reviewed publication associated with this alpha release. Do not invent one. Once the GitHub release is public, cite the tagged software version and repository URL.

## License

APMK is distributed under the [MIT License](LICENSE).

## Research status

APMK `v0.1.0-alpha` is a research release candidate. Benchmark claims are deliberately narrow, negative controls remain visible, and the implementation should be evaluated on the data geometry and requirements of each application.
