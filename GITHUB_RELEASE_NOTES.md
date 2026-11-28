# APMK v0.1.0-alpha

First reproducible alpha research release of **Adaptive Progressive Microcluster K-Means**.

## Highlights

- Microcluster-based K-means-family pipeline with Ward-style variance aggregation and Lloyd refinement.
- Optional adaptive path with a conservative geometric certificate for safely skipping selected point-level assignment calculations.
- Technical documentation, a proved certificate condition, and a small tested reference implementation.
- Four Python-generated explanatory GIFs: workflow, geometric certificate, comparison with Lloyd K-means, and reproduction workflow.
- Seven benchmark figures in PNG/SVG, curated aggregate CSV tables, and a six-page LaTeX manuscript draft.
- Reproduction protocol with fixed data/run seeds and separate commands for all five benchmark blocks.

## Benchmark summary

The campaign covers 98 datasets, 14 methods and 6,860 method-run records. In the single prespecified confirmatory condition (`N=20,000`, `d=2`, `K=32`, separated spherical Gaussian data, ten independent datasets), APMK-Lloyd ratio 2 tied KMeans `n_init=10` on observed ARI and had a median paired end-to-end speedup of 2.0784x. The time contrast remained significant after Holm correction (`p_adj=0.007812`). No ARI improvement or formal non-inferiority result is claimed.

Adaptive refinement matched its paired Lloyd diagnostic reference in 980/980 comparisons. Distance-evaluation savings did not translate uniformly into total runtime. The non-convex controls and real-data variation remain explicit limitations.

## Reproducibility and privacy

The release includes exact benchmark commands, aggregate reporting tables, and scripts to regenerate the explanatory animations and publication figures. Raw run logs and local environment snapshots are not included.

## Known limitations

- Alpha research software; not a drop-in production replacement for scikit-learn KMeans.
- Not a general arbitrary-shape or density-based clustering method.
- Runtime depends on data geometry, dimensionality, microcluster granularity and fallback frequency.
- Secondary exploratory p-values should be revalidated under the locked SciPy 1.18.1 environment before inferential use.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

No DOI or peer-reviewed publication is assigned to this release.
