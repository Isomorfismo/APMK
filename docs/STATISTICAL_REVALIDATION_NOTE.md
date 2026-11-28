# Statistical revalidation note

The benchmark campaign recorded SciPy 1.18.1. An independent re-analysis under SciPy 1.17.0 found exact p-value discrepancies in 93 of 1,144 non-confirmatory tests. The prespecified confirmatory results reproduced: ARI ties (`p=1.0`), paired time `p=0.001953`, and the confirmatory Holm family `[1.0, 1.0, 0.0078125, 0.0078125]`.

Do not use exploratory p-values as manuscript evidence until they are regenerated or checked inside the repository's locked environment (SciPy 1.18.1). The public tables include dataset-level method medians and aggregate paired-effect summaries, but do not include the original raw run-level observations or private execution logs. This discrepancy is a version-matched reproducibility check, not evidence that the campaign ran under the wrong SciPy version.
