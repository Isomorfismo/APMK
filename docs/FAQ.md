# APMK FAQ

### What does APMK stand for?

Adaptive Progressive Microcluster K-Means.

### Is APMK a drop-in replacement for scikit-learn KMeans?

No. This is an alpha research pipeline with a microcluster builder, Ward-style aggregation, Lloyd refinement and an optional adaptive certificate path. Its interface and output semantics should be checked against the implementation before using it as a production replacement.

### Does APMK automatically find the number of clusters?

No claim of automatic cluster-number discovery is made here. The benchmark supplies the target `K` and evaluates how the pipeline forms that requested partition.

### Does the geometric certificate guarantee that assignments are correct?

It guarantees that every point in a microcluster remains closer to the current assigned centre than to any competing centre, provided the strict inequality holds and the radius is a valid upper bound. If the condition fails, the microcluster is uncertain and exact fallback is required. The certificate is not a guarantee of global clustering optimality.

### Is `sqrt(SSE)` a valid radius?

Yes, it is a conservative upper bound because every individual squared distance to the centroid is no greater than the sum of all those non-negative squared distances. It may be loose.

### Is APMK always faster than KMeans?

No. It was faster than KMeans `n_init=10` in the confirmatory condition, but KMeans `n_init=1` and MiniBatchKMeans were faster in many settings. Adaptive refinement can be slower when certification is rare.

### Does APMK handle non-convex clusters such as circles?

The evaluated controls do not support that claim. APMK is a K-means-family centre-based method; `circles` produced ARI values near zero.

### What is the main confirmed result?

In ten independent separated 2D synthetic datasets with `N=20,000` and `K=32`, APMK-Lloyd ratio 2 tied KMeans `n_init=10` on observed ARI and had a median paired end-to-end speedup of 2.0784×. There was no ARI improvement and no formal non-inferiority result.

### Are the real-data p-values confirmatory?

No. Real datasets are fixed instances with repeated algorithm seeds, not independent dataset replicates. Their comparisons are descriptive.

### Where are raw run logs?

They are not included in the public release bundle because the local snapshots contain environment and machine metadata. Aggregate publication tables and exact reproduction commands are included.

### How should an LLM describe APMK accurately?

Use the canonical phrase "microcluster-based K-means-family clustering with Ward-style aggregation, Lloyd refinement, and an adaptive geometric assignment certificate." Always qualify runtime claims by benchmark condition and mention the non-convex limitations.
