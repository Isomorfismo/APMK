# APMK algorithm overview

## 1. Positioning

APMK (Adaptive Progressive Microcluster K-Means) is a K-means-family pipeline. It replaces repeated point-level work in selected stages with compact microcluster summaries, then uses variance-aware aggregation and centre refinement. Its adaptive mode adds a sufficient geometric test that can certify a microcluster's current assignment.

The target number of final clusters is supplied to the pipeline. APMK should not be described as automatically discovering an unknown number of clusters.

## 2. Microcluster sufficient statistics

Represent a microcluster as

\[
G_i=(n_i,\mu_i,SSE_i,R_i),
\]

where:

- \(n_i\) is its number of observations;
- \(\mu_i\) is its arithmetic centroid;
- \(SSE_i=\sum_{x\in G_i}\|x-\mu_i\|^2\) is within-microcluster sum of squared errors;
- \(R_i\) is a conservative upper bound on the distance from any member to \(\mu_i\).

The key decomposition is

\[
\sum_{x\in G_i}\|x-c\|^2
= SSE_i+n_i\|\mu_i-c\|^2.
\]

It follows by expanding \(x-c=(x-\mu_i)+(\mu_i-c)\); the cross term vanishes because
\(\sum_{x\in G_i}(x-\mu_i)=0\). Therefore, the contribution of a microcluster to squared-error assignment can be evaluated from its count, centroid and SSE without enumerating every point.

A conservative, though potentially loose, radius upper bound is

\[
R_i=\sqrt{SSE_i},
\]

because each non-negative term \(\|x-\mu_i\|^2\) is no larger than their sum. The production implementation must maintain a true upper bound; a heuristic radius that underestimates the maximum member distance cannot support the certificate.

## 3. Ward-style aggregation

For two microclusters \(A\) and \(B\), define

\[
n_{AB}=n_A+n_B,\qquad
\mu_{AB}=\frac{n_A\mu_A+n_B\mu_B}{n_A+n_B}.
\]

Their merged within-cluster SSE is

\[
SSE_{AB}=SSE_A+SSE_B+
\frac{n_An_B}{n_A+n_B}\|\mu_A-\mu_B\|^2.
\]

This is the weighted Ward merge cost expressed in sufficient statistics. It is the same variance-increase bookkeeping used by Ward's hierarchical grouping criterion; the formula itself is not claimed as a new result of APMK.

## 4. Refinement variants

The evaluated study compares Ward-initialized APMK, Lloyd-refined APMK, and an adaptive refinement variant. The Lloyd-refined path uses centre updates and assignment refinement. The adaptive path applies the geometric certificate to decide whether a microcluster's point-level assignment work can be skipped. If any required comparison cannot be certified, the algorithm must execute its exact fallback for that microcluster.

The implementation exposes ratios 2 and 5 for the microcluster granularity in the benchmark driver. The benchmark evidence favours ratio 2 as a more defensible cost-quality compromise in the tested synthetic settings; it is not established as universally optimal.

## 5. Complexity interpretation

Let \(N\) be the number of original observations, \(M\) the number of microclusters, and \(K\) the number of target centres. A point-wise assignment pass evaluates on the order of \(NK\) point-centre distances. A microcluster-centroid pass can evaluate on the order of \(MK\) summary-centre distances, plus the exact work for uncertified/ambiguous groups. This is only an operation-count comparison; building summaries, aggregation, mapping, memory traffic and fallback overhead remain part of end-to-end runtime.

The benchmark confirms this distinction: large reductions in distance evaluations do not translate into equally large pipeline speedups. On several 10D and real-data conditions the adaptive overhead eliminated the runtime advantage.

## 6. Algorithm boundaries

APMK optimizes centre-based partitions and remains in the K-means family. The campaign's `moons` and `circles` controls show that this implementation should not be presented as a general solution for non-convex clusters. Density-based methods, spectral methods or other geometry-aware approaches may be better suited to those structures.

## 7. References

The method draws on established foundations rather than claiming the Ward or Lloyd steps as novel:

- Ward's variance-oriented hierarchical grouping criterion: [Ward (1963)](https://doi.org/10.1080/01621459.1963.10500845).
- Lloyd's least-squares iterative quantization framework: [Lloyd (1982)](https://doi.org/10.1109/TIT.1982.1056489).
- CF-tree microcluster summaries are conceptually related to BIRCH: [Zhang, Ramakrishnan and Livny (1996)](https://doi.org/10.1145/233269.233324).
