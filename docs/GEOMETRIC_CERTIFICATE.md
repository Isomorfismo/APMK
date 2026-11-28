# APMK adaptive geometric certificate

## Statement

Let a microcluster contain points \(x\) satisfying

\[
\|x-\mu_i\|\le R_i,
\]

where \(\mu_i\) is its centroid and \(R_i\) is a valid upper bound. Let \(c_a\) be its current assigned centre. If for every competing centre \(c_j\),

\[
\boxed{
\|\mu_i-c_j\|^2-\|\mu_i-c_a\|^2
>2R_i\|c_j-c_a\|
}
\tag{1}
\]

then every point in the microcluster is strictly closer to \(c_a\) than to any competing centre. The microcluster assignment is therefore certified under the current centre configuration.

## Proof

For any member \(x\), subtract its squared distance to the current centre from its squared distance to a competitor:

\[
\begin{aligned}
\|x-c_j\|^2-\|x-c_a\|^2
&=\|\mu_i-c_j\|^2-\|\mu_i-c_a\|^2\\
&\quad+2(x-\mu_i)^\top(c_a-c_j).
\end{aligned}
\]

By Cauchy-Schwarz and the radius bound,

\[
2(x-\mu_i)^\top(c_a-c_j)
\ge -2\|x-\mu_i\|\|c_a-c_j\|
\ge -2R_i\|c_a-c_j\|.
\]

Combining this bound with (1) gives

\[
\|x-c_j\|^2-\|x-c_a\|^2>0.
\]

Thus \(x\) is strictly closer to \(c_a\) than to \(c_j\). Since the inequality holds for every competitor, the entire microcluster remains assigned to \(c_a\).

## Geometric intuition

The perpendicular bisector between \(c_a\) and \(c_j\) bounds their two Voronoi half-spaces. The left side of (1) measures the squared-distance advantage of the microcluster centroid for \(c_a\). The right side is a worst-case correction for any member displaced from the centroid by at most \(R_i\). If the centroid's advantage exceeds that worst-case correction for every competitor, the whole radius-bounded microcluster lies safely inside the assigned Voronoi cell.

![Geometric certificate](../figures/geometric_certificate_diagram.png)

![Animated geometric certificate](../animations/apmk_geometric_certificate.gif)

## Safe fallback semantics

- **Certified:** every competing centre passed the strict inequality; the point-level assignment of this microcluster need not be recomputed for this centre configuration.
- **Not certified:** the sufficient condition did not prove assignment stability. This does not mean the current assignment is wrong. The implementation must perform exact assignment/fallback rather than assume stability.
- **Invalid radius:** if \(R_i\) underestimates the distance of even one member to \(\mu_i\), the proof no longer applies.
- **Centre updates:** a certificate applies to the centre configuration against which it was computed. After centres move, the certificate must be re-evaluated or otherwise maintained with a valid proof.

## Sufficient statistics and a conservative radius

For a microcluster with

\[
SSE_i=\sum_{x\in G_i}\|x-\mu_i\|^2,
\]

we have

\[
\max_{x\in G_i}\|x-\mu_i\|\le \sqrt{SSE_i}.
\]

Therefore \(R_i=\sqrt{SSE_i}\) is a valid conservative radius upper bound. It can be loose because it is based on the total dispersion rather than the maximum member distance. A tighter bound is permitted only if it is guaranteed to cover all members.

## Reference code

`reference/geometry_certificate.py` implements inequality (1) and the `sqrt(SSE)` bound using NumPy. Its tests validate the sufficient condition on small deterministic examples. It is intentionally a transparent reference helper; it does not replace the optimized code path in the benchmark driver.
