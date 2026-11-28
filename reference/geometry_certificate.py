"""Reference implementation of APMK's conservative microcluster certificate.

This module is deliberately small and independent from the APMK production
pipeline. It documents and tests the geometric sufficient condition; it is not
a drop-in replacement for the project's optimized adaptive implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class CertificateResult:
    """Outcome and margins for one microcluster assignment certificate."""

    assigned_center: int
    certified: bool
    minimum_margin: float
    limiting_competitor: Optional[int]
    checked_competitors: int


def radius_upper_bound_from_sse(sse: float) -> float:
    """Return the conservative radius bound ``sqrt(SSE)``.

    For a microcluster with centroid ``mu`` and
    ``SSE = sum_x ||x - mu||^2``, every member satisfies
    ``||x - mu|| <= sqrt(SSE)`` because each non-negative term is no larger
    than their sum. The result can be loose, but it is a valid upper bound.
    """
    value = float(sse)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("sse must be finite and non-negative")
    return sqrt(value)


def certify_microcluster_assignment(
    microcluster_centroid: np.ndarray,
    radius_upper_bound: float,
    centers: np.ndarray,
    assigned_center: Optional[int] = None,
    *,
    atol: float = 0.0,
) -> CertificateResult:
    """Check whether every point in a microcluster is nearer to one centre.

    Parameters
    ----------
    microcluster_centroid:
        Vector ``mu`` representing the microcluster centroid.
    radius_upper_bound:
        A *valid upper bound* ``R`` such that every member ``x`` obeys
        ``||x - mu|| <= R``. It must not be an estimated/understated radius.
    centers:
        Matrix of current centre coordinates, shape ``(n_centers, n_features)``.
    assigned_center:
        Current centre index. If omitted, the nearest centre to ``mu`` is used.
    atol:
        Optional non-negative numerical safety margin. A certificate is only
        accepted when every strict margin exceeds ``atol``.

    Returns
    -------
    CertificateResult
        ``certified`` is true only when the strict sufficient inequality holds
        for every competing centre. A false result means "not proven" and must
        trigger exact assignment/fallback in an algorithm implementation.
    """
    mu = np.asarray(microcluster_centroid, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    radius = float(radius_upper_bound)
    tolerance = float(atol)

    if mu.ndim != 1 or mu.size == 0:
        raise ValueError("microcluster_centroid must be a non-empty 1D vector")
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[1] != mu.size:
        raise ValueError("centers must have shape (n_centers, n_features)")
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(c)):
        raise ValueError("centroid and centers must contain only finite values")
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("radius_upper_bound must be finite and non-negative")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("atol must be finite and non-negative")

    squared_distances = np.einsum("ij,ij->i", c - mu, c - mu)
    assigned = int(np.argmin(squared_distances)) if assigned_center is None else int(assigned_center)
    if assigned < 0 or assigned >= c.shape[0]:
        raise IndexError("assigned_center is outside the centers array")

    competitors = [j for j in range(c.shape[0]) if j != assigned]
    if not competitors:
        return CertificateResult(assigned, True, float("inf"), None, 0)

    assigned_distance_sq = float(squared_distances[assigned])
    margins: list[tuple[float, int]] = []
    for j in competitors:
        center_gap_sq = float(squared_distances[j] - assigned_distance_sq)
        center_separation = float(np.linalg.norm(c[j] - c[assigned]))
        required_gap = 2.0 * radius * center_separation
        margins.append((center_gap_sq - required_gap, j))

    limiting_margin, limiting_competitor = min(margins, key=lambda item: item[0])
    certified = all(margin > tolerance for margin, _ in margins)
    return CertificateResult(
        assigned_center=assigned,
        certified=certified,
        minimum_margin=float(limiting_margin),
        limiting_competitor=int(limiting_competitor),
        checked_competitors=len(competitors),
    )
