#!/usr/bin/env python3
"""Adapter from the final benchmark driver to the user's APMK Step 1 core.

Requires ``apmk_step1.py`` in the same directory (or on PYTHONPATH).

Pipeline definitions
--------------------
APMK-Ward:
    MiniBatchKMeans microcluster builder -> Ward reduction -> point-label mapping
APMK-Lloyd:
    same builder and Ward initialization -> unrestricted scikit-learn Lloyd
APMK-Adaptive:
    same builder and Ward initialization -> APMK selective/certified refinement

All stage timings are reported separately. ``fit_pipeline_seconds`` in the
benchmark driver measures the complete adapter call, including validation and
small bookkeeping overhead. Metric computation is performed by the driver
outside this call.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

import apmk_step1 as core


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def _validate_inputs(X: np.ndarray, n_clusters: int, micro_ratio: int) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("X must be a 2D array with at least two rows and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values")
    if not isinstance(n_clusters, (int, np.integer)) or not (2 <= n_clusters < len(X)):
        raise ValueError("n_clusters must be an integer satisfying 2 <= K < N")
    if not isinstance(micro_ratio, (int, np.integer)) or micro_ratio <= 1:
        raise ValueError("micro_ratio must be an integer greater than one")
    return np.ascontiguousarray(X)


def full_point_lloyd_refinement(
    X: np.ndarray,
    stats: dict[str, Any],
    initial_centers: np.ndarray,
    *,
    max_iter: int = 30,
    tol: float = 1e-5,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Run full point-level Lloyd using Adaptive's exact stopping semantics.

    Every original point is assigned against all K centers on every iteration.
    The data are traversed in the same microcluster point-group order used by
    Step 1, which limits summation-order differences against its fallback path.
    Empty clusters retain their previous center, as in adaptive_refinement().
    Convergence is the absolute maximum Euclidean center shift <= tol.

    This is a measured full-assignment reference, not scikit-learn KMeans.
    It is used only to isolate the effect of Adaptive's geometric certification.
    """
    X = np.asarray(X, dtype=np.float64)
    centers = np.asarray(initial_centers, dtype=np.float64).copy()
    groups = stats.get("point_groups")
    if groups is None:
        raise ValueError("stats must contain point_groups for matched Lloyd traversal")
    if centers.ndim != 2 or centers.shape[1] != X.shape[1] or len(centers) < 2:
        raise ValueError("initial_centers has an invalid shape")
    if max_iter < 1 or tol < 0 or batch_size < 1:
        raise ValueError("max_iter and batch_size must be positive; tol must be non-negative")

    n, k = len(X), len(centers)
    labels = np.zeros(n, dtype=np.int64)
    total_evals = 0
    max_shift = float("inf")
    iterations = 0
    converged = False

    for iteration in range(max_iter):
        counts = np.zeros(k, dtype=np.int64)
        sums = np.zeros((k, X.shape[1]), dtype=np.float64)

        # Chunk each leaf group to bound temporary memory while preserving the
        # same group ordering as Adaptive's point-level fallback.
        for point_ids in groups:
            for start in range(0, len(point_ids), batch_size):
                ids = point_ids[start:start + batch_size]
                block = X[ids]
                diff = block[:, None, :] - centers[None, :, :]
                dist2 = np.einsum("nkd,nkd->nk", diff, diff)
                point_labels = np.argmin(dist2, axis=1)
                labels[ids] = point_labels
                counts += np.bincount(point_labels, minlength=k)
                np.add.at(sums, point_labels, block)
                total_evals += len(ids) * k

        new_centers = centers.copy()
        nonempty = counts > 0
        new_centers[nonempty] = sums[nonempty] / counts[nonempty, None]
        max_shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        iterations = iteration + 1
        if max_shift <= tol:
            converged = True
            break

    return {
        "labels": labels,
        "centers": centers,
        "iterations": int(iterations),
        "point_distance_evaluations": int(total_evals),
        "max_center_shift": float(max_shift),
        "converged": bool(converged),
    }


def run_apmk(
    *,
    X: np.ndarray,
    n_clusters: int,
    variant: str,
    micro_ratio: int,
    random_state: int,
    builder_max_iter: int,
    lloyd_max_iter: int = 300,
    lloyd_tol: float = 1e-4,
    adaptive_max_iter: int = 30,
    adaptive_tol: float = 1e-5,
    matched_lloyd_batch_size: int = 4096,
) -> dict[str, Any]:
    """Run one APMK variant using the exact functions from ``apmk_step1.py``.

    The same ``random_state``, builder configuration and Ward reducer produce
    the shared initialization used by Ward, Lloyd and Adaptive variants.
    """
    variant = str(variant).strip().lower()
    if variant not in {"ward", "lloyd", "adaptive", "lloyd_matched"}:
        raise ValueError(
            f"Unknown APMK variant {variant!r}; expected ward/lloyd/adaptive/lloyd_matched"
        )
    if builder_max_iter < 1:
        raise ValueError("builder_max_iter must be >= 1")
    if lloyd_max_iter < 1 or adaptive_max_iter < 1:
        raise ValueError("refinement iteration limits must be >= 1")
    if lloyd_tol < 0 or adaptive_tol < 0:
        raise ValueError("refinement tolerances must be non-negative")

    X = _validate_inputs(X, n_clusters, micro_ratio)
    n = len(X)
    requested_microclusters = max(n_clusters + 1, int(round(micro_ratio * n_clusters)))
    if requested_microclusters >= n:
        raise ValueError(
            f"Requested M0={requested_microclusters} must be smaller than N={n}; "
            "reduce K or the microcluster ratio"
        )

    # Stage 1: one shared microcluster representation.
    stats, builder_seconds = _timed(lambda: core.build_microclusters(
        X,
        n_microclusters=requested_microclusters,
        seed=int(random_state),
        batch_size=min(1024, n),
        max_iter=int(builder_max_iter),
    ))
    actual_microclusters = int(stats["n_microclusters"])
    if actual_microclusters < n_clusters:
        raise RuntimeError(
            f"Builder returned only {actual_microclusters} non-empty microclusters for K={n_clusters}"
        )

    # Stage 2: Ward hierarchy. Keep the exact root ordering used by
    # core.labels_from_roots: roots are sorted by node_id by reduce_ward().
    roots, ward_seconds = _timed(lambda: core.reduce_ward(stats, n_clusters))
    if len(roots) != n_clusters:
        raise RuntimeError(f"Ward returned {len(roots)} roots; expected K={n_clusters}")
    initial_centers = np.vstack([np.asarray(root.centroid, dtype=np.float64) for root in roots])
    if initial_centers.shape != (n_clusters, X.shape[1]):
        raise RuntimeError(f"Ward produced invalid center shape {initial_centers.shape}")

    mapping_seconds = 0.0
    refinement_seconds = 0.0
    point_distance_evaluations = None
    microcluster_distance_evaluations = None
    ambiguous_microclusters = None
    ambiguous_points = None
    certified_fraction = None
    certified_microcluster_fraction = None
    fallback_fraction = None
    lloyd_equivalent_distance_evaluations = None
    iterations = int(actual_microclusters - n_clusters)

    if variant == "ward":
        # Ward's constrained microcluster partition is mapped to all original
        # points. This label mapping is part of the Ward pipeline cost.
        (labels, mapped_centers), mapping_seconds = _timed(lambda: core.labels_from_roots(
            roots, stats["labels"], actual_microclusters
        ))
        if not np.allclose(mapped_centers, initial_centers, rtol=1e-12, atol=1e-12):
            raise RuntimeError("labels_from_roots center order differs from Ward root order")

    elif variant == "lloyd":
        # Standard APMK-Lloyd comparator: unrestricted sklearn Lloyd from the
        # exact Ward centers, with n_init=1 (no replacement initialization).
        estimator = KMeans(
            n_clusters=n_clusters,
            init=initial_centers,
            n_init=1,
            max_iter=int(lloyd_max_iter),
            tol=float(lloyd_tol),
            algorithm="lloyd",
            random_state=int(random_state),
        )
        estimator, refinement_seconds = _timed(lambda: estimator.fit(X))
        labels = np.asarray(estimator.labels_, dtype=np.int64)
        iterations = int(estimator.n_iter_)

    elif variant == "lloyd_matched":
        # Correctness/reference control for Adaptive. It uses full point-level
        # assignments on every iteration, but exactly the same iteration cap,
        # absolute max-center-shift stopping rule, tolerance and empty-cluster
        # retention policy as Step 1's adaptive_refinement().
        matched, refinement_seconds = _timed(lambda: full_point_lloyd_refinement(
            X, stats, initial_centers,
            max_iter=int(adaptive_max_iter), tol=float(adaptive_tol),
            batch_size=int(matched_lloyd_batch_size),
        ))
        labels = np.asarray(matched["labels"], dtype=np.int64)
        iterations = int(matched["iterations"])
        point_distance_evaluations = int(matched["point_distance_evaluations"])
        lloyd_equivalent_distance_evaluations = point_distance_evaluations

    else:  # adaptive
        # Adaptive performs its own full assignment accounting: certified
        # leaves are assigned as blocks; only uncertified leaves are expanded
        # to point-level distances.
        (labels, _refined_centers, info), refinement_seconds = _timed(
            lambda: core.adaptive_refinement(
                X,
                stats,
                initial_centers,
                max_iter=int(adaptive_max_iter),
                tol=float(adaptive_tol),
            )
        )
        labels = np.asarray(labels, dtype=np.int64)
        iterations = int(info["iterations"])
        point_distance_evaluations = int(info["point_distance_evaluations"])
        microcluster_distance_evaluations = int(info["microcluster_distance_evaluations"])
        ambiguous_microclusters = int(info["final_ambiguous_microclusters"])
        ambiguous_points = int(info["final_ambiguous_points"])
        # The primary certification rate is point-weighted: every point in a
        # certified leaf is assigned as a block. Also retain the microcluster-
        # count fraction separately because cluster sizes can be imbalanced.
        fallback_fraction = float(info["final_ambiguous_fraction"])
        certified_fraction = float(1.0 - fallback_fraction)
        certified_microcluster_fraction = float(1.0 - ambiguous_microclusters / actual_microclusters)

    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (n,):
        raise RuntimeError(f"APMK {variant} returned labels with shape {labels.shape}, expected {(n,)}")
    if len(np.unique(labels)) != n_clusters:
        raise RuntimeError(
            f"APMK {variant} returned {len(np.unique(labels))} non-empty labels; expected K={n_clusters}"
        )

    # The adapter reports the exact counters instrumented by Step 1 for
    # Adaptive. Other variants currently do not instrument comparable
    # point/centroid assignment counts, so their value remains None.
    distance_evaluations = None
    if variant == "adaptive":
        distance_evaluations = int(point_distance_evaluations + microcluster_distance_evaluations)
        # Matched-iteration arithmetic reference. The dedicated
        # APMK-LloydMatched method below measures this full point-level work.
        lloyd_equivalent_distance_evaluations = int(n * n_clusters * iterations)
    elif variant == "lloyd_matched":
        distance_evaluations = int(point_distance_evaluations)

    return {
        "labels": labels,
        "n_iter": iterations,
        "distance_evaluations": distance_evaluations,
        "certified_fraction": certified_fraction,
        "certified_microcluster_fraction": certified_microcluster_fraction,
        "fallback_fraction": fallback_fraction,
        "lloyd_equivalent_distance_evaluations": lloyd_equivalent_distance_evaluations,
        "apmk_builder_seconds": float(builder_seconds),
        "apmk_ward_seconds": float(ward_seconds),
        "apmk_mapping_seconds": float(mapping_seconds),
        "apmk_refinement_seconds": float(refinement_seconds),
        "apmk_requested_microclusters": int(requested_microclusters),
        "apmk_microclusters": int(actual_microclusters),
        "apmk_point_distance_evaluations": point_distance_evaluations,
        "apmk_microcluster_distance_evaluations": microcluster_distance_evaluations,
        "apmk_ambiguous_microclusters": ambiguous_microclusters,
        "apmk_ambiguous_points": ambiguous_points,
        "matched_lloyd_max_center_shift": (
            float(matched["max_center_shift"]) if variant == "lloyd_matched" else None
        ),
        "matched_lloyd_converged": (
            bool(matched["converged"]) if variant == "lloyd_matched" else None
        ),
    }
