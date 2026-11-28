"""Adapter integration contract test with an interface-compatible test core.

The integration should also be tested against the project's real
apmk_step1.py by running this suite in the project directory.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans


class _Node:
    def __init__(self, centroid, leaf_ids):
        self.centroid = np.asarray(centroid, dtype=np.float64)
        self.leaf_ids = list(leaf_ids)


def _make_fake_core():
    core = types.ModuleType("apmk_step1")

    def build_microclusters(X, n_microclusters, seed, batch_size=1024, max_iter=60):
        model = MiniBatchKMeans_for_test(n_microclusters, seed, batch_size, max_iter)
        labels = model.fit_predict(X)
        unique, inverse = np.unique(labels, return_inverse=True)
        weights = np.bincount(inverse).astype(np.int64)
        sums = np.zeros((len(unique), X.shape[1]), dtype=np.float64)
        np.add.at(sums, inverse, X)
        centers = sums / weights[:, None]
        residual = X - centers[inverse]
        sq = np.einsum("ij,ij->i", residual, residual)
        sses = np.bincount(inverse, weights=sq)
        radii = np.zeros(len(unique), dtype=np.float64)
        np.maximum.at(radii, inverse, np.sqrt(sq))
        order = np.argsort(inverse, kind="stable")
        point_groups = np.split(order, np.cumsum(weights)[:-1])
        return {
            "labels": inverse.astype(np.int64), "weights": weights, "centroids": centers,
            "sses": sses, "radii": radii, "point_groups": point_groups,
            "n_microclusters": len(unique),
        }

    def reduce_ward(stats, k):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(stats["centroids"])
        roots = []
        for cluster in range(k):
            ids = np.flatnonzero(labels == cluster)
            center = np.average(stats["centroids"][ids], axis=0, weights=stats["weights"][ids])
            roots.append(_Node(center, ids))
        return roots

    def labels_from_roots(roots, micro_labels, n_microclusters):
        leaf_to_cluster = np.full(n_microclusters, -1, dtype=np.int64)
        centers = np.vstack([root.centroid for root in roots])
        for cluster, root in enumerate(roots):
            leaf_to_cluster[root.leaf_ids] = cluster
        return leaf_to_cluster[np.asarray(micro_labels, dtype=np.int64)], centers

    def certify_leaf_assignments(leaf_centroids, leaf_radii, centers):
        diff = leaf_centroids[:, None, :] - centers[None, :, :]
        dist2 = np.einsum("mkd,mkd->mk", diff, diff)
        nearest = np.argmin(dist2, axis=1)
        center_diff = centers[:, None, :] - centers[None, :, :]
        center_dist = np.linalg.norm(center_diff, axis=2)
        certified = np.ones(len(leaf_centroids), dtype=bool)
        for i, assigned in enumerate(nearest):
            margins = dist2[i] - dist2[i, assigned]
            bounds = 2.0 * leaf_radii[i] * center_dist[assigned]
            competitors = np.arange(len(centers)) != assigned
            certified[i] = bool(np.all(margins[competitors] > bounds[competitors]))
        return nearest, certified

    def adaptive_refinement(X, stats, initial_centers, max_iter=30, tol=1e-5):
        centers = initial_centers.copy()
        groups = stats["point_groups"]
        leaf_centroids = stats["centroids"]
        leaf_radii = stats["radii"]
        k = len(centers)
        n = len(X)
        total_point = 0
        total_leaf = 0
        final_ambiguous_points = n
        final_ambiguous_leaves = len(groups)
        labels = np.zeros(n, dtype=np.int64)
        iterations = 0
        for iteration in range(max_iter):
            nearest, certified = certify_leaf_assignments(leaf_centroids, leaf_radii, centers)
            total_leaf += len(groups) * k
            counts = np.zeros(k, dtype=np.int64)
            sums = np.zeros((k, X.shape[1]), dtype=np.float64)
            ambiguous_points = 0
            ambiguous_leaves = 0
            for leaf_id, point_ids in enumerate(groups):
                if certified[leaf_id]:
                    cluster_id = int(nearest[leaf_id])
                    labels[point_ids] = cluster_id
                    counts[cluster_id] += int(stats["weights"][leaf_id])
                    sums[cluster_id] += stats["weights"][leaf_id] * leaf_centroids[leaf_id]
                else:
                    ambiguous_leaves += 1
                    ambiguous_points += len(point_ids)
                    block = X[point_ids]
                    diff = block[:, None, :] - centers[None, :, :]
                    dist2 = np.einsum("nkd,nkd->nk", diff, diff)
                    point_labels = np.argmin(dist2, axis=1)
                    labels[point_ids] = point_labels
                    counts += np.bincount(point_labels, minlength=k)
                    np.add.at(sums, point_labels, block)
                    total_point += len(point_ids) * k
            new_centers = centers.copy()
            nonempty = counts > 0
            new_centers[nonempty] = sums[nonempty] / counts[nonempty, None]
            shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
            centers = new_centers
            final_ambiguous_points = ambiguous_points
            final_ambiguous_leaves = ambiguous_leaves
            iterations = iteration + 1
            if shift <= tol:
                break
        info = {
            "iterations": iterations,
            "final_ambiguous_points": int(final_ambiguous_points),
            "final_ambiguous_fraction": float(final_ambiguous_points / n),
            "final_ambiguous_microclusters": int(final_ambiguous_leaves),
            "point_distance_evaluations": int(total_point),
            "microcluster_distance_evaluations": int(total_leaf),
        }
        return labels, centers, info

    def MiniBatchKMeans_for_test(m, seed, batch_size, max_iter):
        from sklearn.cluster import MiniBatchKMeans
        return MiniBatchKMeans(n_clusters=m, random_state=seed, batch_size=batch_size,
                               n_init=3, max_iter=max_iter, reassignment_ratio=0.01)

    core.build_microclusters = build_microclusters
    core.reduce_ward = reduce_ward
    core.labels_from_roots = labels_from_roots
    core.certify_leaf_assignments = certify_leaf_assignments
    core.adaptive_refinement = adaptive_refinement
    return core


def _load_adapter(monkeypatch):
    monkeypatch.setitem(sys.modules, "apmk_step1", _make_fake_core())
    path = Path(__file__).with_name("apmk_final_adapter.py")
    spec = importlib.util.spec_from_file_location("apmk_final_adapter_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_adapter_executes_ward_lloyd_and_adaptive_with_shared_seed(monkeypatch):
    adapter = _load_adapter(monkeypatch)
    rng = np.random.default_rng(123)
    X = np.vstack([
        rng.normal(loc=(-4.0, 0.0), scale=0.3, size=(100, 2)),
        rng.normal(loc=(0.0, 4.0), scale=0.3, size=(100, 2)),
        rng.normal(loc=(4.0, 0.0), scale=0.3, size=(100, 2)),
    ])
    common = dict(X=X, n_clusters=3, micro_ratio=2, random_state=42,
                  builder_max_iter=10, lloyd_max_iter=300, lloyd_tol=1e-4,
                  adaptive_max_iter=30, adaptive_tol=1e-5)
    ward = adapter.run_apmk(variant="ward", **common)
    lloyd = adapter.run_apmk(variant="lloyd", **common)
    adaptive = adapter.run_apmk(variant="adaptive", **common)
    matched = adapter.run_apmk(variant="lloyd_matched", **common)

    for result in (ward, lloyd, adaptive, matched):
        labels = result["labels"]
        assert labels.shape == (len(X),)
        assert len(np.unique(labels)) == 3
        assert result["apmk_builder_seconds"] > 0
        assert result["apmk_ward_seconds"] >= 0
        assert result["apmk_microclusters"] >= 3

    assert ward["apmk_mapping_seconds"] >= 0
    assert lloyd["apmk_refinement_seconds"] > 0
    assert adaptive["apmk_refinement_seconds"] > 0
    assert adaptive["distance_evaluations"] > 0
    assert 0.0 <= adaptive["certified_fraction"] <= 1.0
    assert 0.0 <= adaptive["certified_microcluster_fraction"] <= 1.0
    assert 0.0 <= adaptive["fallback_fraction"] <= 1.0
    assert np.isclose(adaptive["certified_fraction"] + adaptive["fallback_fraction"], 1.0)
    assert adaptive["lloyd_equivalent_distance_evaluations"] > 0
    assert matched["distance_evaluations"] == len(X) * 3 * matched["n_iter"]
    assert matched["lloyd_equivalent_distance_evaluations"] == matched["distance_evaluations"]
    assert matched["matched_lloyd_converged"] is True
    assert np.array_equal(matched["labels"], adaptive["labels"])


def test_adapter_against_real_step1_core_when_available():
    """Runs the three variants against the actual project apmk_step1.py."""
    import pytest
    try:
        import apmk_step1 as real_core  # noqa: F401
    except Exception as exc:
        pytest.skip(f"Real apmk_step1.py is not on PYTHONPATH in this test environment: {exc}")

    adapter_path = Path(__file__).with_name("apmk_final_adapter.py")
    spec = importlib.util.spec_from_file_location("apmk_final_adapter_real_core", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(adapter)

    rng = np.random.default_rng(909)
    X = np.vstack([
        rng.normal(loc=(-4.0, 0.0), scale=0.35, size=(120, 2)),
        rng.normal(loc=(0.0, 4.0), scale=0.35, size=(120, 2)),
        rng.normal(loc=(4.0, 0.0), scale=0.35, size=(120, 2)),
    ])
    common = dict(X=X, n_clusters=3, micro_ratio=2, random_state=77, builder_max_iter=3)
    outputs = [adapter.run_apmk(variant=v, **common) for v in ("ward", "lloyd", "adaptive", "lloyd_matched")]
    for output in outputs:
        assert output["labels"].shape == (len(X),)
        assert len(np.unique(output["labels"])) == 3
        assert np.isfinite(output["apmk_builder_seconds"])
        assert output["apmk_microclusters"] >= 3
    assert outputs[2]["distance_evaluations"] >= 0
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(outputs[2]["labels"], outputs[3]["labels"]) >= 0.9999
