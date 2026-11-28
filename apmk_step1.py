#!/usr/bin/env python3
"""APMK step 1: reproducible synthetic benchmark.

Compares:
  1) Lloyd K-means (scikit-learn)
  2) APMK-Size: repeatedly merge the smallest active group into its nearest
     active neighbour.
  3) APMK-Ward: repeatedly merge the pair with minimum Ward SSE increase.
  4) APMK-Adaptive: Ward initialization plus selective point-level refinement
     for microclusters whose assignments cannot be geometrically certified.

This is a research prototype, not an optimized implementation. In particular,
its microcluster builder uses MiniBatchKMeans and performs a full prediction
pass; both costs are included in the reported pipeline time.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sklearn
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score


@dataclass
class Node:
    """A node in the microcluster merge tree."""

    node_id: int
    weight: int
    centroid: np.ndarray
    sse: float
    radius: float
    left: Optional["Node"] = None
    right: Optional["Node"] = None
    leaf_id: Optional[int] = None


def make_synthetic_data(
    n_samples: int = 20_000,
    n_features: int = 8,
    n_true_clusters: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate imbalanced Gaussian blobs with known ground-truth labels."""
    if n_samples < n_true_clusters * 10:
        raise ValueError("n_samples must be at least 10 times n_true_clusters")
    if n_features < 2:
        raise ValueError("n_features must be >= 2")
    if n_true_clusters < 2:
        raise ValueError("n_true_clusters must be >= 2")

    rng = np.random.default_rng(seed)

    if n_true_clusters == 8:
        proportions = np.array([0.30, 0.20, 0.15, 0.12, 0.09, 0.06, 0.05, 0.03])
    else:
        proportions = rng.dirichlet(np.full(n_true_clusters, 0.8))

    raw_counts = proportions * n_samples
    counts = np.floor(raw_counts).astype(int)
    # Distribute rounding remainder deterministically by largest fractional parts.
    remainder = n_samples - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw_counts - counts))
        counts[order[:remainder]] += 1

    centers = rng.normal(0.0, 4.5, size=(n_true_clusters, n_features))
    # Different spreads make the test less idealized.
    spreads = np.linspace(0.65, 1.25, n_true_clusters)
    rng.shuffle(spreads)

    X_parts = []
    y_parts = []
    for cluster_id, (count, center, spread) in enumerate(zip(counts, centers, spreads)):
        points = center + rng.normal(0.0, spread, size=(count, n_features))
        X_parts.append(points)
        y_parts.append(np.full(count, cluster_id, dtype=np.int64))

    X = np.vstack(X_parts).astype(np.float64, copy=False)
    y = np.concatenate(y_parts)
    permutation = rng.permutation(n_samples)
    return X[permutation], y[permutation]


def build_microclusters(
    X: np.ndarray,
    n_microclusters: int,
    seed: int,
    batch_size: int = 1024,
    max_iter: int = 60,
) -> dict:
    """Build weighted microclusters and exact per-microcluster statistics."""
    if not (2 <= n_microclusters < len(X)):
        raise ValueError("n_microclusters must be >= 2 and < number of points")

    model = MiniBatchKMeans(
        n_clusters=n_microclusters,
        random_state=seed,
        batch_size=min(batch_size, len(X)),
        n_init=3,
        max_iter=max_iter,
        reassignment_ratio=0.01,
    )
    model.fit(X)
    raw_labels = model.predict(X)

    raw_counts = np.bincount(raw_labels, minlength=n_microclusters)
    nonempty = np.flatnonzero(raw_counts > 0)
    remap = np.full(n_microclusters, -1, dtype=np.int64)
    remap[nonempty] = np.arange(len(nonempty))
    labels = remap[raw_labels]
    m = len(nonempty)

    weights = np.bincount(labels, minlength=m).astype(np.int64)
    sums = np.zeros((m, X.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, X)
    centroids = sums / weights[:, None]

    residuals = X - centroids[labels]
    residual_norms = np.linalg.norm(residuals, axis=1)
    squared_norms = np.einsum("ij,ij->i", residuals, residuals)
    sses = np.bincount(labels, weights=squared_norms, minlength=m).astype(np.float64)
    radii = np.zeros(m, dtype=np.float64)
    np.maximum.at(radii, labels, residual_norms)

    # Store point indices by leaf. This is needed only for selective refinement.
    order = np.argsort(labels, kind="stable")
    split_points = np.cumsum(weights)[:-1]
    point_groups = np.split(order, split_points)

    return {
        "labels": labels,
        "weights": weights,
        "centroids": centroids,
        "sses": sses,
        "radii": radii,
        "point_groups": point_groups,
        "n_microclusters": m,
    }


def make_leaf_nodes(stats: dict) -> dict[int, Node]:
    nodes: dict[int, Node] = {}
    for i in range(stats["n_microclusters"]):
        nodes[i] = Node(
            node_id=i,
            weight=int(stats["weights"][i]),
            centroid=stats["centroids"][i].copy(),
            sse=float(stats["sses"][i]),
            radius=float(stats["radii"][i]),
            leaf_id=i,
        )
    return nodes


def merge_nodes(a: Node, b: Node, new_id: int) -> Node:
    """Merge two groups, preserving exact weight, mean and SSE."""
    total = a.weight + b.weight
    centroid = (a.weight * a.centroid + b.weight * b.centroid) / total
    delta = (a.weight * b.weight / total) * float(np.sum((a.centroid - b.centroid) ** 2))
    sse = a.sse + b.sse + delta

    # Conservative radius bound around the merged centroid.
    radius_a = float(np.linalg.norm(a.centroid - centroid)) + a.radius
    radius_b = float(np.linalg.norm(b.centroid - centroid)) + b.radius
    radius = max(radius_a, radius_b)

    return Node(
        node_id=new_id,
        weight=total,
        centroid=centroid,
        sse=sse,
        radius=radius,
        left=a,
        right=b,
    )


def ward_cost(a: Node, b: Node) -> float:
    return (a.weight * b.weight / (a.weight + b.weight)) * float(
        np.sum((a.centroid - b.centroid) ** 2)
    )


def reduce_smallest_first(stats: dict, k_final: int) -> list[Node]:
    """Original proposal: remove smallest active group, merge to nearest."""
    active = make_leaf_nodes(stats)
    next_id = len(active)

    while len(active) > k_final:
        source = min(active.values(), key=lambda node: (node.weight, node.node_id))
        candidates = [node for node in active.values() if node.node_id != source.node_id]
        target = min(
            candidates,
            key=lambda node: (
                float(np.sum((source.centroid - node.centroid) ** 2)),
                node.node_id,
            ),
        )
        del active[source.node_id]
        del active[target.node_id]
        merged = merge_nodes(source, target, next_id)
        active[next_id] = merged
        next_id += 1

    return sorted(active.values(), key=lambda node: node.node_id)


def reduce_ward(stats: dict, k_final: int) -> list[Node]:
    """Ward agglomeration using a lazy min-heap of pairwise merge costs."""
    active = make_leaf_nodes(stats)
    next_id = len(active)
    heap: list[tuple[float, int, int]] = []
    initial_nodes = list(active.values())

    for i in range(len(initial_nodes)):
        for j in range(i + 1, len(initial_nodes)):
            a, b = initial_nodes[i], initial_nodes[j]
            heapq.heappush(heap, (ward_cost(a, b), a.node_id, b.node_id))

    while len(active) > k_final:
        while heap:
            _, a_id, b_id = heapq.heappop(heap)
            if a_id in active and b_id in active:
                break
        else:
            raise RuntimeError("Ward heap became empty before reaching k_final")

        a = active.pop(a_id)
        b = active.pop(b_id)
        merged = merge_nodes(a, b, next_id)

        for other in active.values():
            heapq.heappush(heap, (ward_cost(merged, other), min(merged.node_id, other.node_id), max(merged.node_id, other.node_id)))

        active[next_id] = merged
        next_id += 1

    return sorted(active.values(), key=lambda node: node.node_id)


def collect_leaf_ids(node: Node, output: list[int]) -> None:
    if node.leaf_id is not None:
        output.append(node.leaf_id)
        return
    assert node.left is not None and node.right is not None
    collect_leaf_ids(node.left, output)
    collect_leaf_ids(node.right, output)


def labels_from_roots(roots: list[Node], micro_labels: np.ndarray, n_microclusters: int) -> tuple[np.ndarray, np.ndarray]:
    leaf_to_cluster = np.full(n_microclusters, -1, dtype=np.int64)
    centers = np.zeros((len(roots), roots[0].centroid.shape[0]), dtype=np.float64)
    for cluster_id, root in enumerate(roots):
        centers[cluster_id] = root.centroid
        leaves: list[int] = []
        collect_leaf_ids(root, leaves)
        leaf_to_cluster[leaves] = cluster_id
    if np.any(leaf_to_cluster < 0):
        raise RuntimeError("Some microclusters were not assigned to a final cluster")
    return leaf_to_cluster[micro_labels], centers


def certify_leaf_assignments(
    leaf_centroids: np.ndarray,
    leaf_radii: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nearest centers and a rigorous ball-radius assignment certificate.

    A leaf is certified for its nearest center a if, for every competitor j:
      ||mu-c_j||^2 - ||mu-c_a||^2 > 2 R ||c_j-c_a||.
    The radius must be an upper bound for every point's distance to the leaf mean.
    """
    diff = leaf_centroids[:, None, :] - centers[None, :, :]
    dist2 = np.einsum("mkd,mkd->mk", diff, diff)
    nearest = np.argmin(dist2, axis=1)

    center_diff = centers[:, None, :] - centers[None, :, :]
    center_dist = np.linalg.norm(center_diff, axis=2)

    certified = np.ones(len(leaf_centroids), dtype=bool)
    for i, assigned in enumerate(nearest):
        if len(centers) == 1:
            continue
        margins = dist2[i] - dist2[i, assigned]
        bounds = 2.0 * leaf_radii[i] * center_dist[assigned]
        competitors = np.arange(len(centers)) != assigned
        certified[i] = bool(np.all(margins[competitors] > bounds[competitors]))
    return nearest, certified


def adaptive_refinement(
    X: np.ndarray,
    stats: dict,
    initial_centers: np.ndarray,
    max_iter: int = 30,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Refine only uncertified microclusters at point level."""
    centers = initial_centers.copy()
    groups = stats["point_groups"]
    leaf_centroids = stats["centroids"]
    leaf_radii = stats["radii"]
    k = len(centers)
    n = len(X)

    total_point_distance_evals = 0
    total_leaf_distance_evals = 0
    final_ambiguous_points = n
    final_ambiguous_leaves = len(groups)
    iterations = 0
    labels = np.zeros(n, dtype=np.int64)

    for iteration in range(max_iter):
        nearest, certified = certify_leaf_assignments(leaf_centroids, leaf_radii, centers)
        total_leaf_distance_evals += len(groups) * k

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
                # Exact point-to-center assignment only for this ambiguous leaf.
                block = X[point_ids]
                diff = block[:, None, :] - centers[None, :, :]
                dist2 = np.einsum("nkd,nkd->nk", diff, diff)
                point_labels = np.argmin(dist2, axis=1)
                labels[point_ids] = point_labels
                counts += np.bincount(point_labels, minlength=k)
                np.add.at(sums, point_labels, block)
                total_point_distance_evals += len(point_ids) * k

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
        "point_distance_evaluations": int(total_point_distance_evals),
        "microcluster_distance_evaluations": int(total_leaf_distance_evals),
    }
    return labels, centers, info


def evaluate_result(X: np.ndarray, y_true: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> dict:
    residual = X - centers[labels]
    sse = float(np.einsum("ij,ij->", residual, residual))
    return {
        "sse": sse,
        "mse_per_point": sse / len(X),
        "ari": float(adjusted_rand_score(y_true, labels)),
    }


def timed_call(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def run_benchmark(args: argparse.Namespace) -> list[dict]:
    X, y_true = make_synthetic_data(
        n_samples=args.n,
        n_features=args.d,
        n_true_clusters=args.k,
        seed=args.seed,
    )
    k = args.k
    m0 = min(int(round(args.ratio * k)), args.n - 1)
    if m0 <= k:
        raise ValueError("ratio must produce more initial microclusters than final clusters; use ratio > 1")

    # Baseline: full-data Lloyd K-means.
    baseline_model, lloyd_s = timed_call(
        lambda: KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            max_iter=300,
            algorithm="lloyd",
            random_state=args.seed,
        ).fit(X)
    )
    lloyd_labels = baseline_model.labels_
    lloyd_metrics = evaluate_result(X, y_true, lloyd_labels, baseline_model.cluster_centers_)

    # Shared microcluster representation; this cost is included in every APMK total.
    stats, build_s = timed_call(
        lambda: build_microclusters(
            X,
            n_microclusters=m0,
            seed=args.seed,
            batch_size=args.batch_size,
            max_iter=args.micro_max_iter,
        )
    )

    rows: list[dict] = []
    rows.append({
        "method": "Lloyd-KMeans",
        "build_seconds": 0.0,
        "reduction_seconds": lloyd_s,
        "total_seconds": lloyd_s,
        **lloyd_metrics,
        "iterations": int(baseline_model.n_iter_),
        "microclusters": None,
        "ambiguous_fraction": None,
        "point_distance_evaluations": None,
    })

    # APMK-Size
    roots_size, size_s = timed_call(lambda: reduce_smallest_first(stats, k))
    labels_size, centers_size = labels_from_roots(roots_size, stats["labels"], stats["n_microclusters"])
    size_metrics = evaluate_result(X, y_true, labels_size, centers_size)
    rows.append({
        "method": "APMK-Size",
        "build_seconds": build_s,
        "reduction_seconds": size_s,
        "total_seconds": build_s + size_s,
        **size_metrics,
        "iterations": int(stats["n_microclusters"] - k),
        "microclusters": int(stats["n_microclusters"]),
        "ambiguous_fraction": None,
        "point_distance_evaluations": None,
    })

    # APMK-Ward
    roots_ward, ward_s = timed_call(lambda: reduce_ward(stats, k))
    labels_ward, centers_ward = labels_from_roots(roots_ward, stats["labels"], stats["n_microclusters"])
    ward_metrics = evaluate_result(X, y_true, labels_ward, centers_ward)
    rows.append({
        "method": "APMK-Ward",
        "build_seconds": build_s,
        "reduction_seconds": ward_s,
        "total_seconds": build_s + ward_s,
        **ward_metrics,
        "iterations": int(stats["n_microclusters"] - k),
        "microclusters": int(stats["n_microclusters"]),
        "ambiguous_fraction": None,
        "point_distance_evaluations": None,
    })

    # APMK-Adaptive: Ward hierarchy supplies initial centers; selective refinement follows.
    (adaptive_result, adaptive_s) = timed_call(
        lambda: adaptive_refinement(X, stats, centers_ward, max_iter=args.adaptive_max_iter)
    )
    adaptive_labels, adaptive_centers, adaptive_info = adaptive_result
    adaptive_metrics = evaluate_result(X, y_true, adaptive_labels, adaptive_centers)
    rows.append({
        "method": "APMK-Adaptive",
        "build_seconds": build_s,
        "reduction_seconds": ward_s + adaptive_s,
        "total_seconds": build_s + ward_s + adaptive_s,
        **adaptive_metrics,
        "iterations": adaptive_info["iterations"],
        "microclusters": int(stats["n_microclusters"]),
        "ambiguous_fraction": adaptive_info["final_ambiguous_fraction"],
        "point_distance_evaluations": adaptive_info["point_distance_evaluations"],
        "microcluster_distance_evaluations": adaptive_info["microcluster_distance_evaluations"],
        "ambiguous_microclusters": adaptive_info["final_ambiguous_microclusters"],
    })

    # Store environment and experiment metadata alongside results.
    metadata = {
        "n_samples": int(args.n),
        "n_features": int(args.d),
        "k_final": int(k),
        "requested_microclusters": int(m0),
        "actual_microclusters": int(stats["n_microclusters"]),
        "ratio": float(args.ratio),
        "seed": int(args.seed),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "note": "Synthetic imbalanced Gaussian blobs; timings include microcluster construction for APMK methods.",
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "apmk_step1_results.csv"
    json_path = output_dir / "apmk_step1_run.json"

    columns = sorted({key for row in rows for key in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "results": rows}, f, indent=2, ensure_ascii=False)

    print("\n=== APMK STEP 1: BENCHMARK ===")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print("\nResults (lower SSE/time is better; higher ARI is better):")
    header = f"{'Method':<18} {'Build(s)':>10} {'Reduce(s)':>11} {'Total(s)':>10} {'SSE':>14} {'ARI':>9} {'Ambig.%':>9}"
    print(header)
    print("-" * len(header))
    for row in rows:
        amb = row.get("ambiguous_fraction")
        amb_str = "-" if amb is None else f"{100.0 * amb:8.2f}"
        print(
            f"{row['method']:<18} "
            f"{row['build_seconds']:10.4f} "
            f"{row['reduction_seconds']:11.4f} "
            f"{row['total_seconds']:10.4f} "
            f"{row['sse']:14.4f} "
            f"{row['ari']:9.4f} "
            f"{amb_str:>9}"
        )

    print(f"\nCSV saved to:  {csv_path.resolve()}")
    print(f"JSON saved to: {json_path.resolve()}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="APMK step 1 synthetic benchmark")
    parser.add_argument("--n", type=int, default=20_000, help="number of data points")
    parser.add_argument("--d", type=int, default=8, help="number of features")
    parser.add_argument("--k", type=int, default=8, help="final/ground-truth cluster count")
    parser.add_argument("--ratio", type=float, default=5.0, help="initial microcluster count divided by K")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--batch-size", type=int, default=1024, help="MiniBatchKMeans batch size")
    parser.add_argument("--micro-max-iter", type=int, default=60, help="MiniBatchKMeans max_iter")
    parser.add_argument("--adaptive-max-iter", type=int, default=30, help="adaptive refinement iteration limit")
    parser.add_argument("--output-dir", type=str, default="apmk_results", help="directory for CSV/JSON results")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        run_benchmark(parse_args())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
