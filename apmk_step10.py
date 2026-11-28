#!/usr/bin/env python3
"""APMK Step 10: CF-faithful BIRCH comparison and reproducible benchmark.

Requires apmk_step1.py in the same directory.

Compared pipelines
------------------
APMK:
  * APMK-Ward-ratio{r}
  * APMK-Lloyd-ratio{r}: same Ward centers, then unrestricted sklearn Lloyd.

Centroidal baselines:
  * KMeans-n_init1, KMeans-n_init10, KMeans-Elkan, MiniBatchKMeans.

BIRCH:
  * BIRCH-sklearn-native: CF-tree + sklearn's documented global
    AgglomerativeClustering(Ward) over unweighted CF centroids + predict.
  * BIRCH-CF-WeightedWard: CF-tree + Ward using actual CF populations and
    within-CF SSE, then map points to nearest CF centroid.
  * BIRCH-CF-WeightedWard-Lloyd: same weighted CF-Ward initialization,
    followed by unrestricted sklearn Lloyd (BIRCH Phase-4-style refinement).

Important implementation notes
------------------------------
* BIRCH leaf CF statistics are extracted from scikit-learn's CF-tree objects.
  These are implementation-level attributes, so every extraction is checked
  against N, sum(X), sum(||x||^2), and subcluster_centers_. A version mismatch
  fails visibly; no unweighted fallback is silently substituted.
* BIRCH threshold values are a dimension-scaled grid:
      threshold = multiplier * sqrt(n_features)
  Multipliers are fixed before seeing labels. All valid thresholds are
  reported; labels never choose a threshold.
* BIRCH is deterministic for a fixed input order/configuration, so it runs
  once per dataset and threshold rather than being repeated with fake seeds.
* Weighted Ward uses the CF population n_i and exact internal SSE_i. This is
  a weighted CF-Ward comparator, not a claim that the complete original
  BIRCH algorithm is identical to Ward.
* Original points are mapped to their nearest BIRCH leaf-CF centroid, then
  through the global CF labels, matching scikit-learn Birch's prediction
  semantics. CF insertion populations may differ from nearest-centroid
  prediction counts; their count-distribution total-variation distance is logged.
* The weighted Ward implementation reuses the tested APMK Ward reducer.
  A CF-count safety cap limits its quadratic heap growth.

This is an experimental benchmark, not publication-grade evidence by itself.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import sys
import threading
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans, MiniBatchKMeans
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import apmk_step1 as core

try:
    import psutil
except Exception:  # Optional; peak RSS fields remain empty without psutil.
    psutil = None


RAW_FIELDS = [
    "dataset_id", "dataset_source", "dataset_metadata_json", "scenario",
    "n_samples", "n_features", "k_true", "data_seed", "run_seed",
    "run_seed_mode", "method", "micro_ratio", "requested_microclusters",
    "microclusters_actual", "apmk_builder_max_iter", "batch_size", "threads",
    "max_iter", "estimator_max_iter", "tol", "birch_threshold_multiplier",
    "birch_threshold", "birch_branching_factor", "birch_max_cf",
    "build_seconds", "ward_seconds", "mapping_seconds", "refinement_seconds",
    "total_seconds", "throughput_points_per_second", "n_iter", "ward_merges",
    "converged", "inertia_reported", "sse", "mse_per_point", "ari", "ami",
    "homogeneity", "completeness", "v_measure", "silhouette_sampled",
    "silhouette_sample_size", "calinski_harabasz", "davies_bouldin",
    "n_clusters_found", "cluster_size_min", "cluster_size_max",
    "cluster_size_cv", "singleton_cluster_fraction", "noise_fraction",
    "cf_subclusters", "cf_prediction_count_tv",
    "cf_prediction_count_l1", "cf_membership_diagnostic_error", "rss_before_mb", "peak_rss_mb",
    "peak_rss_delta_mb", "rss_after_mb", "seed_repeatability_ari",
    "status", "error",
]

NUMERIC_SUMMARY_FIELDS = [
    "total_seconds", "build_seconds", "ward_seconds", "mapping_seconds",
    "refinement_seconds", "throughput_points_per_second", "sse",
    "mse_per_point", "ari", "ami", "homogeneity", "completeness",
    "v_measure", "silhouette_sampled", "calinski_harabasz", "davies_bouldin",
    "n_clusters_found", "cluster_size_min", "cluster_size_max",
    "cluster_size_cv", "singleton_cluster_fraction", "noise_fraction",
    "peak_rss_mb", "peak_rss_delta_mb", "n_iter", "cf_subclusters",
    "cf_prediction_count_tv", "cf_prediction_count_l1",
    "seed_repeatability_ari",
]

CORE_METHODS = [
    "APMK-Ward-ratio2", "APMK-Ward-ratio5",
    "APMK-Lloyd-ratio2", "APMK-Lloyd-ratio5",
    "KMeans-n_init1", "KMeans-n_init10", "KMeans-Elkan", "MiniBatchKMeans",
]


class PeakRSS:
    """Approximate native-process peak RSS sampler; sampling interval is configurable."""
    def __init__(self, interval_ms: float = 5.0):
        self.interval = max(float(interval_ms), 1.0) / 1000.0
        self.available = psutil is not None
        try:
            self.process = psutil.Process(os.getpid()) if self.available else None
        except Exception:
            self.available = False
            self.process = None
        self.before = self.peak = self.after = None
        self._stop = threading.Event()
        self._thread = None

    def _read(self):
        try:
            return float(self.process.memory_info().rss / (1024 * 1024))
        except Exception:
            return None

    def _loop(self):
        while not self._stop.wait(self.interval):
            value = self._read()
            if value is not None:
                self.peak = value if self.peak is None else max(self.peak, value)

    def __enter__(self):
        if self.available:
            self.before = self._read()
            self.peak = self.before
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.available:
            value = self._read()
            if value is not None:
                self.peak = value if self.peak is None else max(self.peak, value)
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            self.after = self._read()

    @property
    def peak_delta(self):
        if self.peak is None or self.before is None:
            return None
        return max(0.0, self.peak - self.before)


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def rss_mb():
    if psutil is None:
        return None
    try:
        return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
    except Exception:
        return None


def make_scenario_data(n_samples, n_features, k, data_seed, center_scale, spread_multiplier):
    """Same generator as Steps 3, 8 and 9 for direct comparability."""
    rng = np.random.default_rng(data_seed)
    proportions = (
        np.array([0.30, 0.20, 0.15, 0.12, 0.09, 0.06, 0.05, 0.03])
        if k == 8 else rng.dirichlet(np.full(k, 0.8))
    )
    raw = proportions * n_samples
    counts = np.floor(raw).astype(int)
    remainder = n_samples - int(counts.sum())
    if remainder:
        counts[np.argsort(-(raw - counts))[:remainder]] += 1
    centers = rng.normal(0.0, center_scale, size=(k, n_features))
    spreads = np.linspace(0.65, 1.25, k) * spread_multiplier
    rng.shuffle(spreads)
    xs, ys = [], []
    for label, (count, center, spread) in enumerate(zip(counts, centers, spreads)):
        if count:
            xs.append(center + rng.normal(0.0, spread, size=(count, n_features)))
            ys.append(np.full(count, label, dtype=np.int64))
    X = np.vstack(xs).astype(np.float64, copy=False)
    y = np.concatenate(ys)
    order = rng.permutation(len(X))
    X, y = X[order], y[order]
    dist = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    upper = dist[np.triu_indices(k, 1)]
    meta = {
        "center_scale": float(center_scale),
        "spread_multiplier": float(spread_multiplier),
        "min_center_distance": float(upper.min()),
        "median_center_distance": float(np.median(upper)),
        "mean_center_distance": float(upper.mean()),
        "min_cluster_sigma": float(spreads.min()),
        "max_cluster_sigma": float(spreads.max()),
        "requested_k": int(k),
        "observed_true_classes": int(len(np.unique(y))),
    }
    return X, y, meta


def load_real_data(name: str):
    loaders = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
        "digits": load_digits,
    }
    if name not in loaders:
        raise ValueError(f"Unsupported real dataset {name!r}; choose from {sorted(loaders)}")
    bunch = loaders[name]()
    X_raw = np.asarray(bunch.data, dtype=np.float64)
    X = StandardScaler().fit_transform(X_raw)
    y = np.asarray(bunch.target)
    return X, y, {
        "dataset_name": name,
        "preprocessing": "StandardScaler fitted on all feature rows; labels are not used for fitting or threshold choice.",
        "original_feature_count": int(X.shape[1]),
        "observed_classes": int(len(np.unique(y))),
        "class_labels_used_for": "K and external evaluation only",
    }


def make_silhouette_indices(n: int, sample_size: int, seed: int):
    size = min(max(2, int(sample_size)), n)
    if size == n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=size, replace=False)).astype(np.int64)


def clustering_metrics(X, y_true, labels, silhouette_indices):
    """Compute all metrics outside fit timers using one shared silhouette sample."""
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (len(X),):
        raise ValueError(f"Expected {len(X)} labels; got shape {labels.shape}")
    unique, inverse = np.unique(labels, return_inverse=True)
    counts = np.bincount(inverse).astype(np.int64)
    noise = labels == -1
    nonnoise = labels[~noise]
    nonnoise_counts = np.unique(nonnoise, return_counts=True)[1]
    k_found = len(nonnoise_counts)

    sums = np.zeros((len(unique), X.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, X)
    point_sq = np.einsum("ij,ij->i", X, X, optimize=True)
    sum_sq = np.bincount(inverse, weights=point_sq, minlength=len(unique))
    within = sum_sq - np.einsum("ij,ij->i", sums, sums) / np.maximum(counts, 1)
    sse = float(np.maximum(within, 0.0).sum())

    out = {
        "sse": sse,
        "mse_per_point": sse / len(X),
        "n_clusters_found": int(k_found),
        "cluster_size_min": int(nonnoise_counts.min()) if len(nonnoise_counts) else None,
        "cluster_size_max": int(nonnoise_counts.max()) if len(nonnoise_counts) else None,
        "cluster_size_cv": float(nonnoise_counts.std() / nonnoise_counts.mean()) if len(nonnoise_counts) and nonnoise_counts.mean() else None,
        "singleton_cluster_fraction": float(np.mean(nonnoise_counts == 1)) if len(nonnoise_counts) else None,
        "noise_fraction": float(noise.mean()),
    }
    if y_true is not None and len(np.unique(y_true)) > 1:
        out.update({
            "ari": float(adjusted_rand_score(y_true, labels)),
            "ami": float(adjusted_mutual_info_score(y_true, labels)),
            "homogeneity": float(homogeneity_score(y_true, labels)),
            "completeness": float(completeness_score(y_true, labels)),
            "v_measure": float(v_measure_score(y_true, labels)),
        })
    else:
        out.update({k: None for k in ("ari", "ami", "homogeneity", "completeness", "v_measure")})

    if 2 <= k_found < len(X):
        sample_labels = labels[silhouette_indices]
        try:
            if 2 <= len(np.unique(sample_labels)) < len(sample_labels):
                out["silhouette_sampled"] = float(
                    silhouette_score(X[silhouette_indices], sample_labels, metric="euclidean")
                )
            else:
                out["silhouette_sampled"] = None
        except Exception:
            out["silhouette_sampled"] = None
        try:
            out["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        except Exception:
            out["calinski_harabasz"] = None
        try:
            out["davies_bouldin"] = float(davies_bouldin_score(X, labels))
        except Exception:
            out["davies_bouldin"] = None
    else:
        out["silhouette_sampled"] = None
        out["calinski_harabasz"] = None
        out["davies_bouldin"] = None
    out["silhouette_sample_size"] = int(len(silhouette_indices))
    return out


def make_baselines(k, seed, batch_size, max_iter, tol):
    return [
        ("KMeans-n_init1", KMeans(n_clusters=k, init="k-means++", n_init=1,
            max_iter=max_iter, tol=tol, algorithm="lloyd", random_state=seed)),
        ("KMeans-n_init10", KMeans(n_clusters=k, init="k-means++", n_init=10,
            max_iter=max_iter, tol=tol, algorithm="lloyd", random_state=seed)),
        ("KMeans-Elkan", KMeans(n_clusters=k, init="k-means++", n_init=1,
            max_iter=max_iter, tol=tol, algorithm="elkan", random_state=seed)),
        ("MiniBatchKMeans", MiniBatchKMeans(n_clusters=k, random_state=seed,
            batch_size=min(batch_size, 8192), n_init=3, max_iter=100,
            reassignment_ratio=0.01)),
    ]


def extract_birch_cf_statistics(birch: Birch, X: np.ndarray):
    """Extract ordered leaf CFs and validate all additive sufficient statistics.

    The leaf linked-list order is the same order used to construct
    Birch.subcluster_centers_. CFSubcluster fields are implementation-level
    attributes; validation makes a scikit-learn representation change fail
    loudly rather than silently using invalid weights.
    """
    if not hasattr(birch, "dummy_leaf_") or not hasattr(birch, "subcluster_centers_"):
        raise RuntimeError("This scikit-learn Birch version does not expose expected CF-tree attributes")
    weights, linear_sums, squared_sums, centers = [], [], [], []
    leaf = birch.dummy_leaf_.next_leaf_
    leaf_guard = 0
    while leaf is not None:
        leaf_guard += 1
        if leaf_guard > len(X) + 1:
            raise RuntimeError("BIRCH leaf linked list contains a cycle")
        for sc in leaf.subclusters_:
            required = ("n_samples_", "linear_sum_", "squared_sum_", "centroid_")
            missing = [name for name in required if not hasattr(sc, name)]
            if missing:
                raise RuntimeError(f"BIRCH CF object lacks required fields: {missing}")
            w = int(sc.n_samples_)
            ls = np.asarray(sc.linear_sum_, dtype=np.float64).copy()
            sq = float(sc.squared_sum_)
            mu = np.asarray(sc.centroid_, dtype=np.float64).copy()
            if w <= 0 or ls.shape != (X.shape[1],) or mu.shape != (X.shape[1],):
                raise RuntimeError("Invalid BIRCH CF weight/linear sum/centroid shape")
            if not np.allclose(mu, ls / w, rtol=2e-6, atol=2e-7):
                raise RuntimeError("BIRCH CF centroid is inconsistent with linear_sum / n_samples")
            weights.append(w)
            linear_sums.append(ls)
            squared_sums.append(sq)
            centers.append(mu)
        leaf = leaf.next_leaf_

    if not weights:
        raise RuntimeError("BIRCH produced no leaf CF subclusters")
    weights_arr = np.asarray(weights, dtype=np.int64)
    ls_arr = np.vstack(linear_sums)
    sq_arr = np.asarray(squared_sums, dtype=np.float64)
    centers_arr = np.vstack(centers)
    reported_centers = np.asarray(birch.subcluster_centers_, dtype=np.float64)

    if len(centers_arr) != len(reported_centers):
        raise RuntimeError("Extracted CF count does not match Birch.subcluster_centers_ length")
    if not np.allclose(centers_arr, reported_centers, rtol=2e-6, atol=2e-7):
        raise RuntimeError("Extracted CF order/centroids do not match Birch.subcluster_centers_")
    if int(weights_arr.sum()) != len(X):
        raise RuntimeError(f"CF populations sum to {weights_arr.sum()}, expected N={len(X)}")
    if not np.allclose(ls_arr.sum(axis=0), X.sum(axis=0), rtol=2e-6, atol=2e-5):
        raise RuntimeError("BIRCH CF linear sums do not reconstruct sum(X)")
    x_sq_total = float(np.einsum("ij,ij->", X, X, optimize=True))
    if not np.isclose(sq_arr.sum(), x_sq_total, rtol=2e-6, atol=2e-4):
        raise RuntimeError("BIRCH CF squared sums do not reconstruct sum(||x||^2)")

    # Exact within-CF SSE from CF=(N, LS, SS).
    cent_sq = np.einsum("ij,ij->i", ls_arr, ls_arr) / weights_arr
    raw_sses = sq_arr - cent_sq

    # Permit small floating-point cancellation, but reject invalid CF statistics.
    numerical_tol = 1e-10 * np.maximum(
        1.0, np.maximum(np.abs(sq_arr), np.abs(cent_sq))
    )

    if np.any(raw_sses < -numerical_tol):
        raise RuntimeError("BIRCH CF produced significantly negative SSE")

    sses = np.maximum(raw_sses, 0.0)

    # Conservative upper bound on maximum distance from CF centroid:
    # max(||x - centroid||) <= sqrt(sum(||x - centroid||^2)).
    radii = np.sqrt(sses)

    return {
        "weights": weights_arr,
        "centroids": centers_arr,
        "sses": sses,
        "radii": radii,
        "squared_sums": sq_arr,
        "linear_sums": ls_arr,
        "n_microclusters": int(len(weights_arr)),
    }


def cf_prediction_count_diagnostic(birch, X, weights):
    """Compare CF-tree insertion counts with Birch.predict nearest-CF counts.

    Returns total-variation distance between the two count distributions, not
    a pointwise reassignment rate (the original insertion labels are not stored).
    """
    # With n_clusters=None, scikit-learn's subcluster labels are the CF indices.
    point_cf = np.asarray(birch.predict(X), dtype=np.int64)
    if point_cf.shape != (len(X),):
        raise RuntimeError("Birch.predict returned an unexpected label shape")
    if int(point_cf.min()) < 0 or int(point_cf.max()) >= len(weights):
        raise RuntimeError("Birch.predict labels are outside the CF index range")
    predicted_counts = np.bincount(point_cf, minlength=len(weights)).astype(np.int64)
    l1 = int(np.abs(predicted_counts - weights).sum())
    fraction = float(0.5 * l1 / len(X))
    return point_cf, fraction, l1


def build_weighted_ward_from_cf(cf_stats, k):
    """Reuse APMK's exact weighted-Ward reducer on BIRCH CF statistics."""
    roots = core.reduce_ward(cf_stats, k)
    cf_to_cluster, centers = core.labels_from_roots(
        roots,
        np.arange(cf_stats["n_microclusters"], dtype=np.int64),
        cf_stats["n_microclusters"],
    )
    return roots, cf_to_cluster, centers


def base_row(args, dataset_id, dataset_source, scenario, X, k, data_seed, run_seed,
             run_seed_mode, method, metadata=None):
    return {
        "dataset_id": dataset_id,
        "dataset_source": dataset_source,
        "dataset_metadata_json": json.dumps(metadata or {}, sort_keys=True),
        "scenario": scenario,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "k_true": int(k),
        "data_seed": data_seed,
        "run_seed": run_seed,
        "run_seed_mode": run_seed_mode,
        "method": method,
        "batch_size": int(args.batch_size),
        "threads": int(args.threads),
        "max_iter": int(args.max_iter),
        "estimator_max_iter": None,
        "tol": float(args.tol),
        "birch_branching_factor": int(args.birch_branching_factor),
        "birch_max_cf": int(args.birch_max_cf),
    }


def attach_memory(row, memory, shared_peak=None, shared_before=None):
    before = shared_before if shared_before is not None else memory.before
    peaks = [x for x in (shared_peak, memory.peak) if x is not None]
    peak = max(peaks) if peaks else None
    row["rss_before_mb"] = before
    row["peak_rss_mb"] = peak
    row["peak_rss_delta_mb"] = max(0.0, peak - before) if peak is not None and before is not None else None
    row["rss_after_mb"] = memory.after


def run_apmk_and_baselines(args, X, y, dataset_id, dataset_source, scenario,
                           k, data_seed, metadata, checkpoint):
    n = len(X)
    silhouette_seed = int(args.silhouette_seed + (data_seed or 0) + sum(ord(c) for c in dataset_id) % 10000)
    silhouette_indices = make_silhouette_indices(n, args.silhouette_sample_size, silhouette_seed)
    local_rows = []
    labels_by_method = defaultdict(list)

    def emit(row):
        local_rows.append(row)
        checkpoint.emit(row)

    print(f"\nRunning {dataset_id} | N={n}, d={X.shape[1]}, K={k} | RSS={rss_mb()}", flush=True)

    # APMK Ward + Lloyd, with shared builder/Ward run per ratio and run seed.
    for ratio in args.micro_ratios:
        m0 = max(k + 1, int(round(float(ratio) * k)))
        method_ward = f"APMK-Ward-ratio{ratio:g}"
        method_lloyd = f"APMK-Lloyd-ratio{ratio:g}"
        for seed in args.run_seeds:
            base_ward = base_row(args, dataset_id, dataset_source, scenario, X, k,
                                 data_seed, int(seed), "random_state", method_ward, metadata)
            base_lloyd = base_row(args, dataset_id, dataset_source, scenario, X, k,
                                  data_seed, int(seed), "random_state", method_lloyd, metadata)
            if m0 >= n:
                for base in (base_ward, base_lloyd):
                    emit({**base, "micro_ratio": float(ratio), "requested_microclusters": m0,
                          "status": "skipped_invalid_M0", "error": f"M0={m0} must be smaller than N={n}"})
                continue

            shared = PeakRSS(args.rss_sample_interval_ms)
            stats = roots = ward_labels = ward_centers = None
            try:
                with shared:
                    stats, build_s = timed(lambda: core.build_microclusters(
                        X, n_microclusters=m0, seed=int(seed),
                        batch_size=min(args.batch_size, n), max_iter=args.apmk_builder_iter,
                    ))
                    roots, ward_s = timed(lambda: core.reduce_ward(stats, k))
                    (ward_labels, ward_centers), mapping_s = timed(lambda: core.labels_from_roots(
                        roots, stats["labels"], stats["n_microclusters"]
                    ))
                common_peak = shared.peak
                common_before = shared.before
                common_stats = {
                    "micro_ratio": float(ratio),
                    "requested_microclusters": int(m0),
                    "microclusters_actual": int(stats["n_microclusters"]),
                    "apmk_builder_max_iter": int(args.apmk_builder_iter),
                    "build_seconds": float(build_s),
                    "ward_seconds": float(ward_s),
                    "ward_merges": int(stats["n_microclusters"] - k),
                }
                ward_total = build_s + ward_s + mapping_s
                row = {
                    **base_ward, **common_stats,
                    "mapping_seconds": float(mapping_s), "refinement_seconds": 0.0,
                    "total_seconds": float(ward_total),
                    "throughput_points_per_second": float(n / ward_total) if ward_total else None,
                    "status": "ok",
                    **clustering_metrics(X, y, ward_labels, silhouette_indices),
                }
                attach_memory(row, shared)
                labels_by_method[method_ward].append(ward_labels.astype(np.int32, copy=True))
                emit(row)
            except Exception as exc:
                emit({**base_ward, "micro_ratio": float(ratio), "requested_microclusters": int(m0),
                      "status": "failed", "error": repr(exc)})
                emit({**base_lloyd, "micro_ratio": float(ratio), "requested_microclusters": int(m0),
                      "status": "failed", "error": "APMK builder/Ward failed: " + repr(exc)})
                stats = roots = ward_labels = ward_centers = None
                shared = None
                gc.collect()
                continue

            # Same APMK initialization, but free point reassignment in sklearn Lloyd.
            refine_memory = PeakRSS(args.rss_sample_interval_ms)
            try:
                model = KMeans(
                    n_clusters=k, init=np.asarray(ward_centers, dtype=np.float64),
                    n_init=1, max_iter=args.max_iter, tol=args.tol,
                    algorithm="lloyd", random_state=int(seed),
                )
                with refine_memory:
                    fitted, refine_s = timed(lambda: model.fit(X))
                labels = np.asarray(fitted.labels_, dtype=np.int64)
                total = build_s + ward_s + refine_s
                lloyd_row = {
                    **base_lloyd, **common_stats,
                    "mapping_seconds": 0.0,
                    "refinement_seconds": float(refine_s),
                    "total_seconds": float(total),
                    "throughput_points_per_second": float(n / total) if total else None,
                    "n_iter": int(fitted.n_iter_),
                    "estimator_max_iter": int(args.max_iter),
                    "converged": bool(fitted.n_iter_ < args.max_iter),
                    "inertia_reported": float(fitted.inertia_),
                    "status": "ok",
                    **clustering_metrics(X, y, labels, silhouette_indices),
                }
                attach_memory(lloyd_row, refine_memory, shared_peak=common_peak, shared_before=common_before)
                labels_by_method[method_lloyd].append(labels.astype(np.int32, copy=True))
                emit(lloyd_row)
            except Exception as exc:
                emit({**base_lloyd, "micro_ratio": float(ratio), "requested_microclusters": int(m0),
                      "status": "failed", "error": repr(exc)})
            finally:
                stats = roots = ward_labels = ward_centers = fitted = model = labels = None
                shared = refine_memory = None
                gc.collect()

    # Centroidal baselines.
    for seed in args.run_seeds:
        for method, estimator in make_baselines(k, int(seed), args.batch_size, args.max_iter, args.tol):
            base = base_row(args, dataset_id, dataset_source, scenario, X, k,
                            data_seed, int(seed), "random_state", method, metadata)
            memory = PeakRSS(args.rss_sample_interval_ms)
            try:
                with memory:
                    fitted, elapsed = timed(lambda: estimator.fit(X))
                labels = np.asarray(fitted.labels_, dtype=np.int64)
                row = {
                    **base,
                    "build_seconds": 0.0, "ward_seconds": 0.0, "mapping_seconds": 0.0,
                    "refinement_seconds": float(elapsed), "total_seconds": float(elapsed),
                    "throughput_points_per_second": float(n / elapsed) if elapsed else None,
                    "n_iter": int(getattr(fitted, "n_iter_", -1)),
                    "estimator_max_iter": int(getattr(fitted, "max_iter", args.max_iter)),
                    "converged": bool(getattr(fitted, "n_iter_", args.max_iter + 1) < getattr(fitted, "max_iter", args.max_iter)),
                    "inertia_reported": float(getattr(fitted, "inertia_", float("nan"))),
                    "status": "ok",
                    **clustering_metrics(X, y, labels, silhouette_indices),
                }
                attach_memory(row, memory)
                labels_by_method[method].append(labels.astype(np.int32, copy=True))
                emit(row)
            except Exception as exc:
                emit({**base, "status": "failed", "error": repr(exc)})
            finally:
                estimator = fitted = labels = memory = None
                gc.collect()

    # Repeatability is computed only for genuinely randomized/repeated methods.
    for method, rows in _group_rows(local_rows).items():
        labels_runs = labels_by_method.get(method, [])
        if len(labels_runs) >= 2:
            pairs = [adjusted_rand_score(labels_runs[i], labels_runs[j])
                     for i, j in combinations(range(len(labels_runs)), 2)]
            value = float(np.mean(pairs))
            for row in rows:
                row["seed_repeatability_ari"] = value

    del labels_by_method, local_rows
    gc.collect()


def _group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row.get("status") == "ok":
            grouped[row["method"]].append(row)
    return grouped


def run_birch_threshold(args, X, y, dataset_id, dataset_source, scenario,
                        k, data_seed, metadata, multiplier, checkpoint):
    """Run three BIRCH global-stage variants for one fixed threshold."""
    n, d = X.shape
    threshold = float(multiplier * math.sqrt(d))
    tag = f"thr{threshold:.4g}"
    method_names = [
        f"BIRCH-sklearn-native-{tag}",
        f"BIRCH-CF-WeightedWard-{tag}",
        f"BIRCH-CF-WeightedWard-Lloyd-{tag}",
    ]
    bases = [base_row(args, dataset_id, dataset_source, scenario, X, k,
                      data_seed, None, "deterministic", name, metadata) for name in method_names]
    for row in bases:
        row["birch_threshold_multiplier"] = float(multiplier)
        row["birch_threshold"] = threshold

    build_memory = PeakRSS(args.rss_sample_interval_ms)
    birch = cf_stats = None
    try:
        with build_memory:
            birch, build_s = timed(lambda: Birch(
                threshold=threshold,
                branching_factor=args.birch_branching_factor,
                n_clusters=None,
                compute_labels=False,
            ).fit(X))
            cf_stats = extract_birch_cf_statistics(birch, X)
            n_cf = int(cf_stats["n_microclusters"])
        shared_peak = build_memory.peak
        shared_before = build_memory.before
        shared_after = build_memory.after
    except Exception as exc:
        for base in bases:
            checkpoint.emit({**base, "status": "failed_cf_extraction", "error": repr(exc)})
        return

    if n_cf < k or n_cf > args.birch_max_cf:
        status = "skipped_cf_below_k" if n_cf < k else "skipped_cf_cap"
        message = (f"CF count {n_cf} is below K={k}" if n_cf < k else
                   f"CF count {n_cf} exceeds --birch-max-cf={args.birch_max_cf}; try a larger threshold multiplier or cap")
        for base in bases:
            checkpoint.emit({
                **base, "cf_subclusters": n_cf, "build_seconds": float(build_s),
                "rss_before_mb": shared_before, "peak_rss_mb": shared_peak,
                "peak_rss_delta_mb": (max(0.0, shared_peak - shared_before)
                                       if shared_peak is not None and shared_before is not None else None),
                "rss_after_mb": shared_after, "status": status, "error": message,
            })
        del birch, cf_stats
        gc.collect()
        return

    # The tree-vs-predict membership diagnostic is deferred until after all
    # timed pipelines, so it cannot contaminate their time or RSS measurements.
    emitted_rows = []
    mismatch_fraction = None
    mismatch_l1 = None

    # 1) scikit-learn Birch native global phase: unweighted Ward over CF centers.
    native_memory = PeakRSS(args.rss_sample_interval_ms)
    try:
        if n_cf == k:
            native_cf_labels = np.arange(n_cf, dtype=np.int64)
            native_ward_s = 0.0
        else:
            native_cf_labels, native_ward_s = timed(lambda: AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(cf_stats["centroids"]))
        birch.subcluster_labels_ = np.asarray(native_cf_labels, dtype=np.int64)
        with native_memory:
            native_labels, native_map_s = timed(lambda: birch.predict(X))
        native_total = build_s + native_ward_s + native_map_s
        native_row = {
            **bases[0], "cf_subclusters": n_cf,
            "build_seconds": float(build_s), "ward_seconds": float(native_ward_s),
            "mapping_seconds": float(native_map_s), "refinement_seconds": 0.0,
            "total_seconds": float(native_total),
            "throughput_points_per_second": float(n / native_total) if native_total else None,
            "cf_prediction_count_tv": mismatch_fraction,
            "cf_prediction_count_l1": mismatch_l1,
            "status": "ok",
            **clustering_metrics(X, y, native_labels, make_silhouette_indices(
                n, args.silhouette_sample_size, args.silhouette_seed + int(data_seed or 0) + sum(map(ord, dataset_id)) % 10000
            )),
        }
        attach_memory(native_row, native_memory, shared_peak=shared_peak, shared_before=shared_before)
        checkpoint.emit(native_row)
        emitted_rows.append(native_row)
    except Exception as exc:
        checkpoint.emit({**bases[0], "cf_subclusters": n_cf, "build_seconds": float(build_s),
                         "status": "failed_native_global", "error": repr(exc)})

    # 2) Exact weighted Ward over BIRCH CF populations and internal SSE.
    weighted_memory = PeakRSS(args.rss_sample_interval_ms)
    try:
        (roots, cf_to_cluster, weighted_centers), weighted_ward_s = timed(
            lambda: _weighted_ward_pipeline(cf_stats, k)
        )
        birch.subcluster_labels_ = np.asarray(cf_to_cluster, dtype=np.int64)
        with weighted_memory:
            weighted_labels, weighted_map_s = timed(lambda: birch.predict(X))
        weighted_total = build_s + weighted_ward_s + weighted_map_s
        weighted_row = {
            **bases[1], "cf_subclusters": n_cf,
            "build_seconds": float(build_s), "ward_seconds": float(weighted_ward_s),
            "mapping_seconds": float(weighted_map_s), "refinement_seconds": 0.0,
            "total_seconds": float(weighted_total),
            "throughput_points_per_second": float(n / weighted_total) if weighted_total else None,
            "ward_merges": int(n_cf - k),
            "cf_prediction_count_tv": mismatch_fraction,
            "cf_prediction_count_l1": mismatch_l1,
            "status": "ok",
            **clustering_metrics(X, y, weighted_labels, make_silhouette_indices(
                n, args.silhouette_sample_size, args.silhouette_seed + int(data_seed or 0) + sum(map(ord, dataset_id)) % 10000
            )),
        }
        attach_memory(weighted_row, weighted_memory, shared_peak=shared_peak, shared_before=shared_before)
        checkpoint.emit(weighted_row)
        emitted_rows.append(weighted_row)
    except Exception as exc:
        checkpoint.emit({**bases[1], "cf_subclusters": n_cf, "build_seconds": float(build_s),
                         "status": "failed_weighted_ward", "error": repr(exc)})

    # 3) CF-weighted Ward centers followed by unrestricted sklearn Lloyd.
    lloyd_memory = PeakRSS(args.rss_sample_interval_ms)
    weighted_ward_ok = False
    try:
        # Reuse the weighted-Ward result already computed above. Its time is
        # charged again as part of this independent pipeline, not recomputed.
        if "weighted_centers" not in locals() or "weighted_ward_s" not in locals():
            raise RuntimeError("Weighted Ward stage did not produce valid initialization centers")
        weighted_ward_ok = True
        lloyd_model = KMeans(
            n_clusters=k, init=np.asarray(weighted_centers, dtype=np.float64),
            n_init=1, max_iter=args.max_iter, tol=args.tol,
            algorithm="lloyd", random_state=0,
        )
        with lloyd_memory:
            fitted, refine_s = timed(lambda: lloyd_model.fit(X))
        labels = np.asarray(fitted.labels_, dtype=np.int64)
        total = build_s + weighted_ward_s + refine_s
        lloyd_row = {
            **bases[2], "cf_subclusters": n_cf,
            "build_seconds": float(build_s), "ward_seconds": float(weighted_ward_s),
            "mapping_seconds": 0.0, "refinement_seconds": float(refine_s),
            "total_seconds": float(total),
            "throughput_points_per_second": float(n / total) if total else None,
            "n_iter": int(fitted.n_iter_), "estimator_max_iter": int(args.max_iter),
            "converged": bool(fitted.n_iter_ < args.max_iter),
            "inertia_reported": float(fitted.inertia_),
            "status": "ok",
            **clustering_metrics(X, y, labels, make_silhouette_indices(
                n, args.silhouette_sample_size, args.silhouette_seed + int(data_seed or 0) + sum(map(ord, dataset_id)) % 10000
            )),
        }
        shared_pipeline_peak = max(
            [v for v in (shared_peak, weighted_memory.peak, lloyd_memory.peak) if v is not None],
            default=None,
        )
        attach_memory(lloyd_row, lloyd_memory, shared_peak=shared_pipeline_peak, shared_before=shared_before)
        checkpoint.emit(lloyd_row)
        emitted_rows.append(lloyd_row)
    except Exception as exc:
        checkpoint.emit({**bases[2], "cf_subclusters": n_cf, "build_seconds": float(build_s),
                         "status": "failed_weighted_ward_lloyd", "error": repr(exc)})

    # Diagnostic only: compare the CF insertion populations with the nearest-CF
    # point assignments that Birch.predict uses. Not included in pipeline time.
    try:
        birch.subcluster_labels_ = np.arange(n_cf, dtype=np.int64)
        _, mismatch_fraction, mismatch_l1 = cf_prediction_count_diagnostic(
            birch, X, cf_stats["weights"]
        )
        for emitted in emitted_rows:
            emitted["cf_prediction_count_tv"] = mismatch_fraction
            emitted["cf_prediction_count_l1"] = mismatch_l1
    except Exception as exc:
        # Keep successful clustering rows but make the diagnostic failure explicit.
        for emitted in emitted_rows:
            emitted["cf_prediction_count_tv"] = None
            emitted["cf_prediction_count_l1"] = None
            emitted["cf_membership_diagnostic_error"] = repr(exc)
    finally:
        birch = cf_stats = native_labels = weighted_labels = None
        roots = cf_to_cluster = weighted_centers = fitted = labels = lloyd_model = None
        build_memory = native_memory = weighted_memory = lloyd_memory = None
        gc.collect()


def _weighted_ward_pipeline(cf_stats, k):
    return build_weighted_ward_from_cf(cf_stats, k)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") == "ok" and row.get("total_seconds") is not None:
            groups[(row["dataset_id"], row["method"])].append(row)
    out = []
    for (dataset_id, method), items in sorted(groups.items()):
        first = items[0]
        entry = {
            "dataset_id": dataset_id,
            "dataset_source": first.get("dataset_source"),
            "scenario": first.get("scenario"),
            "n_samples": first.get("n_samples"),
            "n_features": first.get("n_features"),
            "k_true": first.get("k_true"),
            "method": method,
            "micro_ratio": first.get("micro_ratio"),
            "birch_threshold_multiplier": first.get("birch_threshold_multiplier"),
            "birch_threshold": first.get("birch_threshold"),
            "cf_subclusters": first.get("cf_subclusters"),
            "runs": len(items),
        }
        for field in NUMERIC_SUMMARY_FIELDS:
            values = [float(r[field]) for r in items
                      if r.get(field) is not None and isinstance(r.get(field), (int, float, np.number))
                      and math.isfinite(float(r[field]))]
            if values:
                entry[f"{field}_mean"] = float(np.mean(values))
                entry[f"{field}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                entry[f"{field}_median"] = float(np.median(values))
                entry[f"{field}_q25"] = float(np.percentile(values, 25))
                entry[f"{field}_q75"] = float(np.percentile(values, 75))
        conv = [bool(r["converged"]) for r in items if r.get("converged") is not None]
        if conv:
            entry["converged_runs"] = int(sum(conv))
            entry["converged_total"] = len(conv)
        repeat = [float(r["seed_repeatability_ari"]) for r in items if r.get("seed_repeatability_ari") is not None]
        if repeat:
            entry["seed_repeatability_ari"] = float(np.median(repeat))
        out.append(entry)

    by_key = {(r["dataset_id"], r["method"]): r for r in out}
    for entry in out:
        ref = by_key.get((entry["dataset_id"], "KMeans-n_init1"))
        mini = by_key.get((entry["dataset_id"], "MiniBatchKMeans"))
        if ref:
            t, rt = entry.get("total_seconds_median"), ref.get("total_seconds_median")
            sse, rsse = entry.get("sse_median"), ref.get("sse_median")
            ari, rari = entry.get("ari_median"), ref.get("ari_median")
            if t is not None and rt not in (None, 0):
                entry["speedup_vs_kmeans1"] = float(rt / t)
            if sse is not None and rsse not in (None, 0):
                entry["relative_sse_vs_kmeans1"] = float(sse / rsse - 1.0)
            if ari is not None and rari is not None:
                entry["ari_delta_vs_kmeans1"] = float(ari - rari)
        if mini:
            t, mt = entry.get("total_seconds_median"), mini.get("total_seconds_median")
            if t is not None and mt not in (None, 0):
                entry["speedup_vs_minibatch"] = float(mt / t)

    # Pareto frontiers: minimize time / maximize ARI; minimize time / minimize SSE;
    # minimize time / minimize peak RSS. These are descriptive per dataset.
    for dataset_id in sorted({r["dataset_id"] for r in out}):
        subset = [r for r in out if r["dataset_id"] == dataset_id]
        for e in subset:
            t, ari, sse, mem = (e.get("total_seconds_median"), e.get("ari_median"),
                                e.get("sse_median"), e.get("peak_rss_delta_mb_median"))
            dom_ari = dom_sse = dom_mem = False
            for o in subset:
                if o is e:
                    continue
                ot, oa, osse, om = (o.get("total_seconds_median"), o.get("ari_median"),
                                    o.get("sse_median"), o.get("peak_rss_delta_mb_median"))
                if t is not None and ari is not None and ot is not None and oa is not None:
                    dom_ari |= ot <= t and oa >= ari and (ot < t or oa > ari)
                if t is not None and sse is not None and ot is not None and osse is not None:
                    dom_sse |= ot <= t and osse <= sse and (ot < t or osse < sse)
                if t is not None and mem is not None and ot is not None and om is not None:
                    dom_mem |= ot <= t and om <= mem and (ot < t or om < mem)
            e["pareto_time_ari"] = (not dom_ari) if ari is not None else None
            e["pareto_time_sse"] = not dom_sse if sse is not None else None
            e["pareto_time_memory"] = not dom_mem if mem is not None else None
    return out


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values; preserves None entries."""
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    adjusted = [None] * len(p_values)
    ordered = sorted(valid, key=lambda x: x[1])
    running = 0.0
    m = len(ordered)
    for rank, (idx, p) in enumerate(ordered):
        value = min(1.0, (m - rank) * p)
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def paired_statistics(summary_rows):
    """Dataset-level paired comparisons against APMK-Ward-ratio2.

    Each dataset_id contributes one median per method. Algorithm seeds are not
    treated as independent datasets. Tests are exploratory when the number of
    independent dataset configurations is small.
    """
    methods_by_key = {(r["dataset_id"], r["method"]): r for r in summary_rows}
    methods = sorted({r["method"] for r in summary_rows if r["method"] != "APMK-Ward-ratio2"})
    metric_specs = {
        "ari_median": "higher_is_better",
        "sse_median": "lower_is_better",
        "total_seconds_median": "lower_is_better",
        "silhouette_sampled_median": "higher_is_better",
        "peak_rss_mb_median": "lower_is_better",
    }
    result = []
    for metric, direction in metric_specs.items():
        pending = []
        for method in methods:
            deltas = []
            for dataset_id in sorted({r["dataset_id"] for r in summary_rows}):
                a = methods_by_key.get((dataset_id, "APMK-Ward-ratio2"))
                b = methods_by_key.get((dataset_id, method))
                if a and b and a.get(metric) is not None and b.get(metric) is not None:
                    deltas.append(float(b[metric]) - float(a[metric]))
            if not deltas:
                continue
            wins = sum((d > 0 if direction == "higher_is_better" else d < 0) for d in deltas)
            losses = sum((d < 0 if direction == "higher_is_better" else d > 0) for d in deltas)
            ties = len(deltas) - wins - losses
            p = None
            test_name = "not_run"
            if len(deltas) >= 5:
                try:
                    if all(abs(d) < 1e-15 for d in deltas):
                        p = 1.0
                    else:
                        p = float(wilcoxon(deltas, zero_method="wilcox", alternative="two-sided").pvalue)
                    test_name = "Wilcoxon signed-rank, two-sided"
                except Exception:
                    p = None
                    test_name = "Wilcoxon unavailable/degenerate"
            pending.append({
                "metric": metric, "direction": direction, "method": method,
                "paired_datasets": len(deltas), "median_delta_method_minus_apmk_ward2": float(np.median(deltas)),
                "mean_delta_method_minus_apmk_ward2": float(np.mean(deltas)),
                "wins": int(wins), "losses": int(losses), "ties": int(ties),
                "test": test_name, "p_value_two_sided": p,
            })
        adjusted = holm_adjust([x["p_value_two_sided"] for x in pending])
        for row, p_adj in zip(pending, adjusted):
            row["p_value_holm_within_metric"] = p_adj
            result.append(row)

    # Friedman on the fixed core-method set only, complete-case per dataset.
    friedman = {}
    for metric in ("ari_median", "sse_median", "total_seconds_median", "silhouette_sampled_median"):
        common_ids = []
        for dataset_id in sorted({r["dataset_id"] for r in summary_rows}):
            if all((dataset_id, m) in methods_by_key and methods_by_key[(dataset_id, m)].get(metric) is not None
                   for m in CORE_METHODS):
                common_ids.append(dataset_id)
        entry = {"metric": metric, "methods": CORE_METHODS, "complete_datasets": len(common_ids)}
        if len(common_ids) >= 3:
            arrays = [[float(methods_by_key[(ds, method)][metric]) for ds in common_ids]
                      for method in CORE_METHODS]
            try:
                stat = friedmanchisquare(*arrays)
                entry["friedman_statistic"] = float(stat.statistic)
                entry["p_value"] = float(stat.pvalue)
                entry["status"] = "exploratory; dataset-level medians; independent dataset assumptions require scrutiny"
            except Exception as exc:
                entry["status"] = "failed"
                entry["error"] = repr(exc)
        else:
            entry["status"] = "not_run_insufficient_complete_datasets"
        friedman[metric] = entry
    return result, friedman


def write_csv_atomic(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = sorted({k for r in rows for k in r})
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


class CheckpointWriter:
    def __init__(self, out: Path, args):
        out.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.raw_path = out / "apmk_step10_raw.csv"
        self.jsonl_path = out / "apmk_step10_checkpoint.jsonl"
        self.summary_path = out / "apmk_step10_summary.csv"
        self.paired_path = out / "apmk_step10_paired_stats.csv"
        self.friedman_path = out / "apmk_step10_friedman.json"
        self.json_path = out / "apmk_step10_results.json"
        self.rows = []
        self.completed = []
        self.args = args
        self.raw_file = self.raw_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.raw_file, fieldnames=RAW_FIELDS, extrasaction="ignore")
        self.writer.writeheader()
        self.raw_file.flush()
        self.jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        self.write_json("running")

    def emit(self, row):
        self.rows.append(row)
        self.writer.writerow(row)
        self.raw_file.flush()
        self.jsonl_file.write(json.dumps(row, allow_nan=True) + "\n")
        self.jsonl_file.flush()

    def rewrite_raw(self):
        self.raw_file.flush()
        self.raw_file.close()
        self.jsonl_file.flush()
        self.jsonl_file.close()
        tmp = self.raw_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)
        tmp.replace(self.raw_path)
        tmpj = self.jsonl_path.with_suffix(".jsonl.tmp")
        with tmpj.open("w", encoding="utf-8") as f:
            for row in self.rows:
                f.write(json.dumps(row, allow_nan=True) + "\n")
        tmpj.replace(self.jsonl_path)
        self.raw_file = self.raw_path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.raw_file, fieldnames=RAW_FIELDS, extrasaction="ignore")
        self.jsonl_file = self.jsonl_path.open("a", encoding="utf-8")

    def dataset_complete(self, dataset_id):
        if dataset_id not in self.completed:
            self.completed.append(dataset_id)
        self.rewrite_raw()
        summary = summarize(self.rows)
        write_csv_atomic(self.summary_path, summary)
        self.write_json("running", summary=summary)

    def write_json(self, state, summary=None):
        payload = {
            "state": state,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": __import__("scipy").__version__,
            "threads": self.args.threads,
            "timing_policy": (
                "APMK-Ward = MiniBatchKMeans builder + weighted Ward + original-point label mapping. "
                "APMK-Lloyd = same builder + Ward + sklearn Lloyd from Ward centers. "
                "BIRCH pipelines include CF-tree build, global CF stage and original-point prediction/refinement. "
                "Metric computations are outside timed regions."
            ),
            "birch_policy": {
                "threshold_rule": "threshold = multiplier * sqrt(n_features); multiplier grid fixed before labels are inspected.",
                "native": "scikit-learn Birch global phase reproduced by unweighted Ward AgglomerativeClustering over CF centroids and Birch.predict mapping.",
                "weighted_ward": "Ward ΔSSE uses CF n_samples_, centroid_ and squared_sum_ (exact CF internal SSE).",
                "point_mapping": "Original points are mapped to nearest leaf CF centroid via Birch.predict, then to final global cluster.",
                "cf_count_diagnostic": "Total-variation distance between insertion-time CF population counts and Birch.predict nearest-CF counts; not a pointwise reassignment rate.",
                "cf_validation": "CF counts, linear sums, squared sums and centroid order are checked against X and public subcluster_centers_.",
                "deterministic": "BIRCH is run once per dataset-threshold; no pseudo seed repeats.",
            },
            "metric_policy": {
                "external": "ARI, AMI, homogeneity, completeness and V-measure; labels used only for evaluation (and K on labelled real data).",
                "internal": "SSE from original-point labels; Silhouette on one shared fixed uniform sample; Calinski-Harabasz and Davies-Bouldin on all points.",
                "memory": "Peak RSS sampled approximately by psutil; brief peaks may be missed and sampler slightly perturbs timing.",
                "pareto": "Separate descriptive frontiers for time/ARI, time/SSE and time/peak RSS.",
            },
            "comparison_policy": (
                "APMK-Ward is a constrained hierarchy over indivisible MiniBatchKMeans microclusters. "
                "APMK-Lloyd adds unrestricted Lloyd. BIRCH-native and BIRCH-CF-WeightedWard are distinct global CF methods. "
                "Weighted CF-Ward is a comparator, not claimed as a new contribution."
            ),
            "sizes": self.args.sizes,
            "k_values": self.args.k_values,
            "scenarios": self.args.scenarios,
            "data_seeds": self.args.data_seeds,
            "run_seeds": self.args.run_seeds,
            "micro_ratios": self.args.micro_ratios,
            "birch_threshold_multipliers": self.args.birch_threshold_multipliers,
            "birch_branching_factor": self.args.birch_branching_factor,
            "birch_max_cf": self.args.birch_max_cf,
            "real_datasets": self.args.real_datasets,
            "completed_datasets": self.completed,
            "records_written": len(self.rows),
            "results": summary if summary is not None else summarize(self.rows),
            "limitations": [
                "BIRCH CF extraction uses implementation-level leaf CF attributes; strict additive invariants are checked.",
                "BIRCH global CF methods are not interchangeable: sklearn-native unweighted CF-centroid Ward and weighted CF-Ward are both reported.",
                "Weighted CF-Ward is a BIRCH CF comparator based on standard Ward sufficient statistics, not a claim of algorithmic novelty.",
                "Threshold multipliers form an unsupervised grid; no threshold is selected using labels.",
                "The CF cap skips expensive global CF stages but retains explicit skipped rows and CF counts.",
                "Real sklearn labels are used only to set K and calculate external metrics; classes are not guaranteed natural clusters.",
                "The synthetic dataset grid remains controlled evidence, not a replacement for broad independent real-data evaluation.",
                "Repeated algorithm seeds are aggregated within each dataset; they are not independent datasets for statistical tests.",
                "Wilcoxon/Friedman outputs are exploratory and need more independent datasets for publication-grade inference.",
                "Peak RSS is sampled and can miss very brief allocation peaks.",
            ],
        }
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")
        tmp.replace(self.json_path)

    def finish(self):
        self.rewrite_raw()
        summary = summarize(self.rows)
        paired, friedman = paired_statistics(summary)
        write_csv_atomic(self.summary_path, summary)
        write_csv_atomic(self.paired_path, paired)
        self.friedman_path.write_text(json.dumps(friedman, indent=2), encoding="utf-8")
        self.write_json("completed", summary=summary)
        self.raw_file.close()
        self.jsonl_file.close()

    def close_preserving(self):
        for f in (self.raw_file, self.jsonl_file):
            try:
                if f and not f.closed:
                    f.flush()
                    f.close()
            except Exception:
                pass


def audit_previous_step9(path: Path, out_dir: Path):
    """Read the supplied Step 9 raw and write a transparent audit JSON."""
    if not path.exists():
        return None
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    statuses = defaultdict(int)
    methods = defaultdict(lambda: defaultdict(int))
    dataset_ids = set()
    valid = [r for r in rows if r.get("status") == "ok"]
    for r in rows:
        statuses[r.get("status") or "<empty>"] += 1
        methods[r.get("method") or "<empty>"][r.get("status") or "<empty>"] += 1
        if r.get("dataset_id"):
            dataset_ids.add(r["dataset_id"])
    birch = [r for r in rows if (r.get("method") or "").startswith("BIRCH")]
    birch_valid = [r for r in birch if r.get("status") == "ok"]
    by_group = defaultdict(list)
    for r in valid:
        try:
            if r.get("ari") not in (None, ""):
                by_group[(r.get("scenario"), r.get("k_true"), r.get("method"))].append(float(r["ari"]))
        except (TypeError, ValueError):
            pass
    ari_means = []
    for (scenario, k, method), values in sorted(by_group.items()):
        ari_means.append({"scenario": scenario, "k_true": k, "method": method,
                          "runs": len(values), "ari_mean": float(np.mean(values)),
                          "ari_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0})
    report = {
        "source_file": str(path),
        "records": len(rows),
        "datasets": len(dataset_ids),
        "valid_records": len(valid),
        "status_counts": dict(statuses),
        "method_status_counts": {m: dict(v) for m, v in methods.items()},
        "birch_records": len(birch),
        "birch_valid_records": len(birch_valid),
        "birch_status_counts": dict(defaultdict(int, {k: sum(1 for r in birch if r.get("status") == k) for k in sorted({r.get("status") for r in birch})})),
        "ari_means_by_scenario_k_method": ari_means,
        "interpretation": [
            "The raw file contains dataset-level repeated algorithm runs; run seeds are nested within data seeds.",
            "All BIRCH records in the supplied Step 9 raw are skipped at the CF safety cap; no valid BIRCH quality comparison exists there.",
            "Step 10 will vary BIRCH's radius threshold without inspecting labels and validate extracted CF sufficient statistics.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "apmk_step10_step9_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "APMK STEP 9 RAW AUDIT",
        f"Source: {path}",
        f"Records: {len(rows)} | datasets: {len(dataset_ids)} | valid: {len(valid)}",
        f"Statuses: {dict(statuses)}",
        f"BIRCH records: {len(birch)} | valid: {len(birch_valid)} | status: {report['birch_status_counts']}",
        "",
        "BIRCH conclusion: Step 9 contains no valid BIRCH outcomes; do not compare APMK against BIRCH from Step 9.",
        "Step 10 uses an unsupervised dimension-scaled threshold grid and checks CF additive identities.",
    ]
    (out_dir / "APMK_STEP9_RAW_AUDIT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description="APMK Step 10: CF-faithful BIRCH comparison")
    p.add_argument("--sizes", type=int, nargs="+", default=[20_000])
    p.add_argument("--k-values", type=int, nargs="+", default=[8, 32])
    p.add_argument("--n-features", type=int, default=8)
    p.add_argument("--data-seeds", type=int, nargs="+", default=[42, 123])
    p.add_argument("--run-seeds", type=int, nargs="+", default=list(range(42, 52)))
    p.add_argument("--scenarios", nargs="+", choices=["separated", "overlapping"], default=["separated", "overlapping"])
    p.add_argument("--micro-ratios", type=float, nargs="+", default=[2.0, 5.0])
    p.add_argument("--apmk-builder-iter", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--birch-threshold-multipliers", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    p.add_argument("--birch-branching-factor", type=int, default=50)
    p.add_argument("--birch-max-cf", type=int, default=800)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--silhouette-sample-size", type=int, default=2000)
    p.add_argument("--silhouette-seed", type=int, default=2026)
    p.add_argument("--rss-sample-interval-ms", type=float, default=5.0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--real-datasets", nargs="*", choices=["iris", "wine", "breast_cancer", "digits"], default=[])
    p.add_argument("--previous-raw", type=str, default=None,
                   help="Optional Step 9 raw CSV to audit; e.g. apmk_step9_pilot/apmk_step9_raw.csv")
    p.add_argument("--output-dir", type=str, default="apmk_step10_results")
    args = p.parse_args()

    if any(n < 100 for n in args.sizes):
        raise ValueError("Each synthetic N must be >=100")
    if any(k < 2 for k in args.k_values):
        raise ValueError("K values must be >=2")
    if any(r <= 1 for r in args.micro_ratios):
        raise ValueError("Every APMK micro ratio must be >1")
    if any(t <= 0 for t in args.birch_threshold_multipliers):
        raise ValueError("BIRCH threshold multipliers must be positive")
    if args.birch_max_cf < 2 or args.birch_branching_factor < 2:
        raise ValueError("BIRCH CF cap and branching factor must be >=2")
    if args.apmk_builder_iter < 1:
        raise ValueError("APMK builder iterations must be >=1")
    if not args.run_seeds:
        raise ValueError("At least one algorithm seed is required")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.previous_raw:
        audit_previous_step9(Path(args.previous_raw), out)

    checkpoint = CheckpointWriter(out, args)
    datasets = []
    try:
        for scenario in args.scenarios:
            scale, spread = (4.5, 1.0) if scenario == "separated" else (1.2, 1.7)
            for n in args.sizes:
                for k in args.k_values:
                    for data_seed in args.data_seeds:
                        X, y, meta = make_scenario_data(n, args.n_features, k, data_seed, scale, spread)
                        dataset_id = f"{scenario}_n{n}_k{k}_d{args.n_features}_data{data_seed}"
                        datasets.append((dataset_id, "synthetic_gaussian", scenario, X, y, k, data_seed, meta))
        for name in args.real_datasets:
            X, y, meta = load_real_data(name)
            k = int(len(np.unique(y)))
            datasets.append((f"real_{name}", f"sklearn_{name}", "real", X, y, k, None, meta))

        with threadpool_limits(limits=args.threads):
            for dataset_id, source, scenario, X, y, k, data_seed, meta in datasets:
                X = np.ascontiguousarray(X, dtype=np.float64)
                run_apmk_and_baselines(args, X, y, dataset_id, source, scenario, k,
                                       data_seed, meta, checkpoint)
                for multiplier in args.birch_threshold_multipliers:
                    run_birch_threshold(args, X, y, dataset_id, source, scenario, k,
                                        data_seed, meta, multiplier, checkpoint)
                checkpoint.dataset_complete(dataset_id)
                print(f"Completed {dataset_id}; records={len(checkpoint.rows)}; RSS={rss_mb()}", flush=True)
                del X, y
                gc.collect()
        checkpoint.finish()
    except BaseException:
        checkpoint.close_preserving()
        raise

    print("\n=== APMK STEP 10 SUMMARY ===", flush=True)
    print(f"Raw:      {checkpoint.raw_path}")
    print(f"Summary:  {checkpoint.summary_path}")
    print(f"Paired:   {checkpoint.paired_path}")
    print(f"Friedman: {checkpoint.friedman_path}")
    print(f"JSON:     {checkpoint.json_path}")
    print("\ndataset_id | method | time(s) | ARI | silhouette | SSE | CFs | Pareto(ARI,time)", flush=True)
    for row in summarize(checkpoint.rows):
        print(
            f"{row['dataset_id']} | {row['method']} | "
            f"{row.get('total_seconds_median', float('nan')):.4f} | "
            f"{row.get('ari_median', float('nan')):.4f} | "
            f"{row.get('silhouette_sampled_median', float('nan')):.4f} | "
            f"{row.get('sse_median', float('nan')):.2f} | "
            f"{row.get('cf_subclusters', '')} | {row.get('pareto_time_ari', '')}", flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
