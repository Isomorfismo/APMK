#!/usr/bin/env python3
"""APMK final experimental benchmark driver.

The driver owns dataset generation/loading, non-APMK baselines, timing,
metrics, raw outputs, and statistical analysis. The APMK implementation is
connected through a deliberately small adapter interface documented in
apmk_final_adapter_template.py.

Run `python apmk_final_benchmark.py --help` for options.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata as im
import json
import math
import os
import platform
import random
import sys
import subprocess
import importlib.util
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import psutil
import scipy
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans, MiniBatchKMeans
from sklearn.datasets import (
    fetch_covtype,
    fetch_openml,
    load_digits,
    load_wine,
    make_circles,
    make_moons,
)
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    homogeneity_completeness_v_measure,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROTOCOL_VERSION = "1.0"
DRIVER_VERSION = "1.0.4"
DEFAULT_THRESHOLDS = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
DEFAULT_RUN_SEEDS = [42, 43, 44, 45, 46]
RAW_FIELDS = [
    "dataset_id", "block", "scenario", "n_samples", "n_features", "n_clusters",
    "data_seed", "run_seed", "run_seed_role", "method", "method_role", "status", "message", "gamma_actual",
    "fit_pipeline_seconds", "stage_fit_seconds", "birch_selection_seconds",
    "n_iterations", "distance_evaluations", "certified_fraction", "fallback_fraction",
    "n_predicted_cf", "n_stored_cf", "birch_threshold_multiplier", "birch_threshold",
    "ari", "ami", "homogeneity", "completeness", "v_measure", "sse",
    "silhouette_sampled", "calinski_harabasz", "davies_bouldin", "n_labels",
    "cluster_size_min", "cluster_size_median", "cluster_size_max", "cluster_size_cv",
    "throughput_points_per_second", "rss_before_mb", "rss_peak_mb",
    "rss_peak_delta_mb", "rss_measurement", "dataset_fingerprint", "partition_fingerprint",
    "adaptive_vs_lloyd_partition_ari", "adaptive_vs_lloyd_same_partition",
    "adaptive_vs_matched_lloyd_partition_ari", "adaptive_vs_matched_lloyd_same_partition",
    "apmk_builder_seconds", "apmk_ward_seconds", "apmk_mapping_seconds",
    "apmk_refinement_seconds", "apmk_requested_microclusters", "apmk_microclusters",
    "apmk_point_distance_evaluations", "apmk_microcluster_distance_evaluations",
    "apmk_ambiguous_microclusters", "apmk_ambiguous_points",
    "certified_microcluster_fraction", "lloyd_equivalent_distance_evaluations",
    "matched_lloyd_max_center_shift", "matched_lloyd_converged",
    "n_birch_threshold_candidates", "n_birch_feasible_threshold_candidates",
    "birch_selected_threshold_index",
]


@dataclass
class Dataset:
    dataset_id: str
    block: str
    scenario: str
    X: np.ndarray
    y: np.ndarray | None
    n_clusters: int
    data_seed: int | None
    gamma_actual: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])


def _fingerprint(X: np.ndarray) -> str:
    arr = np.ascontiguousarray(X)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _balanced_sizes(n: int, k: int) -> np.ndarray:
    q, r = divmod(n, k)
    sizes = np.full(k, q, dtype=np.int64)
    sizes[:r] += 1
    return sizes


def _random_orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.normal(size=(d, d))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs


def make_gaussian_dataset(
    n: int, d: int, k: int, seed: int, scenario: str,
) -> Dataset:
    """Generate balanced Gaussian clusters with a controlled minimum gamma.

    gamma = min pairwise center distance / (2 * sigma_max). For spherical
    mixtures sigma_max=1. For anisotropic mixtures every covariance has
    eigenvalues in [0.1, 1.0], hence sigma_max=1 as well.
    """
    if scenario not in {"spherical_separated", "spherical_overlapping", "anisotropic_separated"}:
        raise ValueError(f"Unsupported Gaussian scenario: {scenario}")
    if n < k or d < 1 or k < 2:
        raise ValueError("Require n >= k >= 2 and d >= 1")
    rng = np.random.default_rng(seed)
    target_gamma = 1.5 if scenario == "spherical_overlapping" else 4.0
    centers = rng.normal(size=(k, d))
    if k > 1:
        distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        distances[np.diag_indices_from(distances)] = np.inf
        min_dist = float(np.min(distances))
    else:
        min_dist = 1.0
    if not np.isfinite(min_dist) or min_dist <= np.finfo(float).eps:
        raise RuntimeError("Degenerate random Gaussian centers")
    centers *= (2.0 * target_gamma) / min_dist

    covariances: list[np.ndarray] = []
    if scenario == "anisotropic_separated":
        eigenvalues = np.geomspace(1.0, 0.1, d)
        for _ in range(k):
            q = _random_orthogonal(rng, d)
            covariances.append(q @ np.diag(eigenvalues) @ q.T)
    else:
        covariances = [np.eye(d, dtype=np.float64) for _ in range(k)]

    sizes = _balanced_sizes(n, k)
    x_parts, y_parts = [], []
    for cluster_id, size in enumerate(sizes):
        x_parts.append(rng.multivariate_normal(centers[cluster_id], covariances[cluster_id], size=int(size)))
        y_parts.append(np.full(int(size), cluster_id, dtype=np.int32))
    X = np.vstack(x_parts).astype(np.float64, copy=False)
    y = np.concatenate(y_parts)
    perm = rng.permutation(n)
    X, y = X[perm], y[perm]
    pairwise = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    pairwise[np.diag_indices_from(pairwise)] = np.inf
    sigma_max = 1.0
    gamma_actual = float(np.min(pairwise) / (2.0 * sigma_max))
    dataset_id = f"{scenario}_n{n}_d{d}_k{k}_seed{seed}"
    return Dataset(
        dataset_id=dataset_id, block="synthetic_main" if d == 2 else "synthetic_10d",
        scenario=scenario, X=X, y=y, n_clusters=k, data_seed=seed,
        gamma_actual=gamma_actual,
        metadata={
            "generator": "controlled_gaussian_mixture_v1", "target_gamma": target_gamma,
            "gamma_actual": gamma_actual, "centers": centers.tolist(),
            "covariances": [c.tolist() for c in covariances],
            "cluster_sizes": sizes.tolist(), "shuffle_seed": seed,
            "sigma_max": sigma_max,
        },
    )


def make_control_dataset(kind: str, n: int, seed: int) -> Dataset:
    if kind not in {"moons", "circles"}:
        raise ValueError(kind)
    if kind == "moons":
        X, y = make_moons(n_samples=n, noise=0.05, random_state=seed)
    else:
        X, y = make_circles(n_samples=n, noise=0.05, factor=0.5, random_state=seed)
    X = StandardScaler().fit_transform(X).astype(np.float64)
    return Dataset(
        dataset_id=f"{kind}_n{n}_d2_k2_seed{seed}", block="controls",
        scenario=kind, X=X, y=np.asarray(y), n_clusters=2, data_seed=seed,
        metadata={"generator": "sklearn.make_moons" if kind == "moons" else "sklearn.make_circles", "noise": 0.05},
    )


def _encode_labels(y: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(y), return_inverse=True)[1].astype(np.int32)


def standardize_with_metadata(X: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    scaler = StandardScaler()
    transformed = scaler.fit_transform(X).astype(np.float64)
    return transformed, {
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "scaler_var": scaler.var_.tolist(),
    }


def partition_fingerprint(labels: np.ndarray) -> str:
    """Hash a partition invariant to arbitrary integer cluster-label names."""
    labels = np.asarray(labels)
    remap: dict[Any, int] = {}
    canonical = np.empty(labels.shape[0], dtype=np.int32)
    next_label = 0
    for i, value in enumerate(labels.tolist()):
        if value not in remap:
            remap[value] = next_label
            next_label += 1
        canonical[i] = remap[value]
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def load_real_datasets(cache_dir: Path, include_full_covertype: bool = False) -> list[Dataset]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[Dataset] = []

    wine = load_wine()
    X, scaler_meta = standardize_with_metadata(wine.data)
    y = _encode_labels(wine.target)
    out.append(Dataset("real_wine", "real", "wine", X, y, len(np.unique(y)), None,
                       metadata={"source": "sklearn.load_wine", "preprocessing": "StandardScaler", **scaler_meta}))

    digits = load_digits()
    X, scaler_meta = standardize_with_metadata(digits.data)
    y = _encode_labels(digits.target)
    out.append(Dataset("real_digits", "real", "digits", X, y, len(np.unique(y)), None,
                       metadata={"source": "sklearn.load_digits", "preprocessing": "StandardScaler", **scaler_meta}))

    # OpenML names are stable dataset aliases; cache is persisted by sklearn.
    for alias, openml_name, n_expected, d_expected in [
        ("pendigits", "pendigits", 10, 16),
        ("letter", "letter", 26, 16),
    ]:
        bunch = fetch_openml(name=openml_name, version=1, as_frame=False, parser="liac-arff", data_home=str(cache_dir))
        Xr = np.asarray(bunch.data, dtype=np.float64)
        yr = _encode_labels(np.asarray(bunch.target))
        if Xr.shape[1] != d_expected:
            raise RuntimeError(f"{alias}: expected {d_expected} features, received {Xr.shape[1]}")
        if len(np.unique(yr)) != n_expected:
            raise RuntimeError(f"{alias}: expected {n_expected} classes, received {len(np.unique(yr))}")
        Xr, scaler_meta = standardize_with_metadata(Xr)
        out.append(Dataset(f"real_{alias}", "real", alias, Xr, yr, n_expected, None,
                           metadata={"source": f"OpenML:{openml_name}:version1", "preprocessing": "StandardScaler", **scaler_meta}))

    cov = fetch_covtype(data_home=str(cache_dir), download_if_missing=True, as_frame=False)
    Xc = np.array(cov.data, dtype=np.float64, copy=True)
    yc = _encode_labels(np.asarray(cov.target))
    # sklearn fetch_covtype: first ten continuous variables, remaining 44 are binary indicators.
    scaler = StandardScaler()
    Xc[:, :10] = scaler.fit_transform(Xc[:, :10])
    cov_scaler_meta = {
        "numeric_scaler_mean_first10": scaler.mean_.tolist(),
        "numeric_scaler_scale_first10": scaler.scale_.tolist(),
        "numeric_scaler_var_first10": scaler.var_.tolist(),
    }
    rng = np.random.default_rng(20261115)
    idx = np.sort(rng.choice(Xc.shape[0], size=100_000, replace=False))
    Xs, ys = Xc[idx].copy(), yc[idx].copy()
    out.append(Dataset("real_covertype_100k", "real", "covertype_100k", Xs, ys, len(np.unique(yc)), None,
                       metadata={"source": "sklearn.fetch_covtype", "preprocessing": "StandardScaler first 10 numeric features; retain 44 binary features", "row_sample_seed": 20261115, "sample_size": 100_000, **cov_scaler_meta}))
    if include_full_covertype:
        out.append(Dataset("real_covertype_full", "real_scale", "covertype_full", Xc, yc, len(np.unique(yc)), None,
                           metadata={"source": "sklearn.fetch_covtype", "preprocessing": "StandardScaler first 10 numeric features; retain 44 binary features", **cov_scaler_meta}))
    return out


def build_synthetic_datasets(args: argparse.Namespace) -> list[Dataset]:
    datasets: list[Dataset] = []
    if "main" in args.blocks:
        for scenario in ["spherical_separated", "spherical_overlapping", "anisotropic_separated"]:
            for k in [8, 32]:
                for seed in args.main_data_seeds:
                    datasets.append(make_gaussian_dataset(args.synthetic_n, 2, k, seed, scenario))
    if "dimensionality" in args.blocks:
        for scenario in ["spherical_separated", "spherical_overlapping"]:
            for k in [8, 32]:
                for seed in args.dim_data_seeds:
                    datasets.append(make_gaussian_dataset(args.synthetic_n, 10, k, seed, scenario))
    if "controls" in args.blocks:
        for kind in ["moons", "circles"]:
            for seed in args.control_data_seeds:
                datasets.append(make_control_dataset(kind, args.synthetic_n, seed))
    if "scale" in args.blocks:
        for seed in args.scale_data_seeds:
            ds = make_gaussian_dataset(args.scale_n, 2, 32, seed, "spherical_separated")
            ds.block = "scale"
            ds.metadata["evaluation_block"] = "scale"
            datasets.append(ds)
    return datasets


class PeakRSSMonitor:
    """Best-effort per-run RSS peak monitor; does not use cumulative ru_maxrss."""
    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.baseline = 0
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1.0)
        try:
            self.peak = max(self.peak, self.process.memory_info().rss)
        except psutil.Error:
            pass

    @property
    def before_mb(self) -> float:
        return self.baseline / (1024 ** 2)

    @property
    def peak_mb(self) -> float:
        return self.peak / (1024 ** 2)

    @property
    def delta_mb(self) -> float:
        return max(0.0, self.peak - self.baseline) / (1024 ** 2)


def cluster_statistics(labels: np.ndarray) -> tuple[int, int, float, int, float]:
    _, counts = np.unique(labels, return_counts=True)
    cv = float(np.std(counts) / np.mean(counts)) if np.mean(counts) else float("nan")
    return int(len(counts)), int(np.min(counts)), float(np.median(counts)), int(np.max(counts)), cv


def calc_metrics(X: np.ndarray, y_true: np.ndarray | None, labels: np.ndarray,
                 silhouette_idx: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if labels.ndim != 1 or labels.shape[0] != X.shape[0]:
        raise ValueError("Estimator returned labels with an invalid shape")
    if not np.all(np.isfinite(labels)):
        raise ValueError("Estimator returned non-finite labels")
    n_labels, size_min, size_med, size_max, size_cv = cluster_statistics(labels)
    result: dict[str, Any] = {
        "n_labels": n_labels, "cluster_size_min": size_min,
        "cluster_size_median": size_med, "cluster_size_max": size_max,
        "cluster_size_cv": size_cv,
    }
    if n_labels < 2 or n_labels >= X.shape[0]:
        result.update({k: float("nan") for k in ["silhouette_sampled", "calinski_harabasz", "davies_bouldin"]})
    else:
        sx, sl = X[silhouette_idx], labels[silhouette_idx]
        if len(np.unique(sl)) < 2 or len(np.unique(sl)) >= len(sl):
            result["silhouette_sampled"] = float("nan")
        else:
            result["silhouette_sampled"] = float(silhouette_score(sx, sl, metric="euclidean"))
        result["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        result["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    # SSE from assigned point labels and their own centroids.
    sse = 0.0
    for lab in unique:
        cluster = X[labels == lab]
        center = cluster.mean(axis=0)
        sse += float(np.sum((cluster - center) ** 2))
    result["sse"] = sse
    if y_true is not None:
        hom, comp, vm = homogeneity_completeness_v_measure(y_true, labels)
        result.update({
            "ari": float(adjusted_rand_score(y_true, labels)),
            "ami": float(adjusted_mutual_info_score(y_true, labels)),
            "homogeneity": float(hom), "completeness": float(comp), "v_measure": float(vm),
        })
    else:
        result.update({k: float("nan") for k in ["ari", "ami", "homogeneity", "completeness", "v_measure"]})
    return result


def make_silhouette_indices(dataset_id: str, n: int, sample_size: int = 2000) -> np.ndarray:
    digest = hashlib.sha256(dataset_id.encode()).digest()
    seed = int.from_bytes(digest[:4], "little")
    rng = np.random.default_rng(seed)
    if n <= sample_size:
        return np.arange(n, dtype=np.int64)
    return np.sort(rng.choice(n, size=sample_size, replace=False))


def weighted_ward_from_cf(weights: np.ndarray, centers: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact weighted Ward reduction; returns leaf->cluster and K centroids.

    Uses the increase in within-cluster SSE as Ward merge cost. The heap is
    lazily invalidated and deterministic on equal costs.
    """
    weights = np.asarray(weights, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    m = len(weights)
    if centers.ndim != 2 or weights.shape != (m,) or not (1 <= k <= m):
        raise ValueError("Invalid weighted-Ward inputs")
    if np.any(weights <= 0) or not np.all(np.isfinite(weights)) or not np.all(np.isfinite(centers)):
        raise ValueError("Invalid CF weights or centers")
    if m == k:
        return np.arange(m, dtype=np.int32), centers.copy()

    import heapq
    active: dict[int, tuple[float, np.ndarray, list[int]]] = {
        i: (float(weights[i]), centers[i].copy(), [i]) for i in range(m)
    }
    heap: list[tuple[float, int, int]] = []
    for i in range(m):
        for j in range(i + 1, m):
            cost = weights[i] * weights[j] / (weights[i] + weights[j]) * float(np.sum((centers[i] - centers[j]) ** 2))
            heapq.heappush(heap, (cost, i, j))
    next_id = m
    while len(active) > k:
        while heap:
            cost, a, b = heapq.heappop(heap)
            if a in active and b in active:
                break
        else:
            raise RuntimeError("Ward heap exhausted before reaching K clusters")
        wa, ca, ma = active.pop(a)
        wb, cb, mb = active.pop(b)
        w = wa + wb
        c = (wa * ca + wb * cb) / w
        members = ma + mb
        active[next_id] = (w, c, members)
        for other, (wo, co, _) in active.items():
            if other == next_id:
                continue
            new_cost = w * wo / (w + wo) * float(np.sum((c - co) ** 2))
            lo, hi = sorted((next_id, other))
            heapq.heappush(heap, (new_cost, lo, hi))
        next_id += 1
    roots = sorted(active.items(), key=lambda item: item[0])
    leaf_to_cluster = np.empty(m, dtype=np.int32)
    out_centers = np.empty((k, centers.shape[1]), dtype=np.float64)
    for cluster_id, (_, (weight, center, members)) in enumerate(roots):
        out_centers[cluster_id] = center
        leaf_to_cluster[np.asarray(members, dtype=np.int64)] = cluster_id
    return leaf_to_cluster, out_centers


def reconstruct_predict_cf_stats(X: np.ndarray, cf_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Reconstruct exact CF sufficient statistics from Birch.predict labels."""
    cf_ids = np.asarray(cf_ids)
    if cf_ids.shape != (X.shape[0],):
        raise ValueError("Birch.predict returned an invalid label shape")
    unique, inverse = np.unique(cf_ids, return_inverse=True)
    m, d = len(unique), X.shape[1]
    weights = np.bincount(inverse, minlength=m).astype(np.float64)
    linear = np.zeros((m, d), dtype=np.float64)
    for j in range(d):
        linear[:, j] = np.bincount(inverse, weights=X[:, j], minlength=m)
    squared = np.bincount(inverse, weights=np.einsum("ij,ij->i", X, X), minlength=m).astype(np.float64)
    centers = linear / weights[:, None]
    cent_sq = np.einsum("ij,ij->i", linear, linear) / weights
    raw_sse = squared - cent_sq
    tol = 1e-10 * np.maximum(1.0, np.maximum(np.abs(squared), np.abs(cent_sq)))
    if np.any(raw_sse < -tol):
        raise RuntimeError("Reconstructed BIRCH CF has significantly negative SSE")
    sses = np.maximum(raw_sse, 0.0)
    return {
        "unique_ids": unique, "inverse": inverse, "weights": weights,
        "linear_sums": linear, "squared_sums": squared,
        "centers": centers, "sses": sses, "radii": np.sqrt(sses),
    }


def select_birch_model(X: np.ndarray, k: int, threshold_multipliers: list[float], max_cf: int):
    """Evaluate the complete fixed threshold grid and select its first feasible item.

    Every candidate is fitted and predicted so the complete sensitivity table
    required by protocol v1.0 is retained. Selection remains label-free and
    deterministic: the first candidate in the pre-specified ascending grid
    satisfying K <= n_predicted_cf, K <= n_stored_cf and
    n_stored_cf <= max_cf is selected. The full-grid evaluation time is charged
    to BIRCH threshold selection and therefore to end-to-end pipeline time.

    The selected model/prediction are retained; all non-selected candidate
    models are released after their diagnostics have been recorded.
    """
    if not threshold_multipliers:
        raise ValueError("At least one BIRCH threshold multiplier is required")
    if any(float(b) <= float(a) for a, b in zip(threshold_multipliers, threshold_multipliers[1:])):
        raise ValueError("BIRCH threshold multipliers must be strictly increasing and unique")

    attempts: list[dict[str, Any]] = []
    elapsed = 0.0
    selected_model = None
    selected_pred = None
    selected_multiplier = None
    selected_threshold = None
    selected_index = None
    feasible_count = 0

    for candidate_index, mult in enumerate(threshold_multipliers):
        threshold = float(mult * math.sqrt(X.shape[1]))
        start = time.perf_counter()
        model = Birch(threshold=threshold, n_clusters=None)
        model.fit(X)
        pred = model.predict(X)
        stage_seconds = time.perf_counter() - start
        elapsed += stage_seconds
        n_predicted_cf = int(np.unique(pred).size)
        n_stored_cf = int(len(model.subcluster_centers_))
        feasible = bool(k <= n_predicted_cf and k <= n_stored_cf and n_stored_cf <= max_cf)
        if feasible:
            feasible_count += 1
            if selected_model is None:
                selected_model = model
                selected_pred = np.asarray(pred, dtype=np.int64).copy()
                selected_multiplier = float(mult)
                selected_threshold = threshold
                selected_index = candidate_index
                selected = True
                status = "selected"
            else:
                selected = False
                status = "feasible_not_selected"
        else:
            selected = False
            if n_stored_cf > max_cf:
                status = "above_stored_cf_cap"
            elif n_predicted_cf < k:
                status = "below_k_predicted_cf"
            elif n_stored_cf < k:
                status = "below_k_stored_cf"
            else:
                status = "infeasible"

        attempts.append({
            "candidate_index": int(candidate_index),
            "threshold_multiplier": float(mult), "threshold": threshold,
            "n_predicted_cf": n_predicted_cf, "n_stored_cf": n_stored_cf,
            "fit_predict_seconds": float(stage_seconds),
            "selected": bool(selected), "feasible": bool(feasible), "status": status,
        })
        if model is not selected_model:
            del model
        del pred

    # `selected_model` is None only when no candidate satisfied both CF rules.
    return (selected_model, selected_pred, selected_multiplier, selected_threshold,
            float(elapsed), attempts, int(feasible_count), selected_index)


def run_birch_variant(X: np.ndarray, k: int, variant: str, multipliers: list[float], max_cf: int):
    (model, cf_ids, mult, threshold, selection_seconds, attempts,
     feasible_count, selected_index) = select_birch_model(X, k, multipliers, max_cf)
    common_selection = {
        "birch_selection_seconds": float(selection_seconds),
        "threshold_attempts": attempts,
        "n_birch_threshold_candidates": int(len(attempts)),
        "n_birch_feasible_threshold_candidates": int(feasible_count),
        "birch_selected_threshold_index": selected_index,
    }
    if model is None:
        return None, {
            "status": "infeasible_cf_cap", "message": "No threshold produced K <= n_predicted_cf and n_stored_cf <= birch_max_cf",
            "n_predicted_cf": attempts[-1]["n_predicted_cf"] if attempts else np.nan,
            "n_stored_cf": attempts[-1]["n_stored_cf"] if attempts else np.nan,
            **common_selection,
        }
    unique_ids = np.unique(cf_ids)
    cf_centers_all = np.asarray(model.subcluster_centers_, dtype=np.float64)
    n_stored_cf = int(len(cf_centers_all))
    # `Birch.predict` IDs index subcluster_centers_ in sklearn's public implementation.
    if int(np.max(unique_ids)) >= len(cf_centers_all):
        raise RuntimeError("Birch.predict returned an ID outside subcluster_centers_")
    stage_start = time.perf_counter()
    if variant == "BIRCH-native":
        if len(cf_centers_all) < k:
            raise RuntimeError("Selected BIRCH model has fewer stored subclusters than K")
        # Match sklearn Birch(n_clusters=K): global Ward is fitted to every
        # stored subcluster center; Birch.predict IDs then map original points.
        cf_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(cf_centers_all)
        labels = cf_labels[cf_ids]
        stage_seconds = time.perf_counter() - stage_start
        details = {"n_predicted_cf": len(unique_ids), "n_stored_cf": n_stored_cf,
                   "birch_threshold_multiplier": mult,
                   "birch_threshold": threshold,
                   "stage_fit_seconds": stage_seconds, **common_selection}
        return labels, details

    stats = reconstruct_predict_cf_stats(X, cf_ids)
    leaf_labels, ward_centers = weighted_ward_from_cf(stats["weights"], stats["centers"], k)
    # stats inverse follows sorted unique_ids order, identical to np.unique(cf_ids).
    if variant == "BIRCH-PredictCF-Ward":
        labels = leaf_labels[stats["inverse"]]
    elif variant == "BIRCH-PredictCF-Ward-Lloyd":
        estimator = KMeans(n_clusters=k, init=ward_centers, n_init=1, max_iter=300,
                           tol=1e-4, algorithm="lloyd", random_state=0)
        labels = estimator.fit_predict(X)
    else:
        raise ValueError(f"Unknown BIRCH variant {variant}")
    stage_seconds = time.perf_counter() - stage_start
    details = {"n_predicted_cf": int(len(stats["weights"])), "n_stored_cf": n_stored_cf,
               "birch_threshold_multiplier": mult,
               "birch_threshold": threshold,
               "stage_fit_seconds": stage_seconds, **common_selection}
    return labels, details


def load_apmk_adapter(module_name: str):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not import APMK adapter '{module_name}'. Ensure apmk_final_adapter.py "
            "is beside the driver and apmk_step1.py is importable, or use --only-baselines."
        ) from exc
    if not callable(getattr(module, "run_apmk", None)):
        raise RuntimeError(f"{module_name} must expose callable run_apmk(...) per adapter contract")
    return module


def run_method(dataset: Dataset, method: str, run_seed: int, args: argparse.Namespace,
               adapter: Any | None, silhouette_idx: np.ndarray) -> dict[str, Any]:
    X, k = dataset.X, dataset.n_clusters
    diagnostics: dict[str, Any] = {}
    labels: np.ndarray
    metrics: dict[str, Any] = {}
    n_iter: Any = np.nan
    distance_evaluations: Any = np.nan
    certified_fraction: Any = np.nan
    fallback_fraction: Any = np.nan
    birch_selection_seconds = np.nan
    stage_fit_seconds = np.nan
    n_predicted_cf = np.nan
    n_stored_cf = np.nan
    threshold_mult = np.nan
    threshold_value = np.nan

    with PeakRSSMonitor() as mem:
        start = time.perf_counter()
        try:
            with threadpool_limits(limits=1):
                if method == "KMeans-n_init1":
                    est = KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=300,
                                 tol=1e-4, algorithm="lloyd", random_state=run_seed)
                    labels = est.fit_predict(X)
                    n_iter = getattr(est, "n_iter_", np.nan)
                elif method == "KMeans-n_init10":
                    est = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300,
                                 tol=1e-4, algorithm="lloyd", random_state=run_seed)
                    labels = est.fit_predict(X)
                    n_iter = getattr(est, "n_iter_", np.nan)
                elif method == "MiniBatchKMeans":
                    est = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10,
                                          batch_size=1024, max_iter=300,
                                          reassignment_ratio=0.01, random_state=run_seed)
                    labels = est.fit_predict(X)
                    n_iter = getattr(est, "n_iter_", np.nan)
                elif method.startswith("BIRCH-") or method == "BIRCH-native":
                    labels, diagnostics = run_birch_variant(
                        X, k, method, args.birch_threshold_multipliers, args.birch_max_cf
                    )
                    birch_selection_seconds = diagnostics.get("birch_selection_seconds", np.nan)
                    stage_fit_seconds = diagnostics.get("stage_fit_seconds", np.nan)
                    n_predicted_cf = diagnostics.get("n_predicted_cf", np.nan)
                    n_stored_cf = diagnostics.get("n_stored_cf", np.nan)
                    threshold_mult = diagnostics.get("birch_threshold_multiplier", np.nan)
                    threshold_value = diagnostics.get("birch_threshold", np.nan)
                    if labels is None:
                        raise InfeasibleMethodError(diagnostics.get("message", "BIRCH infeasible"))
                elif method.startswith("APMK-"):
                    if adapter is None:
                        raise RuntimeError("APMK method requested without an adapter")
                    _, variant, ratio_str = method.split("-")
                    ratio = int(ratio_str.replace("ratio", ""))
                    variant_key = {"lloydmatched": "lloyd_matched"}.get(variant.lower(), variant.lower())
                    result = adapter.run_apmk(
                        X=X, n_clusters=k, variant=variant_key, micro_ratio=ratio,
                        random_state=run_seed, builder_max_iter=args.apmk_builder_max_iter,
                        lloyd_max_iter=getattr(args, "apmk_lloyd_max_iter", 300),
                        lloyd_tol=getattr(args, "apmk_lloyd_tol", 1e-4),
                        adaptive_max_iter=getattr(args, "apmk_adaptive_max_iter", 30),
                        adaptive_tol=getattr(args, "apmk_adaptive_tol", 1e-5),
                        matched_lloyd_batch_size=getattr(args, "apmk_matched_lloyd_batch_size", 4096),
                    )
                    if isinstance(result, dict):
                        labels = np.asarray(result["labels"])
                        n_iter = result.get("n_iter", np.nan)
                        distance_evaluations = result.get("distance_evaluations", np.nan)
                        certified_fraction = result.get("certified_fraction", np.nan)
                        fallback_fraction = result.get("fallback_fraction", np.nan)
                        diagnostics.update({k0: v for k0, v in result.items() if k0 not in {
                            "labels", "n_iter", "distance_evaluations", "certified_fraction", "fallback_fraction"
                        }})
                    else:
                        labels = np.asarray(result)
                else:
                    raise ValueError(f"Unknown method: {method}")
            total_seconds = time.perf_counter() - start
            status, message = "ok", ""
        except InfeasibleMethodError as exc:
            total_seconds = time.perf_counter() - start
            status, message = "infeasible_cf_cap", str(exc)
            metrics = {}
        except Exception as exc:
            total_seconds = time.perf_counter() - start
            status, message = "error", f"{type(exc).__name__}: {exc}"
            metrics = {}
    if status == "ok":
        try:
            metrics = calc_metrics(X, dataset.y, labels, silhouette_idx)
            if int(metrics["n_labels"]) != k:
                raise RuntimeError(f"Expected {k} non-empty clusters, got {metrics['n_labels']}")
        except Exception as exc:
            status, message = "error", f"{type(exc).__name__}: {exc}"
            metrics = {}
    # Fit timing is captured before metric computation; metrics are excluded.
    if status == "ok" and method.startswith("BIRCH"):
        fit_seconds = float(birch_selection_seconds) + float(stage_fit_seconds)
    elif status == "ok":
        fit_seconds = total_seconds
    else:
        fit_seconds = total_seconds
    result = {
        "status": status, "message": message, "fit_pipeline_seconds": fit_seconds,
        "stage_fit_seconds": stage_fit_seconds, "birch_selection_seconds": birch_selection_seconds,
        "n_iterations": n_iter, "distance_evaluations": distance_evaluations,
        "certified_fraction": certified_fraction, "fallback_fraction": fallback_fraction,
        "certified_microcluster_fraction": diagnostics.get("certified_microcluster_fraction", np.nan),
        "lloyd_equivalent_distance_evaluations": diagnostics.get("lloyd_equivalent_distance_evaluations", np.nan),
        "matched_lloyd_max_center_shift": diagnostics.get("matched_lloyd_max_center_shift", np.nan),
        "matched_lloyd_converged": diagnostics.get("matched_lloyd_converged", np.nan),
        "n_predicted_cf": n_predicted_cf, "n_stored_cf": n_stored_cf,
        "n_birch_threshold_candidates": diagnostics.get("n_birch_threshold_candidates", np.nan),
        "n_birch_feasible_threshold_candidates": diagnostics.get("n_birch_feasible_threshold_candidates", np.nan),
        "birch_selected_threshold_index": diagnostics.get("birch_selected_threshold_index", np.nan),
        "birch_threshold_multiplier": threshold_mult,
        "birch_threshold": threshold_value, "rss_before_mb": mem.before_mb,
        "rss_peak_mb": mem.peak_mb, "rss_peak_delta_mb": mem.delta_mb,
        "rss_measurement": "process RSS sampled every 10ms; best-effort per-run estimate",
        "apmk_builder_seconds": diagnostics.get("apmk_builder_seconds", np.nan),
        "apmk_ward_seconds": diagnostics.get("apmk_ward_seconds", np.nan),
        "apmk_mapping_seconds": diagnostics.get("apmk_mapping_seconds", np.nan),
        "apmk_refinement_seconds": diagnostics.get("apmk_refinement_seconds", np.nan),
        "apmk_requested_microclusters": diagnostics.get("apmk_requested_microclusters", np.nan),
        "apmk_microclusters": diagnostics.get("apmk_microclusters", np.nan),
        "apmk_point_distance_evaluations": diagnostics.get("apmk_point_distance_evaluations", np.nan),
        "apmk_microcluster_distance_evaluations": diagnostics.get("apmk_microcluster_distance_evaluations", np.nan),
        "apmk_ambiguous_microclusters": diagnostics.get("apmk_ambiguous_microclusters", np.nan),
        "apmk_ambiguous_points": diagnostics.get("apmk_ambiguous_points", np.nan),
    }
    if status == "ok":
        result.update(metrics)
        result["throughput_points_per_second"] = dataset.n_samples / fit_seconds if fit_seconds > 0 else np.nan
        result["partition_fingerprint"] = partition_fingerprint(labels)
        result["_labels"] = labels
    if diagnostics.get("threshold_attempts"):
        result["threshold_attempts"] = diagnostics["threshold_attempts"]
    return result


class InfeasibleMethodError(RuntimeError):
    pass


def warmup_methods(X: np.ndarray, k: int, methods: list[str], args: argparse.Namespace, adapter: Any | None) -> None:
    n = min(len(X), max(500, 20 * k))
    xw = X[:n]
    kw = min(k, max(2, n // 10))
    with threadpool_limits(limits=1):
        for method in methods:
            try:
                if method.startswith("APMK-"):
                    if adapter is not None:
                        _, variant, ratio_str = method.split("-")
                        variant_key = {"lloydmatched": "lloyd_matched"}.get(variant.lower(), variant.lower())
                        adapter.run_apmk(
                            X=xw, n_clusters=kw, variant=variant_key,
                            micro_ratio=int(ratio_str.replace("ratio", "")),
                            random_state=0, builder_max_iter=args.apmk_builder_max_iter,
                            lloyd_max_iter=getattr(args, "apmk_lloyd_max_iter", 300),
                            lloyd_tol=getattr(args, "apmk_lloyd_tol", 1e-4),
                            adaptive_max_iter=getattr(args, "apmk_adaptive_max_iter", 30),
                            adaptive_tol=getattr(args, "apmk_adaptive_tol", 1e-5),
                        )
                elif method == "KMeans-n_init1":
                    KMeans(n_clusters=kw, n_init=1, random_state=0).fit(xw)
                elif method == "KMeans-n_init10":
                    KMeans(n_clusters=kw, n_init=10, random_state=0).fit(xw)
                elif method == "MiniBatchKMeans":
                    MiniBatchKMeans(n_clusters=kw, n_init=1, random_state=0, batch_size=256).fit(xw)
                elif method.startswith("BIRCH"):
                    warm_birch = Birch(threshold=1.0, n_clusters=None).fit(xw)
                    warm_ids = warm_birch.predict(xw)
                    warm_centers = np.asarray(warm_birch.subcluster_centers_, dtype=np.float64)
                    if method == "BIRCH-native" and len(warm_centers) >= kw:
                        AgglomerativeClustering(n_clusters=kw, linkage="ward").fit_predict(warm_centers)
                    elif method.startswith("BIRCH-PredictCF"):
                        warm_stats = reconstruct_predict_cf_stats(xw, warm_ids)
                        if len(warm_stats["weights"]) >= kw:
                            warm_labels, warm_init = weighted_ward_from_cf(warm_stats["weights"], warm_stats["centers"], kw)
                            if method.endswith("-Lloyd"):
                                KMeans(n_clusters=kw, init=warm_init, n_init=1, random_state=0).fit(xw)
            except Exception as exc:
                warnings.warn(f"Warmup failed for {method}: {exc}")


def detect_cpu_name() -> str:
    """Best-effort CPU model detection without requiring optional py-cpuinfo."""
    try:
        import cpuinfo  # optional enhancement when installed
        brand = cpuinfo.get_cpu_info().get("brand_raw")
        if brand:
            return str(brand).strip()
    except Exception:
        pass

    processor = platform.processor().strip()
    if processor and processor.lower() not in {"unknown", "none"}:
        return processor

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                key, sep, value = line.partition(":")
                if sep and key.strip().lower() in {"model name", "hardware", "processor"}:
                    value = value.strip()
                    if value:
                        return value
        except OSError:
            pass

    if sys.platform == "darwin":
        try:
            value = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                   check=True, capture_output=True, text=True, timeout=2).stdout.strip()
            if value:
                return value
        except Exception:
            pass
    return "unknown"


def environment_info() -> dict[str, Any]:
    try:
        import sklearn
        sklearn_version = sklearn.__version__
    except Exception:
        sklearn_version = "unknown"
    cpu_name = detect_cpu_name()
    try:
        ram_total_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        ram_total_gb = None
    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "cpu": cpu_name, "logical_cpu_count": os.cpu_count(), "ram_total_gb": ram_total_gb,
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn_version, "threadpoolctl": im.version("threadpoolctl"),
        "psutil": im.version("psutil"), "driver_version": DRIVER_VERSION,
        "protocol_version": PROTOCOL_VERSION, "thread_limit": 1,
    }


def append_csv_row(path: Path, row: dict[str, Any], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        normalized = {k: _csv_value(row.get(k)) for k in fields}
        writer.writerow(normalized)
        f.flush()
        os.fsync(f.fileno())


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else ""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(obj: Any):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    valid_idx = np.flatnonzero(np.isfinite(p))
    if not len(valid_idx):
        return out
    order = valid_idx[np.argsort(p[valid_idx])]
    m = len(order)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p[idx])
        running = max(running, candidate)
        adjusted[rank] = running
    for idx, value in zip(order, adjusted):
        out[idx] = value
    return out


def paired_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return np.nan, np.nan, np.nan
    median_diff = float(np.median(diff))
    if np.allclose(diff, 0.0):
        return median_diff, 0.0, 1.0
    try:
        p = float(wilcoxon(diff, alternative="two-sided", zero_method="pratt", method="auto").pvalue)
    except TypeError:  # Older SciPy uses `mode` rather than `method`.
        p = float(wilcoxon(diff, alternative="two-sided", zero_method="pratt", mode="auto").pvalue)
    return median_diff, float(np.mean(diff)), p


def bootstrap_median_ci(differences: np.ndarray, n_boot: int = 10000, seed: int = 20261115) -> tuple[float, float]:
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    medians = np.median(d[idx], axis=1)
    lo, hi = np.quantile(medians, [0.025, 0.975])
    return float(lo), float(hi)


def analyze_results(out_dir: Path) -> None:
    raw_path = out_dir / "raw_runs.csv"
    if not raw_path.exists():
        return
    raw = pd.read_csv(raw_path)
    ok = raw[raw["status"] == "ok"].copy()
    if ok.empty:
        return
    group_cols = ["dataset_id", "block", "scenario", "n_samples", "n_features", "n_clusters", "method"]
    value_cols = ["ari", "ami", "homogeneity", "completeness", "v_measure", "sse",
                  "silhouette_sampled", "calinski_harabasz", "davies_bouldin", "fit_pipeline_seconds",
                  "throughput_points_per_second", "rss_peak_delta_mb", "n_iterations",
                  "distance_evaluations", "certified_fraction", "fallback_fraction",
                  "certified_microcluster_fraction", "lloyd_equivalent_distance_evaluations",
                  "matched_lloyd_max_center_shift", "apmk_builder_seconds", "apmk_ward_seconds", "apmk_mapping_seconds",
                  "apmk_refinement_seconds", "apmk_microclusters",
                  "apmk_point_distance_evaluations", "apmk_microcluster_distance_evaluations",
                  "apmk_ambiguous_microclusters", "apmk_ambiguous_points"]
    # Allow analysis of raw files produced by earlier driver revisions, where
    # stage-level APMK diagnostic columns did not yet exist.
    for column in value_cols:
        if column not in ok.columns:
            ok[column] = np.nan
    med = ok.groupby(group_cols, dropna=False)[value_cols].median(numeric_only=True).reset_index()
    med_path = out_dir / "dataset_level_medians.csv"
    med.to_csv(med_path, index=False)

    cond_cols = ["block", "scenario", "n_samples", "n_features", "n_clusters", "method"]
    condition = med.groupby(cond_cols, dropna=False)[value_cols].agg(["median", "min", "max"]).reset_index()
    condition.columns = ["_".join([str(x) for x in col if str(x) != ""]).rstrip("_") if isinstance(col, tuple) else col for col in condition.columns]
    condition.to_csv(out_dir / "condition_summary.csv", index=False)

    # APMK-LloydMatched is a correctness/control reference for Adaptive, not
    # an additional independent competitor in the primary inferential family.
    inferential_med = med[~med["method"].str.startswith("APMK-LloydMatched-")].copy()
    metric_cols = ["ari", "sse", "fit_pipeline_seconds", "silhouette_sampled"]
    pair_rows: list[dict[str, Any]] = []
    friedman_rows: list[dict[str, Any]] = []
    group_keys = ["block", "scenario", "n_samples", "n_features", "n_clusters"]
    for group_key, sub in inferential_med.groupby(group_keys, dropna=False):
        group_dict = dict(zip(group_keys, group_key if isinstance(group_key, tuple) else (group_key,)))
        methods = sorted(sub["method"].unique())
        pivot_cache = {metric: sub.pivot(index="dataset_id", columns="method", values=metric) for metric in metric_cols}
        for metric, pivot in pivot_cache.items():
            complete = pivot.dropna(axis=0, how="any")
            if complete.shape[0] >= 2 and complete.shape[1] >= 3:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        stat, p = friedmanchisquare(*[complete[m].to_numpy() for m in complete.columns])
                    kendall_w = float(stat / (complete.shape[0] * (complete.shape[1] - 1))) if np.isfinite(stat) else np.nan
                    friedman_status = ("exploratory; dataset-level medians" if np.isfinite(p)
                                       else "undefined; tied/constant ranks or insufficient rank variation")
                    friedman_rows.append({**group_dict, "metric": metric, "methods": ";".join(complete.columns),
                                          "n_complete_datasets": int(complete.shape[0]), "n_methods": int(complete.shape[1]),
                                          "friedman_statistic": float(stat) if np.isfinite(stat) else np.nan,
                                          "p_value": float(p) if np.isfinite(p) else np.nan, "kendall_w": kendall_w,
                                          "status": friedman_status})
                except Exception as exc:
                    friedman_rows.append({**group_dict, "metric": metric, "n_complete_datasets": int(complete.shape[0]),
                                          "status": f"friedman_error: {exc}"})
            # Contrasts against frozen baselines; no comparison against itself.
            baselines = ["KMeans-n_init10", "BIRCH-PredictCF-Ward-Lloyd"]
            for baseline in baselines:
                if baseline not in pivot.columns:
                    continue
                for method in pivot.columns:
                    if method == baseline:
                        continue
                    common = pivot[[method, baseline]].dropna()
                    if len(common) < 2:
                        continue
                    a = common[method].to_numpy(dtype=float)
                    b = common[baseline].to_numpy(dtype=float)
                    diff = a - b
                    median_diff, mean_diff, p = paired_test(a, b)
                    ci_low, ci_high = bootstrap_median_ci(diff, seed=20261115 + len(pair_rows))
                    if metric in {"ari", "silhouette_sampled"}:
                        wins, ties, losses = int(np.sum(diff > 1e-12)), int(np.sum(np.abs(diff) <= 1e-12)), int(np.sum(diff < -1e-12))
                    else:
                        wins, ties, losses = int(np.sum(diff < -1e-12)), int(np.sum(np.abs(diff) <= 1e-12)), int(np.sum(diff > 1e-12))
                    speedup = float(np.median(b / a)) if metric == "fit_pipeline_seconds" and np.all(a > 0) else np.nan
                    if metric == "fit_pipeline_seconds" and np.all(a > 0):
                        speed_ci_low, speed_ci_high = bootstrap_median_ci(b / a, seed=20261115 + len(pair_rows) + 100000)
                    else:
                        speed_ci_low, speed_ci_high = np.nan, np.nan
                    pair_rows.append({**group_dict, "metric": metric, "method": method, "baseline": baseline,
                                      "n_pairs": int(len(common)), "median_difference_method_minus_baseline": median_diff,
                                      "mean_difference_method_minus_baseline": mean_diff,
                                      "ci95_median_difference_low": ci_low, "ci95_median_difference_high": ci_high,
                                      "wilcoxon_p_value": p, "wins": wins, "ties": ties, "losses": losses,
                                      "median_speedup_baseline_over_method": speedup,
                                      "ci95_median_speedup_low": speed_ci_low,
                                      "ci95_median_speedup_high": speed_ci_high})

    paired = pd.DataFrame(pair_rows)
    if not paired.empty:
        paired["p_value_holm_within_condition_metric"] = np.nan
        for _, idx in paired.groupby(group_keys + ["metric"]).groups.items():
            paired.loc[idx, "p_value_holm_within_condition_metric"] = holm_adjust(paired.loc[idx, "wilcoxon_p_value"].to_numpy())
        # Confirmatory family: APMK-Lloyd-ratio2 vs KMeans-10 and BIRCH-PredictCF-Ward-Lloyd,
        # for ARI and total pipeline time, only spherical_separated / d=2 / K=32.
        confirm = (
            (paired["scenario"] == "spherical_separated") &
            (paired["n_features"] == 2) & (paired["n_clusters"] == 32) &
            (paired["method"] == "APMK-Lloyd-ratio2") &
            (paired["baseline"].isin(["KMeans-n_init10", "BIRCH-PredictCF-Ward-Lloyd"])) &
            (paired["metric"].isin(["ari", "fit_pipeline_seconds"]))
        )
        paired["confirmatory"] = confirm
        paired["p_value_holm_confirmatory_family"] = np.nan
        if confirm.any():
            paired.loc[confirm, "p_value_holm_confirmatory_family"] = holm_adjust(paired.loc[confirm, "wilcoxon_p_value"].to_numpy())
        paired["quality_improvement_criterion"] = False
        ari_rows = paired[paired["metric"] == "ari"]
        for idx, row in ari_rows.iterrows():
            p_holm = row.get("p_value_holm_within_condition_metric", np.nan)
            p_confirm = row.get("p_value_holm_confirmatory_family", np.nan)
            p_use = p_confirm if bool(row.get("confirmatory", False)) else p_holm
            ok_quality = (row["median_difference_method_minus_baseline"] >= 0.01 and
                          row["ci95_median_difference_low"] > 0 and np.isfinite(p_use) and p_use < 0.05)
            paired.loc[idx, "quality_improvement_criterion"] = bool(ok_quality)
        paired["quality_noninferior_margin_minus_0_01"] = False
        paired["efficiency_criterion"] = False
        time_rows = paired[paired["metric"] == "fit_pipeline_seconds"]
        for idx, row in time_rows.iterrows():
            match = paired[(paired["metric"] == "ari") & (paired["method"] == row["method"]) &
                           (paired["baseline"] == row["baseline"]) &
                           (paired["block"] == row["block"]) & (paired["scenario"] == row["scenario"]) &
                           (paired["n_samples"] == row["n_samples"]) & (paired["n_features"] == row["n_features"]) &
                           (paired["n_clusters"] == row["n_clusters"])]
            noninferior = False
            if not match.empty:
                quality_lower = float(match.iloc[0]["ci95_median_difference_low"])
                noninferior = quality_lower > -0.01
                paired.loc[idx, "quality_noninferior_margin_minus_0_01"] = noninferior
            speed_ok = (row["median_speedup_baseline_over_method"] >= 1.20 and
                        row["ci95_median_speedup_low"] > 1.0)
            paired.loc[idx, "efficiency_criterion"] = bool(speed_ok and noninferior)
    else:
        paired = pd.DataFrame(columns=[*group_keys, "metric", "method", "baseline", "n_pairs",
                                       "median_difference_method_minus_baseline", "mean_difference_method_minus_baseline",
                                       "ci95_median_difference_low", "ci95_median_difference_high", "wilcoxon_p_value",
                                       "wins", "ties", "losses", "median_speedup_baseline_over_method",
                                       "ci95_median_speedup_low", "ci95_median_speedup_high",
                                       "p_value_holm_within_condition_metric", "confirmatory",
                                       "p_value_holm_confirmatory_family", "quality_improvement_criterion",
                                       "quality_noninferior_margin_minus_0_01", "efficiency_criterion"])
    paired.to_csv(out_dir / "paired_effects.csv", index=False)
    friedman_columns = [*group_keys, "metric", "methods", "n_complete_datasets", "n_methods",
                        "friedman_statistic", "p_value", "kendall_w", "status"]
    pd.DataFrame(friedman_rows, columns=friedman_columns).to_csv(out_dir / "friedman_by_condition.csv", index=False)

    # Dataset-level method summaries for Adaptive diagnostics.
    adaptive_cols = [c for c in ["dataset_id", "scenario", "n_samples", "n_features", "n_clusters", "method",
                                  "distance_evaluations", "certified_fraction", "fallback_fraction",
                                  "certified_microcluster_fraction", "lloyd_equivalent_distance_evaluations",
                                  "apmk_builder_seconds", "apmk_ward_seconds", "apmk_mapping_seconds",
                                  "apmk_refinement_seconds", "apmk_microclusters",
                                  "apmk_point_distance_evaluations", "apmk_microcluster_distance_evaluations",
                                  "apmk_ambiguous_microclusters", "apmk_ambiguous_points",
                                  "fit_pipeline_seconds", "ari"] if c in med]
    med[med["method"].str.contains("Adaptive", na=False)][adaptive_cols].to_csv(out_dir / "adaptive_diagnostics.csv", index=False)

    # BIRCH threshold selection table is emitted from raw rows' serialized attempts.
    threshold_rows = []
    birch_raw = raw[raw["method"].str.startswith("BIRCH", na=False)]
    for _, row in birch_raw.iterrows():
        attempts = row.get("threshold_attempts", "")
        if isinstance(attempts, str) and attempts.strip():
            try:
                parsed = json.loads(attempts)
            except json.JSONDecodeError:
                parsed = []
            for attempt in parsed:
                threshold_rows.append({"dataset_id": row["dataset_id"], "run_seed": row["run_seed"],
                                       "method": row["method"], **attempt})
    threshold_columns = ["dataset_id", "run_seed", "method", "candidate_index",
                         "threshold_multiplier", "threshold", "n_predicted_cf", "n_stored_cf",
                         "fit_predict_seconds", "feasible", "selected", "status"]
    pd.DataFrame(threshold_rows, columns=threshold_columns).to_csv(out_dir / "birch_threshold_selection.csv", index=False)

    # Compare Adaptive both against the conventional sklearn Lloyd variant and
    # against a full point-level Lloyd reference with matched stopping semantics.
    comparison_rows = []
    for (dataset_id, run_seed), subrun in raw.groupby(["dataset_id", "run_seed"]):
        by_method = {r["method"]: r for _, r in subrun.iterrows()}
        for ratio in (2, 5):
            adaptive_name = f"APMK-Adaptive-ratio{ratio}"
            sklearn_name = f"APMK-Lloyd-ratio{ratio}"
            matched_name = f"APMK-LloydMatched-ratio{ratio}"
            if adaptive_name not in by_method:
                continue
            ar = by_method[adaptive_name]
            lr = by_method.get(sklearn_name)
            mr = by_method.get(matched_name)
            lhash, ahash = (lr.get("partition_fingerprint") if lr is not None else None), ar.get("partition_fingerprint")
            same_sklearn = bool(pd.notna(lhash) and pd.notna(ahash) and str(lhash) == str(ahash))
            sklearn_pair_ari = ar.get("adaptive_vs_lloyd_partition_ari", np.nan)
            if pd.isna(sklearn_pair_ari) and same_sklearn:
                sklearn_pair_ari = 1.0
            mhash = mr.get("partition_fingerprint") if mr is not None else None
            same_matched = bool(pd.notna(mhash) and pd.notna(ahash) and str(mhash) == str(ahash))
            matched_pair_ari = ar.get("adaptive_vs_matched_lloyd_partition_ari", np.nan)
            if pd.isna(matched_pair_ari) and same_matched:
                matched_pair_ari = 1.0
            comparison_rows.append({
                "dataset_id": dataset_id, "run_seed": run_seed, "micro_ratio": ratio,
                "sklearn_lloyd_status": lr.get("status") if lr is not None else "missing",
                "adaptive_status": ar.get("status"),
                # Backward-compatible aliases retain the pre-v1.0.3 column names.
                "same_partition_exact": same_sklearn if lr is not None and lr.get("status") == "ok" and ar.get("status") == "ok" else np.nan,
                "partition_ari": sklearn_pair_ari,
                "sklearn_lloyd_same_partition_exact": same_sklearn if lr is not None and lr.get("status") == "ok" and ar.get("status") == "ok" else np.nan,
                "adaptive_vs_sklearn_lloyd_partition_ari": sklearn_pair_ari,
                "sklearn_lloyd_sse": lr.get("sse", np.nan) if lr is not None else np.nan,
                "adaptive_sse": ar.get("sse", np.nan),
                "adaptive_minus_sklearn_lloyd_sse": (ar.get("sse", np.nan) - lr.get("sse", np.nan))
                    if lr is not None and pd.notna(ar.get("sse", np.nan)) and pd.notna(lr.get("sse", np.nan)) else np.nan,
                "sklearn_lloyd_seconds": lr.get("fit_pipeline_seconds", np.nan) if lr is not None else np.nan,
                "adaptive_seconds": ar.get("fit_pipeline_seconds", np.nan),
                "matched_lloyd_status": mr.get("status") if mr is not None else "missing",
                "matched_lloyd_same_partition_exact": same_matched if mr is not None and mr.get("status") == "ok" and ar.get("status") == "ok" else np.nan,
                "adaptive_vs_matched_lloyd_partition_ari": matched_pair_ari,
                "matched_lloyd_sse": mr.get("sse", np.nan) if mr is not None else np.nan,
                "adaptive_minus_matched_lloyd_sse": (ar.get("sse", np.nan) - mr.get("sse", np.nan))
                    if mr is not None and pd.notna(ar.get("sse", np.nan)) and pd.notna(mr.get("sse", np.nan)) else np.nan,
                "matched_lloyd_iterations": mr.get("n_iterations", np.nan) if mr is not None else np.nan,
                "matched_lloyd_converged": mr.get("matched_lloyd_converged", np.nan) if mr is not None else np.nan,
                "matched_lloyd_max_center_shift": mr.get("matched_lloyd_max_center_shift", np.nan) if mr is not None else np.nan,
                "adaptive_iterations": ar.get("n_iterations", np.nan),
                "matched_lloyd_distance_evaluations": mr.get("distance_evaluations", np.nan) if mr is not None else np.nan,
                "adaptive_distance_evaluations": ar.get("distance_evaluations", np.nan),
                "matched_lloyd_seconds": mr.get("fit_pipeline_seconds", np.nan) if mr is not None else np.nan,
                "matched_lloyd_refinement_seconds": mr.get("apmk_refinement_seconds", np.nan) if mr is not None else np.nan,
                "adaptive_refinement_seconds": ar.get("apmk_refinement_seconds", np.nan),
                "adaptive_certified_fraction": ar.get("certified_fraction", np.nan),
                "adaptive_fallback_fraction": ar.get("fallback_fraction", np.nan),
            })
    adaptive_columns = [
        "dataset_id", "run_seed", "micro_ratio", "sklearn_lloyd_status", "adaptive_status",
        "same_partition_exact", "partition_ari", "sklearn_lloyd_same_partition_exact",
        "adaptive_vs_sklearn_lloyd_partition_ari",
        "sklearn_lloyd_sse", "adaptive_sse", "adaptive_minus_sklearn_lloyd_sse",
        "sklearn_lloyd_seconds", "adaptive_seconds", "matched_lloyd_status",
        "matched_lloyd_same_partition_exact", "adaptive_vs_matched_lloyd_partition_ari",
        "matched_lloyd_sse", "adaptive_minus_matched_lloyd_sse",
        "matched_lloyd_iterations", "matched_lloyd_converged", "matched_lloyd_max_center_shift",
        "adaptive_iterations", "matched_lloyd_distance_evaluations",
        "adaptive_distance_evaluations", "matched_lloyd_seconds", "matched_lloyd_refinement_seconds",
        "adaptive_refinement_seconds", "adaptive_certified_fraction", "adaptive_fallback_fraction",
    ]
    adaptive_pairs = pd.DataFrame(comparison_rows, columns=adaptive_columns)
    adaptive_pairs.to_csv(out_dir / "adaptive_partition_comparison.csv", index=False)

    create_figures(med, out_dir / "figures")


def create_figures(med: pd.DataFrame, fig_dir: Path) -> None:
    # The matched full-Lloyd row is a correctness control, not a primary
    # competitor; keep it in CSV diagnostics but out of the leaderboard plots.
    med = med[~med["method"].str.startswith("APMK-LloydMatched-")].copy()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    if med.empty:
        return
    # ARI by condition: one panel-like plot per scenario/K, grouped by method.
    for (scenario, d, k), sub in med.groupby(["scenario", "n_features", "n_clusters"]):
        if sub["ari"].notna().any():
            fig, ax = plt.subplots(figsize=(max(8, 0.65 * sub["method"].nunique()), 5))
            order = sorted(sub["method"].unique())
            data = [sub.loc[sub.method == m, "ari"].dropna().to_numpy() for m in order]
            ax.boxplot(data, showfliers=True)
            ax.set_xticks(np.arange(1, len(order) + 1), order, rotation=65)
            ax.set_ylabel("ARI (dataset-level median)")
            ax.set_title(f"ARI — {scenario}, d={d}, K={k}")
            ax.tick_params(axis="x", labelrotation=65)
            fig.tight_layout()
            fig.savefig(fig_dir / f"ari_{scenario}_d{d}_k{k}.png", dpi=150)
            plt.close(fig)
    # Pareto plot on confirmatory cell, if present.
    sub = med[(med.scenario == "spherical_separated") & (med.n_features == 2) & (med.n_clusters == 32)]
    if not sub.empty:
        agg = sub.groupby("method")[["ari", "fit_pipeline_seconds"]].median().dropna()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(agg["fit_pipeline_seconds"], agg["ari"])
        for method, row in agg.iterrows():
            ax.annotate(method, (row["fit_pipeline_seconds"], row["ari"]), fontsize=8)
        ax.set_xlabel("Pipeline time (s)")
        ax.set_ylabel("ARI")
        ax.set_title("Quality–time Pareto view: separated Gaussian, d=2, K=32")
        fig.tight_layout()
        fig.savefig(fig_dir / "time_quality_pareto.png", dpi=150)
        plt.close(fig)
    # SSE ratio to KMeans n_init=10, kept separate by condition (no pooling
    # across different K, dimensions, or data-generating scenarios).
    for (scenario, d, k), sub in med.groupby(["scenario", "n_features", "n_clusters"]):
        piv = sub.pivot_table(index="dataset_id", columns="method", values="sse", aggfunc="median")
        if "KMeans-n_init10" not in piv:
            continue
        ratio = piv.div(piv["KMeans-n_init10"], axis=0)
        med_ratio = ratio.median(axis=0).drop(labels=["KMeans-n_init10"], errors="ignore").dropna()
        if len(med_ratio):
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(med_ratio.index, med_ratio.values)
            ax.axhline(1.0, linestyle="--")
            ax.set_ylabel("SSE ratio vs KMeans n_init=10")
            ax.tick_params(axis="x", labelrotation=65)
            ax.set_title(f"SSE ratio — {scenario}, d={d}, K={k}")
            fig.tight_layout()
            fig.savefig(fig_dir / f"sse_ratio_{scenario}_d{d}_k{k}.png", dpi=150)
            plt.close(fig)
    # Adaptive certification.
    ada = med[med.method.str.contains("Adaptive", na=False)]
    if not ada.empty and ada["certified_fraction"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, grp in ada.groupby("method"):
            ax.plot(np.arange(len(grp)), grp["certified_fraction"].to_numpy(), marker="o", label=method)
        ax.set_ylabel("Certified fraction")
        ax.set_xlabel("Dataset index")
        ax.legend()
        ax.set_title("APMK-Adaptive certification rate")
        fig.tight_layout()
        fig.savefig(fig_dir / "adaptive_certification.png", dpi=150)
        plt.close(fig)
    # Scalability.
    scale = med[med["n_samples"] >= 100_000]
    if not scale.empty:
        agg = scale.groupby("method")["fit_pipeline_seconds"].median().dropna()
        if len(agg):
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(agg.index, agg.values)
            ax.set_ylabel("Pipeline time (s)")
            ax.tick_params(axis="x", labelrotation=65)
            ax.set_title("100k scalability runs")
            fig.tight_layout()
            fig.savefig(fig_dir / "scalability.png", dpi=150)
            plt.close(fig)


def source_provenance(adapter: Any | None) -> dict[str, Any]:
    """Capture git revision and SHA-256 hashes of benchmark/APMK source files."""
    paths: dict[str, Path] = {"driver": Path(__file__).resolve()}
    if adapter is not None and getattr(adapter, "__file__", None):
        paths["apmk_adapter"] = Path(adapter.__file__).resolve()
    for module_name in ("apmk_step1", "apmk_step10"):
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is not None and spec.origin and spec.origin not in {"built-in", "frozen"}:
            paths[module_name] = Path(spec.origin).resolve()
    hashes = {}
    for name, path in paths.items():
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[name] = {"path": str(path), "sha256": digest}
        except OSError as exc:
            hashes[name] = {"path": str(path), "sha256": None, "error": str(exc)}
    repo_dir = Path(__file__).resolve().parent
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir,
            check=True, capture_output=True, text=True, timeout=3,
        ).stdout.strip()
    except Exception:
        git = None
    try:
        status_text = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo_dir,
            check=True, capture_output=True, text=True, timeout=3,
        ).stdout
        git_dirty: bool | None = bool(status_text.strip())
    except Exception:
        git_dirty = None
    return {"git_commit": git, "git_dirty": git_dirty, "source_files": hashes}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="APMK final benchmark campaign driver")
    p.add_argument("--output-dir", type=Path, default=Path("results/final"))
    p.add_argument("--cache-dir", type=Path, default=Path("data_cache"))
    p.add_argument("--blocks", nargs="+", default=["main", "dimensionality", "controls", "scale", "real"],
                   choices=["main", "dimensionality", "controls", "scale", "real"])
    p.add_argument("--synthetic-n", type=int, default=20_000)
    p.add_argument("--scale-n", type=int, default=100_000)
    p.add_argument("--main-data-seeds", nargs="+", type=int, default=list(range(1101, 1111)))
    p.add_argument("--dim-data-seeds", nargs="+", type=int, default=list(range(2101, 2106)))
    p.add_argument("--control-data-seeds", nargs="+", type=int, default=[3101, 3102, 3103, 3104, 3105])
    p.add_argument("--scale-data-seeds", nargs="+", type=int, default=[4101, 4102, 4103])
    p.add_argument("--run-seeds", nargs="+", type=int, default=DEFAULT_RUN_SEEDS)
    p.add_argument("--birch-threshold-multipliers", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    p.add_argument("--birch-max-cf", type=int, default=800)
    p.add_argument("--apmk-builder-max-iter", type=int, default=3)
    p.add_argument("--apmk-lloyd-max-iter", type=int, default=300)
    p.add_argument("--apmk-lloyd-tol", type=float, default=1e-4)
    p.add_argument("--apmk-adaptive-max-iter", type=int, default=30)
    p.add_argument("--apmk-adaptive-tol", type=float, default=1e-5)
    p.add_argument("--apmk-matched-lloyd-batch-size", type=int, default=4096,
                   help="point chunk size for the full-assignment Lloyd reference used to audit Adaptive")
    p.add_argument("--apmk-adapter", type=str, default="apmk_final_adapter")
    p.add_argument("--only-baselines", action="store_true", help="Run KMeans/MiniBatch/BIRCH without APMK integration")
    p.add_argument("--include-full-covertype", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Delete previous raw_runs.csv in output directory")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted campaign after manifest/config validation")
    p.add_argument("--require-clean-git", action="store_true",
                   help="Require a Git commit and a clean working tree before a benchmark run")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.apmk_matched_lloyd_batch_size < 1:
        raise SystemExit("--apmk-matched-lloyd-batch-size must be >= 1")
    if args.birch_max_cf < 2:
        raise SystemExit("--birch-max-cf must be >= 2")
    if not args.birch_threshold_multipliers or any(
        float(b) <= float(a) for a, b in zip(args.birch_threshold_multipliers, args.birch_threshold_multipliers[1:])
    ):
        raise SystemExit("--birch-threshold-multipliers must be a non-empty, strictly increasing, unique list")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "raw_runs.csv"
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")
    if raw_path.exists() and args.overwrite:
        raw_path.unlink()
    elif raw_path.exists() and not args.resume:
        raise SystemExit(f"{raw_path} already exists. Choose another --output-dir, pass --resume, or use --overwrite deliberately.")
    elif args.resume and not raw_path.exists():
        raise SystemExit("--resume requested but raw_runs.csv does not exist")

    all_methods = [
        "APMK-Ward-ratio2", "APMK-Ward-ratio5", "APMK-Lloyd-ratio2", "APMK-Lloyd-ratio5",
        "APMK-Adaptive-ratio2", "APMK-Adaptive-ratio5",
        "APMK-LloydMatched-ratio2", "APMK-LloydMatched-ratio5",
        "KMeans-n_init1", "KMeans-n_init10", "MiniBatchKMeans",
        "BIRCH-native", "BIRCH-PredictCF-Ward", "BIRCH-PredictCF-Ward-Lloyd",
    ]
    methods = [m for m in all_methods if not (args.only_baselines and m.startswith("APMK-"))]
    adapter = None if args.only_baselines else load_apmk_adapter(args.apmk_adapter)

    datasets = build_synthetic_datasets(args)
    if "real" in args.blocks:
        datasets.extend(load_real_datasets(args.cache_dir, include_full_covertype=args.include_full_covertype))
    if not datasets:
        raise SystemExit("No datasets selected")

    manifest = {
        "protocol_version": PROTOCOL_VERSION, "driver_version": DRIVER_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "command_line": sys.argv, "blocks": args.blocks,
        "configuration": {
            "synthetic_n": args.synthetic_n, "scale_n": args.scale_n,
            "main_data_seeds": args.main_data_seeds, "dim_data_seeds": args.dim_data_seeds,
            "control_data_seeds": args.control_data_seeds, "scale_data_seeds": args.scale_data_seeds,
            "run_seeds": args.run_seeds, "birch_threshold_multipliers": args.birch_threshold_multipliers,
            "birch_max_cf": args.birch_max_cf, "apmk_builder_max_iter": args.apmk_builder_max_iter,
            "apmk_lloyd_max_iter": args.apmk_lloyd_max_iter, "apmk_lloyd_tol": args.apmk_lloyd_tol,
            "apmk_adaptive_max_iter": args.apmk_adaptive_max_iter, "apmk_adaptive_tol": args.apmk_adaptive_tol,
            "apmk_matched_lloyd_batch_size": args.apmk_matched_lloyd_batch_size,
            "methods": methods,
            "diagnostic_reference_methods": ["APMK-LloydMatched-ratio2", "APMK-LloydMatched-ratio5"],
            "silhouette_sample_size": 2000,
            "include_full_covertype": args.include_full_covertype, "no_warmup": args.no_warmup,
            "require_clean_git": args.require_clean_git,
            "apmk_adapter": args.apmk_adapter,
        },
        "environment": environment_info(), "source_provenance": source_provenance(adapter), "datasets": [],
    }
    provenance = manifest["source_provenance"]
    if args.require_clean_git:
        if not provenance.get("git_commit"):
            raise SystemExit("--require-clean-git requires this project to be inside a Git repository with at least one commit")
        if provenance.get("git_dirty") is not False:
            raise SystemExit("--require-clean-git requires a clean Git working tree (including no untracked files)")
    else:
        if not provenance.get("git_commit"):
            warnings.warn("No Git commit detected; source SHA-256 hashes are recorded, but create a commit before the final confirmatory campaign.")
        elif provenance.get("git_dirty"):
            warnings.warn("Git working tree is dirty; this run is traceable by SHA-256 hashes but not tied to a clean commit.")

    manifest_path = args.output_dir / "manifest.json"
    if args.resume:
        if not manifest_path.exists():
            raise SystemExit("Cannot resume: manifest.json is missing")
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous_manifest.get("configuration") != manifest.get("configuration"):
            raise SystemExit("Cannot resume: benchmark configuration differs from existing manifest")
        if previous_manifest.get("source_provenance") != manifest.get("source_provenance"):
            raise SystemExit("Cannot resume: source code or git revision differs from existing manifest")
        version_keys = ["python", "platform", "numpy", "pandas", "scipy", "scikit_learn", "threadpoolctl", "driver_version"]
        old_env, new_env = previous_manifest.get("environment", {}), manifest.get("environment", {})
        mismatches = [key for key in version_keys if old_env.get(key) != new_env.get(key)]
        if mismatches:
            raise SystemExit("Cannot resume: environment changed for " + ", ".join(mismatches))
        manifest = previous_manifest
    env_path = args.output_dir / "environment.txt"
    env_path.write_text(json.dumps(manifest["environment"], indent=2), encoding="utf-8")
    _write_json(manifest_path, manifest)

    completed: set[tuple[str, str, int]] = set()
    if args.resume:
        existing = pd.read_csv(raw_path)
        completed = {(str(r.dataset_id), str(r.method), int(r.run_seed)) for r in existing.itertuples()}
        print(f"Resume: {len(completed)} ejecuciones ya registradas; se omitirán.")

    print(f"Datasets: {len(datasets)} | Methods: {len(methods)} | Run seeds: {len(args.run_seeds)}")
    for dataset_idx, dataset in enumerate(datasets, start=1):
        if not np.all(np.isfinite(dataset.X)):
            raise RuntimeError(f"Dataset {dataset.dataset_id} contains NaN/Inf")
        dataset.X = np.asarray(dataset.X, dtype=np.float64, order="C")
        fingerprint = _fingerprint(dataset.X)
        dmeta = {
            "dataset_id": dataset.dataset_id, "block": dataset.block, "scenario": dataset.scenario,
            "n_samples": dataset.n_samples, "n_features": dataset.n_features,
            "n_clusters": dataset.n_clusters, "data_seed": dataset.data_seed,
            "gamma_actual": dataset.gamma_actual, "fingerprint_sha256": fingerprint,
            "metadata": dataset.metadata,
        }
        manifest["datasets"] = [x for x in manifest["datasets"] if x["dataset_id"] != dataset.dataset_id]
        manifest["datasets"].append(dmeta)
        _write_json(args.output_dir / "manifest.json", manifest)
        sil_idx = make_silhouette_indices(dataset.dataset_id, dataset.n_samples)
        print(f"[{dataset_idx}/{len(datasets)}] {dataset.dataset_id}: X={dataset.X.shape}, K={dataset.n_clusters}")
        if not args.no_warmup:
            warmup_methods(dataset.X, dataset.n_clusters, methods, args, adapter)
        dataset_run_seeds = args.run_seeds[:1] if dataset.scenario == "covertype_full" else args.run_seeds
        for run_seed in dataset_run_seeds:
            pending_rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            labels_by_method: dict[str, np.ndarray] = {}
            for method in methods:
                key = (dataset.dataset_id, method, int(run_seed))
                if key in completed:
                    continue
                row_result = run_method(dataset, method, run_seed, args, adapter, sil_idx)
                labels_out = row_result.pop("_labels", None)
                if labels_out is not None:
                    labels_by_method[method] = np.asarray(labels_out)
                row = {
                    "dataset_id": dataset.dataset_id, "block": dataset.block, "scenario": dataset.scenario,
                    "n_samples": dataset.n_samples, "n_features": dataset.n_features,
                    "n_clusters": dataset.n_clusters, "data_seed": dataset.data_seed,
                    "run_seed": run_seed,
                    "run_seed_role": "deterministic_timing_repeat" if method.startswith("BIRCH") else "random_state",
                    "method": method,
                    "method_role": "diagnostic_reference" if method.startswith("APMK-LloydMatched-") else "primary",
                    "gamma_actual": dataset.gamma_actual,
                    "dataset_fingerprint": fingerprint, "adaptive_vs_lloyd_partition_ari": np.nan,
                    "adaptive_vs_lloyd_same_partition": np.nan,
                    "adaptive_vs_matched_lloyd_partition_ari": np.nan,
                    "adaptive_vs_matched_lloyd_same_partition": np.nan, **row_result,
                }
                pending_rows.append((method, row_result, row))
            # Direct same-seed partition checks: sklearn Lloyd and the matched
            # full-point Lloyd reference use the exact same Ward initialization.
            for ratio in (2, 5):
                adaptive_name = f"APMK-Adaptive-ratio{ratio}"
                if adaptive_name not in labels_by_method:
                    continue
                adaptive_labels = labels_by_method[adaptive_name]
                for reference_name, ari_field, same_field in (
                    (f"APMK-Lloyd-ratio{ratio}", "adaptive_vs_lloyd_partition_ari",
                     "adaptive_vs_lloyd_same_partition"),
                    (f"APMK-LloydMatched-ratio{ratio}", "adaptive_vs_matched_lloyd_partition_ari",
                     "adaptive_vs_matched_lloyd_same_partition"),
                ):
                    if reference_name not in labels_by_method:
                        continue
                    reference_labels = labels_by_method[reference_name]
                    pair_ari = float(adjusted_rand_score(reference_labels, adaptive_labels))
                    same_partition = partition_fingerprint(reference_labels) == partition_fingerprint(adaptive_labels)
                    for method, row_result, row in pending_rows:
                        if method == adaptive_name:
                            row[ari_field] = pair_ari
                            row[same_field] = same_partition
            for method, row_result, row in pending_rows:
                append_csv_row(raw_path, row, RAW_FIELDS + ["threshold_attempts"])
                completed.add((dataset.dataset_id, method, int(run_seed)))
                print(f"  {method:34s} seed={run_seed}: {row_result['status']} "
                      f"time={row_result.get('fit_pipeline_seconds', np.nan):.3f}s "
                      f"ARI={row_result.get('ari', np.nan):.4f}")
    analyze_results(args.output_dir)
    print(f"Completed. Results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
