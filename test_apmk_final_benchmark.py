import argparse
import numpy as np

import apmk_final_benchmark as bench


def test_gaussian_generator_hits_target_gamma_and_balances_sizes():
    ds = bench.make_gaussian_dataset(1003, 2, 8, 11, "spherical_separated")
    assert ds.X.shape == (1003, 2)
    assert ds.y.shape == (1003,)
    assert abs(ds.gamma_actual - 4.0) < 1e-10
    _, counts = np.unique(ds.y, return_counts=True)
    assert counts.max() - counts.min() <= 1


def test_anisotropic_covariance_condition_number():
    ds = bench.make_gaussian_dataset(1000, 10, 8, 21, "anisotropic_separated")
    for cov in ds.metadata["covariances"]:
        vals = np.linalg.eigvalsh(np.asarray(cov))
        assert np.isclose(vals.max() / vals.min(), 10.0, rtol=1e-9)
        assert np.isclose(vals.max(), 1.0, rtol=1e-9)


def test_predict_cf_statistics_and_conservative_radius():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(loc=(-2, 0), scale=0.2, size=(50, 2)),
                   rng.normal(loc=(2, 0), scale=0.3, size=(70, 2))])
    ids = np.repeat([4, 9], [50, 70])
    stats = bench.reconstruct_predict_cf_stats(X, ids)
    assert stats["weights"].sum() == len(X)
    assert np.all(stats["radii"] >= 0)
    for j in range(2):
        assert np.allclose(stats["linear_sums"][:, j].sum(), X[:, j].sum())
    for i in range(2):
        member = X[ids == stats["unique_ids"][i]]
        radius_exact = np.max(np.linalg.norm(member - stats["centers"][i], axis=1))
        assert stats["radii"][i] + 1e-12 >= radius_exact
        direct_sse = np.sum((member - stats["centers"][i]) ** 2)
        assert np.isclose(stats["sses"][i], direct_sse, rtol=1e-10, atol=1e-10)


def test_weighted_ward_outputs_k_nonempty_groups():
    centers = np.array([[-5.0, 0], [-4.8, 0.1], [0, 0], [0.1, 0.1], [5, 0], [5.1, 0.2]])
    weights = np.array([10, 12, 9, 8, 11, 10], dtype=float)
    labels, out_centers = bench.weighted_ward_from_cf(weights, centers, 3)
    assert labels.shape == (6,)
    assert len(np.unique(labels)) == 3
    assert out_centers.shape == (3, 2)
    merged_labels, merged_center = bench.weighted_ward_from_cf(weights[:2], centers[:2], 1)
    expected = np.average(centers[:2], axis=0, weights=weights[:2])
    assert np.array_equal(merged_labels, np.zeros(2, dtype=np.int32))
    assert np.allclose(merged_center[0], expected)


def test_birch_predictcf_ward_lloyd_pipeline():
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(loc=(-4, 0), scale=0.5, size=(100, 2)),
                   rng.normal(loc=(0, 4), scale=0.5, size=(100, 2)),
                   rng.normal(loc=(4, 0), scale=0.5, size=(100, 2))]).astype(float)
    y = np.repeat(np.arange(3), 100)
    ds = bench.Dataset("birch_smoke", "test", "separated", X, y, 3, 7)
    args = argparse.Namespace(birch_threshold_multipliers=[0.25, 0.5, 1.0], birch_max_cf=800,
                              apmk_builder_max_iter=3)
    idx = np.arange(min(len(X), 100))
    for method in ["BIRCH-native", "BIRCH-PredictCF-Ward", "BIRCH-PredictCF-Ward-Lloyd"]:
        out = bench.run_method(ds, method, 42, args, None, idx)
        assert out["status"] == "ok", out
        assert out["n_labels"] == 3
        assert out["fit_pipeline_seconds"] > 0
        assert out["n_predicted_cf"] >= 3
        assert out["n_stored_cf"] >= out["n_predicted_cf"]
        assert len(out["threshold_attempts"]) == 3
        assert sum(bool(a["selected"]) for a in out["threshold_attempts"]) == 1


def test_birch_cf_cap_uses_stored_centers_not_only_predict_ids(monkeypatch):
    class FakeBirch:
        def __init__(self, threshold, n_clusters=None):
            self.threshold = threshold
            self.n_clusters = n_clusters

        def fit(self, X):
            # Six stored CF centroids, but Birch.predict only returns IDs 0,1,2.
            self.subcluster_centers_ = np.arange(12, dtype=float).reshape(6, 2)
            return self

        def predict(self, X):
            return np.resize(np.array([0, 1, 2], dtype=np.int64), len(X))

    monkeypatch.setattr(bench, "Birch", FakeBirch)
    X = np.arange(20, dtype=float).reshape(10, 2)
    model, pred, mult, threshold, elapsed, attempts, feasible_count, selected_index = bench.select_birch_model(
        X, k=2, threshold_multipliers=[1.0], max_cf=4
    )
    assert model is None
    assert pred is None
    assert attempts[0]["n_predicted_cf"] == 3
    assert attempts[0]["n_stored_cf"] == 6
    assert attempts[0]["selected"] is False
    assert attempts[0]["status"] == "above_stored_cf_cap"
    assert feasible_count == 0
    assert selected_index is None




def test_birch_evaluates_entire_grid_but_selects_first_feasible(monkeypatch):
    class FakeBirch:
        def __init__(self, threshold, n_clusters=None):
            self.threshold = threshold
            self.n_clusters = n_clusters

        def fit(self, X):
            # X has d=2, so threshold / sqrt(2) is the multiplier.
            mult = round(self.threshold / np.sqrt(2.0), 2)
            stored = {0.75: 7, 1.00: 5, 1.25: 4}[mult]
            self.subcluster_centers_ = np.arange(stored * 2, dtype=float).reshape(stored, 2)
            return self

        def predict(self, X):
            mult = round(self.threshold / np.sqrt(2.0), 2)
            predicted = {0.75: 6, 1.00: 5, 1.25: 4}[mult]
            return np.resize(np.arange(predicted, dtype=np.int64), len(X))

    monkeypatch.setattr(bench, "Birch", FakeBirch)
    X = np.arange(40, dtype=float).reshape(20, 2)
    model, pred, mult, threshold, elapsed, attempts, feasible_count, selected_index = bench.select_birch_model(
        X, k=3, threshold_multipliers=[0.75, 1.0, 1.25], max_cf=5
    )
    assert model is not None
    assert len(attempts) == 3
    assert feasible_count == 2
    assert selected_index == 1
    assert mult == 1.0
    assert np.isclose(threshold, np.sqrt(2.0))
    assert len(model.subcluster_centers_) == 5
    assert len(np.unique(pred)) == 5
    assert [x["status"] for x in attempts] == [
        "above_stored_cf_cap", "selected", "feasible_not_selected"
    ]
    assert [x["selected"] for x in attempts] == [False, True, False]
    assert all(x["feasible"] == (x["status"] in {"selected", "feasible_not_selected"}) for x in attempts)
    assert elapsed >= sum(x["fit_predict_seconds"] for x in attempts) * 0.999


def test_birch_threshold_grid_requires_strict_ascending_order():
    X = np.arange(20, dtype=float).reshape(10, 2)
    import pytest
    with pytest.raises(ValueError, match="strictly increasing"):
        bench.select_birch_model(X, k=2, threshold_multipliers=[1.0, 0.75], max_cf=800)


def test_holm_adjustment_is_monotonic_and_bounded():
    got = bench.holm_adjust([0.01, 0.04, 0.03, 0.2])
    assert np.all((got >= 0) & (got <= 1))
    assert np.isclose(got[0], 0.04)
    assert np.isclose(got[1], 0.09)
    assert np.isclose(got[2], 0.09)
    assert np.isclose(got[3], 0.2)


def test_bootstrap_median_ci_is_reproducible():
    d = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    a = bench.bootstrap_median_ci(d, n_boot=1000, seed=99)
    b = bench.bootstrap_median_ci(d, n_boot=1000, seed=99)
    assert a == b


def test_apmk_adapter_contract_is_invoked_and_diagnostics_are_recorded():
    from sklearn.cluster import KMeans

    class DummyAdapter:
        def run_apmk(self, *, X, n_clusters, variant, micro_ratio, random_state, builder_max_iter, **kwargs):
            assert variant == "lloyd"
            assert micro_ratio == 2
            labels = KMeans(n_clusters=n_clusters, n_init=1, random_state=random_state).fit_predict(X)
            return {"labels": labels, "n_iter": 7, "distance_evaluations": 1234,
                    "certified_fraction": 0.0, "fallback_fraction": 1.0}

    rng = np.random.default_rng(13)
    X = np.vstack([rng.normal(loc=(-3, 0), size=(80, 2)),
                   rng.normal(loc=(3, 0), size=(80, 2))]).astype(float)
    y = np.repeat([0, 1], 80)
    ds = bench.Dataset("adapter_smoke", "test", "separated", X, y, 2, 13)
    args = argparse.Namespace(apmk_builder_max_iter=3)
    out = bench.run_method(ds, "APMK-Lloyd-ratio2", 42, args, DummyAdapter(), np.arange(80))
    assert out["status"] == "ok", out
    assert out["n_iterations"] == 7
    assert out["distance_evaluations"] == 1234
    assert out["certified_fraction"] == 0.0
    assert out["fallback_fraction"] == 1.0
    assert len(out["partition_fingerprint"]) == 64


def test_matched_lloyd_method_is_routed_to_adapter():
    from sklearn.cluster import KMeans

    class DummyAdapter:
        def run_apmk(self, *, X, n_clusters, variant, micro_ratio, random_state, builder_max_iter, **kwargs):
            assert variant == "lloyd_matched"
            labels = KMeans(n_clusters=n_clusters, n_init=1, random_state=random_state).fit_predict(X)
            return {"labels": labels, "n_iter": 4, "distance_evaluations": len(X) * n_clusters * 4,
                    "lloyd_equivalent_distance_evaluations": len(X) * n_clusters * 4,
                    "matched_lloyd_converged": True}

    rng = np.random.default_rng(13)
    X = np.vstack([rng.normal(loc=(-3, 0), size=(80, 2)),
                   rng.normal(loc=(3, 0), size=(80, 2))]).astype(float)
    ds = bench.Dataset("matched_smoke", "test", "separated", X, np.repeat([0, 1], 80), 2, 13)
    args = argparse.Namespace(apmk_builder_max_iter=3)
    out = bench.run_method(ds, "APMK-LloydMatched-ratio2", 42, args, DummyAdapter(), np.arange(80))
    assert out["status"] == "ok", out
    assert out["distance_evaluations"] == 160 * 2 * 4


def test_analysis_creates_confirmatory_statistics_and_adaptive_partition_report(tmp_path):
    rows = []
    for seed in range(10):
        dataset_id = f"synthetic_separated_{seed}"
        shared_hash = f"partition_{seed}"
        scores = {
            "APMK-Lloyd-ratio2": (0.96 + seed * 0.0001, 0.20),
            "APMK-Adaptive-ratio2": (0.96 + seed * 0.0001, 0.19),
            "APMK-LloydMatched-ratio2": (0.96 + seed * 0.0001, 0.21),
            "KMeans-n_init10": (0.92 + seed * 0.0001, 0.35),
            "BIRCH-PredictCF-Ward-Lloyd": (0.95 + seed * 0.0001, 0.26),
        }
        for method, (ari, seconds) in scores.items():
            rows.append({
                "dataset_id": dataset_id, "block": "synthetic_main", "scenario": "spherical_separated",
                "n_samples": 20000, "n_features": 2, "n_clusters": 32, "data_seed": 1100 + seed,
                "run_seed": 42, "method": method,
                "method_role": "diagnostic_reference" if "LloydMatched" in method else "primary",
                "status": "ok", "fit_pipeline_seconds": seconds,
                "stage_fit_seconds": seconds, "birch_selection_seconds": 0.0, "ari": ari,
                "ami": ari, "homogeneity": ari, "completeness": ari, "v_measure": ari,
                "sse": 1000.0 - 10 * (ari - 0.9), "silhouette_sampled": 0.5,
                "calinski_harabasz": 100.0, "davies_bouldin": 0.5, "n_labels": 32,
                "cluster_size_min": 500, "cluster_size_median": 625, "cluster_size_max": 800,
                "cluster_size_cv": 0.1, "throughput_points_per_second": 20000 / seconds,
                "rss_peak_delta_mb": 5.0, "n_iterations": 10, "distance_evaluations": 10000,
                "certified_fraction": 0.7 if "Adaptive" in method else 0.0,
                "fallback_fraction": 0.3 if "Adaptive" in method else 1.0,
                "partition_fingerprint": shared_hash if method.startswith("APMK-") else f"other_{seed}_{method}",
                "threshold_attempts": "",
            })
    pd_path = tmp_path / "raw_runs.csv"
    import pandas as pd
    pd.DataFrame(rows).to_csv(pd_path, index=False)
    bench.analyze_results(tmp_path)
    paired = pd.read_csv(tmp_path / "paired_effects.csv")
    confirm = paired[paired["confirmatory"] == True]
    assert len(confirm) == 4
    assert "ci95_median_speedup_low" in paired.columns
    assert "efficiency_criterion" in paired.columns
    adaptive = pd.read_csv(tmp_path / "adaptive_partition_comparison.csv")
    assert len(adaptive) == 10
    assert adaptive["same_partition_exact"].all()
    assert (adaptive["partition_ari"] == 1.0).all()
    assert adaptive["matched_lloyd_same_partition_exact"].all()
    assert (adaptive["adaptive_vs_matched_lloyd_partition_ari"] == 1.0).all()
    assert not paired["method"].str.contains("LloydMatched", na=False).any()
    friedman = pd.read_csv(tmp_path / "friedman_by_condition.csv")
    assert not friedman["methods"].str.contains("LloydMatched", na=False).any()
    assert (tmp_path / "friedman_by_condition.csv").exists()
