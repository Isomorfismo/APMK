# APMK v1.0.4 — Smoke-test audit

## Purpose

Integration check of the v1.0.4 benchmark driver against the user's original `apmk_step1.py` and `apmk_step10.py`. This is a software/integration smoke test, not the confirmatory benchmark and not publication-grade statistical evidence.

## Configuration

- Driver: APMK Final Benchmark Driver v1.0.4
- Block: `main`
- Synthetic sample size: 3,000
- Feature count: 2
- Data seed: 1101
- Algorithm run seed: 42
- Microcluster ratios: 2 and 5
- APMK builder maximum iterations: 3
- BIRCH threshold multipliers: 0.75, 1.0, 1.25, 1.5, 1.75, 2.0
- BIRCH CF cap: 800
- Warmup: disabled
- Git commit: absent at execution time; the driver emitted the expected warning. Source changes should be committed before the confirmatory campaign.

## Execution integrity

- Python compilation: passed.
- Pytest: 15 passed in 2.09 seconds.
- Synthetic datasets: 6 (three scenarios × K in {8, 32}).
- Raw run records: 84.
- Successful records: 84.
- Failed records: 0.
- Skipped records: 0.
- Primary-method records: 72 (12 primary methods × 6 datasets).
- Diagnostic-reference records: 12 (2 LloydMatched references × 6 datasets).

All 14 methods completed successfully on all six smoke-test datasets.

## BIRCH threshold-grid audit

The workbook contains 108 threshold-attempt rows:

- 6 datasets × 3 BIRCH pipelines × 6 candidates = 108 attempts.
- All 18 dataset/pipeline groups contain exactly the six configured multipliers.
- Status counts: 18 selected, 75 feasible but not selected, 15 below predicted-CF count K.
- Exactly one threshold was selected per dataset/pipeline group.
- The selected multiplier was 0.75 in all 18 groups under the predeclared first-feasible rule.
- Stored CF count range: 7–172.
- Predicted CF count range: 7–172.
- All CF counts remained below the cap of 800.

The BIRCH pipeline time decomposition was verified for all 18 BIRCH result rows:

`fit_pipeline_seconds == birch_selection_seconds + stage_fit_seconds`

The maximum absolute arithmetic discrepancy was 0.0 seconds in the exported workbook. Therefore the full six-candidate threshold search is included in the reported BIRCH pipeline time.

## Adaptive/LloydMatched diagnostic

There are 12 comparisons (6 datasets × 2 ratios):

- Exact partition matches: 12/12.
- ARI between Adaptive and LloydMatched partitions: 1.0 for all 12.
- Maximum recorded LloydMatched center shift: approximately 1.423e-13.
- Adaptive vs. scikit-learn Lloyd exact partition matches: 9/12; ARI range approximately 0.998477–1.0.

These results support the implementation-level equivalence diagnostic under matched initialization and stopping conditions. The smoke test has only one data seed and one algorithm seed, so it does not establish generalization or statistical significance.

## Statistical sheets

`paired_effects` and `friedman_by_condition` contain headers only. This is expected: there is only one independent dataset per condition in this smoke test. The five-seed pilot and final campaign are separate experiments; algorithm seeds must not be treated as independent datasets.

## Interpretation and limitations

1. v1.0.4 passes its software integration smoke test against the user's original APMK core.
2. The BIRCH six-threshold candidate grid is now fully recorded and its selection cost is included in BIRCH pipeline time.
3. This smoke test uses N=3,000, one data seed and one run seed. It must not be mixed with the N=30,000, 5×5 pilot or presented as confirmatory evidence.
4. The Git commit warning is expected because no Git commit existed at execution time. Create and record a clean source commit before confirmatory runs.
5. No conclusion of universal superiority is warranted from this smoke test.
