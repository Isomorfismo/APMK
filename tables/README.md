# Public benchmark tables

The CSV files in this directory are curated aggregate outputs for inspection and citation. They are not raw machine logs. Local execution manifests, environment snapshots, host identifiers and absolute paths are deliberately excluded from the public release.

| File | Contents |
|---|---|
| `campaign_coverage.csv` | Dataset/method/run coverage by block and execution-state totals. |
| `confirmatory_contrasts.csv` | Prespecified paired contrasts for the confirmatory condition. |
| `condition_summary_all_blocks.csv` | Condition-level medians and ranges by method. |
| `dataset_level_medians_all_blocks.csv` | Median method metrics per dataset. |
| `paired_effects_all_blocks.csv` | Paired exploratory and confirmatory effects; secondary p-values retain the SciPy-version caveat. |
| `adaptive_summary_by_block_ratio.csv` | Adaptive exact-match diagnostics, certification, distance-operation reduction and end-to-end speedup. |
| `adaptive_partition_comparison_all_blocks.csv` | Full paired Adaptive-vs-Lloyd diagnostic summaries. |
| `birch_threshold_candidates_all_blocks.csv` | Aggregated BIRCH threshold candidate outcomes. |
| `birch_candidate_status_counts.csv` | Counts by BIRCH candidate status. |
| `birch_feasibility_by_dataset_method.csv` | BIRCH feasibility and selected-threshold summaries. |
| `real_dataset_selected_methods.csv` | Selected real-data comparisons. |
| `nonconvex_controls_selected_methods.csv` | Selected `moons` and `circles` results. |
| `dataset_catalog.csv` | Dataset dimensions, scenarios, seeds and preprocessing descriptions. |
| `publication_claims_matrix.csv` | Claims and their evidence status/qualifications. |
| `figure_index.csv` | Figure names and descriptions. |

## Interpretation rules

1. The independent statistical unit is the generated dataset, not each algorithm seed. The five run seeds are summarized within each dataset.
2. The confirmatory claim is restricted to `spherical_separated`, `N=20,000`, `d=2`, `K=32`.
3. A zero or unavailable BIRCH result must not be inferred from missing rows. The Covertype BIRCH cases are marked infeasible under the selected threshold grid.
4. Distance-evaluation reduction is not end-to-end speedup.
5. Real-data results are descriptive fixed-dataset comparisons.
6. Exploratory p-values require revalidation under the locked SciPy 1.18.1 environment.
