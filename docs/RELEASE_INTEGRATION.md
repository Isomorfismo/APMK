# Integrating the release assets into the APMK source repository

This directory is a **release-assets overlay**, intended to be merged into the existing APMK source repository. It is not a standalone copy of the optimized APMK production source. The source implementation and benchmark driver already maintained in the project checkout are not recreated or overwritten by this bundle.

1. Back up the current repository and ensure the intended branch is checked out.
2. Extract the overlay and copy its contents into the existing repository root, preserving directories. The new `README.md` is intended to replace the old README; review the `.gitignore` merge so project-specific rules are retained.
3. Keep the existing production modules, benchmark driver and dependency lock unchanged. In particular, do not replace `apmk_step1.py`, `apmk_step10.py`, `apmk_final_adapter.py`, `apmk_final_benchmark.py`, `pyproject.toml`, `uv.lock` or `.python-version`.
4. Run the geometry reference tests and the project's full test suite.
5. Run `python scripts/pre_release_privacy_audit.py .` and inspect the Git diff before committing.
6. Choose a software license before describing the repository as open source.

The only code in `reference/` is a small, testable mathematical reference for the sufficient certificate condition. It is documentation-quality support code, not the optimized implementation.

The public result tables are aggregate CSVs. Original raw logs and machine-specific environment snapshots are not included. Keep any locally retained run data outside the public Git tree unless it has been reviewed and sanitized separately.
