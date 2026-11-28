# Release bundle contents and privacy boundary

This folder is a **release-assets overlay** for the existing APMK source repository. It is not a reconstruction of the production algorithm modules.

## Included

- English project README, citation metadata, contribution/security guidance, and GitHub discovery metadata.
- Four deterministic Python-generated explanatory GIFs and their generator source.
- Static PNG/SVG geometric certificate and benchmark figures.
- Technical algorithm and certificate documentation, reproducibility commands, results, limitations, and audit notes.
- Curated aggregate CSV tables, including dataset-level method medians and aggregate paired-effect summaries.
- A tested, standalone reference implementation of the geometric sufficient condition.
- A six-page LaTeX manuscript source and compiled PDF.
- A privacy-scanning script and CI workflow configuration.

## Explicitly excluded

- Raw execution logs and raw run archives.
- Local environment snapshots, OS/hardware inventories, usernames, hostnames, filesystem paths, and local Git/environment identifiers.
- Per-observation data from the datasets.
- Any private credentials, tokens, keys, or account material.

The aggregate CSVs are research summaries, not private execution logs. The synthetic data seeds and benchmark metrics are retained because they are required to describe and reproduce the study; no personal identity is encoded by those fields.

## Files that must remain from the existing repository

The production APMK implementation and benchmark driver are maintained in the user's existing source tree. This overlay intentionally does not replace `apmk_step1.py`, `apmk_step10.py`, `apmk_final_adapter.py`, `apmk_final_benchmark.py`, `pyproject.toml`, `uv.lock`, or `.python-version`.
