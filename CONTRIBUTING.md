# Contributing

APMK is an alpha research project. Contributions should preserve mathematical
correctness, experimental provenance and the stated scope of the method.

## Before submitting a change

1. Open an issue for a substantial algorithmic or methodological change.
2. Include a minimal deterministic test for numerical or geometric behavior.
3. Run `uv run python -m pytest -q` and `uv run python -m compileall -q .`.
4. Do not tune benchmark parameters after examining the confirmatory outcomes
   and then present the result as confirmatory.
5. Keep data caches, raw run output and environment snapshots outside Git.
6. Never commit personal identifiers, machine details, absolute paths, API
   tokens, private data or local logs.

## Research claims

A pull request that changes the algorithm or benchmark must update the
technical documentation and state which evidence supports any new claim.
Distance-operation counts must be distinguished from end-to-end runtime.
Negative controls and non-convex limitations must remain visible.
