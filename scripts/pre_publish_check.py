#!/usr/bin/env python3
"""Pre-publication gate for the APMK v0.1.0-alpha public repository.

Run from the public, freshly initialized checkout with:
    uv run python scripts/pre_publish_check.py .

This script does not commit, tag, create a remote, or push anything.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def run(args: list[str], *, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, text=True, capture_output=True, check=check)


def fail(message: str) -> None:
    print(f"PRE-PUBLISH CHECK FAILED: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not (root / ".git").exists():
        fail(f"not a Git repository: {root}")
    top = Path(run(["git", "rev-parse", "--show-toplevel"], cwd=root).stdout.strip()).resolve()
    if top != root:
        fail("run this check from the repository root, not a subdirectory")

    # This is intentionally a newly initialized public repository, not a copy
    # of the old private/local commit history.
    branch = run(["git", "branch", "--show-current"], cwd=root).stdout.strip()
    if branch != "main":
        fail(f"expected branch 'main', found {branch!r}")
    count = int(run(["git", "rev-list", "--count", "--all"], cwd=root).stdout.strip())
    if count != 0:
        fail(f"expected an empty public Git history before the first release commit; found {count} commits")

    name = run(["git", "config", "--get", ("user" + "." + "name")], cwd=root, check=False)
    email = run(["git", "config", "--get", ("user" + "." + "email")], cwd=root, check=False)
    if name.returncode or name.stdout.strip() != "Isomorfismo":
        fail("local Git author name must be exactly 'Isomorfismo'")
    author_email = email.stdout.strip()
    if email.returncode or not re.fullmatch(r"[^\s<>]+@users\.noreply\.github\.com", author_email, re.I):
        fail("local Git author email must be the GitHub noreply address; do not use a private email")

    required = [
        "LICENSE", "CITATION.cff", "README.md", "pyproject.toml", "uv.lock",
        ".python-version", "apmk_final_benchmark.py", "apmk_final_adapter.py",
        "apmk_step1.py", "apmk_step10.py", "scripts/pre_release_privacy_audit.py",
    ]
    missing = [item for item in required if not (root / item).is_file()]
    if missing:
        fail("required release files are missing: " + ", ".join(missing))

    if (root / "LICENSE_PENDING.md").exists():
        fail("remove LICENSE_PENDING.md after adding the MIT license")
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in license_text or "Copyright (c) 2026 Isomorfismo" not in license_text:
        fail("LICENSE does not match the agreed MIT license notice")
    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    if not re.search(r'^license:\s*[\"\']?MIT[\"\']?\s*$', citation, re.M):
        fail("CITATION.cff must declare license: MIT")

    # Check ignore rules without creating probe files.
    for probe in ("results/.prepublish-probe", "results.zip", "data_cache/.prepublish-probe"):
        result = run(["git", "check-ignore", "--no-index", "-q", probe], cwd=root, check=False)
        if result.returncode != 0:
            fail(f".gitignore does not exclude {probe}")

    candidates = run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    ).stdout.split("\0")
    forbidden = []
    for item in filter(None, candidates):
        path = item.replace("\\", "/")
        if (path.startswith("results/") or path == "results.zip" or
                path.startswith("data_cache/") or path in {
                    ("environment" + ".txt"), "environment.json", "machine_info.json",
                    "system_info.txt", "hardware_inventory.txt",
                }):
            forbidden.append(path)
    if forbidden:
        fail("private/local artifacts are release candidates: " + ", ".join(forbidden[:20]))

    # Run privacy audit and tests under the already selected uv environment.
    privacy = run([sys.executable, "scripts/pre_release_privacy_audit.py", str(root)], cwd=root, check=False)
    if privacy.stdout:
        print(privacy.stdout, end="")
    if privacy.stderr:
        print(privacy.stderr, end="", file=sys.stderr)
    if privacy.returncode:
        fail("privacy audit returned a non-zero exit status")

    tests = run([sys.executable, "-m", "pytest", "-q"], cwd=root, check=False)
    if tests.stdout:
        print(tests.stdout, end="")
    if tests.stderr:
        print(tests.stderr, end="", file=sys.stderr)
    if tests.returncode:
        fail("pytest returned a non-zero exit status")

    # Existing remotes are deliberately not modified here; they must be checked
    # by the maintainer before a push.
    remotes = run(["git", "remote", "-v"], cwd=root).stdout.strip()
    if remotes:
        print("NOTE: Git remotes are configured; verify they point to the intended empty GitHub repository.")
    print("PRE-PUBLISH CHECK PASSED.")
    print("Verified: empty public history, Isomorfismo + GitHub noreply identity, MIT license, privacy audit, tests, and ignore rules.")
    print("No commit, tag, remote change, or push was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
