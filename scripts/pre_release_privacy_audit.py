#!/usr/bin/env python3
"""Audit files that Git would include, looking for personal or machine-specific data.

Unlike a broad recursive grep, this scanner respects .gitignore by obtaining the
candidate file list from `git ls-files --cached --others --exclude-standard`.
It does not flag generic source references such as /proc/cpuinfo; it flags actual
home-directory paths, local identifiers, machine inventory values, and snapshots.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

TEXT_SUFFIXES = {
    ".md", ".txt", ".py", ".toml", ".yml", ".yaml", ".cff", ".tex",
    ".bib", ".csv", ".json", ".ini", ".cfg", ".log",
}

# Patterns target actual identifying values, not generic references in source code.
PATTERNS: dict[str, re.Pattern[str]] = {
    "absolute POSIX home path": re.compile(
        r"(?<![A-Za-z0-9_.:/#!-])/(?:home|Users)/[^/\s\"'<>]+(?:/[^\s\"'<>]*)?"
    ),
    "absolute Windows user path": re.compile(
        r"\b[A-Za-z]:\\Users\\[^\\\s]+(?:\\[^\s\"'<>]*)?"
    ),
    "email address": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    "machine-specific identifier/value": re.compile(
        r"(?im)^\s*[\"']?(?:hostname|host_name|computer_name|machine_id|machine_uuid|"
        r"mac_address|serial_number|cpu_model|processor_model|cpu_brand|hardware_model|"
        r"os_release|distribution_release|kernel_release)[\"']?\s*[:,=]\s*[\"']?"
        r"[^\s,}\"']+"
    ),
    "Fedora distribution reference": re.compile(r"\bFedora(?:\s+Linux)?\b", re.I),
    "private IPv4 address": re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    ),
}

SENSITIVE_SNAPSHOT_NAMES = {
    "environment.txt", "environment.json", "machine_info.json",
    "system_info.txt", "hardware_inventory.txt",
}
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".svg", ".zip", ".gz"}


def git_candidate_files(root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rels = [Path(p.decode("utf-8", "surrogateescape")) for p in proc.stdout.split(b"\0") if p]
    return [root / p for p in rels]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()

    try:
        files = git_candidate_files(root)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"ERROR: cannot obtain Git candidate files: {exc}", file=sys.stderr)
        return 2

    findings: list[tuple[Path, int, str, str]] = []
    for path in files:
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.as_posix() == "scripts/pre_release_privacy_audit.py":
            continue
        if path.name.lower() in SENSITIVE_SNAPSHOT_NAMES:
            findings.append((rel, 1, "machine environment snapshot file", path.name))
            continue
        if path.suffix.lower() in SKIP_SUFFIXES or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(content):
                line = content.count("\n", 0, match.start()) + 1
                findings.append((rel, line, label, match.group(0)))

    # Data archives named results.zip are not release artifacts and must stay outside Git.
    if any(p.name.lower() == "results.zip" for p in files):
        findings.append((Path("results.zip"), 1, "raw benchmark archive must remain private", "results.zip"))

    if findings:
        print("PRIVACY AUDIT FAILED: inspect these candidate release files:")
        for rel, line, label, fragment in findings:
            print(f"{rel}:{line}: {label}: {fragment}")
        return 1

    print(f"Privacy audit passed: {len(files)} Git candidate files scanned; ignored files excluded.")
    print("No configured personal or machine-specific data patterns were found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
