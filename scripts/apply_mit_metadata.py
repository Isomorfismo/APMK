#!/usr/bin/env python3
"""Add the MIT badge and license section to the existing full README."""
from __future__ import annotations
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
readme = root / "README.md"
if not readme.is_file():
    raise SystemExit("README.md was not found. Run this script from the project root.")
text = readme.read_text(encoding="utf-8")

badge = '[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)'
if badge not in text:
    lines = text.splitlines()
    # Place the license badge alongside the existing project badges.
    insert_at = next((i for i, line in enumerate(lines) if "Research status" in line and line.lstrip().startswith("[!")), None)
    if insert_at is None:
        insert_at = next((i for i, line in enumerate(lines) if line.startswith("[![Python]")), None)
        if insert_at is None:
            raise SystemExit("Could not locate README badge row; add the MIT badge manually.")
        insert_at += 1
    lines.insert(insert_at, badge)
    text = "\n".join(lines) + "\n"

license_section = "## License\n\nAPMK is distributed under the [MIT License](LICENSE).\n"
lines = text.splitlines()
start = next((i for i, line in enumerate(lines) if line.strip() == "## License"), None)
if start is None:
    text = text.rstrip() + "\n\n" + license_section
else:
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    lines = lines[:start] + license_section.rstrip("\n").splitlines() + [""] + lines[end:]
    text = "\n".join(lines).rstrip() + "\n"

# Remove any stale pending-license reference in the README body.
text = text.replace("[`LICENSE_PENDING.md`](LICENSE_PENDING.md)", "[`LICENSE`](LICENSE)")
readme.write_text(text, encoding="utf-8")
print("Added the MIT badge and license section to the existing README.")
