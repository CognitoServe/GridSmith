"""Sync README.md dataset slot and docs/data/SHA256SUMS.txt from docs/data/branding.json.

When branding.json["dataset_url"] is "", the README slot contains only comments
(zero visible link, zero badge, zero "coming soon"). When set to a Kaggle URL,
running this script enables the README badge and link in one step.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANDING = ROOT / "docs" / "data" / "branding.json"
SUMS = ROOT / "docs" / "data" / "SHA256SUMS.txt"
README = ROOT / "README.md"

START = "<!-- DATASET_SLOT:START -->"
END = "<!-- DATASET_SLOT:END -->"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    b = json.loads(BRANDING.read_text(encoding="utf-8"))
    url = str(b.get("dataset_url", "")).strip()
    nb_url = str(b.get("notebook_url", "")).strip()

    # 1. Update README.md slot
    rm = README.read_text(encoding="utf-8")
    if START in rm and END in rm:
        if url:
            nb_line = f"\n**Offline notebook (3 charts, zero SUMO needed):** {nb_url}\n" if nb_url else "\n"
            body = (
                f"{START}\n"
                f"[![GridSmith-Bench Dataset](https://img.shields.io/badge/dataset-GridSmith--Bench-ff6a1a.svg)]({url})\n\n"
                f"**Benchmark dataset (GridSmith-Bench v1, simulated):** {url}{nb_line}"
                f"{END}"
            )
        else:
            body = f"{START}\n{END}"
        rm_new = re.sub(rf"{re.escape(START)}.*?{re.escape(END)}", body, rm, flags=re.S)
        README.write_text(rm_new, encoding="utf-8")

    # 2. Refresh branding.json SHA-256 in docs/data/SHA256SUMS.txt
    digest = sha256(BRANDING)
    lines = SUMS.read_text(encoding="utf-8").splitlines()
    out_lines = []
    found = False
    for ln in lines:
        parts = ln.split()
        if len(parts) == 2 and parts[1] == "branding.json":
            out_lines.append(f"{digest}  branding.json")
            found = True
        else:
            out_lines.append(ln)
    if not found:
        out_lines.append(f"{digest}  branding.json")
    SUMS.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Synced dataset_url={url!r} | branding.json sha256={digest[:16]}...")


if __name__ == "__main__":
    main()
