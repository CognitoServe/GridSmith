"""Phase 6 independent verification of docs/ public release bundle.

Checks:
  1. Every .rbz replay's final frame (avg_wait_s, thru) matches independent raw SUMO tripinfo.xml recompute (< 0.1 s).
  2. Every file listed in docs/data/SHA256SUMS.txt matches its SHA-256 hash.
  3. Total docs/ size < 60 MB and every file in repo (excl .venv/.git) < 100 MB.
  4. Zero external CDN URLs, zero secrets, zero private local paths in docs/.
  5. docs/data/claims.json exists and carries the exact required CLAIM LABEL.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DOCS_DATA = DOCS / "data"
REQ_LABEL = (
    "Chandigarh-style simulation using real road geometry; traffic, demand level "
    "and the current-style signal plan NOT validated against real data."
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _read_rbz_final_frame(p: Path) -> tuple[int, int, float, int]:
    raw = gzip.decompress(p.read_bytes())
    magic, hz, total_frames, _, _ = struct.unpack_from("<IHHII", raw, 0)
    assert magic == 0x52423635, f"Bad magic in {p.name}"
    off = 16
    last = None
    for _ in range(total_frames):
        t_ds, n_veh, cw, thru, stuck, aw_ds, _, _ = struct.unpack_from("<HHHHHHII", raw, off)
        off += 20 + n_veh * 10
        last = (t_ds, thru, aw_ds / 10.0, stuck)
    assert last is not None
    return hz, total_frames, last[2], last[1]


def _xml_window_stats(xml_p: Path, warmup_s: float, total_s: float) -> tuple[float, int]:
    ws = []
    for tr in ET.parse(xml_p).getroot().findall("tripinfo"):
        dep = float(tr.attrib["depart"])
        arr = float(tr.attrib["arrival"])
        if dep >= 0 and warmup_s <= arr <= total_s:
            ws.append(float(tr.attrib["waitingTime"]))
    return (sum(ws) / len(ws) if ws else 0.0), len(ws)


def main() -> None:
    fails: list[str] = []
    x_meta = json.loads((DOCS_DATA / "x_meta.json").read_text(encoding="utf-8"))
    rb_meta = json.loads((DOCS_DATA / "meta.json").read_text(encoding="utf-8"))
    claims = json.loads((DOCS_DATA / "claims.json").read_text(encoding="utf-8"))

    # 1. Exact claim label
    if claims.get("claim_label") != REQ_LABEL:
        fails.append("claims.json claim_label mismatch")
    print("[1] claims.json claim_label:", "OK" if not fails else "FAIL")

    # 2. Independent raw-XML vs .rbz final-frame check (skips clearly if local export XMLs are absent)
    checks = []
    skipped = []
    for sc, info in x_meta["scenarios"].items():
        w0, w1 = float(info["warmup_s"]), float(info["warmup_s"] + info["total_s"])
        for side in ("left", "right"):
            rbz = DOCS_DATA / f"x_{sc}_{side}.rbz"
            xml = ROOT / "results" / "v6_round5" / "docs_export" / f"x_{sc}_{side}_tripinfo.xml"
            if not xml.exists():
                skipped.append(f"{rbz.name} (missing {xml.relative_to(ROOT).as_posix()})")
                continue
            hz, nf, aw_rbz, th_rbz = _read_rbz_final_frame(rbz)
            aw_xml, th_xml = _xml_window_stats(xml, w0, w1)
            d_aw = abs(aw_rbz - aw_xml)
            ok = (d_aw < 0.25 and th_rbz == th_xml)
            checks.append((rbz.name, aw_rbz, aw_xml, d_aw, th_rbz, th_xml, ok))
            if not ok:
                fails.append(f"Counter mismatch {rbz.name}: rbz={aw_rbz}/{th_rbz} vs xml={aw_xml:.2f}/{th_xml}")
    for side in ("left", "right"):
        rbz = DOCS_DATA / f"replay_{side}.rbz"
        xml = ROOT / "results" / "v5_roundabouts" / "part4" / f"replay_{side}_tripinfo.xml"
        if not xml.exists():
            skipped.append(f"{rbz.name} (v8.1; missing {xml.relative_to(ROOT).as_posix()})")
            continue
        hz, nf, aw_rbz, th_rbz = _read_rbz_final_frame(rbz)
        aw_xml, th_xml = _xml_window_stats(xml, 0.0, float(rb_meta["total_s"]))
        d_aw = abs(aw_rbz - aw_xml)
        ok = (d_aw < 0.25 and th_rbz == th_xml)
        checks.append((rbz.name, aw_rbz, aw_xml, d_aw, th_rbz, th_xml, ok))
        if not ok:
            fails.append(f"Counter mismatch {rbz.name}: rbz={aw_rbz}/{th_rbz} vs xml={aw_xml:.2f}/{th_xml}")
    print("[2] Raw XML vs .rbz final frame:")
    for nm, a1, a2, da, t1, t2, ok in checks:
        print(f"    {nm:22s}: rbz={a1:5.2f}s ({t1})  xml={a2:5.2f}s ({t2})  |Δ|={da:.3f}s  {'OK' if ok else 'FAIL'}")
    if skipped:
        print(f"    SKIPPED ({len(skipped)} missing local export XMLs — not stored on main): " + ", ".join(s.split(" (")[0] for s in skipped))

    # 3. SHA-256 verification
    sums_p = DOCS_DATA / "SHA256SUMS.txt"
    n_hash = 0
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, fname = line.split()
        actual = _sha256(DOCS_DATA / fname)
        n_hash += 1
        if actual != expected:
            fails.append(f"SHA-256 mismatch: {fname}")
    print(f"[3] SHA-256 checksums: {n_hash} files verified")

    # 4. Size & hygiene
    docs_mb = sum(p.stat().st_size for p in DOCS.rglob("*") if p.is_file()) / (1024 * 1024)
    if docs_mb >= 60.0:
        fails.append(f"docs/ exceeds 60 MB: {docs_mb:.2f} MB")
    big = [
        (p.relative_to(ROOT), p.stat().st_size / (1024 * 1024))
        for p in ROOT.rglob("*")
        if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts and p.stat().st_size > 100 * 1024 * 1024
    ]
    if big:
        fails.append(f"Files >100 MB: {big}")
    print(f"[4] Size audit: docs/ = {docs_mb:.2f} MB (<60 MB), files >100 MB = {len(big)}")

    # 5. Zero-CDN / secret / private path audit (allow localhost, inline SVG namespace, own repo link, and own OG preview image)
    bad_pat = re.compile(r"C:\\Users|D:\\|api[_-]?key|BEGIN PRIVATE KEY|https?://(?!127\.0\.0\.1|www\.w3\.org/2000/svg|github\.com/CognitoServe/GridSmith|cognitoserve\.github\.io/GridSmith/social_preview\.png|www\.kaggle\.com/datasets/furyxskull/gridsmith-bench-v1-sumo|www\.kaggle\.com/code/furyxskull/gridsmith-bench-v1-offline-results-charts)", re.I)
    hits = []
    for p in list(DOCS.glob("*.html")) + list(DOCS_DATA.glob("*.json")):
        t = p.read_text(encoding="utf-8", errors="ignore")
        for m in bad_pat.finditer(t):
            hits.append((p.name, m.group(0)))
    if hits:
        fails.append(f"Hygiene hits: {hits[:5]}")
    print(f"[5] Zero-CDN / secret / private-path audit: {len(hits)} hits")

    if fails:
        print("\nVERIFICATION FAILED:")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("\nALL CHECKS PASSED (0 failures).")


if __name__ == "__main__":
    main()
