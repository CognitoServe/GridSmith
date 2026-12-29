"""Consistency & honesty audit across public docs, charts, dataset_release, notebook, carousel, and video text.

Usage:
  python agents/v10_consistency_audit.py
  python agents/v10_consistency_audit.py --json-out results/audit_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"
REGISTRY_PATH = ROOT / "docs" / "data" / "numbers_registry.json"

FORBIDDEN_PHRASES: list[tuple[str, re.Pattern[str]]] = [
    ("forbidden_not_ai_paren", re.compile(r"\(not AI\)", re.I)),
    ("forbidden_ai_powered", re.compile(r"AI-powered", re.I)),
    ("forbidden_non_ai", re.compile(r"non-AI", re.I)),
    ("forbidden_beats_chandigarh", re.compile(r"beats Chandigarh", re.I)),
    ("forbidden_real_world_savings", re.compile(r"real-world savings", re.I)),
    ("forbidden_28203_subtraction", re.compile(r"(?:exclud\w+|not include|outside|aside from)[^.\n]{0,45}28,?203", re.I)),
]

STALE_RL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("stale_rl_47.62", re.compile(r"\b47\.62\b")),
    ("stale_rl_49.90", re.compile(r"\b49\.90\b")),
    ("stale_rl_51.62", re.compile(r"\b51\.62\b")),
    ("stale_rl_47.55", re.compile(r"\b47\.55\b")),
    ("stale_rl_103.57", re.compile(r"\b103\.57\b")),
    ("stale_rl_84.88", re.compile(r"\b84\.88\b")),
    ("stale_rl_collapses_312", re.compile(r"\[3,\s*1,\s*2\]")),
]

EVENING_WIN_RX = re.compile(
    r"(?:roundabout[^\n]{0,80}(?:normal\s+)?evening|(?:rb|roundabouts?)\s*[-_|/]\s*evening)"
    r"[^\n]{0,120}(?:OAC wins|way better|(?<!\.)\bwins\b)",
    re.I,
)
EVENING_ALLOW_RX = re.compile(r"does not claim an evening win|no evening win|unconfirmed|v5|never say", re.I)

# Numbers that are structural / CSS / layout / units rather than result claims
STRUCTURAL_NUMS: set[float] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 18, 20, 24, 25, 28, 30, 32, 36, 40,
    45, 50, 52, 60, 65, 70, 75, 80, 90, 95, 96, 100, 120, 180, 195, 200, 240, 300, 320, 390,
    600, 627, 630, 1080, 1200, 1350, 1920,
}

NUM_WITH_UNIT_RX = re.compile(
    r"([+\-−]?[\d,]+(?:\.\d+)?)\s*(%|s\b|seeds?\b|days?\b|runs?\b|violations?\b|changes?\b)"
)


@dataclass
class Finding:
    file: str
    line: int
    rule: str
    detail: str


def extract_pdf_text(pdf_path: Path) -> list[tuple[int, str]]:
    """Pure-Python ToUnicode CMap + Tj/TJ extractor for headless Chrome Skia PDFs."""
    data = pdf_path.read_bytes()
    streams = re.findall(rb"stream[\r\n]+(.*?)[\r\n]+endstream", data, re.S)
    cmaps: list[dict[int, str]] = []
    pages: list[str] = []
    for s in streams:
        try:
            dec = zlib.decompress(s).decode("latin1", errors="ignore")
        except Exception:
            continue
        if "beginbfchar" in dec or "beginbfrange" in dec:
            mp: dict[int, str] = {}
            for blk in re.findall(r"beginbfchar(.*?)endbfchar", dec, re.S):
                for src_h, dst_h in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
                    mp[int(src_h, 16)] = bytes.fromhex(dst_h).decode("utf-16-be", errors="ignore")
            for blk in re.findall(r"beginbfrange(.*?)endbfrange", dec, re.S):
                for s_h, e_h, d_h in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
                    st, en, ds = int(s_h, 16), int(e_h, 16), int(d_h, 16)
                    for k in range(st, en + 1):
                        mp[k] = chr(ds + (k - st))
            cmaps.append(mp)
        elif "TJ" in dec or "Tj" in dec:
            pages.append(dec)

    # Merge cmaps cleanly across pages (chrome puts distinct subset maps, later maps may refine glyphs)
    merged: dict[int, str] = {}
    for mp in cmaps:
        merged.update(mp)

    out_pages: list[tuple[int, str]] = []
    # Also check raw ASCII literals / hex strings per page stream
    for idx, pg in enumerate(pages, 1):
        chunks: list[str] = []
        for m in re.finditer(r"<([0-9A-Fa-f]{2,})>\s*Tj|\[(.*?)\]\s*TJ", pg, re.S):
            if m.group(1):
                hx_str = m.group(1)
                for i in range(0, len(hx_str), 2):
                    ch = merged.get(int(hx_str[i:i + 2], 16), "")
                    if ch:
                        chunks.append(ch)
                chunks.append(" ")
            elif m.group(2):
                # Inside [...] TJ, negative kern > ~120 usually indicates an inter-word space in Chrome Skia PDFs; small kerns stay joined.
                tokens = re.findall(r"<([0-9A-Fa-f]+)>|(-?\d+(?:\.\d+)?)", m.group(2))
                for hx_part, num_part in tokens:
                    if num_part:
                        try:
                            if float(num_part) < -110:
                                chunks.append(" ")
                        except ValueError:
                            pass
                    elif hx_part:
                        for i in range(0, len(hx_part), 2):
                            ch = merged.get(int(hx_part[i:i + 2], 16), "")
                            if ch:
                                chunks.append(ch)
                chunks.append(" ")
        out_pages.append((idx, "".join(chunks)))
    return out_pages


def allowed_number_set(claims: dict[str, Any], registry: dict[str, Any]) -> set[float]:
    allowed: set[float] = set(STRUCTURAL_NUMS)
    for ent in registry.get("entries", []):
        v = float(ent["value"])
        allowed.add(v)
        allowed.add(abs(v))
        for a in ent.get("aliases", []):
            av = float(a)
            allowed.add(av)
            allowed.add(abs(av))

    def walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            fv = float(obj)
            allowed.add(fv)
            allowed.add(abs(fv))
            allowed.add(round(fv, 1))
            allowed.add(round(abs(fv), 1))
            allowed.add(round(fv, 2))
            allowed.add(round(abs(fv), 2))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(claims)
    return allowed


def _is_approx_in(val: float, allowed: set[float]) -> bool:
    if val in allowed or abs(val) in allowed:
        return True
    for a in allowed:
        if abs(a - val) <= 0.06 or abs(abs(a) - abs(val)) <= 0.06:
            return True
    return False


def collect_scan_files() -> list[tuple[Path, str]]:
    """Return list of (path, mode) where mode is 'strict', 'archival_phrases_only', or 'data'."""
    files: list[tuple[Path, str]] = []
    public_exact = [
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "CITATION.cff",
        ROOT / "docs" / "RESULTS.md",
        ROOT / "docs" / "USE_THIS_FOR_RESEARCH.md",
        ROOT / "notes" / "RL_EXPLAINER.md",
        ROOT / "notes" / "KAGGLE_UPLOAD_STEPS.md",
    ]
    seen: set[Path] = set()
    for p in public_exact:
        if p.exists():
            files.append((p, "strict"))
            seen.add(p.resolve())

    # All remaining notes/*.md (archival logs: enforce forbidden phrases + no stale active claims; exempt historical v1-v5 raw runs)
    for p in sorted((ROOT / "notes").glob("*.md")):
        if p.resolve() not in seen:
            files.append((p, "archival_phrases_only"))
            seen.add(p.resolve())

    # docs/*.html, docs/assets/*.js, docs/data/*.svg, docs/data/*.json (skip giant coordinate/stat dumps)
    for p in sorted((ROOT / "docs").glob("*.html")):
        files.append((p, "strict"))
    for p in sorted((ROOT / "docs" / "assets").glob("*.js")):
        files.append((p, "strict"))
    for p in sorted((ROOT / "docs" / "data").glob("*.svg")):
        files.append((p, "strict"))
    for p in sorted((ROOT / "docs" / "data").glob("*.json")):
        if p.name in ("network_geom.json", "x_geom.json", "minimap_stats.json"):
            files.append((p, "phrases_only"))
        else:
            files.append((p, "strict"))

    # dataset_release/
    ds_root = ROOT / "dataset_release"
    if ds_root.exists():
        for p in sorted(ds_root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.name in ("runs.csv", "seed_registry.csv") or "trips" in p.parts:
                continue
            if p.suffix in (".md", ".cff", ".csv", ".ipynb", ".json"):
                files.append((p, "strict"))

    # launch_kit/
    lk_root = ROOT / "launch_kit"
    if lk_root.exists():
        for p in sorted(lk_root.rglob("*")):
            if not p.is_file() or "kaggle_upload" in p.parts or "_verify_frames" in p.parts or "SEND_TO_CLAUDE" in p.parts:
                continue
            if p.suffix in (".md", ".html", ".ipynb", ".json"):
                files.append((p, "strict"))

    return files


def scan_text(rel_path: str, text: str, mode: str, allowed: set[float], findings: list[Finding], check_numbers: bool = False) -> None:
    lines = text.splitlines()
    for ln_no, line in enumerate(lines, 1):
        # 1. Forbidden phrases
        for rule, rx in FORBIDDEN_PHRASES:
            if rx.search(line):
                findings.append(Finding(rel_path, ln_no, rule, line.strip()[:140]))

        # 2. Stale RL literals (ignore raw runs.csv not scanned; ignore geometry float)
        if mode != "phrases_only":
            for rule, rx in STALE_RL_PATTERNS:
                if rx.search(line):
                    findings.append(Finding(rel_path, ln_no, rule, line.strip()[:140]))

        # 3. Roundabout evening "wins" / "way better"
        if mode == "strict" and EVENING_WIN_RX.search(line) and not EVENING_ALLOW_RX.search(line):
            findings.append(Finding(rel_path, ln_no, "roundabout_evening_win_claim", line.strip()[:140]))

        # 4. Contradictory 10% ring occupancy at 1.1x (must match step_d_sweep_summary 9.4%)
        if mode == "strict" and re.search(r"ring[^\n]{0,35}(?:10\s*%|10%)", line, re.I):
            findings.append(Finding(rel_path, ln_no, "inconsistent_ring_fullness_10pct", line.strip()[:140]))

        # 4b. Identity rules: CognitoServe only in GitHub URLs; furyxskull only in Kaggle URLs / kagglehub snippet; no emails or local user paths
        if mode == "strict":
            stripped_id = re.sub(r"https?://(?:github\.com/CognitoServe|cognitoserve\.github\.io)[^\s\"')>]*", "", line, flags=re.I)
            stripped_id = re.sub(r"(?:github\.com/CognitoServe|cognitoserve\.github\.io)[^\s\"')>]*", "", stripped_id, flags=re.I)
            stripped_id = re.sub(r"https?://(?:www\.)?kaggle\.com/(?:datasets|code)/furyxskull[^\s\"')>]*", "", stripped_id, flags=re.I)
            stripped_id = re.sub(r"(?:www\.)?kaggle\.com/(?:datasets|code)/furyxskull[^\s\"')>]*", "", stripped_id, flags=re.I)
            stripped_id = re.sub(r"furyxskull/[A-Za-z0-9._-]+", "", stripped_id, flags=re.I)
            if re.search(r"cognitoserve", stripped_id, re.I):
                findings.append(Finding(rel_path, ln_no, "identity_cognitoserve_outside_github_url", line.strip()[:140]))
            if re.search(r"furyxskull", stripped_id, re.I):
                findings.append(Finding(rel_path, ln_no, "identity_furyxskull_outside_kaggle_url", line.strip()[:140]))
            if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", line):
                findings.append(Finding(rel_path, ln_no, "identity_email_address", line.strip()[:140]))
            if re.search(r"[A-Za-z]:\\Users\\|/Users/|/home/", line):
                findings.append(Finding(rel_path, ln_no, "identity_local_user_path", line.strip()[:140]))

        # 5. Registry number verification on prose / SVG / HTML visible text / notebook / slides
        if check_numbers:
            # Strip HTML tags, CSS style values, SVG geometry attrs when scanning markup
            clean = re.sub(r"<style.*?</style>", " ", line, flags=re.I)
            clean = re.sub(r"<[^>]+>", " ", clean)
            for m in NUM_WITH_UNIT_RX.finditer(clean):
                raw_num = m.group(1).replace(",", "").replace("−", "-")
                unit = m.group(2).lower()
                try:
                    val = float(raw_num)
                except ValueError:
                    continue
                if unit.startswith("seed"):
                    continue
                if not _is_approx_in(val, allowed):
                    findings.append(Finding(rel_path, ln_no, "unregistered_number", f"{m.group(0)!r} in: {clean.strip()[:110]}"))


def run_audit() -> list[Finding]:
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8")) if REGISTRY_PATH.exists() else {"entries": []}
    allowed = allowed_number_set(claims, registry)
    findings: list[Finding] = []

    rb_eve_expected = next(
        r["verdict"] for r in claims["roundabouts_table"] if "Normal Evening" in r["label"]
    )

    for p, mode in collect_scan_files():
        rel = p.relative_to(ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")

        if p.suffix == ".ipynb":
            nb = json.loads(txt)
            parts: list[str] = []
            for ci, cell in enumerate(nb.get("cells", [])):
                parts.append(f"# cell {ci} {cell.get('cell_type')}")
                parts.extend("".join(cell.get("source", [])).splitlines())
                for out in cell.get("outputs", []):
                    for ln in "".join(out.get("text", [])).splitlines():
                        parts.append(ln)
            scan_text(rel, "\n".join(parts), mode, allowed, findings, check_numbers=True)
            continue

        if p.name == "paired_comparisons.csv":
            with p.open("r", encoding="utf-8") as f:
                for idx, row in enumerate(csv.DictReader(f), 2):
                    if row.get("comparison_id") == "rb_r1_3" and row.get("verdict") != rb_eve_expected:
                        findings.append(Finding(rel, idx, "verdict_mismatch_vs_claims", f"rb_r1_3 verdict={row.get('verdict')!r} != {rb_eve_expected!r}"))
            continue

        check_nums = mode == "strict" and p.suffix in (".md", ".svg") and "seed_registry" not in p.name
        if p.name == "DATASET_CARD.md" or p.name == "KAGGLE_FORM_TEXT.md":
            check_nums = True
        scan_text(rel, txt, mode, allowed, findings, check_numbers=check_nums)

        # Check SVG evening bar colour (#FF6A1A win colour on evening row is forbidden!)
        if p.name == "per_scenario_gains.svg":
            lines = txt.splitlines()
            for i, ln in enumerate(lines):
                if "Evening peak" in ln:
                    window = "\n".join(lines[i:i + 5])
                    if "#FF6A1A" in window:
                        findings.append(Finding(rel, i + 1, "svg_evening_win_color", "Evening bar uses win orange #FF6A1A instead of neutral grey"))
                    if "unconfirmed" not in window.lower():
                        findings.append(Finding(rel, i + 1, "svg_evening_missing_unconfirmed", "Evening bar missing 'unconfirmed' label"))

    # Carousel PDF text audit
    pdf_p = ROOT / "launch_kit" / "gridsmith_carousel.pdf"
    if pdf_p.exists():
        for pg_no, pg_txt in extract_pdf_text(pdf_p):
            scan_text(f"launch_kit/gridsmith_carousel.pdf#page{pg_no}", pg_txt, "strict", allowed, findings, check_numbers=True)

    # Stats table checks in docs/RESULTS.md vs results/
    res_md = ROOT / "docs" / "RESULTS.md"
    if res_md.exists():
        rt = res_md.read_text(encoding="utf-8")
        for ln_no, ln in enumerate(rt.splitlines(), 1):
            if ("5,876" in ln or "5,684" in ln or "374" in ln) and "local snapshot" not in ln.lower():
                findings.append(Finding("docs/RESULTS.md", ln_no, "unlabelled_local_snapshot_metric", ln.strip()[:120]))

    # Video clip cards consistency
    cc_p = ROOT / "launch_kit" / "CLIP_CARDS.json"
    if cc_p.exists():
        cards = json.loads(cc_p.read_text(encoding="utf-8"))
        for idx, card in enumerate(cards.get("clips", []), 1):
            if card.get("label_kind") == "tie":
                l_v, r_v = float(card["clip_left_s"]), float(card["clip_right_s"])
                if abs(r_v - l_v) / max(1e-6, l_v) > 0.10:
                    findings.append(Finding("launch_kit/CLIP_CARDS.json", idx, "clip_card_tie_mismatch", str(card)))
            if card.get("label_kind") == "win":
                if float(card["clip_right_s"]) >= float(card["clip_left_s"]):
                    findings.append(Finding("launch_kit/CLIP_CARDS.json", idx, "clip_card_win_mismatch", str(card)))
    else:
        findings.append(Finding("launch_kit/CLIP_CARDS.json", 0, "missing_clip_cards", "CLIP_CARDS.json does not exist yet"))

    # Fail if any n<10 row in public claims.json retains raw ci95_s
    def _chk_n10_ci(obj: Any, path: str, label_file: str) -> None:
        if isinstance(obj, dict):
            n_val = obj.get("n") or obj.get("n_seeds") or obj.get("day_24h_n")
            if n_val is None and isinstance(obj.get("label"), str):
                m_n = re.search(r"n=(\d+)", obj["label"])
                if m_n:
                    n_val = int(m_n.group(1))
            if "ci95_s" in obj and obj["ci95_s"] is not None and n_val is not None and int(n_val) < 10:
                findings.append(Finding(label_file, 0, "raw_ci95_under_n10", f"{path}.ci95_s (n={n_val})"))
            for k, v in obj.items():
                _chk_n10_ci(v, f"{path}.{k}", label_file)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _chk_n10_ci(v, f"{path}[{i}]", label_file)

    _chk_n10_ci(claims, "claims", "docs/data/claims.json")
    rel_cp = ROOT / "dataset_release" / "gridsmith-bench-v1" / "results" / "claims.json"
    if rel_cp.exists():
        _chk_n10_ci(json.loads(rel_cp.read_text(encoding="utf-8")), "claims", "dataset_release/gridsmith-bench-v1/results/claims.json")

    return findings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    findings = run_audit()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps([f.__dict__ for f in findings], indent=2), encoding="utf-8")
    print(f"Consistency audit findings: {len(findings)}")
    for f in findings:
        print(f"  [{f.rule}] {f.file}:{f.line} -> {f.detail}")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
