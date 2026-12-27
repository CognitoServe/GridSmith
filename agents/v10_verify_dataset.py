"""v10: Verify GridSmith-Bench v1 release bundle (all 5 required checks)."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REL_ROOT = ROOT / "dataset_release"
REL = REL_ROOT / "gridsmith-bench-v1"
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"
SEED_REG_MD = ROOT / "notes" / "seed_registry.md"


def check_1_numbers_match() -> dict[str, Any]:
    print("=== CHECK 1: Numbers in DATASET_CARD.md, README.md & quickstart.ipynb match claims.json ===")
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    card = (REL / "DATASET_CARD.md").read_text(encoding="utf-8")
    readme = (REL / "README.md").read_text(encoding="utf-8")
    nb = json.loads((REL / "loader" / "quickstart.ipynb").read_text(encoding="utf-8"))
    nb_out = "\n".join(
        "".join(o.get("text", []))
        for c in nb["cells"]
        for o in c.get("outputs", [])
    )

    x_safe = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    rb_r1 = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    rb_r2c = claims["roundabout_test_rounds"]["round2_v81_check"]
    rb_r2 = claims["roundabout_test_rounds"]["rounds"][1]
    e4_bb = claims["rl_study"]["e4_generalisation"]["overall_60_1h_rl_vs"]["bb_opt_mix"]

    expected_tokens = [
        ("crossings_24h_ft_s", f"{x_safe['dr_ft_s']:.2f} s", [card, readme]),
        ("crossings_24h_oac_safe_s", f"{x_safe['adaptive_s']:.2f} s", [card, readme]),
        ("crossings_24h_pct", f"{x_safe['pct_change']:.1f}%", [card, readme]),
        ("rb_r1_24h_ft_s", f"{rb_r1['ft_s']:.2f} s", [card, readme]),
        ("rb_r1_24h_v81_s", f"{rb_r1['adaptive_s']:.2f} s", [card, readme]),
        ("rb_r1_24h_pct", f"{rb_r1['pct_change']:.1f}%", [card, readme]),
        ("rb_r2_check_ft_s", f"{rb_r2c['ft_s']:.2f} s", [card, readme]),
        ("rb_r2_check_v81_s", f"{rb_r2c['v81_s']:.2f} s", [card, readme]),
        ("rb_r2_check_pct", f"{rb_r2c['pct_change']:.1f}%", [card, readme]),
        ("rb_r2_v9_24h_s", f"{rb_r2['day_24h_ad_s']:.2f} s", [card, readme]),
        ("rb_r2_v9_pct", f"{rb_r2['day_24h_pct_change']:.1f}%", [card]),
        ("rl_e4_rl_s", f"{e4_bb['rl_mean_s']:.2f} s", [card]),
        ("rl_e4_bb_s", f"{e4_bb['ref_mean_s']:.2f} s", [card]),
        ("rl_e4_pct", f"+{e4_bb['pct_change']:.2f}%", [card]),
        ("rl_e4_wins", e4_bb["wins_rl"], [card]),
        ("nb_reproduced_msg", "all comparisons reproduced", [nb_out]),
    ]
    missing = []
    for name, tok, docs in expected_tokens:
        for i, d in enumerate(docs):
            if tok not in d:
                missing.append((name, tok, i))
    # Verify exact disclaimer at top of every README and DATASET_CARD
    disc_check = []
    for md_path in sorted(REL_ROOT.rglob("README.md")) + [REL / "DATASET_CARD.md"]:
        head = "\n".join(md_path.read_text(encoding="utf-8").splitlines()[:6])
        ok = ("Synthetic SUMO simulation" in head and "NOT validated" in head and "Not real traffic data" in head)
        if not ok:
            disc_check.append(str(md_path.relative_to(REL_ROOT)))
    assert not missing, f"Missing expected tokens: {missing}"
    assert not disc_check, f"Missing top disclaimer in: {disc_check}"
    # Verify JSON copy of claims.json matches source values
    rel_claims = json.loads((REL / "results" / "claims.json").read_text(encoding="utf-8"))
    assert rel_claims == claims, "results/claims.json differs from docs/data/claims.json!"
    print(f"  PASS: {len(expected_tokens)} numeric/text assertions matched; claims.json identical; disclaimers verified at top of all READMEs & DATASET_CARD.md.")
    return {"tokens_checked": len(expected_tokens), "claims_identical": True}


def check_2_offline_temp_notebook() -> dict[str, Any]:
    print("\n=== CHECK 2: Offline execution of quickstart.ipynb from clean temp copy ===")
    orig_socket = socket.socket

    def _no_net(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Network access blocked during offline verification!")

    with tempfile.TemporaryDirectory(prefix="gsb_offline_") as tmp:
        dst = Path(tmp) / "gridsmith-bench-v1"
        shutil.copytree(REL, dst)
        nb = json.loads((dst / "loader" / "quickstart.ipynb").read_text(encoding="utf-8"))
        ns: dict[str, Any] = {}
        outputs: list[str] = []
        prev_cwd = os.getcwd()
        os.chdir(str(dst / "loader"))
        socket.socket = _no_net  # type: ignore[assignment]
        try:
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                src = "".join(cell["source"])
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, f"<temp_cell_{i}>", "exec"), ns)
                outputs.append(buf.getvalue())
        finally:
            socket.socket = orig_socket  # type: ignore[assignment]
            os.chdir(prev_cwd)

    combined = "\n".join(outputs)
    assert "all comparisons reproduced" in combined, "Notebook did not print 'all comparisons reproduced'!"
    n_checks = int(len(ns["checks"]))
    assert bool(ns["checks"]["match"].all()), "Some check_headlines() rows did not match!"
    print(f"  PASS: executed all code cells offline (socket blocked) from temp dir; {n_checks}/{n_checks} headline checks matched; printed 'all comparisons reproduced'.")
    return {"checks_passed": n_checks, "printed_banner": True}


def check_3_schema() -> dict[str, Any]:
    print("\n=== CHECK 3: Schema, required columns, row counts, duplicate run_id & CI rules ===")
    schema_txt = (REL / "SCHEMA.md").read_text(encoding="utf-8")
    tables = {
        "runs.csv": [
            "run_id", "network", "scenario", "controller", "controller_version", "seed", "seed_split",
            "test_round", "duration_s", "backlog_inclusive_delay_s", "teleports", "collisions",
            "bad_events",
        ],
        "paired_comparisons.csv": [
            "comparison_id", "network", "label", "baseline", "candidate", "n",
            "baseline_mean_s", "candidate_mean_s", "mean_delta_s", "pct_change",
            "wins", "bad_events", "verdict",
        ],
        "safety_audit.csv": [
            "batch", "network", "audit_type", "runs_audited", "safety_violations",
            "teleports", "collisions", "note",
        ],
        "seed_registry.csv": ["seed", "seed_set", "seed_split", "purpose"],
    }
    row_counts: dict[str, int] = {}
    for fname, req_cols in tables.items():
        df = pd.read_csv(REL / "results" / fname, keep_default_na=True)
        row_counts[fname] = len(df)
        # Every column documented in SCHEMA.md
        undoc = [c for c in df.columns if f"`{c}`" not in schema_txt and c not in schema_txt]
        assert not undoc, f"{fname} has undocumented columns: {undoc}"
        # No empty values in required columns
        for c in req_cols:
            n_na = int(df[c].isna().sum())
            n_blank = int((df[c].dropna().astype(str).str.strip() == "").sum())
            assert n_na == 0 and n_blank == 0, f"{fname}.{c} has empty values: na={n_na}, blank={n_blank}"
        print(f"  OK {fname}: {len(df)} rows, {len(df.columns)} cols (all documented, required non-empty)")

    runs = pd.read_csv(REL / "results" / "runs.csv")
    dups = int(runs["run_id"].duplicated().sum())
    assert dups == 0, f"Duplicate run_id count: {dups}"
    print(f"  OK duplicate run_id: {dups}")

    paired = pd.read_csv(REL / "results" / "paired_comparisons.csv")
    small_n = paired[paired["n"] < 10]
    bad_ci = small_n[small_n["ci95_lo_s"].notna() | small_n["ci95_hi_s"].notna()]
    assert len(bad_ci) == 0, f"CI shown for n < 10:\n{bad_ci}"
    print(f"  OK n < 10 CI suppression: {len(small_n)}/{len(small_n)} rows have blank CI")

    # Controllers known_issue field check
    ctrl_jsons = sorted((REL / "controllers").glob("*.json"))
    for p in ctrl_jsons:
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert "known_issue" in obj, f"{p.name} missing known_issue"
    v5_def = json.loads((REL / "controllers" / "roundabouts_oac_v5_defective.json").read_text(encoding="utf-8"))
    x_oac = json.loads((REL / "controllers" / "crossings_oac.json").read_text(encoding="utf-8"))
    assert v5_def["known_issue"], "v5 defective controller missing known_issue text"
    assert "v1-capsemantics" in x_oac["known_issue"], "crossings OAC missing v1-capsemantics known_issue"
    print(f"  OK controllers/: {len(ctrl_jsons)} JSONs checked (known_issue present & defective versions flagged)")

    # Trips csv.gz check
    trip_files = sorted((REL / "results" / "trips").glob("*.csv.gz"))
    trip_rows_total = 0
    for tp in trip_files:
        tdf = pd.read_csv(tp)
        trip_rows_total += len(tdf)
        for col in tdf.columns:
            assert col in schema_txt, f"Trip col {col} missing from SCHEMA.md"
    print(f"  OK results/trips/: {len(trip_files)} csv.gz files, {trip_rows_total} total vehicle trips")

    # Replay files check
    rbz_files = sorted((REL / "replays").glob("*.rbz"))
    for rf in rbz_files:
        with gzip.open(rf, "rb") as f:
            magic = f.read(4)
        assert len(magic) == 4, f"Corrupt replay {rf.name}"
    print(f"  OK replays/: {len(rbz_files)} valid gzip .rbz files")
    return {"row_counts": row_counts, "dup_run_id": dups, "trips_files": len(trip_files), "trips_rows": trip_rows_total, "controllers": len(ctrl_jsons), "rbz_files": len(rbz_files)}


def check_4_seed_split() -> dict[str, Any]:
    print("\n=== CHECK 4: seed_split agrees with notes/seed_registry.md ===")
    md = SEED_REG_MD.read_text(encoding="utf-8")
    # Build expected map directly from seed_registry.md (including v10 footnote!)
    expected: dict[int, str] = {}

    def _add_nums(text: str, split: str) -> None:
        # Handle explicit integers (skip ranges written with .. like 410113..481639 unless needed)
        for tok in re.findall(r"\b\d+\b", text):
            v = int(tok)
            if v in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 24, 30, 40, 60, 74, 83, 120):
                continue
            expected[v] = split

    for line in md.splitlines():
        if line.startswith("| `"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) < 4:
                continue
            set_name, _purpose, seeds_col, status = cols[0], cols[1], cols[2], cols[3]
            if "Validation" in status:
                split = "validation"
            elif "Burned" in status or "use once" in status.lower():
                split = "burned-test"
            elif "Reserved" in status and "unused" in status.lower():
                split = "reserved-unused"
            else:
                continue
            # Skip known typo line 13 seeds handled by footnote below
            if "v4x_r4_24h_3" in set_name:
                expected[2010113] = "burned-test"
                expected[2020227] = "burned-test"
                expected[2030341] = "burned-test"
                continue
            _add_nums(seeds_col, split)
        elif line.startswith("  - `v5_r3_"):
            _add_nums(line.split(":", 1)[1], "burned-test")

    sr = pd.read_csv(REL / "results" / "seed_registry.csv")
    runs = pd.read_csv(REL / "results" / "runs.csv")
    # Every explicit seed in seed_registry.csv agrees with md when md lists it
    mismatches = []
    for _, row in sr.iterrows():
        s, sp = int(row["seed"]), str(row["seed_split"])
        if s in expected and expected[s] != sp:
            mismatches.append((s, sp, expected[s]))
    assert not mismatches, f"seed_registry.csv mismatches vs seed_registry.md: {mismatches}"

    # Every run row agrees with seed_registry.csv and md
    sr_map = dict(zip(sr["seed"].astype(int), sr["seed_split"].astype(str)))
    run_miss = []
    run_bad = []
    for _, row in runs.iterrows():
        s, sp = int(row["seed"]), str(row["seed_split"])
        if s not in sr_map:
            run_miss.append((row["test_round"], s))
        elif sr_map[s] != sp:
            run_bad.append((row["run_id"], s, sp, sr_map[s]))
        if s in expected and expected[s] != sp:
            run_bad.append((row["run_id"], s, sp, expected[s]))
    assert not run_miss, f"Seeds missing from seed_registry.csv: {run_miss[:10]}"
    assert not run_bad, f"Run seed_split mismatches: {run_bad[:10]}"
    dist = runs["seed_split"].value_counts().to_dict()
    print(f"  PASS: {len(sr)} seeds in seed_registry.csv and {len(runs)} runs in runs.csv agree with notes/seed_registry.md | split counts={dist}")
    return {"registry_seeds": len(sr), "runs_checked": len(runs), "split_counts": dist}


def check_5_checksums_privacy_sizes() -> dict[str, Any]:
    print("\n=== CHECK 5: Checksums, privacy scan, Kaggle limits & sizes ===")
    # 5a. Checksums
    chk_lines = [ln.strip() for ln in (REL / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines() if ln.strip()]
    chk_map = {}
    for ln in chk_lines:
        digest, rel_p = ln.split("  ", 1)
        chk_map[rel_p] = digest
    disk_files = sorted(p.relative_to(REL).as_posix() for p in REL.rglob("*") if p.is_file() and p.name != "CHECKSUMS.sha256")
    assert set(chk_map.keys()) == set(disk_files), f"Checksum file set mismatch: only_chk={set(chk_map)-set(disk_files)}, only_disk={set(disk_files)-set(chk_map)}"
    for rel_p, expected_h in chk_map.items():
        h = hashlib.sha256((REL / rel_p).read_bytes()).hexdigest()
        assert h == expected_h, f"SHA-256 mismatch for {rel_p}: {h} != {expected_h}"
    print(f"  OK CHECKSUMS.sha256: {len(chk_map)}/{len(chk_map)} files verified")

    # 5b. Privacy scan across ALL of dataset_release/ (including decompressed .csv.gz!)
    patterns = [
        ("win_d_path", re.compile(r"[Dd]:[\\/](?:Traffic_Management|Users)", re.I)),
        ("win_c_path", re.compile(r"[Cc]:[\\/](?:Users|Program Files)", re.I)),
        ("unix_users", re.compile(r"/Users/[^/\s\"']+|/home/[^/\s\"']+")),
        ("owner_local_name", re.compile(r"\brehaa\b", re.I)),
        ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        ("token_aiza", re.compile(r"AIza[0-9A-Za-z\-_]{20,}")),
        ("token_ghp", re.compile(r"ghp_[0-9A-Za-z]{20,}")),
        ("token_ghpat", re.compile(r"github_pat_[0-9A-Za-z_]{20,}")),
        ("token_sk", re.compile(r"\bsk-[0-9A-Za-z]{20,}")),
        ("kaggle_creds", re.compile(r"KAGGLE_(?:KEY|USERNAME)", re.I)),
        ("priv_key", re.compile(r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY")),
        ("win_hostname", re.compile(r"(?:DESKTOP|LAPTOP)-[A-Z0-9]{5,}")),
    ]
    findings: list[tuple[str, str, str]] = []
    scanned = 0
    for p in sorted(REL_ROOT.rglob("*")):
        if not p.is_file():
            continue
        scanned += 1
        rel_str = p.relative_to(REL_ROOT).as_posix()
        txt = ""
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as gz:
                txt = gz.read()
        elif p.suffix in (".png", ".rbz"):
            # Binary check for accidental embedded local path/username bytes
            raw = gzip.open(p, "rb").read() if p.suffix == ".rbz" else p.read_bytes()
            for pat_name, rx in [("owner_local_name", patterns[3][1]), ("win_d_path", patterns[0][1]), ("win_c_path", patterns[1][1])]:
                m = rx.search(raw.decode("latin-1", errors="ignore"))
                if m:
                    findings.append((rel_str, pat_name, m.group(0)))
            continue
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat_name, rx in patterns:
            m = rx.search(txt)
            if m:
                findings.append((rel_str, pat_name, m.group(0)[:60]))
    assert not findings, f"Privacy scan found {len(findings)} issues: {findings[:20]}"
    bad_cache = [str(p.relative_to(REL_ROOT)) for p in REL_ROOT.rglob("*") if p.name == "__pycache__" or p.suffix == ".pyc"]
    assert not bad_cache, f"Unexpected bytecode/cache files in release: {bad_cache}"
    print(f"  OK privacy scan: 0 findings across {scanned} files in dataset_release/ (0 __pycache__/.pyc files)")

    # 5c. Kaggle limits check
    meta = json.loads((REL / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert 6 <= len(meta["title"]) <= 50, f"Title length out of range: {len(meta['title'])}"
    assert 20 <= len(meta["subtitle"]) <= 80, f"Subtitle length out of range: {len(meta['subtitle'])}"
    top_level = list(REL.iterdir())
    assert len(top_level) <= 50, f"Too many top-level items: {len(top_level)}"
    max_file_mb = max(p.stat().st_size for p in REL.rglob("*") if p.is_file()) / (1024 * 1024)
    assert max_file_mb < 100.0, f"File exceeds 100 MB: {max_file_mb:.2f} MB"
    print(f"  OK Kaggle limits: title={len(meta['title'])} chars, subtitle={len(meta['subtitle'])} chars, top_level={len(top_level)}/50, max_file={max_file_mb:.2f} MB")

    # 5d. Sizes breakdown
    folder_sizes: dict[str, float] = {}
    root_files_bytes = 0
    for p in REL.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(REL)
        if len(rel.parts) == 1:
            root_files_bytes += p.stat().st_size
        else:
            top = rel.parts[0]
            folder_sizes[top] = folder_sizes.get(top, 0.0) + p.stat().st_size
    total_mb = sum(p.stat().st_size for p in REL.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"  Total core dataset size: {total_mb:.2f} MB ({len(disk_files)+1} files incl. CHECKSUMS.sha256)")
    for k, v in sorted(folder_sizes.items()):
        print(f"    - {k}/: {v / (1024 * 1024):.2f} MB")
    print(f"    - <top-level files>: {root_files_bytes / (1024 * 1024):.2f} MB")
    return {
        "checksummed_files": len(chk_map),
        "privacy_findings": 0,
        "privacy_scanned": scanned,
        "title_len": len(meta["title"]),
        "subtitle_len": len(meta["subtitle"]),
        "top_level_count": len(top_level),
        "max_file_mb": round(max_file_mb, 2),
        "total_mb": round(total_mb, 2),
        "folder_mb": {k: round(v / (1024 * 1024), 2) for k, v in sorted(folder_sizes.items())},
        "root_files_mb": round(root_files_bytes / (1024 * 1024), 2),
    }


def main() -> None:
    res = {
        "check_1": check_1_numbers_match(),
        "check_2": check_2_offline_temp_notebook(),
        "check_3": check_3_schema(),
        "check_4": check_4_seed_split(),
        "check_5": check_5_checksums_privacy_sizes(),
    }
    print("\nALL 5 CHECKS PASSED.")
    out = ROOT / "results" / "v10_verify_summary.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
