"""Step G (v9): Update docs/data/claims.json and SHA256SUMS.txt strictly from v9 results.

Protocol G rules:
  - Round 2 (v9) was EQUAL/WORSE than Round 1 (v8.1) on the exact same fresh seeds
    (24 h: 27.022 s vs 26.948 s; morning: 41.743 s vs 39.379 s).
  - Therefore KEEP v8.1 as the headline row in roundabouts_table, and record Round 2 (v9)
    in roundabout_test_rounds (and reference_baselines without a badge!).
  - Do NOT show a CI for any n < 10 result (use 'X of Y days').
  - Preserve mandatory claim label and all existing badge rules.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA = ROOT / "docs" / "data"
V9_DIR = ROOT / "results" / "v9_roundabouts"


def main() -> None:
    c_p = DOCS_DATA / "claims.json"
    c = json.loads(c_p.read_text(encoding="utf-8"))
    s9 = json.loads((V9_DIR / "fresh_test_summary.json").read_text(encoding="utf-8"))
    sd = json.loads((V9_DIR / "step_d_sweep_summary.json").read_text(encoding="utf-8"))
    aud = json.loads((V9_DIR / "raw_sumo_audit.json").read_text(encoding="utf-8"))
    d24 = s9["day_24h"]
    nm = s9["normal"]

    c["roundabout_test_rounds"] = {
        "count": 2,
        "summary_sentence": (
            "Round 2 (v9) did not beat Round 1 (v8.1): it was 0.07 s slower over 24 h "
            "(27.02 s vs 26.95 s on the same 5 days) and 2.36 s slower at the morning peak "
            "(41.74 s vs 39.38 s), so v8.1 remains the current result."
        ),
        "round2_v81_check": {
            "label": f"Round 2 check, 5 days: {d24['bb_opt_v81_ref_s']:.2f} s vs {d24['ft_best_val_v9_s']:.2f} s",
            "v81_s": round(float(d24["bb_opt_v81_ref_s"]), 4),
            "ft_s": round(float(d24["ft_best_val_v9_s"]), 4),
            "pct_change": round(100.0 * (d24["bb_opt_v81_ref_s"] - d24["ft_best_val_v9_s"]) / d24["ft_best_val_v9_s"], 2),
            "days": "5 of 5 days",
            "pooled_with_round1": False,
            "verdict": None,
        },
        "collapse_note": "Both plans collapse at 1.1x demand with the ring only about 10 % full; the evidence points to the entry approaches, not the ring, as the limit (not directly measured).",
        "rounds": [
            {
                "round": 1,
                "version": "v8.1",
                "status": "current (headline)",
                "day_24h_n": 3,
                "day_24h_ft_s": 29.4547,
                "day_24h_ad_s": 26.551,
                "day_24h_pct_change": -9.86,
                "day_24h_days": "3 of 3 days",
                "morning_n": 15,
                "morning_pct_change": 1.25,
                "morning_verdict": "within noise / tie",
                "note": "Fixed +1 s pre-step off-by-one, added sync pairs & rest-in-main; 0.000 s equivalence proof; 0 violations / 1,946,212 checks.",
            },
            {
                "round": 2,
                "version": "v9",
                "status": "equal / worse (not promoted)",
                "day_24h_n": 5,
                "day_24h_ft_s": d24["ft_best_val_v9_s"],
                "day_24h_ad_s": d24["bb_opt_v9_s"],
                "day_24h_v81_same_seeds_s": d24["bb_opt_v81_ref_s"],
                "day_24h_pct_change": d24["pct_change_vs_ft"],
                "day_24h_days": f"{d24['wins_v9_vs_ft'].replace('/', ' of ')} days",
                "morning_n": 15,
                "morning_ft_s": nm["morning"]["ft_s"],
                "morning_ad_s": nm["morning"]["v9_s"],
                "morning_v81_same_seeds_s": nm["morning"]["v81_ref_s"],
                "morning_pct_change": nm["morning"]["ci95"]["pct_change"],
                "morning_ci95_s": [nm["morning"]["ci95"]["ci95_lo_s"], nm["morning"]["ci95"]["ci95_hi_s"]],
                "morning_wins": f"{nm['morning']['ci95']['wins_a']}/15",
                "morning_verdict": nm["morning"]["verdict"],
                "evening_n": 15,
                "evening_pct_change": nm["evening"]["ci95"]["pct_change"],
                "evening_verdict": "unconfirmed: stronger baseline found after test",
                "offpeak_n": 15,
                "offpeak_pct_change": nm["offpeak"]["ci95"]["pct_change"],
                "offpeak_verdict": nm["offpeak"]["verdict"],
                "raw_audit_checks": aud["total_phase_changes_checked"],
                "raw_audit_violations": aud["total_safety_violations"],
                "raw_audit_teleports": aud["total_teleports"],
                "raw_audit_collisions": aud["total_collisions"],
                "frozen_sha256": s9["frozen_sha256"],
                "note": "Tested per-j params, queue-adaptive hold, and upstream platoon lookahead (equal 63-eval budget); morning regressed (+9.5%, 1/15 collapsed on seed 6216429; v8.1 also 1/15 collapsed). 0 violations / 3,073,684 checks.",
            },
        ],
        "demand_sweep_v9_val": {
            "note": sd["note"],
            "ft_collapse_starts_at": sd["ft_collapse_starts_at"],
            "ad_collapse_starts_at": sd["ad_collapse_starts_at"],
            "adaptive_raises_collapse_point": sd["adaptive_raises_collapse_point"],
            "levels": [
                {
                    "label": lbl,
                    "ft_bl_s": lv["ft_bl_s"],
                    "ad_bl_s": lv["ad_bl_s"],
                    "ft_occ_mean": lv["ft_occ_mean"],
                    "ad_occ_mean": lv["ad_occ_mean"],
                    "ft_col": lv["ft_col"],
                    "ad_col": lv["ad_col"],
                    "ft_tel": lv["ft_tel"],
                    "ad_tel": lv["ad_tel"],
                }
                for lbl, lv in sd["levels"].items()
            ],
        },
    }

    # Add unbadged reference row for v9 round 2 (no verdict badge!)
    c["reference_baselines"] = [
        r for r in c["reference_baselines"] if r.get("baseline") not in ("bb_opt_v9 (Round 2, not promoted)", "GridSmith OAC (Round 2, not promoted)")
    ]
    c["reference_baselines"].append({
        "network": "Roundabouts (v9, 24 h)",
        "baseline": "GridSmith OAC (Round 2, not promoted)",
        "delay_s": d24["bb_opt_v9_s"],
        "note": f"Round 2 on 5 fresh days (vs tuned fixed-time {d24['ft_best_val_v9_s']:.2f} s; v8.1 on same 5 days = {d24['bb_opt_v81_ref_s']:.2f} s); no badge",
    })

    c["roundabout_v9_audit"] = aud
    c["roundabout_raw_audit"]["v9_runs_audited"] = aud["total_runs_audited"]
    c["roundabout_raw_audit"]["v9_phase_changes_checked"] = aud["total_phase_changes_checked"]
    c["roundabout_raw_audit"]["v9_violations"] = aud["total_safety_violations"]

    c_p.write_text(json.dumps(c, indent=2), encoding="utf-8")

    # Update SHA-256 for claims.json
    sums_p = DOCS_DATA / "SHA256SUMS.txt"
    lines = []
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        _, fname = ln.split()
        if fname == "claims.json":
            h = hashlib.sha256(c_p.read_bytes()).hexdigest()
            lines.append(f"{h}  {fname}")
        else:
            lines.append(ln)
    sums_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Updated claims.json and SHA256SUMS.txt for v9 (round 2 recorded, v8.1 kept headline).")


if __name__ == "__main__":
    main()
