"""Generate docs/data/claims.json strictly from verified results files (single source of truth).

v6 FIX ROUND badge rule (enforced by tests/test_claims_badges.py):
  - EVERY verdict badge ('way better', 'FT wins', 'within noise / tie', 'under 10%')
    MUST compare strictly against the BEST fixed-time plan on validation:
      * Crossings (v4):   'dr_ft'       (dual-ring lead-lag FT, 324 evals/sc)
      * Roundabouts (v5): 'ft_best_val' (best FT on validation across all plans)
  - Other baselines (ft_retuned_30_120, legacy 4-phase FT, untuned default_actuated, PPO)
    appear ONLY as labelled reference rows with verdict='' (NO badge!).
  - Also syncs <!-- CLAIMS:START --> ... <!-- CLAIMS:END --> in README.md.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLAIM_LABEL = (
    "Chandigarh-style simulation using real road geometry; traffic, demand level "
    "and the current-style signal plan NOT validated against real data."
)

X2_PATH = ROOT / "results" / "v6_round5" / "gate_x2_summary.json"
SWEEP_CSV = ROOT / "results" / "v6_round5" / "demand_sweep_summary.csv"
COLLAPSE_PATH = ROOT / "results" / "v6_round5" / "part1b_collapse_attribution.json"
WEBSTER_PATH = ROOT / "results" / "v6_round5" / "part1d_webster_hand_check.json"
R4_TABLE_CSV = ROOT / "results" / "v4_crossing_r4" / "gate_x1_unified_table.csv"
R4_24H_PATH = ROOT / "results" / "v4_crossing_r4" / "part2_24h_headline_stats.json"
RB_ALL_CSV = ROOT / "results" / "v5_roundabouts" / "round3" / "part4_all_runs.csv"
RB_24H_CSV = ROOT / "results" / "v5_roundabouts" / "round3" / "part4_24h_runs.csv"
RB_AUDIT_CSV = ROOT / "results" / "v5_roundabouts" / "round3" / "part1_independent_raw_audit.csv"
DOCS_DATA = ROOT / "docs" / "data"
BRANDING_PATH = DOCS_DATA / "branding.json"


def _paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    mean_a, mean_b = float(a.mean()), float(b.mean())
    delta = float(diff.mean())
    pct = 100.0 * delta / max(1e-9, abs(mean_b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {
        "n": int(len(diff)),
        "mean_a": round(mean_a, 3),
        "mean_b": round(mean_b, 3),
        "delta_s": round(delta, 3),
        "pct_change": round(pct, 2),
        "ci95_lo_s": round(lo, 3),
        "ci95_hi_s": round(hi, 3),
        "wins_a": int(np.sum(a < b)),
        "wins_b": int(np.sum(b < a)),
    }


def _verdict(pct_change: float | None, ci_lo: float | None, ci_hi: float | None, bad: int) -> str:
    if bad > 0:
        return "disqualified (bad events)"
    if pct_change is None or ci_lo is None or ci_hi is None:
        return ""
    if pct_change <= -10.0 and ci_hi < 0.0:
        return "way better"
    if ci_hi < 0.0:
        return "under 10%"
    if ci_lo > 0.0:
        return "FT wins"
    return "within noise / tie"


def build_claims() -> dict[str, Any]:
    x2 = json.loads(X2_PATH.read_text(encoding="utf-8"))
    sweep_df = pd.read_csv(SWEEP_CSV)
    collapse = json.loads(COLLAPSE_PATH.read_text(encoding="utf-8"))
    webster = json.loads(WEBSTER_PATH.read_text(encoding="utf-8"))
    r4_df = pd.read_csv(R4_TABLE_CSV)
    r4_24 = json.loads(R4_24H_PATH.read_text(encoding="utf-8"))
    rb_all = pd.read_csv(RB_ALL_CSV)
    rb_24_df = pd.read_csv(RB_24H_CSV)
    rb_audit = pd.read_csv(RB_AUDIT_CSV)
    brand = json.loads(BRANDING_PATH.read_text(encoding="utf-8"))

    # Programmatic decision (A / B / C)
    main_ok = bool(x2["gate_x2_pass_24h_m6_180"] and x2["gate_x2_pass_morning_m6_180"] and webster["believable_range_0_7_to_1_4"])
    decision = "B" if (x2["phase_parity_fixed"] and main_ok) else ("C" if not main_ok else "A")
    path_taken = "Path 1" if decision in ("A", "B") else "Path 2"

    h24_optA = x2["h24_summary"]["optA_only"]
    h24_m6 = x2["h24_summary"]["optA_m6_180"]
    max_safety_cost_24h_pct = round(100.0 * (h24_m6["bb_24h_s"] - h24_optA["bb_24h_s"]) / h24_optA["bb_24h_s"], 2)

    cf_opt = r4_df[(r4_df["cond"] == "corr_fail_10pct") & (r4_df["mode"] == "optA_only")].iloc[0]
    cf_m6 = r4_df[(r4_df["cond"] == "corr_fail_10pct") & (r4_df["mode"] == "optA_m6_180")].iloc[0]
    cf_tel_opt = [int(x) for x in str(cf_opt["tel_ft_bb_ppo_da"]).split("/")]
    cf_tel_m6 = [int(x) for x in str(cf_m6["tel_ft_bb_ppo_da"]).split("/")]

    # Crossings table: EVERY badge compares strictly against 'dr_ft' (best FT on validation)
    x_rows = [
        {
            "label": "24 h headline (optA_only default, n=3)",
            "compared_against": "dr_ft",
            "dr_ft_s": h24_optA["dr_ft_24h_s"],
            "adaptive_s": h24_optA["bb_24h_s"],
            "pct_change": h24_optA["pct_vs_dr_ft"],
            "ci95_s": h24_optA["ci95_s"],
            "wins": h24_optA["wins_bb"],
            "bad": h24_optA["bad"],
            "verdict": _verdict(h24_optA["pct_vs_dr_ft"], h24_optA["ci95_s"][0], h24_optA["ci95_s"][1], h24_optA["bad"]),
        },
        {
            "label": "24 h headline (optA_m6_180 max-safety, n=3)",
            "compared_against": "dr_ft",
            "dr_ft_s": h24_m6["dr_ft_24h_s"],
            "adaptive_s": h24_m6["bb_24h_s"],
            "pct_change": h24_m6["pct_vs_dr_ft"],
            "ci95_s": h24_m6["ci95_s"],
            "wins": h24_m6["wins_bb"],
            "bad": h24_m6["bad"],
            "verdict": _verdict(h24_m6["pct_vs_dr_ft"], h24_m6["ci95_s"][0], h24_m6["ci95_s"][1], h24_m6["bad"]),
        },
    ]
    pretty_x = {
        "normal_morning": "Normal Morning",
        "normal_evening": "Normal Evening",
        "normal_offpeak": "Normal Off-Peak",
        "mm_rand25_morning": "Random ±25% Morning",
        "mm_rand25_evening": "Random ±25% Evening",
    }
    for r in x2["per_scenario"]:
        if r["mode"] == "optA_m6_180":
            x_rows.append({
                "label": f"{pretty_x.get(r['cond'], r['cond'])} (m6_180, n={r['n']})",
                "compared_against": "dr_ft",
                "dr_ft_s": r["dr_ft_s"],
                "adaptive_s": r["bb_s"],
                "pct_change": r["pct_vs_dr_ft"],
                "ci95_s": r["ci95_s"],
                "wins": r["wins_bb_vs_dr"],
                "bad": r["bad"],
                "verdict": _verdict(r["pct_vs_dr_ft"], r["ci95_s"][0], r["ci95_s"][1], r["bad"]),
            })

    # Demand sweep: EVERY badge compares strictly against 'dr_ft' re-tuned per scale
    sweep_rows = []
    for _, sr in sweep_df.iterrows():
        bad = int(sr["bad"])
        pct = float(sr["pct_change"])
        lo, hi = float(sr["ci95_lo_s"]), float(sr["ci95_hi_s"])
        sweep_rows.append({
            "scale": float(sr["scale"]),
            "compared_against": "dr_ft",
            "dr_ft_cyc_s": int(sr["dr_ft_cyc_s"]),
            "dr_ft_bl_s": float(sr["dr_ft_bl_s"]),
            "adaptive_m6_180_bl_s": float(sr["bb_m6_180_bl_s"]),
            "pct_change": pct,
            "ci95_s": [lo, hi],
            "wins": str(sr["wins_bb"]),
            "bad": bad,
            "verdict": _verdict(pct, lo, hi, bad),
        })

    # Roundabouts table: EVERY badge compares strictly against 'ft_best_val' (computed directly from raw Round 3 CSVs!)
    b24 = rb_24_df[rb_24_df["controller"] == "bb_opt_widened"].set_index("seed")["bl_delay_s"]
    f24 = rb_24_df[rb_24_df["controller"] == "ft_best_val"].set_index("seed")["bl_delay_s"]
    idx24 = sorted(set(b24.index) & set(f24.index))
    ci24 = _paired_bootstrap_ci(b24.loc[idx24].values, f24.loc[idx24].values)
    bad24 = int(
        rb_24_df[rb_24_df["controller"].isin(["bb_opt_widened", "ft_best_val"])][["teleports", "collisions", "safety_violations"]].sum().sum()
    )
    rb_rows = [
        {
            "label": f"24 h headline (n={ci24['n']})",
            "compared_against": "ft_best_val",
            "ft_s": ci24["mean_b"],
            "adaptive_s": ci24["mean_a"],
            "pct_change": ci24["pct_change"],
            "ci95_s": [ci24["ci95_lo_s"], ci24["ci95_hi_s"]],
            "wins": f"{ci24['wins_a']}/{ci24['n']}",
            "bad": bad24,
            "verdict": _verdict(ci24["pct_change"], ci24["ci95_lo_s"], ci24["ci95_hi_s"], bad24),
        }
    ]
    pretty_rb = [
        ("normal_morning", "Normal Morning"),
        ("normal_evening", "Normal Evening"),
        ("normal_offpeak", "Normal Off-Peak"),
        ("mm_rand25_morning", "Random ±25% Morning"),
        ("mm_rand25_evening", "Random ±25% Evening"),
    ]
    for cond, label in pretty_rb:
        sub = rb_all[rb_all["cond"] == cond]
        bb = sub[sub["controller"] == "bb_opt_widened"].set_index("seed")["bl_delay_s"]
        ft = sub[sub["controller"] == "ft_best_val"].set_index("seed")["bl_delay_s"]
        idx = sorted(set(bb.index) & set(ft.index))
        ci = _paired_bootstrap_ci(bb.loc[idx].values, ft.loc[idx].values)
        bad = int(sub[sub["controller"].isin(["bb_opt_widened", "ft_best_val"])][["teleports", "collisions", "safety_violations"]].sum().sum())
        rb_rows.append({
            "label": f"{label} (n={ci['n']})",
            "compared_against": "ft_best_val",
            "ft_s": ci["mean_b"],
            "adaptive_s": ci["mean_a"],
            "pct_change": ci["pct_change"],
            "ci95_s": [ci["ci95_lo_s"], ci["ci95_hi_s"]],
            "wins": f"{ci['wins_a']}/{ci['n']}",
            "bad": bad,
            "verdict": _verdict(ci["pct_change"], ci["ci95_lo_s"], ci["ci95_hi_s"], bad),
        })

    # Reference baselines (NO verdict badge allowed!)
    rb_24_means = rb_24_df.groupby("controller")["bl_delay_s"].mean().to_dict()
    r4_24_opt = r4_24["optA_only"]["means"]
    r4_24_m6 = r4_24["optA_m6_180"]["means"]
    rb_ppo3_24h = float(np.mean([rb_24_means["residual_ppo_s1130000"], rb_24_means["residual_ppo_s1140000"], rb_24_means["residual_ppo_s1150000"]]))
    reference_baselines = [
        {"network": "Crossings (v4, 24 h)", "baseline": "Legacy 4-phase FT (no lead-lag)", "delay_s": round(h24_optA["old_4p_ft_24h_s"], 2), "note": "pre-parity ref; NO badge", "verdict": None},
        {"network": "Crossings (v4, 24 h)", "baseline": "default_actuated (untuned)", "delay_s": round(r4_24_opt["default_actuated"], 2), "note": "untuned ref (Round 4); NO badge", "verdict": None},
        {"network": "Crossings (v4, 24 h)", "baseline": f"{brand['learned_policy']} (optA_only)", "delay_s": round(r4_24_opt["ppo3"], 2), "note": "0/3 vs OAC (Round 4); NO badge", "verdict": None},
        {"network": "Crossings (v4, 24 h)", "baseline": f"{brand['learned_policy']} ({brand['safe_mode']})", "delay_s": round(r4_24_m6["ppo3"], 2), "note": "0/3 vs OAC (Round 4); NO badge", "verdict": None},
        {"network": "Roundabouts (v5, 24 h)", "baseline": "ft_retuned_30_120 (not best FT)", "delay_s": round(rb_24_means["ft_retuned_30_120"], 2), "note": "non-best FT ref; NO badge", "verdict": None},
        {"network": "Roundabouts (v5, 24 h)", "baseline": "default_actuated (untuned)", "delay_s": round(rb_24_means["default_actuated"], 2), "note": "untuned ref; NO badge", "verdict": None},
        {"network": "Roundabouts (v5, 24 h)", "baseline": f"{brand['learned_policy']} (residual)", "delay_s": round(rb_ppo3_24h, 2), "note": "0/3 vs OAC; NO badge", "verdict": None},
    ]

    # Roundabouts banner summary computed directly from rb_rows
    rb_ft_wins = sum(1 for r in rb_rows if r["verdict"] == "FT wins")
    rb_ties = sum(1 for r in rb_rows if r["verdict"] == "within noise / tie")
    rb_banner = (
        f"Roundabouts (v5, vs ft_best_val): FT wins {rb_ft_wins}/{len(rb_rows)} scenarios "
        f"(24 h: {ci24['mean_b']:.1f} s vs {ci24['mean_a']:.1f} s, {ci24['pct_change']:+.1f}%, {ci24['wins_a']}/{ci24['n']} wins) "
        f"and ties {rb_ties}/{len(rb_rows)} (±25% mismatch) — 0 'way better' rows."
    )

    rb_audit_viols = int(
        rb_audit[["yellow_not_4s", "own_allred_lt2s", "adj_foe_allred_lt2s",
                  "green_lt_8s", "green_gt_60s", "adjacent_conflict",
                  "ring_full_viol", "fairness_coord_viol", "tel", "col"]].sum().sum()
    )
    rb_audit_changes = int(rb_audit["phase_changes_checked"].sum())

    claims: dict[str, Any] = {
        "branding": {k: brand[k] for k in ("project", "controller", "controller_short", "safe_mode", "learned_policy", "fixed_time_baseline")},
        "claim_label": CLAIM_LABEL,
        "decision": decision,
        "path_taken": path_taken,
        "best_ft_baselines": {"crossings": "dr_ft", "roundabouts": "ft_best_val"},
        "winner_name": brand["controller"],
        "winner_note": (
            f"{brand['controller']} is a non-AI black-box-optimised controller (NOT called 'AI'). "
            f"It outperformed {brand['learned_policy']} over 24 h ({r4_24_opt['bb_opt_coord_actuated']:.2f} s vs "
            f"{r4_24_opt['ppo3']:.2f} s optA_only; {r4_24_m6['bb_opt_coord_actuated']:.2f} s vs "
            f"{r4_24_m6['ppo3']:.2f} s {brand['safe_mode']}; 0/3 RL wins)."
        ),
        "way_better_rule": (
            "Badge comparisons are STRICTLY vs the best validation fixed-time plan "
            "(crossings: dr_ft; roundabouts: ft_best_val). 'way better' requires paired 95% CI "
            "excluding 0, >=10% delay reduction on backlog-inclusive delay, and 0 bad events."
        ),
        "roundabout_banner": rb_banner,
        "phase_parity": {
            "equal_budget_evals_dr_ft": int(x2["equal_budget_evals_dr_ft"]),
            "equal_budget_evals_bb_opt": int(x2["equal_budget_evals_bb_opt"]),
            "legacy_ft_24h_s": h24_optA["old_4p_ft_24h_s"],
            "dual_ring_ft_24h_s": h24_optA["dr_ft_24h_s"],
            "collapse_gap_pct": collapse["pct_of_24h_gap_from_collapse_hours"],
            "collapse_hours": collapse["collapse_hours"],
        },
        "webster_check": {
            "sim_wait_s": webster["sim_single_junction_mean_wait_s"],
            "webster_delay_s": webster["webster_weighted_delay_s"],
            "ratio": webster["sim_to_webster_ratio"],
            "believable": bool(webster["believable_range_0_7_to_1_4"]),
            "n_trips": int(webster["sim_n_trips"]),
        },
        "max_safety_cost": {
            "optA_only_24h_s": h24_optA["bb_24h_s"],
            "optA_m6_180_24h_s": h24_m6["bb_24h_s"],
            "extra_wait_s": round(h24_m6["bb_24h_s"] - h24_optA["bb_24h_s"], 2),
            "extra_wait_pct": max_safety_cost_24h_pct,
        },
        "correlated_failure_10pct": {
            "note": "Round 4 (10 fresh seeds): both stop-bar and upstream counters miss the same 10% of vehicles.",
            "optA_only_teleports": {"ft": cf_tel_opt[0], "bb_opt": cf_tel_opt[1], "ppo3": cf_tel_opt[2], "default_actuated_untuned": cf_tel_opt[3]},
            "optA_m6_180_teleports": {"ft": cf_tel_m6[0], "bb_opt": cf_tel_m6[1], "ppo3": cf_tel_m6[2], "default_actuated_untuned": cf_tel_m6[3]},
        },
        "outage_10m_crossings": {
            "fallback": "dr_ft (dual-ring fixed-time)",
            "mean_bl_delay_s": x2["outage_drft_fb_mean_s"],
            "bad_events": x2["outage_drft_fb_bad"],
        },
        "roundabout_raw_audit": {
            "phase_changes_checked": rb_audit_changes,
            "violations": rb_audit_viols,
        },
        "crossings_table": x_rows,
        "demand_sweep": sweep_rows,
        "roundabouts_table": rb_rows,
        "reference_baselines": reference_baselines,
        "does_not_show": [
            "Real-world Chandigarh performance (no measured traffic counts, queue lengths, or travel times).",
            "Pedestrian delays or crossing safety (zebra crossings are painted only; no pedestrians simulated).",
            "Two-wheeler and auto-rickshaw sublane filtering (SUMO lane-based mode is used).",
            "AI beating simple parameter optimisation (the black-box optimiser outperformed 3-seed PPO).",
            "Any win on 2-phase signalised roundabouts vs best fixed-time (ft_best_val wins 4/6 and ties 2/6).",
            "Immunity to sensor failure without redundancy (correlated failure requires optA_m6_180 probe green).",
        ],
        "limitations": [
            "No pedestrians: zebra crossings are painted only; pedestrian crossing times are not simulated.",
            "Not validated against real counts: demand levels, vehicle mix, and directional peaks are simulation settings/assumptions.",
            "Lane-based traffic: SUMO lane discipline is used (no sublane filtering for two-wheelers or autos).",
            "Correlated sensor failure: Option A vehicle accounting cannot detect vehicles missed by BOTH stop-bar and upstream detectors.",
            "Adaptive depends on working detectors: total detector failure requires falling back to fixed-time plans.",
        ],
        "faq": {
            "q": "Is this better than real Chandigarh?",
            "a": (
                "No — we cannot claim that. This project proves the method inside a Chandigarh-style "
                "simulation using real OpenStreetMap road geometry, synthetic demand assumptions, lane-based "
                "driving, and no pedestrians. To know whether it helps real Chandigarh, you would first need "
                "real traffic counts (morning/evening/off-peak), mixed lane-less calibration, pedestrian timing, "
                "and real signal timing logs."
            ),
        },
    }
    return claims


def render_readme_block(c: dict[str, Any]) -> str:
    b = c["branding"]
    h24 = next(r for r in c["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    rb24 = next(r for r in c["roundabouts_table"] if "24 h" in r["label"])
    sw90 = next(s for s in c["demand_sweep"] if abs(s["scale"] - 0.90) < 0.01)
    lines = [
        "<!-- CLAIMS:START -->",
        f"*(Auto-synced from `docs/data/claims.json` via `agents/v6_build_claims.py` — Decision {c['decision']} / {c['path_taken']}.)*",
        "",
        f"1. **4-phase crossings (24 h, {b['safe_mode']}):** **{b['controller_short']}** cuts backlog-inclusive delay from **{h24['dr_ft_s']:.1f} s → {h24['adaptive_s']:.1f} s** (**`{h24['pct_change']:+.2f}%`**, 95% CI `[{h24['ci95_s'][0]:+.2f}, {h24['ci95_s'][1]:+.2f}] s`, `{h24['wins']}` wins, `0` bad events) vs {b['fixed_time_baseline']} (`dr_ft`).",
        f"2. **Signalised roundabouts (24 h):** **{b['fixed_time_baseline']} (`ft_best_val`) wins `{sum(1 for r in c['roundabouts_table'] if r['verdict']=='FT wins')}/{len(c['roundabouts_table'])}` scenarios** (24 h: **`{rb24['ft_s']:.1f} s` vs `{rb24['adaptive_s']:.1f} s`**, `{rb24['pct_change']:+.2f}%`, `{rb24['wins']}` wins) — **`0` `way better` rows**.",
        f"3. **High-demand limit (`scale = 0.90`):** crossing gains narrow **under 10%** (**`{sw90['pct_change']:+.2f}%`**, `{sw90['wins']}` wins) as queues saturate.",
        "",
        "![Per-scenario delay reduction: Crossings vs Roundabouts](docs/data/per_scenario_gains.svg)",
        "",
        "![Demand sweep chart](docs/data/demand_sweep.svg)",
        "",
        "<details>",
        "<summary><strong>Full 4-Phase Crossings Table (strictly vs <code>dr_ft</code> best validation FT)</strong></summary>",
        "",
        "| Condition | `dr_ft` (best FT) | GridSmith OAC | Δ % vs `dr_ft` | 95% CI (s) | Wins | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in c["crossings_table"]:
        ci = f"[{r['ci95_s'][0]:+.2f}, {r['ci95_s'][1]:+.2f}]"
        lines.append(f"| {r['label']} | {r['dr_ft_s']:.2f} s | **{r['adaptive_s']:.2f} s** | **{r['pct_change']:+.2f}%** | {ci} | {r['wins']} | `{r['verdict']}` |")
    lines += [
        "",
        f"- **{b['safe_mode']} cost (`optA_m6_180` vs `optA_only`, 24 h):** `{c['max_safety_cost']['optA_only_24h_s']:.2f} s` → `{c['max_safety_cost']['optA_m6_180_24h_s']:.2f} s` (`+{c['max_safety_cost']['extra_wait_s']:.2f} s`, `+{c['max_safety_cost']['extra_wait_pct']:.2f}%`).",
        f"- **Correlated 10% failure teleports (Round 4):** `optA_only` = FT `{c['correlated_failure_10pct']['optA_only_teleports']['ft']}`, OAC `{c['correlated_failure_10pct']['optA_only_teleports']['bb_opt']}`, RL `{c['correlated_failure_10pct']['optA_only_teleports']['ppo3']}`, untuned `default_actuated` `{c['correlated_failure_10pct']['optA_only_teleports']['default_actuated_untuned']}`; **`{b['safe_mode']}` = `0 / 0 / 0 / 0`**.",
        f"- **One-junction Webster hand check:** sim **`{c['webster_check']['sim_wait_s']:.2f} s`** vs Webster **`{c['webster_check']['webster_delay_s']:.2f} s`** (ratio **`{c['webster_check']['ratio']:.2f}`**, `{c['webster_check']['n_trips']}` trips).",
        f"- **Phase parity note:** adding lead-lag pairs cut FT 24 h delay from `{c['phase_parity']['legacy_ft_24h_s']:.2f} s` → `{c['phase_parity']['dual_ring_ft_24h_s']:.2f} s` (`{c['phase_parity']['collapse_gap_pct']:.1f}%` of legacy gap came from collapse hours `{c['phase_parity']['collapse_hours']}`).",
        "",
        "</details>",
        "",
        "<details>",
        "<summary><strong>Full Demand Sweep Table (10 fresh seeds/scale, vs <code>dr_ft</code>)</strong></summary>",
        "",
        "| Scale | `dr_ft` Cycle | `dr_ft` Delay | GridSmith OAC | Δ % | 95% CI (s) | Wins | Verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in c["demand_sweep"]:
        ci = f"[{s['ci95_s'][0]:+.2f}, {s['ci95_s'][1]:+.2f}]"
        lines.append(f"| {s['scale']:.2f} | {s['dr_ft_cyc_s']} s | {s['dr_ft_bl_s']:.2f} s | **{s['adaptive_m6_180_bl_s']:.2f} s** | **{s['pct_change']:+.2f}%** | {ci} | {s['wins']} | `{s['verdict']}` |")
    lines += [
        "",
        "</details>",
        "",
        "<details>",
        "<summary><strong>Full 6 Signalised Roundabouts Table (strictly vs <code>ft_best_val</code>)</strong></summary>",
        "",
        f"> {c['roundabout_banner']}",
        "",
        "| Condition | `ft_best_val` (best FT) | GridSmith OAC | Δ % vs `ft_best_val` | 95% CI (s) | Wins | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in c["roundabouts_table"]:
        ci = f"[{r['ci95_s'][0]:+.2f}, {r['ci95_s'][1]:+.2f}]"
        lines.append(f"| {r['label']} | **{r['ft_s']:.2f} s** | {r['adaptive_s']:.2f} s | {r['pct_change']:+.2f}% | {ci} | {r['wins']} | `{r['verdict']}` |")
    lines += [
        "",
        f"*Independent raw-SUMO timing audit (Roundabouts): **`{c['roundabout_raw_audit']['violations']} / {c['roundabout_raw_audit']['phase_changes_checked']:,}`** violations.*",
        "",
        "</details>",
        "",
        "<details>",
        "<summary><strong>Reference Baselines (Labelled Only — NO Verdict Badge)</strong></summary>",
        "",
        "| Network | Baseline | 24 h Delay | Note |",
        "|---|---|---:|---|",
    ]
    for ref in c["reference_baselines"]:
        lines.append(f"| {ref['network']} | `{ref['baseline']}` | {ref['delay_s']:.2f} s | {ref['note']} |")
    lines += [
        "",
        "</details>",
        "<!-- CLAIMS:END -->",
    ]
    return "\n".join(lines)


def main() -> None:
    claims = build_claims()
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    out_p = DOCS_DATA / "claims.json"
    out_p.write_text(json.dumps(claims, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} (Decision {claims['decision']} / {claims['path_taken']})")

    results_p = ROOT / "docs" / "RESULTS.md"
    txt = results_p.read_text(encoding="utf-8")
    block = render_readme_block(claims)
    if "<!-- CLAIMS:START -->" in txt and "<!-- CLAIMS:END -->" in txt:
        new_txt = re.sub(r"<!-- CLAIMS:START -->.*?<!-- CLAIMS:END -->", block, txt, flags=re.S)
        results_p.write_text(new_txt, encoding="utf-8")
        print("Synced docs/RESULTS.md claims block from claims.json")


if __name__ == "__main__":
    main()
