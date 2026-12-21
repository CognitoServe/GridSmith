"""Part 1 item 6 & GATE A: Fresh-seed evaluation on Chandigarh 3x2 grid (15 seeds x 3 scenarios).

Compares once (NO tuning on test seeds!):
  - fair_coordinated_ft   (sweep-selected on s2b_val_5)
  - actuated_dual_ring    (retuned ext=1.5s, gap=2.5s / equivalent to 2.0/3.0 on 1s ticks)
  - frozen_stage_d_v2_zeroshot (unchanged synthetic_3j checkpoint, parallel Dakshin & Udyog)
  - retuned_joint_s620000/s630000/s640000 (3-seed mean +- sd reported!)
  - shared_stage_d_s720000/s730000/s740000 (3-seed mean +- sd reported!)

Reports paired 95% bootstrap CIs on backlog-inclusive delay & avg wait, wins per seed,
per-approach waits, collapses, teleports, collisions, safety violations, recall firings/h,
and evaluates GATE A strictly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    ActuatedGridController,
    FixedTimeGridController,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)
from envs.stage_d_grid_env import evaluate_grid_ppo_episode
from envs.stage_d_shared_env import evaluate_shared_ppo_episode

S2B_TEST_SEEDS = (
    750113, 752217, 754319, 756429, 758531,
    760643, 762757, 764863, 766979, 769091,
    771203, 773317, 775429, 777541, 779657,
)
SCENARIOS = ("morning", "evening", "offpeak")
TEST_DIR = ROOT / "demand" / "chandigarh_3x2" / "s2b_test"
OUT_DIR = ROOT / "results" / "chandigarh_3x2" / "stage2b"
TI_DIR = OUT_DIR / "tripinfo_s2b_test"
FROZEN_V2_PATH = ROOT / "results" / "final" / "frozen_stage_d_v2_seed2000_51200.zip"
CLAIM_LABEL = "Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."


def bootstrap_ci_95(diffs: np.ndarray, n_boot: int = 10000, seed: int = 20261221) -> tuple[float, float, float]:
    """Return (mean, lo_95, hi_95) via paired percentile bootstrap."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    kind = str(task["kind"])
    ctrl_lbl = str(task["controller"])
    sc = str(task["scenario"])
    seed = int(task["seed"])
    rp = Path(task["route_path"])
    ti = Path(task["tripinfo_path"])

    if kind == "fair_ft":
        plan = task["plan"]
        ctrl = FixedTimeGridController(specs, cfg, plan["greens_by_j"], plan["offsets_by_j"])
        r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    elif kind == "actuated":
        ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5)
        r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    elif kind == "frozen_v2_zeroshot":
        model = PPO.load(str(FROZEN_V2_PATH), device="cpu")
        r = evaluate_grid_ppo_episode(model, str(rp), seed, cfg, specs, warmup_s=300, total_s=3900,
                                      tripinfo_file=str(ti), mode="zeroshot_frozen_v2")
    elif kind == "retuned_joint":
        model = PPO.load(str(task["model_path"]), device="cpu")
        r = evaluate_grid_ppo_episode(model, str(rp), seed, cfg, specs, warmup_s=300, total_s=3900,
                                      tripinfo_file=str(ti), mode="retuned_grid")
    elif kind == "shared_ppo":
        model = PPO.load(str(task["model_path"]), device="cpu")
        r = evaluate_shared_ppo_episode(model, str(rp), seed, cfg, specs, warmup_s=300, total_s=3900,
                                        tripinfo_file=str(ti))
    else:
        raise ValueError(f"Unknown kind: {kind}")

    sched = parse_route_departs_and_origins(rp)
    xm = compute_xml_metrics(ti, sched)
    meas_h = 1.0
    r.update({
        "controller": ctrl_lbl,
        "group": str(task["group"]),
        "scenario": sc,
        "backlog_incl_delay_s": round(xm["backlog_incl_delay_s"], 4),
        "backlog_incl_max_s": round(xm["backlog_incl_max_s"], 4),
        "xml_avg_wait_s": round(xm["xml_avg_wait_s"], 4),
        "xml_avg_travel_s": round(xm["xml_avg_travel_s"], 4),
        "xml_avg_dd_s": round(xm["xml_avg_dd_s"], 4),
        "lost_time_s_est": round(float(r["switches_per_hour"]) * 6.0, 1),
        "guard_overrides": 0,
        "recall_per_h": round(float(r["recall_triggers"]) / meas_h, 2),
        "tripinfo_xml": str(ti.relative_to(ROOT)),
    })
    return r


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--shared-dir", type=str, default=str(OUT_DIR / "stage_d_shared"))
    parser.add_argument("--shared-label", type=str, default="shared_stage_d")
    parser.add_argument("--include-dual-heads-dir", type=str, default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TI_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_grid_config()

    best_ft = json.loads((OUT_DIR / "fair_ft_best_plans.json").read_text(encoding="utf-8"))

    for sc in SCENARIOS:
        for s in S2B_TEST_SEEDS:
            rp = TEST_DIR / f"{sc}_seed{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(cfg, sc, s, rp)

    entries: list[dict[str, Any]] = [
        {"controller": "fair_coordinated_ft", "group": "fair_coordinated_ft", "kind": "fair_ft", "model_path": None},
        {"controller": "actuated_dual_ring", "group": "actuated_dual_ring", "kind": "actuated", "model_path": None},
        {"controller": "frozen_stage_d_v2_zeroshot", "group": "frozen_stage_d_v2_zeroshot", "kind": "frozen_v2_zeroshot", "model_path": None},
    ]
    for s in (620000, 630000, 640000):
        mp = ROOT / "results" / "chandigarh_3x2" / "stage_d_grid" / f"seed_{s}" / "best_stage_d_grid.zip"
        if mp.exists():
            entries.append({"controller": f"joint_s{s}", "group": "retuned_joint_3seed", "kind": "retuned_joint", "model_path": str(mp)})
    shared_dir = Path(args.shared_dir)
    for s in (720000, 730000, 740000):
        mp = shared_dir / f"seed_{s}" / "best_stage_d_shared.zip"
        if mp.exists():
            entries.append({"controller": f"{args.shared_label}_s{s}", "group": f"{args.shared_label}_3seed", "kind": "shared_ppo", "model_path": str(mp)})
    if args.include_dual_heads_dir:
        dh_dir = Path(args.include_dual_heads_dir)
        for s in (720000, 730000, 740000):
            mp = dh_dir / f"seed_{s}" / "best_stage_d_shared.zip"
            if mp.exists():
                entries.append({"controller": f"shared_dualhead_s{s}", "group": "shared_dualhead_3seed", "kind": "shared_ppo", "model_path": str(mp)})

    tasks = []
    for e in entries:
        for sc in SCENARIOS:
            for s in S2B_TEST_SEEDS:
                tasks.append({
                    "controller": e["controller"],
                    "group": e["group"],
                    "kind": e["kind"],
                    "model_path": e["model_path"],
                    "plan": best_ft[sc] if e["kind"] == "fair_ft" else None,
                    "scenario": sc,
                    "seed": s,
                    "route_path": str(TEST_DIR / f"{sc}_seed{s}.rou.xml"),
                    "tripinfo_path": str(TI_DIR / f"{e['controller']}_{sc}_s{s}.xml"),
                })

    print(f"[Stage 2b Test] Running {len(tasks)} runs ({len(entries)} controllers x 45 episodes) on {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_worker, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 45 == 0 or i == len(tasks):
                print(f"  completed {i}/{len(tasks)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "stage2b_test_runs.csv", index=False)

    # Per-controller summary
    csum = df.groupby(["group", "controller"]).agg(
        avg_wait_s=("avg_waiting_time_s", "mean"),
        bl_delay_s=("backlog_incl_delay_s", "mean"),
        m_bl_s=("backlog_incl_delay_s", lambda s: df.loc[s.index][df.loc[s.index, "scenario"] == "morning"]["backlog_incl_delay_s"].mean()),
        e_bl_s=("backlog_incl_delay_s", lambda s: df.loc[s.index][df.loc[s.index, "scenario"] == "evening"]["backlog_incl_delay_s"].mean()),
        o_bl_s=("backlog_incl_delay_s", lambda s: df.loc[s.index][df.loc[s.index, "scenario"] == "offpeak"]["backlog_incl_delay_s"].mean()),
        travel_s=("avg_travel_time_s", "mean"),
        maxw_worst=("max_waiting_time_s", "max"),
        tput_h=("throughput_per_hour", "mean"),
        switches_h=("switches_per_hour", "mean"),
        lost_time_s=("lost_time_s_est", "mean"),
        recall_h=("recall_per_h", "mean"),
        collapsed=("collapsed", "sum"),
        tel=("teleports", "sum"),
        col=("collisions", "sum"),
        viol=("safety_violations", "sum"),
    ).reset_index()
    csum.to_csv(OUT_DIR / "stage2b_test_controller_summary.csv", index=False)

    # Group-level 3-seed mean +- sd & paired 95% bootstrap CI vs actuated
    act = df[df["controller"] == "actuated_dual_ring"][["scenario", "seed", "avg_waiting_time_s", "backlog_incl_delay_s", "collapsed"]]
    act_bl_mean = float(act["backlog_incl_delay_s"].mean())
    act_col_per_45 = float(act["collapsed"].sum())

    group_rows = []
    for grp, gsub in df.groupby("group"):
        ctrls = sorted(gsub["controller"].unique())
        seed_bl_means = [float(gsub[gsub["controller"] == c]["backlog_incl_delay_s"].mean()) for c in ctrls]
        seed_w_means = [float(gsub[gsub["controller"] == c]["avg_waiting_time_s"].mean()) for c in ctrls]
        seed_cols = [int(gsub[gsub["controller"] == c]["collapsed"].sum()) for c in ctrls]
        # Paired diffs per (scenario, seed) averaged across the seeds in the group
        per_ss = gsub.groupby(["scenario", "seed"]).agg(
            bl=("backlog_incl_delay_s", "mean"),
            wt=("avg_waiting_time_s", "mean"),
        ).reset_index()
        mg = per_ss.merge(act, on=["scenario", "seed"], suffixes=("", "_act"))
        d_bl = mg["bl"].to_numpy() - mg["backlog_incl_delay_s"].to_numpy()
        d_wt = mg["wt"].to_numpy() - mg["avg_waiting_time_s"].to_numpy()
        bl_m, bl_lo, bl_hi = bootstrap_ci_95(d_bl)
        wt_m, wt_lo, wt_hi = bootstrap_ci_95(d_wt)
        pct_bl = 100.0 * bl_m / act_bl_mean
        pct_lo = 100.0 * bl_lo / act_bl_mean
        pct_hi = 100.0 * bl_hi / act_bl_mean
        wins_bl = int(np.sum(d_bl < 0))
        # Individual trial wins too
        raw_mg = gsub.merge(act, on=["scenario", "seed"], suffixes=("", "_act"))
        ind_wins = int((raw_mg["backlog_incl_delay_s"] < raw_mg["backlog_incl_delay_s_act"]).sum())
        ind_tot = int(len(raw_mg))

        tel_sum = int(gsub["teleports"].sum())
        col_sum = int(gsub["collisions"].sum())
        viol_sum = int(gsub["safety_violations"].sum())
        mean_col_per_45 = float(np.mean(seed_cols))

        # GATE A check per AI group
        gate_a_pass = (
            pct_bl <= -3.0
            and mean_col_per_45 <= act_col_per_45
            and tel_sum == 0 and col_sum == 0 and viol_sum == 0
        )
        group_rows.append({
            "group": grp,
            "n_train_seeds": len(ctrls),
            "avg_wait_mean_s": round(float(np.mean(seed_w_means)), 3),
            "avg_wait_sd_s": round(float(np.std(seed_w_means, ddof=1)) if len(ctrls) > 1 else 0.0, 3),
            "bl_delay_mean_s": round(float(np.mean(seed_bl_means)), 3),
            "bl_delay_sd_s": round(float(np.std(seed_bl_means, ddof=1)) if len(ctrls) > 1 else 0.0, 3),
            "diff_bl_vs_act_s": round(bl_m, 3),
            "ci95_bl_lo_s": round(bl_lo, 3),
            "ci95_bl_hi_s": round(bl_hi, 3),
            "pct_bl_vs_act": round(pct_bl, 2),
            "ci95_pct_lo": round(pct_lo, 2),
            "ci95_pct_hi": round(pct_hi, 2),
            "diff_wt_vs_act_s": round(wt_m, 3),
            "ci95_wt_lo_s": round(wt_lo, 3),
            "ci95_wt_hi_s": round(wt_hi, 3),
            "wins_of_45_paired": f"{wins_bl}/45",
            "ind_wins": f"{ind_wins}/{ind_tot}",
            "col_per_45_mean": round(mean_col_per_45, 2),
            "col_per_45_list": str(seed_cols),
            "tel": tel_sum,
            "collisions": col_sum,
            "viol": viol_sum,
            "gate_a_pass": bool(gate_a_pass),
        })

    gdf = pd.DataFrame(group_rows)
    gdf.to_csv(OUT_DIR / "stage2b_test_group_summary_gate_a.csv", index=False)

    print(f"\n=== STAGE 2b FRESH TEST RESULTS (15 seeds x 3 scenarios = 45/ctrl) ===")
    print(f"CLAIM LABEL: {CLAIM_LABEL}\n")
    print("--- Per-Controller ---")
    print(csum.round(2).to_string(index=False))
    print("\n--- Group 3-Seed Means & Paired 95% Bootstrap CIs vs Actuated (GATE A) ---")
    print(gdf.to_string(index=False))

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 5.2))
    labels = list(gdf["group"])
    vals = list(gdf["bl_delay_mean_s"])
    errs = list(gdf["bl_delay_sd_s"])
    colors = ["#777777" if "ft" in l else ("#4285F4" if "actuated" in l else ("#34A853" if "shared" in l else "#FBBC05")) for l in labels]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, yerr=errs, capsize=5, color=colors, edgecolor="#222222", linewidth=0.7)
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.5, f"{v:.1f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Backlog-Inclusive Delay (s/veh)")
    ax.set_title(f"Stage 2b Fresh Test (15 seeds x 3 scenarios) — 3-Seed Means ± SD\n{CLAIM_LABEL}", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2b_gate_a_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
