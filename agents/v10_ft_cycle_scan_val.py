"""Validation-only fixed-time cycle scan for roundabouts (morning & evening).

Scans cycles 50, 60, 70, 80, 88 s alongside current 90 s ft_best_val, keeping the
exact same split proportions (main / effective_green) and safety rules (yellow 4 s,
all-red 2 s, min_green 8 s, max_green 60 s, ring-full gate 80%, offsets 0).

Uses ONLY validation seeds v5_val_5 (never touches any test seed).
Does NOT replace ft_best_val. Does NOT print CIs for n < 10 (prints per-seed values).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_tune_baselines import compute_bl_delay
from envs.roundabout_env import (
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
FT_CUR_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
OUT_DIR = ROOT / "results" / "v10_ft_fairness_val"

VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening")
CYCLES = (50, 60, 70, 80, 88, 90)
CLEARANCE_S = 12  # 2 phases * (4 s yellow + 2 s all-red)


def _scaled_split(cur_pair: list[int], target_cycle: int) -> tuple[int, int]:
    gm_cur, gc_cur = int(cur_pair[0]), int(cur_pair[1])
    eff_cur = gm_cur + gc_cur
    if target_cycle == eff_cur + CLEARANCE_S:
        return gm_cur, gc_cur
    prop_main = gm_cur / eff_cur
    eff_new = target_cycle - CLEARANCE_S
    gm = max(8, min(60, int(round(eff_new * prop_main))))
    gc = eff_new - gm
    if gc < 8:
        gc = 8
        gm = eff_new - gc
    elif gc > 60:
        gc = 60
        gm = eff_new - gc
    assert 8 <= gm <= 60 and 8 <= gc <= 60 and gm + gc + CLEARANCE_S == target_cycle
    return gm, gc


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    sc, cyc, seed = str(task["sc"]), int(task["cycle_s"]), int(task["seed"])
    gm_d, gc_d = int(task["d_split"][0]), int(task["d_split"][1])
    gm_u, gc_u = int(task["u_split"][0]), int(task["u_split"][1])
    greens = {j: (gm_d, gc_d) if j.startswith("D") else (gm_u, gc_u) for j in specs}
    offs = {j: 0 for j in specs}
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_scan_{os.getpid()}_{sc}_{cyc}_{seed}.xml"
    r = run_roundabout_episode(
        NET, rp, seed, FixedTimeRoundaboutController(specs, greens, offs), specs, tripinfo_file=ti
    )
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "scenario": sc,
        "cycle_s": cyc,
        "d_main": gm_d,
        "d_cross": gc_d,
        "u_main": gm_u,
        "u_cross": gc_u,
        "seed": seed,
        "bl_delay_s": round(float(bl), 3),
        "avg_wait_s": round(float(r["avg_waiting_time_s"]), 3),
        "max_wait_s": round(float(r.get("max_waiting_time_s", 0.0)), 1),
        "collapsed": int(r["collapsed"]),
        "teleports": int(r["teleports"]),
        "collisions": int(r["collisions"]),
        "safety_violations": int(r["safety_violations"]),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cur_ft = json.loads(FT_CUR_PATH.read_text(encoding="utf-8"))

    tasks: list[dict[str, Any]] = []
    plan_map: dict[tuple[str, int], dict[str, Any]] = {}
    for sc in SCENARIOS:
        d_cur = cur_ft[sc]["greens_by_j"]["D1"]
        u_cur = cur_ft[sc]["greens_by_j"]["U1"]
        for cyc in CYCLES:
            d_sp = _scaled_split(d_cur, cyc)
            u_sp = _scaled_split(u_cur, cyc)
            plan_map[(sc, cyc)] = {"d_split": list(d_sp), "u_split": list(u_sp)}
            for seed in VAL_SEEDS:
                tasks.append({
                    "sc": sc,
                    "cycle_s": cyc,
                    "d_split": d_sp,
                    "u_split": u_sp,
                    "seed": seed,
                })

    print(f"[Cycle Scan] Running {len(tasks)} validation episodes ({SCENARIOS} x {CYCLES} s x {len(VAL_SEEDS)} val seeds)...", flush=True)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_wk, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    df = pd.DataFrame(rows).sort_values(["scenario", "cycle_s", "seed"]).reset_index(drop=True)
    csv_path = OUT_DIR / "ft_cycle_scan_val_runs.csv"
    df.to_csv(csv_path, index=False)

    summary: dict[str, Any] = {
        "val_seeds": list(VAL_SEEDS),
        "cycles_s": list(CYCLES),
        "note": "Validation-only scan (n=5, no CIs printed). Current ft_best_val (90 s) NOT replaced.",
        "scenarios": {},
    }
    for sc in SCENARIOS:
        summary["scenarios"][sc] = {}
        print(f"\n=== {sc.upper()} (v5_val_5, n=5, per-seed bl_delay_s, no CI) ===")
        for cyc in CYCLES:
            sub = df[(df["scenario"] == sc) & (df["cycle_s"] == cyc)].sort_values("seed")
            sp = plan_map[(sc, cyc)]
            per_seed = {str(int(r["seed"])): float(r["bl_delay_s"]) for _, r in sub.iterrows()}
            per_seed_col = {str(int(r["seed"])): int(r["collapsed"]) for _, r in sub.iterrows()}
            mean_bl = float(sub["bl_delay_s"].mean())
            mean_wt = float(sub["avg_wait_s"].mean())
            n_col = int(sub["collapsed"].sum())
            n_bad = int((sub["teleports"] + sub["collisions"] + sub["safety_violations"]).sum())
            entry = {
                "cycle_s": cyc,
                "is_current_ft_best_val": bool(cyc == 90),
                "d_split": sp["d_split"],
                "u_split": sp["u_split"],
                "mean_bl_delay_s": round(mean_bl, 3),
                "mean_avg_wait_s": round(mean_wt, 3),
                "collapses": n_col,
                "bad_events": n_bad,
                "per_seed_bl_delay_s": per_seed,
                "per_seed_collapsed": per_seed_col,
            }
            summary["scenarios"][sc][str(cyc)] = entry
            tag = " [current]" if cyc == 90 else ""
            vals_str = ", ".join(f"{v:.2f}" for v in per_seed.values())
            print(
                f"  C={cyc:2d}s{tag:10s} D={tuple(sp['d_split'])} U={tuple(sp['u_split'])} | "
                f"mean_bl={mean_bl:6.3f}s  mean_wait={mean_wt:6.3f}s  col={n_col}/5  bad={n_bad} | "
                f"seeds=[{vals_str}]",
                flush=True,
            )

    sum_path = OUT_DIR / "ft_cycle_scan_val_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Cycle Scan] DONE in {(time.time() - t0) / 60.0:.2f} min -> {sum_path}")


if __name__ == "__main__":
    main()
