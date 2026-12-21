"""Part 1 item 4: Fair Coordinated Fixed-Time sweep on Chandigarh 3x2 grid (Stage 2b val seeds).

Sweeps cycle length, green-wave offset step (in the peak direction), and Udyog 2-lane arterial
split boost across s2b_val_5 ([710113..718531]) for each scenario (morning, evening, offpeak).
Selects the best coordinated fixed-time plan per scenario strictly by:
  0 teleports, 0 collisions, 0 violations -> fewest collapses -> lowest backlog-inclusive delay.
"""

from __future__ import annotations

import json
import os
import sys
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

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    FixedTimeGridController,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)

S2B_VAL_SEEDS = (710113, 712217, 714319, 716429, 718531)
SCENARIOS = ("morning", "evening", "offpeak")
VAL_DIR = ROOT / "demand" / "chandigarh_3x2" / "s2b_val"
OUT_DIR = ROOT / "results" / "chandigarh_3x2" / "stage2b"
TI_DIR = OUT_DIR / "tripinfo_ft_sweep"


def build_greens_for_cycle(
    cfg: dict[str, Any], scenario: str, cycle_s: int, u_sl_boost_s: int = 0
) -> dict[str, list[int]]:
    """Compute proportional 4-pair greens matching exact cycle_s ( respecting min_green=8, max_green=60 )."""
    sc = cfg["demand"]["scenarios"][scenario]
    nw = float(sc["arterial_nw_vph"])
    se = float(sc["arterial_se_vph"])
    cr = float(sc["cross_arm_vph"])
    art = max(nw, se)
    clr_tot = 4 * (int(cfg["signal_timings"]["yellow_time"]) + int(cfg["signal_timings"]["all_red_time"]))  # 24 s
    min_g = int(cfg["signal_timings"]["min_green"])
    max_g = int(cfg["signal_timings"]["max_green"])
    eff_g = max(4 * min_g, int(cycle_s) - clr_tot)

    greens: dict[str, list[int]] = {}
    for j in ("D1", "D2", "D3", "U1", "U2", "U3"):
        is_d = j.startswith("D")
        sat_sl = (4200.0 * 0.88) if is_d else (2850.0 * 0.88)
        y1 = (art * 0.85) / sat_sl
        y2 = (art * 0.15) / (1450.0 * 0.72)
        y3 = (cr * 0.85) / (2850.0 * 0.85)
        y4 = (cr * 0.15) / (1450.0 * 0.72)
        ys = [max(0.04, y1), max(0.04, y2), max(0.04, y3), max(0.04, y4)]
        ysum = sum(ys)
        gs = [max(min_g, min(max_g, int(round(eff_g * y / ysum)))) for y in ys]
        # Rebalance exact sum to eff_g
        for _ in range(abs(eff_g - sum(gs)) + 5):
            diff = eff_g - sum(gs)
            if diff == 0:
                break
            order = [0, 1, 2, 3] if diff > 0 else [0, 2, 1, 3]
            changed = False
            for idx in order:
                if diff > 0 and gs[idx] < max_g:
                    gs[idx] += 1; changed = True; break
                if diff < 0 and gs[idx] > min_g:
                    gs[idx] -= 1; changed = True; break
            if not changed:
                break
        if not is_d and u_sl_boost_s > 0:
            take = min(u_sl_boost_s, max_g - gs[0], gs[2] - min_g)
            if take > 0:
                gs[0] += take
                gs[2] -= take
        greens[j] = gs
    return greens


def build_offsets(scenario: str, cycle_s: int, step_off_s: int) -> dict[str, int]:
    s1 = int(step_off_s) % int(cycle_s)
    s2 = (2 * int(step_off_s)) % int(cycle_s)
    if scenario == "morning":  # heavy NW: D3 -> D2 -> D1, U3 -> U2 -> U1
        return {"D3": 0, "D2": s1, "D1": s2, "U3": 0, "U2": s1, "U1": s2}
    # evening heavy SE (and balanced offpeak default): D1 -> D2 -> D3, U1 -> U2 -> U3
    return {"D1": 0, "D2": s1, "D3": s2, "U1": 0, "U2": s1, "U3": s2}


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    sc = str(task["scenario"])
    seed = int(task["seed"])
    cyc = int(task["cycle_s"])
    off = int(task["offset_step_s"])
    boost = int(task["u_sl_boost_s"])
    rp = Path(task["route_path"])
    ti = Path(task["tripinfo_path"])

    greens = build_greens_for_cycle(cfg, sc, cyc, boost)
    offsets = build_offsets(sc, cyc, off)
    ctrl = FixedTimeGridController(specs, cfg, greens, offsets)
    r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    sched = parse_route_departs_and_origins(rp)
    xm = compute_xml_metrics(ti, sched)
    r.update({
        "scenario": sc,
        "cycle_s": cyc,
        "offset_step_s": off,
        "u_sl_boost_s": boost,
        "plan_id": f"C{cyc}_O{off}_B{boost}",
        "backlog_incl_delay_s": round(xm["backlog_incl_delay_s"], 4),
        "backlog_incl_max_s": round(xm["backlog_incl_max_s"], 4),
        "xml_avg_dd_s": round(xm["xml_avg_dd_s"], 4),
    })
    return r


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TI_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_grid_config()

    for sc in SCENARIOS:
        for s in S2B_VAL_SEEDS:
            rp = VAL_DIR / f"{sc}_seed{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(cfg, sc, s, rp)

    # Focused, realistic sweep grid per scenario (keeps total ~200 val runs, ~4 min on 10 workers)
    candidates: dict[str, list[tuple[int, int, int]]] = {
        "morning": [
            (c, o, b)
            for c in (96, 108, 120, 132, 144)
            for o in (0, 50, 62, 74)
            for b in (0, 6)
        ],
        "evening": [
            (c, o, b)
            for c in (96, 108, 120, 132, 144)
            for o in (0, 50, 62, 74)
            for b in (0, 6)
        ],
        "offpeak": [
            (c, o, 0)
            for c in (56, 64, 72, 84, 96)
            for o in (0, 28, 42, 60)
        ],
    }

    # First screen with 3 seeds for speed, then confirm top-5 per scenario on all 5 seeds
    screen_seeds = S2B_VAL_SEEDS[:3]
    tasks = []
    for sc, cands in candidates.items():
        for c, o, b in cands:
            for s in screen_seeds:
                tasks.append({
                    "scenario": sc, "cycle_s": c, "offset_step_s": o, "u_sl_boost_s": b, "seed": s,
                    "route_path": str(VAL_DIR / f"{sc}_seed{s}.rou.xml"),
                    "tripinfo_path": str(TI_DIR / f"{sc}_C{c}_O{o}_B{b}_s{s}.xml"),
                })

    print(f"[Fair FT Sweep] Screening {len(tasks)} runs ({len(candidates['morning'])} M + {len(candidates['evening'])} E + {len(candidates['offpeak'])} O x 3 seeds)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_worker, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 60 == 0 or i == len(tasks):
                print(f"  screened {i}/{len(tasks)}", flush=True)
    sdf = pd.DataFrame(rows)

    # Confirm top-5 plans per scenario on remaining 2 val seeds
    extra_tasks = []
    for sc in SCENARIOS:
        sub = sdf[sdf["scenario"] == sc]
        g = sub.groupby(["cycle_s", "offset_step_s", "u_sl_boost_s", "plan_id"]).agg(
            bl=("backlog_incl_delay_s", "mean"),
            col=("collapsed", "sum"),
            tel=("teleports", "sum"),
            coll=("collisions", "sum"),
        ).reset_index()
        g = g.sort_values(["tel", "coll", "col", "bl"])
        for _, r in g.head(5).iterrows():
            for s in S2B_VAL_SEEDS[3:]:
                c, o, b = int(r["cycle_s"]), int(r["offset_step_s"]), int(r["u_sl_boost_s"])
                extra_tasks.append({
                    "scenario": sc, "cycle_s": c, "offset_step_s": o, "u_sl_boost_s": b, "seed": s,
                    "route_path": str(VAL_DIR / f"{sc}_seed{s}.rou.xml"),
                    "tripinfo_path": str(TI_DIR / f"{sc}_C{c}_O{o}_B{b}_s{s}.xml"),
                })
    print(f"[Fair FT Sweep] Confirming top-5/scenario on remaining 2 val seeds ({len(extra_tasks)} runs)...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_worker, t) for t in extra_tasks]):
            rows.append(fut.result())

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "fair_ft_sweep_runs.csv", index=False)

    summ = df.groupby(["scenario", "plan_id", "cycle_s", "offset_step_s", "u_sl_boost_s"]).agg(
        n=("seed", "count"),
        wait_s=("avg_waiting_time_s", "mean"),
        bl_delay_s=("backlog_incl_delay_s", "mean"),
        maxw_s=("max_waiting_time_s", "max"),
        tput_pct=("throughput_pct_of_demand", "mean"),
        pend_end=("pending_end", "mean"),
        collapsed=("collapsed", "sum"),
        tel=("teleports", "sum"),
        col=("collisions", "sum"),
        viol=("safety_violations", "sum"),
    ).reset_index().sort_values(["scenario", "n", "tel", "col", "viol", "collapsed", "bl_delay_s"],
                                ascending=[True, False, True, True, True, True, True])
    summ.to_csv(OUT_DIR / "fair_ft_sweep_summary.csv", index=False)

    best_plans: dict[str, Any] = {}
    print("\n=== BEST COORDINATED FIXED-TIME PLANS (s2b_val_5, 5 seeds) ===")
    for sc in SCENARIOS:
        top5 = summ[(summ["scenario"] == sc) & (summ["n"] == 5)].head(5)
        print(f"\n  [{sc}]")
        print(top5.round(2).to_string(index=False))
        b = top5.iloc[0]
        c, o, boost = int(b["cycle_s"]), int(b["offset_step_s"]), int(b["u_sl_boost_s"])
        best_plans[sc] = {
            "plan_id": str(b["plan_id"]),
            "cycle_s": c,
            "offset_step_s": o,
            "u_sl_boost_s": boost,
            "greens_by_j": build_greens_for_cycle(cfg, sc, c, boost),
            "offsets_by_j": build_offsets(sc, c, o),
            "val_wait_s": round(float(b["wait_s"]), 4),
            "val_bl_delay_s": round(float(b["bl_delay_s"]), 4),
            "val_collapsed": int(b["collapsed"]),
        }

    (OUT_DIR / "fair_ft_best_plans.json").write_text(json.dumps(best_plans, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'fair_ft_best_plans.json'}")


if __name__ == "__main__":
    main()
