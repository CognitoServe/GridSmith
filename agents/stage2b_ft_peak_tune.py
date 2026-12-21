"""Refine coordinated Fixed-Time peak splits on s2b_val_5 so fair FT does not starve cross roads.

Tests realistic balanced 4-pair splits (where arterial right P2 doesn't starve cross SL P3)
plus green-wave offsets, keeping offpeak C64_O0_B0 (42.63 s, 0/5 collapses).
Saves updated fair_ft_best_plans.json strictly chosen on s2b_val_5.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from agents.stage2b_fair_ft_sweep import (
    OUT_DIR,
    S2B_VAL_SEEDS,
    TI_DIR,
    VAL_DIR,
    build_offsets,
)
from envs.grid_3x2_env import (
    FixedTimeGridController,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)

# Balanced peak candidates: (id, D_greens [SL, R, X_SL, X_R], U_greens) — all match same cycle!
PEAK_CANDS = [
    ("P1_54_18_24_12", [54, 18, 24, 12], [58, 16, 22, 12]),  # C=132
    ("P2_50_18_24_12", [50, 18, 24, 12], [54, 16, 22, 12]),  # C=128
    ("P3_46_18_22_10", [46, 18, 22, 10], [52, 16, 18, 10]),  # C=120
    ("P4_42_16_20_10", [42, 16, 20, 10], [48, 14, 18, 8]),   # C=112
    ("P5_38_14_18_10", [38, 14, 18, 10], [44, 12, 16, 8]),   # C=104
    ("P6_52_16_28_12", [52, 16, 28, 12], [56, 14, 26, 12]),  # C=132
    ("P7_48_16_26_10", [48, 16, 26, 10], [52, 14, 24, 10]),  # C=124
    ("P8_44_16_24_10", [44, 16, 24, 10], [48, 14, 22, 10]),  # C=118
    ("P9_36_14_20_10", [36, 14, 20, 10], [42, 12, 16, 10]),  # C=104
    ("P10_32_14_18_8", [32, 14, 18, 8], [38, 12, 14, 8]),    # C=96
]


def _worker(task: dict) -> dict:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    cid, gd, gu, off, sc, s = task["cid"], task["gd"], task["gu"], task["off"], task["sc"], task["seed"]
    cyc = sum(gd) + 24
    assert sum(gu) + 24 == cyc, f"Mismatched cycle {cid}: D={sum(gd)+24}, U={sum(gu)+24}"
    greens = {"D1": gd, "D2": gd, "D3": gd, "U1": gu, "U2": gu, "U3": gu}
    offsets = build_offsets(sc, cyc, off)
    rp = VAL_DIR / f"{sc}_seed{s}.rou.xml"
    ti = TI_DIR / f"pk_{cid}_O{off}_{sc}_s{s}.xml"
    r = run_grid_episode(str(rp), s, FixedTimeGridController(specs, cfg, greens, offsets), cfg, specs,
                         warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp))
    return {
        "plan_id": f"{cid}_O{off}", "cid": cid, "cycle_s": cyc, "offset_step_s": off,
        "scenario": sc, "seed": s,
        "wait_s": r["avg_waiting_time_s"], "bl_delay_s": round(xm["backlog_incl_delay_s"], 4),
        "maxw_s": r["max_waiting_time_s"], "tput_pct": r["throughput_pct_of_demand"],
        "pend_end": r["pending_end"], "collapsed": int(r["collapsed"]),
        "tel": int(r["teleports"]), "col": int(r["collisions"]), "viol": int(r["safety_violations"]),
    }


def main() -> None:
    tasks = [
        {"cid": cid, "gd": gd, "gu": gu, "off": off, "sc": sc, "seed": s}
        for cid, gd, gu in PEAK_CANDS
        for off in (0, 56, 68)
        for sc in ("morning", "evening")
        for s in S2B_VAL_SEEDS[:3]
    ]
    print(f"[FT Peak Refine] Screening {len(tasks)} runs (10 balanced splits x 3 offsets x M/E x 3 seeds)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_worker, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 45 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    sdf = pd.DataFrame(rows)
    # Confirm top-3 per scenario on remaining 2 val seeds
    cmap = {cid: (gd, gu) for cid, gd, gu in PEAK_CANDS}
    extra = []
    for sc in ("morning", "evening"):
        sub = sdf[sdf["scenario"] == sc]
        g = sub.groupby(["plan_id", "cid", "cycle_s", "offset_step_s"]).agg(
            col=("collapsed", "sum"), bl=("bl_delay_s", "mean"), tel=("tel", "sum"), coll=("col", "sum")
        ).reset_index().sort_values(["tel", "coll", "col", "bl"])
        for _, rr in g.head(3).iterrows():
            gd, gu = cmap[str(rr["cid"])]
            for s in S2B_VAL_SEEDS[3:]:
                extra.append({"cid": str(rr["cid"]), "gd": gd, "gu": gu, "off": int(rr["offset_step_s"]), "sc": sc, "seed": s})

    print(f"[FT Peak Refine] Confirming top-3/scenario on remaining 2 val seeds ({len(extra)} runs)...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_worker, t) for t in extra]):
            rows.append(fut.result())

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "fair_ft_peak_refine_runs.csv", index=False)
    summ = df.groupby(["scenario", "plan_id", "cid", "cycle_s", "offset_step_s"]).agg(
        n=("seed", "count"), wait_s=("wait_s", "mean"), bl_delay_s=("bl_delay_s", "mean"),
        maxw_s=("maxw_s", "max"), tput_pct=("tput_pct", "mean"), pend_end=("pend_end", "mean"),
        collapsed=("collapsed", "sum"), tel=("tel", "sum"), col=("col", "sum"), viol=("viol", "sum"),
    ).reset_index().sort_values(["scenario", "n", "tel", "col", "viol", "collapsed", "bl_delay_s"],
                                ascending=[True, False, True, True, True, True, True])
    summ.to_csv(OUT_DIR / "fair_ft_peak_refine_summary.csv", index=False)

    best_path = OUT_DIR / "fair_ft_best_plans.json"
    best = json.loads(best_path.read_text(encoding="utf-8"))
    for sc in ("morning", "evening"):
        top = summ[(summ["scenario"] == sc) & (summ["n"] == 5)]
        print(f"\n[{sc} — 5 val seeds]")
        print(top.round(2).to_string(index=False))
        b = top.iloc[0]
        if float(b["bl_delay_s"]) < float(best[sc]["val_bl_delay_s"]) or int(b["collapsed"]) < int(best[sc]["val_collapsed"]):
            gd, gu = cmap[str(b["cid"])]
            cyc = int(b["cycle_s"])
            off = int(b["offset_step_s"])
            best[sc] = {
                "plan_id": str(b["plan_id"]),
                "cycle_s": cyc,
                "offset_step_s": off,
                "greens_by_j": {"D1": gd, "D2": gd, "D3": gd, "U1": gu, "U2": gu, "U3": gu},
                "offsets_by_j": build_offsets(sc, cyc, off),
                "val_wait_s": round(float(b["wait_s"]), 4),
                "val_bl_delay_s": round(float(b["bl_delay_s"]), 4),
                "val_collapsed": int(b["collapsed"]),
            }
            print(f"  -> UPDATED {sc} best plan to {b['plan_id']} (bl={b['bl_delay_s']:.2f}s, col={int(b['collapsed'])}/5)")
    best_path.write_text(json.dumps(best, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
