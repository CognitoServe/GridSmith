"""Part A (v5 Part 2b): Choose cross_fairness_wait_s strictly on v5_val_5 (no test tuning).

Also runs a read-only explanatory check on the burned D1 morning 1172757 starvation case.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_tune_baselines import apply_bb_rb6_params, compute_bl_delay
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
BB_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "bb_opt_rb6_params.json"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "part2b"
VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening", "offpeak")


def _wk(args):
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    thr, sc, seed, rp_str = args
    specs = parse_roundabout_specs(NET, META)
    bp = json.loads(BB_PATH.read_text(encoding="utf-8"))[sc]
    ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=float(thr))
    apply_bb_rb6_params(ctrl, bp)
    ti = OUT_DIR / f"tmp_fa_{os.getpid()}_{thr}_{sc}_{seed}.xml"
    r = run_roundabout_episode(NET, Path(rp_str), seed, ctrl, specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, Path(rp_str))
    ti.unlink(missing_ok=True)
    return {
        "threshold_s": thr, "scenario": sc, "seed": seed,
        "bl_delay_s": round(bl, 3), "avg_wait_s": round(r["avg_waiting_time_s"], 3),
        "max_wait_s": round(r["max_waiting_time_s"], 1),
        "fairness_overrides": int(ctrl.fairness_overrides),
        "tel": int(r["teleports"]), "col": int(r["collisions"]),
        "viol": int(r["safety_violations"]), "collapsed": int(r["collapsed"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for thr in (0, 60, 90, 120):
        for sc in SCENARIOS:
            for s in VAL_SEEDS:
                rp = ROOT / "demand" / "v5_rb6" / "val" / f"{sc}_s{s}.rou.xml"
                tasks.append((thr, sc, s, str(rp)))
    print(f"[Part A] Sweeping cross_fairness_wait_s in (0, 60, 90, 120) on v5_val_5 ({len(tasks)} runs)...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(_wk, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "partA_fairness_val_runs.csv", index=False)
    sm = df.groupby("threshold_s").agg(
        bl_delay_s=("bl_delay_s", "mean"), avg_wait_s=("avg_wait_s", "mean"),
        mean_max_wait_s=("max_wait_s", "mean"), worst_max_wait_s=("max_wait_s", "max"),
        fairness_overrides=("fairness_overrides", "sum"),
        tel=("tel", "sum"), col=("col", "sum"), viol=("viol", "sum"), collapsed=("collapsed", "sum"),
    ).reset_index()
    sm.to_csv(OUT_DIR / "partA_fairness_val_summary.csv", index=False)
    print("\n=== PART A: FAIRNESS THRESHOLD SWEEP (v5_val_5) ===")
    print(sm.round(3).to_string(index=False))

    # Explanatory check only on burned D1 morning 1172757 (NOT used for selection!)
    burned_rp = ROOT / "demand" / "v5_rb6" / "test" / "morning_s1172757.rou.xml"
    if burned_rp.exists():
        print("\n=== EXPLANATORY ONLY (burned morning s1172757 D1 starvation check) ===")
        for thr in (0, 60, 90, 120):
            rr = _wk((thr, "morning", 1172757, str(burned_rp)))
            print(f"  thr={thr:3d}s -> tel={rr['tel']}  col={rr['col']}  maxW={rr['max_wait_s']:.0f}s  bl={rr['bl_delay_s']:.2f}s  overrides={rr['fairness_overrides']}")


if __name__ == "__main__":
    main()
