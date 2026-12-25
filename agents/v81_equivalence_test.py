"""Item 4 (v8.1): Equivalence test on 10 validation seeds (v5_val_5 + v8_rb_val_extra_5).

Configures the fixed ActuatedRoundaboutController (off-by-one fixed, synchronized_pairs=True,
hold_clamp_max_s=60.0, cross_min_hold_by_j=gc, cross_fairness_wait_s=0.0) to reproduce
ft_best_val exactly on all 3 scenarios x 10 validation seeds.

Pass rule: paired 95% CI of (adaptive_emulation - ft_best_val) includes 0, AND
switches/hour match!

Outputs:
  results/v81_roundabouts/equivalence_10val.csv
  results/v81_roundabouts/equivalence_summary.json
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

from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v5_part2_tune_baselines import compute_bl_delay
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
FT_OLD_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
FT_NEW_PATH = ROOT / "results" / "v5_roundabouts" / "round3" / "ft_retuned_30_120_plans.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
VAL_EXTRA_DIR = ROOT / "demand" / "v5_rb6" / "v8_val_extra"
OUT_DIR = ROOT / "results" / "v81_roundabouts"

VAL_5 = (1120113, 1122217, 1124319, 1126429, 1128531)
VAL_EXTRA_5 = (4110113, 4112217, 4114319, 4116429, 4118531)
VAL_10 = VAL_5 + VAL_EXTRA_5
SCENARIOS = ("morning", "evening", "offpeak")


def get_ft_best_val_plan(sc: str) -> dict[str, Any]:
    if sc in ("morning", "evening"):
        return json.loads(FT_OLD_PATH.read_text(encoding="utf-8"))[sc]
    return json.loads(FT_NEW_PATH.read_text(encoding="utf-8"))[sc]


def _route_path(sc: str, seed: int) -> Path:
    return (VAL_DIR if seed in VAL_5 else VAL_EXTRA_DIR) / f"{sc}_s{seed}.rou.xml"


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    sc, seed, mode = task["sc"], int(task["seed"]), task["mode"]
    specs = parse_roundabout_specs(NET, META)
    fp = get_ft_best_val_plan(sc)
    rp = _route_path(sc, seed)
    ti = OUT_DIR / "tmp_xml" / f"eq_{os.getpid()}_{mode}_{sc}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)

    if mode == "ft_best_val":
        ctrl = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
    elif mode == "emu_v81":
        ctrl = ActuatedRoundaboutController(
            specs,
            cross_fairness_wait_s=0.0,
            synchronized_pairs=True,
            hold_clamp_max_s=60.0,
            rest_in_main=True,
            force_serve_cross_in_sync=True,
        )
        ctrl.apply_tuner_params(
            entry_caps_by_j={j: [int(v[0]), int(v[0]), int(v[1]), int(v[1])] for j, v in fp["greens_by_j"].items()},
            main_min_hold_by_j={j: float(v[0]) for j, v in fp["greens_by_j"].items()},
            cross_min_hold_by_j={j: float(v[1]) for j, v in fp["greens_by_j"].items()},
            ext_by_j={j: 5.0 for j in specs},
            gap_by_j={j: 8.0 for j in specs},
            cross_call_threshold_by_j={j: 1 for j in specs},
            cycle_s=float(fp["cycle_s"]),
            offsets_by_j={j: float(v) for j, v in fp["offsets_by_j"].items()},
            coord_strength=0.0,
            min_cycle_by_j={j: 0.0 for j in specs},
        )
    else:
        raise ValueError(mode)

    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "mode": mode, "scenario": sc, "seed": seed,
        "bl_delay_s": round(float(bl), 4),
        "avg_wait_s": r["avg_waiting_time_s"],
        "switches_h": r["switches_per_hour"],
        "teleports": r["teleports"],
        "collisions": r["collisions"],
        "safety_violations": r["safety_violations"],
        "collapsed": r["collapsed"],
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [{"sc": sc, "seed": s, "mode": m} for sc in SCENARIOS for s in VAL_10 for m in ("ft_best_val", "emu_v81")]
    print(f"[v8.1 Equivalence] Running {len(tasks)} episodes (2 modes x 3 scenarios x 10 val seeds)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_wk, t) for t in tasks]):
            rows.append(fut.result())
    df = pd.DataFrame(rows).sort_values(["scenario", "mode", "seed"])
    df.to_csv(OUT_DIR / "equivalence_10val.csv", index=False)

    summary: dict[str, Any] = {"elapsed_min": round((time.time() - t0) / 60.0, 2), "scenarios": {}}
    all_pass = True
    for sc in SCENARIOS:
        ft = df[(df["scenario"] == sc) & (df["mode"] == "ft_best_val")].sort_values("seed")
        em = df[(df["scenario"] == sc) & (df["mode"] == "emu_v81")].sort_values("seed")
        ci = paired_bootstrap_ci(em["bl_delay_s"].to_numpy(), ft["bl_delay_s"].to_numpy())
        ft_sw = float(ft["switches_h"].mean())
        em_sw = float(em["switches_h"].mean())
        ci_has_zero = (ci["ci95_lo_s"] <= 0.0 <= ci["ci95_hi_s"])
        sw_diff_pct = 100.0 * abs(em_sw - ft_sw) / max(1.0, ft_sw)
        passed = bool(ci_has_zero and sw_diff_pct <= 2.0 and int(em["safety_violations"].sum()) == 0)
        all_pass = all_pass and passed
        summary["scenarios"][sc] = {
            "ft_bl_s": round(float(ft["bl_delay_s"].mean()), 3),
            "emu_bl_s": round(float(em["bl_delay_s"].mean()), 3),
            "ft_switches_h": round(ft_sw, 1),
            "emu_switches_h": round(em_sw, 1),
            "sw_diff_pct": round(sw_diff_pct, 2),
            "ci95": ci,
            "ci_includes_zero": ci_has_zero,
            "em_viol": int(em["safety_violations"].sum()),
            "em_tel": int(em["teleports"].sum()),
            "em_col": int(em["collisions"].sum()),
            "PASS": passed,
        }
        print(f"  {sc:8s}: FT={summary['scenarios'][sc]['ft_bl_s']:.2f}s ({ft_sw:.1f} sw/h)  EMU={summary['scenarios'][sc]['emu_bl_s']:.2f}s ({em_sw:.1f} sw/h)  Δ={ci['delta_s']:+.3f}s CI=[{ci['ci95_lo_s']:+.3f},{ci['ci95_hi_s']:+.3f}]  PASS={passed}", flush=True)
    summary["ALL_PASS"] = all_pass
    (OUT_DIR / "equivalence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v8.1 Equivalence] ALL_PASS={all_pass} in {summary['elapsed_min']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
