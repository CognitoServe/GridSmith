"""Part B (v5 Part 2b): Tune WIDENED adaptive controller (NO hybrid_tod!) strictly on v5_val_5.

Adds 3 new knobs inside the existing safety rules + Rule 12 (cross_fairness_wait_s = 60 s):
  - d_main_hold_s / u_main_hold_s in [0, 55] s  (longer minimum arterial hold!)
  - d_cross_thr / u_cross_thr in [1, 10]        (side-road call threshold!)
  - min_cycle_s in [0, 120] s                   (minimum cycle length!)

Does NOT touch current_style_ft_plans.json!
Saves: results/v5_roundabouts/part2b/bb_opt_widened_params.json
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
    ActuatedRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "part2b"
VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening", "offpeak")


def apply_widened_params(ctrl: ActuatedRoundaboutController, p: dict[str, Any]) -> None:
    d_caps = [int(x) for x in p["d_caps"]]
    u_caps = [int(x) for x in p["u_caps"]]
    cyc = float(p["cycle_s"])
    ctrl.apply_tuner_params(
        entry_caps_by_j={"D1": d_caps, "D2": d_caps, "D3": d_caps, "U1": u_caps, "U2": u_caps, "U3": u_caps},
        ext_by_j={j: float(p["d_ext"] if j.startswith("D") else p["u_ext"]) for j in ctrl.j_ids},
        gap_by_j={j: float(p["d_gap"] if j.startswith("D") else p["u_gap"]) for j in ctrl.j_ids},
        offsets_by_j={
            "D1": 0.0, "D2": float(p["off_d2"]) % cyc, "D3": float(p["off_d3"]) % cyc,
            "U1": float(p["off_u1"]) % cyc, "U2": float(p["off_u2"]) % cyc, "U3": float(p["off_u3"]) % cyc,
        },
        cycle_s=cyc,
        coord_strength=float(p["coord_strength"]),
        main_min_hold_by_j={j: float(p.get("d_main_hold_s", 0.0) if j.startswith("D") else p.get("u_main_hold_s", 0.0)) for j in ctrl.j_ids},
        cross_call_threshold_by_j={j: int(p.get("d_cross_thr", 1) if j.startswith("D") else p.get("u_cross_thr", 1)) for j in ctrl.j_ids},
        min_cycle_by_j={j: float(p.get("min_cycle_s", 0.0)) for j in ctrl.j_ids},
    )


def _sample_w(rng: np.random.Generator, sc: str, base: dict[str, Any] | None = None, sigma: float = 0.5) -> dict[str, Any]:
    is_off = (sc == "offpeak")
    if base is None:
        cyc = int(rng.integers(55, 110)) if is_off else int(rng.integers(78, 108))
        return {
            "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "d_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])),
            "u_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])),
            "d_caps": ([int(rng.integers(14, 48)), int(rng.integers(14, 48)), int(rng.integers(10, 32)), int(rng.integers(10, 32))]
                       if is_off else [int(rng.integers(50, 61)), int(rng.integers(50, 61)), int(rng.integers(16, 28)), int(rng.integers(16, 28))]),
            "u_caps": ([int(rng.integers(14, 48)), int(rng.integers(14, 48)), int(rng.integers(10, 32)), int(rng.integers(10, 32))]
                       if is_off else [int(rng.integers(48, 61)), int(rng.integers(48, 61)), int(rng.integers(16, 28)), int(rng.integers(16, 28))]),
            "d_main_hold_s": int(rng.integers(0, 22)) if is_off else int(rng.integers(32, 56)),
            "u_main_hold_s": int(rng.integers(0, 22)) if is_off else int(rng.integers(32, 56)),
            "d_cross_thr": int(rng.integers(1, 3)) if is_off else int(rng.integers(1, 8)),
            "u_cross_thr": int(rng.integers(1, 3)) if is_off else int(rng.integers(1, 8)),
            "min_cycle_s": int(rng.integers(0, 40)) if is_off else int(rng.integers(50, 100)),
            "cycle_s": cyc,
            "coord_strength": round(float(rng.uniform(0.0, 0.5)), 3),
            "off_d2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_d3": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u1": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u3": round(float(rng.uniform(0.0, cyc)), 1),
        }
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 10 * sigma)), 50, 125))
    return {
        "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["d_ext"],
        "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["u_ext"],
        "d_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["d_gap"],
        "u_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["u_gap"],
        "d_caps": [int(np.clip(base["d_caps"][i] + round(rng.normal(0, 6 * sigma)), 10 if i >= 2 else 14, 60)) for i in range(4)],
        "u_caps": [int(np.clip(base["u_caps"][i] + round(rng.normal(0, 6 * sigma)), 10 if i >= 2 else 14, 60)) for i in range(4)],
        "d_main_hold_s": int(np.clip(base["d_main_hold_s"] + round(rng.normal(0, 10 * sigma)), 0, 55)),
        "u_main_hold_s": int(np.clip(base["u_main_hold_s"] + round(rng.normal(0, 10 * sigma)), 0, 55)),
        "d_cross_thr": int(np.clip(base["d_cross_thr"] + round(rng.normal(0, 2 * sigma)), 1, 10)),
        "u_cross_thr": int(np.clip(base["u_cross_thr"] + round(rng.normal(0, 2 * sigma)), 1, 10)),
        "min_cycle_s": int(np.clip(base["min_cycle_s"] + round(rng.normal(0, 15 * sigma)), 0, 120)),
        "cycle_s": cyc,
        "coord_strength": round(float(np.clip(base["coord_strength"] + rng.normal(0, 0.15 * sigma), 0.0, 1.0)), 3),
        "off_d2": round(float((base["off_d2"] + rng.normal(0, 14 * sigma)) % cyc), 1),
        "off_d3": round(float((base["off_d3"] + rng.normal(0, 14 * sigma)) % cyc), 1),
        "off_u1": round(float((base["off_u1"] + rng.normal(0, 14 * sigma)) % cyc), 1),
        "off_u2": round(float((base["off_u2"] + rng.normal(0, 14 * sigma)) % cyc), 1),
        "off_u3": round(float((base["off_u3"] + rng.normal(0, 14 * sigma)) % cyc), 1),
    }


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    sc, seed, cid = task["sc"], int(task["seed"]), int(task["cid"])
    ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
    apply_widened_params(ctrl, task["params"])
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_wb_{os.getpid()}_{sc}_{cid}_{seed}.xml"
    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {"cid": cid, "sc": sc, "seed": seed, "bl": bl, "wait": r["avg_waiting_time_s"],
            "col": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"])}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261223)
    best_all: dict[str, Any] = {}
    for sc in SCENARIOS:
        print(f"[Part B] Widened BB-Opt '{sc}' (2 gens x 18 cands x 3 val seeds + top-4 x 5 val seeds)...", flush=True)
        elites: list[dict[str, Any]] = []
        best_sc = (999, 999, 1e9)
        best_c = None
        for gen in range(2):
            cands = [_sample_w(rng, sc, None if (gen == 0 or not elites) else elites[k % len(elites)],
                               sigma=max(0.30, 0.85 - 0.25 * gen)) for k in range(18)]
            bt = [{"cid": gen * 100 + k, "sc": sc, "seed": s, "params": cands[k]} for k in range(18) for s in VAL_SEEDS[:3]]
            rows = []
            with ProcessPoolExecutor(max_workers=10) as ex:
                for fut in as_completed([ex.submit(_wk, t) for t in bt]):
                    rows.append(fut.result())
            bg = pd.DataFrame(rows).groupby("cid").agg(
                bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")
            ).reset_index().sort_values(["bad", "col", "bl"])
            elites = [cands[int(c) % 100] for c in list(bg.head(4)["cid"])]
            br = bg.iloc[0]
            print(f"  gen {gen}: best_3s bl={br['bl']:.2f}s  wait={br['wt']:.2f}s  col={int(br['col'])}/3  bad={int(br['bad'])}", flush=True)
            if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
                best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"]))
                best_c = cands[int(br["cid"]) % 100]
        pool = [best_c] + elites[:3]
        ct = [{"cid": i, "sc": sc, "seed": s, "params": pool[i]} for i in range(len(pool)) for s in VAL_SEEDS]
        with ProcessPoolExecutor(max_workers=10) as ex:
            crows = [fut.result() for fut in as_completed([ex.submit(_wk, t) for t in ct])]
        cg = pd.DataFrame(crows).groupby("cid").agg(
            bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")
        ).reset_index().sort_values(["bad", "col", "bl"])
        w = cg.iloc[0]
        p = dict(pool[int(w["cid"])])
        p.update({"val_bl_s": round(float(w["bl"]), 3), "val_wait_s": round(float(w["wt"]), 3),
                  "val_col": int(w["col"]), "val_bad": int(w["bad"])})
        best_all[sc] = p
        print(f"  -> CONFIRMED WIDENED [{sc}]: bl={w['bl']:.2f}s  wait={w['wt']:.2f}s  col={int(w['col'])}/5  bad={int(w['bad'])}  hold=({p['d_main_hold_s']},{p['u_main_hold_s']}) thr=({p['d_cross_thr']},{p['u_cross_thr']}) mincyc={p['min_cycle_s']}", flush=True)
    (OUT_DIR / "bb_opt_widened_params.json").write_text(json.dumps(best_all, indent=2), encoding="utf-8")
    print(f"[Part B] Widened BB-Opt DONE in {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
