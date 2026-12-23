"""Round 3 Part 2: Fair Fixed-Time Re-Tune (cycle 30-120 s, ASSUMPTION) strictly on v5_val_5.

Gives plain time-of-day Fixed-Time the EXACT same search budget as bb_opt_widened
(2 gens x 18 cands x 3 val seeds + top-4 x 5 val seeds per scenario = 128 evals/scenario),
searching cycle length in [30, 120] s (minimum feasible is 2*(8+4+2) = 28 s),
separate main/cross splits for Dakshin (3L) and Udyog (2L), and corridor offsets.

DOES NOT re-tune bb_opt_widened or residual_ppo!
Saves: results/v5_roundabouts/round3/ft_retuned_30_120_plans.json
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
from envs.roundabout_env import FixedTimeRoundaboutController, parse_roundabout_specs, run_roundabout_episode

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "round3"
VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening", "offpeak")


def _sample_ft(rng: np.random.Generator, sc: str, base: dict[str, Any] | None = None, sigma: float = 0.6) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(30, 121))
        eff = cyc - 12  # 2 * (4s yellow + 2s all-red)
        # Ensure min_green=8 and max_green=60 per phase are feasible
        lo_g = max(8, eff - 60)
        hi_g = min(60, eff - 8)
        if lo_g > hi_g:
            lo_g = hi_g = max(8, min(60, eff // 2))
        gm_d = int(rng.integers(lo_g, hi_g + 1))
        gm_u = int(rng.integers(lo_g, hi_g + 1))
        gc_d = max(8, min(60, eff - gm_d))
        gc_u = max(8, min(60, eff - gm_u))
        return {
            "cycle_s": gm_d + gc_d + 12,
            "gm_d": gm_d, "gc_d": gc_d, "gm_u": gm_u, "gc_u": gc_u,
            "off_d2": int(rng.integers(0, cyc)), "off_d3": int(rng.integers(0, cyc)),
            "off_u1": int(rng.integers(0, cyc)), "off_u2": int(rng.integers(0, cyc)),
            "off_u3": int(rng.integers(0, cyc)),
        }
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 14 * sigma)), 30, 120))
    eff = cyc - 12
    lo_g = max(8, eff - 60)
    hi_g = min(60, eff - 8)
    gm_d = int(np.clip(base["gm_d"] + round(rng.normal(0, 10 * sigma)), lo_g, hi_g))
    gm_u = int(np.clip(base["gm_u"] + round(rng.normal(0, 10 * sigma)), lo_g, hi_g))
    gc_d = max(8, min(60, eff - gm_d))
    gc_u = max(8, min(60, eff - gm_u))
    actual_c = gm_d + gc_d + 12
    return {
        "cycle_s": actual_c,
        "gm_d": gm_d, "gc_d": gc_d, "gm_u": gm_u, "gc_u": gc_u,
        "off_d2": int((base["off_d2"] + round(rng.normal(0, 14 * sigma))) % actual_c),
        "off_d3": int((base["off_d3"] + round(rng.normal(0, 14 * sigma))) % actual_c),
        "off_u1": int((base["off_u1"] + round(rng.normal(0, 14 * sigma))) % actual_c),
        "off_u2": int((base["off_u2"] + round(rng.normal(0, 14 * sigma))) % actual_c),
        "off_u3": int((base["off_u3"] + round(rng.normal(0, 14 * sigma))) % actual_c),
    }


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    sc, seed, cid, p = task["sc"], int(task["seed"]), int(task["cid"]), task["p"]
    greens = {j: (int(p["gm_d"]), int(p["gc_d"])) if j.startswith("D") else (int(p["gm_u"]), int(p["gc_u"])) for j in specs}
    offs = {"D1": 0, "D2": int(p["off_d2"]), "D3": int(p["off_d3"]),
            "U1": int(p["off_u1"]), "U2": int(p["off_u2"]), "U3": int(p["off_u3"])}
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_ftr_{os.getpid()}_{sc}_{cid}_{seed}.xml"
    r = run_roundabout_episode(NET, rp, seed, FixedTimeRoundaboutController(specs, greens, offs), specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp); ti.unlink(missing_ok=True)
    return {"cid": cid, "sc": sc, "seed": seed, "bl": bl, "wait": r["avg_waiting_time_s"],
            "col": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"])}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)
    best_all: dict[str, Any] = {}
    for sc in SCENARIOS:
        print(f"[R3 Part 2] Fair FT re-tune (cycle 30-120s) '{sc}' (2 gens x 18 cands x 3 val seeds + top-4 x 5 val seeds)...", flush=True)
        elites: list[dict[str, Any]] = []
        best_sc = (999, 999, 1e9)
        best_p = None
        for gen in range(2):
            cands = [_sample_ft(rng, sc, None if (gen == 0 or not elites) else elites[k % len(elites)],
                                sigma=max(0.35, 0.85 - 0.35 * gen)) for k in range(18)]
            bt = [{"cid": gen * 100 + k, "sc": sc, "seed": s, "p": cands[k]} for k in range(18) for s in VAL_SEEDS[:3]]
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
                best_p = cands[int(br["cid"]) % 100]
        pool = [best_p] + elites[:3]
        ct = [{"cid": i, "sc": sc, "seed": s, "p": pool[i]} for i in range(len(pool)) for s in VAL_SEEDS]
        with ProcessPoolExecutor(max_workers=10) as ex:
            crows = [fut.result() for fut in as_completed([ex.submit(_wk, t) for t in ct])]
        cg = pd.DataFrame(crows).groupby("cid").agg(
            bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")
        ).reset_index().sort_values(["bad", "col", "bl"])
        w = cg.iloc[0]
        p = dict(pool[int(w["cid"])])
        best_all[sc] = {
            "assumption": "ASSUMPTION: fair fixed-time plan (cycle 30-120s, same 128-eval budget as bb_opt_widened, tuned on v5_val_5 only)",
            "cycle_s": int(p["cycle_s"]),
            "greens_by_j": {j: ([int(p["gm_d"]), int(p["gc_d"])] if j.startswith("D") else [int(p["gm_u"]), int(p["gc_u"])]) for j in ("D1", "D2", "D3", "U1", "U2", "U3")},
            "offsets_by_j": {"D1": 0, "D2": int(p["off_d2"]), "D3": int(p["off_d3"]),
                             "U1": int(p["off_u1"]), "U2": int(p["off_u2"]), "U3": int(p["off_u3"])},
            "val_bl_s": round(float(w["bl"]), 3), "val_wait_s": round(float(w["wt"]), 3),
            "val_col": int(w["col"]), "val_bad": int(w["bad"]),
        }
        print(f"  -> CONFIRMED FT-30-120 [{sc}]: cyc={p['cycle_s']}s D=({p['gm_d']},{p['gc_d']}) U=({p['gm_u']},{p['gc_u']})  bl={w['bl']:.2f}s  col={int(w['col'])}/5  bad={int(w['bad'])}", flush=True)
    (OUT_DIR / "ft_retuned_30_120_plans.json").write_text(json.dumps(best_all, indent=2), encoding="utf-8")
    print(f"[R3 Part 2] DONE in {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
