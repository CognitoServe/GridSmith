"""Round 3 Prep Part A: Validation-only Fixed-Time fairness check (roundabouts, morning & evening).

- Uses ONLY validation seeds v5_val_5 (never touches any test seed).
- Exact same search method & safety rules as agents/v5_r3_part2_retune_ft.py:
  2 gens x 18 cands x 3 val seeds + top-4 x 5 val seeds = 128 evals per scenario.
- Cycle range widened to [28, 125] s (matching v8.1 adaptive search range).
- Does NOT retune adaptive controller and does NOT replace ft_best_val anywhere.
- Saves output ONLY to results/v10_ft_fairness_val/.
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
from envs.roundabout_env import FixedTimeRoundaboutController, parse_roundabout_specs, run_roundabout_episode

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
FT_CUR_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
OUT_DIR = ROOT / "results" / "v10_ft_fairness_val"
VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening")
CYC_LO, CYC_HI = 28, 125


def _sample_ft(rng: np.random.Generator, base: dict[str, Any] | None = None, sigma: float = 0.6) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(CYC_LO, CYC_HI + 1))
    else:
        cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 14 * sigma)), CYC_LO, CYC_HI))
    eff = cyc - 12  # 2 * (4s yellow + 2s all-red)
    lo_g = max(8, eff - 60)
    hi_g = min(60, eff - 8)
    if lo_g > hi_g:
        lo_g = hi_g = max(8, min(60, eff // 2))
    if base is None:
        gm_d = int(rng.integers(lo_g, hi_g + 1))
        gm_u = int(rng.integers(lo_g, hi_g + 1))
    else:
        gm_d = int(np.clip(base["gm_d"] + round(rng.normal(0, 10 * sigma)), lo_g, hi_g))
        gm_u = int(np.clip(base["gm_u"] + round(rng.normal(0, 10 * sigma)), lo_g, hi_g))
    gc_d = max(8, min(60, eff - gm_d))
    gc_u = max(8, min(60, eff - gm_u))
    actual_c = gm_d + gc_d + 12
    if base is None:
        return {
            "cycle_s": actual_c,
            "gm_d": gm_d, "gc_d": gc_d, "gm_u": gm_u, "gc_u": gc_u,
            "off_d2": int(rng.integers(0, actual_c)), "off_d3": int(rng.integers(0, actual_c)),
            "off_u1": int(rng.integers(0, actual_c)), "off_u2": int(rng.integers(0, actual_c)),
            "off_u3": int(rng.integers(0, actual_c)),
        }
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
    if "greens_by_j" in p:
        greens = {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()}
        offs = {j: int(v) for j, v in p["offsets_by_j"].items()}
    else:
        greens = {j: (int(p["gm_d"]), int(p["gc_d"])) if j.startswith("D") else (int(p["gm_u"]), int(p["gc_u"])) for j in specs}
        offs = {"D1": 0, "D2": int(p["off_d2"]), "D3": int(p["off_d3"]),
                "U1": int(p["off_u1"]), "U2": int(p["off_u2"]), "U3": int(p["off_u3"])}
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_ftf_{os.getpid()}_{sc}_{cid}_{seed}.xml"
    r = run_roundabout_episode(NET, rp, seed, FixedTimeRoundaboutController(specs, greens, offs), specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "cid": cid, "sc": sc, "seed": seed, "bl": float(bl), "wait": float(r["avg_waiting_time_s"]),
        "col": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cur_ft = json.loads(FT_CUR_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261227)
    summary: dict[str, Any] = {"range_s": [CYC_LO, CYC_HI], "budget_evals_per_scenario": 128, "val_seeds": list(VAL_SEEDS), "scenarios": {}}

    for sc in SCENARIOS:
        print(f"[Part A] Fair FT check [{sc}] range=[{CYC_LO},{CYC_HI}]s (128 evals on v5_val_5)...", flush=True)
        elites: list[dict[str, Any]] = []
        best_sc = (999, 999, 1e9)
        best_p = None
        for gen in range(2):
            cands = [_sample_ft(rng, None if (gen == 0 or not elites) else elites[k % len(elites)],
                                sigma=max(0.35, 0.85 - 0.35 * gen)) for k in range(18)]
            bt = [{"cid": gen * 100 + k, "sc": sc, "seed": s, "p": cands[k]} for k in range(18) for s in VAL_SEEDS[:3]]
            with ProcessPoolExecutor(max_workers=10) as ex:
                rows = [fut.result() for fut in as_completed([ex.submit(_wk, t) for t in bt])]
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
        win_cid = int(cg.iloc[0]["cid"])
        w = cg.iloc[0]
        p = dict(pool[win_cid])
        new_5 = pd.DataFrame([r for r in crows if r["cid"] == win_cid]).sort_values("seed")

        # Evaluate current ft_best_val on the exact same 5 validation seeds
        cur_p = cur_ft[sc]
        cur_tasks = [{"cid": -1, "sc": sc, "seed": s, "p": cur_p} for s in VAL_SEEDS]
        with ProcessPoolExecutor(max_workers=5) as ex:
            cur_rows = [fut.result() for fut in as_completed([ex.submit(_wk, t) for t in cur_tasks])]
        cur_5 = pd.DataFrame(cur_rows).sort_values("seed")
        ci = paired_bootstrap_ci(new_5["bl"].values, cur_5["bl"].values)
        beats = bool(float(w["bl"]) < float(cur_5["bl"].mean()) and int(w["bad"]) <= int(cur_5["bad"].sum()) and int(w["col"]) <= int(cur_5["col"].sum()))

        summary["scenarios"][sc] = {
            "new_plan": {
                "cycle_s": int(p["cycle_s"]),
                "D_split": [int(p["gm_d"]), int(p["gc_d"])],
                "U_split": [int(p["gm_u"]), int(p["gc_u"])],
                "offsets_by_j": {"D1": 0, "D2": int(p["off_d2"]), "D3": int(p["off_d3"]),
                                 "U1": int(p["off_u1"]), "U2": int(p["off_u2"]), "U3": int(p["off_u3"])},
                "val_bl_mean_s": round(float(w["bl"]), 3),
                "val_wait_mean_s": round(float(w["wt"]), 3),
                "val_col": int(w["col"]),
                "val_bad": int(w["bad"]),
                "per_seed_bl": [round(float(x), 3) for x in new_5["bl"].values],
            },
            "current_ft_best_val": {
                "cycle_s": int(cur_p["cycle_s"]),
                "greens_by_j": cur_p["greens_by_j"],
                "offsets_by_j": cur_p["offsets_by_j"],
                "val_bl_mean_s": round(float(cur_5["bl"].mean()), 3),
                "val_wait_mean_s": round(float(cur_5["wait"].mean()), 3),
                "val_col": int(cur_5["col"].sum()),
                "val_bad": int(cur_5["bad"].sum()),
                "per_seed_bl": [round(float(x), 3) for x in cur_5["bl"].values],
            },
            "paired_new_minus_current": {
                "mean_delta_s": round(float(ci["delta_s"]), 3),
                "pct_change": round(float(ci["pct_change"]), 2),
                "ci95_lo_s": round(float(ci["ci95_lo_s"]), 3),
                "ci95_hi_s": round(float(ci["ci95_hi_s"]), 3),
                "wins_new": f"{ci['wins_a']}/5",
                "new_beats_current": beats,
            },
        }
        (OUT_DIR / "ft_fairness_val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"  -> [{sc}] NEW cyc={p['cycle_s']}s D=({p['gm_d']},{p['gc_d']}) U=({p['gm_u']},{p['gc_u']}) bl={w['bl']:.2f}s "
            f"vs CUR cyc={cur_p['cycle_s']}s bl={cur_5['bl'].mean():.2f}s | delta={ci['delta_s']:+.2f}s ({ci['pct_change']:+.2f}%) "
            f"CI=[{ci['ci95_lo_s']:+.2f}, {ci['ci95_hi_s']:+.2f}] wins={ci['wins_a']}/5 beats={beats}",
            flush=True,
        )

    out_p = OUT_DIR / "ft_fairness_val_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Part A] DONE in {(time.time()-t0)/60.0:.1f} min -> {out_p}")


if __name__ == "__main__":
    main()
