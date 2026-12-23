"""Round 4 Part 1: Fair Fixed-Time Re-Tune on v4 Crossing Network (v4-chandigarh-final).

Evaluates BOTH:
  1. Webster-style analytical plan (5 val seeds)
  2. Per-junction evolutionary search: cycle in [56, 150] s, per-junction 4-phase splits
     & offsets, strictly on s2b_val_5 ([710113..718531]), with 4 gens x 24 cands x 3 seeds
     + top-4 x 5 seeds = 308 evals/scenario (+ 5 Webster evals = 313 >= bb_opt's 308!).

Picks the best on s2b_val_5 per scenario as `ft_best_val` (ASSUMPTION).
Does NOT re-tune bb_opt_coord_actuated or shared_stage_d_3seed!
Fixed-time keeps ALL safety rules and CANNOT skip empty phases.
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

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from envs.grid_3x2_env import FixedTimeGridController, load_grid_config, parse_grid_network_specs, run_grid_episode

VAL_SEEDS = (710113, 712217, 714319, 716429, 718531)
SCENARIOS = ("morning", "evening", "offpeak")
J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
VAL_DIR = ROOT / "demand" / "chandigarh_3x2" / "s2b_val"
OUT_DIR = ROOT / "results" / "v4_crossing_r4"
OLD_FT_PATH = ROOT / "results" / "chandigarh_3x2" / "stage2b" / "fair_ft_best_plans.json"


def _project_splits(raw: list[float], eff: int, min_g: int = 8, max_g: int = 60) -> list[int]:
    """Convert 4 positive weights into integer greens summing to eff, each in [min_g, max_g]."""
    w = np.maximum(0.05, np.asarray(raw, dtype=np.float64))
    rem = eff - 4 * min_g
    if rem <= 0:
        return [min_g] * 4
    alloc = w / w.sum() * rem
    g = np.floor(alloc).astype(int) + min_g
    # Clip at max_g and redistribute cleanly
    g = np.clip(g, min_g, max_g)
    diff = eff - int(g.sum())
    order = np.argsort(-(alloc - np.floor(alloc))) if diff > 0 else np.argsort(alloc - np.floor(alloc))
    idx = 0
    guard = 0
    while diff != 0 and guard < 400:
        k = int(order[idx % 4])
        if diff > 0 and g[k] < max_g:
            g[k] += 1; diff -= 1
        elif diff < 0 and g[k] > min_g:
            g[k] -= 1; diff += 1
        idx += 1; guard += 1
    return [int(x) for x in g]


def _webster_plan(sc: str) -> dict[str, Any]:
    if sc == "offpeak":
        cyc = 64  # eff = 40
        g_d = [12, 9, 10, 9]
        g_u = [14, 9, 9, 8]
        offs = {j: 0 for j in J_IDS}
    else:
        # 108 s peak Webster cycle (eff = 84 s): heavy arterial SL + right + cross SL + cross R
        cyc = 108
        g_d = [42, 12, 20, 10]
        g_u = [44, 10, 20, 10]
        # Green wave ~57 s per ~800 m link
        offs = ({"D3": 0, "D2": 57, "D1": 6, "U3": 0, "U2": 57, "U1": 6}
                if sc == "morning" else {"D1": 0, "D2": 57, "D3": 6, "U1": 0, "U2": 57, "U3": 6})
    return {
        "kind": "webster",
        "cycle_s": cyc,
        "greens_by_j": {j: (list(g_d) if j.startswith("D") else list(g_u)) for j in J_IDS},
        "offsets_by_j": offs,
    }


def _sample_ft(rng: np.random.Generator, sc: str, base: dict[str, Any] | None = None, sigma: float = 0.6) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(56, 151))
        eff = cyc - 24
        greens = {}
        for j in J_IDS:
            if sc == "offpeak":
                w = rng.uniform([0.8, 0.4, 0.5, 0.4], [2.2, 1.2, 1.5, 1.2])
            else:
                w = rng.uniform([2.5, 0.6, 1.0, 0.4], [5.5, 1.8, 2.5, 1.2])
            greens[j] = _project_splits(list(w), eff)
        offs = {j: (0 if j == "D1" else int(rng.integers(0, cyc))) for j in J_IDS}
        return {"kind": "search", "cycle_s": cyc, "greens_by_j": greens, "offsets_by_j": offs}

    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 16 * sigma)), 56, 150))
    eff = cyc - 24
    greens = {}
    for j in J_IDS:
        w = [max(1.0, float(v) + float(rng.normal(0, 8.0 * sigma))) for v in base["greens_by_j"][j]]
        greens[j] = _project_splits(w, eff)
    offs = {j: (0 if j == "D1" else int((base["offsets_by_j"][j] + round(rng.normal(0, 18 * sigma))) % cyc)) for j in J_IDS}
    return {"kind": "search", "cycle_s": cyc, "greens_by_j": greens, "offsets_by_j": offs}


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    sc, seed, cid, p = task["sc"], int(task["seed"]), int(task["cid"]), task["p"]
    rp = VAL_DIR / f"{sc}_seed{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_v4ft_{os.getpid()}_{sc}_{cid}_{seed}.xml"
    ctrl = FixedTimeGridController(specs, cfg, p["greens_by_j"], p["offsets_by_j"])
    r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp))
    ti.unlink(missing_ok=True)
    return {
        "cid": cid, "sc": sc, "seed": seed,
        "bl": float(xm["backlog_incl_delay_s"]), "wait": float(r["avg_waiting_time_s"]),
        "col": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261225)
    old_ft = json.loads(OLD_FT_PATH.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {}
    budgets: dict[str, Any] = {}

    for sc in SCENARIOS:
        # 1. Evaluate Webster-style plan + previous Stage 2b FT plan on all 5 val seeds
        web_p = _webster_plan(sc)
        old_p = {"kind": "old_stage2b_ft", "cycle_s": int(old_ft[sc]["cycle_s"]),
                 "greens_by_j": old_ft[sc]["greens_by_j"], "offsets_by_j": old_ft[sc]["offsets_by_j"]}
        ref_tasks = [{"cid": -1, "sc": sc, "seed": s, "p": web_p} for s in VAL_SEEDS] + \
                    [{"cid": -2, "sc": sc, "seed": s, "p": old_p} for s in VAL_SEEDS]
        with ProcessPoolExecutor(max_workers=10) as ex:
            rrows = [fut.result() for fut in as_completed([ex.submit(_wk, t) for t in ref_tasks])]
        rdf = pd.DataFrame(rrows)
        web_sub = rdf[rdf["cid"] == -1]
        old_sub = rdf[rdf["cid"] == -2]
        web_score = (int(web_sub["bad"].sum()), int(web_sub["col"].sum()), float(web_sub["bl"].mean()))
        old_score = (int(old_sub["bad"].sum()), int(old_sub["col"].sum()), float(old_sub["bl"].mean()))
        print(f"\n[R4 Part 1 '{sc}'] Webster: cyc={web_p['cycle_s']}s bl={web_score[2]:.2f}s col={web_score[1]}/5 bad={web_score[0]} | Old FT: cyc={old_p['cycle_s']}s bl={old_score[2]:.2f}s col={old_score[1]}/5 bad={old_score[0]}", flush=True)

        # 2. Equal-or-greater search budget: 4 gens x 24 cands x 3 val seeds + top-4 x 5 val seeds = 308 evals
        elites: list[dict[str, Any]] = [web_p, old_p]
        best_sc = (999, 999, 1e9)
        best_cand = None
        n_evals = 0
        for gen in range(4):
            cands = [_sample_ft(rng, sc, None if gen == 0 else elites[k % len(elites)],
                                sigma=max(0.25, 0.9 - 0.22 * gen)) for k in range(24)]
            bt = [{"cid": gen * 100 + k, "sc": sc, "seed": s, "p": cands[k]} for k in range(24) for s in VAL_SEEDS[:3]]
            n_evals += len(bt)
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
                best_cand = cands[int(br["cid"]) % 100]

        pool = [best_cand] + elites[:3]
        ct = [{"cid": i, "sc": sc, "seed": s, "p": pool[i]} for i in range(len(pool)) for s in VAL_SEEDS]
        n_evals += len(ct)
        with ProcessPoolExecutor(max_workers=10) as ex:
            crows = [fut.result() for fut in as_completed([ex.submit(_wk, t) for t in ct])]
        cg = pd.DataFrame(crows).groupby("cid").agg(
            bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")
        ).reset_index().sort_values(["bad", "col", "bl"])
        w = cg.iloc[0]
        srch_p = dict(pool[int(w["cid"])])
        srch_score = (int(w["bad"]), int(w["col"]), float(w["bl"]))
        print(f"  Search winner: cyc={srch_p['cycle_s']}s bl={srch_score[2]:.2f}s col={srch_score[1]}/5 bad={srch_score[0]} (evals={n_evals})", flush=True)

        # Pick best strictly on s2b_val_5 among Webster, old_stage2b_ft, and search result!
        choices = [("webster", web_p, web_score, float(web_sub["wait"].mean())),
                   ("old_stage2b_ft", old_p, old_score, float(old_sub["wait"].mean())),
                   ("search_56_150", srch_p, srch_score, float(w["wt"]))]
        choices.sort(key=lambda x: x[2])
        win_lbl, win_p, win_sc, win_wt = choices[0]
        summary[sc] = {
            "assumption": "ASSUMPTION: fair fixed-time plan (cycle 56-150s, per-junction splits & offsets, best on s2b_val_5)",
            "winner_source": win_lbl,
            "cycle_s": int(win_p["cycle_s"]),
            "greens_by_j": win_p["greens_by_j"],
            "offsets_by_j": win_p["offsets_by_j"],
            "val_bl_delay_s": round(win_sc[2], 3),
            "val_wait_s": round(win_wt, 3),
            "val_col": int(win_sc[1]),
            "val_bad": int(win_sc[0]),
            "webster_val_bl_s": round(web_score[2], 3),
            "search_val_bl_s": round(srch_score[2], 3),
            "old_stage2b_val_bl_s": round(old_score[2], 3),
        }
        budgets[sc] = {
            "bb_opt_evals": 308,
            "ft_search_evals": n_evals,
            "ft_total_incl_webster_and_old_ref": n_evals + 10,
        }
        print(f"  -> SELECTED ft_best_val [{sc}] = {win_lbl} (cyc={win_p['cycle_s']}s, bl={win_sc[2]:.2f}s, col={win_sc[1]}/5, bad={win_sc[0]})", flush=True)

    (OUT_DIR / "ft_best_val_plans.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "part1_budgets.json").write_text(json.dumps(budgets, indent=2), encoding="utf-8")
    print(f"\n[R4 Part 1] DONE in {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
