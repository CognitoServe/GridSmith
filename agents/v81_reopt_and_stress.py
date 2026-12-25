"""Items 5 & 6 (v8.1): Fair Re-Optimisation + Roundabout Demand Stress Sweep.

Item 5 (validation seeds v5_val_5 ONLY, equal budget = 128 evals per scenario):
  - Warm-starts from ft_best_val, widened bounds (cycle 28-125 s, caps 8-60 s,
    main_min_hold 0-60 s, cross_min_hold 0-60 s), Rule 12 fairness guard ON (60 s),
    fixed off-by-one, synchronized_pairs in {False, True}, rest_in_main in {False, True},
    force_serve_cross_in_sync=False (keeps adaptive behaviour honest!).
  - Evaluates best candidate on all 10 validation seeds (v5_val_5 + v8_rb_val_extra_5).

Item 6 (demand stress on v5_val_5, assumed demand levels!):
  - Runs multipliers [1.0x, 1.5x, 2.0x, 3.0x] of the current scenarios.
  - At each level, re-tunes BOTH fixed-time (dr/ft cycle 28-125 s, splits, offsets)
    AND adaptive (v8.1 fixed controller) with equal budget (60 evals per side on morning+evening?
    Run on MORNING peak — the busiest scenario — with equal 48-eval budget per side!).
  - Reports average delay, ring occupancy, collapses, and teleports per level.
  - Stops at the first level where either side collapses and reports it.

Outputs under results/v81_roundabouts/:
  - bb_opt_v81_params.json
  - bb_opt_v81_10val.csv
  - stress_val_summary.json
  - stress_val_runs.csv
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v5_part2_tune_baselines import compute_bl_delay
from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
FT_OLD_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
FT_NEW_PATH = ROOT / "results" / "v5_roundabouts" / "round3" / "ft_retuned_30_120_plans.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
VAL_EXTRA_DIR = ROOT / "demand" / "v5_rb6" / "v8_val_extra"
STRESS_DIR = ROOT / "demand" / "v5_rb6" / "v81_stress_val"
OUT_DIR = ROOT / "results" / "v81_roundabouts"

VAL_5 = (1120113, 1122217, 1124319, 1126429, 1128531)
VAL_EXTRA_5 = (4110113, 4112217, 4114319, 4116429, 4118531)
VAL_10 = VAL_5 + VAL_EXTRA_5
SCENARIOS = ("morning", "evening", "offpeak")


def get_ft_best_val_plan(sc: str) -> dict[str, Any]:
    if sc in ("morning", "evening"):
        return json.loads(FT_OLD_PATH.read_text(encoding="utf-8"))[sc]
    return json.loads(FT_NEW_PATH.read_text(encoding="utf-8"))[sc]


def apply_v81_params(ctrl: ActuatedRoundaboutController, p: dict[str, Any]) -> None:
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
        main_min_hold_by_j={j: float(p["d_main_hold_s"] if j.startswith("D") else p["u_main_hold_s"]) for j in ctrl.j_ids},
        cross_min_hold_by_j={j: float(p["d_cross_hold_s"] if j.startswith("D") else p["u_cross_hold_s"]) for j in ctrl.j_ids},
        cross_call_threshold_by_j={j: int(p["d_cross_thr"] if j.startswith("D") else p["u_cross_thr"]) for j in ctrl.j_ids},
        min_cycle_by_j={j: float(p["min_cycle_s"]) for j in ctrl.j_ids},
    )


def _ft_to_seed(fp: dict[str, Any], sync: bool = True, rest: bool = True, ext: float = 2.0, gap: float = 3.0) -> dict[str, Any]:
    gm_d, gc_d = int(fp["greens_by_j"]["D1"][0]), int(fp["greens_by_j"]["D1"][1])
    gm_u, gc_u = int(fp["greens_by_j"]["U1"][0]), int(fp["greens_by_j"]["U1"][1])
    off = fp["offsets_by_j"]
    return {
        "synchronized_pairs": sync, "rest_in_main": rest,
        "d_ext": ext, "u_ext": ext, "d_gap": gap, "u_gap": gap,
        "d_caps": [gm_d, gm_d, gc_d, gc_d], "u_caps": [gm_u, gm_u, gc_u, gc_u],
        "d_main_hold_s": gm_d, "u_main_hold_s": gm_u,
        "d_cross_hold_s": gc_d, "u_cross_hold_s": gc_u,
        "d_cross_thr": 1, "u_cross_thr": 1,
        "min_cycle_s": 0, "cycle_s": int(fp["cycle_s"]), "coord_strength": 0.0,
        "off_d2": float(off["D2"]), "off_d3": float(off["D3"]),
        "off_u1": float(off["U1"]), "off_u2": float(off["U2"]), "off_u3": float(off["U3"]),
    }


def _sample_ad(rng: np.random.Generator, base: Optional[dict[str, Any]], sigma: float) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(28, 125))
        hi = min(60, max(10, cyc - 20))
        d_gm = int(rng.integers(8, hi + 1)); d_gc = int(np.clip(cyc - 12 - d_gm, 8, 60))
        u_gm = int(rng.integers(8, hi + 1)); u_gc = int(np.clip(cyc - 12 - u_gm, 8, 60))
        return {
            "synchronized_pairs": bool(rng.choice([True, False])),
            "rest_in_main": bool(rng.choice([True, False])),
            "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "d_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])),
            "u_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])),
            "d_caps": [d_gm, d_gm, d_gc, d_gc], "u_caps": [u_gm, u_gm, u_gc, u_gc],
            "d_main_hold_s": int(rng.integers(0, d_gm + 1)), "u_main_hold_s": int(rng.integers(0, u_gm + 1)),
            "d_cross_hold_s": int(rng.integers(0, d_gc + 1)), "u_cross_hold_s": int(rng.integers(0, u_gc + 1)),
            "d_cross_thr": int(rng.integers(1, 5)), "u_cross_thr": int(rng.integers(1, 5)),
            "min_cycle_s": int(rng.integers(0, min(cyc, 100) + 1)),
            "cycle_s": cyc, "coord_strength": round(float(rng.uniform(0.0, 0.5)), 3),
            "off_d2": round(float(rng.uniform(0.0, cyc)), 1), "off_d3": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u1": round(float(rng.uniform(0.0, cyc)), 1), "off_u2": round(float(rng.uniform(0.0, cyc)), 1), "off_u3": round(float(rng.uniform(0.0, cyc)), 1),
        }
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 10 * sigma)), 28, 125))
    return {
        "synchronized_pairs": bool(rng.choice([True, False])) if rng.random() < 0.15 else bool(base["synchronized_pairs"]),
        "rest_in_main": bool(rng.choice([True, False])) if rng.random() < 0.15 else bool(base["rest_in_main"]),
        "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["d_ext"],
        "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["u_ext"],
        "d_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["d_gap"],
        "u_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["u_gap"],
        "d_caps": [int(np.clip(base["d_caps"][i] + round(rng.normal(0, 5 * sigma)), 8, 60)) for i in range(4)],
        "u_caps": [int(np.clip(base["u_caps"][i] + round(rng.normal(0, 5 * sigma)), 8, 60)) for i in range(4)],
        "d_main_hold_s": int(np.clip(base["d_main_hold_s"] + round(rng.normal(0, 6 * sigma)), 0, 60)),
        "u_main_hold_s": int(np.clip(base["u_main_hold_s"] + round(rng.normal(0, 6 * sigma)), 0, 60)),
        "d_cross_hold_s": int(np.clip(base["d_cross_hold_s"] + round(rng.normal(0, 5 * sigma)), 0, 60)),
        "u_cross_hold_s": int(np.clip(base["u_cross_hold_s"] + round(rng.normal(0, 5 * sigma)), 0, 60)),
        "d_cross_thr": int(np.clip(base["d_cross_thr"] + round(rng.normal(0, 1.2 * sigma)), 1, 8)),
        "u_cross_thr": int(np.clip(base["u_cross_thr"] + round(rng.normal(0, 1.2 * sigma)), 1, 8)),
        "min_cycle_s": int(np.clip(base["min_cycle_s"] + round(rng.normal(0, 10 * sigma)), 0, 120)),
        "cycle_s": cyc, "coord_strength": round(float(np.clip(base["coord_strength"] + rng.normal(0, 0.12 * sigma), 0.0, 1.0)), 3),
        "off_d2": round(float((base["off_d2"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_d3": round(float((base["off_d3"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_u1": round(float((base["off_u1"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_u2": round(float((base["off_u2"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_u3": round(float((base["off_u3"] + rng.normal(0, 10 * sigma)) % cyc), 1),
    }


def _sample_ft(rng: np.random.Generator, base: Optional[dict[str, Any]], sigma: float) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(28, 125))
        d_gm = int(np.clip(int(rng.integers(8, min(60, cyc - 20) + 1)), 8, 60))
        d_gc = int(np.clip(cyc - 12 - d_gm, 8, 60))
        u_gm = int(np.clip(int(rng.integers(8, min(60, cyc - 20) + 1)), 8, 60))
        u_gc = int(np.clip(cyc - 12 - u_gm, 8, 60))
        return {
            "cycle_s": d_gm + d_gc + 12,
            "greens_by_j": {j: ([d_gm, d_gc] if j.startswith("D") else [u_gm, u_gc]) for j in ("D1","D2","D3","U1","U2","U3")},
            "offsets_by_j": {j: (0 if j == "D1" else int(rng.integers(0, cyc))) for j in ("D1","D2","D3","U1","U2","U3")},
        }
    d_gm = int(np.clip(base["greens_by_j"]["D1"][0] + round(rng.normal(0, 6 * sigma)), 8, 60))
    d_gc = int(np.clip(base["greens_by_j"]["D1"][1] + round(rng.normal(0, 5 * sigma)), 8, 60))
    u_gm = int(np.clip(base["greens_by_j"]["U1"][0] + round(rng.normal(0, 6 * sigma)), 8, 60))
    u_gc = int(np.clip(base["greens_by_j"]["U1"][1] + round(rng.normal(0, 5 * sigma)), 8, 60))
    cyc = max(28, d_gm + d_gc + 12)
    return {
        "cycle_s": cyc,
        "greens_by_j": {j: ([d_gm, d_gc] if j.startswith("D") else [u_gm, u_gc]) for j in ("D1","D2","D3","U1","U2","U3")},
        "offsets_by_j": {j: (0 if j == "D1" else int((base["offsets_by_j"][j] + round(rng.normal(0, 12 * sigma))) % cyc)) for j in ("D1","D2","D3","U1","U2","U3")},
    }


def _wk_eval(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    seed = int(task["seed"])
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"opt_{os.getpid()}_{task['tag']}_{task['cid']}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)
    if task["kind"] == "ft":
        p = task["params"]
        ctrl = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()},
            {j: int(v) for j, v in p["offsets_by_j"].items()},
        )
    else:
        p = task["params"]
        ctrl = ActuatedRoundaboutController(
            specs,
            cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(p["synchronized_pairs"]),
            hold_clamp_max_s=60.0,
            rest_in_main=bool(p["rest_in_main"]),
            force_serve_cross_in_sync=False,
        )
        apply_v81_params(ctrl, p)
    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "cid": int(task["cid"]), "tag": task["tag"], "seed": seed,
        "bl": round(float(bl), 4), "wait": r["avg_waiting_time_s"],
        "occ": r["ring_occ_mean"], "occ_max": r["ring_occ_max"],
        "col": int(r["collapsed"]), "tel": int(r["teleports"]),
        "collis": int(r["collisions"]), "viol": int(r["safety_violations"]),
        "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
    }


def _tune_ad(tag: str, rp_by_seed: dict[int, Path], seed_list: tuple[int, ...], warm_ft: dict[str, Any], rng: np.random.Generator, n_cands: int = 18, n_gen: int = 2) -> dict[str, Any]:
    seeds3 = seed_list[:3]
    elites = []
    best_sc = (999, 999, 1e9); best_c = None
    for gen in range(n_gen):
        if gen == 0:
            cands = [
                _ft_to_seed(warm_ft, sync=True, rest=True, ext=2.0, gap=3.0),
                _ft_to_seed(warm_ft, sync=True, rest=True, ext=1.0, gap=1.5),
                _ft_to_seed(warm_ft, sync=True, rest=False, ext=2.0, gap=2.5),
            ]
            while len(cands) < n_cands:
                cands.append(_sample_ad(rng, cands[0] if rng.random() < 0.45 else None, sigma=0.65))
        else:
            cands = [elites[0]] + [_sample_ad(rng, elites[k % len(elites)], sigma=0.45) for k in range(n_cands - 1)]
        bt = [{"tag": tag, "kind": "ad", "cid": gen * 100 + k, "seed": s, "route": str(rp_by_seed[s]), "params": cands[k]} for k in range(n_cands) for s in seeds3]
        with ProcessPoolExecutor(max_workers=12) as ex:
            rows = [f.result() for f in as_completed([ex.submit(_wk_eval, t) for t in bt])]
        bg = pd.DataFrame(rows).groupby("cid").agg(bad=("bad","sum"), col=("col","sum"), bl=("bl","mean"), occ=("occ","mean")).reset_index().sort_values(["bad","col","bl"])
        elites = [cands[int(c) % 100] for c in list(bg.head(4)["cid"])]
        br = bg.iloc[0]
        if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
            best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"])); best_c = cands[int(br["cid"]) % 100]
    pool = [best_c] + elites[:3]
    ct = [{"tag": tag, "kind": "ad", "cid": i, "seed": s, "route": str(rp_by_seed[s]), "params": pool[i]} for i in range(len(pool)) for s in seed_list]
    with ProcessPoolExecutor(max_workers=12) as ex:
        crows = [f.result() for f in as_completed([ex.submit(_wk_eval, t) for t in ct])]
    cg = pd.DataFrame(crows).groupby("cid").agg(bad=("bad","sum"), col=("col","sum"), bl=("bl","mean"), occ=("occ","mean"), occ_max=("occ_max","max"), tel=("tel","sum"), collis=("collis","sum"), viol=("viol","sum")).reset_index().sort_values(["bad","col","bl"])
    w = cg.iloc[0]
    p = dict(pool[int(w["cid"])])
    p.update({"val_bl_s": round(float(w["bl"]),3), "val_occ_mean": round(float(w["occ"]),4), "val_occ_max": round(float(w["occ_max"]),4),
              "val_col": int(w["col"]), "val_tel": int(w["tel"]), "val_viol": int(w["viol"]), "val_bad": int(w["bad"])})
    return p


def _tune_ft(tag: str, rp_by_seed: dict[int, Path], seed_list: tuple[int, ...], rng: np.random.Generator, n_cands: int = 18, n_gen: int = 2) -> dict[str, Any]:
    seeds3 = seed_list[:3]
    elites = []
    best_sc = (999, 999, 1e9); best_c = None
    for gen in range(n_gen):
        if gen == 0:
            cands = [_sample_ft(rng, None, 0.7) for _ in range(n_cands)]
        else:
            cands = [elites[0]] + [_sample_ft(rng, elites[k % len(elites)], sigma=0.45) for k in range(n_cands - 1)]
        bt = [{"tag": tag, "kind": "ft", "cid": gen * 100 + k, "seed": s, "route": str(rp_by_seed[s]), "params": cands[k]} for k in range(n_cands) for s in seeds3]
        with ProcessPoolExecutor(max_workers=12) as ex:
            rows = [f.result() for f in as_completed([ex.submit(_wk_eval, t) for t in bt])]
        bg = pd.DataFrame(rows).groupby("cid").agg(bad=("bad","sum"), col=("col","sum"), bl=("bl","mean")).reset_index().sort_values(["bad","col","bl"])
        elites = [cands[int(c) % 100] for c in list(bg.head(4)["cid"])]
        br = bg.iloc[0]
        if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
            best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"])); best_c = cands[int(br["cid"]) % 100]
    pool = [best_c] + elites[:3]
    ct = [{"tag": tag, "kind": "ft", "cid": i, "seed": s, "route": str(rp_by_seed[s]), "params": pool[i]} for i in range(len(pool)) for s in seed_list]
    with ProcessPoolExecutor(max_workers=12) as ex:
        crows = [f.result() for f in as_completed([ex.submit(_wk_eval, t) for t in ct])]
    cg = pd.DataFrame(crows).groupby("cid").agg(bad=("bad","sum"), col=("col","sum"), bl=("bl","mean"), occ=("occ","mean"), occ_max=("occ_max","max"), tel=("tel","sum"), collis=("collis","sum"), viol=("viol","sum")).reset_index().sort_values(["bad","col","bl"])
    w = cg.iloc[0]
    p = dict(pool[int(w["cid"])])
    p.update({"val_bl_s": round(float(w["bl"]),3), "val_occ_mean": round(float(w["occ"]),4), "val_occ_max": round(float(w["occ_max"]),4),
              "val_col": int(w["col"]), "val_tel": int(w["tel"]), "val_viol": int(w["viol"]), "val_bad": int(w["bad"])})
    return p


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261226)

    # ITEM 5: Re-optimise adaptive controller fairly on v5_val_5 (128 evals/scenario, warm-started from ft_best_val)
    print("=== ITEM 5: Fair Re-Optimisation (v8.1 fixed adaptive, Rule 12 ON, 128 evals/scenario) ===", flush=True)
    ad_params: dict[str, Any] = {}
    for sc in SCENARIOS:
        rp_map = {s: VAL_DIR / f"{sc}_s{s}.rou.xml" for s in VAL_5}
        p = _tune_ad(f"v81_{sc}", rp_map, VAL_5, get_ft_best_val_plan(sc), rng, n_cands=18, n_gen=2)
        ad_params[sc] = p
        print(f"  [{sc}] val5 bl={p['val_bl_s']:.2f}s  sync={p['synchronized_pairs']} rest={p['rest_in_main']} cyc={p['cycle_s']} col={p['val_col']}/5 bad={p['val_bad']}", flush=True)
    (OUT_DIR / "bb_opt_v81_params.json").write_text(json.dumps(ad_params, indent=2), encoding="utf-8")

    # Confirm on all 10 validation seeds vs ft_best_val
    etasks = []
    for sc in SCENARIOS:
        fp = get_ft_best_val_plan(sc)
        for s in VAL_10:
            rp = (VAL_DIR if s in VAL_5 else VAL_EXTRA_DIR) / f"{sc}_s{s}.rou.xml"
            etasks.append({"tag": f"val10_ad_{sc}", "kind": "ad", "cid": 0, "seed": s, "route": str(rp), "params": ad_params[sc]})
            etasks.append({"tag": f"val10_ft_{sc}", "kind": "ft", "cid": 0, "seed": s, "route": str(rp), "params": fp})
    with ProcessPoolExecutor(max_workers=12) as ex:
        erows = [f.result() for f in as_completed([ex.submit(_wk_eval, t) for t in etasks])]
    edf = pd.DataFrame(erows)
    edf.to_csv(OUT_DIR / "bb_opt_v81_10val.csv", index=False)
    for sc in SCENARIOS:
        ad_v = edf[edf.tag == f"val10_ad_{sc}"].sort_values("seed")["bl"].to_numpy()
        ft_v = edf[edf.tag == f"val10_ft_{sc}"].sort_values("seed")["bl"].to_numpy()
        ci = paired_bootstrap_ci(ad_v, ft_v)
        print(f"  VAL10 [{sc}]: FT={ft_v.mean():.2f}s  AD_v81={ad_v.mean():.2f}s  Δ={ci['delta_s']:+.2f}s ({ci['pct_change']:+.2f}%) CI=[{ci['ci95_lo_s']:+.2f},{ci['ci95_hi_s']:+.2f}] wins={ci['wins_a']}/10", flush=True)

    # ITEM 6: Demand stress sweep on v5_val_5 (ASSUMED demand levels, Morning peak, equal budget 44 evals/side -> 12 cands x 1 gen + top-4 x 5? Use 2 gens x 12 cands x 3 seeds? Keep crisp: 10 cands x 2 gens x 2 seeds + top 3 x 5? Better: 12 cands x 2 gens x 2 = 48!)
    print("\n=== ITEM 6: Demand Stress Sweep (Morning peak, ASSUMED levels, stop at first collapse) ===", flush=True)
    m_cfg = cfg["demand"]["scenarios"]["morning"]
    stress_results: dict[str, Any] = {"note": "Demand multipliers are ASSUMED simulation settings (not real Chandigarh counts).", "levels": {}}
    stress_rows = []
    for mult in (1.0, 1.5, 2.0, 3.0):
        lbl = f"{mult:.1f}x"
        rp_map = {}
        for s in VAL_5:
            rp = STRESS_DIR / f"morning_{lbl}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(
                    rp, s,
                    m_cfg["arterial_nw_vph"] * mult,
                    m_cfg["arterial_se_vph"] * mult,
                    m_cfg["cross_arm_vph"] * mult,
                )
            rp_map[s] = rp
        if mult == 1.0:
            ft_p = get_ft_best_val_plan("morning")
            ad_p = ad_params["morning"]
        else:
            ft_p = _tune_ft(f"str_ft_{lbl}", rp_map, VAL_5, rng, n_cands=12, n_gen=2)
            ad_p = _tune_ad(f"str_ad_{lbl}", rp_map, VAL_5, ft_p, rng, n_cands=12, n_gen=2)
        stasks = []
        for s in VAL_5:
            stasks.append({"tag": f"s_ft_{lbl}", "kind": "ft", "cid": 0, "seed": s, "route": str(rp_map[s]), "params": ft_p})
            stasks.append({"tag": f"s_ad_{lbl}", "kind": "ad", "cid": 0, "seed": s, "route": str(rp_map[s]), "params": ad_p})
        with ProcessPoolExecutor(max_workers=12) as ex:
            srows = [f.result() for f in as_completed([ex.submit(_wk_eval, t) for t in stasks])]
        stress_rows.extend(srows)
        sdf = pd.DataFrame(srows)
        sf = sdf[sdf.tag == f"s_ft_{lbl}"].sort_values("seed")
        sa = sdf[sdf.tag == f"s_ad_{lbl}"].sort_values("seed")
        ci = paired_bootstrap_ci(sa["bl"].to_numpy(), sf["bl"].to_numpy())
        lv = {
            "mult": mult,
            "ft_bl_s": round(float(sf["bl"].mean()), 2),
            "ad_bl_s": round(float(sa["bl"].mean()), 2),
            "ft_occ": round(float(sf["occ"].mean()), 4),
            "ad_occ": round(float(sa["occ"].mean()), 4),
            "ft_col": int(sf["col"].sum()),
            "ad_col": int(sa["col"].sum()),
            "ft_tel": int(sf["tel"].sum()),
            "ad_tel": int(sa["tel"].sum()),
            "ci95": ci,
            "ft_params": ft_p,
            "ad_params": ad_p,
        }
        stress_results["levels"][lbl] = lv
        print(f"  STRESS {lbl}: FT={lv['ft_bl_s']:.2f}s (occ={lv['ft_occ']:.3f}, col={lv['ft_col']}/5, tel={lv['ft_tel']})  AD={lv['ad_bl_s']:.2f}s (occ={lv['ad_occ']:.3f}, col={lv['ad_col']}/5, tel={lv['ad_tel']})  Δ={ci['pct_change']:+.1f}%", flush=True)
        if lv["ft_col"] > 0 or lv["ad_col"] > 0:
            stress_results["stopped_at"] = lbl
            print(f"  -> Stopping stress sweep at {lbl} (collapse detected per Item 6 rule).", flush=True)
            break
    (OUT_DIR / "stress_val_summary.json").write_text(json.dumps(stress_results, indent=2), encoding="utf-8")
    pd.DataFrame(stress_rows).to_csv(OUT_DIR / "stress_val_runs.csv", index=False)
    print(f"[v8.1 Items 5 & 6] DONE in {(time.time()-t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
