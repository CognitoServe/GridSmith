"""Step C (v9): Equal-budget evaluation of all 3 hypothesis-driven roundabout ideas + fair per-junction FT re-tune.

STRICT PROTOCOL:
  - Tuning uses v5_val_5 ONLY; selection/confirmation uses all 15 validation seeds
    (v5_val_5 + v8_rb_val_extra_5 + v9_rb_val_5). Zero test seeds touched!
  - Equal tuning budget = 63 evals per variant (2 gens x 12 cands x 2 seeds + top 3 x 5 seeds).
  - Fixed-time baseline is re-tuned with the SAME per-junction freedom and equal budget;
    we keep whichever of old ft_best_val vs new ft_per_j is BETTER on 15 val seeds.
  - Uses ONE persistent ProcessPoolExecutor(max_workers=10) and checkpoints after EVERY variant
    to results/v9_roundabouts/step_c_ckpt.json for crash-safety.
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v5_part2_tune_baselines import compute_bl_delay
from agents.v81_reopt_and_stress import get_ft_best_val_plan
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
VAL_EXTRA_DIR = ROOT / "demand" / "v5_rb6" / "v8_val_extra"
VAL_V9_DIR = ROOT / "demand" / "v5_rb6" / "v9_val"
V81_PARAMS_PATH = ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json"
OUT_DIR = ROOT / "results" / "v9_roundabouts"
CKPT_PATH = OUT_DIR / "step_c_ckpt.json"

J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
VAL_5 = (1120113, 1122217, 1124319, 1126429, 1128531)
VAL_EXTRA_5 = (4110113, 4112217, 4114319, 4116429, 4118531)
VAL_V9_5 = (6110113, 6112217, 6114319, 6116429, 6118531)
VAL_15 = VAL_5 + VAL_EXTRA_5 + VAL_V9_5
TUNING_BUDGET = 63  # 2 * 12 * 2 + 3 * 5


def route_for_val(sc: str, seed: int) -> Path:
    if seed in VAL_5:
        return VAL_DIR / f"{sc}_s{seed}.rou.xml"
    if seed in VAL_EXTRA_5:
        return VAL_EXTRA_DIR / f"{sc}_s{seed}.rou.xml"
    return VAL_V9_DIR / f"{sc}_s{seed}.rou.xml"


def build_ad_controller(specs: dict, p: dict[str, Any]) -> ActuatedRoundaboutController:
    ctrl = ActuatedRoundaboutController(
        specs,
        cross_fairness_wait_s=60.0,
        synchronized_pairs=bool(p.get("synchronized_pairs", True)),
        hold_clamp_max_s=60.0,
        rest_in_main=bool(p.get("rest_in_main", True)),
        force_serve_cross_in_sync=False,
        queue_adaptive_hold=bool(p.get("queue_adaptive_hold", False)),
        qah_wait_thr_veh=int(p.get("qah_wait_thr_veh", 2)),
        upstream_platoon_hold=bool(p.get("upstream_platoon_hold", False)),
        platoon_zone_m=float(p.get("platoon_zone_m", 140.0)),
        platoon_min_veh=int(p.get("platoon_min_veh", 2)),
        platoon_max_extra_s=float(p.get("platoon_max_extra_s", 8.0)),
    )
    cyc = float(p["cycle_s"])
    if "caps_by_j" in p:
        caps_by_j = {j: [int(x) for x in p["caps_by_j"][j]] for j in J_IDS}
        ext_by_j = {j: float(p["ext_by_j"][j]) for j in J_IDS}
        gap_by_j = {j: float(p["gap_by_j"][j]) for j in J_IDS}
        mh_by_j = {j: float(p["main_hold_by_j"][j]) for j in J_IDS}
        ch_by_j = {j: float(p["cross_hold_by_j"][j]) for j in J_IDS}
        ct_by_j = {j: int(p["cross_thr_by_j"][j]) for j in J_IDS}
        off_by_j = {j: float(p["offsets_by_j"][j]) % cyc for j in J_IDS}
    else:
        d_caps = [int(x) for x in p["d_caps"]]
        u_caps = [int(x) for x in p["u_caps"]]
        caps_by_j = {j: (d_caps if j.startswith("D") else u_caps) for j in J_IDS}
        ext_by_j = {j: float(p["d_ext"] if j.startswith("D") else p["u_ext"]) for j in J_IDS}
        gap_by_j = {j: float(p["d_gap"] if j.startswith("D") else p["u_gap"]) for j in J_IDS}
        mh_by_j = {j: float(p["d_main_hold_s"] if j.startswith("D") else p["u_main_hold_s"]) for j in J_IDS}
        ch_by_j = {j: float(p["d_cross_hold_s"] if j.startswith("D") else p["u_cross_hold_s"]) for j in J_IDS}
        ct_by_j = {j: int(p["d_cross_thr"] if j.startswith("D") else p["u_cross_thr"]) for j in J_IDS}
        off_by_j = {
            "D1": 0.0, "D2": float(p["off_d2"]) % cyc, "D3": float(p["off_d3"]) % cyc,
            "U1": float(p["off_u1"]) % cyc, "U2": float(p["off_u2"]) % cyc, "U3": float(p["off_u3"]) % cyc,
        }
    ctrl.apply_tuner_params(
        entry_caps_by_j=caps_by_j,
        ext_by_j=ext_by_j,
        gap_by_j=gap_by_j,
        offsets_by_j=off_by_j,
        cycle_s=cyc,
        coord_strength=float(p.get("coord_strength", 0.0)),
        main_min_hold_by_j=mh_by_j,
        cross_min_hold_by_j=ch_by_j,
        cross_call_threshold_by_j=ct_by_j,
        min_cycle_by_j={j: float(p.get("min_cycle_s", 0.0)) for j in J_IDS},
    )
    return ctrl


def ft_to_per_j_seed(fp: dict[str, Any], qah: bool = False, plat: bool = False,
                     sync: bool = True, rest: bool = True, ext: float = 2.0, gap: float = 2.5) -> dict[str, Any]:
    caps_by_j, mh_by_j, ch_by_j = {}, {}, {}
    for j in J_IDS:
        gm, gc = int(fp["greens_by_j"][j][0]), int(fp["greens_by_j"][j][1])
        caps_by_j[j] = [gm, gm, gc, gc]
        mh_by_j[j] = gm
        ch_by_j[j] = gc
    return {
        "synchronized_pairs": sync,
        "rest_in_main": rest,
        "queue_adaptive_hold": qah,
        "qah_wait_thr_veh": 2,
        "upstream_platoon_hold": plat,
        "platoon_zone_m": 140.0,
        "platoon_min_veh": 2,
        "platoon_max_extra_s": 8.0,
        "caps_by_j": caps_by_j,
        "ext_by_j": {j: ext for j in J_IDS},
        "gap_by_j": {j: gap for j in J_IDS},
        "main_hold_by_j": mh_by_j,
        "cross_hold_by_j": ch_by_j,
        "cross_thr_by_j": {j: 1 for j in J_IDS},
        "min_cycle_s": 0,
        "cycle_s": int(fp["cycle_s"]),
        "coord_strength": 0.0,
        "offsets_by_j": {j: float(fp["offsets_by_j"][j]) for j in J_IDS},
    }


def _sample_ft_per_j(rng: np.random.Generator, base: Optional[dict[str, Any]], sigma: float) -> dict[str, Any]:
    if base is None:
        gb, offs = {}, {}
        for j in J_IDS:
            gm = int(rng.integers(8, 59))
            gc = int(rng.integers(8, min(42, 113 - gm) + 1))
            gb[j] = [gm, gc]
            offs[j] = 0 if j == "D1" else int(rng.integers(0, gm + gc + 12))
        cyc = max(gm + gc + 12 for gm, gc in gb.values())
        return {"cycle_s": int(cyc), "greens_by_j": gb, "offsets_by_j": offs}
    gb, offs = {}, {}
    for j in J_IDS:
        bgm, bgc = base["greens_by_j"][j]
        gm = int(np.clip(bgm + round(rng.normal(0, 7 * sigma)), 8, 60))
        gc = int(np.clip(bgc + round(rng.normal(0, 5 * sigma)), 8, 60))
        gb[j] = [gm, gc]
        cj = gm + gc + 12
        offs[j] = 0 if j == "D1" else int((base["offsets_by_j"][j] + round(rng.normal(0, 12 * sigma))) % cj)
    cyc = max(gm + gc + 12 for gm, gc in gb.values())
    return {"cycle_s": int(cyc), "greens_by_j": gb, "offsets_by_j": offs}


def _sample_ad_per_j(rng: np.random.Generator, base: Optional[dict[str, Any]], sigma: float,
                     qah: bool, plat: bool) -> dict[str, Any]:
    if base is None:
        caps_by_j, mh_by_j, ch_by_j, offs = {}, {}, {}, {}
        for j in J_IDS:
            gm = int(rng.integers(8, 59))
            gc = int(rng.integers(8, min(42, 113 - gm) + 1))
            caps_by_j[j] = [gm, gm, gc, gc]
            mh_by_j[j] = int(rng.integers(max(0, gm - 20), gm + 1))
            ch_by_j[j] = int(rng.integers(max(0, gc - 12), gc + 1))
            offs[j] = 0.0 if j == "D1" else round(float(rng.uniform(0, gm + gc + 12)), 1)
        cyc = int(max(caps_by_j[j][0] + caps_by_j[j][2] + 12 for j in J_IDS))
        return {
            "synchronized_pairs": bool(rng.choice([True, False])),
            "rest_in_main": bool(rng.choice([True, False])),
            "queue_adaptive_hold": qah,
            "qah_wait_thr_veh": int(rng.choice([1, 2, 3, 4])) if qah else 2,
            "upstream_platoon_hold": plat,
            "platoon_zone_m": float(rng.choice([100.0, 140.0, 180.0])) if plat else 140.0,
            "platoon_min_veh": int(rng.choice([2, 3])) if plat else 2,
            "platoon_max_extra_s": float(rng.choice([6.0, 10.0, 14.0])) if plat else 8.0,
            "caps_by_j": caps_by_j,
            "ext_by_j": {j: float(rng.choice([1.0, 1.5, 2.0, 2.5])) for j in J_IDS},
            "gap_by_j": {j: float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])) for j in J_IDS},
            "main_hold_by_j": mh_by_j,
            "cross_hold_by_j": ch_by_j,
            "cross_thr_by_j": {j: int(rng.integers(1, 3)) for j in J_IDS},
            "min_cycle_s": 0,
            "cycle_s": cyc,
            "coord_strength": round(float(rng.uniform(0.0, 0.4)), 3),
            "offsets_by_j": offs,
        }
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 10 * sigma)), 28, 125))
    caps_by_j, mh_by_j, ch_by_j, ext_by_j, gap_by_j, ct_by_j, offs = {}, {}, {}, {}, {}, {}, {}
    for j in J_IDS:
        bc = base["caps_by_j"][j]
        caps_by_j[j] = [
            int(np.clip(bc[0] + round(rng.normal(0, 6 * sigma)), 8, 60)),
            int(np.clip(bc[1] + round(rng.normal(0, 6 * sigma)), 8, 60)),
            int(np.clip(bc[2] + round(rng.normal(0, 5 * sigma)), 8, 60)),
            int(np.clip(bc[3] + round(rng.normal(0, 5 * sigma)), 8, 60)),
        ]
        mh_by_j[j] = int(np.clip(base["main_hold_by_j"][j] + round(rng.normal(0, 6 * sigma)), 0, 60))
        ch_by_j[j] = int(np.clip(base["cross_hold_by_j"][j] + round(rng.normal(0, 5 * sigma)), 0, 60))
        ext_by_j[j] = float(rng.choice([1.0, 1.5, 2.0, 2.5])) if rng.random() < 0.2 else base["ext_by_j"][j]
        gap_by_j[j] = float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.2 else base["gap_by_j"][j]
        ct_by_j[j] = int(np.clip(base["cross_thr_by_j"][j] + round(rng.normal(0, 0.8 * sigma)), 1, 3))
        offs[j] = 0.0 if j == "D1" else round(float((base["offsets_by_j"][j] + rng.normal(0, 10 * sigma)) % cyc), 1)
    return {
        "synchronized_pairs": bool(rng.choice([True, False])) if rng.random() < 0.12 else bool(base["synchronized_pairs"]),
        "rest_in_main": bool(rng.choice([True, False])) if rng.random() < 0.12 else bool(base["rest_in_main"]),
        "queue_adaptive_hold": qah,
        "qah_wait_thr_veh": int(rng.choice([1, 2, 3, 4])) if (qah and rng.random() < 0.3) else int(base["qah_wait_thr_veh"]),
        "upstream_platoon_hold": plat,
        "platoon_zone_m": float(rng.choice([100.0, 140.0, 180.0])) if (plat and rng.random() < 0.25) else float(base["platoon_zone_m"]),
        "platoon_min_veh": int(rng.choice([2, 3])) if (plat and rng.random() < 0.25) else int(base["platoon_min_veh"]),
        "platoon_max_extra_s": float(rng.choice([6.0, 10.0, 14.0])) if (plat and rng.random() < 0.25) else float(base["platoon_max_extra_s"]),
        "caps_by_j": caps_by_j,
        "ext_by_j": ext_by_j,
        "gap_by_j": gap_by_j,
        "main_hold_by_j": mh_by_j,
        "cross_hold_by_j": ch_by_j,
        "cross_thr_by_j": ct_by_j,
        "min_cycle_s": 0,
        "cycle_s": cyc,
        "coord_strength": round(float(np.clip(base["coord_strength"] + rng.normal(0, 0.1 * sigma), 0.0, 0.8)), 3),
        "offsets_by_j": offs,
    }


def _wk_eval(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    seed = int(task["seed"])
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"v9_{os.getpid()}_{task['tag']}_{task['cid']}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)
    p = task["params"]
    if task["kind"] == "ft":
        ctrl: Any = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()},
            {j: int(v) for j, v in p["offsets_by_j"].items()},
        )
    else:
        ctrl = build_ad_controller(specs, p)
    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "cid": int(task["cid"]), "tag": task["tag"], "seed": seed,
        "bl": round(float(bl), 4), "wait": r["avg_waiting_time_s"],
        "max_wait": r["max_waiting_time_s"], "sw": r["switches_per_hour"],
        "occ": r["ring_occ_mean"], "occ_max": r["ring_occ_max"],
        "col": int(r["collapsed"]), "tel": int(r["teleports"]),
        "collis": int(r["collisions"]), "viol": int(r["safety_violations"]),
        "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
        "qah_rel": int(getattr(ctrl, "qah_releases", 0)),
        "plat_h": int(getattr(ctrl, "platoon_holds", 0)),
    }


def _run_pool(ex: ProcessPoolExecutor, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    futs = [ex.submit(_wk_eval, t) for t in tasks]
    return [f.result() for f in as_completed(futs)]


def _save_ckpt(ckpt: dict[str, Any]) -> None:
    CKPT_PATH.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")


def _tune(ex: ProcessPoolExecutor, tag: str, kind: str, sc: str, warm_ft: dict[str, Any],
          rng: np.random.Generator, qah: bool = False, plat: bool = False,
          n_cands: int = 12, n_gen: int = 2) -> dict[str, Any]:
    seeds2 = VAL_5[:2]
    elites = []
    best_sc = (999, 999, 1e9)
    best_c = None
    for gen in range(n_gen):
        t_g = time.time()
        if gen == 0:
            if kind == "ft":
                cands = [warm_ft] + [_sample_ft_per_j(rng, warm_ft if rng.random() < 0.55 else None, 0.7) for _ in range(n_cands - 1)]
            else:
                cands = [
                    ft_to_per_j_seed(warm_ft, qah=qah, plat=plat, sync=True, rest=True, ext=2.0, gap=2.5),
                    ft_to_per_j_seed(warm_ft, qah=qah, plat=plat, sync=True, rest=False, ext=1.5, gap=2.0),
                    ft_to_per_j_seed(warm_ft, qah=qah, plat=plat, sync=False, rest=True, ext=1.5, gap=2.0),
                ]
                while len(cands) < n_cands:
                    cands.append(_sample_ad_per_j(rng, cands[0] if rng.random() < 0.55 else None, 0.65, qah=qah, plat=plat))
        else:
            if kind == "ft":
                cands = [elites[0]] + [_sample_ft_per_j(rng, elites[k % len(elites)], 0.45) for k in range(n_cands - 1)]
            else:
                cands = [elites[0]] + [_sample_ad_per_j(rng, elites[k % len(elites)], 0.45, qah=qah, plat=plat) for k in range(n_cands - 1)]
        tasks = [
            {"tag": tag, "kind": kind, "cid": gen * 100 + k, "seed": s, "route": str(route_for_val(sc, s)), "params": cands[k]}
            for k in range(n_cands) for s in seeds2
        ]
        rows = _run_pool(ex, tasks)
        bg = pd.DataFrame(rows).groupby("cid").agg(bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean")).reset_index().sort_values(["bad", "col", "bl"])
        elites = [cands[int(c) % 100] for c in list(bg.head(3)["cid"])]
        br = bg.iloc[0]
        if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
            best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"]))
            best_c = cands[int(br["cid"]) % 100]
        print(f"    [{tag}] gen{gen} best bl={br['bl']:.2f}s col={int(br['col'])} bad={int(br['bad'])} ({time.time()-t_g:.0f}s)", flush=True)
    pool = [best_c] + [e for e in elites if e is not best_c][:2]
    while len(pool) < 3:
        pool.append(elites[0])
    ct = [{"tag": tag, "kind": kind, "cid": i, "seed": s, "route": str(route_for_val(sc, s)), "params": pool[i]} for i in range(3) for s in VAL_5]
    crows = _run_pool(ex, ct)
    cg = pd.DataFrame(crows).groupby("cid").agg(bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean")).reset_index().sort_values(["bad", "col", "bl"])
    w = cg.iloc[0]
    print(f"    [{tag}] top3-val5 winner bl={w['bl']:.2f}s col={int(w['col'])}/5 bad={int(w['bad'])}", flush=True)
    return dict(pool[int(w["cid"])])


def _confirm_val15(ex: ProcessPoolExecutor, tag: str, kind: str, sc: str, params: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
    tasks = [{"tag": tag, "kind": kind, "cid": 0, "seed": s, "route": str(route_for_val(sc, s)), "params": params} for s in VAL_15]
    rows = _run_pool(ex, tasks)
    df = pd.DataFrame(rows).sort_values("seed")
    return [float(x) for x in df["bl"].to_list()], {
        "bl_mean_s": round(float(df["bl"].mean()), 3),
        "max_wait_mean_s": round(float(df["max_wait"].mean()), 2),
        "sw_h": round(float(df["sw"].mean()), 1),
        "occ_mean": round(float(df["occ"].mean()), 4),
        "col": int(df["col"].sum()),
        "tel": int(df["tel"].sum()),
        "collis": int(df["collis"].sum()),
        "viol": int(df["viol"].sum()),
        "bad": int(df["bad"].sum()),
        "qah_rel_mean": round(float(df["qah_rel"].mean()), 1),
        "plat_h_mean": round(float(df["plat_h"].mean()), 1),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261229)
    v81_all = json.loads(V81_PARAMS_PATH.read_text(encoding="utf-8"))
    ckpt: dict[str, Any] = json.loads(CKPT_PATH.read_text(encoding="utf-8")) if CKPT_PATH.exists() else {"tuned": {}, "val15": {}}

    with ProcessPoolExecutor(max_workers=10) as ex:
        # --- STEP C1: Morning Peak ---
        print(f"=== STEP C: Morning Peak (equal {TUNING_BUDGET}-eval budget on v5_val_5, VAL_15 confirm, persistent pool=10) ===", flush=True)
        ft_old_m = get_ft_best_val_plan("morning")
        if "ft_pj_m" not in ckpt["tuned"]:
            ckpt["tuned"]["ft_pj_m"] = _tune(ex, "ft_pj_m", "ft", "morning", ft_old_m, rng)
            _save_ckpt(ckpt)
        ft_pj_m = ckpt["tuned"]["ft_pj_m"]
        for nm, qah, plat in [
            ("idea1_per_j", False, False),
            ("idea2_per_j_qah", True, False),
            ("idea3_per_j_platoon", False, True),
            ("combined_all3", True, True),
        ]:
            key = f"m_{nm}"
            if key not in ckpt["tuned"]:
                ckpt["tuned"][key] = _tune(ex, key, "ad", "morning", ft_pj_m, rng, qah=qah, plat=plat)
                _save_ckpt(ckpt)

        cands_m = [
            ("ft_old", "ft", ft_old_m),
            ("ft_per_j", "ft", ft_pj_m),
            ("ad_v81", "ad", v81_all["morning"]),
            ("idea1_per_j", "ad", ckpt["tuned"]["m_idea1_per_j"]),
            ("idea2_per_j_qah", "ad", ckpt["tuned"]["m_idea2_per_j_qah"]),
            ("idea3_per_j_platoon", "ad", ckpt["tuned"]["m_idea3_per_j_platoon"]),
            ("combined_all3", "ad", ckpt["tuned"]["m_combined_all3"]),
        ]
        res_m: dict[str, Any] = {}
        arr_m: dict[str, np.ndarray] = {}
        for nm, knd, prm in cands_m:
            vk = f"m_{nm}"
            if vk not in ckpt["val15"]:
                bl_list, st = _confirm_val15(ex, f"v15_{vk}", knd, "morning", prm)
                ckpt["val15"][vk] = {"bl_list": bl_list, "stats": st}
                _save_ckpt(ckpt)
            arr_m[nm] = np.array(ckpt["val15"][vk]["bl_list"])
            st = ckpt["val15"][vk]["stats"]
            res_m[nm] = {"stats": st, "params": prm}
            print(f"  MORNING VAL15 [{nm:20s}]: bl={st['bl_mean_s']:.3f}s  sw={st['sw_h']:.0f}/h  maxW={st['max_wait_mean_s']:.1f}s  col={st['col']} bad={st['bad']}  qah={st['qah_rel_mean']:.0f} plat={st['plat_h_mean']:.0f}", flush=True)

        best_ft_m_nm = min(["ft_old", "ft_per_j"], key=lambda n: (res_m[n]["stats"]["bad"], res_m[n]["stats"]["col"], res_m[n]["stats"]["bl_mean_s"]))
        best_ad_m_nm = min(["ad_v81", "idea1_per_j", "idea2_per_j_qah", "idea3_per_j_platoon", "combined_all3"], key=lambda n: (res_m[n]["stats"]["bad"], res_m[n]["stats"]["col"], res_m[n]["stats"]["bl_mean_s"]))
        for nm in ("ad_v81", "idea1_per_j", "idea2_per_j_qah", "idea3_per_j_platoon", "combined_all3"):
            ci = paired_bootstrap_ci(arr_m[nm], arr_m[best_ft_m_nm])
            res_m[nm]["vs_best_ft"] = ci
            print(f"    vs {best_ft_m_nm}: {nm:20s} Δ={ci['delta_s']:+.3f}s ({ci['pct_change']:+.2f}%) CI=[{ci['ci95_lo_s']:+.2f},{ci['ci95_hi_s']:+.2f}] wins={ci['wins_a']}/15", flush=True)

        win_p_m = res_m[best_ad_m_nm]["params"]
        use_qah = bool(win_p_m.get("queue_adaptive_hold", False))
        use_plat = bool(win_p_m.get("upstream_platoon_hold", False))
        print(f"\n  -> Best morning FT={best_ft_m_nm} ({res_m[best_ft_m_nm]['stats']['bl_mean_s']:.3f}s) | Best morning AD={best_ad_m_nm} ({res_m[best_ad_m_nm]['stats']['bl_mean_s']:.3f}s)", flush=True)

        # --- STEP C2: Evening & Off-Peak ---
        other_res: dict[str, Any] = {}
        for sc in ("evening", "offpeak"):
            print(f"\n=== STEP C ({sc}): Fair per-j FT vs winning v9 mode (qah={use_qah}, plat={use_plat}) ===", flush=True)
            ft_old = get_ft_best_val_plan(sc)
            fk = f"ft_pj_{sc}"
            if fk not in ckpt["tuned"]:
                ckpt["tuned"][fk] = _tune(ex, fk, "ft", sc, ft_old, rng)
                _save_ckpt(ckpt)
            ft_pj = ckpt["tuned"][fk]
            ak = f"ad_v9_{sc}"
            if ak not in ckpt["tuned"]:
                ckpt["tuned"][ak] = _tune(ex, ak, "ad", sc, ft_pj, rng, qah=use_qah, plat=use_plat)
                _save_ckpt(ckpt)
            cand_list = [("ft_old", "ft", ft_old), ("ft_per_j", "ft", ft_pj), ("ad_v81", "ad", v81_all[sc]), ("ad_v9_win_mode", "ad", ckpt["tuned"][ak])]
            if use_qah or use_plat:
                ik = f"ad_i1_{sc}"
                if ik not in ckpt["tuned"]:
                    ckpt["tuned"][ik] = _tune(ex, ik, "ad", sc, ft_pj, rng, qah=False, plat=False)
                    _save_ckpt(ckpt)
                cand_list.append(("idea1_per_j", "ad", ckpt["tuned"][ik]))
            sc_d: dict[str, Any] = {}
            sc_a: dict[str, np.ndarray] = {}
            for nm, knd, prm in cand_list:
                vk = f"{sc}_{nm}"
                if vk not in ckpt["val15"]:
                    bl_list, st = _confirm_val15(ex, f"v15_{vk}", knd, sc, prm)
                    ckpt["val15"][vk] = {"bl_list": bl_list, "stats": st}
                    _save_ckpt(ckpt)
                sc_a[nm] = np.array(ckpt["val15"][vk]["bl_list"])
                st = ckpt["val15"][vk]["stats"]
                sc_d[nm] = {"stats": st, "params": prm}
                print(f"  {sc.upper()} VAL15 [{nm:16s}]: bl={st['bl_mean_s']:.3f}s  sw={st['sw_h']:.0f}/h  col={st['col']} bad={st['bad']}", flush=True)
            bft = min(["ft_old", "ft_per_j"], key=lambda n: (sc_d[n]["stats"]["bad"], sc_d[n]["stats"]["col"], sc_d[n]["stats"]["bl_mean_s"]))
            bad_c = [n for n, _, _ in cand_list if n.startswith("ad") or n.startswith("idea")]
            bad_n = min(bad_c, key=lambda n: (sc_d[n]["stats"]["bad"], sc_d[n]["stats"]["col"], sc_d[n]["stats"]["bl_mean_s"]))
            for n in bad_c:
                sc_d[n]["vs_best_ft"] = paired_bootstrap_ci(sc_a[n], sc_a[bft])
                ci = sc_d[n]["vs_best_ft"]
                print(f"    vs {bft}: {n:16s} Δ={ci['delta_s']:+.3f}s ({ci['pct_change']:+.2f}%) CI=[{ci['ci95_lo_s']:+.2f},{ci['ci95_hi_s']:+.2f}] wins={ci['wins_a']}/15", flush=True)
            other_res[sc] = {"best_ft": bft, "best_ad": bad_n, "candidates": sc_d}

    out = {
        "tuning_budget_evals": TUNING_BUDGET,
        "tuning_seeds": list(VAL_5),
        "confirm_seeds": list(VAL_15),
        "morning": {"best_ft": best_ft_m_nm, "best_ad": best_ad_m_nm, "candidates": res_m},
        "evening": other_res["evening"],
        "offpeak": other_res["offpeak"],
    }
    (OUT_DIR / "step_c_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Step C] DONE in {(time.time()-t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
