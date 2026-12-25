"""Step D (v9): Demand sweep 1.1x, 1.2x, 1.3x, 1.4x (ASSUMED multipliers) on validation seeds.

Re-tunes BOTH fixed-time (per-junction cycles/splits/offsets) AND winning v9 adaptive mode
with equal budget (63 evals/side: 2 gens x 12 cands x 2 seeds + top 3 x 5 seeds).
Evaluates ALL 4 levels on v5_val_5 + v8_rb_val_extra_5 (10 validation seeds) without stopping early,
so we report the exact collapse start point for fixed-time AND adaptive independently!
Uses ONE persistent ProcessPoolExecutor(max_workers=10) + JSON checkpointing.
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
from agents.v9_step_c_eval import (
    NET,
    META,
    OUT_DIR,
    VAL_5,
    VAL_EXTRA_5,
    _sample_ad_per_j,
    _sample_ft_per_j,
    build_ad_controller,
    ft_to_per_j_seed,
)
from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
STRESS_DIR = ROOT / "demand" / "v5_rb6" / "v9_stress_val"
CKPT_PATH = OUT_DIR / "step_d_ckpt.json"
VAL_10 = VAL_5 + VAL_EXTRA_5
MULTS = (1.1, 1.2, 1.3, 1.4)


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    seed = int(task["seed"])
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"v9d_{os.getpid()}_{task['tag']}_{task['cid']}_{seed}.xml"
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
        "bl": round(float(bl), 4), "occ": r["ring_occ_mean"], "occ_max": r["ring_occ_max"],
        "col": int(r["collapsed"]), "tel": int(r["teleports"]),
        "collis": int(r["collisions"]), "viol": int(r["safety_violations"]),
        "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
    }


def _tune_level(ex: ProcessPoolExecutor, tag: str, kind: str, rp_map: dict[int, Path],
                warm_ft: Optional[dict[str, Any]], rng: np.random.Generator,
                qah: bool, plat: bool, n_cands: int = 12, n_gen: int = 2) -> dict[str, Any]:
    seeds2 = VAL_5[:2]
    elites = []
    best_sc = (999, 999, 1e9)
    best_c = None
    for gen in range(n_gen):
        if gen == 0:
            if kind == "ft":
                cands = ([warm_ft] if warm_ft else []) + [_sample_ft_per_j(rng, warm_ft if (warm_ft and rng.random() < 0.55) else None, 0.7) for _ in range(n_cands - (1 if warm_ft else 0))]
            else:
                assert warm_ft is not None
                cands = [
                    ft_to_per_j_seed(warm_ft, qah=qah, plat=plat, sync=True, rest=True, ext=2.0, gap=2.5),
                    ft_to_per_j_seed(warm_ft, qah=qah, plat=plat, sync=True, rest=False, ext=1.5, gap=2.0),
                ]
                while len(cands) < n_cands:
                    cands.append(_sample_ad_per_j(rng, cands[0] if rng.random() < 0.55 else None, 0.65, qah=qah, plat=plat))
        else:
            if kind == "ft":
                cands = [elites[0]] + [_sample_ft_per_j(rng, elites[k % len(elites)], 0.45) for k in range(n_cands - 1)]
            else:
                cands = [elites[0]] + [_sample_ad_per_j(rng, elites[k % len(elites)], 0.45, qah=qah, plat=plat) for k in range(n_cands - 1)]
        tasks = [{"tag": tag, "kind": kind, "cid": gen * 100 + k, "seed": s, "route": str(rp_map[s]), "params": cands[k]} for k in range(n_cands) for s in seeds2]
        rows = [f.result() for f in as_completed([ex.submit(_wk, t) for t in tasks])]
        bg = pd.DataFrame(rows).groupby("cid").agg(bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean")).reset_index().sort_values(["bad", "col", "bl"])
        elites = [cands[int(c) % 100] for c in list(bg.head(3)["cid"])]
        br = bg.iloc[0]
        if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
            best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"]))
            best_c = cands[int(br["cid"]) % 100]
    pool = [best_c] + [e for e in elites if e is not best_c][:2]
    while len(pool) < 3:
        pool.append(elites[0])
    ct = [{"tag": tag, "kind": kind, "cid": i, "seed": s, "route": str(rp_map[s]), "params": pool[i]} for i in range(3) for s in VAL_5]
    crows = [f.result() for f in as_completed([ex.submit(_wk, t) for t in ct])]
    cg = pd.DataFrame(crows).groupby("cid").agg(bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean")).reset_index().sort_values(["bad", "col", "bl"])
    return dict(pool[int(cg.iloc[0]["cid"])])


def main() -> None:
    t0 = time.time()
    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    m_cfg = cfg["demand"]["scenarios"]["morning"]
    rng = np.random.default_rng(20261230)

    sc_c = json.loads((OUT_DIR / "step_c_summary.json").read_text(encoding="utf-8"))
    best_ft_m_p = sc_c["morning"]["candidates"][sc_c["morning"]["best_ft"]]["params"]
    best_ad_m_p = sc_c["morning"]["candidates"][sc_c["morning"]["best_ad"]]["params"]
    use_qah = bool(best_ad_m_p.get("queue_adaptive_hold", False))
    use_plat = bool(best_ad_m_p.get("upstream_platoon_hold", False))
    print(f"=== STEP D: Demand Sweep 1.1x-1.4x (ASSUMED multipliers, morning, qah={use_qah}, plat={use_plat}) ===", flush=True)

    ckpt: dict[str, Any] = json.loads(CKPT_PATH.read_text(encoding="utf-8")) if CKPT_PATH.exists() else {"levels": {}, "rows": []}
    levels: dict[str, Any] = ckpt["levels"]
    all_rows: list[dict[str, Any]] = ckpt["rows"]

    with ProcessPoolExecutor(max_workers=10) as ex:
        for mult in MULTS:
            lbl = f"{mult:.1f}x"
            if lbl in levels:
                print(f"  {lbl} (cached): FT={levels[lbl]['ft_bl_s']:.2f}s AD={levels[lbl]['ad_bl_s']:.2f}s", flush=True)
                continue
            rp_map = {}
            for s in VAL_10:
                rp = STRESS_DIR / f"morning_{lbl}_s{s}.rou.xml"
                if not rp.exists():
                    generate_rb6_route(
                        rp, s,
                        m_cfg["arterial_nw_vph"] * mult,
                        m_cfg["arterial_se_vph"] * mult,
                        m_cfg["cross_arm_vph"] * mult,
                    )
                rp_map[s] = rp
            ft_p = _tune_level(ex, f"d_ft_{lbl}", "ft", rp_map, best_ft_m_p, rng, qah=False, plat=False)
            ad_p = _tune_level(ex, f"d_ad_{lbl}", "ad", rp_map, ft_p, rng, qah=use_qah, plat=use_plat)

            et = []
            for s in VAL_10:
                et.append({"tag": f"eval_ft_{lbl}", "kind": "ft", "cid": 0, "seed": s, "route": str(rp_map[s]), "params": ft_p})
                et.append({"tag": f"eval_ad_{lbl}", "kind": "ad", "cid": 0, "seed": s, "route": str(rp_map[s]), "params": ad_p})
            erows = [f.result() for f in as_completed([ex.submit(_wk, t) for t in et])]
            all_rows.extend(erows)
            df = pd.DataFrame(erows)
            df_ft = df[df.tag == f"eval_ft_{lbl}"].sort_values("seed")
            df_ad = df[df.tag == f"eval_ad_{lbl}"].sort_values("seed")
            ci = paired_bootstrap_ci(df_ad["bl"].to_numpy(), df_ft["bl"].to_numpy())
            ft_col = int(df_ft["col"].sum())
            ad_col = int(df_ad["col"].sum())
            lv = {
                "mult": mult,
                "ft_bl_s": round(float(df_ft["bl"].mean()), 3),
                "ad_bl_s": round(float(df_ad["bl"].mean()), 3),
                "ft_occ_mean": round(float(df_ft["occ"].mean()), 4),
                "ad_occ_mean": round(float(df_ad["occ"].mean()), 4),
                "ft_occ_max": round(float(df_ft["occ_max"].max()), 4),
                "ad_occ_max": round(float(df_ad["occ_max"].max()), 4),
                "ft_col": ft_col,
                "ad_col": ad_col,
                "ft_tel": int(df_ft["tel"].sum()),
                "ad_tel": int(df_ad["tel"].sum()),
                "ci95": ci,
                "ft_params": ft_p,
                "ad_params": ad_p,
            }
            levels[lbl] = lv
            CKPT_PATH.write_text(json.dumps({"levels": levels, "rows": all_rows}, indent=2), encoding="utf-8")
            print(f"  {lbl} (assumed): FT={lv['ft_bl_s']:.2f}s (occ={lv['ft_occ_mean']:.3f}, col={ft_col}/10, tel={lv['ft_tel']})  AD={lv['ad_bl_s']:.2f}s (occ={lv['ad_occ_mean']:.3f}, col={ad_col}/10, tel={lv['ad_tel']})  Δ={ci['pct_change']:+.2f}%", flush=True)

    ft_first_col = next((f"{m:.1f}x" for m in MULTS if levels[f"{m:.1f}x"]["ft_col"] > 0), None)
    ad_first_col = next((f"{m:.1f}x" for m in MULTS if levels[f"{m:.1f}x"]["ad_col"] > 0), None)
    out = {
        "note": "Demand multipliers (1.1x-1.4x) are ASSUMED simulation settings, NOT real Chandigarh counts.",
        "equal_budget_evals_per_side": 63,
        "val_seeds_eval": list(VAL_10),
        "mode_flags": {"queue_adaptive_hold": use_qah, "upstream_platoon_hold": use_plat},
        "ft_collapse_starts_at": ft_first_col or ">1.4x",
        "ad_collapse_starts_at": ad_first_col or ">1.4x",
        "adaptive_raises_collapse_point": bool(
            (ad_first_col or "9.9x") > (ft_first_col or "9.9x")
        ),
        "levels": levels,
    }
    (OUT_DIR / "step_d_sweep_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "step_d_sweep_runs.csv", index=False)
    print(f"\n  -> FT collapse starts at: {out['ft_collapse_starts_at']} | AD collapse starts at: {out['ad_collapse_starts_at']} | raises={out['adaptive_raises_collapse_point']}", flush=True)
    print(f"[Step D] DONE in {(time.time()-t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
