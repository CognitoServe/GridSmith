"""Part 2 (v5) Gate A2 Evaluation on NEVER-USED v5_test_15 (15 seeds x 3 scenarios = 45 runs/ctrl).

Evaluates:
  (a) current_style_ft      (ASSUMPTION: cycle 90-120s, Webster splits, tuned on v5_val_5)
  (b) default_actuated      (ext=2.0s, gap=3.0s, Option A recall default)
  (c) bb_opt_coord_actuated (non-AI black-box-optimised coordinated actuated, tuned on v5_val_5)
  (d) residual_ppo_s1130000 / s1140000 / s1150000 (shared residual PPO around (c), reported per seed & 3-seed mean +/- sd)

Independent raw-XML verification included for every saved tripinfo file.
CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."
"""

from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_tune_baselines import apply_bb_rb6_params, compute_bl_delay
from demand.generate_rb6 import generate_rb6_route
from envs.rb6_shared_env import evaluate_rb6_residual
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
PART2_DIR = ROOT / "results" / "v5_roundabouts" / "part2"
FT_PATH = PART2_DIR / "current_style_ft_plans.json"
BB_PATH = PART2_DIR / "bb_opt_rb6_params.json"
PPO_DIR = PART2_DIR / "residual_ppo"
OUT_DIR = PART2_DIR / "gate_a2"
XML_DIR = OUT_DIR / "tripinfo"
TEST_DIR = ROOT / "demand" / "v5_rb6" / "test"

SCENARIOS = ("morning", "evening", "offpeak")
TRAIN_SEEDS = (1130000, 1140000, 1150000)
TEST_SEEDS = (
    1160113, 1162217, 1164319, 1166429, 1168531,
    1170643, 1172757, 1174863, 1176979, 1179091,
    1181203, 1183317, 1185429, 1187541, 1189657,
)


def _xml_verify(ti_path: Path, route_path: Path, reported_wait: float, reported_bl: float, warmup_s: float = 300.0, total_s: float = 3900.0) -> tuple[float, float]:
    waits = []
    sched: dict[str, float] = {}
    for v in ET.parse(route_path).getroot().findall("vehicle"):
        sched[v.attrib["id"]] = float(v.attrib["depart"])
    bls = []
    for tr in ET.parse(ti_path).getroot().findall("tripinfo"):
        vid = tr.attrib["id"]
        dep = float(tr.attrib["depart"])
        arr = float(tr.attrib["arrival"])
        sdep = sched.get(vid, dep if dep >= 0 else total_s)
        if dep < 0.0:
            bls.append(max(0.0, total_s - sdep))
        elif arr < 0.0:
            if sdep >= warmup_s:
                bls.append(float(tr.attrib["waitingTime"]) + float(tr.attrib["departDelay"]))
        elif warmup_s <= arr <= total_s:
            wt = float(tr.attrib["waitingTime"])
            waits.append(wt)
            bls.append(wt + float(tr.attrib["departDelay"]))
    rw = float(np.mean(waits)) if waits else 0.0
    rb = float(np.mean(bls)) if bls else 0.0
    return abs(rw - reported_wait), abs(rb - reported_bl)


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ctrl_name, sc, seed = task["ctrl"], task["sc"], int(task["seed"])
    specs = parse_roundabout_specs(NET, META)
    rp = TEST_DIR / f"{sc}_s{seed}.rou.xml"
    ti = XML_DIR / f"{ctrl_name}_{sc}_s{seed}.xml"

    if ctrl_name == "current_style_ft":
        fp = json.loads(FT_PATH.read_text(encoding="utf-8"))[sc]
        greens = {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}
        offs = {j: int(v) for j, v in fp["offsets_by_j"].items()}
        r = run_roundabout_episode(NET, rp, seed, FixedTimeRoundaboutController(specs, greens, offs), specs, tripinfo_file=ti)
    elif ctrl_name == "default_actuated":
        r = run_roundabout_episode(NET, rp, seed, ActuatedRoundaboutController(specs), specs, tripinfo_file=ti)
    elif ctrl_name == "bb_opt_coord_actuated":
        bp = json.loads(BB_PATH.read_text(encoding="utf-8"))[sc]
        ctrl = ActuatedRoundaboutController(specs)
        apply_bb_rb6_params(ctrl, bp)
        r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti)
    else:
        ts = int(ctrl_name.split("_s")[-1])
        bp = json.loads(BB_PATH.read_text(encoding="utf-8"))[sc]
        ckpt = PPO_DIR / f"seed_{ts}" / "best_rb6_residual.zip"
        model = PPO.load(str(ckpt), device="cpu")
        r = evaluate_rb6_residual(model, rp, seed, sc, bp, specs, tripinfo_file=ti)

    bl, by_orig = compute_bl_delay(ti, rp)
    dw, db = _xml_verify(ti, rp, float(r["avg_waiting_time_s"]), bl)
    row = dict(r)
    row.update({
        "controller": ctrl_name,
        "scenario": sc,
        "bl_delay_s": round(bl, 4),
        "xml_diff_wait_s": dw,
        "xml_diff_bl_s": db,
        "by_orig_json": json.dumps({k: round(v, 2) for k, v in sorted(by_orig.items())}),
    })
    return row


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    """Paired delta = a - b (negative means a is better / lower delay)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    b_mean = float(np.mean(b))
    d_mean = float(np.mean(diff))
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {
        "n": int(len(diff)),
        "mean_a": round(float(np.mean(a)), 3),
        "mean_b": round(b_mean, 3),
        "delta_s": round(d_mean, 3),
        "pct_change": round(100.0 * d_mean / max(1e-9, b_mean), 2),
        "ci95_lo_s": round(lo, 3),
        "ci95_hi_s": round(hi, 3),
        "ci95_lo_pct": round(100.0 * lo / max(1e-9, b_mean), 2),
        "ci95_hi_pct": round(100.0 * hi / max(1e-9, b_mean), 2),
        "wins_a": int(np.sum(diff < 0.0)),
        "ties": int(np.sum(diff == 0.0)),
        "wins_b": int(np.sum(diff > 0.0)),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    XML_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    for sc in SCENARIOS:
        sd = cfg["demand"]["scenarios"][sc]
        for s in TEST_SEEDS:
            rp = TEST_DIR / f"{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"])

    ctrls = ["current_style_ft", "default_actuated", "bb_opt_coord_actuated"] + [f"residual_ppo_s{ts}" for ts in TRAIN_SEEDS]
    tasks = [{"ctrl": c, "sc": sc, "seed": s} for c in ctrls for sc in SCENARIOS for s in TEST_SEEDS]
    print(f"[v5 Gate A2] Running {len(tasks)} episodes across {len(ctrls)} controllers on v5_test_15...", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_worker, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 30 == 0 or i == len(tasks):
                print(f"  progress: {i}/{len(tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)

    df = pd.DataFrame(rows).sort_values(["controller", "scenario", "seed"])
    df.to_csv(OUT_DIR / "gate_a2_runs.csv", index=False)

    # Aggregate table per controller (overall + per scenario)
    agg_cols = {
        "bl_delay_s": ("bl_delay_s", "mean"),
        "avg_wait_s": ("avg_waiting_time_s", "mean"),
        "max_wait_s": ("max_waiting_time_s", "mean"),
        "worst_max_wait_s": ("max_waiting_time_s", "max"),
        "travel_time_s": ("avg_travel_time_s", "mean"),
        "throughput_h": ("throughput_per_hour", "mean"),
        "switches_h": ("switches_per_hour", "mean"),
        "ring_occ_mean": ("ring_occ_mean", "mean"),
        "ring_occ_max": ("ring_occ_max", "max"),
        "teleports": ("teleports", "sum"),
        "collisions": ("collisions", "sum"),
        "violations": ("safety_violations", "sum"),
        "collapsed": ("collapsed", "sum"),
        "recall_triggers": ("recall_triggers", "sum"),
        "xml_max_dwait": ("xml_diff_wait_s", "max"),
        "xml_max_dbl": ("xml_diff_bl_s", "max"),
    }
    ov = df.groupby("controller").agg(**agg_cols).reset_index()
    ov.to_csv(OUT_DIR / "gate_a2_overall.csv", index=False)
    by_sc = df.groupby(["controller", "scenario"]).agg(**agg_cols).reset_index()
    by_sc.to_csv(OUT_DIR / "gate_a2_by_scenario.csv", index=False)

    # Per-approach mean wait table
    app_rows = []
    for ctrl in ctrls:
        for sc in SCENARIOS:
            sub = df[(df["controller"] == ctrl) & (df["scenario"] == sc)]
            acc: dict[str, list[float]] = {}
            for js in sub["by_orig_json"]:
                for k, v in json.loads(js).items():
                    acc.setdefault(k, []).append(float(v))
            row = {"controller": ctrl, "scenario": sc}
            for k in sorted(acc):
                row[k] = round(float(np.mean(acc[k])), 2)
            app_rows.append(row)
    pd.DataFrame(app_rows).to_csv(OUT_DIR / "gate_a2_by_approach.csv", index=False)

    # Build 3-seed mean dataframe per (scenario, seed) for residual PPO
    ppo_names = [f"residual_ppo_s{ts}" for ts in TRAIN_SEEDS]
    piv = df.pivot_table(index=["scenario", "seed"], columns="controller", values="bl_delay_s")
    piv["residual_ppo_3seed"] = piv[ppo_names].mean(axis=1)

    ppo_seed_ov = [float(ov[ov["controller"] == n]["bl_delay_s"].iloc[0]) for n in ppo_names]
    ppo_seed_wt = [float(ov[ov["controller"] == n]["avg_wait_s"].iloc[0]) for n in ppo_names]
    ppo_mean_sd = {
        "bl_delay_mean_s": round(float(np.mean(ppo_seed_ov)), 3),
        "bl_delay_sd_s": round(float(np.std(ppo_seed_ov, ddof=1)), 3),
        "avg_wait_mean_s": round(float(np.mean(ppo_seed_wt)), 3),
        "avg_wait_sd_s": round(float(np.std(ppo_seed_wt, ddof=1)), 3),
        "per_seed_bl_s": {n: round(v, 3) for n, v in zip(ppo_names, ppo_seed_ov)},
        "total_tel": int(df[df["controller"].isin(ppo_names)]["teleports"].sum()),
        "total_col": int(df[df["controller"].isin(ppo_names)]["collisions"].sum()),
        "total_viol": int(df[df["controller"].isin(ppo_names)]["safety_violations"].sum()),
        "total_collapsed": int(df[df["controller"].isin(ppo_names)]["collapsed"].sum()),
    }

    # Paired comparisons
    pairs = [
        ("default_actuated", "current_style_ft"),
        ("bb_opt_coord_actuated", "current_style_ft"),
        ("bb_opt_coord_actuated", "default_actuated"),
        ("residual_ppo_3seed", "current_style_ft"),
        ("residual_ppo_3seed", "default_actuated"),
        ("residual_ppo_3seed", "bb_opt_coord_actuated"),
    ]
    comps: dict[str, Any] = {}
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        comps[key] = {"overall": paired_bootstrap_ci(piv[a].values, piv[b].values)}
        for sc in SCENARIOS:
            ps = piv.loc[sc]
            comps[key][sc] = paired_bootstrap_ci(ps[a].values, ps[b].values)

    summary = {
        "claim_label": "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data.",
        "eval_seeds": list(TEST_SEEDS),
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "raw_xml_verified_count": int(len(df)),
        "xml_max_abs_diff_wait_s": round(float(df["xml_diff_wait_s"].max()), 6),
        "xml_max_abs_diff_bl_s": round(float(df["xml_diff_bl_s"].max()), 6),
        "residual_ppo_3seed": ppo_mean_sd,
        "paired_bootstrap_95ci_bl_delay": comps,
    }
    (OUT_DIR / "gate_a2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== v5 GATE A2 OVERALL (v5_test_15, 45 runs/ctrl) ===")
    print(ov[["controller", "bl_delay_s", "avg_wait_s", "max_wait_s", "travel_time_s", "throughput_h", "ring_occ_mean", "ring_occ_max", "teleports", "collisions", "violations", "collapsed"]].round(3).to_string(index=False))
    print(f"\nresidual_ppo_3seed: bl={ppo_mean_sd['bl_delay_mean_s']} +/- {ppo_mean_sd['bl_delay_sd_s']} s | wait={ppo_mean_sd['avg_wait_mean_s']} +/- {ppo_mean_sd['avg_wait_sd_s']} s | tel={ppo_mean_sd['total_tel']} col={ppo_mean_sd['total_col']} viol={ppo_mean_sd['total_viol']} collapsed={ppo_mean_sd['total_collapsed']}")
    print(f"XML check ({len(df)} runs): max|d_wait|={summary['xml_max_abs_diff_wait_s']}s  max|d_bl|={summary['xml_max_abs_diff_bl_s']}s")
    print("\n=== PAIRED 95% BOOTSTRAP CIs (overall bl_delay_s, neg = A better) ===")
    for k, v in comps.items():
        o = v["overall"]
        print(f"  {k}: {o['delta_s']:+.3f}s ({o['pct_change']:+.2f}%)  CI=[{o['ci95_lo_s']:+.3f}, {o['ci95_hi_s']:+.3f}]s  wins={o['wins_a']}/{o['n']}")


if __name__ == "__main__":
    main()
