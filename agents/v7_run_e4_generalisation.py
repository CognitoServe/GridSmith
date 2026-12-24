"""v7 E4: Generalisation Under Unseen Demand (KEY EXPERIMENT on Chandigarh 3x2 crossings).

Trains 3 seeds of parameter-shared Stage D PPO ('rl_randmix') on a randomised demand
distribution (scale, directional skew, cross ratio, turn mix, time-of-day shape, surges).

Baselines (each with >= compute vs RL training / nominal tuning):
  1. dr_ft_nom        : existing dual-ring FT tuned on nominal (324 evals/sc)
  2. dr_ft_mix        : dual-ring FT tuned on v7_val_mix_6 (366 evals)
  3. bb_opt_nom       : existing OAC tuned on nominal (308 evals/sc)
  4. bb_opt_mix       : OAC evolutionary optimiser tuned on v7_val_mix_6 (366 evals)
  5. default_actuated : untuned reference ONLY (NO badge)

Held-out unseen test patterns (15 fresh seeds x 4 patterns = 60 runs/ctrl + 3 x 24 h runs):
  - heldout_reverse_skew, heldout_midday, heldout_school_run, heldout_event_surge
  - heldout_24h_unseen

ALL controllers run in Safe mode (optA_m6_180, same as demo) with full 1 Hz safety audit
and exact phase_changes counted across every run.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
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
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from agents.stage3_robustness import MINOR_6, _make_cfg
from agents.stage3b_diagnostics_and_bbopt import _apply_bb_params, _sample_candidate
from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v6_part1a_dr_ft_parity import _dr_ft_from_dict, _pack_ring_plan
from demand.generate_v7_demand import (
    HELDOUT_PATTERNS,
    generate_heldout_24h_unseen,
    generate_heldout_pattern,
    generate_randmix_episode,
)
from envs.grid_3x2_env import (
    ActuatedGridController,
    CoordinatedActuatedGridController,
    GridSafetyAuditor,
    load_grid_config,
    parse_grid_network_specs,
)
from envs.v7_rl_env import V7SharedGridVecEnv, evaluate_v7_shared_episode

OUT_DIR = ROOT / "results" / "v7_rl" / "e4_generalisation"
DEM_DIR = ROOT / "demand" / "v7_rl"
CFG_PATH = ROOT / "config" / "chandigarh_3x2.toml"
DR_FT_NOM_PATH = ROOT / "results" / "v6_round5" / "dr_ft_best_val_plans.json"
BB_NOM_PATH = ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json"

VAL_MIX_SEEDS = (3110113, 3112217, 3114319, 3116429, 3118531, 3120643)
HELDOUT_15 = (
    3210113, 3212217, 3214319, 3216429, 3218531,
    3220643, 3222757, 3224863, 3226979, 3229091,
    3231203, 3233317, 3235429, 3237541, 3239657,
)
HELDOUT_24H = (3310113, 3312217, 3314319)
RL_TRAIN_SEEDS = (3610000, 3620000, 3630000)

# Honest time-of-day mapping for nominal-tuned plans on unseen patterns
NOM_MAP = {
    "heldout_reverse_skew": "evening",
    "heldout_midday": "offpeak",
    "heldout_school_run": "morning",
    "heldout_event_surge": "morning",
}


class RewardLogCallback(BaseCallback):
    def __init__(self, out_csv: Path) -> None:
        super().__init__()
        self.out_csv = out_csv
        self.rows: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "ep_reward" in info:
                self.rows.append({
                    "steps": int(self.num_timesteps),
                    "ep_reward": round(float(info["ep_reward"]), 4),
                    "ep_len": int(info.get("ep_len", 0)),
                })
        return True

    def _on_training_end(self) -> None:
        if self.rows:
            pd.DataFrame(self.rows).to_csv(self.out_csv, index=False)


def ensure_demands(cfg: dict[str, Any]) -> None:
    (DEM_DIR / "val_mix").mkdir(parents=True, exist_ok=True)
    for s in VAL_MIX_SEEDS:
        p = DEM_DIR / "val_mix" / f"randmix_s{s}.rou.xml"
        if not p.exists():
            generate_randmix_episode(cfg, s, p, duration_s=3900)
    for pat in HELDOUT_PATTERNS:
        (DEM_DIR / pat).mkdir(parents=True, exist_ok=True)
        for s in HELDOUT_15:
            p = DEM_DIR / pat / f"{pat}_s{s}.rou.xml"
            if not p.exists():
                generate_heldout_pattern(cfg, pat, s, p, duration_s=3900)
    (DEM_DIR / "heldout_24h_unseen").mkdir(parents=True, exist_ok=True)
    for s in HELDOUT_24H:
        p = DEM_DIR / "heldout_24h_unseen" / f"ho24_s{s}.rou.xml"
        if not p.exists():
            generate_heldout_24h_unseen(cfg, s, p)
    print(f"[E4 Demand] Ready: {len(VAL_MIX_SEEDS)} val_mix + {len(HELDOUT_PATTERNS)*len(HELDOUT_15)} heldout + {len(HELDOUT_24H)} 24h", flush=True)


def _eval_rule_episode(args: tuple) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    import traci
    cname, rp_str, seed, warmup_s, total_s, plan_dict, backstop_on = args
    cfg = _make_cfg(load_grid_config(CFG_PATH), "morning", acct_independent=True)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    b_int = 180.0 if backstop_on else 0.0
    b_mov = set(MINOR_6) if backstop_on else None

    if cname in ("dr_ft_nom", "dr_ft_mix"):
        ctrl = _dr_ft_from_dict(specs, cfg, plan_dict)
    elif cname == "default_actuated":
        ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5, backstop_interval_s=b_int, backstop_movements=b_mov)
    else:  # bb_opt_nom / bb_opt_mix
        ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False, backstop_interval_s=b_int, backstop_movements=b_mov)
        _apply_bb_params(ctrl, {"p": plan_dict}, "p")

    aud = GridSafetyAuditor(specs, 4, 2, 8, 60)
    vsc: dict[str, float] = {}
    prev_sm: dict[str, str] = {}
    phase_changes = 0
    tel = col = 0
    tmp_ti = OUT_DIR / f"tmp_{os.getpid()}_{cname}_{seed}.xml"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    traci.start([
        "sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", rp_str,
        "--seed", str(int(seed)), "--step-length", "1.0", "--lateral-resolution", "0",
        "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(tmp_ti),
        "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ])
    try:
        for t in range(total_s):
            sm = ctrl.step_all(traci, vsc)
            for j, st in sm.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
                if j in prev_sm and prev_sm[j] != st:
                    phase_changes += 1
                prev_sm[j] = st
            aud.check_tick(t, sm)
            traci.simulationStep()
            if t >= warmup_s:
                tel += int(traci.simulation.getStartingTeleportNumber())
                col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()
    xm = compute_xml_metrics(tmp_ti, parse_route_departs_and_origins(Path(rp_str)), warmup_s=float(warmup_s), total_s=float(total_s))
    tmp_ti.unlink(missing_ok=True)
    n_fin = int(xm.get("xml_fin_n", 0))
    n_dem = max(1, int(xm.get("xml_dem_n", 1)))
    n_undep = int(xm.get("xml_undep_n", 0))
    tput_pct = 100.0 * n_fin / n_dem
    return {
        "controller": cname, "seed": int(seed),
        "bl_delay_s": round(float(xm["backlog_incl_delay_s"]), 3),
        "avg_wait_s": round(float(xm["xml_avg_wait_s"]), 3),
        "max_wait_s": round(float(xm["xml_max_wait_s"]), 1),
        "throughput": n_fin, "demand_n": n_dem, "tput_pct": round(tput_pct, 2),
        "undeparted": n_undep,
        "collapsed": int(tput_pct < 95.0 or n_undep > 150),
        "teleports": int(tel), "collisions": int(col), "safety_violations": len(aud.violations),
        "phase_changes": phase_changes,
    }


def _eval_rl_episode(args: tuple) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ckpt_p, label, rp_str, seed, warmup_s, total_s, backstop_on = args
    cfg = _make_cfg(load_grid_config(CFG_PATH), "morning", acct_independent=True)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    model = PPO.load(ckpt_p, device="cpu")
    ti_p = OUT_DIR / f"tmp_rl_{os.getpid()}_{seed}.xml"
    r = evaluate_v7_shared_episode(
        model, rp_str, seed, cfg, specs, mode="randmix",
        warmup_s=warmup_s, total_s=total_s, tripinfo_file=str(ti_p),
        backstop_interval_s=180.0 if backstop_on else 0.0,
        backstop_movements=set(MINOR_6) if backstop_on else None,
        audit_transitions=True,
    )
    Path(ti_p).unlink(missing_ok=True)
    r.update({"controller": label, "seed": int(seed)})
    return r


def _eval_24h_rule(args: tuple) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    import traci
    cname, rp_str, seed, plan_obj = args
    cfg = _make_cfg(load_grid_config(CFG_PATH), "morning", acct_independent=True)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    if cname == "dr_ft_nom":
        ctrl = _dr_ft_from_dict(specs, cfg, plan_obj["offpeak"])
    elif cname == "dr_ft_mix":
        ctrl = _dr_ft_from_dict(specs, cfg, plan_obj)
    elif cname == "default_actuated":
        ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5, backstop_interval_s=180.0, backstop_movements=set(MINOR_6))
    elif cname == "bb_opt_nom":
        ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False, backstop_interval_s=180.0, backstop_movements=set(MINOR_6))
        _apply_bb_params(ctrl, plan_obj, "offpeak")
    else:  # bb_opt_mix
        ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False, backstop_interval_s=180.0, backstop_movements=set(MINOR_6))
        _apply_bb_params(ctrl, {"p": plan_obj}, "p")

    aud = GridSafetyAuditor(specs, 4, 2, 8, 60)
    vsc: dict[str, float] = {}
    prev_sm: dict[str, str] = {}
    phase_changes = 0
    tel = col = 0
    ti_p = OUT_DIR / f"tmp_24h_{os.getpid()}_{cname}_{seed}.xml"
    traci.start([
        "sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", rp_str,
        "--seed", str(int(seed)), "--step-length", "1.0", "--lateral-resolution", "0",
        "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(ti_p),
        "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ])
    try:
        for t in range(24 * 3600):
            if t % 3600 == 0 and cname in ("dr_ft_nom", "bb_opt_nom"):
                hr = t // 3600
                sc_n = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                if cname == "dr_ft_nom":
                    ctrl.plans = plan_obj[sc_n]["plans"]
                    ctrl.offsets = plan_obj[sc_n]["offsets"]
                else:
                    _apply_bb_params(ctrl, plan_obj, sc_n)
            sm = ctrl.step_all(traci, vsc)
            for j, st in sm.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
                if j in prev_sm and prev_sm[j] != st:
                    phase_changes += 1
                prev_sm[j] = st
            aud.check_tick(t, sm)
            traci.simulationStep()
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()
    xm = compute_xml_metrics(ti_p, parse_route_departs_and_origins(Path(rp_str)), warmup_s=0.0, total_s=24 * 3600.0)
    ti_p.unlink(missing_ok=True)
    n_fin = int(xm.get("xml_fin_n", 0))
    n_dem = max(1, int(xm.get("xml_dem_n", 1)))
    tput_pct = 100.0 * n_fin / n_dem
    return {
        "controller": cname, "seed": int(seed), "pattern": "heldout_24h_unseen",
        "bl_delay_s": round(float(xm["backlog_incl_delay_s"]), 3),
        "avg_wait_s": round(float(xm["xml_avg_wait_s"]), 3),
        "max_wait_s": round(float(xm["xml_max_wait_s"]), 1),
        "tput_pct": round(tput_pct, 2),
        "collapsed": int(tput_pct < 95.0),
        "teleports": int(tel), "collisions": int(col), "safety_violations": len(aud.violations),
        "phase_changes": phase_changes,
    }


def _sample_dr_mix_candidates(n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cands = [
        _pack_ring_plan((42, 18), (42, 18), (22, 12), (22, 12), (42, 18), (42, 18), (20, 12), (20, 12), (0, 0, 0, 0), (0, 0, 0, 0), 40, 40, 0),
        _pack_ring_plan((36, 16), (36, 16), (20, 12), (20, 12), (36, 16), (36, 16), (18, 12), (18, 12), (0, 1, 0, 0), (0, 1, 0, 0), 32, 32, 0),
        _pack_ring_plan((48, 20), (48, 20), (24, 14), (24, 14), (48, 20), (48, 20), (22, 14), (22, 14), (0, 0, 0, 0), (0, 0, 0, 0), 48, 48, 0),
    ]
    while len(cands) < n:
        m_sum = int(rng.integers(38, 86))
        d_a = int(rng.integers(max(16, m_sum - 32), min(60, m_sum - 8) + 1)); d_b = int(np.clip(m_sum - d_a, 8, 44))
        d_c = int(rng.integers(max(16, m_sum - 32), min(60, m_sum - 8) + 1)); d_d = int(np.clip(m_sum - d_c, 8, 44))
        c_sum = int(rng.integers(24, 52))
        dc1 = int(rng.integers(10, min(36, c_sum - 8) + 1)); dc2 = int(np.clip(c_sum - dc1, 8, 30))
        dc3 = int(rng.integers(10, min(36, c_sum - 8) + 1)); dc4 = int(np.clip(c_sum - dc3, 8, 30))
        u_a = int(np.clip(d_a + int(rng.integers(-8, 9)), 16, 60)); u_b = int(np.clip(m_sum - u_a, 8, 44))
        u_c = int(np.clip(d_c + int(rng.integers(-8, 9)), 16, 60)); u_d = int(np.clip(m_sum - u_c, 8, 44))
        uc1 = int(np.clip(dc1 + int(rng.integers(-6, 7)), 8, 34)); uc2 = int(np.clip(c_sum - uc1, 8, 30))
        uc3 = int(np.clip(dc3 + int(rng.integers(-6, 7)), 8, 34)); uc4 = int(np.clip(c_sum - uc3, 8, 30))
        rd = tuple(int(rng.integers(0, 2)) for _ in range(4))
        ru = tuple(int(rng.integers(0, 2)) for _ in range(4))
        cands.append(_pack_ring_plan((d_a, d_b), (d_c, d_d), (dc1, dc2), (dc3, dc4),
                                     (u_a, u_b), (u_c, u_d), (uc1, uc2), (uc3, uc4),
                                     rd, ru, int(rng.integers(0, 120)), int(rng.integers(0, 120)), int(rng.integers(0, 60))))
    return cands


def tune_dr_ft_mix(workers: int = 14) -> dict[str, Any]:
    out_p = OUT_DIR / "dr_ft_mix_best_plan.json"
    if out_p.exists():
        print("[E4 dr_ft_mix] CACHED", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))
    t0 = time.time()
    cands = _sample_dr_mix_candidates(110, 3810000)
    tasks = [
        ("dr_ft_mix", str(DEM_DIR / "val_mix" / f"randmix_s{s}.rou.xml"), s, 300, 3900, cands[ci], False)
        for ci in range(len(cands)) for s in VAL_MIX_SEEDS[:3]
    ]
    print(f"[E4 dr_ft_mix] Stage 1: {len(cands)} cands x 3 val_mix seeds = {len(tasks)} evals...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_eval_rule_episode, tasks)):
            r["ci"] = i // 3
            rows.append(r)
    df = pd.DataFrame(rows)
    g = df.groupby("ci").agg(bad=("safety_violations", "sum"), tel=("teleports", "sum"), col=("collisions", "sum"),
                             clp=("collapsed", "sum"), bl=("bl_delay_s", "mean")).reset_index()
    g["any_bad"] = g["bad"] + g["tel"] + g["col"]
    g = g.sort_values(["any_bad", "clp", "bl"]).reset_index(drop=True)
    top6 = [int(g.iloc[k]["ci"]) for k in range(6)]

    t2 = [
        ("dr_ft_mix", str(DEM_DIR / "val_mix" / f"randmix_s{s}.rou.xml"), s, 300, 3900, cands[ci], False)
        for ci in top6 for s in VAL_MIX_SEEDS
    ]
    rows2 = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_eval_rule_episode, t2)):
            r["ci"] = top6[i // len(VAL_MIX_SEEDS)]
            rows2.append(r)
    df2 = pd.DataFrame(rows2)
    g2 = df2.groupby("ci").agg(bad=("safety_violations", "sum"), tel=("teleports", "sum"), col=("collisions", "sum"),
                               clp=("collapsed", "sum"), bl=("bl_delay_s", "mean")).reset_index()
    g2["any_bad"] = g2["bad"] + g2["tel"] + g2["col"]
    g2 = g2.sort_values(["any_bad", "clp", "bl"]).reset_index(drop=True)
    win = copy.deepcopy(cands[int(g2.iloc[0]["ci"])])
    win["val_bl_6s"] = round(float(g2.iloc[0]["bl"]), 3)
    win["val_col_6s"] = int(g2.iloc[0]["clp"])
    win["evals_total"] = len(tasks) + len(t2)
    win["sim_hours_total"] = round((len(tasks) + len(t2)) * 3900.0 / 3600.0, 1)
    win["wall_clock_min"] = round((time.time() - t0) / 60.0, 2)
    out_p.write_text(json.dumps(win, indent=2), encoding="utf-8")
    print(f"[E4 dr_ft_mix] Winner cyc={win['cycle_s']}s val_bl={win['val_bl_6s']:.2f}s col={win['val_col_6s']}/6 ({win['evals_total']} evals, {win['wall_clock_min']:.1f} min)", flush=True)
    return win


def tune_bb_opt_mix(workers: int = 14) -> dict[str, Any]:
    out_p = OUT_DIR / "bb_opt_mix_best_params.json"
    if out_p.exists():
        print("[E4 bb_opt_mix] CACHED", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))
    t0 = time.time()
    rng = np.random.default_rng(3820000)
    elites: list[dict[str, Any]] = []
    best_score = (999, 999, 1e9)
    best_cand = None
    total_evals = 0
    hist = []
    for gen in range(4):
        cands = [_sample_candidate(rng, None) if (gen == 0 or not elites) else _sample_candidate(rng, elites[k % len(elites)], sigma=max(0.25, 0.9 - 0.22 * gen)) for k in range(27)]
        tasks = [
            ("bb_opt_mix", str(DEM_DIR / "val_mix" / f"randmix_s{s}.rou.xml"), s, 300, 3900, cands[k], True)
            for k in range(len(cands)) for s in VAL_MIX_SEEDS[:3]
        ]
        total_evals += len(tasks)
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_eval_rule_episode, tasks)):
                r["ci"] = i // 3
                rows.append(r)
        df = pd.DataFrame(rows)
        g = df.groupby("ci").agg(bad=("safety_violations", "sum"), tel=("teleports", "sum"), col=("collisions", "sum"),
                                 clp=("collapsed", "sum"), bl=("bl_delay_s", "mean")).reset_index()
        g["any_bad"] = g["bad"] + g["tel"] + g["col"]
        g = g.sort_values(["any_bad", "clp", "bl"]).reset_index(drop=True)
        elites = [cands[int(g.iloc[k]["ci"])] for k in range(min(6, len(g)))]
        br = g.iloc[0]
        sc = (int(br["any_bad"]), int(br["clp"]), float(br["bl"]))
        hist.append({"gen": gen, "best_bl_3s": round(float(br["bl"]), 2), "best_col": int(br["clp"])})
        print(f"  [E4 bb_opt_mix gen {gen}] bl={br['bl']:.2f}s col={int(br['clp'])}/3 bad={int(br['any_bad'])}", flush=True)
        if sc < best_score:
            best_score = sc
            best_cand = cands[int(br["ci"])]

    pool = [best_cand] + elites[:6]
    t2 = [
        ("bb_opt_mix", str(DEM_DIR / "val_mix" / f"randmix_s{s}.rou.xml"), s, 300, 3900, pool[i], True)
        for i in range(len(pool)) for s in VAL_MIX_SEEDS
    ]
    total_evals += len(t2)
    rows2 = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_eval_rule_episode, t2)):
            r["ci"] = i // len(VAL_MIX_SEEDS)
            rows2.append(r)
    df2 = pd.DataFrame(rows2)
    g2 = df2.groupby("ci").agg(bad=("safety_violations", "sum"), tel=("teleports", "sum"), col=("collisions", "sum"),
                               clp=("collapsed", "sum"), bl=("bl_delay_s", "mean")).reset_index()
    g2["any_bad"] = g2["bad"] + g2["tel"] + g2["col"]
    g2 = g2.sort_values(["any_bad", "clp", "bl"]).reset_index(drop=True)
    win = copy.deepcopy(pool[int(g2.iloc[0]["ci"])])
    win["val_bl_6s"] = round(float(g2.iloc[0]["bl"]), 3)
    win["val_col_6s"] = int(g2.iloc[0]["clp"])
    win["evals_total"] = total_evals
    win["sim_hours_total"] = round(total_evals * 3900.0 / 3600.0, 1)
    win["wall_clock_min"] = round((time.time() - t0) / 60.0, 2)
    win["history"] = hist
    out_p.write_text(json.dumps(win, indent=2), encoding="utf-8")
    print(f"[E4 bb_opt_mix] Winner val_bl={win['val_bl_6s']:.2f}s col={win['val_col_6s']}/6 ({total_evals} evals, {win['wall_clock_min']:.1f} min)", flush=True)
    return win


def train_rl_randmix(sim_cycles: int = 12800, ckpt_cycles: int = 6400, workers: int = 10) -> list[dict[str, Any]]:
    rl_dir = OUT_DIR / "rl_randmix"
    rl_dir.mkdir(parents=True, exist_ok=True)
    tot_steps = sim_cycles * 6
    sels = []
    for s in RL_TRAIN_SEEDS:
        sd = rl_dir / f"seed_{s}"
        meta_p = sd / "seed_meta.json"
        if meta_p.exists() and (sd / "best_rl_randmix.zip").exists():
            print(f"[E4 rl_randmix seed={s}] CACHED", flush=True)
            sels.append(json.loads(meta_p.read_text(encoding="utf-8")))
            continue
        (sd / "checkpoints").mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        vec = V7SharedGridVecEnv(n_workers=workers, cfg_path=CFG_PATH, train_seed_start=s, mode="randmix", num_seconds=1380, warmup_s=180)
        try:
            model = PPO(
                "MlpPolicy", vec,
                n_steps=64, batch_size=256, n_epochs=6,
                learning_rate=3e-4, gamma=0.90, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.0, vf_coef=1.0,
                policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.1},
                seed=s, device="cpu", verbose=0,
            )
            cb_ckpt = CheckpointCallback(
                save_freq=max(1, ckpt_cycles // workers),
                save_path=str(sd / "checkpoints"),
                name_prefix="rl_randmix",
            )
            cb_rew = RewardLogCallback(sd / "train_reward_curve.csv")
            print(f"[E4 rl_randmix seed={s}] Training {sim_cycles} cycles ({tot_steps} SB3 steps) on {workers} workers...", flush=True)
            model.learn(total_timesteps=tot_steps, callback=[cb_ckpt, cb_rew], progress_bar=False)
            model.save(str(sd / "checkpoints" / f"rl_randmix_{tot_steps}_steps.zip"))
        finally:
            vec.close()
        dt_m = (time.time() - t0) / 60.0
        ckpts = sorted((sd / "checkpoints").glob("*.zip"))
        tasks = [
            (str(c), "rl_randmix", str(DEM_DIR / "val_mix" / f"randmix_s{vs}.rou.xml"), vs, 300, 3900, True)
            for c in ckpts for vs in VAL_MIX_SEEDS
        ]
        print(f"[E4 rl_randmix seed={s}] Train done in {dt_m:.2f} min. Validating {len(tasks)} runs on v7_val_mix_6...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=min(12, workers)) as ex:
            for r in ex.map(_eval_rl_episode, tasks):
                r["ckpt"] = Path(tasks[len(rows)][0]).stem
                rows.append(r)
        vdf = pd.DataFrame(rows)
        vdf.to_csv(sd / "val_checkpoints_runs.csv", index=False)
        sm = vdf.groupby("ckpt").agg(
            val_bl_delay_s=("bl_delay_s", "mean"), val_wait_s=("avg_wait_s", "mean"),
            val_tel=("teleports", "sum"), val_col=("collisions", "sum"),
            val_viol=("safety_violations", "sum"), val_collapsed=("collapsed", "sum"),
        ).reset_index()
        sm["qualified"] = (sm["val_tel"] == 0) & (sm["val_col"] == 0) & (sm["val_viol"] == 0) & (sm["val_collapsed"] == 0)
        sm = sm.sort_values(["qualified", "val_tel", "val_col", "val_viol", "val_collapsed", "val_bl_delay_s"],
                            ascending=[False, True, True, True, True, True])
        sm.to_csv(sd / "val_checkpoints_summary.csv", index=False)
        print(sm.round(3).to_string(index=False), flush=True)
        best = sm.iloc[0]
        (sd / "best_rl_randmix.zip").write_bytes((sd / "checkpoints" / f"{best['ckpt']}.zip").read_bytes())
        meta = {
            "train_seed": s, "sim_cycles": sim_cycles, "sb3_steps": tot_steps,
            "est_sim_hours": round(sim_cycles * 75.0 / 3600.0, 1),
            "best_ckpt": str(best["ckpt"]), "qualified": bool(best["qualified"]),
            "val_bl_delay_s": round(float(best["val_bl_delay_s"]), 3),
            "val_tel": int(best["val_tel"]), "val_col": int(best["val_col"]),
            "val_viol": int(best["val_viol"]), "val_collapsed": int(best["val_collapsed"]),
            "train_minutes": round(dt_m, 2),
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        sels.append(meta)
    pd.DataFrame(sels).to_csv(rl_dir / "seed_selection_summary.csv", index=False)
    return sels


def run_heldout_eval(dr_mix: dict, bb_mix: dict, workers: int = 12) -> dict[str, Any]:
    dr_nom = json.loads(DR_FT_NOM_PATH.read_text(encoding="utf-8"))
    bb_nom = json.loads(BB_NOM_PATH.read_text(encoding="utf-8"))
    runs_csv = OUT_DIR / "e4_heldout_runs.csv"
    h24_csv = OUT_DIR / "e4_heldout_24h_runs.csv"

    # 1) 4 held-out 1-hour patterns x 15 fresh seeds
    all_rows = []
    if not runs_csv.exists():
        for pat in HELDOUT_PATTERNS:
            print(f"[E4 Test] Pattern={pat} (15 fresh seeds x 8 controllers/seeds, Safe mode optA_m6_180)...", flush=True)
            tasks_rule = []
            for s in HELDOUT_15:
                rp = str(DEM_DIR / pat / f"{pat}_s{s}.rou.xml")
                nm = NOM_MAP[pat]
                tasks_rule.append(("dr_ft_nom", rp, s, 300, 3900, dr_nom[nm], False))
                tasks_rule.append(("dr_ft_mix", rp, s, 300, 3900, dr_mix, False))
                tasks_rule.append(("bb_opt_nom", rp, s, 300, 3900, bb_nom[nm], True))
                tasks_rule.append(("bb_opt_mix", rp, s, 300, 3900, bb_mix, True))
                tasks_rule.append(("default_actuated", rp, s, 300, 3900, None, True))
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for r in ex.map(_eval_rule_episode, tasks_rule):
                    r["pattern"] = pat
                    all_rows.append(r)
            tasks_rl = []
            for s in HELDOUT_15:
                rp = str(DEM_DIR / pat / f"{pat}_s{s}.rou.xml")
                for ts in RL_TRAIN_SEEDS:
                    ck = str(OUT_DIR / "rl_randmix" / f"seed_{ts}" / "best_rl_randmix.zip")
                    tasks_rl.append((ck, f"rl_randmix_s{ts}", rp, s, 300, 3900, True))
            with ProcessPoolExecutor(max_workers=min(10, workers)) as ex:
                for r in ex.map(_eval_rl_episode, tasks_rl):
                    r["pattern"] = pat
                    all_rows.append(r)
        df = pd.DataFrame(all_rows)
        df.to_csv(runs_csv, index=False)
    else:
        df = pd.read_csv(runs_csv)

    # 2) 24-hour unseen day x 3 fresh seeds
    rows24 = []
    if not h24_csv.exists():
        print("[E4 Test] Pattern=heldout_24h_unseen (3 fresh seeds x 8 controllers/seeds, Safe mode optA_m6_180)...", flush=True)
        tasks_24 = []
        for s in HELDOUT_24H:
            rp = str(DEM_DIR / "heldout_24h_unseen" / f"ho24_s{s}.rou.xml")
            tasks_24.append(("dr_ft_nom", rp, s, dr_nom))
            tasks_24.append(("dr_ft_mix", rp, s, dr_mix))
            tasks_24.append(("bb_opt_nom", rp, s, bb_nom))
            tasks_24.append(("bb_opt_mix", rp, s, bb_mix))
            tasks_24.append(("default_actuated", rp, s, None))
        with ProcessPoolExecutor(max_workers=min(10, workers)) as ex:
            rows24.extend(list(ex.map(_eval_24h_rule, tasks_24)))
        tasks_24_rl = []
        for s in HELDOUT_24H:
            rp = str(DEM_DIR / "heldout_24h_unseen" / f"ho24_s{s}.rou.xml")
            for ts in RL_TRAIN_SEEDS:
                ck = str(OUT_DIR / "rl_randmix" / f"seed_{ts}" / "best_rl_randmix.zip")
                tasks_24_rl.append((ck, f"rl_randmix_s{ts}", rp, s, 0, 24 * 3600, True))
        with ProcessPoolExecutor(max_workers=min(9, workers)) as ex:
            rows24.extend(list(ex.map(_eval_rl_episode, tasks_24_rl)))
        df24 = pd.DataFrame(rows24)
        df24.to_csv(h24_csv, index=False)
    else:
        df24 = pd.read_csv(h24_csv)

    # Raw-log safety audit summary
    all_comb = pd.concat([df, df24], ignore_index=True)
    audit = {
        "total_runs_audited": int(len(all_comb)),
        "total_phase_changes_checked": int(all_comb["phase_changes"].sum()),
        "total_safety_violations": int(all_comb["safety_violations"].sum()),
        "total_collisions": int(all_comb["collisions"].sum()),
        "total_teleports": int(all_comb["teleports"].sum()),
        "by_controller": all_comb.groupby("controller").agg(
            runs=("seed", "count"),
            phase_changes=("phase_changes", "sum"),
            safety_violations=("safety_violations", "sum"),
            collisions=("collisions", "sum"),
            teleports=("teleports", "sum"),
            collapsed=("collapsed", "sum"),
        ).reset_index().to_dict(orient="records"),
    }
    (OUT_DIR / "e4_raw_safety_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Build paired comparisons: rl_randmix_3seed_mean vs EACH equal-budget baseline
    def _group_rl_mean(sub: pd.DataFrame) -> pd.Series:
        rl = sub[sub["controller"].str.startswith("rl_randmix_s")]
        return rl.groupby("seed")["bl_delay_s"].mean()

    def _stats_vs(sub: pd.DataFrame, ref_name: str) -> dict[str, Any]:
        rl_s = _group_rl_mean(sub)
        ref_s = sub[sub["controller"] == ref_name].set_index("seed")["bl_delay_s"]
        idx = sorted(set(rl_s.index) & set(ref_s.index))
        ci = paired_bootstrap_ci(rl_s.loc[idx].values, ref_s.loc[idx].values)
        bad_rl = int(sub[sub["controller"].str.startswith("rl_randmix_s")][["teleports", "collisions", "safety_violations"]].sum().sum())
        bad_ref = int(sub[sub["controller"] == ref_name][["teleports", "collisions", "safety_violations"]].sum().sum())
        pct = float(ci["pct_change"])
        if bad_rl > 0 or bad_ref > 0:
            v = "disqualified (bad events)"
        elif float(ci["ci95_hi_s"]) < 0.0:
            v = "RL wins"
        elif float(ci["ci95_lo_s"]) > 0.0:
            v = f"{ref_name} wins"
        else:
            v = "within noise / tie"
        return {
            "baseline": ref_name,
            "n": len(idx),
            "rl_mean_s": round(float(ci["mean_a"]), 2),
            "ref_mean_s": round(float(ci["mean_b"]), 2),
            "delta_s": round(float(ci["delta_s"]), 2),
            "pct_change": round(pct, 2),
            "ci95_s": [round(float(ci["ci95_lo_s"]), 2), round(float(ci["ci95_hi_s"]), 2)],
            "wins_rl": f"{int(ci['wins_a'])}/{len(idx)}",
            "bad_rl": bad_rl,
            "bad_ref": bad_ref,
            "verdict": v,
        }

    pattern_summaries = []
    for pat in list(HELDOUT_PATTERNS) + ["heldout_24h_unseen"]:
        sub = df24 if pat == "heldout_24h_unseen" else df[df["pattern"] == pat]
        means = {}
        for cn in ("dr_ft_nom", "dr_ft_mix", "bb_opt_nom", "bb_opt_mix", "default_actuated"):
            cs = sub[sub["controller"] == cn]
            means[cn] = {
                "bl_s": round(float(cs["bl_delay_s"].mean()), 2),
                "collapsed": int(cs["collapsed"].sum()),
                "tel": int(cs["teleports"].sum()),
                "col": int(cs["collisions"].sum()),
                "viol": int(cs["safety_violations"].sum()),
            }
        rls = sub[sub["controller"].str.startswith("rl_randmix_s")]
        per_seed = rls.groupby("controller")["bl_delay_s"].mean()
        means["rl_randmix_3seed"] = {
            "bl_s": round(float(per_seed.mean()), 2),
            "sd_s": round(float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0, 2),
            "collapsed": int(rls["collapsed"].sum()),
            "tel": int(rls["teleports"].sum()),
            "col": int(rls["collisions"].sum()),
            "viol": int(rls["safety_violations"].sum()),
        }
        vs_bb_mix = _stats_vs(sub, "bb_opt_mix")
        vs_dr_mix = _stats_vs(sub, "dr_ft_mix")
        vs_bb_nom = _stats_vs(sub, "bb_opt_nom")
        vs_dr_nom = _stats_vs(sub, "dr_ft_nom")
        pattern_summaries.append({
            "pattern": pat,
            "n_seeds": int(len(HELDOUT_24H) if pat == "heldout_24h_unseen" else len(HELDOUT_15)),
            "means": means,
            "rl_vs_bb_opt_mix": vs_bb_mix,
            "rl_vs_dr_ft_mix": vs_dr_mix,
            "rl_vs_bb_opt_nom": vs_bb_nom,
            "rl_vs_dr_ft_nom": vs_dr_nom,
        })

    # Overall across all 4 held-out 1-h patterns (60 runs)
    overall_vs = {
        "bb_opt_mix": _stats_vs(df.assign(seed=df["pattern"] + "_" + df["seed"].astype(str)), "bb_opt_mix"),
        "dr_ft_mix": _stats_vs(df.assign(seed=df["pattern"] + "_" + df["seed"].astype(str)), "dr_ft_mix"),
        "bb_opt_nom": _stats_vs(df.assign(seed=df["pattern"] + "_" + df["seed"].astype(str)), "bb_opt_nom"),
        "dr_ft_nom": _stats_vs(df.assign(seed=df["pattern"] + "_" + df["seed"].astype(str)), "dr_ft_nom"),
    }

    summary = {
        "claim_label": (
            "Chandigarh-style simulation using real road geometry; traffic, demand level "
            "and the current-style signal plan NOT validated against real data."
        ),
        "safety_mode": "optA_m6_180 (Safe mode, same as demo)",
        "nom_pattern_mapping": NOM_MAP,
        "compute_budgets": {
            "dr_ft_mix": {"evals": dr_mix.get("evals_total"), "sim_hours": dr_mix.get("sim_hours_total"), "wall_clock_min": dr_mix.get("wall_clock_min")},
            "bb_opt_mix": {"evals": bb_mix.get("evals_total"), "sim_hours": bb_mix.get("sim_hours_total"), "wall_clock_min": bb_mix.get("wall_clock_min")},
        },
        "patterns": pattern_summaries,
        "overall_60_1h_rl_vs": overall_vs,
        "raw_audit_totals": {k: audit[k] for k in ("total_runs_audited", "total_phase_changes_checked", "total_safety_violations", "total_collisions", "total_teleports")},
    }
    (OUT_DIR / "e4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-cycles", type=int, default=12800)
    parser.add_argument("--ckpt-cycles", type=int, default=6400)
    parser.add_argument("--rl-workers", type=int, default=10)
    parser.add_argument("--eval-workers", type=int, default=14)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_grid_config(CFG_PATH)
    ensure_demands(cfg)
    dr_mix = tune_dr_ft_mix(workers=args.eval_workers)
    bb_mix = tune_bb_opt_mix(workers=args.eval_workers)
    if not args.skip_train:
        rl_sels = train_rl_randmix(sim_cycles=args.sim_cycles, ckpt_cycles=args.ckpt_cycles, workers=args.rl_workers)
        print("[E4 rl_randmix] Seeds done:", [(x["train_seed"], x["val_bl_delay_s"], x["qualified"]) for x in rl_sels], flush=True)
    summary = run_heldout_eval(dr_mix, bb_mix, workers=args.eval_workers)
    print("\n=== E4 GENERALISATION SUMMARY ===")
    for p in summary["patterns"]:
        m = p["means"]
        print(f"  {p['pattern']:22s} | dr_nom={m['dr_ft_nom']['bl_s']:5.1f} dr_mix={m['dr_ft_mix']['bl_s']:5.1f} bb_nom={m['bb_opt_nom']['bl_s']:5.1f} bb_mix={m['bb_opt_mix']['bl_s']:5.1f} rl={m['rl_randmix_3seed']['bl_s']:5.1f}±{m['rl_randmix_3seed']['sd_s']:.1f} act={m['default_actuated']['bl_s']:5.1f} | RL vs bb_mix: {p['rl_vs_bb_opt_mix']['verdict']} ({p['rl_vs_bb_opt_mix']['pct_change']:+.1f}%)")
    print("Raw audit:", summary["raw_audit_totals"])


if __name__ == "__main__":
    main()
