"""Round 4 Part 2: Fresh Test on v4 Crossing Network (v4-chandigarh-final) — GATE X1.

Strict seed hygiene (28 brand-new seeds, 0 exact hits via git grep -wE):
  - v4x_r4_test_15 : 15 seeds x 3 scenarios (morning, evening, offpeak) — BOTH optA_only & optA_m6_180!
  - v4x_r4_out_10  : 10 seeds (outage_10m [fallback=ft_best_val], mm_rand25 M/E, corr_fail_10% optA_only & optA_m6_180)
  - v4x_r4_24h_3   : 3 different seeds — headline metric: whole-24h backlog-inclusive delay per vehicle!
                     Run under BOTH optA_only default AND optA_m6_180 max-safety mode!

Controllers (adaptive controllers NOT re-tuned!):
  - ft_best_val            (from Round 4 Part 1, ASSUMPTION, cycle 56-150s, cannot skip empty phases)
  - bb_opt_coord_actuated  ("optimised adaptive control", Stage 3b frozen)
  - shared_stage_d_3seed   (seeds 720000, 730000, 740000, Stage 2b frozen)
  - default_actuated       (ext=1.5, gap=2.5, reference only)

GATE X1: "way better" wording ONLY where paired 95% CI excludes 0 AND gain >= 10% vs ft_best_val.
CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from agents.stage3_robustness import DeterministicHashSensorFeed, MINOR_6, _make_cfg
from agents.stage3b_diagnostics_and_bbopt import _apply_bb_params
from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from demand.generate_chandigarh_3x2 import generate_scenario_file, sample_route
from envs.grid_3x2_env import (
    ActuatedGridController,
    CoordinatedActuatedGridController,
    FixedTimeGridController,
    GridSafetyAuditor,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)
from envs.sensor_noise import SensorNoiseConfig
from envs.stage_d_shared_env import _SharedCycleTracker, _pending_by_junction, decode_shared_actions, evaluate_shared_ppo_episode

SCENARIOS = ("morning", "evening", "offpeak")
SHARED_SEEDS = (720000, 730000, 740000)
TEST_15 = (
    1810113, 1812217, 1814319, 1816429, 1818531,
    1820643, 1822757, 1824863, 1826979, 1829091,
    1831203, 1833317, 1835429, 1837541, 1839657,
)
OUT_10 = (
    1910113, 1912217, 1914319, 1916429, 1918531,
    1920643, 1922757, 1924863, 1926979, 1929091,
)
SEEDS_24H = (2010113, 2020227, 2030341)

OUT_DIR = ROOT / "results" / "v4_crossing_r4"
FT_PATH = OUT_DIR / "ft_best_val_plans.json"
BB_PATH = ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json"
SH_DIR = ROOT / "results" / "chandigarh_3x2" / "stage2b" / "stage_d_shared"
DEM_DIR = ROOT / "demand" / "v4_crossing_r4"

ORIGINS_10 = ("D_NW", "D_SE", "U_NW", "U_SE", "S1_SW", "S1_NE", "S2_SW", "S2_NE", "S3_SW", "S3_NE")


def _gen_rand25_route(cfg: dict[str, Any], base_sc: str, seed: int, out_path: Path, total_s: int = 3900) -> None:
    if out_path.exists():
        return
    sc_cfg = cfg["demand"]["scenarios"][base_sc]
    mix = cfg["demand"]["vehicle_mix"]
    tp = cfg["demand"]["turn_probs"]
    turn_weights = [float(tp["straight"]), float(tp["left"]), float(tp["right"])]
    vtype_names = list(mix.keys())
    vtype_shares = [float(mix[k]["share"]) for k in vtype_names]
    rng = random.Random(int(seed) + 777)
    base_rates = {
        "D_NW": float(sc_cfg["arterial_se_vph"]), "U_NW": float(sc_cfg["arterial_se_vph"]),
        "D_SE": float(sc_cfg["arterial_nw_vph"]), "U_SE": float(sc_cfg["arterial_nw_vph"]),
        "S1_SW": float(sc_cfg["cross_arm_vph"]), "S2_SW": float(sc_cfg["cross_arm_vph"]), "S3_SW": float(sc_cfg["cross_arm_vph"]),
        "S1_NE": float(sc_cfg["cross_arm_vph"]), "S2_NE": float(sc_cfg["cross_arm_vph"]), "S3_NE": float(sc_cfg["cross_arm_vph"]),
    }
    vehicles = []; tc = {"straight": 0, "left": 0, "right": 0}; idx = 0
    for orig in ORIGINS_10:
        mult = rng.uniform(0.75, 1.25)
        rate_s = (base_rates[orig] * mult) / 3600.0
        t = 0.0
        while rate_s > 0:
            t += rng.expovariate(rate_s)
            if t >= float(total_s): break
            vt = rng.choices(vtype_names, weights=vtype_shares, k=1)[0]
            edges = sample_route(rng, orig, turn_weights, tc)
            vehicles.append((t, f"r4_{orig}_{idx:05d}", vt, edges)); idx += 1
    vehicles.sort(key=lambda x: x[0])
    root = ET.Element("routes")
    for vt_name, spec in mix.items():
        ET.SubElement(root, "vType", id=vt_name, vClass=str(spec["vclass"]), guiShape=str(spec["gui_shape"]),
                      length=str(spec["length"]), width=str(spec["width"]), accel=str(spec["accel"]),
                      decel=str(spec["decel"]), maxSpeed=str(spec["max_speed"]), minGap=str(spec["min_gap"]),
                      tau=str(spec["tau"]), sigma=str(spec["sigma"]), startupDelay=str(spec["startup_delay"]),
                      color=str(spec["color"]))
    for t, vid, vt, edges in vehicles:
        ve = ET.SubElement(root, "vehicle", id=vid, type=vt, depart=f"{t:.2f}", departLane="best", departSpeed="max")
        ET.SubElement(ve, "route", edges=" ".join(edges))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def _gen_24h_route(cfg: dict[str, Any], seed: int, out_path: Path) -> None:
    if out_path.exists():
        return
    mix = cfg["demand"]["vehicle_mix"]
    tp = cfg["demand"]["turn_probs"]
    turn_weights = [float(tp["straight"]), float(tp["left"]), float(tp["right"])]
    vtype_names = list(mix.keys())
    vtype_shares = [float(mix[k]["share"]) for k in vtype_names]
    rng = random.Random(int(seed))
    # Locked v4 scale=0.75 profile (825/300/165 peak, 225/225/66 offpeak)
    profile = [(0,6,100,100,32),(6,7,375,215,90),(7,10,825,300,165),(10,16,225,225,66),
               (16,17,240,460,100),(17,20,300,825,165),(20,22,215,270,75),(22,24,115,115,38)]
    vehicles = []; tc = {"straight": 0, "left": 0, "right": 0}; idx = 0
    for h0, h1, nw, se, cr in profile:
        rm = {"D_NW": se, "U_NW": se, "D_SE": nw, "U_SE": nw,
              "S1_SW": cr, "S2_SW": cr, "S3_SW": cr, "S1_NE": cr, "S2_NE": cr, "S3_NE": cr}
        for orig in ORIGINS_10:
            rate_s = float(rm[orig]) / 3600.0
            t = h0 * 3600.0
            while rate_s > 0:
                t += rng.expovariate(rate_s)
                if t >= h1 * 3600.0: break
                vt = rng.choices(vtype_names, weights=vtype_shares, k=1)[0]
                edges = sample_route(rng, orig, turn_weights, tc)
                vehicles.append((t, f"d24_{idx:06d}", vt, edges)); idx += 1
    vehicles.sort(key=lambda x: x[0])
    root = ET.Element("routes")
    for vt_name, spec in mix.items():
        ET.SubElement(root, "vType", id=vt_name, vClass=str(spec["vclass"]), guiShape=str(spec["gui_shape"]),
                      length=str(spec["length"]), width=str(spec["width"]), accel=str(spec["accel"]),
                      decel=str(spec["decel"]), maxSpeed=str(spec["max_speed"]), minGap=str(spec["min_gap"]),
                      tau=str(spec["tau"]), sigma=str(spec["sigma"]), startupDelay=str(spec["startup_delay"]),
                      color=str(spec["color"]))
    for t, vid, vt, edges in vehicles:
        ve = ET.SubElement(root, "vehicle", id=vid, type=vt, depart=f"{t:.2f}", departLane="best", departSpeed="max")
        ET.SubElement(ve, "route", edges=" ".join(edges))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def _eval_with_ft_outage(
    specs, cfg, ft_plan, rp: Path, seed: int, ti: Path, sc: str,
    ctrl_name: str, bb_all: dict[str, Any], bs_int: float, bs_movs: Optional[set[str]],
    sn_cfg: Optional[SensorNoiseConfig] = None, outage_w: Optional[tuple[int, int]] = None,
    total_s: int = 3900, warmup_s: int = 300, is_24h: bool = False, ft_all: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    import traci
    j_ids = list(cfg["network"]["junction_ids"])
    is_ppo = ctrl_name.startswith("shared_stage_d_s")
    model = None; tracker = None
    if ctrl_name == "default_actuated":
        ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5,
                                      sensor_noise_cfg=sn_cfg, backstop_interval_s=bs_int, backstop_movements=bs_movs)
    elif ctrl_name == "bb_opt_coord_actuated":
        ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False,
                                                 sensor_noise_cfg=sn_cfg, backstop_interval_s=bs_int, backstop_movements=bs_movs)
        _apply_bb_params(ctrl, bb_all, sc)
    else:
        ts = int(ctrl_name.split("_s")[-1])
        model = PPO.load(str(SH_DIR / f"seed_{ts}" / "best_stage_d_shared.zip"), device="cpu")
        ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False,
                                                 sensor_noise_cfg=sn_cfg, backstop_interval_s=bs_int, backstop_movements=bs_movs)
        tracker = _SharedCycleTracker(specs, ctrl.sensor)

    if sn_cfg is not None:
        ctrl.sensor = DeterministicHashSensorFeed(sn_cfg)
        if tracker is not None:
            tracker.sensor = ctrl.sensor

    # Dedicated fixed-time fallback controller (shares exact same GridDualRingKernel safety!)
    ft_fb = FixedTimeGridController(specs, cfg, ft_plan["greens_by_j"], ft_plan["offsets_by_j"])
    aud = GridSafetyAuditor(specs, int(cfg["signal_timings"]["yellow_time"]), int(cfg["signal_timings"]["all_red_time"]),
                            int(cfg["signal_timings"]["min_green"]), int(cfg["signal_timings"]["max_green"]))
    vsc: dict[str, float] = {}
    ti.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", str(rp), "--seed", str(seed),
           "--step-length", "1.0", "--lateral-resolution", "0", "--time-to-teleport", "300",
           "--no-warnings", "true", "--no-step-log", "true",
           "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"]
    tel = col = pend_s = pend_e = 0
    next_dec = warmup_s; last_cyc = 82.0; last_cs = 0.0
    out_on = False
    traci.start(cmd)
    try:
        for t in range(total_s):
            if is_24h and t % 3600 == 0:
                hr = t // 3600
                sc_n = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                if ctrl_name == "bb_opt_coord_actuated":
                    _apply_bb_params(ctrl, bb_all, sc_n)

            in_out = outage_w is not None and outage_w[0] <= t < outage_w[1]
            if in_out:
                if not out_on:
                    # Sync FT fallback kernel states from active controller so clearance is strictly legal!
                    for j in j_ids:
                        ft_fb.kernels[j].states = list(ctrl.kernels[j].states)
                        ft_fb.kernels[j].elapsed = list(ctrl.kernels[j].elapsed)
                        ft_fb.kernels[j].cooldown_s = list(ctrl.kernels[j].cooldown_s)
                    out_on = True
                sm = ft_fb.step_all(traci, vsc)
            else:
                if out_on:
                    for j in j_ids:
                        ctrl.kernels[j].states = list(ft_fb.kernels[j].states)
                        ctrl.kernels[j].elapsed = list(ft_fb.kernels[j].elapsed)
                        ctrl.kernels[j].cooldown_s = list(ft_fb.kernels[j].cooldown_s)
                    out_on = False; next_dec = t
                if is_ppo and model is not None and tracker is not None and t >= next_dec:
                    bp = ctrl._compute_plan(); ctrl.last_base_plan = bp
                    pj = _pending_by_junction(traci, j_ids, tracker.orig_cache)
                    obs = tracker.build_shared_obs(traci, ctrl, vsc, last_cyc, last_cs, bp, pj)
                    acts, _ = model.predict(obs, deterministic=True)
                    dec = decode_shared_actions(acts, j_ids, bp, ctrl.min_green, ctrl.max_green)
                    last_cyc = float(dec["cycle_s"]); last_cs = float(dec["coord_strength"])
                    ctrl.apply_tuner_params(dec["mov_max_greens_by_j"], dec["max_gap_by_j"], dec["ring_order_by_j"],
                                            dec["offsets_by_j"], last_cyc, last_cs)
                    tracker.reset_window(pj); next_dec = t + max(15, int(round(last_cyc)))
                sm = ctrl.step_all(traci, vsc)

            for j, st in sm.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            aud.check_tick(t, sm)
            traci.simulationStep()
            if tracker is not None and not in_out:
                tracker.record_tick(traci, ctrl)
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
            if t == warmup_s: pend_s = len(traci.simulation.getPendingVehicles())
            if t == total_s - 1: pend_e = len(traci.simulation.getPendingVehicles())
    finally:
        traci.close()

    xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp), warmup_s=float(warmup_s), total_s=float(total_s))
    waits = []
    tot_dem = 0
    for tr in ET.parse(ti).getroot().findall("tripinfo"):
        dep, arr, wt = float(tr.attrib["depart"]), float(tr.attrib["arrival"]), float(tr.attrib["waitingTime"])
        if dep >= 0 and arr >= 0 and warmup_s <= arr <= total_s:
            waits.append(wt)
        if warmup_s <= max(0.0, dep) <= total_s:
            tot_dem += 1
    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_pct = 100.0 * (len(waits) / meas_h) / max(1.0, tot_dem / meas_h)
    collapsed = bool(tput_pct < 95.0 or (pend_e - pend_s) > 25)
    return {
        "seed": int(seed), "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "bl_delay_s": round(float(xm["backlog_incl_delay_s"]), 4),
        "veh_completed": int(len(waits)),
        "teleports": int(tel), "collisions": int(col), "safety_violations": int(len(aud.violations)),
        "collapsed": collapsed, "recall_triggers": int(ctrl.recall_triggers),
    }


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    cond, ctrl_name, sc, seed, mode = task["cond"], task["ctrl"], task["sc"], int(task["seed"]), task["safety_mode"]
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"{os.getpid()}_{cond}_{mode}_{ctrl_name}_{seed}.xml"
    indep = (cond != "corr_fail_10pct")
    cfg = _make_cfg(load_grid_config(), sc, acct_independent=indep)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    bs_int = 180.0 if mode == "optA_m6_180" else 0.0
    bs_movs = set(MINOR_6) if mode == "optA_m6_180" else None
    sn_cfg = SensorNoiseConfig(0.0, 0.0, 0.10, seed=seed + 91) if cond == "corr_fail_10pct" else None
    out_w = (1200, 1800) if cond == "outage_10m" else None

    if ctrl_name == "ft_best_val":
        fp = ft_all[sc]
        c_ft = FixedTimeGridController(specs, cfg, fp["greens_by_j"], fp["offsets_by_j"])
        r = run_grid_episode(str(rp), seed, c_ft, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
        xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp))
        r["bl_delay_s"] = round(float(xm["backlog_incl_delay_s"]), 4)
    else:
        r = _eval_with_ft_outage(specs, cfg, ft_all[sc], rp, seed, ti, sc, ctrl_name, bb_all, bs_int, bs_movs,
                                 sn_cfg=sn_cfg, outage_w=out_w)
    ti.unlink(missing_ok=True)
    r.update({"cond": cond, "safety_mode": mode, "controller": ctrl_name, "scenario": sc})
    return r


def _wk_24h(args: tuple[str, int, str]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ctrl_name, seed, mode = args
    cfg = _make_cfg(load_grid_config(), "offpeak", acct_independent=True)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    rp = DEM_DIR / f"v4x_24h_s{seed}.rou.xml"
    ti = OUT_DIR / "tmp_xml" / f"24h_{mode}_{ctrl_name}_s{seed}.xml"
    bs_int = 180.0 if mode == "optA_m6_180" else 0.0
    bs_movs = set(MINOR_6) if mode == "optA_m6_180" else None

    if ctrl_name == "ft_best_val":
        import traci
        fp = ft_all["morning"]
        ctrl = FixedTimeGridController(specs, cfg, fp["greens_by_j"], fp["offsets_by_j"])
        aud = GridSafetyAuditor(specs, 4, 2, 8, 60); vsc: dict[str, float] = {}; tel = col = 0
        traci.start(["sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", str(rp), "--seed", str(seed),
                     "--step-length", "1.0", "--lateral-resolution", "0", "--time-to-teleport", "300",
                     "--no-warnings", "true", "--no-step-log", "true",
                     "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"])
        try:
            for t in range(24 * 3600):
                if t % 3600 == 0:
                    hr = t // 3600
                    sc_n = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                    fp = ft_all[sc_n]
                    ctrl.greens = {j: list(v) for j, v in fp["greens_by_j"].items()}
                    ctrl.offsets = {j: int(v) for j, v in fp["offsets_by_j"].items()}
                sm = ctrl.step_all(traci, vsc)
                for j, st in sm.items(): traci.trafficlight.setRedYellowGreenState(j, st)
                aud.check_tick(t, sm); traci.simulationStep()
                tel += int(traci.simulation.getStartingTeleportNumber())
                col += int(traci.simulation.getCollidingVehiclesNumber())
        finally:
            traci.close()
        xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp), warmup_s=0.0, total_s=float(24 * 3600))
        ws = [float(tr.attrib["waitingTime"]) for tr in ET.parse(ti).getroot().findall("tripinfo") if float(tr.attrib["depart"]) >= 0 and float(tr.attrib["arrival"]) >= 0]
        res = {"controller": ctrl_name, "seed": seed, "safety_mode": mode, "veh_completed": len(ws),
               "avg_wait_s": round(float(np.mean(ws)) if ws else 0.0, 3),
               "bl_delay_s": round(float(xm["backlog_incl_delay_s"]), 3),
               "teleports": int(tel), "collisions": int(col), "safety_violations": int(len(aud.violations))}
    else:
        r = _eval_with_ft_outage(specs, cfg, ft_all["morning"], rp, seed, ti, "offpeak", ctrl_name, bb_all,
                                 bs_int, bs_movs, total_s=24 * 3600, warmup_s=0, is_24h=True, ft_all=ft_all)
        res = {"controller": ctrl_name, "seed": seed, "safety_mode": mode, "veh_completed": int(r["veh_completed"]),
               "avg_wait_s": round(float(r["avg_waiting_time_s"]), 3),
               "bl_delay_s": round(float(r["bl_delay_s"]), 3),
               "teleports": int(r["teleports"]), "collisions": int(r["collisions"]),
               "safety_violations": int(r["safety_violations"])}
    ti.unlink(missing_ok=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_grid_config()
    ppo_names = [f"shared_stage_d_s{ts}" for ts in SHARED_SEEDS]
    all_ctrls = ["ft_best_val", "bb_opt_coord_actuated"] + ppo_names + ["default_actuated"]
    tasks: list[dict[str, Any]] = []

    # 1. Normal 15 seeds x 3 scenarios (BOTH optA_only & optA_m6_180!)
    for sc in SCENARIOS:
        cond = f"normal_{sc}"
        for s in TEST_15:
            rp = DEM_DIR / f"{cond}_s{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(cfg, sc, s, rp, duration_s=3900)
            for mode in ("optA_only", "optA_m6_180"):
                for c in all_ctrls:
                    if mode == "optA_m6_180" and c == "ft_best_val":
                        continue
                    tasks.append({"cond": cond, "safety_mode": mode, "ctrl": c, "sc": sc, "seed": s, "route": str(rp)})

    # 2. Outage (10 seeds, fallback=ft_best_val), Random +-25% (10 seeds M/E), Correlated 10% failure (10 seeds M, BOTH modes!)
    for s in OUT_10:
        rp_m = DEM_DIR / f"out_m_s{s}.rou.xml"
        if not rp_m.exists():
            generate_scenario_file(cfg, "morning", s, rp_m, duration_s=3900)
        for c in (["ft_best_val", "bb_opt_coord_actuated"] + ppo_names):
            tasks.append({"cond": "outage_10m", "safety_mode": "optA_only", "ctrl": c, "sc": "morning", "seed": s, "route": str(rp_m)})
        for mode in ("optA_only", "optA_m6_180"):
            for c in all_ctrls:
                if mode == "optA_m6_180" and c == "ft_best_val":
                    continue
                tasks.append({"cond": "corr_fail_10pct", "safety_mode": mode, "ctrl": c, "sc": "morning", "seed": s, "route": str(rp_m)})
        for bsc in ("morning", "evening"):
            rp_r = DEM_DIR / f"mm_rand25_{bsc}_s{s}.rou.xml"
            _gen_rand25_route(cfg, bsc, s, rp_r)
            for c in all_ctrls:
                tasks.append({"cond": f"mm_rand25_{bsc}", "safety_mode": "optA_only", "ctrl": c, "sc": bsc, "seed": s, "route": str(rp_r)})

    print(f"[R4 Part 2] Running {len(tasks)} episodes on {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_wk, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 90 == 0 or i == len(tasks):
                print(f"  ep progress: {i}/{len(tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "part2_all_runs.csv", index=False)

    # 3. Three 24-hour runs (BOTH optA_only & optA_m6_180 for bb_opt + ppo3!)
    for s in SEEDS_24H:
        _gen_24h_route(cfg, s, DEM_DIR / f"v4x_24h_s{s}.rou.xml")
    h_tasks = []
    for s in SEEDS_24H:
        for c in all_ctrls:
            h_tasks.append((c, s, "optA_only"))
        for c in (["bb_opt_coord_actuated"] + ppo_names):
            h_tasks.append((c, s, "optA_m6_180"))
    print(f"\n[R4 Part 2] Running {len(h_tasks)} full 24-hour crossing simulations...", flush=True)
    hrows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(h_tasks))) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_wk_24h, t) for t in h_tasks]), 1):
            hrows.append(fut.result())
            if i % 6 == 0 or i == len(h_tasks):
                print(f"  24h progress: {i}/{len(h_tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)
    hdf = pd.DataFrame(hrows)
    hdf.to_csv(OUT_DIR / "part2_24h_runs.csv", index=False)

    # Build unified GATE X1 table
    trows = []
    for cond in list(dict.fromkeys([t["cond"] for t in tasks])):
        ft_sub = df[(df["cond"] == cond) & (df["controller"] == "ft_best_val")].set_index("seed")["bl_delay_s"]
        ft_col = int(df[(df["cond"] == cond) & (df["controller"] == "ft_best_val")]["collapsed"].sum())
        for mode in ("optA_only", "optA_m6_180"):
            sub = df[(df["cond"] == cond) & (df["safety_mode"] == mode)]
            if sub.empty:
                continue
            piv = sub.pivot_table(index="seed", columns="controller", values="bl_delay_s")
            has_ppo = all(p in piv.columns for p in ppo_names)
            if has_ppo:
                piv["ppo3"] = piv[ppo_names].mean(axis=1)
            common = ft_sub.index.intersection(piv.index)
            bb_ft = paired_bootstrap_ci(piv.loc[common, "bb_opt_coord_actuated"].values, ft_sub.loc[common].values)
            ai_ft = paired_bootstrap_ci(piv.loc[common, "ppo3"].values, ft_sub.loc[common].values) if has_ppo else None
            bb_bad = int(sub[sub["controller"] == "bb_opt_coord_actuated"][["teleports", "collisions", "safety_violations"]].sum().sum())
            ai_bad = int(sub[sub["controller"].isin(ppo_names)][["teleports", "collisions", "safety_violations"]].sum().sum()) if has_ppo else 0
            bb_tel = int(sub[sub["controller"] == "bb_opt_coord_actuated"]["teleports"].sum())
            ai_tel = int(sub[sub["controller"].isin(ppo_names)]["teleports"].sum()) if has_ppo else 0
            ft_tel = int(df[(df["cond"] == cond) & (df["controller"] == "ft_best_val")]["teleports"].sum())
            da_tel = int(sub[sub["controller"] == "default_actuated"]["teleports"].sum()) if "default_actuated" in sub["controller"].values else None
            wb_bb = bool(bb_ft["ci95_hi_s"] < 0.0 and bb_ft["pct_change"] <= -10.0 and bb_bad == 0)
            wb_ai = bool(ai_ft and ai_ft["ci95_hi_s"] < 0.0 and ai_ft["pct_change"] <= -10.0 and ai_bad == 0)
            trows.append({
                "cond": cond, "mode": mode, "n": len(common),
                "ft_s": round(float(ft_sub.loc[common].mean()), 2),
                "bb_s": round(float(piv.loc[common, "bb_opt_coord_actuated"].mean()), 2),
                "ppo3_s": round(float(piv.loc[common, "ppo3"].mean()), 2) if has_ppo else None,
                "def_act_s": round(float(piv.loc[common, "default_actuated"].mean()), 2) if "default_actuated" in piv.columns else None,
                "bb_vs_ft_pct": bb_ft["pct_change"], "bb_vs_ft_ci": f"[{bb_ft['ci95_lo_s']:+.2f},{bb_ft['ci95_hi_s']:+.2f}]", "bb_wins": f"{bb_ft['wins_a']}/{bb_ft['n']}",
                "ppo_vs_ft_pct": ai_ft["pct_change"] if ai_ft else None, "ppo_wins": f"{ai_ft['wins_a']}/{ai_ft['n']}" if ai_ft else None,
                "tel_ft_bb_ppo_da": f"{ft_tel}/{bb_tel}/{ai_tel}/{da_tel}",
                "way_better_bb": wb_bb, "way_better_ppo": wb_ai,
            })
    tdf = pd.DataFrame(trows)
    tdf.to_csv(OUT_DIR / "gate_x1_unified_table.csv", index=False)

    # Headline 24h stats (both optA_only & optA_m6_180 vs ft_best_val!)
    h_ft = hdf[hdf["controller"] == "ft_best_val"].set_index("seed")["bl_delay_s"]
    h_stats: dict[str, Any] = {"ft_best_val_mean_s": round(float(h_ft.mean()), 3), "ft_best_val_sd_s": round(float(h_ft.std(ddof=1)), 3)}
    for mode in ("optA_only", "optA_m6_180"):
        hm = hdf[hdf["safety_mode"] == mode].pivot_table(index="seed", columns="controller", values="bl_delay_s")
        hm["ppo3"] = hm[ppo_names].mean(axis=1)
        h_stats[mode] = {
            "bb_vs_ft": paired_bootstrap_ci(hm["bb_opt_coord_actuated"].values, h_ft.values),
            "ppo3_vs_ft": paired_bootstrap_ci(hm["ppo3"].values, h_ft.values),
            "ppo3_vs_bb": paired_bootstrap_ci(hm["ppo3"].values, hm["bb_opt_coord_actuated"].values),
            "means": {k: round(float(hm[k].mean()), 3) for k in hm.columns},
        }
    (OUT_DIR / "part2_24h_headline_stats.json").write_text(json.dumps(h_stats, indent=2), encoding="utf-8")

    print("\n=== GATE X1 UNIFIED TABLE (v4 CROSSINGS, bl_delay_s) ===")
    print(tdf.to_string(index=False))
    print("\n=== HEADLINE 24-HOUR RUNS (BOTH optA_only & optA_m6_180) ===")
    print(json.dumps(h_stats, indent=2))
    print(f"\n[R4 DONE] Runtime = {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
