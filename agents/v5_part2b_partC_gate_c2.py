"""Part C (v5 Part 2b + 3): Fresh never-used seeds, surprise/mismatch tests & Gate C2 table.

Strict seed hygiene (0 exact hits in repo via git grep -wE):
  - v5_p2b_test_15     : 15 seeds x 3 normal scenarios (morning, evening, offpeak)
  - v5_p2b_surprise_10 : 10 seeds for plan mismatch, stress, noise, outage, dead det, corr-fail

In EVERY table we include `ft_retuned_ref` (Webster-resplit 90s fixed-time for the actual demand,
computed analytically with NO test-seed tuning) so we separate real adaptivity from stale-plan gain.
Keeps `current_style_ft` EXACTLY as locked in results/v5_roundabouts/part2/current_style_ft_plans.json.

CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."
"""

from __future__ import annotations

import argparse
import json
import os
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

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v5_part2_tune_baselines import compute_bl_delay
from agents.v5_part2b_tune_widened import apply_widened_params
from demand.generate_rb6 import ENTRY_STUBS, VTYPES, _trace_route, generate_rb6_route
from envs.rb6_shared_env import evaluate_rb6_residual
from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
    run_roundabout_episode,
)
from envs.sensor_noise import SensorNoiseConfig

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
FT_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
BB_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
PPO_DIR = ROOT / "results" / "v5_roundabouts" / "part2b" / "residual_ppo_widened"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "partC_gate_c2"
DEM_DIR = ROOT / "demand" / "v5_rb6" / "partC"

SCENARIOS = ("morning", "evening", "offpeak")
TRAIN_SEEDS = (1130000, 1140000, 1150000)
TEST_15 = (
    1310113, 1312217, 1314319, 1316429, 1318531,
    1320643, 1322757, 1324863, 1326979, 1329091,
    1331203, 1333317, 1335429, 1337541, 1339657,
)
SURPRISE_10 = (
    1410113, 1412217, 1414319, 1416429, 1418531,
    1420643, 1422757, 1424863, 1426979, 1429091,
)


def _analytical_ft_ref(specs, ft_all, cond: str, sc: str, per_stub_mult: Optional[dict[str, float]] = None):
    """Fixed-time reference retuned analytically (Webster 90s split, NO test tuning) for the actual demand."""
    if cond in ("normal_morning", "normal_evening", "normal_offpeak", "sensor_noise", "outage_10m",
                "dead_det_1j_15m", "corr_fail_optA_only", "corr_fail_optA_180"):
        fp = ft_all[sc]
        greens = {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}
        offs = {j: int(v) for j, v in fp["offsets_by_j"].items()}
        return FixedTimeRoundaboutController(specs, greens, offs)
    if cond == "mm_evening_on_morning_plan":
        fp = ft_all["evening"]
        return FixedTimeRoundaboutController(specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
                                             {j: int(v) for j, v in fp["offsets_by_j"].items()})
    if cond in ("stress_plus20", "stress_plus35", "stress_surge_15m", "stress_lane_block_15m"):
        # Peak arterial heavily loaded -> give maximum legal arterial split within 90s cycle (60/18)
        return FixedTimeRoundaboutController(specs, {j: (60, 18) for j in specs})
    # Day-to-day +-25% per approach -> Webster proportional per roundabout (eff=78s, 90s cycle)
    mm = per_stub_mult or {}
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    sd = cfg["demand"]["scenarios"][sc]
    nw_b, se_b, cr_b = sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"]
    greens = {}
    for j in specs:
        is_d = j.startswith("D")
        m_art = max(nw_b * mm.get(f"{'D' if is_d else 'U'}_SE_to_{'D3' if is_d else 'U3'}", 1.0),
                    se_b * mm.get(f"{'D' if is_d else 'U'}_NW_to_{'D1' if is_d else 'U1'}", 1.0)) / (3.0 if is_d else 2.0)
        # Approximate cross saturation from junction index
        idx = j[1]
        m_cr = cr_b * max(mm.get(f"S{idx}_SW_to_D{idx}", 1.0), mm.get(f"S{idx}_NE_to_U{idx}", 1.0)) / 2.0
        frac = m_art / max(1.0, m_art + m_cr)
        gm = max(18, min(60, int(round(78.0 * frac))))
        gc = max(18, min(60, 78 - gm))
        greens[j] = (gm, gc)
    return FixedTimeRoundaboutController(specs, greens)


def _eval_act(
    specs, rp: Path, seed: int, ti: Path,
    bb_p: Optional[dict[str, Any]] = None,
    sn_cfg: Optional[SensorNoiseConfig] = None,
    indep: bool = True,
    backstop_s: float = 0.0,
    outage_w: Optional[tuple[int, int]] = None,
    dead_det_w: Optional[tuple[str, int, int]] = None,
    blk: Optional[dict[str, Any]] = None,
    total_s: int = 3900, warmup_s: int = 300,
) -> dict[str, Any]:
    import traci
    ctrl = ActuatedRoundaboutController(
        specs, sensor_noise_cfg=sn_cfg, recall_mode="accounting",
        accounting_upstream_independent=indep, backstop_interval_s=backstop_s,
        cross_fairness_wait_s=60.0,
    )
    if bb_p is not None:
        apply_widened_params(ctrl, bb_p)
    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    ti.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
           "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
           "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"]
    tel = col = pend_s = pend_e = switches = occ_n = 0
    occ_sum = occ_max = 0.0
    prev_g: dict[tuple[str, int], bool] = {}
    out_on = bn_on = False
    traci.start(cmd)
    try:
        for t in range(total_s):
            if blk is not None:
                if t == int(blk["start_s"]) and not bn_on:
                    traci.lane.setDisallowed(str(blk["lane_id"]), ["all"]); bn_on = True
                elif t == int(blk["end_s"]) and bn_on:
                    traci.lane.setDisallowed(str(blk["lane_id"]), []); bn_on = False
            in_out = outage_w is not None and outage_w[0] <= t < outage_w[1]
            if in_out and not out_on:
                ctrl.apply_plain_defaults(); out_on = True
            elif not in_out and out_on:
                out_on = False
                if bb_p is not None:
                    apply_widened_params(ctrl, bb_p)
            if dead_det_w is not None and dead_det_w[1] <= t < dead_det_w[2]:
                dj = dead_det_w[0]
                saved = ctrl.j_ids
                ctrl.j_ids = [jj for jj in saved if jj != dj]
                tm = ctrl.step_all(traci, vsc)
                ctrl.j_ids = saved
                cp = (t - dead_det_w[1]) % 90
                req = frozenset((0, 1)) if cp < 56 else (frozenset() if cp < 62 else (frozenset((2, 3)) if cp < 84 else frozenset()))
                tm[dj] = ctrl.kernels[dj].step_second(traci, req, vsc)
            else:
                tm = ctrl.step_all(traci, vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm)
            traci.simulationStep()
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
            if t == warmup_s: pend_s = len(traci.simulation.getPendingVehicles())
            if t >= warmup_s:
                if t % 5 == 0:
                    occs = [ctrl.kernels[j].mean_ring_occupancy(traci, vsc) for j in specs]
                    occ_sum += float(np.mean(occs)); occ_max = max(occ_max, max(occs)); occ_n += 1
                for j, sp in specs.items():
                    for i, arm in enumerate(ENTRY_ORDER):
                        hg = "G" in tm[j][sp.tls_ids[arm]]
                        if (j, i) in prev_g and not prev_g[(j, i)] and hg: switches += 1
                        prev_g[(j, i)] = hg
            if t == total_s - 1: pend_e = len(traci.simulation.getPendingVehicles())
    finally:
        traci.close()

    waits, durs = [], []
    mw = 0.0; unfin = undep = tot_dem = 0
    for tr in ET.parse(ti).getroot().findall("tripinfo"):
        dep, arr, wt, dur = float(tr.attrib["depart"]), float(tr.attrib["arrival"]), float(tr.attrib["waitingTime"]), float(tr.attrib["duration"])
        if dep < 0: undep += 1
        elif arr < 0: unfin += 1; mw = max(mw, wt)
        elif warmup_s <= arr <= total_s: waits.append(wt); durs.append(dur); mw = max(mw, wt)
        if warmup_s <= max(0.0, dep) <= total_s: tot_dem += 1
    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_pct = 100.0 * (len(waits) / meas_h) / max(1.0, tot_dem / meas_h)
    collapsed = bool(tput_pct < 95.0 or (pend_e - pend_s) > 25)
    return {
        "seed": int(seed), "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(mw), 4),
        "throughput_per_hour": round(len(waits) / meas_h, 2),
        "pending_end": int(pend_e), "ring_occ_mean": round(occ_sum / max(1, occ_n), 4),
        "ring_occ_max": round(occ_max, 4), "safety_violations": int(len(aud.violations)),
        "teleports": int(tel), "collisions": int(col), "collapsed": collapsed,
        "recall_triggers": int(ctrl.recall_triggers), "backstop_triggers": int(ctrl.backstop_triggers),
        "fairness_overrides": int(ctrl.fairness_overrides),
    }


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    specs = parse_roundabout_specs(NET, META)
    cond, ctrl_name, sc, seed = task["cond"], task["ctrl"], task["sc"], int(task["seed"])
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"{os.getpid()}_{cond}_{ctrl_name}_{seed}.xml"
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    # Controller assumes plan scenario `plan_sc` (for mm_evening_on_morning_plan, plan_sc = 'morning'!)
    plan_sc = str(task["plan_sc"])

    sn_cfg = None; indep = True; bs = 0.0; outage = None; dead_det = None; blk = None
    if cond == "sensor_noise":
        sn_cfg = SensorNoiseConfig(0.20, 0.30, 0.10, seed=seed + 77)
    elif cond == "corr_fail_optA_only":
        sn_cfg = SensorNoiseConfig(0.0, 0.0, 0.10, seed=seed + 91); indep = False
    elif cond == "corr_fail_optA_180":
        sn_cfg = SensorNoiseConfig(0.0, 0.0, 0.10, seed=seed + 91); indep = False; bs = 180.0
    elif cond == "outage_10m":
        outage = (1200, 1800)
    elif cond == "dead_det_1j_15m":
        dead_det = ("D2", 1200, 2100)
    elif cond == "stress_lane_block_15m":
        blk = {"start_s": 1200, "end_s": 2100, "lane_id": "D2_to_D1_0"}

    if ctrl_name == "current_style_ft":
        fp = ft_all[plan_sc]
        c_ft = FixedTimeRoundaboutController(specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
                                             {j: int(v) for j, v in fp["offsets_by_j"].items()})
        r = run_roundabout_episode(NET, rp, seed, c_ft, specs, tripinfo_file=ti, blocked_lane_cfg=blk)
    elif ctrl_name == "ft_retuned_ref":
        c_fr = _analytical_ft_ref(specs, ft_all, cond, sc, task.get("per_stub_mult"))
        r = run_roundabout_episode(NET, rp, seed, c_fr, specs, tripinfo_file=ti, blocked_lane_cfg=blk)
    elif ctrl_name == "default_actuated":
        r = _eval_act(specs, rp, seed, ti, None, sn_cfg, indep, bs, outage, dead_det, blk)
    elif ctrl_name == "bb_opt_widened":
        r = _eval_act(specs, rp, seed, ti, bb_all[plan_sc], sn_cfg, indep, bs, outage, dead_det, blk)
    else:
        ts = int(ctrl_name.split("_s")[-1])
        model = PPO.load(str(PPO_DIR / f"seed_{ts}" / "best_rb6w_residual.zip"), device="cpu")
        r = evaluate_rb6_residual(
            model, rp, seed, plan_sc, bb_all[plan_sc], specs, tripinfo_file=ti,
            sensor_noise_cfg=sn_cfg, recall_mode="accounting", accounting_upstream_independent=indep,
            backstop_interval_s=bs, outage_window_s=outage, dead_detector_w=dead_det, blocked_lane_cfg=blk,
        )

    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    r.update({"cond": cond, "controller": ctrl_name, "scenario": sc, "plan_sc": plan_sc, "bl_delay_s": round(bl, 4)})
    return r


def _run_24h(ctrl_name: str, seed: int) -> dict[str, Any]:
    import traci
    specs = parse_roundabout_specs(NET, META)
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    rp = DEM_DIR / f"run_24h_s{seed}.rou.xml"
    if not rp.exists():
        rng = np.random.default_rng(seed)
        root = ET.Element("routes")
        for vt_id, _, attrs in VTYPES: ET.SubElement(root, "vType", {"id": vt_id, **attrs})
        vt_ids = [v[0] for v in VTYPES]; vt_ps = [v[1] for v in VTYPES]
        profile = [(0,6,120,120,40),(6,7,450,260,110),(7,10,990,360,198),(10,16,270,270,79),(16,17,290,560,120),(17,20,360,990,198),(20,22,260,320,90),(22,24,140,140,45)]
        vehs = []; ctr = 0
        for h0, h1, nw, se, cr in profile:
            rm = {"art_nw": nw, "art_se": se, "cross": cr}
            for stub_e, rb, arm, role in ENTRY_STUBS:
                t = h0 * 3600.0 + float(rng.exponential(3600.0 / float(rm[role])))
                while t < h1 * 3600.0:
                    vehs.append((t, ctr, str(rng.choice(vt_ids, p=vt_ps)), _trace_route(stub_e, rb, arm, rng)))
                    ctr += 1; t += float(rng.exponential(3600.0 / float(rm[role])))
        vehs.sort(key=lambda x: x[0])
        for t, idx, vt, rt in vehs:
            ve = ET.SubElement(root, "vehicle", {"id": f"d24_{idx}", "type": vt, "depart": f"{t:.2f}", "departLane": "best", "departSpeed": "max"})
            ET.SubElement(ve, "route", {"edges": rt})
        ET.ElementTree(root).write(rp, encoding="utf-8", xml_declaration=True)

    ti = OUT_DIR / f"tripinfo_24h_{ctrl_name}.xml"
    if ctrl_name == "current_style_ft":
        fp = ft_all["morning"]
        ctrl = FixedTimeRoundaboutController(specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}, {j: int(v) for j, v in fp["offsets_by_j"].items()})
    elif ctrl_name == "default_actuated":
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
    else:
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bb_all["morning"])
    aud = RoundaboutSafetyAuditor(specs); vsc: dict[str, float] = {}; tel = col = 0
    traci.start(["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
                 "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
                 "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"])
    try:
        for t in range(24 * 3600):
            if t % 3600 == 0:
                hr = t // 3600
                sc_n = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                if ctrl_name == "current_style_ft":
                    fp = ft_all[sc_n]
                    ctrl.greens = {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}
                    ctrl.offsets = {j: int(v) for j, v in fp["offsets_by_j"].items()}
                elif ctrl_name == "bb_opt_widened":
                    apply_widened_params(ctrl, bb_all[sc_n])
            tm = ctrl.step_all(traci, vsc)
            for j, m in tm.items():
                for tl, s in m.items(): traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm); traci.simulationStep()
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()
    ws = [float(tr.attrib["waitingTime"]) for tr in ET.parse(ti).getroot().findall("tripinfo") if float(tr.attrib["depart"]) >= 0 and float(tr.attrib["arrival"]) >= 0]
    ti.unlink(missing_ok=True)
    return {"controller": ctrl_name, "veh_completed": len(ws), "avg_wait_s": round(float(np.mean(ws)) if ws else 0.0, 2),
            "tel": int(tel), "col": int(col), "viol": int(len(aud.violations))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))

    # Build route maps
    tasks: list[dict[str, Any]] = []
    ppo_names = [f"residual_ppo_s{ts}" for ts in TRAIN_SEEDS]
    sel_df = pd.read_csv(PPO_DIR / "seed_selection_summary.csv").sort_values(["qualified", "val_bl_s"], ascending=[False, True])
    best_ppo = f"residual_ppo_s{int(sel_df.iloc[0]['train_seed'])}"
    norm_ctrls = ["current_style_ft", "ft_retuned_ref", "default_actuated", "bb_opt_widened"] + ppo_names
    surp_ctrls = ["current_style_ft", "ft_retuned_ref", "default_actuated", "bb_opt_widened", best_ppo]

    # 1. Normal (15 seeds x 3 scenarios)
    for sc in SCENARIOS:
        sd = cfg["demand"]["scenarios"][sc]
        cond = f"normal_{sc}"
        for s in TEST_15:
            rp = DEM_DIR / f"{cond}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"])
            for c in norm_ctrls:
                tasks.append({"cond": cond, "ctrl": c, "sc": sc, "plan_sc": sc, "seed": s, "route": str(rp)})

    # 2. Plan mismatch & stress (10 fresh seeds each; current_style_ft NOT retuned!)
    for s in SURPRISE_10:
        rng = np.random.default_rng(s + 505)
        for base_sc in ("morning", "evening"):
            sd = cfg["demand"]["scenarios"][base_sc]
            mults = {st[0]: round(float(rng.uniform(0.75, 1.25)), 3) for st in ENTRY_STUBS}
            cond = f"mm_rand25_{base_sc}"
            rp = DEM_DIR / f"{cond}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"], per_stub_mult=mults)
            for c in surp_ctrls:
                tasks.append({"cond": cond, "ctrl": c, "sc": base_sc, "plan_sc": base_sc, "seed": s, "route": str(rp), "per_stub_mult": mults})

        # Evening traffic arriving on morning plan!
        sd_e = cfg["demand"]["scenarios"]["evening"]
        rp_e = DEM_DIR / f"mm_ev_on_m_s{s}.rou.xml"
        if not rp_e.exists():
            generate_rb6_route(rp_e, s + 11, sd_e["arterial_nw_vph"], sd_e["arterial_se_vph"], sd_e["cross_arm_vph"])
        for c in surp_ctrls:
            tasks.append({"cond": "mm_evening_on_morning_plan", "ctrl": c, "sc": "evening", "plan_sc": "morning", "seed": s, "route": str(rp_e)})

        sd_m = cfg["demand"]["scenarios"]["morning"]
        rp_p20 = DEM_DIR / f"st_p20_s{s}.rou.xml"
        if not rp_p20.exists():
            generate_rb6_route(rp_p20, s, sd_m["arterial_nw_vph"] * 1.20, sd_m["arterial_se_vph"] * 1.20, sd_m["cross_arm_vph"] * 1.20)
        rp_p35 = DEM_DIR / f"st_p35_s{s}.rou.xml"
        if not rp_p35.exists():
            generate_rb6_route(rp_p35, s, sd_m["arterial_nw_vph"] * 1.35, sd_m["arterial_se_vph"] * 1.35, sd_m["cross_arm_vph"] * 1.35)
        rp_sg = DEM_DIR / f"st_surge_s{s}.rou.xml"
        if not rp_sg.exists():
            generate_rb6_route(rp_sg, s, sd_m["arterial_nw_vph"], sd_m["arterial_se_vph"], sd_m["cross_arm_vph"], surge_nw_window=(1200.0, 2100.0, 400.0))
        rp_m = DEM_DIR / f"st_clean_s{s}.rou.xml"
        if not rp_m.exists():
            generate_rb6_route(rp_m, s, sd_m["arterial_nw_vph"], sd_m["arterial_se_vph"], sd_m["cross_arm_vph"])
        for cond, rp_c in (("stress_plus20", rp_p20), ("stress_plus35", rp_p35), ("stress_surge_15m", rp_sg), ("stress_lane_block_15m", rp_m),
                           ("sensor_noise", rp_m), ("outage_10m", rp_m), ("dead_det_1j_15m", rp_m),
                           ("corr_fail_optA_only", rp_m), ("corr_fail_optA_180", rp_m)):
            for c in surp_ctrls:
                tasks.append({"cond": cond, "ctrl": c, "sc": "morning", "plan_sc": "morning", "seed": s, "route": str(rp_c)})

    print(f"[Part C] Running {len(tasks)} episodes (best_ppo={best_ppo}) on {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_wk, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 90 == 0 or i == len(tasks):
                print(f"  progress: {i}/{len(tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "partC_all_runs.csv", index=False)

    # 24-hour run (1 seed = 1410113)
    print("[Part C] Running 24-hour demand profile...", flush=True)
    c24 = ["current_style_ft", "default_actuated", "bb_opt_widened"]
    with ProcessPoolExecutor(max_workers=3) as ex:
        r24 = [fut.result() for fut in as_completed([ex.submit(_run_24h, c, 1410113) for c in c24])]
    (OUT_DIR / "partC_24h_summary.json").write_text(json.dumps(r24, indent=2), encoding="utf-8")

    # Build unified Gate C2 table (ALL scenarios, paired 95% CIs vs current_style_ft, default_actuated, bb_opt_widened)
    all_conds = list(dict.fromkeys([t["cond"] for t in tasks]))
    table_rows = []
    for cond in all_conds:
        sub = df[df["cond"] == cond]
        piv = sub.pivot_table(index="seed", columns="controller", values="bl_delay_s")
        is_norm = cond.startswith("normal_")
        if is_norm:
            piv["residual_ppo_3seed"] = piv[ppo_names].mean(axis=1)
            ai_col = "residual_ppo_3seed"
        else:
            ai_col = best_ppo
        ft_c = float(piv["current_style_ft"].mean())
        fr_c = float(piv["ft_retuned_ref"].mean())
        da_c = float(piv["default_actuated"].mean())
        bb_c = float(piv["bb_opt_widened"].mean())
        ai_m = float(piv[ai_col].mean())

        bb_vs_ft = paired_bootstrap_ci(piv["bb_opt_widened"].values, piv["current_style_ft"].values)
        bb_vs_da = paired_bootstrap_ci(piv["bb_opt_widened"].values, piv["default_actuated"].values)
        ai_vs_ft = paired_bootstrap_ci(piv[ai_col].values, piv["current_style_ft"].values)
        ai_vs_bb = paired_bootstrap_ci(piv[ai_col].values, piv["bb_opt_widened"].values)
        ft_col = int(sub[sub["controller"] == "current_style_ft"]["collapsed"].sum())
        bb_col = int(sub[sub["controller"] == "bb_opt_widened"]["collapsed"].sum())
        bb_bad = int(sub[sub["controller"] == "bb_opt_widened"][["teleports", "collisions", "safety_violations"]].sum().sum())
        ai_bad = int(sub[sub["controller"].isin(ppo_names if is_norm else [best_ppo])][["teleports", "collisions", "safety_violations"]].sum().sum())
        ai_col_n = int(sub[sub["controller"].isin(ppo_names if is_norm else [best_ppo])]["collapsed"].sum())
        wb_bb = bool(bb_vs_ft["ci95_hi_s"] < 0.0 and bb_vs_ft["pct_change"] <= -10.0 and bb_bad == 0 and bb_col <= ft_col)
        wb_ai = bool(ai_vs_ft["ci95_hi_s"] < 0.0 and ai_vs_ft["pct_change"] <= -10.0 and ai_bad == 0 and ai_col_n <= ft_col)
        table_rows.append({
            "cond": cond, "n": int(len(piv)),
            "ft_s": round(ft_c, 2), "ft_retuned_s": round(fr_c, 2), "def_act_s": round(da_c, 2),
            "bb_opt_s": round(bb_c, 2), "ppo_s": round(ai_m, 2),
            "bb_vs_ft_pct": bb_vs_ft["pct_change"], "bb_vs_ft_ci": f"[{bb_vs_ft['ci95_lo_s']:+.2f},{bb_vs_ft['ci95_hi_s']:+.2f}]", "bb_wins_ft": f"{bb_vs_ft['wins_a']}/{bb_vs_ft['n']}",
            "bb_vs_da_pct": bb_vs_da["pct_change"],
            "ppo_vs_ft_pct": ai_vs_ft["pct_change"], "ppo_vs_bb_pct": ai_vs_bb["pct_change"], "ppo_wins_bb": f"{ai_vs_bb['wins_a']}/{ai_vs_bb['n']}",
            "ft_col": ft_col, "bb_col": bb_col, "bb_bad": bb_bad, "ppo_bad": ai_bad,
            "way_better_bb": wb_bb, "way_better_ppo": wb_ai,
        })
    tdf = pd.DataFrame(table_rows)
    tdf.to_csv(OUT_DIR / "gate_c2_unified_table.csv", index=False)

    # Normal 3-scenario summary across all 3 PPO seeds individually
    nsub = df[df["cond"].str.startswith("normal_")]
    nsm = nsub.groupby("controller").agg(
        bl_delay_s=("bl_delay_s", "mean"), avg_wait_s=("avg_waiting_time_s", "mean"),
        max_wait_s=("max_waiting_time_s", "mean"), tel=("teleports", "sum"),
        col=("collisions", "sum"), viol=("safety_violations", "sum"), collapsed=("collapsed", "sum"),
        fairness_ov=("fairness_overrides", "sum"),
    ).reset_index()
    nsm.to_csv(OUT_DIR / "partC_normal_overall.csv", index=False)
    (OUT_DIR / "partC_meta.json").write_text(json.dumps({
        "claim_label": "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data.",
        "best_ppo_val": best_ppo, "runtime_min": round((time.time() - t0) / 60.0, 2),
        "test_15": list(TEST_15), "surprise_10": list(SURPRISE_10),
        "run_24h": r24,
    }, indent=2), encoding="utf-8")

    print("\n=== GATE C2 UNIFIED TABLE (ALL SCENARIOS, bl_delay_s) ===")
    print(tdf.to_string(index=False))
    print("\n=== PART C NORMAL OVERALL (45 runs/ctrl) ===")
    print(nsm.round(3).to_string(index=False))
    print("\n=== 24-HOUR RUN ===")
    for rr in r24:
        print(" ", rr)


if __name__ == "__main__":
    main()
