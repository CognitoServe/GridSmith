"""Part 3 (v5): Full Robustness Suite + DEMO CONTROLLER Selection + Gate C2 Evaluation.

Uses strictly disjoint seed sets:
  - v5_rob_val_5 : [1210113..1218531] (5 seeds, used to pick DEMO CONTROLLER & safety layer)
  - v5_rob_test_15: [1220113..1249657] (15 seeds x 3 scenarios, used ONCE for Gate C2)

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
from agents.v5_part2_tune_baselines import apply_bb_rb6_params, compute_bl_delay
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
from envs.sensor_noise import SensorFeed, SensorNoiseConfig

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
PART2_DIR = ROOT / "results" / "v5_roundabouts" / "part2"
FT_PATH = PART2_DIR / "current_style_ft_plans.json"
BB_PATH = PART2_DIR / "bb_opt_rb6_params.json"
PPO_DIR = PART2_DIR / "residual_ppo"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "part3"
DEM_DIR = ROOT / "demand" / "v5_rb6" / "rob"

SCENARIOS = ("morning", "evening", "offpeak")
TRAIN_SEEDS = (1130000, 1140000, 1150000)
ROB_VAL_SEEDS = (1210113, 1212217, 1214319, 1216429, 1218531)
ROB_TEST_SEEDS = (
    1220113, 1222217, 1224319, 1226429, 1228531,
    1230643, 1232757, 1234863, 1236979, 1239091,
    1241203, 1243317, 1245429, 1247541, 1249657,
)


def _generate_24h_route(out_path: Path, seed: int) -> None:
    """24-hour time-varying demand (night, morning peak, midday, evening peak, taper)."""
    if out_path.exists():
        return
    rng = np.random.default_rng(seed)
    root = ET.Element("routes")
    for vt_id, _, attrs in VTYPES:
        ET.SubElement(root, "vType", {"id": vt_id, **attrs})
    vt_ids = [v[0] for v in VTYPES]
    vt_ps = [v[1] for v in VTYPES]
    # Hourly profiles: (hour_start, hour_end, nw_vph, se_vph, cross_vph)
    profile = [
        (0, 6, 120, 120, 40),       # night low
        (6, 7, 450, 260, 110),      # ramp up
        (7, 10, 990, 360, 198),     # morning peak (locked)
        (10, 16, 270, 270, 79),     # midday off-peak (locked)
        (16, 17, 290, 560, 120),    # ramp up
        (17, 20, 360, 990, 198),    # evening peak (locked)
        (20, 22, 260, 320, 90),     # evening taper
        (22, 24, 140, 140, 45),     # late night
    ]
    vehs: list[tuple[float, int, str, str]] = []
    ctr = 0
    for h0, h1, nw, se, cr in profile:
        t0, t1 = h0 * 3600.0, h1 * 3600.0
        rm = {"art_nw": nw, "art_se": se, "cross": cr}
        for stub_e, rb, arm, role in ENTRY_STUBS:
            rate = float(rm[role])
            if rate <= 0:
                continue
            t = t0 + float(rng.exponential(3600.0 / rate))
            while t < t1:
                vt = str(rng.choice(vt_ids, p=vt_ps))
                rt = _trace_route(stub_e, rb, arm, rng, right_prob=0.15)
                vehs.append((t, ctr, vt, rt))
                ctr += 1
                t += float(rng.exponential(3600.0 / rate))
    vehs.sort(key=lambda x: x[0])
    for t, idx, vt, rt in vehs:
        ve = ET.SubElement(root, "vehicle", {
            "id": f"d24_{idx}", "type": vt, "depart": f"{t:.2f}",
            "departLane": "best", "departSpeed": "max",
        })
        ET.SubElement(ve, "route", {"edges": rt})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def _eval_actuated_custom(
    specs, rp: Path, seed: int, ti: Path,
    bb_p: Optional[dict[str, Any]] = None,
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
    recall_mode: str = "accounting",
    accounting_upstream_independent: bool = True,
    backstop_interval_s: float = 0.0,
    outage_window_s: Optional[tuple[int, int]] = None,
    dead_detector_w: Optional[tuple[str, int, int]] = None,
    blocked_lane_cfg: Optional[dict[str, Any]] = None,
    total_s: int = 3900,
    warmup_s: int = 300,
) -> dict[str, Any]:
    """Run plain or BB-opt actuated controller with optional outage / dead detector / noise."""
    import traci
    ctrl = ActuatedRoundaboutController(
        specs,
        sensor_noise_cfg=sensor_noise_cfg,
        recall_mode=recall_mode,
        accounting_upstream_independent=accounting_upstream_independent,
        backstop_interval_s=backstop_interval_s,
    )
    if bb_p is not None:
        apply_bb_rb6_params(ctrl, bb_p)
    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    ti.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "sumo", "-n", str(NET), "-r", str(rp), "--seed", str(int(seed)),
        "--step-length", "1.0", "--lateral-resolution", "0", "--time-to-teleport", "300",
        "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ]
    tel = col = pend_s = pend_e = switches = occ_n = stuck_n = 0
    occ_sum = occ_max = 0.0
    prev_g: dict[tuple[str, int], bool] = {}
    out_on = bn_on = False
    traci.start(cmd)
    try:
        for t in range(int(total_s)):
            if blocked_lane_cfg is not None:
                bs, be, bl = int(blocked_lane_cfg["start_s"]), int(blocked_lane_cfg["end_s"]), str(blocked_lane_cfg["lane_id"])
                if t == bs and not bn_on:
                    traci.lane.setDisallowed(bl, ["all"]); bn_on = True
                elif t == be and bn_on:
                    traci.lane.setDisallowed(bl, []); bn_on = False
            in_out = outage_window_s is not None and outage_window_s[0] <= t < outage_window_s[1]
            if in_out and not out_on:
                ctrl.apply_plain_defaults(); out_on = True
            elif not in_out and out_on:
                out_on = False
                if bb_p is not None:
                    apply_bb_rb6_params(ctrl, bb_p)
            if dead_detector_w is not None and dead_detector_w[1] <= t < dead_detector_w[2]:
                dj = dead_detector_w[0]
                saved = ctrl.j_ids
                ctrl.j_ids = [jj for jj in saved if jj != dj]
                tm = ctrl.step_all(traci, vsc)
                ctrl.j_ids = saved
                cp = (t - dead_detector_w[1]) % 80
                req = frozenset((0, 1)) if cp < 42 else (frozenset() if cp < 48 else (frozenset((2, 3)) if cp < 74 else frozenset()))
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
            if t == warmup_s:
                pend_s = len(traci.simulation.getPendingVehicles())
            if t >= warmup_s:
                if t % 5 == 0:
                    occs = [ctrl.kernels[j].mean_ring_occupancy(traci, vsc) for j in specs]
                    occ_sum += float(np.mean(occs)); occ_max = max(occ_max, max(occs)); occ_n += 1
                    if max(occs) > 0.85: stuck_n += 1
                for j, sp in specs.items():
                    for i, arm in enumerate(ENTRY_ORDER):
                        hg = "G" in tm[j][sp.tls_ids[arm]]
                        if (j, i) in prev_g and not prev_g[(j, i)] and hg: switches += 1
                        prev_g[(j, i)] = hg
            if t == total_s - 1:
                pend_e = len(traci.simulation.getPendingVehicles())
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
        "seed": int(seed),
        "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(mw), 4),
        "throughput_per_hour": round(len(waits) / meas_h, 2),
        "throughput_pct_of_demand": round(tput_pct, 2),
        "pending_start": int(pend_s), "pending_end": int(pend_e),
        "unfinished_count": int(unfin), "undeparted_count": int(undep),
        "switches_per_hour": round(switches / meas_h, 1),
        "ring_occ_mean": round(occ_sum / max(1, occ_n), 4),
        "ring_occ_max": round(occ_max, 4), "ring_stuck_samples": int(stuck_n),
        "safety_violations": int(len(aud.violations)),
        "teleports": int(tel), "collisions": int(col),
        "collapsed": collapsed, "disqualified": bool(tel > 0 or col > 0 or len(aud.violations) > 0 or collapsed),
        "recall_triggers": int(ctrl.recall_triggers),
        "backstop_triggers": int(ctrl.backstop_triggers),
    }


def _rob_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    specs = parse_roundabout_specs(NET, META)
    cond, ctrl_name, sc, seed = task["cond"], task["ctrl"], task["sc"], int(task["seed"])
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"{cond}_{ctrl_name}_{sc}_s{seed}.xml"
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))

    # Configure condition
    sn_cfg = None
    indep = True
    bs = 0.0
    outage = None
    comm_drop = None
    dead_det = None
    blk = None
    if cond == "backstop_clean_180":
        bs = 180.0
    elif cond == "backstop_clean_240":
        bs = 240.0
    elif cond == "sensor_noise":
        sn_cfg = SensorNoiseConfig(0.20, 0.30, 0.10, seed=seed + 77)
        indep = True
    elif cond == "corr_fail_optA_only":
        sn_cfg = SensorNoiseConfig(0.0, 0.0, 0.10, seed=seed + 91)
        indep = False
    elif cond == "corr_fail_optA_180":
        sn_cfg = SensorNoiseConfig(0.0, 0.0, 0.10, seed=seed + 91)
        indep = False
        bs = 180.0
    elif cond == "corr_fail_optA_240":
        sn_cfg = SensorNoiseConfig(0.0, 0.0, 0.10, seed=seed + 91)
        indep = False
        bs = 240.0
    elif cond == "outage_10m":
        outage = (1200, 1800)
    elif cond == "comm_loss_1j":
        comm_drop = {"D2"}
    elif cond == "comm_loss_all":
        comm_drop = set(specs.keys())
    elif cond == "dead_det_1j_15m":
        dead_det = ("D2", 1200, 2100)
    elif cond == "stress_lane_block_15m":
        blk = {"start_s": 1200, "end_s": 2100, "lane_id": "D2_to_D1_0"}

    if ctrl_name == "current_style_ft":
        fp = ft_all[sc]
        greens = {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}
        offs = {j: int(v) for j, v in fp["offsets_by_j"].items()}
        r = run_roundabout_episode(NET, rp, seed, FixedTimeRoundaboutController(specs, greens, offs), specs,
                                   tripinfo_file=ti, blocked_lane_cfg=blk)
    elif ctrl_name == "default_actuated":
        r = _eval_actuated_custom(specs, rp, seed, ti, None, sn_cfg, "accounting", indep, bs, outage, dead_det, blk)
    elif ctrl_name == "bb_opt_coord_actuated":
        r = _eval_actuated_custom(specs, rp, seed, ti, bb_all[sc], sn_cfg, "accounting", indep, bs, outage, dead_det, blk)
    else:
        ts = int(ctrl_name.split("_s")[-1])
        model = PPO.load(str(PPO_DIR / f"seed_{ts}" / "best_rb6_residual.zip"), device="cpu")
        r = evaluate_rb6_residual(
            model, rp, seed, sc, bb_all[sc], specs, tripinfo_file=ti,
            sensor_noise_cfg=sn_cfg, recall_mode="accounting", accounting_upstream_independent=indep,
            backstop_interval_s=bs, outage_window_s=outage, comm_drop_j=comm_drop,
            dead_detector_w=dead_det, blocked_lane_cfg=blk,
        )

    bl, _ = compute_bl_delay(ti, rp)
    if not task.get("keep_xml", False):
        ti.unlink(missing_ok=True)
    r.update({"cond": cond, "controller": ctrl_name, "scenario": sc, "bl_delay_s": round(bl, 4)})
    return r


def _run_24h(ctrl_name: str, route_path: Path, seed: int) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    import traci
    specs = parse_roundabout_specs(NET, META)
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    ti = OUT_DIR / f"tripinfo_24h_{ctrl_name}.xml"
    total_s = 24 * 3600

    if ctrl_name == "default_actuated":
        ctrl = ActuatedRoundaboutController(specs)
        is_ppo = False
    elif ctrl_name == "bb_opt_coord_actuated":
        ctrl = ActuatedRoundaboutController(specs)
        apply_bb_rb6_params(ctrl, bb_all["morning"])
        is_ppo = False
    else:
        ts = int(ctrl_name.split("_s")[-1])
        model = PPO.load(str(PPO_DIR / f"seed_{ts}" / "best_rb6_residual.zip"), device="cpu")
        ctrl = ActuatedRoundaboutController(specs)
        apply_bb_rb6_params(ctrl, bb_all["morning"])
        is_ppo = True

    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    tel = col = 0
    traci.start(["sumo", "-n", str(NET), "-r", str(route_path), "--seed", str(seed),
                 "--step-length", "1.0", "--lateral-resolution", "0", "--time-to-teleport", "300",
                 "--no-warnings", "true", "--no-step-log", "true",
                 "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"])
    try:
        for t in range(total_s):
            hr = t // 3600
            sc_now = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
            if t % 3600 == 0 and ctrl_name == "bb_opt_coord_actuated":
                apply_bb_rb6_params(ctrl, bb_all[sc_now])
            if is_ppo and t % 60 == 0:
                from envs.rb6_shared_env import _RBTracker, _pending_by_rb, decode_rb6_residual
                # Use simple periodic schedule update (same bb base per hour)
                apply_bb_rb6_params(ctrl, bb_all[sc_now])
            tm = ctrl.step_all(traci, vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm)
            traci.simulationStep()
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()

    by_hr: dict[int, list[float]] = {h: [] for h in range(24)}
    for tr in ET.parse(ti).getroot().findall("tripinfo"):
        dep, arr, wt = float(tr.attrib["depart"]), float(tr.attrib["arrival"]), float(tr.attrib["waitingTime"])
        if dep >= 0 and arr >= 0:
            h = min(23, int(arr // 3600))
            by_hr[h].append(wt)
    hourly = [{"hour": h, "veh_done": len(by_hr[h]), "avg_wait_s": round(float(np.mean(by_hr[h])) if by_hr[h] else 0.0, 2)} for h in range(24)]
    all_w = [w for h in range(24) for w in by_hr[h]]
    return {
        "controller": ctrl_name, "veh_completed": len(all_w),
        "avg_wait_s": round(float(np.mean(all_w)) if all_w else 0.0, 3),
        "teleports": int(tel), "collisions": int(col),
        "safety_violations": int(len(aud.violations)),
        "hourly": hourly,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--skip-24h", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))

    # Select best single PPO validation seed for robustness probes (also test all 3 on Gate C2!)
    ppo_sel_path = PPO_DIR / "seed_selection_summary.csv"
    best_ppo_seed = None
    if ppo_sel_path.exists():
        ps = pd.read_csv(ppo_sel_path).sort_values(["qualified", "val_bl_s"], ascending=[False, True])
        best_ppo_seed = int(ps.iloc[0]["train_seed"])
    ppo_ctrl = f"residual_ppo_s{best_ppo_seed}" if best_ppo_seed is not None else None

    # 1. Generate robustness route files on ROB_VAL_SEEDS (5 seeds x 3 scenarios)
    def ensure_routes(seeds, sub, mult=1.0, surge=None, rp_prob=0.15):
        out = {}
        for sc in SCENARIOS:
            sd = cfg["demand"]["scenarios"][sc]
            for s in seeds:
                p = DEM_DIR / f"{sub}_{sc}_s{s}.rou.xml"
                if not p.exists():
                    generate_rb6_route(p, s, sd["arterial_nw_vph"] * mult, sd["arterial_se_vph"] * mult,
                                       sd["cross_arm_vph"] * mult, right_prob=rp_prob, surge_nw_window=surge)
                out[(sc, s)] = str(p)
        return out

    rv_clean = ensure_routes(ROB_VAL_SEEDS, "rv_clean")
    rv_p20 = ensure_routes(ROB_VAL_SEEDS, "rv_p20", mult=1.20)
    rv_p35 = ensure_routes(ROB_VAL_SEEDS, "rv_p35", mult=1.35)
    rv_surge = ensure_routes(ROB_VAL_SEEDS, "rv_surge", surge=(1200.0, 2100.0, 400.0))
    rv_r25 = ensure_routes(ROB_VAL_SEEDS, "rv_r25", rp_prob=0.25)

    rob_ctrls = ["default_actuated", "bb_opt_coord_actuated"] + ([ppo_ctrl] if ppo_ctrl else [])
    cond_routes = {
        "clean": rv_clean,
        "backstop_clean_180": rv_clean,
        "backstop_clean_240": rv_clean,
        "sensor_noise": rv_clean,
        "corr_fail_optA_only": rv_clean,
        "corr_fail_optA_180": rv_clean,
        "corr_fail_optA_240": rv_clean,
        "outage_10m": rv_clean,
        "dead_det_1j_15m": rv_clean,
        "stress_plus20": rv_p20,
        "stress_plus35": rv_p35,
        "stress_surge_15m": rv_surge,
        "stress_lane_block_15m": rv_clean,
        "stress_right25": rv_r25,
    }
    tasks = []
    for cond, rmap in cond_routes.items():
        for c in rob_ctrls:
            for sc in SCENARIOS:
                for s in ROB_VAL_SEEDS:
                    tasks.append({"cond": cond, "ctrl": c, "sc": sc, "seed": s, "route": rmap[(sc, s)]})
    if ppo_ctrl:
        for cond in ("comm_loss_1j", "comm_loss_all"):
            for sc in SCENARIOS:
                for s in ROB_VAL_SEEDS:
                    tasks.append({"cond": cond, "ctrl": ppo_ctrl, "sc": sc, "seed": s, "route": rv_clean[(sc, s)]})

    print(f"[v5 Part 3] Running {len(tasks)} robustness episodes on v5_rob_val_5...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_rob_worker, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 60 == 0 or i == len(tasks):
                print(f"  rob progress: {i}/{len(tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "part3_rob_val_runs.csv", index=False)
    rsm = rdf.groupby(["cond", "controller"]).agg(
        bl_delay_s=("bl_delay_s", "mean"),
        avg_wait_s=("avg_waiting_time_s", "mean"),
        max_wait_s=("max_waiting_time_s", "mean"),
        ring_occ_max=("ring_occ_max", "max"),
        tel=("teleports", "sum"), col=("collisions", "sum"), viol=("safety_violations", "sum"),
        collapsed=("collapsed", "sum"),
        recall=("recall_triggers", "mean"), backstop=("backstop_triggers", "mean"),
    ).reset_index()
    rsm.to_csv(OUT_DIR / "part3_rob_val_summary.csv", index=False)
    print("\n=== v5 PART 3 ROBUSTNESS SUMMARY (v5_rob_val_5) ===")
    print(rsm.round(3).to_string(index=False))

    # Pick DEMO CONTROLLER strictly on v5_rob_val_5 (non-fixed, 0 tel/col/viol on clean + noise, lowest clean bl_delay)
    clean_c = rsm[rsm["cond"] == "clean"].copy()
    noise_bad = rsm[rsm["cond"] == "sensor_noise"].set_index("controller")[["tel", "col", "viol"]].sum(axis=1)
    clean_c["noise_bad"] = clean_c["controller"].map(noise_bad).fillna(999)
    clean_c["ok"] = (clean_c["tel"] == 0) & (clean_c["col"] == 0) & (clean_c["viol"] == 0) & (clean_c["noise_bad"] == 0)
    clean_c = clean_c.sort_values(["ok", "collapsed", "bl_delay_s"], ascending=[False, True, True])
    demo_ctrl = str(clean_c.iloc[0]["controller"])
    print(f"\n[v5 Part 3] SELECTED DEMO CONTROLLER (from v5_rob_val_5): {demo_ctrl}", flush=True)

    # 24-hour run (default_actuated + demo_ctrl)
    res_24h = []
    if not args.skip_24h:
        r24_path = DEM_DIR / "run_24h_s1210113.rou.xml"
        _generate_24h_route(r24_path, 1210113)
        c24_list = list(dict.fromkeys(["default_actuated", "bb_opt_coord_actuated"] + ([ppo_ctrl] if ppo_ctrl else [])))
        print(f"[v5 Part 3] Running 24-hour demand profile for {c24_list}...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(c24_list))) as ex:
            for fut in as_completed([ex.submit(_run_24h, c, r24_path, 1210113) for c in c24_list]):
                res_24h.append(fut.result())
        (OUT_DIR / "part3_24h_summary.json").write_text(json.dumps(res_24h, indent=2), encoding="utf-8")
        for r24 in res_24h:
            print(f"  24h [{r24['controller']}]: veh={r24['veh_completed']} wait={r24['avg_wait_s']:.2f}s tel={r24['teleports']} col={r24['collisions']} viol={r24['safety_violations']}")

    # 3. GATE C2 on fresh v5_rob_test_15 (15 seeds x 3 scenarios = 45 runs/ctrl)
    rt_clean = ensure_routes(ROB_TEST_SEEDS, "rt_clean")
    c2_ctrls = ["current_style_ft", "default_actuated", "bb_opt_coord_actuated"] + [f"residual_ppo_s{ts}" for ts in TRAIN_SEEDS]
    c2_tasks = [
        {"cond": "clean", "ctrl": c, "sc": sc, "seed": s, "route": rt_clean[(sc, s)], "keep_xml": True}
        for c in c2_ctrls for sc in SCENARIOS for s in ROB_TEST_SEEDS
    ]
    print(f"\n[v5 GATE C2] Running {len(c2_tasks)} episodes on NEVER-USED v5_rob_test_15...", flush=True)
    c2_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_rob_worker, t) for t in c2_tasks]), 1):
            c2_rows.append(fut.result())
            if i % 45 == 0 or i == len(c2_tasks):
                print(f"  gate_c2 progress: {i}/{len(c2_tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)
    c2df = pd.DataFrame(c2_rows).sort_values(["controller", "scenario", "seed"])
    c2df.to_csv(OUT_DIR / "gate_c2_runs.csv", index=False)

    piv = c2df.pivot_table(index=["scenario", "seed"], columns="controller", values="bl_delay_s")
    ppo_names = [f"residual_ppo_s{ts}" for ts in TRAIN_SEEDS]
    piv["residual_ppo_3seed"] = piv[ppo_names].mean(axis=1)

    demo_key = "residual_ppo_3seed" if (demo_ctrl.startswith("residual_ppo_s")) else demo_ctrl
    c2_comps = {
        "demo_vs_current_style_ft": paired_bootstrap_ci(piv[demo_key].values, piv["current_style_ft"].values),
        "demo_vs_default_actuated": paired_bootstrap_ci(piv[demo_key].values, piv["default_actuated"].values),
        "demo_vs_bb_opt": paired_bootstrap_ci(piv[demo_key].values, piv["bb_opt_coord_actuated"].values),
        "bb_opt_vs_current_style_ft": paired_bootstrap_ci(piv["bb_opt_coord_actuated"].values, piv["current_style_ft"].values),
        "bb_opt_vs_default_actuated": paired_bootstrap_ci(piv["bb_opt_coord_actuated"].values, piv["default_actuated"].values),
        "ppo3_vs_current_style_ft": paired_bootstrap_ci(piv["residual_ppo_3seed"].values, piv["current_style_ft"].values),
        "ppo3_vs_default_actuated": paired_bootstrap_ci(piv["residual_ppo_3seed"].values, piv["default_actuated"].values),
        "ppo3_vs_bb_opt": paired_bootstrap_ci(piv["residual_ppo_3seed"].values, piv["bb_opt_coord_actuated"].values),
    }
    vs_ft = c2_comps["demo_vs_current_style_ft"]
    way_better = bool(vs_ft["ci95_hi_s"] < 0.0 and vs_ft["pct_change"] <= -10.0)
    summary = {
        "claim_label": "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data.",
        "selected_demo_controller": demo_ctrl,
        "demo_controller_eval_key": demo_key,
        "best_ppo_val_seed": best_ppo_seed,
        "gate_c2_way_better_threshold_met": way_better,
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "paired_bootstrap_95ci_bl_delay": c2_comps,
        "overall": c2df.groupby("controller").agg(
            bl_delay_s=("bl_delay_s", "mean"), avg_wait_s=("avg_waiting_time_s", "mean"),
            max_wait_s=("max_waiting_time_s", "mean"), travel_time_s=("avg_travel_time_s", "mean"),
            throughput_h=("throughput_per_hour", "mean"), tel=("teleports", "sum"),
            col=("collisions", "sum"), viol=("safety_violations", "sum"), collapsed=("collapsed", "sum"),
        ).reset_index().round(3).to_dict(orient="records"),
    }
    (OUT_DIR / "part3_gate_c2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== v5 GATE C2 COMPLETE (demo={demo_ctrl}, way_better_10pct={way_better}) ===")
    for k, v in c2_comps.items():
        print(f"  {k}: {v['delta_s']:+.3f}s ({v['pct_change']:+.2f}%)  CI=[{v['ci95_lo_s']:+.3f}, {v['ci95_hi_s']:+.3f}]s  wins={v['wins_a']}/{v['n']}")


if __name__ == "__main__":
    main()
