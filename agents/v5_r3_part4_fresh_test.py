"""Round 3 Part 3, 4 & 5: Outage Fallback Fix + Fresh Test Suite + Three 24h Runs + Freeze.

Strict seed hygiene (28 brand-new seeds, 0 exact hits via git grep -wE):
  - v5_r3_test_15 : 15 seeds x 3 normal scenarios (morning, evening, offpeak)
  - v5_r3_out_10  : 10 seeds (outage_10m_ft_fallback, outage_10m_old_defact_ref, mm_rand25_morning/evening)
  - v5_r3_24h_3   : 3 seeds (main headline: whole-24h backlog-inclusive delay per vehicle!)

DEMO CONTROLLER (frozen per Part 5): bb_opt_widened ("optimised adaptive control").
Does NOT touch docs/.

CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."
"""

from __future__ import annotations

import argparse
import hashlib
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
from envs.rb6_shared_env import _RBTracker, _pending_by_rb, decode_rb6_residual
from envs.roundabout_env import (
    ENTRY_ORDER,
    PAIR_CROSS,
    PAIR_MAIN,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
    run_roundabout_episode,
)
from envs.sensor_noise import SensorFeed

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "round3"
FT_NEW_PATH = OUT_DIR / "ft_retuned_30_120_plans.json"
FT_OLD_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
BB_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
PPO_DIR = ROOT / "results" / "v5_roundabouts" / "part2b" / "residual_ppo_widened"
DEM_DIR = ROOT / "demand" / "v5_rb6" / "round3"

SCENARIOS = ("morning", "evening", "offpeak")
TRAIN_SEEDS = (1130000, 1140000, 1150000)
TEST_15 = (
    1510113, 1512217, 1514319, 1516429, 1518531,
    1520643, 1522757, 1524863, 1526979, 1529091,
    1531203, 1533317, 1535429, 1537541, 1539657,
)
OUT_10 = (
    1610113, 1612217, 1614319, 1616429, 1618531,
    1620643, 1622757, 1624863, 1626979, 1629091,
)
SEEDS_24H = (1710113, 1720227, 1730341)


def _ft_req(t: int, ft_p: dict[str, Any], j: str, clr: int = 6) -> frozenset[int]:
    gm, gc = int(ft_p["greens_by_j"][j][0]), int(ft_p["greens_by_j"][j][1])
    off = int(ft_p["offsets_by_j"][j])
    cyc = gm + clr + gc + clr
    pos = (t - off) % cyc
    if pos < gm:
        return frozenset(PAIR_MAIN)
    if pos < gm + clr:
        return frozenset()
    if pos < gm + clr + gc:
        return frozenset(PAIR_CROSS)
    return frozenset()


def _run_adaptive_ep(
    specs, rp: Path, seed: int, sc: str, ctrl_name: str, ti: Path,
    bb_all: dict[str, Any], ft_all: dict[str, Any],
    outage_mode: str = "none",  # "none" | "ft_fallback" | "defact_fallback"
    outage_w: tuple[int, int] = (1200, 1800),
    total_s: int = 3900, warmup_s: int = 300,
    is_24h: bool = False,
) -> dict[str, Any]:
    import traci
    ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
    is_ppo = ctrl_name.startswith("residual_ppo_s")
    model = None
    tracker = None
    if is_ppo:
        ts = int(ctrl_name.split("_s")[-1])
        model = PPO.load(str(PPO_DIR / f"seed_{ts}" / "best_rb6w_residual.zip"), device="cpu")
        tracker = _RBTracker(specs, SensorFeed(None))
    if ctrl_name != "default_actuated":
        apply_widened_params(ctrl, bb_all[sc])

    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    ti.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
           "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
           "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"]
    tel = col = pend_s = pend_e = 0
    out_on = False
    next_dec = warmup_s
    sc_cur = sc

    traci.start(cmd)
    try:
        for t in range(total_s):
            if is_24h and t % 3600 == 0:
                hr = t // 3600
                sc_cur = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                if ctrl_name != "default_actuated":
                    apply_widened_params(ctrl, bb_all[sc_cur])

            in_out = (outage_mode != "none") and (outage_w[0] <= t < outage_w[1])
            if in_out and outage_mode == "ft_fallback":
                # Part 3 FIX: clean transition through the SAME RoundaboutKernel to re-tuned FT plan!
                fp = ft_all[sc_cur]
                tm = {j: ctrl.kernels[j].step_second(traci, _ft_req(t, fp, j), vsc) for j in ctrl.j_ids}
                out_on = True
            else:
                if out_on:
                    out_on = False
                    if ctrl_name != "default_actuated":
                        apply_widened_params(ctrl, bb_all[sc_cur])
                    next_dec = t
                if in_out and outage_mode == "defact_fallback":
                    ctrl.apply_plain_defaults()
                elif is_ppo and model is not None and tracker is not None and t >= next_dec:
                    pj = _pending_by_rb(traci, tracker.orig_cache)
                    obs = tracker.build_obs(traci, ctrl, vsc, bb_all[sc_cur], sc_cur, pj)
                    acts, _ = model.predict(obs, deterministic=True)
                    dec = decode_rb6_residual(acts, bb_all[sc_cur])
                    ctrl.apply_tuner_params(**dec)
                    tracker.reset(pj)
                    next_dec = t + max(15, int(round(dec["cycle_s"])))
                tm = ctrl.step_all(traci, vsc)

            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm)
            traci.simulationStep()
            if tracker is not None:
                tracker.tick(traci, ctrl)
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
            if t == warmup_s:
                pend_s = len(traci.simulation.getPendingVehicles())
            if t == total_s - 1:
                pend_e = len(traci.simulation.getPendingVehicles())
    finally:
        traci.close()

    waits, durs = [], []
    mw = 0.0; tot_dem = 0
    for tr in ET.parse(ti).getroot().findall("tripinfo"):
        dep, arr, wt, dur = float(tr.attrib["depart"]), float(tr.attrib["arrival"]), float(tr.attrib["waitingTime"]), float(tr.attrib["duration"])
        if dep >= 0 and arr >= 0 and warmup_s <= arr <= total_s:
            waits.append(wt); durs.append(dur); mw = max(mw, wt)
        elif dep >= 0 and arr < 0:
            mw = max(mw, wt)
        if warmup_s <= max(0.0, dep) <= total_s:
            tot_dem += 1
    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_pct = 100.0 * (len(waits) / meas_h) / max(1.0, tot_dem / meas_h)
    collapsed = bool(tput_pct < 95.0 or (pend_e - pend_s) > 25)
    bl, _ = compute_bl_delay(ti, rp, warmup_s=float(warmup_s), total_s=float(total_s))
    return {
        "seed": int(seed), "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(mw), 4), "bl_delay_s": round(float(bl), 4),
        "throughput_per_hour": round(len(waits) / meas_h, 2),
        "veh_completed": int(len(waits)),
        "pending_end": int(pend_e), "safety_violations": int(len(aud.violations)),
        "teleports": int(tel), "collisions": int(col), "collapsed": collapsed,
    }


def _wk(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    specs = parse_roundabout_specs(NET, META)
    ft_all = json.loads(FT_NEW_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    cond, ctrl_name, sc, seed = task["cond"], task["ctrl"], task["sc"], int(task["seed"])
    rp = Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"{os.getpid()}_{cond}_{ctrl_name}_{seed}.xml"
    om = task.get("outage_mode", "none")

    if ctrl_name in ("ft_retuned_30_120", "ft_best_val"):
        if ctrl_name == "ft_best_val" and sc in ("morning", "evening"):
            fp = json.loads(FT_OLD_PATH.read_text(encoding="utf-8"))[sc]
        else:
            fp = ft_all[sc]
        c_ft = FixedTimeRoundaboutController(
            specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
        r = run_roundabout_episode(NET, rp, seed, c_ft, specs, tripinfo_file=ti)
        bl, _ = compute_bl_delay(ti, rp)
        r["bl_delay_s"] = round(float(bl), 4)
    else:
        r = _run_adaptive_ep(specs, rp, seed, sc, ctrl_name, ti, bb_all, ft_all, outage_mode=om)
    ti.unlink(missing_ok=True)
    r.update({"cond": cond, "controller": ctrl_name, "scenario": sc})
    return r


def _run_24h_wk(args: tuple[str, int]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ctrl_name, seed = args
    specs = parse_roundabout_specs(NET, META)
    ft_all = json.loads(FT_NEW_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    rp = DEM_DIR / f"r3_24h_s{seed}.rou.xml"
    ti = OUT_DIR / "tmp_xml" / f"24h_{ctrl_name}_s{seed}.xml"
    if ctrl_name in ("ft_retuned_30_120", "ft_best_val"):
        import traci
        ft_old_all = json.loads(FT_OLD_PATH.read_text(encoding="utf-8"))
        def _pick_fp(sc_n: str):
            return ft_old_all[sc_n] if (ctrl_name == "ft_best_val" and sc_n in ("morning", "evening")) else ft_all[sc_n]
        fp = _pick_fp("morning")
        ctrl = FixedTimeRoundaboutController(
            specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
        aud = RoundaboutSafetyAuditor(specs); vsc: dict[str, float] = {}; tel = col = 0
        traci.start(["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
                     "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
                     "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"])
        try:
            for t in range(24 * 3600):
                if t % 3600 == 0:
                    hr = t // 3600
                    sc_n = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                    fp = _pick_fp(sc_n)
                    ctrl.greens = {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}
                    ctrl.offsets = {j: int(v) for j, v in fp["offsets_by_j"].items()}
                tm = ctrl.step_all(traci, vsc)
                for j, m in tm.items():
                    for tl, s in m.items(): traci.trafficlight.setRedYellowGreenState(tl, s)
                aud.check_tick(t, tm); traci.simulationStep()
                tel += int(traci.simulation.getStartingTeleportNumber())
                col += int(traci.simulation.getCollidingVehiclesNumber())
        finally:
            traci.close()
        ws = [float(tr.attrib["waitingTime"]) for tr in ET.parse(ti).getroot().findall("tripinfo") if float(tr.attrib["depart"]) >= 0 and float(tr.attrib["arrival"]) >= 0]
        bl, _ = compute_bl_delay(ti, rp, warmup_s=0.0, total_s=float(24 * 3600))
        res = {"controller": ctrl_name, "seed": seed, "veh_completed": len(ws),
               "avg_wait_s": round(float(np.mean(ws)) if ws else 0.0, 3),
               "bl_delay_s": round(float(bl), 3),
               "teleports": int(tel), "collisions": int(col), "safety_violations": int(len(aud.violations))}
    else:
        r = _run_adaptive_ep(specs, rp, seed, "offpeak", ctrl_name, ti, bb_all, ft_all,
                             total_s=24 * 3600, warmup_s=0, is_24h=True)
        res = {"controller": ctrl_name, "seed": seed, "veh_completed": int(r["veh_completed"]),
               "avg_wait_s": round(float(r["avg_waiting_time_s"]), 3),
               "bl_delay_s": round(float(r["bl_delay_s"]), 3),
               "teleports": int(r["teleports"]), "collisions": int(r["collisions"]),
               "safety_violations": int(r["safety_violations"])}
    ti.unlink(missing_ok=True)
    return res


def _ensure_24h_route(seed: int) -> None:
    rp = DEM_DIR / f"r3_24h_s{seed}.rou.xml"
    if rp.exists():
        return
    rng = np.random.default_rng(seed)
    root = ET.Element("routes")
    for vt_id, _, attrs in VTYPES:
        ET.SubElement(root, "vType", {"id": vt_id, **attrs})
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
        ve = ET.SubElement(root, "vehicle", {"id": f"r3_{idx}", "type": vt, "depart": f"{t:.2f}", "departLane": "best", "departSpeed": "max"})
        ET.SubElement(ve, "route", {"edges": rt})
    ET.ElementTree(root).write(rp, encoding="utf-8", xml_declaration=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))

    ppo_names = [f"residual_ppo_s{ts}" for ts in TRAIN_SEEDS]
    all_ctrls = ["ft_retuned_30_120", "ft_best_val", "bb_opt_widened"] + ppo_names + ["default_actuated"]
    tasks: list[dict[str, Any]] = []

    # 1. Normal 15 seeds x 3 scenarios
    for sc in SCENARIOS:
        sd = cfg["demand"]["scenarios"][sc]
        cond = f"normal_{sc}"
        for s in TEST_15:
            rp = DEM_DIR / f"{cond}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"])
            for c in all_ctrls:
                tasks.append({"cond": cond, "ctrl": c, "sc": sc, "seed": s, "route": str(rp), "outage_mode": "none"})

    # 2. Outage (10 seeds: FT fallback FIXED vs old def_act reference!) + Random +-25% (10 seeds x M/E)
    for s in OUT_10:
        sd_m = cfg["demand"]["scenarios"]["morning"]
        rp_m = DEM_DIR / f"out_m_s{s}.rou.xml"
        if not rp_m.exists():
            generate_rb6_route(rp_m, s, sd_m["arterial_nw_vph"], sd_m["arterial_se_vph"], sd_m["cross_arm_vph"])
        tasks.append({"cond": "outage_10m_ft_fallback", "ctrl": "ft_retuned_30_120", "sc": "morning", "seed": s, "route": str(rp_m), "outage_mode": "none"})
        tasks.append({"cond": "outage_10m_old_defact_ref", "ctrl": "ft_retuned_30_120", "sc": "morning", "seed": s, "route": str(rp_m), "outage_mode": "none"})
        for c in (["bb_opt_widened"] + ppo_names):
            tasks.append({"cond": "outage_10m_ft_fallback", "ctrl": c, "sc": "morning", "seed": s, "route": str(rp_m), "outage_mode": "ft_fallback"})
        tasks.append({"cond": "outage_10m_old_defact_ref", "ctrl": "bb_opt_widened", "sc": "morning", "seed": s, "route": str(rp_m), "outage_mode": "defact_fallback"})

        rng = np.random.default_rng(s + 808)
        for base_sc in ("morning", "evening"):
            sd = cfg["demand"]["scenarios"][base_sc]
            mults = {st[0]: round(float(rng.uniform(0.75, 1.25)), 3) for st in ENTRY_STUBS}
            cond = f"mm_rand25_{base_sc}"
            rp = DEM_DIR / f"{cond}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"], per_stub_mult=mults)
            for c in all_ctrls:
                tasks.append({"cond": cond, "ctrl": c, "sc": base_sc, "seed": s, "route": str(rp), "outage_mode": "none"})

    print(f"[R3 Part 4] Running {len(tasks)} episodes on {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_wk, t) for t in tasks]), 1):
            rows.append(fut.result())
            if i % 90 == 0 or i == len(tasks):
                print(f"  ep progress: {i}/{len(tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "part4_all_runs.csv", index=False)

    # 3. Three 24-hour runs on 3 DIFFERENT seeds (all 6 controllers = 18 24h runs in parallel on 10 workers!)
    for s in SEEDS_24H:
        _ensure_24h_route(s)
    h24_tasks = [(c, s) for s in SEEDS_24H for c in all_ctrls]
    print(f"\n[R3 Part 4] Running {len(h24_tasks)} full 24-hour simulations (3 seeds x 6 ctrls)...", flush=True)
    h24_rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(h24_tasks))) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_run_24h_wk, t) for t in h24_tasks]), 1):
            h24_rows.append(fut.result())
            if i % 6 == 0 or i == len(h24_tasks):
                print(f"  24h progress: {i}/{len(h24_tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)
    h24df = pd.DataFrame(h24_rows)
    h24df.to_csv(OUT_DIR / "part4_24h_runs.csv", index=False)

    # Unified Gate C3 summary table
    trows = []
    for cond in list(dict.fromkeys([t["cond"] for t in tasks])):
        sub = df[df["cond"] == cond]
        piv = sub.pivot_table(index="seed", columns="controller", values="bl_delay_s")
        has_ppo = all(p in piv.columns for p in ppo_names)
        if has_ppo:
            piv["ppo3"] = piv[ppo_names].mean(axis=1)
        has_da = "default_actuated" in piv.columns
        bb_ft = paired_bootstrap_ci(piv["bb_opt_widened"].values, piv["ft_retuned_30_120"].values)
        ft_col = int(sub[sub["controller"] == "ft_retuned_30_120"]["collapsed"].sum())
        bb_col = int(sub[sub["controller"] == "bb_opt_widened"]["collapsed"].sum())
        bb_bad = int(sub[sub["controller"] == "bb_opt_widened"][["teleports", "collisions", "safety_violations"]].sum().sum())
        wb_bb = bool(bb_ft["ci95_hi_s"] < 0.0 and bb_ft["pct_change"] <= -10.0 and bb_bad == 0 and bb_col <= ft_col)
        row = {
            "cond": cond, "n": int(len(piv)),
            "ft_s": round(float(piv["ft_retuned_30_120"].mean()), 2),
            "bb_opt_s": round(float(piv["bb_opt_widened"].mean()), 2),
            "ppo3_s": round(float(piv["ppo3"].mean()), 2) if has_ppo else None,
            "def_act_s": round(float(piv["default_actuated"].mean()), 2) if has_da else None,
            "bb_vs_ft_pct": bb_ft["pct_change"], "bb_vs_ft_ci": f"[{bb_ft['ci95_lo_s']:+.2f},{bb_ft['ci95_hi_s']:+.2f}]",
            "bb_wins_ft": f"{bb_ft['wins_a']}/{bb_ft['n']}",
            "ppo_vs_bb_pct": paired_bootstrap_ci(piv["ppo3"].values, piv["bb_opt_widened"].values)["pct_change"] if has_ppo else None,
            "ft_col": ft_col, "bb_col": bb_col, "bb_bad": bb_bad,
            "ppo_bad": int(sub[sub["controller"].isin(ppo_names)][["teleports", "collisions", "safety_violations"]].sum().sum()) if has_ppo else None,
            "way_better_bb": wb_bb,
        }
        trows.append(row)
    tdf = pd.DataFrame(trows)
    tdf.to_csv(OUT_DIR / "gate_c3_unified_table.csv", index=False)

    # Headline 24h paired stats
    p24 = h24df.pivot_table(index="seed", columns="controller", values="bl_delay_s")
    p24["ppo3"] = p24[ppo_names].mean(axis=1)
    h24_stats = {
        "bb_vs_ft": paired_bootstrap_ci(p24["bb_opt_widened"].values, p24["ft_retuned_30_120"].values),
        "ppo3_vs_ft": paired_bootstrap_ci(p24["ppo3"].values, p24["ft_retuned_30_120"].values),
        "ppo3_vs_bb": paired_bootstrap_ci(p24["ppo3"].values, p24["bb_opt_widened"].values),
        "bb_vs_defact": paired_bootstrap_ci(p24["bb_opt_widened"].values, p24["default_actuated"].values),
        "means": {k: round(float(p24[k].mean()), 3) for k in p24.columns},
        "sds": {k: round(float(p24[k].std(ddof=1)), 3) for k in p24.columns},
    }
    (OUT_DIR / "part4_24h_headline_stats.json").write_text(json.dumps(h24_stats, indent=2), encoding="utf-8")

    # Part 5: Freeze SHA-256 checksums for bb_opt_widened ("optimised adaptive control")
    frozen = [BB_PATH, FT_NEW_PATH, ROOT / "config" / "chandigarh_rb6.toml", ROOT / "envs" / "roundabout_env.py"]
    lines = [f"{_sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in frozen]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== GATE C3 UNIFIED TABLE (ALL SCENARIOS, bl_delay_s) ===")
    print(tdf.to_string(index=False))
    print("\n=== HEADLINE 24-HOUR RUN (3 SEEDS, bl_delay_s) ===")
    print(h24df.round(3).to_string(index=False))
    print("\n24h paired stats:", json.dumps(h24_stats, indent=2))
    print(f"\n[R3 DONE] Runtime = {(time.time()-t0)/60.0:.1f} min. SHA256SUMS.txt frozen.")


if __name__ == "__main__":
    main()
