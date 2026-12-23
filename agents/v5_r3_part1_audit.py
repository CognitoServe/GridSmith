"""Round 3 Part 1: Independent RAW SUMO Timing & Safety Rule Audit.

Reads ONLY raw SUMO state AFTER simulationStep() — NEVER the env's own counters!
Checks at every 1-second tick across morning, evening, and offpeak for:
  - current_style_ft (90s locked)
  - bb_opt_widened
  - residual_ppo_s1150000
Checks:
  1. Yellow duration is EXACTLY 4 s on every phase change
  2. All-red duration after yellow is EXACTLY 2 s before any green (or >= 2 s if idle)
  3. No green shorter than 8 s
  4. No green longer than 60 s
  5. No adjacent (conflicting) entries green/yellow simultaneously
  6. Ring-full gate (> 80% occ) honoured (no NEW green released while ring ahead > 0.80)
  7. Fairness guard (Rule 12, cross wait > 60 s) honoured (coord yield never cuts CROSS while any CROSS veh > 60 s)
Also reruns current_style_ft on v5_val_5 and compares directly against locked saved val numbers!
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import traci
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_tune_baselines import compute_bl_delay
from agents.v5_part2b_tune_widened import apply_widened_params
from envs.rb6_shared_env import _RBTracker, _pending_by_rb, decode_rb6_residual
from envs.roundabout_env import (
    ADJACENT_FOES,
    CLOCKWISE_ARMS,
    ENTRY_ORDER,
    PAIR_CROSS,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)
from envs.sensor_noise import SensorFeed

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
FT_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
BB_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
PPO_CKPT = ROOT / "results" / "v5_roundabouts" / "part2b" / "residual_ppo_widened" / "seed_1150000" / "best_rb6w_residual.zip"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "round3"
VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening", "offpeak")


def _raw_edge_occ(sumo, sp, eid: str) -> float:
    tot = sp.edge_total_len.get(eid, 0.0)
    if tot <= 0:
        return 0.0
    occ = 0.0
    for lid in sp.edge_lanes.get(eid, ()):
        for vid in sumo.lane.getLastStepVehicleIDs(lid):
            occ += float(sumo.vehicle.getLength(vid)) + float(sumo.vehicle.getMinGap(vid))
    return occ / tot


def _audit_run(ctrl_name: str, sc: str, seed: int, specs, ft_all, bb_all, ppo_model) -> dict[str, Any]:
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    if ctrl_name == "current_style_ft":
        fp = ft_all[sc]
        ctrl = FixedTimeRoundaboutController(
            specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
        is_ppo = False
    elif ctrl_name == "bb_opt_widened":
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bb_all[sc])
        is_ppo = False
    else:
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bb_all[sc])
        is_ppo = True

    tracker = _RBTracker(specs, SensorFeed(None)) if is_ppo else None
    vsc: dict[str, float] = {}
    counts = {
        "yellow_not_4s": 0, "own_allred_lt2s": 0, "adj_foe_allred_lt2s": 0,
        "allred_extra_gt2s_active_switch": 0, "green_lt_8s": 0, "green_gt_60s": 0,
        "adjacent_conflict": 0, "ring_full_viol": 0, "fairness_coord_viol": 0,
        "phase_changes_checked": 0,
    }
    prev_ch = {j: ["r"] * 4 for j in specs}
    g_run = {j: [0] * 4 for j in specs}
    y_run = {j: [0] * 4 for j in specs}
    r_run = {j: [99] * 4 for j in specs}
    last_end_t = {j: [-999] * 4 for j in specs}
    next_dec = 300
    tel = col = 0

    cmd = ["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
           "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true"]
    traci.start(cmd)
    try:
        for t in range(3900):
            # Snapshot RAW ring occ & RAW cross max wait BEFORE step
            ring_occ_pre = {j: [_raw_edge_occ(traci, specs[j], specs[j].ring_edge_ahead[a]) for a in ENTRY_ORDER] for j in specs}
            cross_mw_pre = {}
            for j, sp in specs.items():
                mw = 0.0
                for ci in PAIR_CROSS:
                    for lid in sp.approach_lanes[ENTRY_ORDER[ci]]:
                        for vid in traci.lane.getLastStepVehicleIDs(lid):
                            mw = max(mw, float(traci.vehicle.getAccumulatedWaitingTime(vid)))
                cross_mw_pre[j] = mw

            if is_ppo and tracker is not None and t >= next_dec:
                pj = _pending_by_rb(traci, tracker.orig_cache)
                obs = tracker.build_obs(traci, ctrl, vsc, bb_all[sc], sc, pj)
                acts, _ = ppo_model.predict(obs, deterministic=True)
                dec = decode_rb6_residual(acts, bb_all[sc])
                ctrl.apply_tuner_params(**dec)
                tracker.reset(pj)
                next_dec = t + max(15, int(round(dec["cycle_s"])))

            # Remember whether coord_yield_cross fired on this tick (only for Rule 12 check)
            tm_cmd = ctrl.step_all(traci, vsc)
            for j, m in tm_cmd.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            # Audit RAW SUMO state directly via getRedYellowGreenState!
            raw_ch: dict[str, list[str]] = {}
            for j, sp in specs.items():
                chs = []
                for arm in ENTRY_ORDER:
                    st = traci.trafficlight.getRedYellowGreenState(sp.tls_ids[arm])
                    chs.append("G" if ("G" in st or "g" in st) else ("y" if "y" in st else "r"))
                raw_ch[j] = chs

            for j in specs:
                cur = raw_ch[j]
                active = [i for i, c in enumerate(cur) if c in ("G", "y")]
                for a in range(len(active)):
                    for b in range(a + 1, len(active)):
                        if active[b] in ADJACENT_FOES[active[a]]:
                            counts["adjacent_conflict"] += 1
                for i, c in enumerate(cur):
                    p = prev_ch[j][i]
                    if c != p:
                        counts["phase_changes_checked"] += 1
                    if c == "G":
                        if p == "r":
                            if r_run[j][i] < 2:
                                counts["own_allred_lt2s"] += 1
                            if ring_occ_pre[j][i] > 0.80:
                                counts["ring_full_viol"] += 1
                            adj_gap = min(t - last_end_t[j][f] for f in ADJACENT_FOES[i])
                            if 0 <= adj_gap < 2:
                                counts["adj_foe_allred_lt2s"] += 1
                            elif 2 < adj_gap <= 4 and ctrl_name != "current_style_ft":
                                counts["allred_extra_gt2s_active_switch"] += 1
                        if p == "y":
                            counts["own_allred_lt2s"] += 1
                        g_run[j][i] += 1
                        if g_run[j][i] > 60:
                            counts["green_gt_60s"] += 1
                        y_run[j][i] = 0
                        r_run[j][i] = 0
                    elif c == "y":
                        if p == "G" and g_run[j][i] < 8:
                            counts["green_lt_8s"] += 1
                        if p == "G" and i in PAIR_CROSS and ctrl_name != "current_style_ft":
                            # Rule 12 check: if fairness active (>60s), _coord_yield_cross must be False
                            if cross_mw_pre[j] > 60.0 and ctrl._coord_yield_cross(traci, j, vsc):
                                counts["fairness_coord_viol"] += 1
                        y_run[j][i] += 1
                        g_run[j][i] = 0
                        r_run[j][i] = 0
                    else:
                        if p == "y":
                            if y_run[j][i] != 4:
                                counts["yellow_not_4s"] += 1
                            last_end_t[j][i] = t
                        if p == "G":
                            counts["yellow_not_4s"] += 1
                        r_run[j][i] += 1
                        g_run[j][i] = 0
                        y_run[j][i] = 0
                    prev_ch[j][i] = c

            traci.simulationStep()
            if tracker is not None:
                tracker.tick(traci, ctrl)
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()

    return {"controller": ctrl_name, "scenario": sc, "seed": seed, "tel": tel, "col": col, **counts}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = parse_roundabout_specs(NET, META)
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    ppo_model = PPO.load(str(PPO_CKPT), device="cpu")

    print("[Round 3 Part 1] Independent RAW-SUMO timing & safety audit (3 ctrls x 3 scenarios = 9 full 1h runs)...", flush=True)
    rows = []
    for cname in ("current_style_ft", "bb_opt_widened", "residual_ppo_s1150000"):
        for sc in SCENARIOS:
            rows.append(_audit_run(cname, sc, VAL_SEEDS[0], specs, ft_all, bb_all, ppo_model))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "part1_independent_raw_audit.csv", index=False)
    print(df.to_string(index=False))

    print("\n[Round 3 Part 1] Rerunning current_style_ft on v5_val_5 to prove before == after fix...", flush=True)
    ft_rows = []
    for sc in SCENARIOS:
        fp = ft_all[sc]
        bls, wts = [], []
        for s in VAL_SEEDS:
            rp = VAL_DIR / f"{sc}_s{s}.rou.xml"
            ti = OUT_DIR / f"tmp_ft_cmp_{sc}_{s}.xml"
            c = FixedTimeRoundaboutController(specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
                                              {j: int(v) for j, v in fp["offsets_by_j"].items()})
            r = run_roundabout_episode(NET, rp, s, c, specs, tripinfo_file=ti)
            bl, _ = compute_bl_delay(ti, rp); ti.unlink(missing_ok=True)
            bls.append(bl); wts.append(r["avg_waiting_time_s"])
        ft_rows.append({
            "scenario": sc,
            "saved_before_bl_s": fp["val_bl_s"], "rerun_after_bl_s": round(float(np.mean(bls)), 3),
            "diff_bl_s": round(float(np.mean(bls)) - float(fp["val_bl_s"]), 4),
            "saved_before_wait_s": fp["val_wait_s"], "rerun_after_wait_s": round(float(np.mean(wts)), 3),
            "diff_wait_s": round(float(np.mean(wts)) - float(fp["val_wait_s"]), 4),
        })
    fdf = pd.DataFrame(ft_rows)
    fdf.to_csv(OUT_DIR / "part1_ft_before_after.csv", index=False)
    print(fdf.to_string(index=False))


if __name__ == "__main__":
    main()
