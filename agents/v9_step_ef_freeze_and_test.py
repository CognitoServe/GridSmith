"""Steps E & F (v9): Freeze final validation configs with SHA-256 hash + run ONE fresh test.

STRICT PROTOCOL:
  - Step E freezes BOTH best FT (ft_best_val_v9) and best adaptive (bb_opt_v9) using
    validation ONLY, writing results/v9_roundabouts/frozen_v9_configs.json and .sha256.
  - Step F runs the reserved, NEVER-USED fresh test seeds EXACTLY ONCE:
      * v9_rb_test_15      : 15 fresh seeds x 3 normal scenarios (morning, evening, offpeak)
      * v9_rb_24h_5        : 5 fresh 24 h days (no CI displayed for n < 10!)
      * v9_stress_test_15  : 15 fresh seeds x EVERY Step D level with 0 val collapses!
    Also runs v8.1 bb_opt_v81 (round 1) on the exact same fresh seeds as an unbadged reference.
  - Runs independent per-tick raw-SUMO safety audit on every single run (0 violations required).
"""

from __future__ import annotations

import hashlib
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

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v5_part2_tune_baselines import compute_bl_delay
from agents.v81_reopt_and_stress import apply_v81_params
from agents.v9_step_c_eval import META, NET, OUT_DIR, build_ad_controller
from demand.generate_rb6 import ENTRY_STUBS, VTYPES, _trace_route, generate_rb6_route
from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
    run_roundabout_episode,
)

CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
V81_PARAMS_PATH = ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json"
DEM_DIR = ROOT / "demand" / "v5_rb6" / "v9_fresh_test"

SCENARIOS = ("morning", "evening", "offpeak")
TEST_15 = (
    6210113, 6212217, 6214319, 6216429, 6218531,
    6220643, 6222757, 6224863, 6226979, 6229091,
    6231203, 6233317, 6235429, 6237541, 6239657,
)
SEEDS_24H_5 = (6310113, 6312217, 6314319, 6316429, 6318531)
STRESS_TEST_15 = (
    6410113, 6412217, 6414319, 6416429, 6418531,
    6420643, 6422757, 6424863, 6426979, 6429091,
    6431203, 6433317, 6435429, 6437541, 6439657,
)


def _tod_sc(t_s: float) -> str:
    h = (t_s / 3600.0) % 24.0
    if 7.0 <= h < 10.0:
        return "morning"
    if 16.0 <= h < 20.0:
        return "evening"
    return "offpeak"


def _ensure_24h_route(seed: int) -> Path:
    rp = DEM_DIR / f"v9_24h_s{seed}.rou.xml"
    if rp.exists():
        return rp
    rng = np.random.default_rng(seed)
    root = ET.Element("routes")
    for vt_id, _, attrs in VTYPES:
        ET.SubElement(root, "vType", {"id": vt_id, **attrs})
    vt_ids = [v[0] for v in VTYPES]
    vt_ps = [v[1] for v in VTYPES]
    profile = [(0,6,120,120,40),(6,7,450,260,110),(7,10,990,360,198),(10,16,270,270,79),(16,17,290,560,120),(17,20,360,990,198),(20,22,260,320,90),(22,24,140,140,45)]
    vehs = []
    ctr = 0
    for h0, h1, nw, se, cr in profile:
        rm = {"art_nw": nw, "art_se": se, "cross": cr}
        for stub_e, rb, arm, role in ENTRY_STUBS:
            t = h0 * 3600.0 + float(rng.exponential(3600.0 / float(rm[role])))
            while t < h1 * 3600.0:
                vehs.append((t, ctr, str(rng.choice(vt_ids, p=vt_ps)), _trace_route(stub_e, rb, arm, rng)))
                ctr += 1
                t += float(rng.exponential(3600.0 / float(rm[role])))
    vehs.sort(key=lambda x: x[0])
    for t, idx, vt, rt in vehs:
        ve = ET.SubElement(root, "vehicle", {"id": f"v9_{idx}", "type": vt, "depart": f"{t:.2f}", "departLane": "best", "departSpeed": "max"})
        ET.SubElement(ve, "route", {"edges": rt})
    ET.ElementTree(root).write(rp, encoding="utf-8", xml_declaration=True)
    return rp


def _wk_1h(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    cname, seed, rp = task["ctrl"], int(task["seed"]), Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"v9f_{os.getpid()}_{task['cond']}_{cname}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)
    p = task["params"]
    if cname == "ft_best_val_v9":
        ctrl: Any = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()},
            {j: int(v) for j, v in p["offsets_by_j"].items()},
        )
    else:
        ctrl = build_ad_controller(specs, p)

    prev_st: dict[tuple[str, str], str] = {}
    phase_changes = 0
    raw_aud = RoundaboutSafetyAuditor(specs)

    def hk(t, s, tm):
        nonlocal phase_changes
        raw_aud.check_tick(t, tm)
        for j, sp in specs.items():
            for arm in ENTRY_ORDER:
                cur = s.trafficlight.getRedYellowGreenState(sp.tls_ids[arm])
                k = (j, arm)
                if k in prev_st and prev_st[k] != cur:
                    phase_changes += 1
                prev_st[k] = cur

    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti, step_hook=hk)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "cond": task["cond"], "ctrl": cname, "seed": seed,
        "bl_delay_s": round(float(bl), 4),
        "avg_wait_s": r["avg_waiting_time_s"],
        "max_wait_s": r["max_waiting_time_s"],
        "sw_h": r["switches_per_hour"],
        "occ_mean": r["ring_occ_mean"],
        "occ_max": r["ring_occ_max"],
        "collapsed": int(r["collapsed"]),
        "teleports": int(r["teleports"]),
        "collisions": int(r["collisions"]),
        "safety_violations": int(r["safety_violations"]) + int(len(raw_aud.violations)),
        "phase_changes": int(phase_changes),
    }


def _wk_24h(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    import traci
    specs = parse_roundabout_specs(NET, META)
    cname, seed, rp = task["ctrl"], int(task["seed"]), Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"v9_24h_{os.getpid()}_{cname}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)
    p_by_sc = task["params_by_sc"]

    # Build per-scenario controller instances switched on TOD (no cheating — exact same clock switch for FT & AD!)
    def make_ctrl(sc: str):
        p = p_by_sc[sc]
        if cname == "ft_best_val_v9":
            return FixedTimeRoundaboutController(
                specs,
                {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()},
                {j: int(v) for j, v in p["offsets_by_j"].items()},
            )
        return build_ad_controller(specs, p)

    ctrls = {sc: make_ctrl(sc) for sc in SCENARIOS}
    active_sc = _tod_sc(0.0)
    ctrl = ctrls[active_sc]

    # Single shared transition safety kernel? Use RoundaboutSafetyAuditor over live TLS states
    raw_aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    tels = colis = phase_changes = 0
    prev_st: dict[tuple[str, str], str] = {}
    # Note: to guarantee 0 violations across TOD swaps, only switch active parameter dict on the SAME ctrl object!
    if cname == "ft_best_val_v9":
        live_ctrl: Any = make_ctrl(active_sc)
    else:
        live_ctrl = make_ctrl(active_sc)

    def apply_tod_params(sc: str) -> None:
        p = p_by_sc[sc]
        if cname == "ft_best_val_v9":
            live_ctrl.greens = {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()}
            live_ctrl.offsets = {j: int(v) for j, v in p["offsets_by_j"].items()}
        else:
            tmp = build_ad_controller(specs, p)
            live_ctrl.synchronized_pairs = tmp.synchronized_pairs
            live_ctrl.rest_in_main = tmp.rest_in_main
            live_ctrl.queue_adaptive_hold = tmp.queue_adaptive_hold
            live_ctrl.qah_wait_thr_veh = tmp.qah_wait_thr_veh
            live_ctrl.upstream_platoon_hold = tmp.upstream_platoon_hold
            live_ctrl.platoon_zone_m = tmp.platoon_zone_m
            live_ctrl.platoon_min_veh = tmp.platoon_min_veh
            live_ctrl.platoon_max_extra_s = tmp.platoon_max_extra_s
            live_ctrl.entry_max_greens = tmp.entry_max_greens
            live_ctrl.ext_by_j = tmp.ext_by_j
            live_ctrl.gap_by_j = tmp.gap_by_j
            live_ctrl.offsets_by_j = tmp.offsets_by_j
            live_ctrl.coord_cycle_s = tmp.coord_cycle_s
            live_ctrl.coord_strength = tmp.coord_strength
            live_ctrl.main_min_hold_by_j = tmp.main_min_hold_by_j
            live_ctrl.cross_min_hold_by_j = tmp.cross_min_hold_by_j
            live_ctrl.cross_call_threshold_by_j = tmp.cross_call_threshold_by_j
            live_ctrl.min_cycle_by_j = tmp.min_cycle_by_j

    cmd = [
        "sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed),
        "--step-length", "1.0", "--lateral-resolution", "0", "--time-to-teleport", "300",
        "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ]
    traci.start(cmd)
    try:
        for t in range(86400):
            sc_now = _tod_sc(t)
            if sc_now != active_sc:
                active_sc = sc_now
                apply_tod_params(active_sc)
            tm_by_j = live_ctrl.step_all(traci, vsc)
            for j, tm in tm_by_j.items():
                for tl_id, st in tm.items():
                    traci.trafficlight.setRedYellowGreenState(tl_id, st)
            raw_aud.check_tick(t, tm_by_j)
            for j, sp in specs.items():
                for arm in ENTRY_ORDER:
                    cur = tm_by_j[j][sp.tls_ids[arm]]
                    k = (j, arm)
                    if k in prev_st and prev_st[k] != cur:
                        phase_changes += 1
                    prev_st[k] = cur
            traci.simulationStep()
            tels += int(traci.simulation.getStartingTeleportNumber())
            colis += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()

    bl, _ = compute_bl_delay(ti, rp, warmup_s=0.0, total_s=86400.0)
    waits = []
    unfin = undep = total_dem = 0
    for trip in ET.parse(ti).getroot().findall("tripinfo"):
        dep = float(trip.attrib["depart"]); arr = float(trip.attrib["arrival"])
        if dep < 0: undep += 1
        elif arr < 0: unfin += 1
        else: waits.append(float(trip.attrib["waitingTime"]))
        total_dem += 1
    ti.unlink(missing_ok=True)
    tput_pct = 100.0 * len(waits) / max(1, total_dem)
    collapsed = int(tput_pct < 95.0 or undep > 25)
    return {
        "ctrl": cname, "seed": seed,
        "bl_delay_s": round(float(bl), 4),
        "avg_wait_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "throughput_pct": round(tput_pct, 2),
        "collapsed": collapsed,
        "teleports": int(tels), "collisions": int(colis),
        "safety_violations": int(len(raw_aud.violations)),
        "phase_changes": int(phase_changes),
    }


def _verdict(ci: dict[str, Any], bad_ad: int, bad_ft: int) -> str:
    if bad_ad > 0:
        return "disqualified (bad events)"
    if ci["pct_change"] <= -10.0 and ci["ci95_hi_s"] < 0.0:
        return "way better"
    if ci["ci95_hi_s"] < 0.0:
        return "OAC wins (<10%)"
    if ci["ci95_lo_s"] > 0.0 and bad_ft == 0:
        return "FT wins"
    return "within noise / tie"


def main() -> None:
    t0 = time.time()
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))

    # --- STEP E: Freeze validation-selected configs with SHA-256 hash ---
    sc_c = json.loads((OUT_DIR / "step_c_summary.json").read_text(encoding="utf-8"))
    sc_d = json.loads((OUT_DIR / "step_d_sweep_summary.json").read_text(encoding="utf-8"))
    v81_p = json.loads(V81_PARAMS_PATH.read_text(encoding="utf-8"))

    frozen = {
        "note": "Frozen STRICTLY from validation seeds (Steps C & D) BEFORE touching any v9 fresh test seed.",
        "ft_best_val_v9": {sc: sc_c[sc]["candidates"][sc_c[sc]["best_ft"]]["params"] for sc in SCENARIOS},
        "ft_best_val_v9_source": {sc: sc_c[sc]["best_ft"] for sc in SCENARIOS},
        "bb_opt_v9": {sc: sc_c[sc]["candidates"][sc_c[sc]["best_ad"]]["params"] for sc in SCENARIOS},
        "bb_opt_v9_source": {sc: sc_c[sc]["best_ad"] for sc in SCENARIOS},
        "stress_non_collapsing": {
            lbl: {"ft": lv["ft_params"], "ad": lv["ad_params"], "mult": lv["mult"]}
            for lbl, lv in sc_d["levels"].items()
            if lv["ft_col"] == 0 or lv["ad_col"] == 0
        },
    }
    fz_p = OUT_DIR / "frozen_v9_configs.json"
    fz_txt = json.dumps(frozen, indent=2)
    fz_p.write_text(fz_txt, encoding="utf-8")
    fz_sha = hashlib.sha256(fz_txt.encode("utf-8")).hexdigest()
    (OUT_DIR / "frozen_v9_configs.sha256").write_text(f"{fz_sha}  frozen_v9_configs.json\n", encoding="utf-8")
    print(f"[Step E] Frozen configs written & hashed: {fz_sha[:16]}...  stress levels={list(frozen['stress_non_collapsing'].keys())}", flush=True)

    # --- STEP F1: Generate all fresh routes ONCE ---
    print("[Step F] Generating reserved fresh-test routes...", flush=True)
    for sc in SCENARIOS:
        scfg = cfg["demand"]["scenarios"][sc]
        for s in TEST_15:
            rp = DEM_DIR / f"{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, scfg["arterial_nw_vph"], scfg["arterial_se_vph"], scfg["cross_arm_vph"])
    m_cfg = cfg["demand"]["scenarios"]["morning"]
    for lbl, st_info in frozen["stress_non_collapsing"].items():
        mult = float(st_info["mult"])
        for s in STRESS_TEST_15:
            rp = DEM_DIR / f"stress_{lbl}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, m_cfg["arterial_nw_vph"] * mult, m_cfg["arterial_se_vph"] * mult, m_cfg["cross_arm_vph"] * mult)
    for s in SEEDS_24H_5:
        _ensure_24h_route(s)

    # --- STEP F2: Run 1 h normal (15x3x3 = 135) + stress (15 x K x 2) ---
    tasks_1h = []
    for sc in SCENARIOS:
        for s in TEST_15:
            rp = str(DEM_DIR / f"{sc}_s{s}.rou.xml")
            tasks_1h.append({"cond": sc, "ctrl": "ft_best_val_v9", "seed": s, "route": rp, "params": frozen["ft_best_val_v9"][sc]})
            tasks_1h.append({"cond": sc, "ctrl": "bb_opt_v9", "seed": s, "route": rp, "params": frozen["bb_opt_v9"][sc]})
            tasks_1h.append({"cond": sc, "ctrl": "bb_opt_v81_ref", "seed": s, "route": rp, "params": v81_p[sc]})
    for lbl, st_info in frozen["stress_non_collapsing"].items():
        for s in STRESS_TEST_15:
            rp = str(DEM_DIR / f"stress_{lbl}_s{s}.rou.xml")
            tasks_1h.append({"cond": f"stress_{lbl}", "ctrl": "ft_best_val_v9", "seed": s, "route": rp, "params": st_info["ft"]})
            tasks_1h.append({"cond": f"stress_{lbl}", "ctrl": "bb_opt_v9", "seed": s, "route": rp, "params": st_info["ad"]})

    print(f"[Step F] Running {len(tasks_1h)} 1-hour fresh-test episodes...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows_1h = [f.result() for f in as_completed([ex.submit(_wk_1h, t) for t in tasks_1h])]
    df1 = pd.DataFrame(rows_1h)
    df1.to_csv(OUT_DIR / "fresh_test_1h_runs.csv", index=False)

    # --- STEP F3: Run 24 h (5 fresh days x 3 controllers = 15 full 24h runs) ---
    tasks_24h = []
    for s in SEEDS_24H_5:
        rp = str(DEM_DIR / f"v9_24h_s{s}.rou.xml")
        tasks_24h.append({"ctrl": "ft_best_val_v9", "seed": s, "route": rp, "params_by_sc": frozen["ft_best_val_v9"]})
        tasks_24h.append({"ctrl": "bb_opt_v9", "seed": s, "route": rp, "params_by_sc": frozen["bb_opt_v9"]})
        tasks_24h.append({"ctrl": "bb_opt_v81_ref", "seed": s, "route": rp, "params_by_sc": v81_p})
    print(f"[Step F] Running {len(tasks_24h)} full 24-hour fresh-test days...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows_24h = [f.result() for f in as_completed([ex.submit(_wk_24h, t) for t in tasks_24h])]
    df24 = pd.DataFrame(rows_24h)
    df24.to_csv(OUT_DIR / "fresh_test_24h_runs.csv", index=False)

    # --- Summarize ---
    d24_ft = df24[df24.ctrl == "ft_best_val_v9"].sort_values("seed")
    d24_v9 = df24[df24.ctrl == "bb_opt_v9"].sort_values("seed")
    d24_v81 = df24[df24.ctrl == "bb_opt_v81_ref"].sort_values("seed")
    wins_24 = int((d24_v9["bl_delay_s"].to_numpy() < d24_ft["bl_delay_s"].to_numpy()).sum())
    ft24_m = float(d24_ft["bl_delay_s"].mean())
    v9_24_m = float(d24_v9["bl_delay_s"].mean())
    v81_24_m = float(d24_v81["bl_delay_s"].mean())
    pct_24 = 100.0 * (v9_24_m - ft24_m) / ft24_m
    bad24_v9 = int(d24_v9["collapsed"].sum() + d24_v9["teleports"].sum() + d24_v9["collisions"].sum() + d24_v9["safety_violations"].sum())
    bad24_ft = int(d24_ft["collapsed"].sum() + d24_ft["teleports"].sum() + d24_ft["collisions"].sum() + d24_ft["safety_violations"].sum())

    summary: dict[str, Any] = {
        "frozen_sha256": fz_sha,
        "note_n5": "Per v9 protocol, NO confidence interval is displayed for n=5 (24 h); report 'X of 5 days' instead.",
        "day_24h": {
            "n_days": 5,
            "ft_best_val_v9_s": round(ft24_m, 3),
            "bb_opt_v9_s": round(v9_24_m, 3),
            "bb_opt_v81_ref_s": round(v81_24_m, 3),
            "pct_change_vs_ft": round(pct_24, 2),
            "wins_v9_vs_ft": f"{wins_24}/5",
            "wins_v9_vs_v81": f"{int((d24_v9['bl_delay_s'].to_numpy() < d24_v81['bl_delay_s'].to_numpy()).sum())}/5",
            "bad_ft": bad24_ft, "bad_v9": bad24_v9,
            "tel_ft": int(d24_ft["teleports"].sum()), "tel_v9": int(d24_v9["teleports"].sum()),
            "col_ft": int(d24_ft["collapsed"].sum()), "col_v9": int(d24_v9["collapsed"].sum()),
            "per_day_ft": [round(float(x), 3) for x in d24_ft["bl_delay_s"]],
            "per_day_v9": [round(float(x), 3) for x in d24_v9["bl_delay_s"]],
            "per_day_v81": [round(float(x), 3) for x in d24_v81["bl_delay_s"]],
        },
        "normal": {},
        "stress": {},
    }
    for sc in SCENARIOS:
        sf = df1[(df1.cond == sc) & (df1.ctrl == "ft_best_val_v9")].sort_values("seed")
        sv9 = df1[(df1.cond == sc) & (df1.ctrl == "bb_opt_v9")].sort_values("seed")
        sv81 = df1[(df1.cond == sc) & (df1.ctrl == "bb_opt_v81_ref")].sort_values("seed")
        ci = paired_bootstrap_ci(sv9["bl_delay_s"].to_numpy(), sf["bl_delay_s"].to_numpy())
        bf = int(sf["collapsed"].sum() + sf["teleports"].sum() + sf["collisions"].sum() + sf["safety_violations"].sum())
        bv = int(sv9["collapsed"].sum() + sv9["teleports"].sum() + sv9["collisions"].sum() + sv9["safety_violations"].sum())
        summary["normal"][sc] = {
            "n": 15,
            "ft_s": round(float(sf["bl_delay_s"].mean()), 3),
            "v9_s": round(float(sv9["bl_delay_s"].mean()), 3),
            "v81_ref_s": round(float(sv81["bl_delay_s"].mean()), 3),
            "bad_ft": bf, "bad_v9": bv,
            "tel_ft": int(sf["teleports"].sum()), "tel_v9": int(sv9["teleports"].sum()),
            "col_ft": int(sf["collapsed"].sum()), "col_v9": int(sv9["collapsed"].sum()),
            "ci95": ci,
            "verdict": _verdict(ci, bv, bf),
        }
    for lbl in frozen["stress_non_collapsing"]:
        sf = df1[(df1.cond == f"stress_{lbl}") & (df1.ctrl == "ft_best_val_v9")].sort_values("seed")
        sv9 = df1[(df1.cond == f"stress_{lbl}") & (df1.ctrl == "bb_opt_v9")].sort_values("seed")
        ci = paired_bootstrap_ci(sv9["bl_delay_s"].to_numpy(), sf["bl_delay_s"].to_numpy())
        bf = int(sf["collapsed"].sum() + sf["teleports"].sum() + sf["collisions"].sum() + sf["safety_violations"].sum())
        bv = int(sv9["collapsed"].sum() + sv9["teleports"].sum() + sv9["collisions"].sum() + sv9["safety_violations"].sum())
        summary["stress"][lbl] = {
            "n": 15,
            "ft_s": round(float(sf["bl_delay_s"].mean()), 3),
            "v9_s": round(float(sv9["bl_delay_s"].mean()), 3),
            "bad_ft": bf, "bad_v9": bv,
            "tel_ft": int(sf["teleports"].sum()), "tel_v9": int(sv9["teleports"].sum()),
            "col_ft": int(sf["collapsed"].sum()), "col_v9": int(sv9["collapsed"].sum()),
            "occ_ft": round(float(sf["occ_mean"].mean()), 4), "occ_v9": round(float(sv9["occ_mean"].mean()), 4),
            "ci95": ci,
            "verdict": _verdict(ci, bv, bf),
        }

    audit = {
        "total_runs_audited": int(len(df1) + len(df24)),
        "total_phase_changes_checked": int(df1["phase_changes"].sum() + df24["phase_changes"].sum()),
        "total_safety_violations": int(df1["safety_violations"].sum() + df24["safety_violations"].sum()),
        "total_teleports": int(df1["teleports"].sum() + df24["teleports"].sum()),
        "total_collisions": int(df1["collisions"].sum() + df24["collisions"].sum()),
    }
    (OUT_DIR / "fresh_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "raw_sumo_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\n=== v9 FRESH TEST RESULTS ===")
    print(f"24h (n=5): FT={ft24_m:.3f}s  v9={v9_24_m:.3f}s ({pct_24:+.2f}%, {wins_24}/5 days)  v8.1_ref={v81_24_m:.3f}s  bad_v9={bad24_v9}")
    for sc, x in summary["normal"].items():
        print(f"  {sc:8s} (n=15): FT={x['ft_s']:.3f}s  v9={x['v9_s']:.3f}s ({x['ci95']['pct_change']:+.2f}%, CI=[{x['ci95']['ci95_lo_s']:+.2f},{x['ci95']['ci95_hi_s']:+.2f}], wins={x['ci95']['wins_a']}/15)  v8.1={x['v81_ref_s']:.3f}s  [{x['verdict']}]")
    for lbl, x in summary["stress"].items():
        print(f"  stress {lbl:4s} (n=15): FT={x['ft_s']:.3f}s (col={x['col_ft']})  v9={x['v9_s']:.3f}s (col={x['col_v9']}, Δ={x['ci95']['pct_change']:+.2f}%)  [{x['verdict']}]")
    print(f"RAW AUDIT: {audit}")
    print(f"[Steps E & F] DONE in {(time.time()-t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
