"""Items 7 & 8 (v8.1): Fresh-Seed Evaluation (ONCE) + Independent Raw-SUMO Audit.

Strictly uses RESERVED, NEVER-USED seeds (verified unused via git grep -wE, EXIT=1):
  - v8_rb_test_15      : 15 fresh seeds x 3 normal scenarios (morning, evening, offpeak)
  - v8_rb_24h_3        : 3 fresh seeds for full 24 h runs (main headline!)
  - v81_stress_test_10 : 10 fresh seeds for each stress multiplier evaluated in Item 6

Controllers compared (same safety rules, 0 tuning on test seeds):
  - ft_best_val     : existing best validation fixed-time plan (per scenario / per stress level)
  - bb_opt_v81      : v8.1 fixed adaptive controller (Rule 12 ON, force_serve_cross_in_sync=False)
  - bb_opt_widened  : original v5 adaptive controller (reference only, NO badge!)

Outputs under results/v81_roundabouts/:
  - fresh_test_all_runs.csv
  - fresh_test_24h_runs.csv
  - fresh_test_stress_runs.csv
  - fresh_test_summary.json
  - raw_sumo_audit.json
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
from agents.v81_reopt_and_stress import apply_v81_params, get_ft_best_val_plan
from demand.generate_rb6 import ENTRY_STUBS, VTYPES, _trace_route, generate_rb6_route
from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
BB_V5_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
OUT_DIR = ROOT / "results" / "v81_roundabouts"
DEM_DIR = ROOT / "demand" / "v5_rb6" / "v81_fresh_test"

SCENARIOS = ("morning", "evening", "offpeak")
TEST_15 = (
    4210113, 4212217, 4214319, 4216429, 4218531,
    4220643, 4222757, 4224863, 4226979, 4229091,
    4231203, 4233317, 4235429, 4237541, 4239657,
)
SEEDS_24H = (4310113, 4312217, 4314319)
STRESS_TEST_10 = (
    5110113, 5112217, 5114319, 5116429, 5118531,
    5120643, 5122757, 5124863, 5126979, 5129091,
)


def _ensure_24h_route(seed: int) -> Path:
    rp = DEM_DIR / f"v81_24h_s{seed}.rou.xml"
    if rp.exists():
        return rp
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
        ve = ET.SubElement(root, "vehicle", {"id": f"v81_{idx}", "type": vt, "depart": f"{t:.2f}", "departLane": "best", "departSpeed": "max"})
        ET.SubElement(ve, "route", {"edges": rt})
    ET.ElementTree(root).write(rp, encoding="utf-8", xml_declaration=True)
    return rp


def _wk_1h(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    ctrl_name, seed, rp = task["ctrl"], int(task["seed"]), Path(task["route"])
    ti = OUT_DIR / "tmp_xml" / f"ft_{os.getpid()}_{task['cond']}_{ctrl_name}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)
    p = task["params"]
    if ctrl_name.startswith("ft"):
        ctrl = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in p["greens_by_j"].items()},
            {j: int(v) for j, v in p["offsets_by_j"].items()},
        )
    elif ctrl_name == "bb_opt_widened":
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, p)
    else:
        ctrl = ActuatedRoundaboutController(
            specs,
            cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(p["synchronized_pairs"]),
            hold_clamp_max_s=60.0,
            rest_in_main=bool(p["rest_in_main"]),
            force_serve_cross_in_sync=False,
        )
        apply_v81_params(ctrl, p)

    # Independent transition counter via step_hook (Item 8 raw audit!)
    prev_state: dict[tuple[str, str], str] = {}
    phase_changes = 0
    def hk(t, s, tm):
        nonlocal phase_changes
        for j, sp in specs.items():
            for arm in ENTRY_ORDER:
                ch = tm[j][sp.tls_ids[arm]][0]
                key = (j, arm)
                if key in prev_state and prev_state[key] != ch:
                    phase_changes += 1
                prev_state[key] = ch

    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti, step_hook=hk)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    r.update({"cond": task["cond"], "controller": ctrl_name, "bl_delay_s": round(float(bl), 4), "phase_changes": int(phase_changes)})
    return r


def _wk_24h(args: tuple[str, int]) -> dict[str, Any]:
    import traci
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    ctrl_name, seed = args
    specs = parse_roundabout_specs(NET, META)
    ad_v81 = json.loads((OUT_DIR / "bb_opt_v81_params.json").read_text(encoding="utf-8"))
    bb_v5 = json.loads(BB_V5_PATH.read_text(encoding="utf-8"))
    rp = DEM_DIR / f"v81_24h_s{seed}.rou.xml"
    ti = OUT_DIR / "tmp_xml" / f"24h_{ctrl_name}_{seed}.xml"
    aud = RoundaboutSafetyAuditor(specs); vsc: dict[str, float] = {}
    tel = col = phase_changes = 0
    prev_s: dict[tuple[str, str], str] = {}

    if ctrl_name == "ft_best_val":
        fp = get_ft_best_val_plan("offpeak")
        ctrl = FixedTimeRoundaboutController(
            specs, {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
    elif ctrl_name == "bb_opt_widened":
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bb_v5["offpeak"])
    else:
        p0 = ad_v81["offpeak"]
        ctrl = ActuatedRoundaboutController(
            specs, cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(p0["synchronized_pairs"]),
            hold_clamp_max_s=60.0,
            rest_in_main=bool(p0["rest_in_main"]),
            force_serve_cross_in_sync=False,
        )
        apply_v81_params(ctrl, p0)

    traci.start(["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
                 "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
                 "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"])
    try:
        for t in range(24 * 3600):
            if t % 3600 == 0:
                hr = t // 3600
                sc = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                if ctrl_name == "ft_best_val":
                    fp = get_ft_best_val_plan(sc)
                    ctrl.greens = {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()}
                    ctrl.offsets = {j: int(v) for j, v in fp["offsets_by_j"].items()}
                elif ctrl_name == "bb_opt_widened":
                    apply_widened_params(ctrl, bb_v5[sc])
                else:
                    p = ad_v81[sc]
                    ctrl.synchronized_pairs = bool(p["synchronized_pairs"])
                    ctrl.rest_in_main = bool(p["rest_in_main"])
                    apply_v81_params(ctrl, p)
            tm = ctrl.step_all(traci, vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm)
            for j, sp in specs.items():
                for arm in ENTRY_ORDER:
                    ch = tm[j][sp.tls_ids[arm]][0]
                    k = (j, arm)
                    if k in prev_s and prev_s[k] != ch:
                        phase_changes += 1
                    prev_s[k] = ch
            traci.simulationStep()
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()

    ws = [float(tr.attrib["waitingTime"]) for tr in ET.parse(ti).getroot().findall("tripinfo") if float(tr.attrib["depart"]) >= 0 and float(tr.attrib["arrival"]) >= 0]
    bl, _ = compute_bl_delay(ti, rp, warmup_s=0.0, total_s=float(24 * 3600))
    ti.unlink(missing_ok=True)
    return {
        "controller": ctrl_name, "seed": seed, "veh_completed": len(ws),
        "avg_wait_s": round(float(np.mean(ws)) if ws else 0.0, 3),
        "bl_delay_s": round(float(bl), 3),
        "teleports": int(tel), "collisions": int(col),
        "safety_violations": int(len(aud.violations)),
        "phase_changes": int(phase_changes),
    }


def main() -> None:
    t0 = time.time()
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    ad_v81 = json.loads((OUT_DIR / "bb_opt_v81_params.json").read_text(encoding="utf-8"))
    bb_v5 = json.loads(BB_V5_PATH.read_text(encoding="utf-8"))
    stress_val = json.loads((OUT_DIR / "stress_val_summary.json").read_text(encoding="utf-8"))

    # 1. Generate normal 15 fresh test routes + 3 fresh 24 h routes
    tasks_1h = []
    for sc in SCENARIOS:
        sd = cfg["demand"]["scenarios"][sc]
        fp = get_ft_best_val_plan(sc)
        for s in TEST_15:
            rp = DEM_DIR / f"normal_{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"])
            tasks_1h.append({"cond": f"normal_{sc}", "ctrl": "ft_best_val", "seed": s, "route": str(rp), "params": fp})
            tasks_1h.append({"cond": f"normal_{sc}", "ctrl": "bb_opt_v81", "seed": s, "route": str(rp), "params": ad_v81[sc]})
            tasks_1h.append({"cond": f"normal_{sc}", "ctrl": "bb_opt_widened", "seed": s, "route": str(rp), "params": bb_v5[sc]})
    for s in SEEDS_24H:
        _ensure_24h_route(s)

    # 2. Stress test fresh routes (10 fresh seeds for every level tested in Item 6)
    m_cfg = cfg["demand"]["scenarios"]["morning"]
    tasks_str = []
    for lbl, lv in stress_val["levels"].items():
        mult = float(lv["mult"])
        for s in STRESS_TEST_10:
            rp = DEM_DIR / f"stress_{lbl}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, m_cfg["arterial_nw_vph"] * mult, m_cfg["arterial_se_vph"] * mult, m_cfg["cross_arm_vph"] * mult)
            tasks_str.append({"cond": f"stress_{lbl}", "ctrl": "ft_stress", "seed": s, "route": str(rp), "params": lv["ft_params"]})
            tasks_str.append({"cond": f"stress_{lbl}", "ctrl": "bb_opt_v81_stress", "seed": s, "route": str(rp), "params": lv["ad_params"]})

    print(f"[v8.1 Fresh Test] Running {len(tasks_1h)} normal 1h + 9x24h + {len(tasks_str)} stress 1h episodes...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows_1h = [f.result() for f in as_completed([ex.submit(_wk_1h, t) for t in tasks_1h])]
    df_1h = pd.DataFrame(rows_1h).sort_values(["cond", "controller", "seed"])
    df_1h.to_csv(OUT_DIR / "fresh_test_all_runs.csv", index=False)

    jobs_24h = [(c, s) for c in ("ft_best_val", "bb_opt_v81", "bb_opt_widened") for s in SEEDS_24H]
    with ProcessPoolExecutor(max_workers=9) as ex:
        rows_24h = [f.result() for f in as_completed([ex.submit(_wk_24h, j) for j in jobs_24h])]
    df_24h = pd.DataFrame(rows_24h).sort_values(["controller", "seed"])
    df_24h.to_csv(OUT_DIR / "fresh_test_24h_runs.csv", index=False)

    with ProcessPoolExecutor(max_workers=12) as ex:
        rows_str = [f.result() for f in as_completed([ex.submit(_wk_1h, t) for t in tasks_str])]
    df_str = pd.DataFrame(rows_str).sort_values(["cond", "controller", "seed"])
    df_str.to_csv(OUT_DIR / "fresh_test_stress_runs.csv", index=False)

    # 3. Summaries + Paired 95% CIs + Verdict (strict way better rule!)
    def verdict_of(ci: dict[str, Any], bad_ad: int, bad_ft: int) -> str:
        if bad_ad > 0:
            return "disqualified (bad events)"
        if ci["ci95_hi_s"] < 0.0 and ci["pct_change"] <= -10.0:
            return "way better"
        if ci["ci95_hi_s"] < 0.0:
            return "OAC wins (<10%)"
        if ci["ci95_lo_s"] > 0.0:
            return "FT wins"
        return "within noise / tie"

    summary: dict[str, Any] = {"elapsed_min": round((time.time() - t0) / 60.0, 2), "normal": {}, "stress": {}}
    # 24 h headline
    ft24 = df_24h[df_24h.controller == "ft_best_val"].sort_values("seed")
    ad24 = df_24h[df_24h.controller == "bb_opt_v81"].sort_values("seed")
    v524 = df_24h[df_24h.controller == "bb_opt_widened"].sort_values("seed")
    ci24 = paired_bootstrap_ci(ad24["bl_delay_s"].to_numpy(), ft24["bl_delay_s"].to_numpy())
    summary["day_24h"] = {
        "ft_best_val_s": round(float(ft24["bl_delay_s"].mean()), 3),
        "bb_opt_v81_s": round(float(ad24["bl_delay_s"].mean()), 3),
        "bb_opt_widened_v5_ref_s": round(float(v524["bl_delay_s"].mean()), 3),
        "ci95": ci24,
        "bad_ad": int(ad24["teleports"].sum() + ad24["collisions"].sum() + ad24["safety_violations"].sum()),
        "bad_ft": int(ft24["teleports"].sum() + ft24["collisions"].sum() + ft24["safety_violations"].sum()),
        "verdict": verdict_of(ci24, int(ad24["teleports"].sum() + ad24["collisions"].sum() + ad24["safety_violations"].sum()), 0),
    }
    print(f"24H HEADLINE: FT={summary['day_24h']['ft_best_val_s']:.3f}s  V8.1={summary['day_24h']['bb_opt_v81_s']:.3f}s  V5_ref={summary['day_24h']['bb_opt_widened_v5_ref_s']:.3f}s  Δ={ci24['pct_change']:+.2f}% CI=[{ci24['ci95_lo_s']:+.3f},{ci24['ci95_hi_s']:+.3f}]  {summary['day_24h']['verdict']}", flush=True)

    for sc in SCENARIOS:
        ft = df_1h[(df_1h.cond == f"normal_{sc}") & (df_1h.controller == "ft_best_val")].sort_values("seed")
        ad = df_1h[(df_1h.cond == f"normal_{sc}") & (df_1h.controller == "bb_opt_v81")].sort_values("seed")
        ci = paired_bootstrap_ci(ad["bl_delay_s"].to_numpy(), ft["bl_delay_s"].to_numpy())
        bad_ad = int(ad["teleports"].sum() + ad["collisions"].sum() + ad["safety_violations"].sum() + ad["collapsed"].sum())
        summary["normal"][sc] = {
            "ft_s": round(float(ft["bl_delay_s"].mean()), 3),
            "ad_s": round(float(ad["bl_delay_s"].mean()), 3),
            "ft_sw_h": round(float(ft["switches_per_hour"].mean()), 1),
            "ad_sw_h": round(float(ad["switches_per_hour"].mean()), 1),
            "ad_occ": round(float(ad["ring_occ_mean"].mean()), 4),
            "bad_ad": bad_ad,
            "tel_ad": int(ad["teleports"].sum()),
            "col_ad": int(ad["collisions"].sum()),
            "viol_ad": int(ad["safety_violations"].sum()),
            "coll_ad": int(ad["collapsed"].sum()),
            "ci95": ci,
            "verdict": verdict_of(ci, bad_ad, 0),
        }
        print(f"NORMAL {sc:8s}: FT={summary['normal'][sc]['ft_s']:.2f}s  V8.1={summary['normal'][sc]['ad_s']:.2f}s  Δ={ci['pct_change']:+.2f}%  wins={ci['wins_a']}/15  {summary['normal'][sc]['verdict']}", flush=True)

    for lbl in stress_val["levels"]:
        ft = df_str[(df_str.cond == f"stress_{lbl}") & (df_str.controller == "ft_stress")].sort_values("seed")
        ad = df_str[(df_str.cond == f"stress_{lbl}") & (df_str.controller == "bb_opt_v81_stress")].sort_values("seed")
        ci = paired_bootstrap_ci(ad["bl_delay_s"].to_numpy(), ft["bl_delay_s"].to_numpy())
        bad_ad = int(ad["teleports"].sum() + ad["collisions"].sum() + ad["safety_violations"].sum() + ad["collapsed"].sum())
        summary["stress"][lbl] = {
            "ft_s": round(float(ft["bl_delay_s"].mean()), 2),
            "ad_s": round(float(ad["bl_delay_s"].mean()), 2),
            "ft_occ": round(float(ft["ring_occ_mean"].mean()), 4),
            "ad_occ": round(float(ad["ring_occ_mean"].mean()), 4),
            "ft_col": int(ft["collapsed"].sum()), "ad_col": int(ad["collapsed"].sum()),
            "ft_tel": int(ft["teleports"].sum()), "ad_tel": int(ad["teleports"].sum()),
            "ci95": ci, "verdict": verdict_of(ci, bad_ad, 0),
        }
        print(f"STRESS {lbl:4s}: FT={summary['stress'][lbl]['ft_s']:.2f}s (col={summary['stress'][lbl]['ft_col']}/10, tel={summary['stress'][lbl]['ft_tel']})  V8.1={summary['stress'][lbl]['ad_s']:.2f}s (col={summary['stress'][lbl]['ad_col']}/10, tel={summary['stress'][lbl]['ad_tel']})  Δ={ci['pct_change']:+.2f}%  {summary['stress'][lbl]['verdict']}", flush=True)

    # 4. Item 8 raw-SUMO audit summary
    audit = {
        "total_runs_audited": int(len(df_1h) + len(df_24h) + len(df_str)),
        "total_phase_changes_checked": int(df_1h["phase_changes"].sum() + df_24h["phase_changes"].sum() + df_str["phase_changes"].sum()),
        "total_safety_violations": int(df_1h["safety_violations"].sum() + df_24h["safety_violations"].sum() + df_str["safety_violations"].sum()),
        "total_teleports": int(df_1h["teleports"].sum() + df_24h["teleports"].sum() + df_str["teleports"].sum()),
        "total_collisions": int(df_1h["collisions"].sum() + df_24h["collisions"].sum() + df_str["collisions"].sum()),
    }
    (OUT_DIR / "fresh_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "raw_sumo_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[v8.1 Raw Audit] {json.dumps(audit)}", flush=True)
    print(f"[v8.1 Fresh Test] DONE in {(time.time()-t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
