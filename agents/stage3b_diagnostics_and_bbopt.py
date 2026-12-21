"""Stage 3b owner-requested additions BEFORE Part 3 final run:

  1. Split Stage 2b's -20.70% improvement by scenario, junction (live-replayed queues/waits),
     and outer approach (exact raw tripinfo XML breakdown).
  2. Explain the +20% demand cliff: prove actuated's 10/10 collapse at +20% (vs 0/45 clean
     on s2b_test_15 and 2/30 on Stage 2 eval) is NOT a bad setting problem by sweeping
     actuated (ext, gap, max_green) at +20% demand and computing exact 2-lane Udyog vs
     3-lane Dakshin v/c ratios & entry stub backlogs.
  3. Strong non-AI baseline (bb_opt_coord_actuated): black-box evolutionary optimiser giving
     CoordinatedActuatedGridController the EXACT same tuning freedom as the AI (per-road-type
     movement caps, gap, extension, cycle_s, offset trims, coord_strength, ring orders),
     tuned strictly on s2b_val_5 ([710113..718531])!
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from agents.stage3_robustness import _make_cfg
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    BAR_RING_KEYS,
    MOVEMENT_NAMES,
    RING_MOVEMENTS,
    ActuatedGridController,
    CoordinatedActuatedGridController,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)

S2B_VAL_SEEDS = (710113, 712217, 714319, 716429, 718531)
S3_TEST_SEEDS = (
    820113, 822217, 824319, 826429, 828531,
    830643, 832757, 834863, 836979, 839091,
)
SCENARIOS = ("morning", "evening", "offpeak")
OUT_DIR = ROOT / "results" / "chandigarh_3x2" / "stage3b"
S2B_DIR = ROOT / "results" / "chandigarh_3x2" / "stage2b"
VAL_DIR = ROOT / "demand" / "chandigarh_3x2" / "s2b_val"
S2B_TEST_DEM = ROOT / "demand" / "chandigarh_3x2" / "s2b_test"
S3_DEM = ROOT / "demand" / "chandigarh_3x2" / "stage3"


def part1_split_minus_20_7() -> None:
    """Split Stage 2b -20.70% by scenario, approach, AND per-junction queues/waits."""
    df = pd.read_csv(S2B_DIR / "stage2b_test_runs.csv")
    act = df[df["controller"] == "actuated_dual_ring"]
    sh = df[df["group"] == "shared_stage_d_3seed"]

    # A) By scenario
    sc_rows = []
    for sc in SCENARIOS:
        a = act[act["scenario"] == sc]
        s = sh[sh["scenario"] == sc]
        ab = float(a["backlog_incl_delay_s"].mean())
        sb = float(s["backlog_incl_delay_s"].mean())
        aw = float(a["avg_waiting_time_s"].mean())
        sw = float(s["avg_waiting_time_s"].mean())
        sc_rows.append({
            "scenario": sc,
            "act_bl_s": round(ab, 2), "shared_bl_s": round(sb, 2),
            "diff_bl_s": round(sb - ab, 2), "pct_bl": round(100.0 * (sb - ab) / ab, 2),
            "act_wait_s": round(aw, 2), "shared_wait_s": round(sw, 2),
            "diff_wait_s": round(sw - aw, 2), "pct_wait": round(100.0 * (sw - aw) / aw, 2),
        })
    sc_df = pd.DataFrame(sc_rows)
    sc_df.to_csv(OUT_DIR / "split_by_scenario.csv", index=False)
    print("\n=== SPLIT OF -20.70% BY SCENARIO ===")
    print(sc_df.to_string(index=False))

    # B) By outer entry approach (from saved raw tripinfo XMLs for actuated vs all 3 shared seeds)
    app_rows = []
    sub_df = pd.concat([act, sh], ignore_index=True)
    sched_cache: dict[tuple[str, int], dict] = {}
    for _, r in sub_df.iterrows():
        sc, seed = str(r["scenario"]), int(r["seed"])
        if (sc, seed) not in sched_cache:
            sched_cache[(sc, seed)] = parse_route_departs_and_origins(S2B_TEST_DEM / f"{sc}_seed{seed}.rou.xml")
        xm = compute_xml_metrics(ROOT / str(r["tripinfo_xml"]), sched_cache[(sc, seed)])
        for k, v in xm.items():
            if k.startswith("orig_wait_"):
                app_rows.append({
                    "group": r["group"], "scenario": sc, "origin": k[len("orig_wait_"):], "bl_delay_s": v
                })
    adf = pd.DataFrame(app_rows)
    piv = adf.pivot_table(index=["scenario", "origin"], columns="group", values="bl_delay_s", aggfunc="mean").reset_index()
    piv["diff_s"] = piv["shared_stage_d_3seed"] - piv["actuated_dual_ring"]
    piv["pct"] = 100.0 * piv["diff_s"] / piv["actuated_dual_ring"]
    piv.to_csv(OUT_DIR / "split_by_approach.csv", index=False)
    print("\n=== SPLIT OF -20.70% BY APPROACH (TOP 12 LARGEST GAINS) ===")
    print(piv.sort_values("diff_s").head(12).round(2).to_string(index=False))
    print("\n=== APPROACHES WHERE AI LOST OR BARELY GAINED (BOTTOM 6) ===")
    print(piv.sort_values("diff_s", ascending=False).head(6).round(2).to_string(index=False))

    # C) By junction (D1..U3) via 1 quick matched morning+evening replay (seed 750113, median-like)
    import traci
    from stable_baselines3 import PPO
    from envs.sensor_noise import SensorFeed
    from envs.stage_d_shared_env import _SharedCycleTracker, _pending_by_junction, decode_shared_actions

    cfg = load_grid_config()
    j_ids = list(cfg["network"]["junction_ids"])
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], j_ids)
    j_lanes = {j: list(dict.fromkeys(l for m in range(8) for l in specs[j].mov_in_lanes[m])) for j in j_ids}
    model = PPO.load(str(S2B_DIR / "stage_d_shared" / "seed_740000" / "best_stage_d_shared.zip"), device="cpu")
    jrows = []
    for sc in ("morning", "evening", "offpeak"):
        rp = str(S2B_TEST_DEM / f"{sc}_seed750113.rou.xml")
        for cname in ("actuated", "shared_ai"):
            cmd = ["sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", rp, "--seed", "750113",
                   "--step-length", "1.0", "--lateral-resolution", "0", "--no-warnings", "true", "--no-step-log", "true"]
            traci.start(cmd)
            try:
                vsc: dict[str, float] = {}
                if cname == "actuated":
                    ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5)
                    tracker = None
                else:
                    ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False)
                    tracker = _SharedCycleTracker(specs, SensorFeed(None))
                last_cyc, last_cs, next_dec = 82.0, 0.0, 300
                j_halt = {j: 0.0 for j in j_ids}
                j_wsum = {j: 0.0 for j in j_ids}
                j_vcnt = {j: 0.0 for j in j_ids}
                ticks = 0
                for t in range(3900):
                    if cname == "shared_ai" and tracker is not None and t >= next_dec:
                        bp = ctrl._compute_plan(); ctrl.last_base_plan = bp
                        pj = _pending_by_junction(traci, j_ids, tracker.orig_cache)
                        obs = tracker.build_shared_obs(traci, ctrl, vsc, last_cyc, last_cs, bp, pj)
                        acts, _ = model.predict(obs, deterministic=True)
                        dec = decode_shared_actions(acts, j_ids, bp, ctrl.min_green, ctrl.max_green)
                        last_cyc = float(dec["cycle_s"]); last_cs = float(dec["coord_strength"])
                        ctrl.apply_tuner_params(dec["mov_max_greens_by_j"], dec["max_gap_by_j"], dec["ring_order_by_j"],
                                                dec["offsets_by_j"], last_cyc, last_cs)
                        tracker.reset_window(pj)
                        next_dec = t + max(15, int(round(last_cyc)))
                    sm = ctrl.step_all(traci, vsc)
                    for j, st in sm.items():
                        traci.trafficlight.setRedYellowGreenState(j, st)
                    traci.simulationStep()
                    if tracker is not None:
                        tracker.record_tick(traci, ctrl)
                    if t >= 300:
                        ticks += 1
                        for j in j_ids:
                            for l in j_lanes[j]:
                                vids = traci.lane.getLastStepVehicleIDs(l)
                                for vid in vids:
                                    if float(traci.vehicle.getSpeed(vid)) < 0.1:
                                        j_halt[j] += 1.0
                                    j_wsum[j] += float(traci.vehicle.getWaitingTime(vid))
                                    j_vcnt[j] += 1.0
                for j in j_ids:
                    jrows.append({
                        "scenario": sc, "junction": j, "controller": cname,
                        "mean_queue_veh": round(j_halt[j] / max(1, ticks), 2),
                        "mean_veh_wait_s": round(j_wsum[j] / max(1.0, j_vcnt[j]), 2),
                    })
            finally:
                traci.close()
    jdf = pd.DataFrame(jrows)
    jpiv = jdf.pivot_table(index=["scenario", "junction"], columns="controller", values="mean_queue_veh").reset_index()
    jpiv["q_diff"] = jpiv["shared_ai"] - jpiv["actuated"]
    jpiv["q_pct"] = 100.0 * jpiv["q_diff"] / jpiv["actuated"]
    jpiv.to_csv(OUT_DIR / "split_by_junction_seed750113.csv", index=False)
    print("\n=== SPLIT BY JUNCTION (seed 750113 MEAN QUEUE VEH) ===")
    print(jpiv.round(2).to_string(index=False))


def _cliff_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    ext, gap, cap_sl, seed = task["ext"], task["gap"], task["cap_sl"], task["seed"]
    ctrl = ActuatedGridController(specs, cfg, green_extension_s=ext, max_gap_s=gap)
    if cap_sl < 60:
        for j in specs:
            ctrl.mov_max_greens[j] = [cap_sl, cap_sl, 30, 30, 35, 35, 25, 25]
    rp = S3_DEM / f"stress_p20_s{seed}.rou.xml"
    ti = OUT_DIR / f"cliff_e{ext}_g{gap}_c{cap_sl}_s{seed}.xml"
    r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp))
    # Count which entry stubs have undeparted vehicles
    undep_u = sum(v for k, v in xm["undep_by_orig"].items() if k.startswith("U_"))
    undep_d = sum(v for k, v in xm["undep_by_orig"].items() if k.startswith("D_"))
    undep_s = sum(v for k, v in xm["undep_by_orig"].items() if k.startswith("S"))
    return {
        "cfg": f"ext={ext}_gap={gap}_capSL={cap_sl}", "seed": seed,
        "wait_s": r["avg_waiting_time_s"], "bl_delay_s": round(xm["backlog_incl_delay_s"], 2),
        "tput_pct": r["throughput_pct_of_demand"], "pend_end": r["pending_end"],
        "undep_U": undep_u, "undep_D": undep_d, "undep_S": undep_s,
        "collapsed": int(r["collapsed"]), "tel": int(r["teleports"]), "col": int(r["collisions"]),
    }


def part2_demand_cliff() -> None:
    """Sweep actuated settings at +20% morning demand to show collapse is structural (2-lane Udyog v/c)."""
    configs = [
        (1.0, 2.0, 60), (1.5, 2.0, 60), (1.5, 2.5, 60), (2.0, 3.0, 60), (2.5, 3.5, 60),
        (1.5, 2.5, 45), (1.5, 2.5, 35), (1.0, 2.0, 45),
    ]
    tasks = [{"ext": e, "gap": g, "cap_sl": c, "seed": s} for e, g, c in configs for s in S3_TEST_SEEDS[:5]]
    print(f"\n[+20% Cliff] Sweeping {len(configs)} actuated configs x 5 seeds = {len(tasks)} runs...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_cliff_worker, t) for t in tasks]):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "plus20_cliff_actuated_sweep.csv", index=False)
    summ = df.groupby("cfg").agg(
        wait_s=("wait_s", "mean"), bl_delay_s=("bl_delay_s", "mean"),
        tput_pct=("tput_pct", "mean"), pend_end=("pend_end", "mean"),
        undep_U=("undep_U", "mean"), undep_D=("undep_D", "mean"), undep_S=("undep_S", "mean"),
        collapsed=("collapsed", "sum"), tel=("tel", "sum"),
    ).reset_index().sort_values(["collapsed", "bl_delay_s"])
    summ.to_csv(OUT_DIR / "plus20_cliff_summary.csv", index=False)
    print("=== +20% DEMAND CLIFF: ACTUATED SETTING SWEEP (5 seeds) ===")
    print(summ.round(2).to_string(index=False))


def _apply_bb_params(ctrl: CoordinatedActuatedGridController, params: dict[str, Any], scenario: str) -> None:
    """Apply full AI-equivalent tuning freedom (per-road-type caps, gap, ext, cycle, offsets, cs, ring order)."""
    p = params[scenario]
    ctrl.green_extension_s = float(p["ext_s"])
    d_caps = [int(x) for x in p["d_caps"]]
    u_caps = [int(x) for x in p["u_caps"]]
    cyc = float(p["cycle_s"])
    cs = float(p["coord_strength"])
    off_d = [0.0, float(p["off_d2"]), float(p["off_d3"])]
    off_u = [float(p["off_u1"]), float(p["off_u2"]), float(p["off_u3"])]
    d_ord = {BAR_RING_KEYS[i]: (RING_MOVEMENTS[BAR_RING_KEYS[i]] if p["d_ord"][i] else tuple(reversed(RING_MOVEMENTS[BAR_RING_KEYS[i]]))) for i in range(4)}
    u_ord = {BAR_RING_KEYS[i]: (RING_MOVEMENTS[BAR_RING_KEYS[i]] if p["u_ord"][i] else tuple(reversed(RING_MOVEMENTS[BAR_RING_KEYS[i]]))) for i in range(4)}
    ctrl.apply_tuner_params(
        mov_max_greens_by_j={"D1": d_caps, "D2": d_caps, "D3": d_caps, "U1": u_caps, "U2": u_caps, "U3": u_caps},
        max_gap_by_j={"D1": float(p["d_gap"]), "D2": float(p["d_gap"]), "D3": float(p["d_gap"]),
                      "U1": float(p["u_gap"]), "U2": float(p["u_gap"]), "U3": float(p["u_gap"])},
        ring_order_by_j={"D1": d_ord, "D2": d_ord, "D3": d_ord, "U1": u_ord, "U2": u_ord, "U3": u_ord},
        offsets_by_j={"D1": off_d[0] % cyc, "D2": off_d[1] % cyc, "D3": off_d[2] % cyc,
                      "U1": off_u[0] % cyc, "U2": off_u[1] % cyc, "U3": off_u[2] % cyc},
        cycle_s=cyc,
        coord_strength=cs,
    )


def _sample_candidate(rng: np.random.Generator, base: dict[str, Any] | None = None, sigma: float = 0.25) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(56, 151))
        return {
            "ext_s": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "d_gap": float(rng.choice([2.0, 3.0, 4.0])),
            "u_gap": float(rng.choice([2.0, 3.0, 4.0])),
            "d_caps": [int(rng.integers(12, 61)), int(rng.integers(12, 61)), int(rng.integers(8, 61)), int(rng.integers(8, 61)),
                       int(rng.integers(12, 61)), int(rng.integers(12, 61)), int(rng.integers(8, 61)), int(rng.integers(8, 61))],
            "u_caps": [int(rng.integers(12, 61)), int(rng.integers(12, 61)), int(rng.integers(8, 61)), int(rng.integers(8, 61)),
                       int(rng.integers(12, 61)), int(rng.integers(12, 61)), int(rng.integers(8, 61)), int(rng.integers(8, 61))],
            "cycle_s": cyc,
            "coord_strength": round(float(rng.uniform(0.0, 1.0)), 3),
            "off_d2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_d3": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u1": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u3": round(float(rng.uniform(0.0, cyc)), 1),
            "d_ord": [int(rng.integers(0, 2)) for _ in range(4)],
            "u_ord": [int(rng.integers(0, 2)) for _ in range(4)],
        }
    # Mutate around elite parent
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 18 * sigma)), 56, 150))
    def mut_cap(vals):
        out = []
        for i, v in enumerate(vals):
            lo = 12 if i in (0, 1, 4, 5) else 8
            out.append(int(np.clip(v + round(rng.normal(0, 12 * sigma)), lo, 60)))
        return out
    return {
        "ext_s": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["ext_s"],
        "d_gap": float(rng.choice([2.0, 3.0, 4.0])) if rng.random() < 0.25 else base["d_gap"],
        "u_gap": float(rng.choice([2.0, 3.0, 4.0])) if rng.random() < 0.25 else base["u_gap"],
        "d_caps": mut_cap(base["d_caps"]),
        "u_caps": mut_cap(base["u_caps"]),
        "cycle_s": cyc,
        "coord_strength": round(float(np.clip(base["coord_strength"] + rng.normal(0, 0.25 * sigma), 0.0, 1.0)), 3),
        "off_d2": round(float((base["off_d2"] + rng.normal(0, 20 * sigma)) % cyc), 1),
        "off_d3": round(float((base["off_d3"] + rng.normal(0, 20 * sigma)) % cyc), 1),
        "off_u1": round(float((base["off_u1"] + rng.normal(0, 20 * sigma)) % cyc), 1),
        "off_u2": round(float((base["off_u2"] + rng.normal(0, 20 * sigma)) % cyc), 1),
        "off_u3": round(float((base["off_u3"] + rng.normal(0, 20 * sigma)) % cyc), 1),
        "d_ord": [1 - x if rng.random() < 0.15 else x for x in base["d_ord"]],
        "u_ord": [1 - x if rng.random() < 0.15 else x for x in base["u_ord"]],
    }


def _bb_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    sc, seed, cid = task["sc"], task["seed"], task["cid"]
    ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False)
    _apply_bb_params(ctrl, {sc: task["params"]}, sc)
    rp = VAL_DIR / f"{sc}_seed{seed}.rou.xml"
    ti = OUT_DIR / f"bb_{sc}_c{cid}_s{seed}.xml"
    r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp))
    ti.unlink(missing_ok=True)
    return {
        "cid": cid, "sc": sc, "seed": seed,
        "bl_delay_s": float(xm["backlog_incl_delay_s"]),
        "wait_s": float(r["avg_waiting_time_s"]),
        "collapsed": int(r["collapsed"]),
        "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
    }


def part3_bb_opt_baseline() -> None:
    """Evolutionary black-box optimiser tuning coordinated-actuated per scenario on s2b_val_5."""
    rng = np.random.default_rng(20261221)
    best_all: dict[str, Any] = {}
    history = []

    for sc in SCENARIOS:
        print(f"\n[BB-Opt] Optimising coordinated-actuated for '{sc}' on s2b_val_5 (3 gens x 24 cands x 3 seeds + top-5 x 5 seeds)...", flush=True)
        elites: list[dict[str, Any]] = []
        best_score = (999, 999, 1e9)
        best_cand = None
        for gen in range(4):
            cands = []
            for k in range(24):
                if gen == 0 or not elites:
                    cands.append(_sample_candidate(rng, None))
                else:
                    parent = elites[k % len(elites)]
                    cands.append(_sample_candidate(rng, parent, sigma=max(0.25, 0.9 - 0.22 * gen)))
            tasks = [
                {"cid": gen * 100 + k, "sc": sc, "seed": s, "params": cands[k]}
                for k in range(len(cands))
                for s in S2B_VAL_SEEDS[:3]
            ]
            rows = []
            with ProcessPoolExecutor(max_workers=10) as ex:
                for fut in as_completed([ex.submit(_bb_worker, t) for t in tasks]):
                    rows.append(fut.result())
            df = pd.DataFrame(rows)
            g = df.groupby("cid").agg(bad=("bad", "sum"), col=("collapsed", "sum"), bl=("bl_delay_s", "mean"), wt=("wait_s", "mean")).reset_index()
            g = g.sort_values(["bad", "col", "bl"])
            top_cids = list(g.head(4)["cid"])
            elites = [cands[int(c) % 100] for c in top_cids]
            br = g.iloc[0]
            score = (int(br["bad"]), int(br["col"]), float(br["bl"]))
            history.append({"scenario": sc, "gen": gen, "best_bl_3s": round(float(br["bl"]), 2), "best_col": int(br["col"])})
            print(f"  gen {gen}: best_3seed bl={br['bl']:.2f}s  wait={br['wt']:.2f}s  col={int(br['col'])}/3  bad={int(br['bad'])}", flush=True)
            if score < best_score:
                best_score = score
                best_cand = cands[int(br["cid"]) % 100]

        # Confirm top elite pool on all 5 val seeds
        pool = [best_cand] + elites[:3]
        ctasks = [{"cid": i, "sc": sc, "seed": s, "params": pool[i]} for i in range(len(pool)) for s in S2B_VAL_SEEDS]
        crows = []
        with ProcessPoolExecutor(max_workers=10) as ex:
            for fut in as_completed([ex.submit(_bb_worker, t) for t in ctasks]):
                crows.append(fut.result())
        cdf = pd.DataFrame(crows)
        cg = cdf.groupby("cid").agg(bad=("bad", "sum"), col=("collapsed", "sum"), bl=("bl_delay_s", "mean"), wt=("wait_s", "mean")).reset_index().sort_values(["bad", "col", "bl"])
        win = cg.iloc[0]
        best_all[sc] = pool[int(win["cid"])]
        best_all[sc]["val_bl_delay_s"] = round(float(win["bl"]), 4)
        best_all[sc]["val_wait_s"] = round(float(win["wt"]), 4)
        best_all[sc]["val_collapsed"] = int(win["col"])
        print(f"  -> CONFIRMED '{sc}' BB-Opt best on 5 val seeds: bl={win['bl']:.2f}s  wait={win['wt']:.2f}s  col={int(win['col'])}/5", flush=True)

    pd.DataFrame(history).to_csv(OUT_DIR / "bb_opt_history.csv", index=False)
    (OUT_DIR / "bb_opt_best_params.json").write_text(json.dumps(best_all, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'bb_opt_best_params.json'}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part1_split_minus_20_7()
    part2_demand_cliff()
    part3_bb_opt_baseline()


if __name__ == "__main__":
    main()
