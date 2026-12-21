"""Part 4: Export synchronized side-by-side replay JSON for the Three.js 3D Demo.

Generates a 25-minute (1,500 s) story:
  - 0..300 s   : off-peak warm-in (light balanced traffic)
  - 300..1140 s: morning peak (heavy NW locked scale=0.75)
  - 1140..1500 s: recovery taper (light traffic as queues drain)

Picks a morning-peak seed from Stage 4's fresh hold-out where the AI wins by ABOUT THE MEAN
(never cherry-picked!), and saves:
  - demo/data/network_geom.json  (exact lane polylines, junction coords, stop-lines)
  - demo/data/replay.json        (1 Hz frames: vehicles [id,x,y,ang,type,wait], TL states, queues, counters)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd
import traci
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    ActuatedGridController,
    CoordinatedActuatedGridController,
    load_grid_config,
    parse_grid_network_specs,
)
from envs.sensor_noise import SensorFeed
from envs.stage_d_shared_env import _SharedCycleTracker, _pending_by_junction, decode_shared_actions

CLAIM_LABEL = "Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."
TYPE_TO_CODE = {"car": 0, "two_wheeler": 1, "auto": 2, "bus": 3, "truck": 4}


def export_network_geometry(net_path: Path, out_path: Path) -> dict[str, Any]:
    root = ET.parse(net_path).getroot()
    junctions: dict[str, Any] = {}
    xs, ys = [], []
    for j in root.findall("junction"):
        jid = j.attrib["id"]
        if jid.startswith(":"):
            continue
        x, y = float(j.attrib["x"]), float(j.attrib["y"])
        shape_pts = []
        if "shape" in j.attrib and j.attrib["shape"].strip():
            for tok in j.attrib["shape"].split():
                px, py = tok.split(",")
                shape_pts.append([round(float(px), 2), round(float(py), 2)])
        junctions[jid] = {
            "x": round(x, 2), "y": round(y, 2), "type": j.attrib["type"], "shape": shape_pts,
        }
        if jid in ("D1", "D2", "D3", "U1", "U2", "U3"):
            xs.append(x); ys.append(y)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))

    # Re-center coordinates around (0,0) for crisp Three.js camera precision
    for j in junctions.values():
        j["x"] = round(j["x"] - cx, 2)
        j["y"] = round(j["y"] - cy, 2)
        j["shape"] = [[round(p[0] - cx, 2), round(p[1] - cy, 2)] for p in j["shape"]]

    lanes = []
    edges_meta = {}
    for e in root.findall("edge"):
        eid = e.attrib["id"]
        if eid.startswith(":"):
            continue
        elanes = e.findall("lane")
        edges_meta[eid] = {"n_lanes": len(elanes), "to": e.attrib.get("to", ""), "from": e.attrib.get("from", "")}
        for ln in elanes:
            pts = []
            for tok in ln.attrib["shape"].split():
                px, py = tok.split(",")
                pts.append([round(float(px) - cx, 2), round(float(py) - cy, 2)])
            lanes.append({
                "id": ln.attrib["id"], "edge": eid, "width": float(ln.attrib.get("width", 3.5)),
                "length": float(ln.attrib["length"]), "pts": pts,
            })

    # Per-junction TL signal-head anchor points (stop line of each incoming approach)
    tl_heads = {}
    for jid in ("D1", "D2", "D3", "U1", "U2", "U3"):
        conns = sorted(root.findall(f'./connection[@tl="{jid}"]'), key=lambda c: int(c.attrib["linkIndex"]))
        heads = []
        for c in conns:
            fe = c.attrib["from"]
            fl = f"{fe}_{c.attrib['fromLane']}"
            ln_el = root.find(f'./edge[@id="{fe}"]/lane[@id="{fl}"]')
            if ln_el is None:
                continue
            pts = ln_el.attrib["shape"].split()
            ex, ey = pts[-1].split(",")
            heads.append([int(c.attrib["linkIndex"]), round(float(ex) - cx, 2), round(float(ey) - cy, 2)])
        tl_heads[jid] = heads

    geom = {
        "center": [round(cx, 2), round(cy, 2)],
        "junctions": junctions,
        "lanes": lanes,
        "edges": edges_meta,
        "tl_heads": tl_heads,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(geom, separators=(",", ":")), encoding="utf-8")
    return geom


def build_story_route(cfg: dict[str, Any], seed: int, out_path: Path) -> None:
    """25-min (1500 s) story: 0..300 offpeak -> 300..1140 morning peak -> 1140..1500 recovery."""
    segments = [
        (0, 300, 225, 225, 66),     # off-peak opening
        (300, 1140, 825, 300, 165), # morning peak (locked scale=0.75)
        (1140, 1500, 180, 180, 50), # recovery taper
    ]
    vtype_els = None
    all_vehs: list[tuple[float, ET.Element]] = []
    ctr = 0
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for idx, (t0, t1, nw, se, cr) in enumerate(segments):
            c = copy.deepcopy(cfg)
            sc = c["demand"]["scenarios"]["offpeak"]
            sc["arterial_nw_vph"] = nw
            sc["arterial_se_vph"] = se
            sc["cross_arm_vph"] = cr
            tp = Path(td) / f"seg{idx}.rou.xml"
            generate_scenario_file(c, "offpeak", seed + idx * 17, tp, duration_s=(t1 - t0))
            rt = ET.parse(tp).getroot()
            if vtype_els is None:
                vtype_els = list(rt.findall("vType"))
            for ve in rt.findall("vehicle"):
                d = float(ve.attrib["depart"]) + t0
                if d >= t1:
                    continue
                ve.attrib["id"] = f"s{idx}_{ctr}"
                ve.attrib["depart"] = f"{d:.2f}"
                ctr += 1
                all_vehs.append((d, ve))
    all_vehs.sort(key=lambda x: x[0])
    root = ET.Element("routes")
    for el in (vtype_els or []):
        root.append(el)
    for _, ve in all_vehs:
        root.append(ve)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def record_side(
    mode: str,
    route_path: Path,
    seed: int,
    cfg: dict[str, Any],
    specs: dict[str, Any],
    cx: float,
    cy: float,
    total_s: int,
    model_path: Optional[Path] = None,
) -> dict[str, Any]:
    j_ids = list(cfg["network"]["junction_ids"])
    j_lanes = {j: list(dict.fromkeys(l for m in range(8) for l in specs[j].mov_in_lanes[m])) for j in j_ids}
    all_lanes = list(dict.fromkeys(l for j in j_ids for l in j_lanes[j]))
    cmd = [
        "sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", str(route_path),
        "--seed", str(int(seed)), "--step-length", "1.0", "--lateral-resolution", "0",
        "--time-to-teleport", str(int(cfg["signal_timings"].get("time_to_teleport", 300))),
        "--no-warnings", "true", "--no-step-log", "true",
    ]
    traci.start(cmd)
    frames = []
    arrived_total = 0
    teleports_total = 0
    finished_waits = []
    peak_queue = 0
    peak_queue_t = 600
    try:
        vsc: dict[str, float] = {}
        if mode == "actuated":
            ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5)
            model = None
            tracker = None
        else:
            ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False)
            model = PPO.load(str(model_path), device="cpu")
            tracker = _SharedCycleTracker(specs, SensorFeed(None))

        last_cyc, last_cs, next_dec = 82.0, 0.0, 300
        veh_wait_last: dict[str, float] = {}

        for t in range(int(total_s)):
            if model is not None and tracker is not None and t >= next_dec:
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

            teleports_total += int(traci.simulation.getStartingTeleportNumber())
            arr_ids = traci.simulation.getArrivedIDList()
            for aid in arr_ids:
                arrived_total += 1
                if aid in veh_wait_last:
                    finished_waits.append(veh_wait_last.pop(aid))

            vids = traci.vehicle.getIDList()
            vehs = []
            stopped_now = 0
            for vid in vids:
                w = float(traci.vehicle.getAccumulatedWaitingTime(vid))
                veh_wait_last[vid] = w
                px, py = traci.vehicle.getPosition(vid)
                ang = float(traci.vehicle.getAngle(vid))
                vt = TYPE_TO_CODE.get(traci.vehicle.getTypeID(vid), 0)
                if float(traci.vehicle.getSpeed(vid)) < 0.1:
                    stopped_now += 1
                # Compact tuple: [x, y, heading_deg, type_code, wait_s]
                vehs.append([round(px - cx, 1), round(py - cy, 1), round(ang, 1), vt, round(w, 0)])

            pend = len(traci.simulation.getPendingVehicles())
            j_qs = {}
            for j in j_ids:
                j_qs[j] = sum(int(traci.lane.getLastStepHaltingNumber(l)) for l in j_lanes[j])
            if stopped_now > peak_queue:
                peak_queue = stopped_now
                peak_queue_t = t

            avg_w = float(np.mean(finished_waits)) if finished_waits else 0.0
            frames.append({
                "t": t,
                "v": vehs,
                "tl": {j: sm[j] for j in j_ids},
                "jq": j_qs,
                "aw": round(avg_w, 1),
                "cw": stopped_now,
                "thru": arrived_total,
                "stuck": teleports_total + pend,
            })
    finally:
        traci.close()

    return {"mode": mode, "frames": frames, "peak_queue": peak_queue, "peak_queue_t": peak_queue_t}


def pick_median_morning_seed() -> tuple[int, str]:
    """Select the Stage 4 morning-peak seed whose AI improvement is closest to the mean (NO cherry-picking!)."""
    s4_csv = ROOT / "results" / "chandigarh_3x2" / "stage4" / "stage4_final_runs.csv"
    if not s4_csv.exists():
        return (750113, "Fallback Stage 2b seed 750113 (Stage 4 CSV not present yet)")
    df = pd.read_csv(s4_csv)
    c = df[(df["suite"] == "clean") & (df["scenario"] == "morning")]
    act = c[c["controller"] == "actuated_dual_ring"][["seed", "backlog_incl_delay_s"]]
    ai = c[c["group"] == "shared_stage_d_3seed"].groupby("seed")["backlog_incl_delay_s"].mean().reset_index()
    m = act.merge(ai, on="seed", suffixes=("_act", "_ai"))
    m["diff"] = m["backlog_incl_delay_s_ai"] - m["backlog_incl_delay_s_act"]
    mean_d = float(m["diff"].mean())
    m["dist"] = (m["diff"] - mean_d).abs()
    best = m.sort_values("dist").iloc[0]
    seed = int(best["seed"])
    reason = f"Stage 4 morning seed {seed}: AI diff {best['diff']:.2f} s vs mean morning diff {mean_d:.2f} s (closest to mean — not cherry-picked)"
    return seed, reason


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-s", type=int, default=1500)
    parser.add_argument("--ai-model", type=str, default=str(ROOT / "results" / "chandigarh_3x2" / "stage2b" / "stage_d_shared" / "seed_740000" / "best_stage_d_shared.zip"))
    args = parser.parse_args()

    out_dir = ROOT / "demo" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))

    if args.seed > 0:
        seed = int(args.seed)
        reason = f"User-specified seed {seed}"
    else:
        seed, reason = pick_median_morning_seed()
    print(f"[Demo Export] Selected seed: {reason}", flush=True)

    geom = export_network_geometry(ROOT / cfg["network"]["net_file"], out_dir / "network_geom.json")
    cx, cy = geom["center"]

    rp = out_dir / f"story_morning_s{seed}.rou.xml"
    build_story_route(cfg, seed, rp)
    print(f"[Demo Export] Recording actuated ({args.total_s} s)...", flush=True)
    act = record_side("actuated", rp, seed, cfg, specs, cx, cy, args.total_s)
    print(f"[Demo Export] Recording shared_ai ({args.total_s} s)...", flush=True)
    ai = record_side("shared_ai", rp, seed, cfg, specs, cx, cy, args.total_s, model_path=Path(args.ai_model))

    payload = {
        "claim_label": CLAIM_LABEL,
        "seed": seed,
        "seed_reason": reason,
        "total_s": args.total_s,
        "key_moments": {
            "offpeak_start": 0,
            "peak_start": 300,
            "jam_peak": int(act["peak_queue_t"]),
            "recovery": 1140,
        },
        "actuated_frames": act["frames"],
        "ai_frames": ai["frames"],
    }
    rp_json = out_dir / "replay.json"
    rp_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    mb = rp_json.stat().st_size / (1024 * 1024)
    print(f"[Demo Export] Saved {rp_json} ({mb:.2f} MB), jam_peak={act['peak_queue_t']}s (act peak_q={act['peak_queue']}, ai peak_q={ai['peak_queue']})", flush=True)


if __name__ == "__main__":
    main()
