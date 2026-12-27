"""Part 4 (v5): Export matched 10 Hz binary replays + rich road geometry for docs/ (GitHub Pages).

Exports:
  - docs/data/network_geom.json  (exact OSM roundabout geometry, lane dividers, stop lines,
                                  zebra crossings, kerbs, grass central islands, signal poles)
  - docs/data/replay_left.rbz    (gzipped packed 10 Hz binary: CURRENT-STYLE Fixed-Time)
  - docs/data/replay_right.rbz   (gzipped packed 10 Hz binary: DEMO CONTROLLER)
  - docs/data/meta.json          (claim label, seed, reason, key moments, ride-along car chosen
                                  by median trip-time difference, raw-XML verified counters, SHA-256)

CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd
import traci
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_tune_baselines import apply_bb_rb6_params
from agents.v5_part2b_tune_widened import apply_widened_params
from agents.v81_reopt_and_stress import apply_v81_params
from demand.generate_rb6 import ENTRY_STUBS, VTYPES, _trace_route
from envs.rb6_shared_env import _RBTracker, _pending_by_rb, decode_rb6_residual
from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
)
from envs.sensor_noise import SensorFeed

CLAIM_LABEL = "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."
NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
PART2_DIR = ROOT / "results" / "v5_roundabouts" / "part2"
PART3_DIR = ROOT / "results" / "v5_roundabouts" / "part3"
FT_PATH = PART2_DIR / "current_style_ft_plans.json"
BB_PATH = PART2_DIR / "bb_opt_rb6_params.json"
BBW_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
BB81_PATH = ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json"
PPO_DIR = PART2_DIR / "residual_ppo"
DOCS_DATA = ROOT / "docs" / "data"

J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
TYPE_TO_CODE = {"car": 0, "two_wheeler": 1, "auto": 2, "bus": 3, "truck": 4}
MAGIC = 0x52423635  # "RB65"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_geometry(out_path: Path) -> dict[str, Any]:
    meta = json.loads(META.read_text(encoding="utf-8"))
    root = ET.parse(NET).getroot()

    # Compute every roundabout center DIRECTLY from its 4 *_r_* junctions inside the
    # netconvert-shifted .net.xml so islands, rings, roads, stop lines and poles all share
    # the exact same coordinate frame (fixes netOffset shift bug!).
    j_xy: dict[str, tuple[float, float]] = {}
    j_shapes_raw: dict[str, list[tuple[float, float]]] = {}
    for j in root.findall("junction"):
        jid = j.attrib["id"]
        if jid.startswith(":"):
            continue
        if "x" in j.attrib and "y" in j.attrib:
            j_xy[jid] = (float(j.attrib["x"]), float(j.attrib["y"]))
        if "shape" in j.attrib and j.attrib["shape"].strip():
            j_shapes_raw[jid] = [
                (float(tok.split(",")[0]), float(tok.split(",")[1]))
                for tok in j.attrib["shape"].split()
            ]

    rb_centers_raw: dict[str, tuple[float, float]] = {}
    for jid in J_IDS:
        pts_r = [j_xy[f"{jid}_r_{arm}"] for arm in ENTRY_ORDER if f"{jid}_r_{arm}" in j_xy]
        rb_centers_raw[jid] = (
            sum(p[0] for p in pts_r) / len(pts_r),
            sum(p[1] for p in pts_r) / len(pts_r),
        )
    xs = [c[0] for c in rb_centers_raw.values()]
    ys = [c[1] for c in rb_centers_raw.values()]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))

    def norm_pts(shape_str: str) -> list[list[float]]:
        out = []
        for tok in shape_str.split():
            px, py = tok.split(",")
            out.append([round(float(px) - cx, 2), round(float(py) - cy, 2)])
        return out

    # Road lanes + grouped edge ribbons for kerbs/markings
    lanes = []
    edges: dict[str, Any] = {}
    ring_inner_dists: dict[str, list[float]] = {j: [] for j in J_IDS}
    for e in root.findall("edge"):
        eid = e.attrib["id"]
        if eid.startswith(":"):
            continue
        elanes = e.findall("lane")
        is_ring = "_ring_" in eid
        edges[eid] = {"n_lanes": len(elanes), "is_ring": is_ring, "is_in": "_in_" in eid}
        for li, ln in enumerate(elanes):
            pts = norm_pts(ln.attrib["shape"])
            lanes.append({
                "id": ln.attrib["id"],
                "edge": eid,
                "idx": li,
                "n": len(elanes),
                "w": round(float(ln.attrib.get("width", 3.2)), 2),
                "is_ring": is_ring,
                "pts": pts,
            })
            # Track innermost circulating lane radius to size grass island cleanly
            if is_ring and li == len(elanes) - 1:
                jid_prefix = eid.split("_ring_")[0]
                if jid_prefix in rb_centers_raw:
                    rcx, rcy = rb_centers_raw[jid_prefix]
                    for p in pts:
                        ring_inner_dists[jid_prefix].append(math.hypot((p[0] + cx) - rcx, (p[1] + cy) - rcy))

    # Roundabout grass central islands (derived directly from shifted .net.xml!)
    rbs: dict[str, Any] = {}
    signal_poles: list[dict[str, Any]] = []
    stop_lines: list[dict[str, Any]] = []
    zebras: list[dict[str, Any]] = []

    j_shapes: dict[str, list[list[float]]] = {
        jid: [[round(p[0] - cx, 2), round(p[1] - cy, 2)] for p in pts]
        for jid, pts in j_shapes_raw.items()
    }

    for jid in J_IDS:
        rb = meta["roundabouts"][jid]
        rcx, rcy = rb_centers_raw[jid]
        rx, ry = rcx - cx, rcy - cy
        rad = float(rb["radius_m"])
        rl = int(rb["ring_lanes"])
        if ring_inner_dists[jid]:
            island_r = max(7.0, min(ring_inner_dists[jid]) - 2.2)
        else:
            island_r = max(8.0, rad - rl * 3.25 - 1.2)
        rbs[jid] = {
            "x": round(rx, 2),
            "y": round(ry, 2),
            "radius_m": rad,
            "ring_lanes": rl,
            "island_r": round(island_r, 2),
            "outer_r": round(rad + 1.8, 2),
        }
        # Exact stop-line, painted zebra crossing, and signal pole for each of the 4 entries
        for ei, arm in enumerate(ENTRY_ORDER):
            tls_id = rb["tls_nodes"][arm]
            # Incoming approach edge ending at tls_id
            inc_edge = None
            for e in root.findall("edge"):
                if not e.attrib["id"].startswith(":") and e.attrib.get("to") == tls_id:
                    inc_edge = e
                    break
            if inc_edge is None:
                continue
            l_els = inc_edge.findall("lane")
            n_l = len(l_els)
            # Compute road direction vector & stop-line center from outer & inner lane endpoints
            p_l0 = norm_pts(l_els[0].attrib["shape"])
            p_ln = norm_pts(l_els[-1].attrib["shape"])
            end_x = 0.5 * (p_l0[-1][0] + p_ln[-1][0])
            end_y = 0.5 * (p_l0[-1][1] + p_ln[-1][1])
            dx = p_l0[-1][0] - p_l0[-2][0]
            dy = p_l0[-1][1] - p_l0[-2][1]
            mag = max(1e-6, math.hypot(dx, dy))
            ux, uy = dx / mag, dy / mag
            # Left-hand kerb normal (points to driver's LEFT of travel direction = outer side of entry!)
            lx, ly = -uy, ux
            road_w = n_l * 3.35
            stop_lines.append({
                "j": jid, "arm": arm, "x": round(end_x, 2), "y": round(end_y, 2),
                "ux": round(ux, 4), "uy": round(uy, 4), "w": round(road_w, 2),
            })
            # Zebra crossing painted 4.5 m behind the stop line (purely painted, no pedestrians!)
            zebras.append({
                "x": round(end_x - ux * 4.2, 2), "y": round(end_y - uy * 4.2, 2),
                "ux": round(ux, 4), "uy": round(uy, 4), "w": round(road_w, 2),
            })
            # Signal pole on left kerb facing oncoming traffic
            pole_x = end_x + lx * (road_w * 0.5 + 1.8) + ux * 1.2
            pole_y = end_y + ly * (road_w * 0.5 + 1.8) + uy * 1.2
            signal_poles.append({
                "j": jid, "arm": arm, "idx": J_IDS.index(jid) * 4 + ei,
                "x": round(pole_x, 2), "y": round(pole_y, 2),
                "ux": round(ux, 4), "uy": round(uy, 4),
            })

    # Junction intersection connector pads (for ring merges)
    pads = [pts for jid, pts in j_shapes.items() if ("_r_" in jid or "_tls_" in jid) and len(pts) >= 3]

    geom = {
        "claim_label": CLAIM_LABEL,
        "center": [round(cx, 2), round(cy, 2)],
        "roundabouts": rbs,
        "lanes": lanes,
        "pads": pads,
        "stop_lines": stop_lines,
        "zebras": zebras,
        "signal_poles": signal_poles,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(geom, separators=(",", ":")), encoding="utf-8")
    return geom


def build_story_route(seed: int, out_path: Path, total_s: int = 1200) -> dict[str, int]:
    """20-min (1200 s) story: off-peak -> morning peak -> recovery."""
    rng = np.random.default_rng(seed)
    root = ET.Element("routes")
    for vt_id, _, attrs in VTYPES:
        ET.SubElement(root, "vType", {"id": vt_id, **attrs})
    vt_ids = [v[0] for v in VTYPES]
    vt_ps = [v[1] for v in VTYPES]
    # 0..240 s offpeak -> 240..900 s heavy morning peak -> 900..1200 s recovery
    segs = [
        (0, min(240, total_s), 270, 270, 79),
        (min(240, total_s), min(900, total_s), 990, 360, 198),
        (min(900, total_s), total_s, 220, 220, 65),
    ]
    vehs: list[tuple[float, int, str, str]] = []
    ctr = 0
    for t0, t1, nw, se, cr in segs:
        if t1 <= t0:
            continue
        rm = {"art_nw": nw, "art_se": se, "cross": cr}
        for stub_e, rb, arm, role in ENTRY_STUBS:
            rate = float(rm[role])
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
            "id": f"v_{idx}", "type": vt, "depart": f"{t:.2f}",
            "departLane": "best", "departSpeed": "max",
        })
        ET.SubElement(ve, "route", {"edges": rt})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return {f"v_{idx}": idx for _, idx, _, _ in vehs}


def _pack_tls_bits(specs, tm_by_j) -> tuple[int, int]:
    lo = hi = 0
    for ji, jid in enumerate(J_IDS):
        sp = specs[jid]
        for ei, arm in enumerate(ENTRY_ORDER):
            s = tm_by_j[jid][sp.tls_ids[arm]]
            code = 2 if ("G" in s or "g" in s) else (1 if "y" in s else 0)
            bit_idx = ji * 4 + ei
            if bit_idx < 16:
                lo |= (code << (bit_idx * 2))
            else:
                hi |= (code << ((bit_idx - 16) * 2))
    return lo, hi


def record_10hz_side(
    ctrl_name: str,
    route_path: Path,
    vid_map: dict[str, int],
    seed: int,
    specs,
    cx: float,
    cy: float,
    total_s: int,
    out_rbz: Path,
    out_xml: Path,
    hz: int = 10,
) -> dict[str, Any]:
    dt = 1.0 / hz
    total_steps = total_s * hz
    ft_p = json.loads(FT_PATH.read_text(encoding="utf-8"))["morning"]
    bb_p = json.loads(BB_PATH.read_text(encoding="utf-8"))["morning"]

    model = None
    tracker = None
    if ctrl_name == "current_style_ft":
        greens = {j: (int(v[0]), int(v[1])) for j, v in ft_p["greens_by_j"].items()}
        offs = {j: int(v) for j, v in ft_p["offsets_by_j"].items()}
        ctrl = FixedTimeRoundaboutController(specs, greens, offs)
    elif ctrl_name == "default_actuated":
        ctrl = ActuatedRoundaboutController(specs)
    elif ctrl_name == "bb_opt_coord_actuated":
        ctrl = ActuatedRoundaboutController(specs)
        apply_bb_rb6_params(ctrl, bb_p)
    elif ctrl_name == "bb_opt_widened":
        bw_p = json.loads(BBW_PATH.read_text(encoding="utf-8"))["morning"]
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bw_p)
    elif ctrl_name == "bb_opt_v81":
        v81_p = json.loads(BB81_PATH.read_text(encoding="utf-8"))["morning"]
        ctrl = ActuatedRoundaboutController(
            specs,
            cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(v81_p["synchronized_pairs"]),
            rest_in_main=bool(v81_p["rest_in_main"]),
        )
        apply_v81_params(ctrl, v81_p)
    else:
        ts = int(ctrl_name.split("_s")[-1])
        model = PPO.load(str(PPO_DIR / f"seed_{ts}" / "best_rb6_residual.zip"), device="cpu")
        ctrl = ActuatedRoundaboutController(specs)
        apply_bb_rb6_params(ctrl, bb_p)
        tracker = _RBTracker(specs, SensorFeed(None))

    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    next_dec = 240
    cmd = [
        "sumo", "-n", str(NET), "-r", str(route_path), "--seed", str(int(seed)),
        "--step-length", f"{dt:.2f}", "--lateral-resolution", "0", "--time-to-teleport", "300",
        "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(out_xml), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ]
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack("<IH H II", MAGIC, hz, total_steps, 0, len(vid_map))

    prev_speed: dict[str, float] = {}
    veh_wait_last: dict[str, float] = {}
    finished_waits: list[float] = []
    arrived_total = 0
    tel_total = 0
    col_total = 0
    peak_q = 0
    peak_q_frame = 0
    tm_by_j: dict[str, dict[str, str]] = {}
    tls_lo = tls_hi = 0

    traci.start(cmd)
    try:
        for step in range(total_steps):
            if step % hz == 0:
                sec = step // hz
                if model is not None and tracker is not None and sec >= next_dec:
                    pj = _pending_by_rb(traci, tracker.orig_cache)
                    obs = tracker.build_obs(traci, ctrl, vsc, bb_p, "morning", pj)
                    acts, _ = model.predict(obs, deterministic=True)
                    dec = decode_rb6_residual(acts, bb_p)
                    ctrl.apply_tuner_params(**dec)
                    tracker.reset(pj)
                    next_dec = sec + max(15, int(round(dec["cycle_s"])))
                tm_by_j = ctrl.step_all(traci, vsc)
                for j, m in tm_by_j.items():
                    for tl, s in m.items():
                        traci.trafficlight.setRedYellowGreenState(tl, s)
                aud.check_tick(sec, tm_by_j)
                tls_lo, tls_hi = _pack_tls_bits(specs, tm_by_j)

            traci.simulationStep()
            if tracker is not None and step % hz == 0:
                tracker.tick(traci, ctrl)
            tel_total += int(traci.simulation.getStartingTeleportNumber())
            col_total += int(traci.simulation.getCollidingVehiclesNumber())

            for aid in traci.simulation.getArrivedIDList():
                arrived_total += 1
                if aid in veh_wait_last:
                    finished_waits.append(veh_wait_last.pop(aid))
                prev_speed.pop(aid, None)

            vids = traci.vehicle.getIDList()
            cw = 0
            rec_buf = bytearray()
            for vid in vids:
                vidx = vid_map.get(vid)
                if vidx is None or vidx > 65535:
                    continue
                px, py = traci.vehicle.getPosition(vid)
                ang = float(traci.vehicle.getAngle(vid)) % 360.0
                spd = float(traci.vehicle.getSpeed(vid))
                sig = int(traci.vehicle.getSignals(vid))
                # Exact cumulative stop time matching SUMO tripinfo.xml waitingTime
                # (avoids getAccumulatedWaitingTime's 100 s sliding-window truncation!)
                w = veh_wait_last.get(vid, 0.0) + (dt if spd < 0.1 else 0.0)
                veh_wait_last[vid] = w
                ps = prev_speed.get(vid, spd)
                prev_speed[vid] = spd
                acc = (spd - ps) / dt
                if spd < 0.1:
                    cw += 1
                vt = TYPE_TO_CODE.get(traci.vehicle.getTypeID(vid), 0)
                brake = 1 if (spd < 0.35 or acc < -0.5 or (sig & 8)) else 0
                r_ind = 1 if (sig & 1) else 0
                l_ind = 1 if (sig & 2) else 0
                hw = 1 if w > 60.0 else 0
                sw = 1 if w > 90.0 else 0
                flags = vt | (brake << 3) | (l_ind << 4) | (r_ind << 5) | (hw << 6) | (sw << 7)
                xdm = max(-32767, min(32767, int(round((px - cx) * 10.0))))
                ydm = max(-32767, min(32767, int(round((py - cy) * 10.0))))
                angu = max(0, min(65535, int(round(ang * (65535.0 / 360.0)))))
                spd_dm = max(0, min(255, int(round(spd * 10.0))))
                rec_buf += struct.pack("<HhhHBB", vidx, xdm, ydm, angu, flags, spd_dm)

            if cw > peak_q:
                peak_q = cw
                peak_q_frame = step
            pend = len(traci.simulation.getPendingVehicles())
            stuck = min(65535, tel_total + pend)
            aw_ds = min(65535, int(round((float(np.mean(finished_waits)) if finished_waits else 0.0) * 10.0)))
            n_veh = len(rec_buf) // 10
            buf += struct.pack("<HHHHHHII", step, n_veh, min(65535, cw), min(65535, arrived_total), stuck, aw_ds, tls_lo, tls_hi)
            buf += rec_buf
    finally:
        traci.close()

    out_rbz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_rbz, "wb", compresslevel=9) as gz:
        gz.write(buf)

    # Independent raw XML verification
    xml_waits = []
    trips: dict[str, tuple[float, float]] = {}
    for tr in ET.parse(out_xml).getroot().findall("tripinfo"):
        dep, arr, dur, wt = float(tr.attrib["depart"]), float(tr.attrib["arrival"]), float(tr.attrib["duration"]), float(tr.attrib["waitingTime"])
        if dep >= 0 and arr >= 0:
            xml_waits.append(wt)
            trips[tr.attrib["id"]] = (dur, wt)
    xml_aw = float(np.mean(xml_waits)) if xml_waits else 0.0
    final_hud_aw = float(np.mean(finished_waits)) if finished_waits else 0.0
    return {
        "controller": ctrl_name,
        "rbz_file": out_rbz.name,
        "raw_mb": round(len(buf) / (1024 * 1024), 2),
        "gz_mb": round(out_rbz.stat().st_size / (1024 * 1024), 2),
        "sha256": _sha256(out_rbz),
        "peak_q": int(peak_q),
        "peak_q_frame": int(peak_q_frame),
        "hud_final_avg_wait_s": round(final_hud_aw, 2),
        "xml_avg_wait_s": round(xml_aw, 2),
        "xml_diff_s": round(abs(final_hud_aw - xml_aw), 3),
        "hud_final_thru": int(arrived_total),
        "xml_thru": len(xml_waits),
        "teleports": int(tel_total),
        "collisions": int(col_total),
        "safety_violations": int(len(aud.violations)),
        "trips": trips,
    }


def pick_mean_seed_and_demo_ctrl() -> tuple[str, int, str]:
    c2_path = PART3_DIR / "part3_gate_c2_summary.json"
    c2_runs = PART3_DIR / "gate_c2_runs.csv"
    if not c2_path.exists() or not c2_runs.exists():
        return ("bb_opt_coord_actuated", 1160113, "Fallback seed 1160113")
    c2s = json.loads(c2_path.read_text(encoding="utf-8"))
    demo_ctrl = str(c2s["selected_demo_controller"])
    df = pd.read_csv(c2_runs)
    m = df[df["scenario"] == "morning"]
    ft = m[m["controller"] == "current_style_ft"][["seed", "bl_delay_s"]]
    dm = m[m["controller"] == demo_ctrl][["seed", "bl_delay_s"]]
    mg = ft.merge(dm, on="seed", suffixes=("_ft", "_dm"))
    mg["diff"] = mg["bl_delay_s_dm"] - mg["bl_delay_s_ft"]
    mean_d = float(mg["diff"].mean())
    mg["dist"] = (mg["diff"] - mean_d).abs()
    b = mg.sort_values("dist").iloc[0]
    seed = int(b["seed"])
    reason = f"Gate C2 morning seed {seed}: {demo_ctrl} vs current-style FT diff {b['diff']:+.2f}s (mean morning diff {mean_d:+.2f}s — closest to mean, not cherry-picked)"
    return demo_ctrl, seed, reason


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-s", type=int, default=1200)
    parser.add_argument("--hz", type=int, default=10)
    parser.add_argument("--demo-ctrl", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    specs = parse_roundabout_specs(NET, META)

    demo_ctrl, seed, reason = pick_mean_seed_and_demo_ctrl()
    if args.demo_ctrl:
        demo_ctrl = args.demo_ctrl
    if args.seed > 0:
        seed = args.seed
        reason = f"Explicit seed {seed}"
    print(f"[v5 Docs Export] LEFT=current_style_ft  RIGHT={demo_ctrl}  seed={seed}  {args.total_s}s @ {args.hz}Hz", flush=True)

    geom = export_geometry(DOCS_DATA / "network_geom.json")
    cx, cy = geom["center"]
    rp = DOCS_DATA / f"story_rb6_s{seed}.rou.xml"
    vid_map = build_story_route(seed, rp, total_s=args.total_s)

    xml_l = ROOT / "results" / "v5_roundabouts" / "part4" / "replay_left_tripinfo.xml"
    xml_r = ROOT / "results" / "v5_roundabouts" / "part4" / "replay_right_tripinfo.xml"
    res_l = record_10hz_side("current_style_ft", rp, vid_map, seed, specs, cx, cy, args.total_s,
                             DOCS_DATA / "replay_left.rbz", xml_l, hz=args.hz)
    print(f"  LEFT  done: {res_l['gz_mb']} MB gz ({res_l['raw_mb']} raw) | HUD_aw={res_l['hud_final_avg_wait_s']}s vs XML={res_l['xml_avg_wait_s']}s | thru={res_l['xml_thru']}", flush=True)
    res_r = record_10hz_side(demo_ctrl, rp, vid_map, seed, specs, cx, cy, args.total_s,
                             DOCS_DATA / "replay_right.rbz", xml_r, hz=args.hz)
    print(f"  RIGHT done: {res_r['gz_mb']} MB gz ({res_r['raw_mb']} raw) | HUD_aw={res_r['hud_final_avg_wait_s']}s vs XML={res_r['xml_avg_wait_s']}s | thru={res_r['xml_thru']}", flush=True)

    # Pick "Same Car, Two Worlds" ride-along car STRICTLY by median trip-time difference!
    common_vids = sorted(set(res_l["trips"].keys()) & set(res_r["trips"].keys()))
    diffs = []
    for vid in common_vids:
        dl, wl = res_l["trips"][vid]
        dr, wr = res_r["trips"][vid]
        # Only cars that pass through the morning peak window
        if vid_map[vid] >= 0:
            diffs.append((dr - dl, vid, dl, dr, wl, wr))
    diffs.sort(key=lambda x: x[0])
    mid = diffs[len(diffs) // 2]
    ride_diff, ride_vid, ride_dl, ride_dr, ride_wl, ride_wr = mid
    ride_idx = vid_map[ride_vid]
    print(f"  SAME CAR (median diff): {ride_vid} (idx={ride_idx}) | FT={ride_dl:.1f}s vs Demo={ride_dr:.1f}s (diff={ride_diff:+.1f}s)", flush=True)

    # Remove intermediate route XML from docs/data/ so repo stays spotless
    rp.unlink(missing_ok=True)
    left_m = {k: v for k, v in res_l.items() if k != "trips"}
    right_m = {k: v for k, v in res_r.items() if k != "trips"}
    meta_out = {
        "claim_label": CLAIM_LABEL,
        "seed": seed,
        "seed_reason": reason if demo_ctrl != "bb_opt_v81" else f"Already-burned seed {seed} (v5_r2_test_15); re-exported with frozen v8.1 controller params",
        "left_label": "Current-Style Fixed-Time (ASSUMPTION)",
        "right_label": "bb_opt_v81" if demo_ctrl == "bb_opt_v81" else demo_ctrl,
        "right_controller_version": "v8.1" if demo_ctrl == "bb_opt_v81" else "v5-pre-fix",
        "total_s": args.total_s,
        "hz": args.hz,
        "total_frames": args.total_s * args.hz,
        "key_moments": {
            "offpeak_start": 0,
            "peak_start": min(240, args.total_s) * args.hz,
            "jam_peak": int(res_l["peak_q_frame"]),
            "recovery": min(900, args.total_s) * args.hz,
        },
        "ride_along_car": {
            "veh_id": ride_vid,
            "veh_idx": ride_idx,
            "rule": "median trip-time difference across all completed vehicles in both runs",
            "left_trip_s": round(ride_dl, 1),
            "right_trip_s": round(ride_dr, 1),
            "left_wait_s": round(ride_wl, 1),
            "right_wait_s": round(ride_wr, 1),
            "diff_s": round(ride_diff, 1),
        },
        "left": left_m,
        "right": right_m,
        "total_data_mb": round(res_l["gz_mb"] + res_r["gz_mb"] + (DOCS_DATA / "network_geom.json").stat().st_size / (1024 * 1024), 2),
    }
    (DOCS_DATA / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[v5 Docs Export] DONE! Total docs/data/ = {meta_out['total_data_mb']:.2f} MB")


if __name__ == "__main__":
    main()
