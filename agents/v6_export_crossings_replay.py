"""Round 5 Part 2: Export matched 10 Hz replays + geometry for the v4 4-phase crossing hero tab.

Exports to docs/data/:
  - x_geom.json             (real OSM 3x2 crossing geometry, lanes, pads, stop lines, zebras, signal poles)
  - x_{sc}_left.rbz         (gzipped 10 Hz binary: ft_best_val, ASSUMPTION)
  - x_{sc}_right.rbz        (gzipped 10 Hz binary: optimised adaptive control, optA_m6_180 max-safety mode)
  - x_meta.json             (scenario metadata, mean-gain seed selection, median-diff ride-along car,
                             raw-XML verified counters, SHA-256 hashes)

Same packed RB65 binary format as v5 roundabouts so docs/index.html renders both tabs identically!
Signal bit mapping (24 slots = 6 junctions x 4 approaches [NW, SE, NE, SW]):
  Each slot reflects the straight+left approach state (G=2, y=1, r=0) for that approach's signal head.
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
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd
import traci

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v6_part1_gate_x2 import DualRingFixedTimeGridController
from agents.stage3_robustness import MINOR_6, _make_cfg
from agents.stage3b_diagnostics_and_bbopt import _apply_bb_params
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    CoordinatedActuatedGridController,
    FixedTimeGridController,
    GridSafetyAuditor,
    IN_APPROACH_DIR,
    load_grid_config,
    parse_grid_network_specs,
)

CLAIM_LABEL = (
    "Chandigarh-style simulation using real road geometry; demand level is a simulation setting, "
    "not measured in Chandigarh; traffic and the current-style signal plan NOT validated against real data."
)
J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
APPROACH_ORDER = ("NW", "SE", "NE", "SW")
# Map approach direction heading INTO junction to movement index for straight+left head
APPROACH_TO_MOV = {"NW": 0, "SE": 1, "NE": 4, "SW": 5}
TYPE_TO_CODE = {"car": 0, "two_wheeler": 1, "auto": 2, "bus": 3, "truck": 4}
MAGIC = 0x52423635  # "RB65"

DOCS_DATA = ROOT / "docs" / "data"
FT_PATH = ROOT / "results" / "v6_round5" / "dr_ft_best_val_plans.json"
BB_PATH = ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json"
R5_RUNS_CSV = ROOT / "results" / "v6_round5" / "cache_fresh_1h.csv"
NET = ROOT / "network" / "chandigarh_3x2" / "chandigarh_3x2.net.xml"
OUT_AUDIT = ROOT / "results" / "v6_round5" / "docs_export"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_crossing_geometry(out_path: Path) -> dict[str, Any]:
    root = ET.parse(NET).getroot()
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
    xs = [j_xy[j][0] for j in J_IDS]
    ys = [j_xy[j][1] for j in J_IDS]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))

    def norm_pts(shape_str: str) -> list[list[float]]:
        out = []
        for tok in shape_str.split():
            px, py = tok.split(",")
            out.append([round(float(px) - cx, 2), round(float(py) - cy, 2)])
        return out

    lanes = []
    inc_edges_by_j: dict[str, dict[str, ET.Element]] = {j: {} for j in J_IDS}
    for e in root.findall("edge"):
        eid = e.attrib["id"]
        if eid.startswith(":"):
            continue
        to_j = e.attrib.get("to", "")
        if to_j in IN_APPROACH_DIR and eid in IN_APPROACH_DIR[to_j]:
            inc_edges_by_j[to_j][IN_APPROACH_DIR[to_j][eid]] = e
        elanes = e.findall("lane")
        for li, ln in enumerate(elanes):
            lanes.append({
                "id": ln.attrib["id"],
                "edge": eid,
                "idx": li,
                "n": len(elanes),
                "w": round(float(ln.attrib.get("width", 3.2)), 2),
                "is_ring": False,
                "pts": norm_pts(ln.attrib["shape"]),
            })

    junctions: dict[str, Any] = {}
    stop_lines: list[dict[str, Any]] = []
    zebras: list[dict[str, Any]] = []
    signal_poles: list[dict[str, Any]] = []
    pads = [
        [[round(p[0] - cx, 2), round(p[1] - cy, 2)] for p in j_shapes_raw[j]]
        for j in J_IDS if j in j_shapes_raw and len(j_shapes_raw[j]) >= 3
    ]

    for ji, jid in enumerate(J_IDS):
        jx, jy = j_xy[jid]
        junctions[jid] = {"x": round(jx - cx, 2), "y": round(jy - cy, 2), "island_r": 0, "outer_r": 24}
        for ei, app in enumerate(APPROACH_ORDER):
            inc_edge = inc_edges_by_j[jid].get(app)
            if inc_edge is None:
                continue
            l_els = inc_edge.findall("lane")
            n_l = len(l_els)
            p_l0 = norm_pts(l_els[0].attrib["shape"])
            p_ln = norm_pts(l_els[-1].attrib["shape"])
            end_x = 0.5 * (p_l0[-1][0] + p_ln[-1][0])
            end_y = 0.5 * (p_l0[-1][1] + p_ln[-1][1])
            dx = p_l0[-1][0] - p_l0[-2][0]
            dy = p_l0[-1][1] - p_l0[-2][1]
            mag = max(1e-6, math.hypot(dx, dy))
            ux, uy = dx / mag, dy / mag
            lx, ly = -uy, ux  # left kerb normal (left-hand traffic)
            road_w = n_l * 3.35
            stop_lines.append({
                "j": jid, "arm": app, "x": round(end_x, 2), "y": round(end_y, 2),
                "ux": round(ux, 4), "uy": round(uy, 4), "w": round(road_w, 2),
            })
            zebras.append({
                "x": round(end_x - ux * 4.2, 2), "y": round(end_y - uy * 4.2, 2),
                "ux": round(ux, 4), "uy": round(uy, 4), "w": round(road_w, 2),
            })
            pole_x = end_x + lx * (road_w * 0.5 + 1.8) + ux * 1.2
            pole_y = end_y + ly * (road_w * 0.5 + 1.8) + uy * 1.2
            signal_poles.append({
                "j": jid, "arm": app, "idx": ji * 4 + ei,
                "x": round(pole_x, 2), "y": round(pole_y, 2),
                "ux": round(ux, 4), "uy": round(uy, 4),
            })

    geom = {
        "claim_label": CLAIM_LABEL,
        "kind": "crossings_4phase",
        "center": [round(cx, 2), round(cy, 2)],
        "roundabouts": junctions,  # reused key so close-up camera works uniformly!
        "lanes": lanes,
        "pads": pads,
        "stop_lines": stop_lines,
        "zebras": zebras,
        "signal_poles": signal_poles,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(geom, separators=(",", ":")), encoding="utf-8")
    return geom


def _pack_crossing_tls_bits(specs, sm_by_j: dict[str, str]) -> tuple[int, int]:
    lo = hi = 0
    for ji, jid in enumerate(J_IDS):
        sp = specs[jid]
        st_str = sm_by_j[jid]
        for ei, app in enumerate(APPROACH_ORDER):
            m_idx = APPROACH_TO_MOV[app]
            chars = [st_str[li] for li in sp.mov_links[m_idx]]
            code = 2 if any(c in ("G", "g") for c in chars) else (1 if "y" in chars else 0)
            bit_idx = ji * 4 + ei
            if bit_idx < 16:
                lo |= (code << (bit_idx * 2))
            else:
                hi |= (code << ((bit_idx - 16) * 2))
    return lo, hi


def _pick_mean_seed(scenario: str) -> tuple[int, str]:
    df = pd.read_csv(R5_RUNS_CSV)
    sub = df[df["tag"] == f"normal_{scenario}"]
    ft = sub[sub["controller"] == "dr_ft"][["seed", "bl_delay_s"]]
    bb = sub[(sub["controller"] == "bb_opt") & (sub["safety_mode"] == "optA_m6_180")][["seed", "bl_delay_s"]]
    mg = ft.merge(bb, on="seed", suffixes=("_ft", "_bb"))
    mg["delta"] = mg["bl_delay_s_bb"] - mg["bl_delay_s_ft"]
    mean_d = float(mg["delta"].mean())
    mg["dist"] = (mg["delta"] - mean_d).abs()
    b = mg.sort_values("dist").iloc[0]
    seed = int(b["seed"])
    reason = (
        f"Gate X2 {scenario} seed {seed}: optA_m6_180 vs dual-ring FT Δ={b['delta']:+.2f}s "
        f"(15-seed mean Δ={mean_d:+.2f}s — closest to mean, not cherry-picked)"
    )
    return seed, reason


def record_side(
    ctrl_kind: str,
    scenario: str,
    route_path: Path,
    vid_map: dict[str, int],
    seed: int,
    cfg: dict[str, Any],
    specs,
    cx: float,
    cy: float,
    warmup_s: int,
    rec_s: int,
    out_rbz: Path,
    out_xml: Path,
    hz: int = 10,
) -> dict[str, Any]:
    dt = 1.0 / hz
    total_s = warmup_s + rec_s
    rec_frames = rec_s * hz
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    if ctrl_kind == "dr_ft_best_val":
        fp = ft_all[scenario]
        ctrl = DualRingFixedTimeGridController(specs, cfg, fp["plans"], fp["offsets"])
    else:
        ctrl = CoordinatedActuatedGridController(
            specs, cfg, auto_update=False, backstop_interval_s=180.0, backstop_movements=set(MINOR_6)
        )
        _apply_bb_params(ctrl, bb_all, scenario)

    aud = GridSafetyAuditor(specs, 4, 2, 8, 60)
    vsc: dict[str, float] = {}
    cmd = [
        "sumo", "-n", str(NET), "-r", str(route_path), "--seed", str(int(seed)),
        "--step-length", f"{dt:.2f}", "--lateral-resolution", "0", "--time-to-teleport", "300",
        "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(out_xml), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ]
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack("<IHHII", MAGIC, hz, rec_frames, 0, len(vid_map))

    prev_speed: dict[str, float] = {}
    veh_wait_last: dict[str, float] = {}
    finished_waits: list[float] = []
    arrived_total = 0
    tel_total = 0
    col_total = 0
    peak_q = 0
    peak_q_frame = 0
    tls_lo = tls_hi = 0

    traci.start(cmd)
    try:
        for step in range(total_s * hz):
            if step % hz == 0:
                sec = step // hz
                sm = ctrl.step_all(traci, vsc)
                for j, st in sm.items():
                    traci.trafficlight.setRedYellowGreenState(j, st)
                aud.check_tick(sec, sm)
                tls_lo, tls_hi = _pack_crossing_tls_bits(specs, sm)

            traci.simulationStep()
            is_rec = step >= warmup_s * hz
            rf = step - warmup_s * hz

            if is_rec:
                tel_total += int(traci.simulation.getStartingTeleportNumber())
                col_total += int(traci.simulation.getCollidingVehiclesNumber())
                for aid in traci.simulation.getArrivedIDList():
                    arrived_total += 1
                    if aid in veh_wait_last:
                        finished_waits.append(veh_wait_last.pop(aid))
                    prev_speed.pop(aid, None)
            else:
                for aid in traci.simulation.getArrivedIDList():
                    veh_wait_last.pop(aid, None)
                    prev_speed.pop(aid, None)

            vids = traci.vehicle.getIDList()
            cw = 0
            rec_buf = bytearray()
            for vid in vids:
                spd = float(traci.vehicle.getSpeed(vid))
                # Exact cumulative stop time matching SUMO tripinfo.xml waitingTime
                # (avoids getAccumulatedWaitingTime's 100 s sliding-window truncation!)
                w = veh_wait_last.get(vid, 0.0) + (dt if spd < 0.1 else 0.0)
                veh_wait_last[vid] = w
                if not is_rec:
                    prev_speed[vid] = spd
                    continue
                vidx = vid_map.get(vid)
                if vidx is None or vidx > 65535:
                    continue
                px, py = traci.vehicle.getPosition(vid)
                ang = float(traci.vehicle.getAngle(vid)) % 360.0
                sig = int(traci.vehicle.getSignals(vid))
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

            if is_rec:
                if cw > peak_q:
                    peak_q = cw
                    peak_q_frame = rf
                pend = len(traci.simulation.getPendingVehicles())
                stuck = min(65535, tel_total + pend)
                aw_ds = min(65535, int(round((float(np.mean(finished_waits)) if finished_waits else 0.0) * 10.0)))
                n_veh = len(rec_buf) // 10
                buf += struct.pack("<HHHHHHII", rf, n_veh, min(65535, cw), min(65535, arrived_total), stuck, aw_ds, tls_lo, tls_hi)
                buf += rec_buf
    finally:
        traci.close()

    out_rbz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_rbz, "wb", compresslevel=9) as gz:
        gz.write(buf)

    # Independent raw-XML verification across the recorded window [warmup_s, total_s]
    xml_waits = []
    trips: dict[str, tuple[float, float]] = {}
    for tr in ET.parse(out_xml).getroot().findall("tripinfo"):
        dep = float(tr.attrib["depart"])
        arr = float(tr.attrib["arrival"])
        if dep >= 0 and warmup_s <= arr <= total_s:
            wt = float(tr.attrib["waitingTime"])
            dur = float(tr.attrib["duration"])
            xml_waits.append(wt)
            trips[tr.attrib["id"]] = (dur, wt)
    xml_aw = float(np.mean(xml_waits)) if xml_waits else 0.0
    final_hud_aw = float(np.mean(finished_waits)) if finished_waits else 0.0
    return {
        "controller": ctrl_kind,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-s", type=int, default=300)
    parser.add_argument("--rec-s", type=int, default=600)
    parser.add_argument("--hz", type=int, default=10)
    args = parser.parse_args()

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    geom = export_crossing_geometry(DOCS_DATA / "x_geom.json")
    cx, cy = geom["center"]
    print(f"[v6 Crossings Export] Geometry exported ({len(geom['lanes'])} lanes, {len(geom['signal_poles'])} poles)", flush=True)

    meta_scenarios: dict[str, Any] = {}
    tot_mb = (DOCS_DATA / "x_geom.json").stat().st_size / (1024 * 1024)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for sc in ("morning", "evening", "offpeak"):
            seed, reason = _pick_mean_seed(sc)
            cfg = _make_cfg(load_grid_config(), sc, acct_independent=True)
            specs = parse_grid_network_specs(NET, list(cfg["network"]["junction_ids"]))
            rp = Path(td) / f"x_{sc}_s{seed}.rou.xml"
            generate_scenario_file(cfg, sc, seed, rp, duration_s=args.warmup_s + args.rec_s)
            vid_map = {ve.attrib["id"]: i for i, ve in enumerate(ET.parse(rp).getroot().findall("vehicle"))}
            print(f"  Scenario {sc}: seed={seed} ({args.warmup_s}s warm + {args.rec_s}s @ {args.hz}Hz, {len(vid_map)} veh)", flush=True)
            res_l = record_side(
                "dr_ft_best_val", sc, rp, vid_map, seed, cfg, specs, cx, cy,
                args.warmup_s, args.rec_s, DOCS_DATA / f"x_{sc}_left.rbz",
                OUT_AUDIT / f"x_{sc}_left_tripinfo.xml", hz=args.hz,
            )
            res_r = record_side(
                "bb_opt_m6_180", sc, rp, vid_map, seed, cfg, specs, cx, cy,
                args.warmup_s, args.rec_s, DOCS_DATA / f"x_{sc}_right.rbz",
                OUT_AUDIT / f"x_{sc}_right_tripinfo.xml", hz=args.hz,
            )
            print(f"    LEFT  (FT):   {res_l['gz_mb']} MB | HUD={res_l['hud_final_avg_wait_s']}s XML={res_l['xml_avg_wait_s']}s Δ={res_l['xml_diff_s']}s | tel={res_l['teleports']} col={res_l['collisions']} viol={res_l['safety_violations']}", flush=True)
            print(f"    RIGHT (optA): {res_r['gz_mb']} MB | HUD={res_r['hud_final_avg_wait_s']}s XML={res_r['xml_avg_wait_s']}s Δ={res_r['xml_diff_s']}s | tel={res_r['teleports']} col={res_r['collisions']} viol={res_r['safety_violations']}", flush=True)

            # Median trip-time difference car strictly among vehicles completing in both runs
            common = sorted(set(res_l["trips"]) & set(res_r["trips"]))
            diffs = sorted(
                ((res_r["trips"][v][0] - res_l["trips"][v][0], v, res_l["trips"][v][0], res_r["trips"][v][0],
                  res_l["trips"][v][1], res_r["trips"][v][1]) for v in common),
                key=lambda x: x[0],
            )
            ride_diff, ride_vid, ride_dl, ride_dr, ride_wl, ride_wr = diffs[len(diffs) // 2]
            tot_mb += res_l["gz_mb"] + res_r["gz_mb"]
            meta_scenarios[sc] = {
                "seed": seed,
                "seed_reason": reason,
                "total_s": args.rec_s,
                "warmup_s": args.warmup_s,
                "hz": args.hz,
                "total_frames": args.rec_s * args.hz,
                "left_file": f"./data/x_{sc}_left.rbz",
                "right_file": f"./data/x_{sc}_right.rbz",
                "key_moments": {
                    "start": 0,
                    "mid": (args.rec_s // 2) * args.hz,
                    "jam_peak": int(res_l["peak_q_frame"]),
                    "end": max(0, (args.rec_s - 60) * args.hz),
                },
                "ride_along_car": {
                    "veh_id": ride_vid,
                    "veh_idx": vid_map[ride_vid],
                    "rule": "median trip-time difference across all vehicles completing in both runs",
                    "left_trip_s": round(ride_dl, 1),
                    "right_trip_s": round(ride_dr, 1),
                    "left_wait_s": round(ride_wl, 1),
                    "right_wait_s": round(ride_wr, 1),
                    "diff_s": round(ride_diff, 1),
                },
                "left": {k: v for k, v in res_l.items() if k != "trips"},
                "right": {k: v for k, v in res_r.items() if k != "trips"},
            }

    meta_out = {
        "claim_label": CLAIM_LABEL,
        "kind": "crossings_4phase",
        "title": "Chandigarh-Style 4-Phase Crossings (v4 Hero)",
        "left_label": "Dual-Ring FT (phase parity, ASSUMPTION)",
        "right_label": "Optimised Adaptive (optA_m6_180)",
        "total_data_mb": round(tot_mb, 2),
        "scenarios": meta_scenarios,
    }
    (DOCS_DATA / "x_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[v6 Crossings Export] DONE! Total crossing data = {tot_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
