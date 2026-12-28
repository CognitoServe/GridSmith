"""Export compact D2-focused side-by-side .rbz gallery clips for docs/index.html#gallery.

Exports:
  - docs/data/gal_rb_offpeak_{left,right}.rbz  (already-burned seed 4235429, off-peak v8.1 win, 30 s slice)
  - docs/data/gal_x_evening_{left,right}.rbz   (sliced from existing x_evening_*.rbz, seed 2237541, 30 s slice)
  - docs/data/gal_rb_stress11_{left,right}.rbz (validation seed 1126429, 1.1x morning, both collapse, 30 s slice)
  - docs/data/gallery_meta.json                (single-run metadata, SHA-256, exact CSV full-run numbers)

Reuses existing docs/data/hero_rb_{left,right}.rbz for Scene 3 (roundabout morning peak tie, seed 1160113).
Uses NO new test seeds and changes NO measured results or safety rules.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd
import traci

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_export_docs_replay import MAGIC, TYPE_TO_CODE, _pack_tls_bits
from agents.v81_reopt_and_stress import apply_v81_params, get_ft_best_val_plan
from agents.v9_step_c_eval import build_ad_controller
from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
)

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
BB81_PATH = ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json"
SWEEP_PATH = ROOT / "results" / "v9_roundabouts" / "step_d_sweep_summary.json"
DOCS_DATA = ROOT / "docs" / "data"
RADIUS_M = 195.0


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def slice_rbz_around(
    src_rbz: Path,
    dst_rbz: Path,
    center_xy: tuple[float, float],
    radius_m: float,
    start_frame: int,
    n_frames: int,
) -> dict[str, Any]:
    raw = gzip.decompress(src_rbz.read_bytes())
    magic, hz, total_frames, _res, max_vid = struct.unpack_from("<IHHII", raw, 0)
    assert magic == MAGIC, f"Bad magic in {src_rbz}"
    assert start_frame + n_frames <= total_frames, f"Slice out of range for {src_rbz}"
    off = 16
    cx, cy = center_xy
    buf = bytearray()
    buf += struct.pack("<IHHII", MAGIC, hz, n_frames, 0, max_vid)
    veh_counts: list[int] = []
    start_aw = end_aw = 0.0
    start_cw = end_cw = 0
    for fi in range(total_frames):
        t_ds, n_veh, cw, thru, stuck, aw_ds, tls_lo, tls_hi = struct.unpack_from("<HHHHHHII", raw, off)
        rec_start = off + 20
        off = rec_start + n_veh * 10
        if start_frame <= fi < start_frame + n_frames:
            kept = bytearray()
            for k in range(n_veh):
                ro = rec_start + k * 10
                vidx, xdm, ydm, angu, flags, spd_dm = struct.unpack_from("<HhhHBB", raw, ro)
                if math.hypot(xdm / 10.0 - cx, ydm / 10.0 - cy) <= radius_m:
                    kept += raw[ro:ro + 10]
            nk = len(kept) // 10
            veh_counts.append(nk)
            if fi == start_frame:
                start_aw, start_cw = aw_ds / 10.0, int(cw)
            if fi == start_frame + n_frames - 1:
                end_aw, end_cw = aw_ds / 10.0, int(cw)
            buf += struct.pack("<HHHHHHII", fi - start_frame, nk, cw, thru, stuck, aw_ds, tls_lo, tls_hi)
            buf += kept
    with gzip.open(dst_rbz, "wb", compresslevel=9) as gz:
        gz.write(buf)
    return {
        "file": dst_rbz.name,
        "frames": n_frames,
        "hz": hz,
        "raw_kb": round(len(buf) / 1024, 1),
        "gz_kb": round(dst_rbz.stat().st_size / 1024, 1),
        "sha256": _sha256(dst_rbz),
        "mean_veh_in_view": round(float(np.mean(veh_counts)), 1),
        "max_veh_in_view": int(max(veh_counts)),
        "start_aw_s": round(start_aw, 1),
        "end_aw_s": round(end_aw, 1),
        "start_cw": start_cw,
        "end_cw": end_cw,
    }


def record_rb6_slice(
    ctrl: Any,
    route_path: Path,
    seed: int,
    specs: dict[str, Any],
    net_center: tuple[float, float],
    d2_xy: tuple[float, float],
    slice_start_s: int,
    slice_len_s: int,
    dst_rbz: Path,
    hz: int = 10,
) -> dict[str, Any]:
    import xml.etree.ElementTree as ET
    vids_all = [el.attrib["id"] for el in ET.parse(route_path).getroot().findall("vehicle")]
    vid_map = {v: i for i, v in enumerate(vids_all)}
    dt = 1.0 / hz
    total_s = slice_start_s + slice_len_s
    total_steps = total_s * hz
    start_f = slice_start_s * hz
    n_frames = slice_len_s * hz
    cx, cy = net_center
    d2x, d2y = d2_xy

    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    cmd = [
        "sumo", "-n", str(NET), "-r", str(route_path), "--seed", str(int(seed)),
        "--step-length", f"{dt:.2f}", "--lateral-resolution", "0", "--time-to-teleport", "300",
        "--no-warnings", "true", "--no-step-log", "true",
    ]
    buf = bytearray()
    buf += struct.pack("<IHHII", MAGIC, hz, n_frames, 0, min(65535, len(vid_map)))
    prev_speed: dict[str, float] = {}
    veh_wait_last: dict[str, float] = {}
    finished_waits: list[float] = []
    arrived_total = 0
    tel_total = 0
    col_total = 0
    tls_lo = tls_hi = 0
    veh_counts: list[int] = []
    start_aw = end_aw = 0.0
    start_cw = end_cw = 0

    traci.start(cmd)
    try:
        for step in range(total_steps):
            if step % hz == 0:
                sec = step // hz
                tm_by_j = ctrl.step_all(traci, vsc)
                for j, m in tm_by_j.items():
                    for tl, s in m.items():
                        traci.trafficlight.setRedYellowGreenState(tl, s)
                aud.check_tick(sec, tm_by_j)
                tls_lo, tls_hi = _pack_tls_bits(specs, tm_by_j)

            traci.simulationStep()
            tel_total += int(traci.simulation.getStartingTeleportNumber())
            col_total += int(traci.simulation.getCollidingVehiclesNumber())
            for aid in traci.simulation.getArrivedIDList():
                arrived_total += 1
                if aid in veh_wait_last:
                    finished_waits.append(veh_wait_last.pop(aid))
                prev_speed.pop(aid, None)

            vids = traci.vehicle.getIDList()
            cw = 0
            in_slice = start_f <= step < start_f + n_frames
            rec_buf = bytearray()
            for vid in vids:
                spd = float(traci.vehicle.getSpeed(vid))
                w = veh_wait_last.get(vid, 0.0) + (dt if spd < 0.1 else 0.0)
                veh_wait_last[vid] = w
                if spd < 0.1:
                    cw += 1
                if not in_slice:
                    prev_speed[vid] = spd
                    continue
                vidx = vid_map.get(vid)
                if vidx is None or vidx > 65535:
                    continue
                px, py = traci.vehicle.getPosition(vid)
                rx, ry = px - cx, py - cy
                if math.hypot(rx - d2x, ry - d2y) > RADIUS_M:
                    prev_speed[vid] = spd
                    continue
                ang = float(traci.vehicle.getAngle(vid)) % 360.0
                sig = int(traci.vehicle.getSignals(vid))
                ps = prev_speed.get(vid, spd)
                prev_speed[vid] = spd
                acc = (spd - ps) / dt
                vt = TYPE_TO_CODE.get(traci.vehicle.getTypeID(vid), 0)
                brake = 1 if (spd < 0.35 or acc < -0.5 or (sig & 8)) else 0
                r_ind = 1 if (sig & 1) else 0
                l_ind = 1 if (sig & 2) else 0
                hw = 1 if w > 60.0 else 0
                sw = 1 if w > 90.0 else 0
                flags = vt | (brake << 3) | (l_ind << 4) | (r_ind << 5) | (hw << 6) | (sw << 7)
                xdm = max(-32767, min(32767, int(round(rx * 10.0))))
                ydm = max(-32767, min(32767, int(round(ry * 10.0))))
                angu = max(0, min(65535, int(round(ang * (65535.0 / 360.0)))))
                spd_dm = max(0, min(255, int(round(spd * 10.0))))
                rec_buf += struct.pack("<HhhHBB", vidx, xdm, ydm, angu, flags, spd_dm)

            if in_slice:
                pend = len(traci.simulation.getPendingVehicles())
                stuck = min(65535, tel_total + pend)
                aw = float(np.mean(finished_waits)) if finished_waits else 0.0
                aw_ds = min(65535, int(round(aw * 10.0)))
                nk = len(rec_buf) // 10
                veh_counts.append(nk)
                if step == start_f:
                    start_aw, start_cw = aw, cw
                if step == start_f + n_frames - 1:
                    end_aw, end_cw = aw, cw
                buf += struct.pack("<HHHHHHII", step - start_f, nk, min(65535, cw), min(65535, arrived_total), stuck, aw_ds, tls_lo, tls_hi)
                buf += rec_buf
    finally:
        traci.close()

    with gzip.open(dst_rbz, "wb", compresslevel=9) as gz:
        gz.write(buf)
    assert len(aud.violations) == 0, f"Safety violation in {dst_rbz.name}: {aud.violations[:3]}"
    return {
        "file": dst_rbz.name,
        "frames": n_frames,
        "hz": hz,
        "raw_kb": round(len(buf) / 1024, 1),
        "gz_kb": round(dst_rbz.stat().st_size / 1024, 1),
        "sha256": _sha256(dst_rbz),
        "mean_veh_in_view": round(float(np.mean(veh_counts)), 1),
        "max_veh_in_view": int(max(veh_counts)),
        "start_aw_s": round(start_aw, 1),
        "end_aw_s": round(end_aw, 1),
        "start_cw": int(start_cw),
        "end_cw": int(end_cw),
        "teleports": int(tel_total),
        "collisions": int(col_total),
        "safety_violations": int(len(aud.violations)),
    }


def main() -> None:
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    specs = parse_roundabout_specs(NET, META)
    ng = json.loads((DOCS_DATA / "network_geom.json").read_text(encoding="utf-8"))
    xg = json.loads((DOCS_DATA / "x_geom.json").read_text(encoding="utf-8"))
    hero_m = json.loads((DOCS_DATA / "hero_rb_meta.json").read_text(encoding="utf-8"))
    xm = json.loads((DOCS_DATA / "x_meta.json").read_text(encoding="utf-8"))
    rb_center = (float(ng["center"][0]), float(ng["center"][1]))
    d2_rb = (float(ng["roundabouts"]["D2"]["x"]), float(ng["roundabouts"]["D2"]["y"]))
    d2_x = (float(xg["roundabouts"]["D2"]["x"]), float(xg["roundabouts"]["D2"]["y"]))

    with tempfile.TemporaryDirectory(prefix="gs_gal_") as tmp:
        td = Path(tmp)

        # 1. Roundabout off-peak (v8.1 win, already-burned seed 4235429)
        print("[1/3] Exporting gal_rb_offpeak (seed 4235429, off-peak)...", flush=True)
        op_cfg = cfg["demand"]["scenarios"]["offpeak"]
        rp_op = td / "offpeak_s4235429.rou.xml"
        generate_rb6_route(
            rp_op, seed=4235429,
            art_nw_vph=float(op_cfg["arterial_nw_vph"]),
            art_se_vph=float(op_cfg["arterial_se_vph"]),
            cross_arm_vph=float(op_cfg["cross_arm_vph"]),
            duration_s=3900,
        )
        fp_op = get_ft_best_val_plan("offpeak")
        ft_op = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in fp_op["greens_by_j"].items()},
            {j: int(v) for j, v in fp_op["offsets_by_j"].items()},
        )
        p_op = json.loads(BB81_PATH.read_text(encoding="utf-8"))["offpeak"]
        ad_op = ActuatedRoundaboutController(
            specs, cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(p_op["synchronized_pairs"]),
            rest_in_main=bool(p_op["rest_in_main"]),
        )
        apply_v81_params(ad_op, p_op)
        op_l = record_rb6_slice(ft_op, rp_op, 4235429, specs, rb_center, d2_rb, 600, 30, DOCS_DATA / "gal_rb_offpeak_left.rbz")
        op_r = record_rb6_slice(ad_op, rp_op, 4235429, specs, rb_center, d2_rb, 600, 30, DOCS_DATA / "gal_rb_offpeak_right.rbz")
        print(f"  offpeak gz: L={op_l['gz_kb']} KB ({op_l['mean_veh_in_view']} veh), R={op_r['gz_kb']} KB ({op_r['mean_veh_in_view']} veh)", flush=True)

        # 2. Crossings evening (Safe mode win, sliced from existing x_evening_*.rbz, seed 2237541)
        print("[2/3] Slicing gal_x_evening (seed 2237541)...", flush=True)
        xe_l = slice_rbz_around(DOCS_DATA / "x_evening_left.rbz", DOCS_DATA / "gal_x_evening_left.rbz", d2_x, RADIUS_M, 1800, 300)
        xe_r = slice_rbz_around(DOCS_DATA / "x_evening_right.rbz", DOCS_DATA / "gal_x_evening_right.rbz", d2_x, RADIUS_M, 1800, 300)
        print(f"  x_evening gz: L={xe_l['gz_kb']} KB ({xe_l['mean_veh_in_view']} veh), R={xe_r['gz_kb']} KB ({xe_r['mean_veh_in_view']} veh)", flush=True)

        # 3. Roundabout 1.1x demand (both collapse, validation seed 1126429)
        print("[3/3] Exporting gal_rb_stress11 (val seed 1126429, 1.1x morning)...", flush=True)
        m_cfg = cfg["demand"]["scenarios"]["morning"]
        rp_11 = td / "stress11_s1126429.rou.xml"
        generate_rb6_route(
            rp_11, seed=1126429,
            art_nw_vph=float(m_cfg["arterial_nw_vph"]) * 1.1,
            art_se_vph=float(m_cfg["arterial_se_vph"]) * 1.1,
            cross_arm_vph=float(m_cfg["cross_arm_vph"]) * 1.1,
            duration_s=1020,
        )
        sw11 = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))["levels"]["1.1x"]
        ft_11 = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in sw11["ft_params"]["greens_by_j"].items()},
            {j: int(v) for j, v in sw11["ft_params"]["offsets_by_j"].items()},
        )
        ad_11 = build_ad_controller(specs, sw11["ad_params"])
        s11_l = record_rb6_slice(ft_11, rp_11, 1126429, specs, rb_center, d2_rb, 720, 30, DOCS_DATA / "gal_rb_stress11_left.rbz")
        s11_r = record_rb6_slice(ad_11, rp_11, 1126429, specs, rb_center, d2_rb, 720, 30, DOCS_DATA / "gal_rb_stress11_right.rbz")
        print(f"  stress11 gz: L={s11_l['gz_kb']} KB ({s11_l['mean_veh_in_view']} veh), R={s11_r['gz_kb']} KB ({s11_r['mean_veh_in_view']} veh)", flush=True)

    # Pull exact verified single-run numbers from CSVs
    v81_df = pd.read_csv(ROOT / "results" / "v81_roundabouts" / "fresh_test_all_runs.csv")
    op_ft_row = v81_df[(v81_df.seed == 4235429) & (v81_df.cond == "normal_offpeak") & (v81_df.controller == "ft_best_val")].iloc[0]
    op_ad_row = v81_df[(v81_df.seed == 4235429) & (v81_df.cond == "normal_offpeak") & (v81_df.controller == "bb_opt_v81")].iloc[0]
    sw_df = pd.read_csv(ROOT / "results" / "v9_roundabouts" / "step_d_sweep_runs.csv")
    s11_ft_row = sw_df[(sw_df.seed == 1126429) & (sw_df.tag == "eval_ft_1.1x")].iloc[0]
    s11_ad_row = sw_df[(sw_df.seed == 1126429) & (sw_df.tag == "eval_ad_1.1x")].iloc[0]
    xe_info = xm["scenarios"]["evening"]

    gallery_meta = {
        "note": "Each clip shows one 30–36 s single-run slice around junction D2 (not an average). Headline cohort numbers are read live from claims.json.",
        "scenes": [
            {
                "id": "rb_offpeak",
                "title": "Roundabout off-peak",
                "tag": "Win",
                "network": "roundabouts",
                "geom_file": "./data/network_geom.json",
                "left_file": "./data/gal_rb_offpeak_left.rbz",
                "right_file": "./data/gal_rb_offpeak_right.rbz",
                "left_label": "Tuned FT",
                "right_label": "GridSmith OAC",
                "focus_junction": "D2",
                "center": list(d2_rb),
                "seed": 4235429,
                "seed_note": "Single run (burned test seed 4235429, slice 600–630 s), not the average.",
                "single_run_left_s": round(float(op_ft_row["bl_delay_s"]), 2),
                "single_run_right_s": round(float(op_ad_row["bl_delay_s"]), 2),
                "sim_href": "./simulation.html?view=roundabouts",
                "claims_source": "roundabouts_table:Normal Off-Peak",
                "left": op_l,
                "right": op_r,
            },
            {
                "id": "x_evening",
                "title": "4-way crossings evening",
                "tag": "Win",
                "network": "crossings",
                "geom_file": "./data/x_geom.json",
                "left_file": "./data/gal_x_evening_left.rbz",
                "right_file": "./data/gal_x_evening_right.rbz",
                "left_label": "Tuned FT",
                "right_label": "OAC (Safe mode)",
                "focus_junction": "D2",
                "center": list(d2_x),
                "seed": int(xe_info["seed"]),
                "seed_note": f"Single run (burned test seed {xe_info['seed']}, slice 1080–1110 s, v1-capsemantics), not the average.",
                "single_run_left_s": round(float(xe_info["left"]["xml_avg_wait_s"]), 2),
                "single_run_right_s": round(float(xe_info["right"]["xml_avg_wait_s"]), 2),
                "sim_href": "./simulation.html?view=crossings&sc=evening",
                "claims_source": "crossings_table:Normal Evening",
                "left": xe_l,
                "right": xe_r,
            },
            {
                "id": "rb_morning",
                "title": "Roundabout morning peak",
                "tag": "Tie",
                "network": "roundabouts",
                "geom_file": "./data/network_geom.json",
                "left_file": "./data/hero_rb_left.rbz",
                "right_file": "./data/hero_rb_right.rbz",
                "left_label": "Tuned FT",
                "right_label": "GridSmith OAC",
                "focus_junction": "D2",
                "center": list(d2_rb),
                "seed": int(hero_m["seed"]),
                "seed_note": f"Single run (burned test seed {hero_m['seed']}, 36 s slice from 18-min excerpt), not the average.",
                "single_run_left_s": round(float(hero_m["full_clip_left_avg_wait_s"]), 2),
                "single_run_right_s": round(float(hero_m["full_clip_right_avg_wait_s"]), 2),
                "sim_href": "./simulation.html?view=roundabouts",
                "claims_source": "roundabouts_table:Normal Morning",
                "left": hero_m["left"],
                "right": hero_m["right"],
            },
            {
                "id": "rb_stress11",
                "title": "1.1× assumed demand",
                "tag": "Both collapse",
                "network": "roundabouts",
                "geom_file": "./data/network_geom.json",
                "left_file": "./data/gal_rb_stress11_left.rbz",
                "right_file": "./data/gal_rb_stress11_right.rbz",
                "left_label": "Retuned FT",
                "right_label": "Retuned adaptive",
                "focus_junction": "D2",
                "center": list(d2_rb),
                "seed": 1126429,
                "seed_note": "Single run (validation seed 1126429, 1.1× morning, slice 720–750 s), not the average.",
                "single_run_left_s": round(float(s11_ft_row["bl"]), 2),
                "single_run_right_s": round(float(s11_ad_row["bl"]), 2),
                "sim_href": "./simulation.html?view=roundabouts",
                "claims_source": "v9_sweep:1.1x",
                "left": s11_l,
                "right": s11_r,
            },
        ],
    }
    total_new_kb = op_l["gz_kb"] + op_r["gz_kb"] + xe_l["gz_kb"] + xe_r["gz_kb"] + s11_l["gz_kb"] + s11_r["gz_kb"]
    gallery_meta["new_files_gz_kb"] = round(total_new_kb, 1)
    out_p = DOCS_DATA / "gallery_meta.json"
    out_p.write_text(json.dumps(gallery_meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {out_p} | new gallery .rbz total = {total_new_kb:.1f} KB")


if __name__ == "__main__":
    main()
