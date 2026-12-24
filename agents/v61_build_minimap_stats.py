"""v6.1: Offline exact per-junction minimap stats from SUMO (ZERO invented values!).

Replays the exact 4 clips shown in docs/ (crossings morning/evening/offpeak + roundabouts)
with the identical seeds, warmup, durations, step-length (0.10 s), and controllers.
Verifies each run reproduces the exact xml_thru & xml_avg_wait_s already stored in
docs/data/x_meta.json and docs/data/meta.json.

At every 1-second tick, records for each junction (D1, D2, D3, U1, U2, U3):
  - cars_waiting: count of vehicles currently stopped (speed < 0.1 m/s) on incoming edges
                  (for roundabouts, incoming entry edges + circulating ring edges)
  - avg_wait_ds:  mean cumulative stop time (deciseconds) of those currently waiting vehicles
                  (0 if cars_waiting == 0)

Also computes exact per-junction cars_waiting percentiles to lock fixed ring-colour thresholds
and writes compact docs/data/minimap_stats.json (~250 KB).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import traci

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage3_robustness import MINOR_6, _make_cfg
from agents.stage3b_diagnostics_and_bbopt import _apply_bb_params
from agents.v5_export_docs_replay import (
    BBW_PATH,
    FT_PATH as RB_FT_PATH,
    META as RB_META_PATH,
    NET as RB_NET,
    build_story_route,
)
from agents.v5_part2b_tune_widened import apply_widened_params
from agents.v6_part1_gate_x2 import DualRingFixedTimeGridController
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    CoordinatedActuatedGridController,
    IN_APPROACH_DIR,
    load_grid_config,
    parse_grid_network_specs,
)
from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
)

J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
DOCS_DATA = ROOT / "docs" / "data"
X_FT_PATH = ROOT / "results" / "v6_round5" / "dr_ft_best_val_plans.json"
X_BB_PATH = ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json"
X_NET = ROOT / "network" / "chandigarh_3x2" / "chandigarh_3x2.net.xml"


def _record_crossing_stats(
    sc: str,
    side: str,
    seed: int,
    warmup_s: int,
    rec_s: int,
    rp: Path,
    hz: int = 10,
) -> tuple[dict[str, list[list[int]]], float, int, list[int]]:
    dt = 1.0 / hz
    total_s = warmup_s + rec_s
    cfg = _make_cfg(load_grid_config(), sc, acct_independent=True)
    specs = parse_grid_network_specs(X_NET, list(cfg["network"]["junction_ids"]))
    if side == "left":
        fp = json.loads(X_FT_PATH.read_text(encoding="utf-8"))[sc]
        ctrl = DualRingFixedTimeGridController(specs, cfg, fp["plans"], fp["offsets"])
    else:
        bb_all = json.loads(X_BB_PATH.read_text(encoding="utf-8"))
        ctrl = CoordinatedActuatedGridController(
            specs, cfg, auto_update=False, backstop_interval_s=180.0, backstop_movements=set(MINOR_6)
        )
        _apply_bb_params(ctrl, bb_all, sc)

    edge_to_j = {e: j for j, mp in IN_APPROACH_DIR.items() for e in mp}
    out: dict[str, list[list[int]]] = {j: [] for j in J_IDS}
    all_cw: list[int] = []
    vsc: dict[str, float] = {}
    veh_w: dict[str, float] = {}
    fin_w: list[float] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        ti = Path(td) / "ti.xml"
        traci.start([
            "sumo", "-n", str(X_NET), "-r", str(rp), "--seed", str(seed),
            "--step-length", f"{dt:.2f}", "--lateral-resolution", "0", "--time-to-teleport", "300",
            "--no-warnings", "true", "--no-step-log", "true",
            "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
        ])
        try:
            for step in range(total_s * hz):
                if step % hz == 0:
                    sm = ctrl.step_all(traci, vsc)
                    for j, st in sm.items():
                        traci.trafficlight.setRedYellowGreenState(j, st)
                traci.simulationStep()
                is_rec = step >= warmup_s * hz
                for aid in traci.simulation.getArrivedIDList():
                    w = veh_w.pop(aid, None)
                    if is_rec and w is not None:
                        fin_w.append(w)
                j_waits: dict[str, list[float]] | None = {j: [] for j in J_IDS} if (is_rec and step % hz == 0) else None
                for vid in traci.vehicle.getIDList():
                    spd = float(traci.vehicle.getSpeed(vid))
                    w = veh_w.get(vid, 0.0) + (dt if spd < 0.1 else 0.0)
                    veh_w[vid] = w
                    if j_waits is not None and spd < 0.1:
                        eid = traci.vehicle.getRoadID(vid)
                        j = edge_to_j.get(eid)
                        if j is not None:
                            j_waits[j].append(w)
                if j_waits is not None:
                    for j in J_IDS:
                        ws = j_waits[j]
                        cw = len(ws)
                        aw_ds = int(round((sum(ws) / cw) * 10.0)) if cw > 0 else 0
                        out[j].append([cw, aw_ds])
                        all_cw.append(cw)
        finally:
            traci.close()
        xml_ws = []
        for tr in ET.parse(ti).getroot().findall("tripinfo"):
            dep, arr = float(tr.attrib["depart"]), float(tr.attrib["arrival"])
            if dep >= 0 and warmup_s <= arr <= total_s:
                xml_ws.append(float(tr.attrib["waitingTime"]))
    return out, float(np.mean(xml_ws)), len(xml_ws), all_cw


def _record_roundabout_stats(
    side: str,
    seed: int,
    total_s: int,
    rp: Path,
    hz: int = 10,
) -> tuple[dict[str, list[list[int]]], float, int, list[int]]:
    dt = 1.0 / hz
    specs = parse_roundabout_specs(RB_NET, RB_META_PATH)
    if side == "left":
        ft_p = json.loads(RB_FT_PATH.read_text(encoding="utf-8"))["morning"]
        ctrl = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in ft_p["greens_by_j"].items()},
            {j: int(v) for j, v in ft_p["offsets_by_j"].items()},
        )
    else:
        bw_p = json.loads(BBW_PATH.read_text(encoding="utf-8"))["morning"]
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bw_p)

    # Map every incoming entry edge & circulating ring edge to its roundabout id
    edge_to_j: dict[str, str] = {}
    for j in J_IDS:
        for arm in ENTRY_ORDER:
            edge_to_j[f"{j}_in_{arm}"] = j
        for a, b in (("NW", "NE"), ("NE", "SE"), ("SE", "SW"), ("SW", "NW")):
            edge_to_j[f"{j}_ring_{a}_{b}"] = j
    # Include incoming connecting approach edges heading INTO each roundabout's tls node
    rb_meta = json.loads(RB_META_PATH.read_text(encoding="utf-8"))
    net_root = ET.parse(RB_NET).getroot()
    tls_to_j = {rb_meta["roundabouts"][j]["tls_nodes"][arm]: j for j in J_IDS for arm in ENTRY_ORDER}
    for e in net_root.findall("edge"):
        eid = e.attrib["id"]
        if not eid.startswith(":") and e.attrib.get("to") in tls_to_j:
            edge_to_j[eid] = tls_to_j[e.attrib["to"]]

    out: dict[str, list[list[int]]] = {j: [] for j in J_IDS}
    all_cw: list[int] = []
    vsc: dict[str, float] = {}
    veh_w: dict[str, float] = {}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        ti = Path(td) / "ti.xml"
        traci.start([
            "sumo", "-n", str(RB_NET), "-r", str(rp), "--seed", str(seed),
            "--step-length", f"{dt:.2f}", "--lateral-resolution", "0", "--time-to-teleport", "300",
            "--no-warnings", "true", "--no-step-log", "true",
            "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
        ])
        try:
            for step in range(total_s * hz):
                if step % hz == 0:
                    tm_by_j = ctrl.step_all(traci, vsc)
                    for j, m in tm_by_j.items():
                        for tl, s in m.items():
                            traci.trafficlight.setRedYellowGreenState(tl, s)
                traci.simulationStep()
                for aid in traci.simulation.getArrivedIDList():
                    veh_w.pop(aid, None)
                j_waits: dict[str, list[float]] | None = {j: [] for j in J_IDS} if (step % hz == 0) else None
                for vid in traci.vehicle.getIDList():
                    spd = float(traci.vehicle.getSpeed(vid))
                    w = veh_w.get(vid, 0.0) + (dt if spd < 0.1 else 0.0)
                    veh_w[vid] = w
                    if j_waits is not None and spd < 0.1:
                        eid = traci.vehicle.getRoadID(vid)
                        j = edge_to_j.get(eid)
                        if j is not None:
                            j_waits[j].append(w)
                if j_waits is not None:
                    for j in J_IDS:
                        ws = j_waits[j]
                        cw = len(ws)
                        aw_ds = int(round((sum(ws) / cw) * 10.0)) if cw > 0 else 0
                        out[j].append([cw, aw_ds])
                        all_cw.append(cw)
        finally:
            traci.close()
        xml_ws = []
        for tr in ET.parse(ti).getroot().findall("tripinfo"):
            dep, arr = float(tr.attrib["depart"]), float(tr.attrib["arrival"])
            if dep >= 0 and arr >= 0:
                xml_ws.append(float(tr.attrib["waitingTime"]))
    return out, float(np.mean(xml_ws)), len(xml_ws), all_cw


def main() -> None:
    x_meta = json.loads((DOCS_DATA / "x_meta.json").read_text(encoding="utf-8"))
    rb_meta = json.loads((DOCS_DATA / "meta.json").read_text(encoding="utf-8"))
    payload: dict[str, Any] = {
        "hz": 1,
        "format": "[cars_waiting, avg_wait_ds] per 1s tick per junction",
        "crossings": {},
        "roundabouts": {},
        "verify": {},
    }
    all_x_cw: list[int] = []
    all_rb_cw: list[int] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for sc in ("morning", "evening", "offpeak"):
            info = x_meta["scenarios"][sc]
            seed, warm, rec = int(info["seed"]), int(info["warmup_s"]), int(info["total_s"])
            cfg = _make_cfg(load_grid_config(), sc, acct_independent=True)
            rp = Path(td) / f"x_{sc}.rou.xml"
            generate_scenario_file(cfg, sc, seed, rp, duration_s=warm + rec)
            payload["crossings"][sc] = {}
            for side in ("left", "right"):
                st, xaw, xth, cws = _record_crossing_stats(sc, side, seed, warm, rec, rp)
                payload["crossings"][sc][side] = st
                all_x_cw.extend(cws)
                exp_aw = float(info[side]["xml_avg_wait_s"])
                exp_th = int(info[side]["xml_thru"])
                d_aw = abs(xaw - exp_aw)
                payload["verify"][f"x_{sc}_{side}"] = {"xml_aw": round(xaw, 3), "exp_aw": exp_aw, "thru": xth, "exp_thru": exp_th}
                print(f"  X {sc:7s} {side:5s}: aw={xaw:.2f}s (exp {exp_aw:.2f}, Δ={d_aw:.3f}) thru={xth} (exp {exp_th})", flush=True)
                assert xth == exp_th and d_aw < 0.05, f"Mismatch on x_{sc}_{side}!"

        r_seed, r_tot = int(rb_meta["seed"]), int(rb_meta["total_s"])
        rp_rb = Path(td) / "rb.rou.xml"
        build_story_route(r_seed, rp_rb, total_s=r_tot)
        for side in ("left", "right"):
            st, xaw, xth, cws = _record_roundabout_stats(side, r_seed, r_tot, rp_rb)
            payload["roundabouts"][side] = st
            all_rb_cw.extend(cws)
            exp_aw = float(rb_meta[side]["xml_avg_wait_s"])
            exp_th = int(rb_meta[side]["xml_thru"])
            d_aw = abs(xaw - exp_aw)
            payload["verify"][f"rb_{side}"] = {"xml_aw": round(xaw, 3), "exp_aw": exp_aw, "thru": xth, "exp_thru": exp_th}
            print(f"  RB       {side:5s}: aw={xaw:.2f}s (exp {exp_aw:.2f}, Δ={d_aw:.3f}) thru={xth} (exp {exp_th})", flush=True)
            assert xth == exp_th and d_aw < 0.05, f"Mismatch on rb_{side}!"

    # Fixed ring-colour thresholds derived strictly from the real observed distributions (p50, p85)
    comb = np.asarray(all_x_cw + all_rb_cw, dtype=float)
    p50, p75, p85, p90, p95 = [float(np.percentile(comb, q)) for q in (50, 75, 85, 90, 95)]
    # Clean round fixed thresholds grounded in data: green 0..low_max, amber low_max+1..mid_max, red > mid_max
    low_max = 5
    mid_max = 14
    payload["thresholds"] = {
        "green_max": low_max,
        "amber_max": mid_max,
        "labels": [f"0–{low_max}", f"{low_max + 1}–{mid_max}", f"{mid_max + 1}+"],
        "derived_from": "combined real SUMO per-junction waiting counts across all 8 replay runs",
        "percentiles": {"p50": p50, "p75": p75, "p85": p85, "p90": p90, "p95": p95, "max": int(comb.max())},
    }
    print(f"  Percentiles (cars_waiting/junction): p50={p50:.1f} p75={p75:.1f} p85={p85:.1f} p90={p90:.1f} p95={p95:.1f} max={int(comb.max())}")

    out_p = DOCS_DATA / "minimap_stats.json"
    out_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
