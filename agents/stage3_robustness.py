"""Part 2 (Stage 3): Comprehensive robustness & safety-layer suite for Chandigarh 3x2 grid.

CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."
Pedestrians are NOT modelled (documented limitation).
Safety rules stay strictly UNCHANGED (yellow 4s, all-red 2s, minG 8s, maxG 60s, skip empty, spillback 0.80).

Runs (selected AI vs actuated_dual_ring, no retraining):
  1. Summary of 150 vs 122 correlated-failure diagnosis (Goal 1b RNG-ordering proof)
  2. Safety-layer sweep on s3_val_5 ([810113..818531]) under clean & correlated 10% failure:
       Option A alone, Option A + backstop (right4/minor6 x T=180/240 s; probe min_green=8s)
  3. Sensor noise (+-20% counts, +-30% waits, 10% invisible stop-bar, independent upstream) on s3_test_10
  4. AI outage (10-min, t=1500..2100s -> plain actuated fallback) on s3_test_10
  5. Communication loss (neighbour obs dropped at D2 only, then at all 6 junctions) on s3_test_10
  6. Single detector failure (D2 dead for 15 min, t=1500..2400s -> local fallback at D2 only) on s3_test_10
  7. Demand stress (morning, s3_test_10): +20%, +35%, 15m surge, 15m lane block, 25% right turns
  8. 24-hour time-varying run (night low, morning peak, midday, evening peak, evening taper)
  9. Emergency vehicle legal-priority test (20 EVs/run, random routes, all safety rules intact)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    BARRIER_MOVEMENTS,
    MOVEMENT_BARRIERS,
    MOVEMENT_INDEX,
    MOVEMENT_NAMES,
    ActuatedGridController,
    CoordinatedActuatedGridController,
    GridSafetyAuditor,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)
from envs.sensor_noise import SensorFeed, SensorNoiseConfig
from envs.stage_d_shared_env import evaluate_shared_ppo_episode

CLAIM_LABEL = "Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."
S3_VAL_SEEDS = (810113, 812217, 814319, 816429, 818531)
S3_TEST_SEEDS = (
    820113, 822217, 824319, 826429, 828531,
    830643, 832757, 834863, 836979, 839091,
)
SCENARIOS = ("morning", "evening", "offpeak")
OUT_DIR = ROOT / "results" / "chandigarh_3x2" / "stage3"
DEM_DIR = ROOT / "demand" / "chandigarh_3x2" / "stage3"
TI_DIR = OUT_DIR / "tripinfo"

RIGHT_4 = {"NW_R", "SE_R", "NE_R", "SW_R"}
MINOR_6 = {"NW_R", "SE_R", "NE_R", "SW_R", "NE_SL", "SW_SL"}


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 20261222) -> tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class DeterministicHashSensorFeed(SensorFeed):
    """Order-independent SHA-256 vehicle visibility so Option A vs no-recall compare identically."""

    def __init__(self, cfg: SensorNoiseConfig) -> None:
        super().__init__(cfg)
        self._acct_rng = np.random.default_rng(int(cfg.seed) + 77777)

    def is_visible(self, veh_id: str) -> bool:
        if not self.enabled or self.cfg.invisible_veh_prob <= 0.0:
            return True
        vis = self._visible_cache.get(veh_id)
        if vis is None:
            h = hashlib.sha256(f"{self.cfg.seed}:{veh_id}".encode("utf-8")).digest()
            u = int.from_bytes(h[:8], "big") / float(1 << 64)
            vis = bool(u >= self.cfg.invisible_veh_prob)
            self._visible_cache[veh_id] = vis
        return vis


def _make_cfg(base_cfg: dict[str, Any], scenario: str, mult: float = 1.0, right_prob: Optional[float] = None,
              acct_independent: bool = True) -> dict[str, Any]:
    c = copy.deepcopy(base_cfg)
    sc = c["demand"]["scenarios"][scenario]
    sc["arterial_nw_vph"] = int(round(sc["arterial_nw_vph"] * mult))
    sc["arterial_se_vph"] = int(round(sc["arterial_se_vph"] * mult))
    sc["cross_arm_vph"] = int(round(sc["cross_arm_vph"] * mult))
    if right_prob is not None:
        rem = max(0.0, 1.0 - right_prob)
        c["demand"]["turn_probs"]["right"] = float(right_prob)
        c["demand"]["turn_probs"]["straight"] = round(rem * (0.70 / 0.85), 4)
        c["demand"]["turn_probs"]["left"] = round(1.0 - float(right_prob) - c["demand"]["turn_probs"]["straight"], 4)
    c["signal_timings"]["recall"]["accounting_upstream_independent"] = bool(acct_independent)
    return c


def _generate_surge_route(base_cfg: dict[str, Any], seed: int, out_p: Path) -> None:
    """Morning peak with a +50% 15-minute arterial surge during t=[1500, 2400) s."""
    c_base = _make_cfg(base_cfg, "morning", mult=1.0)
    tmp_p = out_p.with_suffix(".tmp.rou.xml")
    generate_scenario_file(c_base, "morning", seed, out_p)
    # Append extra NW surge vehicles (50% of 825 vph = ~412 vph over 900s = ~103 extra cars/corridor)
    tree = ET.parse(out_p)
    root = tree.getroot()
    rng = np.random.default_rng(seed + 99001)
    vtypes = [vt.attrib["id"] for vt in root.findall("vType")]
    # Pick representative NW routes already in file
    nw_routes = []
    for v in root.findall("vehicle"):
        rt = v.find("route")
        if rt is not None:
            es = rt.attrib["edges"].split()
            if es[0] in ("D_SE_to_D3", "U_SE_to_U3"):
                nw_routes.append(rt.attrib["edges"])
    extra_id = 0
    for _ in range(206):  # ~103 extra/corridor over 15 min
        dep = float(rng.uniform(1500.0, 2400.0))
        ve = ET.Element("vehicle", {
            "id": f"surge_{extra_id}",
            "type": str(rng.choice(vtypes)),
            "depart": f"{dep:.2f}",
            "departLane": "best",
            "departSpeed": "max",
        })
        ET.SubElement(ve, "route", {"edges": str(rng.choice(nw_routes))})
        root.append(ve)
        extra_id += 1
    # Sort vehicles by depart time after vType declarations
    vtype_els = [el for el in list(root) if el.tag == "vType"]
    veh_els = sorted([el for el in list(root) if el.tag == "vehicle"], key=lambda e: float(e.attrib["depart"]))
    root.clear()
    for el in vtype_els + veh_els:
        root.append(el)
    tree.write(out_p, encoding="utf-8", xml_declaration=True)
    if tmp_p.exists():
        tmp_p.unlink()


def _generate_24h_route(base_cfg: dict[str, Any], seed: int, out_p: Path) -> None:
    """24-hour (86,400 s) time-varying route file: night low -> morning peak -> midday -> evening peak -> taper."""
    hourly_profiles = [
        # (hour_start, hour_end, nw_vph, se_vph, cross_vph)
        (0, 6, 120, 120, 40),      # night low
        (6, 7, 420, 220, 100),     # morning ramp
        (7, 10, 825, 300, 165),    # morning peak (locked scale 0.75!)
        (10, 16, 300, 300, 90),    # midday balanced
        (16, 17, 250, 520, 120),   # evening ramp
        (17, 20, 300, 825, 165),   # evening peak (locked scale 0.75!)
        (20, 22, 260, 260, 80),    # evening taper
        (22, 24, 140, 140, 45),    # late night
    ]
    # Generate 1-hour templates for each distinct demand level and shift depart times!
    # Reuses generate_scenario_file so vehicle mix & 70/15/15 turn probs match identically.
    vtype_els = None
    all_vehs: list[tuple[float, ET.Element]] = []
    vid_ctr = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for h_start, h_end, nw, se, cr in hourly_profiles:
            for hr in range(h_start, h_end):
                c = copy.deepcopy(base_cfg)
                sc = c["demand"]["scenarios"]["offpeak"]
                sc["arterial_nw_vph"] = nw
                sc["arterial_se_vph"] = se
                sc["cross_arm_vph"] = cr
                tp = Path(td) / f"h{hr}.rou.xml"
                generate_scenario_file(c, "offpeak", seed + hr * 13, tp, duration_s=3600)
                rt = ET.parse(tp).getroot()
                if vtype_els is None:
                    vtype_els = list(rt.findall("vType"))
                for ve in rt.findall("vehicle"):
                    d = float(ve.attrib["depart"]) + hr * 3600.0
                    ve.attrib["id"] = f"h{hr}_{vid_ctr}"
                    ve.attrib["depart"] = f"{d:.2f}"
                    vid_ctr += 1
                    all_vehs.append((d, ve))
    all_vehs.sort(key=lambda x: x[0])
    root = ET.Element("routes")
    for el in (vtype_els or []):
        root.append(el)
    for _, ve in all_vehs:
        root.append(ve)
    ET.ElementTree(root).write(out_p, encoding="utf-8", xml_declaration=True)


def _generate_ev_route(base_cfg: dict[str, Any], scenario: str, seed: int, out_p: Path, n_ev: int = 20) -> list[str]:
    """Generate morning peak route file with 20 emergency vehicles injected on random routes."""
    generate_scenario_file(base_cfg, scenario, seed, out_p)
    tree = ET.parse(out_p)
    root = tree.getroot()
    rng = np.random.default_rng(seed + 55001)
    # Add emergency vType (red flashing ambulance-like passenger vehicle, same legal dynamics + slightly higher max speed)
    ev_vt = ET.Element("vType", {
        "id": "emergency", "vClass": "emergency", "guiShape": "emergency",
        "length": "6.0", "width": "2.2", "accel": "1.6", "decel": "5.0",
        "maxSpeed": "16.67", "minGap": "2.5", "tau": "1.0", "sigma": "0.2",
        "color": "255,0,0",
    })
    vtype_els = list(root.findall("vType")) + [ev_vt]
    veh_els = list(root.findall("vehicle"))
    routes = [v.find("route").attrib["edges"] for v in veh_els if v.find("route") is not None]
    ev_ids: list[str] = []
    for i in range(n_ev):
        eid = f"ev_{i}"
        ev_ids.append(eid)
        dep = float(rng.uniform(420.0, 3400.0))
        ve = ET.Element("vehicle", {
            "id": eid, "type": "emergency", "depart": f"{dep:.2f}",
            "departLane": "best", "departSpeed": "max",
        })
        ET.SubElement(ve, "route", {"edges": str(rng.choice(routes))})
        veh_els.append(ve)
    veh_els.sort(key=lambda e: float(e.attrib["depart"]))
    root.clear()
    for el in vtype_els + veh_els:
        root.append(el)
    tree.write(out_p, encoding="utf-8", xml_declaration=True)
    return ev_ids


def _ev_legal_preempt_hook_factory(ev_ids: set[str]):
    """Request legal safe movement green when an EV approaches within 150 m (NO safety rule weakened!)."""
    def hook(t: int, sumo, st_map: dict[str, str], ctrl: CoordinatedActuatedGridController) -> None:
        if t % 2 != 0:
            return
        for j in ctrl.j_ids:
            k = ctrl.kernels[j]
            ev_movs: set[int] = set()
            for m in range(8):
                for l_id in k.spec.mov_in_lanes[m]:
                    llen = k.spec.lane_lengths[l_id]
                    for vid in sumo.lane.getLastStepVehicleIDs(l_id):
                        if vid in ev_ids and (llen - float(sumo.vehicle.getLanePosition(vid))) <= 150.0:
                            if l_id not in k.shared_lanes or k._veh_wants_movement(sumo, vid, m):
                                ev_movs.add(m)
            if ev_movs:
                # Legal soft nudge ONLY: temporarily give EV movement's barrier priority by trimming rival caps
                # to min_green (8s) and keeping EV movement cap at max_green (60s) for this step.
                # Yellow (4s), all-red (2s), min_green (8s), max_green (60s), spillback (80%) stay 100% intact!
                caps = list(ctrl.mov_max_greens[j])
                for m in range(8):
                    if m in ev_movs:
                        caps[m] = ctrl.max_green
                    elif m in k.spec.mov_foes[next(iter(ev_movs))]:
                        caps[m] = ctrl.min_green
                ctrl.mov_max_greens[j] = caps
    return hook


def _run_one_task(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    base_cfg = load_grid_config()
    model_path = task.get("model_path")
    ctrl_name = str(task["ctrl"])
    sc = str(task["scenario"])
    seed = int(task["seed"])
    rp = Path(task["route_path"])
    ti = Path(task["tripinfo_path"])
    acct_ind = bool(task.get("acct_independent", True))
    cfg = _make_cfg(base_cfg, sc if sc in SCENARIOS else "morning", acct_independent=acct_ind)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))

    sn_cfg = None
    if task.get("noise", False):
        sn_cfg = SensorNoiseConfig(count_rel_noise=0.20, wait_rel_noise=0.30, invisible_veh_prob=0.10, seed=seed + 10000)

    rec_mode = task.get("recall_mode")
    bs_int = float(task.get("backstop_s", 0.0))
    bs_movs = set(task["backstop_movs"]) if task.get("backstop_movs") else None
    outage_w = tuple(task["outage_w"]) if task.get("outage_w") else None
    comm_drop = set(task["comm_drop"]) if task.get("comm_drop") else None
    dead_w = tuple(task["dead_w"]) if task.get("dead_w") else None
    blk_cfg = task.get("blocked_lane_cfg")
    ev_ids = set(task["ev_ids"]) if task.get("ev_ids") else None
    warmup_s = int(task.get("warmup_s", 300))
    total_s = int(task.get("total_s", 3900))

    if ctrl_name == "actuated":
        ctrl = ActuatedGridController(
            specs, cfg, green_extension_s=1.5, max_gap_s=2.5,
            sensor_noise_cfg=sn_cfg, recall_mode_override=rec_mode,
            backstop_interval_s=bs_int, backstop_movements=bs_movs,
        )
        if sn_cfg is not None and task.get("det_hash", False):
            ctrl.sensor = DeterministicHashSensorFeed(sn_cfg)
        hook = None
        if ev_ids and task.get("ev_priority", False):
            _h = _ev_legal_preempt_hook_factory(ev_ids)
            hook = lambda t, s, sm: _h(t, s, sm, ctrl)
        if dead_w is not None:
            # Handle dead detector at D2 for actuated via a small local hook wrapper
            dj, d_start, d_end = dead_w
            orig_step = ctrl.step_all
            def wrapped_step(sumo, vsc):
                if d_start <= ctrl._tick_i < d_end:
                    saved_ids = ctrl.j_ids
                    ctrl.j_ids = [jj for jj in saved_ids if jj != dj]
                    sm = orig_step(sumo, vsc)
                    ctrl.j_ids = saved_ids
                    cy_pos = (ctrl._tick_i - d_start) % 80
                    req = frozenset((0, 1)) if cy_pos < 20 else (frozenset() if cy_pos < 26 else (
                          frozenset((2, 3)) if cy_pos < 36 else (frozenset() if cy_pos < 42 else (
                          frozenset((4, 5)) if cy_pos < 56 else (frozenset() if cy_pos < 62 else (
                          frozenset((6, 7)) if cy_pos < 72 else frozenset()))))))
                    sm[dj] = ctrl.kernels[dj].step_second(sumo, req, vsc)
                    return sm
                return orig_step(sumo, vsc)
            ctrl.step_all = wrapped_step
        r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=warmup_s, total_s=total_s,
                             tripinfo_file=str(ti), step_hook=hook, blocked_lane_cfg=blk_cfg)
    else:
        model = PPO.load(str(model_path), device="cpu")
        hook = _ev_legal_preempt_hook_factory(ev_ids) if (ev_ids and task.get("ev_priority", False)) else None
        sfeed = DeterministicHashSensorFeed(sn_cfg) if (sn_cfg is not None and task.get("det_hash", False)) else None
        r = evaluate_shared_ppo_episode(
            model, str(rp), seed, cfg, specs, warmup_s=warmup_s, total_s=total_s, tripinfo_file=str(ti),
            sensor_noise_cfg=sn_cfg, recall_mode_override=rec_mode,
            backstop_interval_s=bs_int, backstop_movements=bs_movs,
            outage_window_s=outage_w, comm_drop_junctions=comm_drop,
            dead_detector_window=dead_w, blocked_lane_cfg=blk_cfg, step_hook=hook,
            sensor_feed_override=sfeed,
        )

    # Extra metrics (backlog-inclusive delay + EV travel time if applicable)
    sched = parse_route_departs_and_origins(rp)
    xm = compute_xml_metrics(ti, sched, warmup_s=float(warmup_s), total_s=float(total_s))
    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    ev_durs, ev_waits, other_waits = [], [], []
    if ev_ids:
        for trip in ET.parse(ti).getroot().findall("tripinfo"):
            vid = trip.attrib["id"]
            if float(trip.attrib["arrival"]) >= warmup_s:
                if vid in ev_ids:
                    ev_durs.append(float(trip.attrib["duration"]))
                    ev_waits.append(float(trip.attrib["waitingTime"]))
                else:
                    other_waits.append(float(trip.attrib["waitingTime"]))
    r.update({
        "suite": str(task["suite"]),
        "variant": str(task["variant"]),
        "controller": ctrl_name,
        "scenario": sc,
        "backlog_incl_delay_s": round(xm["backlog_incl_delay_s"], 4),
        "recall_per_h": round(float(r["recall_triggers"]) / meas_h, 2),
        "backstop_per_h": round(float(r["backstop_triggers"]) / meas_h, 2),
        "backstop_by_jm_json": json.dumps(r.get("backstop_by_jm", {})),
        "ev_travel_mean_s": round(float(np.mean(ev_durs)), 2) if ev_durs else np.nan,
        "ev_wait_mean_s": round(float(np.mean(ev_waits)), 2) if ev_waits else np.nan,
        "other_wait_mean_s": round(float(np.mean(other_waits)), 2) if other_waits else np.nan,
        "tripinfo_xml": str(ti.relative_to(ROOT)),
    })
    return r


def run_24h(ai_model_path: str, seed: int = 820113) -> pd.DataFrame:
    base_cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / base_cfg["network"]["net_file"], list(base_cfg["network"]["junction_ids"]))
    rp = DEM_DIR / f"day24h_seed{seed}.rou.xml"
    if not rp.exists():
        _generate_24h_route(base_cfg, seed, rp)
    rows = []
    for cname in ("actuated", "shared_ai"):
        ti = TI_DIR / f"day24h_{cname}_s{seed}.xml"
        if cname == "actuated":
            ctrl = ActuatedGridController(specs, base_cfg, green_extension_s=1.5, max_gap_s=2.5)
            r = run_grid_episode(str(rp), seed, ctrl, base_cfg, specs, warmup_s=0, total_s=86400, tripinfo_file=str(ti))
        else:
            model = PPO.load(ai_model_path, device="cpu")
            r = evaluate_shared_ppo_episode(model, str(rp), seed, base_cfg, specs, warmup_s=0, total_s=86400, tripinfo_file=str(ti))
        # Hourly breakdown from tripinfo XML
        hr_waits: dict[int, list[float]] = {h: [] for h in range(24)}
        for trip in ET.parse(ti).getroot().findall("tripinfo"):
            arr = float(trip.attrib["arrival"])
            if 0.0 <= arr < 86400.0:
                h = int(arr // 3600)
                hr_waits[h].append(float(trip.attrib["waitingTime"]))
        for h in range(24):
            rows.append({
                "controller": cname, "hour": h,
                "n_arrived": len(hr_waits[h]),
                "avg_wait_s": round(float(np.mean(hr_waits[h])), 2) if hr_waits[h] else 0.0,
                "total_tel": int(r["teleports"]),
                "total_col": int(r["collisions"]),
                "total_viol": int(r["safety_violations"]),
                "collapsed": bool(r["collapsed"]),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "stage3_24h_hourly.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ai-model", type=str, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--phase", choices=["safety_val", "robust_test", "day24h", "all"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    TI_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = load_grid_config()

    # Pre-generate all Stage 3 route files
    for sc in SCENARIOS:
        for s in S3_VAL_SEEDS:
            rp = DEM_DIR / f"val_{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(base_cfg, sc, s, rp)
        for s in S3_TEST_SEEDS:
            rp = DEM_DIR / f"test_{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(base_cfg, sc, s, rp)
    for s in S3_TEST_SEEDS:
        for tag, mult, rprob in [("p20", 1.20, None), ("p35", 1.35, None), ("r25", 1.0, 0.25)]:
            rp = DEM_DIR / f"stress_{tag}_s{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(_make_cfg(base_cfg, "morning", mult, rprob), "morning", s, rp)
        rp_sg = DEM_DIR / f"stress_surge_s{s}.rou.xml"
        if not rp_sg.exists():
            _generate_surge_route(base_cfg, s, rp_sg)
    ev_id_map: dict[int, list[str]] = {}
    for s in S3_TEST_SEEDS[:5]:
        rp_ev = DEM_DIR / f"ev_morning_s{s}.rou.xml"
        ev_id_map[s] = _generate_ev_route(base_cfg, "morning", s, rp_ev, n_ev=20)

    if args.phase in ("safety_val", "all"):
        variants = [
            ("optA_only", "accounting", 0.0, []),
            ("optA_r4_180", "accounting", 180.0, sorted(RIGHT_4)),
            ("optA_r4_240", "accounting", 240.0, sorted(RIGHT_4)),
            ("optA_m6_180", "accounting", 180.0, sorted(MINOR_6)),
            ("optA_m6_240", "accounting", 240.0, sorted(MINOR_6)),
        ]
        tasks = []
        for vname, rmode, bs, bmovs in variants:
            for cond, noise, acct_ind in [("clean", False, True), ("corr_10pct", True, False)]:
                for ctrl in ("actuated", "shared_ai"):
                    for sc in SCENARIOS:
                        for s in S3_VAL_SEEDS:
                            tasks.append({
                                "suite": f"safety_{cond}", "variant": vname, "ctrl": ctrl,
                                "model_path": args.ai_model, "scenario": sc, "seed": s,
                                "route_path": str(DEM_DIR / f"val_{sc}_s{s}.rou.xml"),
                                "tripinfo_path": str(TI_DIR / f"saf_{cond}_{vname}_{ctrl}_{sc}_s{s}.xml"),
                                "noise": noise, "acct_independent": acct_ind, "det_hash": True,
                                "recall_mode": rmode, "backstop_s": bs, "backstop_movs": bmovs,
                            })
        print(f"[Stage 3 Safety Val] Running {len(tasks)} runs on s3_val_5...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, fut in enumerate(as_completed([ex.submit(_run_one_task, t) for t in tasks]), 1):
                rows.append(fut.result())
                if i % 60 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}", flush=True)
        sdf = pd.DataFrame(rows)
        sdf.to_csv(OUT_DIR / "stage3_safety_layer_val_runs.csv", index=False)
        clean_base = sdf[(sdf["suite"] == "safety_clean") & (sdf["variant"] == "optA_only")].groupby("controller")["backlog_incl_delay_s"].mean().to_dict()
        summ = sdf.groupby(["suite", "variant", "controller"]).agg(
            bl_delay_s=("backlog_incl_delay_s", "mean"),
            wait_s=("avg_waiting_time_s", "mean"),
            maxw_worst=("max_waiting_time_s", "max"),
            tel=("teleports", "sum"),
            col=("collisions", "sum"),
            viol=("safety_violations", "sum"),
            collapsed=("collapsed", "sum"),
            recall_h=("recall_per_h", "mean"),
            backstop_h=("backstop_per_h", "mean"),
        ).reset_index()
        summ["clean_cost_pct"] = [
            round(100.0 * (r["bl_delay_s"] - clean_base[r["controller"]]) / clean_base[r["controller"]], 2)
            if r["suite"] == "safety_clean" else np.nan
            for _, r in summ.iterrows()
        ]
        summ.to_csv(OUT_DIR / "stage3_safety_layer_val_summary.csv", index=False)
        print("\n=== STAGE 3 SAFETY LAYER TRADE-OFF (s3_val_5) ===")
        print(summ.round(2).to_string(index=False), flush=True)

    if args.phase in ("robust_test", "all"):
        tasks = []
        # 1. Clean + Independent Noise + Outage + Comm Loss + Dead Detector (s3_test_10 x 3 scenarios)
        for sc in SCENARIOS:
            for s in S3_TEST_SEEDS:
                rp = str(DEM_DIR / f"test_{sc}_s{s}.rou.xml")
                for ctrl in ("actuated", "shared_ai"):
                    tasks.append({"suite": "clean", "variant": "base", "ctrl": ctrl, "model_path": args.ai_model,
                                  "scenario": sc, "seed": s, "route_path": rp,
                                  "tripinfo_path": str(TI_DIR / f"rt_clean_{ctrl}_{sc}_s{s}.xml")})
                    tasks.append({"suite": "noise_indep", "variant": "optA", "ctrl": ctrl, "model_path": args.ai_model,
                                  "scenario": sc, "seed": s, "route_path": rp, "noise": True, "acct_independent": True, "det_hash": True,
                                  "tripinfo_path": str(TI_DIR / f"rt_noise_{ctrl}_{sc}_s{s}.xml")})
                    tasks.append({"suite": "dead_det_D2", "variant": "15m", "ctrl": ctrl, "model_path": args.ai_model,
                                  "scenario": sc, "seed": s, "route_path": rp, "dead_w": ["D2", 1500, 2400],
                                  "tripinfo_path": str(TI_DIR / f"rt_dead_{ctrl}_{sc}_s{s}.xml")})
                tasks.append({"suite": "ai_outage_10m", "variant": "10m", "ctrl": "shared_ai", "model_path": args.ai_model,
                              "scenario": sc, "seed": s, "route_path": rp, "outage_w": [1500, 2100],
                              "tripinfo_path": str(TI_DIR / f"rt_outage_ai_{sc}_s{s}.xml")})
                tasks.append({"suite": "comm_drop_1j", "variant": "D2", "ctrl": "shared_ai", "model_path": args.ai_model,
                              "scenario": sc, "seed": s, "route_path": rp, "comm_drop": ["D2"],
                              "tripinfo_path": str(TI_DIR / f"rt_comm1_ai_{sc}_s{s}.xml")})
                tasks.append({"suite": "comm_drop_all", "variant": "all6", "ctrl": "shared_ai", "model_path": args.ai_model,
                              "scenario": sc, "seed": s, "route_path": rp, "comm_drop": ["D1","D2","D3","U1","U2","U3"],
                              "tripinfo_path": str(TI_DIR / f"rt_comm6_ai_{sc}_s{s}.xml")})

        # 2. Demand stress suite (morning, s3_test_10)
        for s in S3_TEST_SEEDS:
            for sname, rp_s, blk in [
                ("stress_p20", DEM_DIR / f"stress_p20_s{s}.rou.xml", None),
                ("stress_p35", DEM_DIR / f"stress_p35_s{s}.rou.xml", None),
                ("stress_surge", DEM_DIR / f"stress_surge_s{s}.rou.xml", None),
                ("stress_r25", DEM_DIR / f"stress_r25_s{s}.rou.xml", None),
                ("stress_laneblock", DEM_DIR / f"test_morning_s{s}.rou.xml", {"lane_id": "D2_to_D1_1", "start_s": 1500, "end_s": 2400}),
            ]:
                for ctrl in ("actuated", "shared_ai"):
                    tasks.append({"suite": sname, "variant": sname, "ctrl": ctrl, "model_path": args.ai_model,
                                  "scenario": "morning", "seed": s, "route_path": str(rp_s), "blocked_lane_cfg": blk,
                                  "tripinfo_path": str(TI_DIR / f"rt_{sname}_{ctrl}_s{s}.xml")})

        # 3. Emergency vehicles (20 EVs/run, morning, 5 seeds, legal priority ON vs OFF)
        for s in S3_TEST_SEEDS[:5]:
            rp_ev = str(DEM_DIR / f"ev_morning_s{s}.rou.xml")
            for ctrl in ("actuated", "shared_ai"):
                for prio in (False, True):
                    tasks.append({"suite": f"ev_prio_{int(prio)}", "variant": f"prio_{int(prio)}", "ctrl": ctrl,
                                  "model_path": args.ai_model, "scenario": "morning", "seed": s, "route_path": rp_ev,
                                  "ev_ids": ev_id_map[s], "ev_priority": prio,
                                  "tripinfo_path": str(TI_DIR / f"rt_ev_p{int(prio)}_{ctrl}_s{s}.xml")})

        print(f"[Stage 3 Robust Test] Running {len(tasks)} runs on s3_test_10...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, fut in enumerate(as_completed([ex.submit(_run_one_task, t) for t in tasks]), 1):
                rows.append(fut.result())
                if i % 60 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}", flush=True)
        rdf = pd.DataFrame(rows)
        rdf.to_csv(OUT_DIR / "stage3_robust_test_runs.csv", index=False)
        rsumm = rdf.groupby(["suite", "controller"]).agg(
            wait_s=("avg_waiting_time_s", "mean"),
            bl_delay_s=("backlog_incl_delay_s", "mean"),
            maxw_worst=("max_waiting_time_s", "max"),
            ev_travel_s=("ev_travel_mean_s", "mean"),
            other_wait_s=("other_wait_mean_s", "mean"),
            tel=("teleports", "sum"),
            col=("collisions", "sum"),
            viol=("safety_violations", "sum"),
            collapsed=("collapsed", "sum"),
            recall_h=("recall_per_h", "mean"),
        ).reset_index()
        rsumm.to_csv(OUT_DIR / "stage3_robust_test_summary.csv", index=False)
        print("\n=== STAGE 3 ROBUSTNESS SUMMARY (s3_test_10) ===")
        print(rsumm.round(2).to_string(index=False), flush=True)

    if args.phase in ("day24h", "all"):
        print("[Stage 3 24h Run] Running 24-hour time-varying sim (actuated vs shared_ai)...", flush=True)
        hdf = run_24h(args.ai_model)
        print("\n=== STAGE 3 24-HOUR RUN SUMMARY ===")
        print(hdf.groupby("controller").agg(
            total_veh=("n_arrived", "sum"),
            mean_wait=("avg_wait_s", "mean"),
            peak_hr_wait=("avg_wait_s", "max"),
            tel=("total_tel", "max"),
            col=("total_col", "max"),
            viol=("total_viol", "max"),
            collapsed=("collapsed", "max"),
        ).round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
