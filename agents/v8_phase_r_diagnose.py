"""Phase R: Roundabout Diagnosis (v8).

Answers: "Adaptive control should be able to copy a fixed-time plan, so why does
bb_opt_widened lose to ft_best_val on roundabouts (28.52 s vs 31.06 s over 24 h)?"

Strictly diagnostic & validation-only (NO test seeds touched, NO safety rules weakened):
  - Existing v5_val_5: [1120113, 1122217, 1124319, 1126429, 1128531]
  - Extra v8_rb_val_extra_5 (verified unused via git grep -wE): [4110113, 4112217, 4114319, 4116429, 4118531]

Outputs under results/v8_roundabouts/:
  - emulation_ablation_10val.csv
  - loss_breakdown_10val.csv
  - loss_breakdown_entries_10val.csv
  - bb_opt_v8_warm_params.json
  - bb_opt_v8_warm_10val.csv
  - phase_r_summary.json
  - phase_r_diagnosis.svg (dark grey/orange style)
"""

from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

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
from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ADJACENT_FOES,
    ENTRY_ORDER,
    PAIR_CROSS,
    PAIR_MAIN,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
FT_OLD_PATH = ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json"
FT_NEW_PATH = ROOT / "results" / "v5_roundabouts" / "round3" / "ft_retuned_30_120_plans.json"
BB_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
VAL_EXTRA_DIR = ROOT / "demand" / "v5_rb6" / "v8_val_extra"
OUT_DIR = ROOT / "results" / "v8_roundabouts"

VAL_5 = (1120113, 1122217, 1124319, 1126429, 1128531)
VAL_EXTRA_5 = (4110113, 4112217, 4114319, 4116429, 4118531)
VAL_10 = VAL_5 + VAL_EXTRA_5
SCENARIOS = ("morning", "evening", "offpeak")


def get_ft_best_val_plan(sc: str) -> dict[str, Any]:
    if sc in ("morning", "evening"):
        return json.loads(FT_OLD_PATH.read_text(encoding="utf-8"))[sc]
    return json.loads(FT_NEW_PATH.read_text(encoding="utf-8"))[sc]


class DiagnosticActuatedController(ActuatedRoundaboutController):
    """Diagnostic subclass isolating the exact structural gaps vs FixedTimeRoundaboutController.

    Does NOT alter any safety rule (yellow 4s, all-red 2s, minG 8s, maxG 60s, ring-full 80%).
    """

    def __init__(
        self,
        specs,
        cross_fairness_wait_s: float = 60.0,
        hold_clamp_max_s: float = 55.0,
        cross_min_hold_by_j: Optional[dict[str, float]] = None,
        skip_empty: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(specs, cross_fairness_wait_s=cross_fairness_wait_s, **kwargs)
        self.hold_clamp_max_s = float(hold_clamp_max_s)
        self.cross_min_hold_by_j: dict[str, float] = {
            j: float((cross_min_hold_by_j or {}).get(j, 0.0)) for j in self.j_ids
        }
        self.skip_empty = bool(skip_empty)

    def apply_tuner_params(self, **kwargs) -> None:
        main_h = kwargs.pop("main_min_hold_by_j", None)
        cross_h = kwargs.pop("cross_min_hold_by_j", None)
        super().apply_tuner_params(**kwargs)
        if main_h:
            for j, h in main_h.items():
                self.main_min_hold_by_j[j] = max(0.0, min(self.hold_clamp_max_s, float(h)))
        if cross_h:
            for j, h in cross_h.items():
                self.cross_min_hold_by_j[j] = max(0.0, min(self.hold_clamp_max_s, float(h)))

    def step_all(self, sumo, vsc: dict[str, float]) -> dict[str, dict[str, str]]:
        self.coord_ref_time += 1.0
        out: dict[str, dict[str, str]] = {}
        for j in self.j_ids:
            k = self.kernels[j]
            self._update_recall(sumo, j)
            should_yield = self._coord_yield_cross(sumo, j, vsc)
            cross_fair = self._cross_fairness_active(sumo, j)
            cyc_el = self._tick_i - self.cycle_start_t[j]
            main_hold_target = min(float(self.main_min_hold_by_j[j]), float(self.max_green))
            cross_hold_target = min(float(self.cross_min_hold_by_j[j]), float(self.max_green))

            for i in list(self.active_req[j]):
                if k.states[i] != "GREEN":
                    if k.states[i] in ("YELLOW", "ALL_RED"):
                        self.active_req[j].discard(i)
                    continue
                gapped = self._should_gap_out(sumo, j, i)
                hold_main = (
                    self.active_group[j] == "MAIN"
                    and (not self._active_is_recall[j][i])
                    and (not cross_fair)
                    and (
                        k.elapsed[i] < main_hold_target
                        or (
                            self.min_cycle_by_j[j] > 0.0
                            and cyc_el < self.min_cycle_by_j[j]
                            and k.elapsed[i] < min(self.hold_clamp_max_s, float(self.entry_max_greens[j][i]))
                        )
                    )
                )
                hold_cross = (
                    self.active_group[j] == "CROSS"
                    and (not self._active_is_recall[j][i])
                    and (k.elapsed[i] < cross_hold_target)
                )
                partner = (1 - i) if i < 2 else (5 - i)
                partner_active = (not self._active_is_recall[j][i]) and (
                    k.states[partner] == "GREEN" and partner in self.active_req[j]
                )
                capped = k.elapsed[i] >= self.entry_max_greens[j][i] and k.elapsed[i] >= self.min_green
                ring_blk = k.elapsed[i] >= self.min_green and k.is_ring_full_blocked(sumo, i, vsc)
                c_cut = self.active_group[j] == "CROSS" and should_yield and k.elapsed[i] >= self.min_green
                if (gapped and not partner_active and not hold_main and not hold_cross) or capped or ring_blk or c_cut:
                    if ring_blk:
                        k._tick_cut[i] = True
                    self.active_req[j].discard(i)
                    if capped and partner_active and k.elapsed[partner] >= self.min_green:
                        self.active_req[j].discard(partner)

            grp = self.active_group[j]
            if grp == "IDLE":
                mc = True if not self.skip_empty else any(self._has_call(sumo, j, i, vsc) for i in PAIR_MAIN)
                cc = True if not self.skip_empty else any(self._has_call(sumo, j, i, vsc) for i in PAIR_CROSS)
                if mc:
                    self.active_group[j] = "MAIN"; grp = "MAIN"; self.served_in_visit[j].clear()
                    self.cycle_start_t[j] = self._tick_i
                elif cc:
                    self.active_group[j] = "CROSS"; grp = "CROSS"; self.served_in_visit[j].clear()

            if grp in ("MAIN", "CROSS"):
                pair = PAIR_MAIN if grp == "MAIN" else PAIR_CROSS
                other_grp = "CROSS" if grp == "MAIN" else "MAIN"
                other_pair = PAIR_CROSS if grp == "MAIN" else PAIR_MAIN
                pair_clear = all(
                    k.states[i] == "RED" or (k.states[i] == "ALL_RED" and k.elapsed[i] + 1 >= k.all_red_time)
                    for i in pair
                )
                if not self.active_req[j] and pair_clear:
                    other_ok = (
                        (True if not self.skip_empty else self._cross_switch_allowed(sumo, j, vsc)) and not should_yield
                        if other_grp == "CROSS"
                        else (True if not self.skip_empty else any(self._has_call(sumo, j, i, vsc) for i in other_pair))
                    )
                    if other_ok:
                        self.active_group[j] = other_grp
                        grp = other_grp
                        pair = other_pair
                        self.served_in_visit[j].clear()
                        if grp == "MAIN":
                            self.cycle_start_t[j] = self._tick_i
                    elif (not self.skip_empty) or any(self._has_call(sumo, j, i, vsc) for i in pair):
                        self.served_in_visit[j].clear()
                    else:
                        self.active_group[j] = "IDLE"
                        grp = "IDLE"
                        self.served_in_visit[j].clear()

                if grp in ("MAIN", "CROSS"):
                    for i in pair:
                        l1 = self._l1_due(sumo, j, i, vsc)
                        l2 = (not l1) and self._l2_due(sumo, j, i, vsc)
                        if i in self.served_in_visit[j] and not (l1 or l2):
                            continue
                        if i not in self.active_req[j] and k.states[i] == "RED" and k.cooldown_s[i] == 0:
                            foes_clear = all(
                                k.states[f] == "RED"
                                or (k.states[f] == "ALL_RED" and k.elapsed[f] + 1 >= k.all_red_time)
                                for f in ADJACENT_FOES[i]
                            )
                            has_c = (True if not self.skip_empty else self._has_call(sumo, j, i, vsc))
                            if has_c and foes_clear:
                                raw = k.entry_has_call(sumo, i, self.sensor)
                                is_l1 = (not raw) and l1
                                is_l2 = (not raw) and l2
                                self._active_is_recall[j][i] = is_l1 or is_l2
                                self._probe_saw_motion[j][i] = False
                                if is_l2:
                                    self.backstop_triggers += 1
                                elif is_l1:
                                    self.recall_triggers += 1
                                self.active_req[j].add(i)
                                self.served_in_visit[j].add(i)

            out[j] = k.step_second(sumo, frozenset(self.active_req[j]), vsc)
        self._tick_started = True
        self._tick_i += 1
        return out


class ExactClockAdaptiveController(FixedTimeRoundaboutController):
    """Proof check: same RoundaboutKernel & rules, strict clock schedule."""
    pass


def _route_path(sc: str, seed: int) -> Path:
    if seed in VAL_5:
        return VAL_DIR / f"{sc}_s{seed}.rou.xml"
    return VAL_EXTRA_DIR / f"{sc}_s{seed}.rou.xml"


def _apply_v8_params(ctrl: DiagnosticActuatedController, p: dict[str, Any]) -> None:
    d_caps = [int(x) for x in p["d_caps"]]
    u_caps = [int(x) for x in p["u_caps"]]
    cyc = float(p["cycle_s"])
    ctrl.apply_tuner_params(
        entry_caps_by_j={"D1": d_caps, "D2": d_caps, "D3": d_caps, "U1": u_caps, "U2": u_caps, "U3": u_caps},
        ext_by_j={j: float(p["d_ext"] if j.startswith("D") else p["u_ext"]) for j in ctrl.j_ids},
        gap_by_j={j: float(p["d_gap"] if j.startswith("D") else p["u_gap"]) for j in ctrl.j_ids},
        offsets_by_j={
            "D1": 0.0, "D2": float(p["off_d2"]) % cyc, "D3": float(p["off_d3"]) % cyc,
            "U1": float(p["off_u1"]) % cyc, "U2": float(p["off_u2"]) % cyc, "U3": float(p["off_u3"]) % cyc,
        },
        cycle_s=cyc,
        coord_strength=float(p["coord_strength"]),
        main_min_hold_by_j={j: float(p.get("d_main_hold_s", 0.0) if j.startswith("D") else p.get("u_main_hold_s", 0.0)) for j in ctrl.j_ids},
        cross_min_hold_by_j={j: float(p.get("d_cross_hold_s", 0.0) if j.startswith("D") else p.get("u_cross_hold_s", 0.0)) for j in ctrl.j_ids},
        cross_call_threshold_by_j={j: int(p.get("d_cross_thr", 1) if j.startswith("D") else p.get("u_cross_thr", 1)) for j in ctrl.j_ids},
        min_cycle_by_j={j: float(p.get("min_cycle_s", 0.0)) for j in ctrl.j_ids},
    )


def _ft_to_v8_params(fp: dict[str, Any], ext: float = 5.0, gap: float = 8.0, cs: float = 0.0) -> dict[str, Any]:
    gm_d, gc_d = int(fp["greens_by_j"]["D1"][0]), int(fp["greens_by_j"]["D1"][1])
    gm_u, gc_u = int(fp["greens_by_j"]["U1"][0]), int(fp["greens_by_j"]["U1"][1])
    cyc = float(fp["cycle_s"])
    off = fp["offsets_by_j"]
    return {
        "d_ext": ext, "u_ext": ext, "d_gap": gap, "u_gap": gap,
        "d_caps": [gm_d, gm_d, gc_d, gc_d],
        "u_caps": [gm_u, gm_u, gc_u, gc_u],
        "d_main_hold_s": gm_d, "u_main_hold_s": gm_u,
        "d_cross_hold_s": gc_d, "u_cross_hold_s": gc_u,
        "d_cross_thr": 1, "u_cross_thr": 1,
        "min_cycle_s": 0,
        "cycle_s": cyc, "coord_strength": cs,
        "off_d2": float(off["D2"]), "off_d3": float(off["D3"]),
        "off_u1": float(off["U1"]), "off_u2": float(off["U2"]), "off_u3": float(off["U3"]),
    }


def _run_detailed_ep(
    sc: str, seed: int, variant: str, custom_params: Optional[dict[str, Any]] = None,
    warmup_s: int = 300, total_s: int = 3900, collect_entries: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import traci
    specs = parse_roundabout_specs(NET, META)
    fp = get_ft_best_val_plan(sc)
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    rp = _route_path(sc, seed)
    ti = OUT_DIR / "tmp_xml" / f"det_{os.getpid()}_{variant}_{sc}_{seed}.xml"
    ti.parent.mkdir(parents=True, exist_ok=True)

    if variant == "ft_best_val":
        ctrl = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
    elif variant == "bb_opt_widened":
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, bb_all[sc])
    elif variant == "emu_unmodified":
        # Maximum FT emulation allowed by UNMODIFIED ActuatedRoundaboutController (55s clamp, no cross hold, Rule 12 ON, skip empty)
        ctrl = ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
        apply_widened_params(ctrl, _ft_to_v8_params(fp, ext=5.0, gap=8.0, cs=0.0))
    elif variant == "emu_no_r12":
        ctrl = DiagnosticActuatedController(specs, cross_fairness_wait_s=0.0, hold_clamp_max_s=55.0, skip_empty=True)
        _apply_v8_params(ctrl, {**_ft_to_v8_params(fp, ext=5.0, gap=8.0, cs=0.0), "d_cross_hold_s": 0, "u_cross_hold_s": 0})
    elif variant == "emu_full_hold_no_r12":
        ctrl = DiagnosticActuatedController(specs, cross_fairness_wait_s=0.0, hold_clamp_max_s=60.0, skip_empty=True)
        _apply_v8_params(ctrl, _ft_to_v8_params(fp, ext=5.0, gap=8.0, cs=0.0))
    elif variant == "emu_noskip_full_hold_no_r12":
        ctrl = DiagnosticActuatedController(specs, cross_fairness_wait_s=0.0, hold_clamp_max_s=60.0, skip_empty=False)
        _apply_v8_params(ctrl, _ft_to_v8_params(fp, ext=5.0, gap=8.0, cs=0.0))
    elif variant == "bb_opt_v8_warm":
        assert custom_params is not None
        ctrl = DiagnosticActuatedController(specs, cross_fairness_wait_s=60.0, hold_clamp_max_s=60.0, skip_empty=True)
        _apply_v8_params(ctrl, custom_params)
    else:
        raise ValueError(variant)

    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    tel = col = pend_s = pend_e = switches = 0
    yellow_s = all_red_s = 0
    ring_occ_sum = ring_occ_max = 0.0
    ring_stuck_ticks = 0
    halted_sum = 0.0
    meas_ticks = 0
    prev_g: dict[tuple[str, int], bool] = {}

    # Per-entry halted-vehicle-seconds proxy (exact waiting time accrued per entry queue!)
    entry_wait_s: dict[tuple[str, str], float] = {(j, a): 0.0 for j in specs for a in ENTRY_ORDER}
    entry_veh_seen: dict[tuple[str, str], set[str]] = {(j, a): set() for j in specs for a in ENTRY_ORDER}

    cmd = [
        "sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
        "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ]
    traci.start(cmd)
    try:
        for t in range(total_s):
            tm = ctrl.step_all(traci, vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm)
            traci.simulationStep()
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
            if t == warmup_s:
                pend_s = len(traci.simulation.getPendingVehicles())
            if t >= warmup_s:
                meas_ticks += 1
                if t % 5 == 0:
                    occs = [ctrl.kernels[j].mean_ring_occupancy(traci, vsc) for j in specs]
                    mx = max(occs) if occs else 0.0
                    ring_occ_sum += float(np.mean(occs)) if occs else 0.0
                    ring_occ_max = max(ring_occ_max, mx)
                    if mx > 0.85:
                        ring_stuck_ticks += 1
                    if collect_entries:
                        for j, sp in specs.items():
                            for arm in ENTRY_ORDER:
                                for lid in sp.approach_lanes[arm]:
                                    h = int(traci.lane.getLastStepHaltingNumber(lid))
                                    halted_sum += h * 5.0
                                    entry_wait_s[(j, arm)] += h * 5.0
                for j, sp in specs.items():
                    for i, arm in enumerate(ENTRY_ORDER):
                        st = tm[j][sp.tls_ids[arm]]
                        hg = ("G" in st)
                        if "y" in st:
                            yellow_s += 1
                        elif not hg and ctrl.kernels[j].states[i] == "ALL_RED":
                            all_red_s += 1
                        if (j, i) in prev_g and not prev_g[(j, i)] and hg:
                            switches += 1
                        prev_g[(j, i)] = hg
            if t == total_s - 1:
                pend_e = len(traci.simulation.getPendingVehicles())
    finally:
        traci.close()

    waits, durs = [], []
    mw = 0.0; tot_dem = 0
    for tr in ET.parse(ti).getroot().findall("tripinfo"):
        dep, arr = float(tr.attrib["depart"]), float(tr.attrib["arrival"])
        wt, dur = float(tr.attrib["waitingTime"]), float(tr.attrib["duration"])
        if dep >= 0 and arr >= 0 and warmup_s <= arr <= total_s:
            waits.append(wt); durs.append(dur); mw = max(mw, wt)
        elif dep >= 0 and arr < 0:
            mw = max(mw, wt)
        if warmup_s <= max(0.0, dep) <= total_s:
            tot_dem += 1
    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_pct = 100.0 * (len(waits) / meas_h) / max(1.0, tot_dem / meas_h)
    collapsed = bool(tput_pct < 95.0 or (pend_e - pend_s) > 25)
    bl, _ = compute_bl_delay(ti, rp, warmup_s=float(warmup_s), total_s=float(total_s))
    ti.unlink(missing_ok=True)

    rf_skips = sum(ctrl.kernels[j].ring_full_skips for j in specs)
    rf_cuts = sum(ctrl.kernels[j].ring_full_cuts for j in specs)
    fair_ov = int(getattr(ctrl, "fairness_overrides", 0))
    occ_n = max(1, meas_ticks // 5)

    summary = {
        "variant": variant, "scenario": sc, "seed": int(seed),
        "bl_delay_s": round(float(bl), 4),
        "avg_wait_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_wait_s": round(float(mw), 4),
        "avg_queue": round(halted_sum / max(1, meas_ticks), 2),
        "tput_h": round(len(waits) / meas_h, 1),
        "tput_pct": round(tput_pct, 2),
        "switches_h": round(switches / meas_h, 1),
        "yellow_s_h": round(yellow_s / meas_h, 1),
        "all_red_s_h": round(all_red_s / meas_h, 1),
        "lost_time_s_h": round((yellow_s + all_red_s) / meas_h, 1),
        "ring_full_skips": int(rf_skips),
        "ring_full_cuts": int(rf_cuts),
        "fairness_overrides": int(fair_ov),
        "ring_occ_mean": round(ring_occ_sum / occ_n, 4),
        "ring_occ_max": round(ring_occ_max, 4),
        "ring_stuck_samples": int(ring_stuck_ticks),
        "teleports": int(tel), "collisions": int(col),
        "safety_violations": int(len(aud.violations)),
        "collapsed": collapsed,
    }
    entry_rows = []
    if collect_entries:
        for j in specs:
            for arm in ENTRY_ORDER:
                entry_rows.append({
                    "variant": variant, "scenario": sc, "seed": int(seed),
                    "junction": j, "arm": arm,
                    "halted_veh_s": round(entry_wait_s[(j, arm)], 1),
                    "approx_wait_per_veh_s": round(entry_wait_s[(j, arm)] / max(1, len(waits)), 3),
                })
    return summary, entry_rows


def _wk_det(task: dict[str, Any]):
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    return _run_detailed_ep(task["sc"], int(task["seed"]), task["variant"], task.get("params"))


def _sample_v8(rng: np.random.Generator, sc: str, base: Optional[dict[str, Any]], sigma: float) -> dict[str, Any]:
    if base is None:
        cyc = int(rng.integers(28, 125))
        gm_hi = min(60, max(10, cyc - 20))
        d_gm = int(rng.integers(8, gm_hi + 1))
        d_gc = int(np.clip(cyc - 12 - d_gm, 8, 60))
        u_gm = int(rng.integers(8, gm_hi + 1))
        u_gc = int(np.clip(cyc - 12 - u_gm, 8, 60))
        return {
            "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "d_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])),
            "u_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])),
            "d_caps": [d_gm, d_gm, d_gc, d_gc],
            "u_caps": [u_gm, u_gm, u_gc, u_gc],
            "d_main_hold_s": int(rng.integers(0, d_gm + 1)),
            "u_main_hold_s": int(rng.integers(0, u_gm + 1)),
            "d_cross_hold_s": int(rng.integers(0, d_gc + 1)),
            "u_cross_hold_s": int(rng.integers(0, u_gc + 1)),
            "d_cross_thr": int(rng.integers(1, 5)),
            "u_cross_thr": int(rng.integers(1, 5)),
            "min_cycle_s": int(rng.integers(0, min(cyc, 100) + 1)),
            "cycle_s": cyc,
            "coord_strength": round(float(rng.uniform(0.0, 0.6)), 3),
            "off_d2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_d3": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u1": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u3": round(float(rng.uniform(0.0, cyc)), 1),
        }
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 10 * sigma)), 28, 125))
    return {
        "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["d_ext"],
        "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["u_ext"],
        "d_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["d_gap"],
        "u_gap": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["u_gap"],
        "d_caps": [int(np.clip(base["d_caps"][i] + round(rng.normal(0, 5 * sigma)), 8, 60)) for i in range(4)],
        "u_caps": [int(np.clip(base["u_caps"][i] + round(rng.normal(0, 5 * sigma)), 8, 60)) for i in range(4)],
        "d_main_hold_s": int(np.clip(base["d_main_hold_s"] + round(rng.normal(0, 6 * sigma)), 0, 60)),
        "u_main_hold_s": int(np.clip(base["u_main_hold_s"] + round(rng.normal(0, 6 * sigma)), 0, 60)),
        "d_cross_hold_s": int(np.clip(base["d_cross_hold_s"] + round(rng.normal(0, 5 * sigma)), 0, 60)),
        "u_cross_hold_s": int(np.clip(base["u_cross_hold_s"] + round(rng.normal(0, 5 * sigma)), 0, 60)),
        "d_cross_thr": int(np.clip(base["d_cross_thr"] + round(rng.normal(0, 1.5 * sigma)), 1, 10)),
        "u_cross_thr": int(np.clip(base["u_cross_thr"] + round(rng.normal(0, 1.5 * sigma)), 1, 10)),
        "min_cycle_s": int(np.clip(base["min_cycle_s"] + round(rng.normal(0, 12 * sigma)), 0, 120)),
        "cycle_s": cyc,
        "coord_strength": round(float(np.clip(base["coord_strength"] + rng.normal(0, 0.15 * sigma), 0.0, 1.0)), 3),
        "off_d2": round(float((base["off_d2"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_d3": round(float((base["off_d3"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_u1": round(float((base["off_u1"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_u2": round(float((base["off_u2"] + rng.normal(0, 10 * sigma)) % cyc), 1),
        "off_u3": round(float((base["off_u3"] + rng.normal(0, 10 * sigma)) % cyc), 1),
    }


def _wk_opt(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    s, _ = _run_detailed_ep(task["sc"], int(task["seed"]), "bb_opt_v8_warm", task["params"], collect_entries=False)
    return {
        "cid": int(task["cid"]), "sc": task["sc"], "seed": int(task["seed"]),
        "bl": s["bl_delay_s"], "wait": s["avg_wait_s"],
        "col": int(s["collapsed"]),
        "bad": int(s["teleports"] + s["collisions"] + s["safety_violations"]),
    }


def _make_svg_chart(ablation_df: pd.DataFrame, warm_df: pd.DataFrame, out_path: Path) -> None:
    """Dark grey/orange diagnostic SVG chart matching v8 design system."""
    W, H = 880, 440
    bg, surf, bdr = "#0B0B0C", "#131315", "#232326"
    fg, mut, grey, orange = "#F2F2F0", "#A1A1A6", "#8A8A90", "#FF6A1A"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Roundabout diagnosis chart">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="32" y="38" fill="{fg}" font-family="Geist, system-ui, sans-serif" font-size="18" font-weight="600">Roundabout emulation gap by scenario (10 validation seeds)</text>',
        f'<text x="32" y="58" fill="{mut}" font-family="Geist, system-ui, sans-serif" font-size="14">Mean backlog-inclusive delay (s/veh). Grey = tuned fixed-time. Orange = adaptive variants.</text>',
    ]
    variants = [
        ("ft_best_val", "Tuned FT plan", grey),
        ("bb_opt_widened", "Original adaptive (v5)", "#C85216"),
        ("emu_unmodified", "Adaptive emulating FT (unmodified)", "#E2601A"),
        ("emu_no_r12", "Emulation, Rule 12 off", "#F07024"),
        ("emu_full_hold_no_r12", "Full 60 s + cross hold, Rule 12 off", "#F78742"),
        ("emu_noskip_full_hold_no_r12", "No skip-empty + full hold, Rule 12 off", "#FBA56D"),
        ("bb_opt_v8_warm", "Warm-started widened adaptive (Rule 12 on)", orange),
    ]
    comb = pd.concat([ablation_df, warm_df], ignore_index=True)
    panel_w = 258
    for si, sc in enumerate(SCENARIOS):
        px = 32 + si * 280
        py = 90
        lines.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="310" rx="8" fill="{surf}" stroke="{bdr}"/>')
        title = {"morning": "Morning peak", "evening": "Evening peak", "offpeak": "Off-peak"}[sc]
        lines.append(f'<text x="{px+16}" y="{py+28}" fill="{fg}" font-family="Geist, system-ui, sans-serif" font-size="15" font-weight="600">{title}</text>')
        sub = comb[comb["scenario"] == sc]
        max_v = max(10.0, float(sub["bl_delay_s"].max()) * 1.12)
        for vi, (vk, _, col) in enumerate(variants):
            vsub = sub[sub["variant"] == vk]
            if vsub.empty:
                continue
            val = float(vsub["bl_delay_s"].mean())
            by = py + 50 + vi * 36
            bw = max(2.0, (val / max_v) * (panel_w - 86))
            lines.append(f'<text x="{px+16}" y="{by-3}" fill="{mut}" font-family="Geist, system-ui, sans-serif" font-size="11">{vk.replace("emu_noskip_full_hold_no_r12","No skip + full hold").replace("emu_full_hold_no_r12","Full 60s + cross hold").replace("emu_no_r12","Rule 12 off").replace("emu_unmodified","Unmodified emulation").replace("bb_opt_widened","Original adaptive").replace("bb_opt_v8_warm","Warm-start adaptive").replace("ft_best_val","Tuned FT plan")}</text>')
            lines.append(f'<rect x="{px+16}" y="{by+2}" width="{bw:.1f}" height="14" rx="3" fill="{col}"/>')
            lines.append(f'<text x="{px+22+bw:.1f}" y="{by+13}" fill="{fg}" font-family="Geist Mono, monospace" font-size="11">{val:.1f}s</text>')
    lines.append(f'<text x="32" y="424" fill="{mut}" font-family="Geist, system-ui, sans-serif" font-size="12">Simulation only. Chandigarh-style geometry; traffic not validated against real counts.</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)
    VAL_EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))

    # 1. Generate 5 extra validation seeds (strictly unused before Phase R)
    for sc in SCENARIOS:
        sd = cfg["demand"]["scenarios"][sc]
        for s in VAL_EXTRA_5:
            rp = VAL_EXTRA_DIR / f"{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"])

    # 2. Emulation ablation + loss breakdown across 10 validation seeds
    variants = [
        "ft_best_val",
        "bb_opt_widened",
        "emu_unmodified",
        "emu_no_r12",
        "emu_full_hold_no_r12",
        "emu_noskip_full_hold_no_r12",
    ]
    tasks = [{"sc": sc, "seed": s, "variant": v} for sc in SCENARIOS for s in VAL_10 for v in variants]
    print(f"[Phase R] Running {len(tasks)} diagnostic episodes (6 variants x 3 scenarios x 10 val seeds)...", flush=True)
    sum_rows, ent_rows = [], []
    done = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(_wk_det, t) for t in tasks]):
            sr, er = fut.result()
            sum_rows.append(sr)
            ent_rows.extend(er)
            done += 1
            if done % 30 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} ({(time.time()-t0)/60.0:.1f} min)", flush=True)

    df_ab = pd.DataFrame(sum_rows).sort_values(["scenario", "variant", "seed"])
    df_ent = pd.DataFrame(ent_rows)
    df_ab.to_csv(OUT_DIR / "emulation_ablation_10val.csv", index=False)
    df_ent.to_csv(OUT_DIR / "loss_breakdown_entries_10val.csv", index=False)

    print("\n=== Emulation Ablation (10 Validation Seeds Mean) ===")
    grp = df_ab.groupby(["scenario", "variant"]).agg(
        bl=("bl_delay_s", "mean"),
        wait=("avg_wait_s", "mean"),
        sw=("switches_h", "mean"),
        lost=("lost_time_s_h", "mean"),
        rf_sk=("ring_full_skips", "mean"),
        rf_ct=("ring_full_cuts", "mean"),
        r12=("fairness_overrides", "mean"),
        occ=("ring_occ_mean", "mean"),
        col=("collapsed", "sum"),
        tel=("teleports", "sum"),
        viol=("safety_violations", "sum"),
    ).round(2)
    print(grp.to_string(), flush=True)
    grp.to_csv(OUT_DIR / "loss_breakdown_10val.csv")

    # 3. Warm-start widened optimiser on v5_val_5 ONLY (equal budget: 2 gens x 18 cands x 3 seeds + top-4 x 5 = 128 evals!)
    rng = np.random.default_rng(20261225)
    warm_params: dict[str, Any] = {}
    bb_orig = json.loads(BB_PATH.read_text(encoding="utf-8"))
    for sc in SCENARIOS:
        print(f"\n[Phase R] Warm-start widened BB-Opt '{sc}' (128 evals on v5_val_5)...", flush=True)
        fp = get_ft_best_val_plan(sc)
        seed_ft = _ft_to_v8_params(fp, ext=3.0, gap=4.0, cs=0.0)
        seed_ft_tight = _ft_to_v8_params(fp, ext=1.0, gap=2.0, cs=0.0)
        seed_orig = dict(bb_orig[sc])
        seed_orig.setdefault("d_cross_hold_s", 0)
        seed_orig.setdefault("u_cross_hold_s", 0)
        elites: list[dict[str, Any]] = []
        best_sc = (999, 999, 1e9)
        best_c = None
        for gen in range(2):
            if gen == 0:
                cands = [seed_ft, seed_ft_tight, seed_orig]
                for _ in range(15):
                    base_p = seed_ft if rng.random() < 0.5 else None
                    cands.append(_sample_v8(rng, sc, base_p, sigma=0.7))
            else:
                cands = [_sample_v8(rng, sc, elites[k % len(elites)], sigma=0.45) for k in range(18)]
                cands[0] = elites[0]
            bt = [{"cid": gen * 100 + k, "sc": sc, "seed": s, "params": cands[k]} for k in range(18) for s in VAL_5[:3]]
            rows = []
            with ProcessPoolExecutor(max_workers=10) as ex:
                for fut in as_completed([ex.submit(_wk_opt, t) for t in bt]):
                    rows.append(fut.result())
            bg = pd.DataFrame(rows).groupby("cid").agg(
                bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")
            ).reset_index().sort_values(["bad", "col", "bl"])
            elites = [cands[int(c) % 100] for c in list(bg.head(4)["cid"])]
            br = bg.iloc[0]
            print(f"  gen {gen}: best_3s bl={br['bl']:.2f}s wait={br['wt']:.2f}s col={int(br['col'])}/3 bad={int(br['bad'])}", flush=True)
            if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
                best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"]))
                best_c = cands[int(br["cid"]) % 100]
        pool = [best_c] + elites[:3]
        ct = [{"cid": i, "sc": sc, "seed": s, "params": pool[i]} for i in range(len(pool)) for s in VAL_5]
        with ProcessPoolExecutor(max_workers=10) as ex:
            crows = [fut.result() for fut in as_completed([ex.submit(_wk_opt, t) for t in ct])]
        cg = pd.DataFrame(crows).groupby("cid").agg(
            bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")
        ).reset_index().sort_values(["bad", "col", "bl"])
        w = cg.iloc[0]
        p = dict(pool[int(w["cid"])])
        p.update({
            "val5_bl_s": round(float(w["bl"]), 3),
            "val5_wait_s": round(float(w["wt"]), 3),
            "val5_col": int(w["col"]),
            "val5_bad": int(w["bad"]),
        })
        warm_params[sc] = p
        print(f"  -> CONFIRMED [{sc}]: bl={w['bl']:.2f}s col={int(w['col'])}/5 bad={int(w['bad'])} cyc={p['cycle_s']} caps={p['d_caps']} hold=({p['d_main_hold_s']},{p['d_cross_hold_s']})", flush=True)

    (OUT_DIR / "bb_opt_v8_warm_params.json").write_text(json.dumps(warm_params, indent=2), encoding="utf-8")

    # 4. Evaluate warm-started winner on ALL 10 validation seeds
    wt_tasks = [{"sc": sc, "seed": s, "variant": "bb_opt_v8_warm", "params": warm_params[sc]} for sc in SCENARIOS for s in VAL_10]
    warm_rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_wk_det, t) for t in wt_tasks]):
            sr, _ = fut.result()
            warm_rows.append(sr)
    df_warm = pd.DataFrame(warm_rows).sort_values(["scenario", "seed"])
    df_warm.to_csv(OUT_DIR / "bb_opt_v8_warm_10val.csv", index=False)

    # 5. Summary JSON with paired bootstrap CIs vs ft_best_val on 10 val seeds
    summary: dict[str, Any] = {"elapsed_min": round((time.time() - t0) / 60.0, 2), "val_10": {}}
    for sc in SCENARIOS:
        ft_v = df_ab[(df_ab["scenario"] == sc) & (df_ab["variant"] == "ft_best_val")].sort_values("seed")["bl_delay_s"].to_numpy()
        orig_v = df_ab[(df_ab["scenario"] == sc) & (df_ab["variant"] == "bb_opt_widened")].sort_values("seed")["bl_delay_s"].to_numpy()
        warm_v = df_warm[df_warm["scenario"] == sc].sort_values("seed")["bl_delay_s"].to_numpy()
        summary["val_10"][sc] = {
            "ft_best_val_s": round(float(ft_v.mean()), 3),
            "bb_opt_widened_s": round(float(orig_v.mean()), 3),
            "bb_opt_v8_warm_s": round(float(warm_v.mean()), 3),
            "orig_vs_ft": paired_bootstrap_ci(orig_v, ft_v),
            "warm_vs_ft": paired_bootstrap_ci(warm_v, ft_v),
            "warm_vs_orig": paired_bootstrap_ci(warm_v, orig_v),
            "emulation_means": {
                v: round(float(df_ab[(df_ab["scenario"] == sc) & (df_ab["variant"] == v)]["bl_delay_s"].mean()), 3)
                for v in variants
            },
        }
    # Weighted 24h proxy (8h morning/evening? In round3 profile: 4h morning 6-10, 4h evening 16-20, 16h offpeak)
    # Use approximate trip-count weighting too: peak ~3,240 vph, offpeak ~1,296 vph -> 4*3240=12960 M, 12960 E, 16*1296=20736 O
    w_m, w_e, w_o = 12960.0, 12960.0, 20736.0
    wt_tot = w_m + w_e + w_o
    for key in ("ft_best_val_s", "bb_opt_widened_s", "bb_opt_v8_warm_s"):
        summary[f"trip_weighted_24h_proxy_{key}"] = round(
            (w_m * summary["val_10"]["morning"][key] + w_e * summary["val_10"]["evening"][key] + w_o * summary["val_10"]["offpeak"][key]) / wt_tot,
            3,
        )
    (OUT_DIR / "phase_r_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _make_svg_chart(df_ab, df_warm, OUT_DIR / "phase_r_diagnosis.svg")
    print("\n=== Phase R Validation Summary ===")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[Phase R] DONE in {(time.time() - t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
