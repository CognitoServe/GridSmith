"""Cycle-level 6-junction Stage D PPO environment & frozen Stage D v2 zero-shot wrapper for Chandigarh 3x2 grid.

Zero-shot wrapper feeds Dakshin Marg (D1, D2, D3) and Udyog Path (U1, U2, U3) as two parallel
3-junction corridors into the UNCHANGED frozen Stage D v2 checkpoint (171-D obs -> 43-D action).

Retuned Stage D 3x2 grid agent controls the full 6-junction grid jointly every cycle:
  - 357-D obs: 6 junctions x 8 movements x 6 stats + 14 directed grid links x 4 stats + 13 cycle/plan stats
  - 85-D action: 48 mov max-green trims + 6 gaps + 24 ring orders + 1 cycle delta + 5 offset trims + 1 coord strength
All hard safety rules (yellow 4s, all-red 2s, minG 8s, maxG 60s, skip empty, 80% spillback, Option A recall)
stay strictly enforced inside GridDualRingKernel at every 1-second tick.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import traci

from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    BAR_RING_KEYS,
    MOVEMENT_INDEX,
    MOVEMENT_NAMES,
    RING_MOVEMENTS,
    CoordinatedActuatedGridController,
    GridSafetyAuditor,
    JunctionNetSpec,
    load_grid_config,
    parse_grid_network_specs,
)
from envs.sensor_noise import SensorFeed, SensorNoiseConfig

ROOT = Path(__file__).resolve().parent.parent

# All 14 directed internal links covering all 4 grid adjacency directions (NW, SE, SW, NE)
INTERNAL_GRID_SLOTS: tuple[tuple[str, str], ...] = (
    ("D2", "NW_SL"), ("D1", "SE_SL"),  # D1 <-> D2 (Dakshin)
    ("D3", "NW_SL"), ("D2", "SE_SL"),  # D2 <-> D3 (Dakshin)
    ("U2", "NW_SL"), ("U1", "SE_SL"),  # U1 <-> U2 (Udyog)
    ("U3", "NW_SL"), ("U2", "SE_SL"),  # U2 <-> U3 (Udyog)
    ("U1", "NE_SL"), ("D1", "SW_SL"),  # D1 <-> U1 (Sarovar)
    ("U2", "NE_SL"), ("D2", "SW_SL"),  # D2 <-> U2 (Sukhna)
    ("U3", "NE_SL"), ("D3", "SW_SL"),  # D3 <-> U3 (Chandi)
)
GRID_OBS_DIM = 6 * 8 * 6 + len(INTERNAL_GRID_SLOTS) * 4 + 13  # 288 + 56 + 13 = 357
GRID_ACT_DIM = 6 * 8 + 6 + 6 * 4 + 1 + 5 + 1                   # 48 + 6 + 24 + 7 = 85


class _GridCycleTracker:
    """Tracks per-tick queues, served flows, residual queues, waits, collisions, and teleports."""

    def __init__(self, specs: dict[str, JunctionNetSpec], sensor: SensorFeed, fairness_thresh_s: float = 90.0) -> None:
        self.specs = specs
        self.j_ids = list(specs.keys())
        self.sensor = sensor
        self.fairness_thresh_s = float(fairness_thresh_s)
        self.unique_lanes: dict[str, tuple[str, ...]] = {}
        self.all_unique_lanes: list[str] = []
        seen_all: set[str] = set()
        for j in self.j_ids:
            u: list[str] = []
            seen: set[str] = set()
            for m in range(8):
                for l_id in specs[j].mov_in_lanes[m]:
                    if l_id not in seen:
                        seen.add(l_id); u.append(l_id)
                    if l_id not in seen_all:
                        seen_all.add(l_id); self.all_unique_lanes.append(l_id)
            self.unique_lanes[j] = tuple(u)
        self.prev_states = {j: ["RED"] * 8 for j in self.j_ids}
        self.prev_vehs: dict[str, list[set[str]]] = {j: [set() for _ in range(8)] for j in self.j_ids}
        self.reset_window(0)

    def reset_window(self, pending_now: int) -> None:
        self.ticks = 0
        self.served = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.halted_sum = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.halted_max = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.res_q_sum = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.res_q_max = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.res_q_cnt = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.max_wait_s = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.all_res_qs: list[float] = []
        self.total_halted_sum = 0.0
        self.total_excess_wait_sum = 0.0
        self.teleports_sum = 0
        self.collisions_sum = 0
        self.pending_start = int(pending_now)
        self.pending_end = int(pending_now)

    def record_tick(self, sumo, ctrl: CoordinatedActuatedGridController) -> None:
        self.ticks += 1
        self.teleports_sum += int(sumo.simulation.getStartingTeleportNumber())
        self.collisions_sum += int(sumo.simulation.getCollidingVehiclesNumber())
        self.pending_end = int(len(sumo.simulation.getPendingVehicles()))

        # Total halted + fairness excess across unique lanes
        for l_id in self.all_unique_lanes:
            self.total_halted_sum += float(sumo.lane.getLastStepHaltingNumber(l_id))
            for vid in sumo.lane.getLastStepVehicleIDs(l_id):
                w = float(sumo.vehicle.getWaitingTime(vid))
                if w > self.fairness_thresh_s:
                    self.total_excess_wait_sum += (w - self.fairness_thresh_s)

        for j in self.j_ids:
            k = ctrl.kernels[j]
            for m in range(8):
                curr_v: set[str] = set()
                h_m = 0
                mw = 0.0
                for l_id in k.spec.mov_in_lanes[m]:
                    is_sh = l_id in k.shared_lanes
                    vids = self.sensor.lane_vehicle_ids(sumo, l_id) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(l_id)
                    for vid in vids:
                        if is_sh and not k._veh_wants_movement(sumo, vid, m):
                            continue
                        curr_v.add(vid)
                        if float(sumo.vehicle.getSpeed(vid)) < 0.1:
                            h_m += 1
                        w = self.sensor.vehicle_wait_s(sumo, vid)
                        if w > mw:
                            mw = w
                if mw > self.max_wait_s[j][m]:
                    self.max_wait_s[j][m] = mw
                self.halted_sum[j][m] += h_m
                if h_m > self.halted_max[j][m]:
                    self.halted_max[j][m] = h_m
                st = k.states[m]
                if st in ("GREEN", "YELLOW"):
                    self.served[j][m] += len(self.prev_vehs[j][m] - curr_v)
                if self.prev_states[j][m] == "GREEN" and st != "GREEN":
                    self.res_q_sum[j][m] += h_m
                    self.res_q_cnt[j][m] += 1.0
                    if h_m > self.res_q_max[j][m]:
                        self.res_q_max[j][m] = h_m
                    self.all_res_qs.append(float(h_m))
                self.prev_vehs[j][m] = curr_v
                self.prev_states[j][m] = st

    def build_grid_obs(self, sumo, ctrl: CoordinatedActuatedGridController, vsc: dict[str, float],
                       last_cycle_s: float, last_cs: float, last_trims: list[float], base_plan: dict[str, Any]) -> np.ndarray:
        dt = max(1.0, float(self.ticks))
        feats: list[float] = []
        tot_served = 0.0
        for j in self.j_ids:
            for m in range(8):
                flow_vph = self.served[j][m] * (3600.0 / dt)
                tot_served += self.served[j][m]
                h_mean = self.halted_sum[j][m] / dt
                h_max = self.halted_max[j][m]
                rc = max(1.0, self.res_q_cnt[j][m])
                res_mean = (self.res_q_sum[j][m] / rc) if self.res_q_cnt[j][m] > 0 else 0.0
                res_max = self.res_q_max[j][m]
                feats.extend([
                    flow_vph / 1800.0,
                    h_mean / 25.0,
                    h_max / 25.0,
                    res_mean / 10.0,
                    res_max / 10.0,
                    self.max_wait_s[j][m] / 120.0,
                ])

        for j_down, m_name in INTERNAL_GRID_SLOTS:
            k_down = ctrl.kernels[j_down]
            m_idx = MOVEMENT_INDEX[m_name]
            m_r_idx = MOVEMENT_INDEX[m_name.replace("_SL", "_R")]
            lanes = tuple(dict.fromkeys(k_down.spec.mov_in_lanes[m_idx] + k_down.spec.mov_in_lanes[m_r_idx]))
            halted = 0
            moving = 0
            occ_m = 0.0
            tot_len = 0.0
            for l_id in lanes:
                tot_len += k_down.spec.lane_lengths[l_id]
                vids = self.sensor.lane_vehicle_ids(sumo, l_id) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(l_id)
                h_l = sum(1 for v in vids if float(sumo.vehicle.getSpeed(v)) < 0.1)
                halted += h_l
                moving += max(0, len(vids) - h_l)
                occ_m += len(vids) * 6.5
            dens = (occ_m / tot_len) if tot_len > 0 else 0.0
            down_full = float(k_down.movement_downstream_fullness(sumo, m_idx, vsc))
            feats.extend([dens, moving / 25.0, halted / 25.0, down_full])

        pending_now = int(len(sumo.simulation.getPendingVehicles()))
        feats.extend([
            float(last_cycle_s) / 120.0,
            float(last_cs),
            float(pending_now) / 25.0,
            (tot_served * 3600.0 / dt) / 10000.0,
            float(base_plan.get("cycle_s", 82.0)) / 120.0,
            float(base_plan.get("measured_speed_mps", 12.0)) / 14.0,
            float(base_plan.get("busiest_ds", 0.9)),
            float(base_plan.get("coord_strength", 0.0)),
        ])
        feats.extend([float(x) / 60.0 for x in last_trims])
        return np.clip(np.asarray(feats, dtype=np.float32), -2.5, 2.5)

    def build_corridor_171d_obs(
        self, sumo, ctrl: CoordinatedActuatedGridController, j_triple: tuple[str, str, str],
        vsc: dict[str, float], last_cycle_s: float, last_r12: float, last_r23: float, last_cs: float, base_plan: dict[str, Any]
    ) -> np.ndarray:
        """Exact 171-D observation matching frozen 3-junction Stage D v2 checkpoint."""
        dt = max(1.0, float(self.ticks))
        feats: list[float] = []
        tot_served = 0.0
        for j in j_triple:
            for m in range(8):
                flow_vph = self.served[j][m] * (3600.0 / dt)
                tot_served += self.served[j][m]
                h_mean = self.halted_sum[j][m] / dt
                h_max = self.halted_max[j][m]
                rc = max(1.0, self.res_q_cnt[j][m])
                res_mean = (self.res_q_sum[j][m] / rc) if self.res_q_cnt[j][m] > 0 else 0.0
                res_max = self.res_q_max[j][m]
                feats.extend([
                    flow_vph / 1800.0, h_mean / 25.0, h_max / 25.0,
                    res_mean / 10.0, res_max / 10.0, self.max_wait_s[j][m] / 120.0,
                ])
        # 4 internal corridor links: (j1->j2 SE_SL, j2->j1 NW_SL, j2->j3 SE_SL, j3->j2 NW_SL)
        # Note: in synthetic_3j EB went j1->j2->j3 and WB went j3->j2->j1; map SE_SL->EB, NW_SL->WB!
        c_slots = [
            (j_triple[1], "SE_SL"), (j_triple[0], "NW_SL"),
            (j_triple[2], "SE_SL"), (j_triple[1], "NW_SL"),
        ]
        for j_down, mn in c_slots:
            k_down = ctrl.kernels[j_down]
            mi = MOVEMENT_INDEX[mn]
            mr = MOVEMENT_INDEX[mn.replace("_SL", "_R")]
            lanes = tuple(dict.fromkeys(k_down.spec.mov_in_lanes[mi] + k_down.spec.mov_in_lanes[mr]))
            halted = moving = 0
            occ_m = tot_len = 0.0
            for l_id in lanes:
                tot_len += k_down.spec.lane_lengths[l_id]
                vids = self.sensor.lane_vehicle_ids(sumo, l_id) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(l_id)
                hl = sum(1 for v in vids if float(sumo.vehicle.getSpeed(v)) < 0.1)
                halted += hl
                moving += max(0, len(vids) - hl)
                occ_m += len(vids) * 7.0
            feats.extend([(occ_m / tot_len) if tot_len > 0 else 0.0, moving / 20.0, halted / 20.0,
                          float(k_down.movement_downstream_fullness(sumo, mi, vsc))])
        pend = int(len(sumo.simulation.getPendingVehicles()))
        feats.extend([
            float(last_cycle_s) / 120.0, float(last_r12) / 60.0, float(last_r23) / 60.0,
            float(last_cs), pend / 20.0, (tot_served * 3600.0 / dt) / 5000.0,
            float(base_plan.get("cycle_s", 74.0)) / 120.0,
            float(base_plan.get("measured_speed_mps", 13.89)) / 14.0,
            float(base_plan.get("busiest_ds", 0.9)),
            float(base_plan.get("base_rel_12_s", 0.0)) / 60.0,
            float(base_plan.get("coord_strength", 0.0)),
        ])
        return np.clip(np.asarray(feats, dtype=np.float32), -2.5, 2.5)

    def compute_reward(self) -> float:
        dt = max(1.0, float(self.ticks))
        mean_h = self.total_halted_sum / dt
        mean_ex = self.total_excess_wait_sum / dt
        mean_rq = float(np.mean(self.all_res_qs)) if self.all_res_qs else 0.0
        bl_grow = max(0.0, float(self.pending_end - self.pending_start))
        scale_t = 60.0 / max(15.0, dt)
        cost = (
            1.0 * mean_h
            + 0.08 * mean_ex
            + 0.15 * (bl_grow * scale_t + 0.1 * float(self.pending_end))
            + 5.0 * max(0.0, mean_rq - 1.5)
            + 50.0 * float(self.teleports_sum + self.collisions_sum) * scale_t
        )
        return float(-0.025 * cost)


def decode_grid_action(
    action: np.ndarray,
    j_ids: list[str],
    base_plan: dict[str, Any],
    min_g: int = 8,
    max_g: int = 60,
) -> dict[str, Any]:
    arr = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
    assert arr.size == GRID_ACT_DIM, f"Expected {GRID_ACT_DIM}, got {arr.size}"
    idx = 0
    mov_max_greens: dict[str, list[int]] = {}
    splits = base_plan.get("splits_by_j", {})
    for j in j_ids:
        caps: list[int] = []
        js = splits.get(j, {})
        for mn in MOVEMENT_NAMES:
            lo = 12 if mn.endswith("_SL") else min_g
            hi = max_g
            base_c = float(max(lo, min(hi, int(js.get(mn, 20)))))
            a = float(arr[idx]); idx += 1
            vf = base_c + (a * (hi - base_c) if a >= 0.0 else a * (base_c - lo))
            caps.append(max(min_g, min(max_g, int(round(vf)))))
        mov_max_greens[j] = caps

    gaps: dict[str, float] = {}
    for j in j_ids:
        a = float(arr[idx]); idx += 1
        gaps[j] = 2.0 if a < -0.22 else (4.0 if a > 0.22 else 3.0)

    orders: dict[str, dict[tuple[str, int], tuple[int, ...]]] = {}
    for j in j_ids:
        om: dict[tuple[str, int], tuple[int, ...]] = {}
        for key in BAR_RING_KEYS:
            seq = RING_MOVEMENTS[key]
            om[key] = seq if float(arr[idx]) >= 0.0 else tuple(reversed(seq))
            idx += 1
        orders[j] = om

    a_cyc = float(arr[idx]); idx += 1
    base_c = float(base_plan.get("cycle_s", 82.0))
    cycle_s = float(int(round(np.clip(base_c + a_cyc * 24.0, 56.0, 150.0))))

    trims = [round(float(arr[idx + k]) * 20.0 * 2.0) / 2.0 for k in range(5)]
    idx += 5
    base_off = base_plan.get("offsets_by_j", {})
    # D1 anchored at 0; D2, D3, U1, U2, U3 trimmed relative to live wave offsets
    offsets: dict[str, float] = {"D1": 0.0}
    for k, j in enumerate(("D2", "D3", "U1", "U2", "U3")):
        offsets[j] = float((float(base_off.get(j, 0.0)) + trims[k]) % cycle_s)

    a_cs = float(arr[idx])
    cs_base = float(np.clip(float(base_plan.get("coord_strength", 0.0)), 0.0, 1.0))
    cs = float(np.clip(cs_base + (a_cs * (1.0 - cs_base) if a_cs >= 0.0 else a_cs * cs_base), 0.0, 1.0))
    return {
        "mov_max_greens_by_j": mov_max_greens,
        "max_gap_by_j": gaps,
        "ring_order_by_j": orders,
        "cycle_s": cycle_s,
        "offsets_by_j": offsets,
        "trims_s": trims,
        "coord_strength": cs,
    }


def _apply_frozen_43d_to_corridor(
    arr: np.ndarray, j_triple: tuple[str, str, str], base_plan: dict[str, Any], min_g: int = 8, max_g: int = 60
) -> tuple[dict[str, list[int]], dict[str, float], dict[str, dict[tuple[str, int], tuple[int, ...]]], float, dict[str, float], float]:
    """Decode frozen 3-junction 43-D Stage D v2 action onto one parallel 3-junction corridor."""
    arr = np.clip(np.asarray(arr, dtype=np.float32).reshape(-1), -1.0, 1.0)
    idx = 0
    caps_by_j: dict[str, list[int]] = {}
    splits = base_plan.get("splits_by_j", {})
    for j in j_triple:
        caps = []
        js = splits.get(j, {})
        for mn in MOVEMENT_NAMES:
            lo = 12 if mn.endswith("_SL") else min_g
            hi = max_g
            bc = float(max(lo, min(hi, int(js.get(mn, 20)))))
            a = float(arr[idx]); idx += 1
            vf = bc + (a * (hi - bc) if a >= 0.0 else a * (bc - lo))
            caps.append(max(min_g, min(max_g, int(round(vf)))))
        caps_by_j[j] = caps
    gaps_by_j = {}
    for j in j_triple:
        a = float(arr[idx]); idx += 1
        gaps_by_j[j] = 2.0 if a < -0.22 else (4.0 if a > 0.22 else 3.0)
    ord_by_j = {}
    for j in j_triple:
        om = {}
        for key in BAR_RING_KEYS:
            seq = RING_MOVEMENTS[key]
            om[key] = seq if float(arr[idx]) >= 0.0 else tuple(reversed(seq))
            idx += 1
        ord_by_j[j] = om
    base_c = float(base_plan.get("cycle_s", 82.0))
    cyc = float(int(round(np.clip(base_c + float(arr[idx]) * 24.0, 50.0, 150.0))))
    d12 = float(arr[idx + 1]) * 20.0
    d23 = float(arr[idx + 2]) * 20.0
    r12 = float(base_plan.get("base_rel_12_s", 0.0)) + d12
    r23 = float(base_plan.get("base_rel_23_s", 0.0)) + d23
    offs = {j_triple[0]: 0.0, j_triple[1]: float(r12 % cyc), j_triple[2]: float((r12 + r23) % cyc)}
    cs_base = float(base_plan.get("coord_strength", 0.0))
    a_cs = float(arr[idx + 3])
    cs = float(np.clip(cs_base + (a_cs * (1.0 - cs_base) if a_cs >= 0.0 else a_cs * cs_base), 0.0, 1.0))
    return caps_by_j, gaps_by_j, ord_by_j, cyc, offs, cs


class StageDGridEnv(gym.Env):
    """Single-process Gymnasium env for retuning Stage D PPO on the 6-junction Chandigarh 3x2 grid."""

    def __init__(
        self,
        cfg: Optional[dict] = None,
        route_file: Optional[str] = None,
        num_seconds: int = 1380,
        warmup_s: int = 180,
        worker_id: int = 0,
        train_seed_start: int = 620000,
        sumo_seed: int = 620000,
        sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
        tripinfo_file: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else load_grid_config()
        self.j_ids = list(self.cfg["network"]["junction_ids"])
        self.specs = parse_grid_network_specs(ROOT / self.cfg["network"]["net_file"], self.j_ids)
        self.fixed_route_file = route_file
        self.num_seconds = int(num_seconds)
        self.warmup_s = int(warmup_s)
        self.worker_id = int(worker_id)
        self.train_seed_start = int(train_seed_start)
        self.base_seed = int(sumo_seed)
        self.sensor_noise_cfg = sensor_noise_cfg
        self.sensor = SensorFeed(sensor_noise_cfg)
        self.tripinfo_file = tripinfo_file

        self.observation_space = spaces.Box(low=-2.5, high=2.5, shape=(GRID_OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(GRID_ACT_DIM,), dtype=np.float32)

        self._ep_idx = 0
        self._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._sumo_active = False
        self.ctrl: Optional[CoordinatedActuatedGridController] = None
        self.tracker: Optional[_GridCycleTracker] = None
        self.auditor: Optional[GridSafetyAuditor] = None
        self.vsc: dict[str, float] = {}
        self.sim_t = 0
        self.last_cycle_s = 82.0
        self.last_cs = 0.0
        self.last_trims = [0.0] * 5
        self.teleports_total = 0
        self.collisions_total = 0

    def _close_sumo(self) -> None:
        if self._sumo_active:
            try:
                traci.close()
            except Exception:
                pass
            self._sumo_active = False

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._close_sumo()
        if self.fixed_route_file is not None:
            r_file = self.fixed_route_file
            run_seed = self.base_seed
        else:
            sc_list = ("morning", "evening", "offpeak")
            sc = sc_list[(self.worker_id + self._ep_idx) % 3]
            run_seed = self.train_seed_start + self.worker_id * 1000 + self._ep_idx
            self._ep_idx += 1
            r_p = Path(self._tmp_dir.name) / f"w{self.worker_id}.rou.xml"
            generate_scenario_file(self.cfg, sc, run_seed, r_p, duration_s=self.num_seconds)
            r_file = str(r_p)

        ti_p = self.tripinfo_file if self.tripinfo_file else str(Path(self._tmp_dir.name) / f"ti_{self.worker_id}.xml")
        st_cfg = self.cfg["signal_timings"]
        cmd = [
            "sumo",
            "-n", str(ROOT / self.cfg["network"]["net_file"]),
            "-r", r_file,
            "--seed", str(int(run_seed)),
            "--step-length", "1.0",
            "--lateral-resolution", "0",
            "--time-to-teleport", str(int(st_cfg.get("time_to_teleport", 300))),
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--tripinfo-output", ti_p,
            "--tripinfo-output.write-unfinished",
            "--tripinfo-output.write-undeparted",
        ]
        traci.start(cmd)
        self._sumo_active = True
        self.ctrl = CoordinatedActuatedGridController(
            self.specs, self.cfg, auto_update=False, sensor_noise_cfg=self.sensor_noise_cfg
        )
        self.tracker = _GridCycleTracker(self.specs, self.sensor)
        self.auditor = GridSafetyAuditor(
            self.specs, int(st_cfg["yellow_time"]), int(st_cfg["all_red_time"]),
            int(st_cfg["min_green"]), int(st_cfg["max_green"]),
        )
        self.vsc = {}
        self.sim_t = 0
        self.teleports_total = 0
        self.collisions_total = 0
        self.last_cycle_s = 82.0
        self.last_cs = 0.0
        self.last_trims = [0.0] * 5

        # Warm up with rule-based coordinated-actuated
        for _ in range(self.warmup_s):
            st_map = self.ctrl.step_all(traci, self.vsc)
            for j, st in st_map.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            self.auditor.check_tick(self.sim_t, st_map)
            traci.simulationStep()
            self.teleports_total += int(traci.simulation.getStartingTeleportNumber())
            self.collisions_total += int(traci.simulation.getCollidingVehiclesNumber())
            self.tracker.record_tick(traci, self.ctrl)
            self.sim_t += 1

        bp = self.ctrl._compute_plan()
        self.ctrl.last_base_plan = bp
        obs = self.tracker.build_grid_obs(traci, self.ctrl, self.vsc, self.last_cycle_s, self.last_cs, self.last_trims, bp)
        self.tracker.reset_window(len(traci.simulation.getPendingVehicles()))
        return obs, {"sim_t": self.sim_t}

    def step(self, action: np.ndarray):
        assert self.ctrl is not None and self.tracker is not None and self.auditor is not None
        bp = self.ctrl.last_base_plan
        dec = decode_grid_action(action, self.j_ids, bp, self.ctrl.min_green, self.ctrl.max_green)
        self.ctrl.apply_tuner_params(
            mov_max_greens_by_j=dec["mov_max_greens_by_j"],
            max_gap_by_j=dec["max_gap_by_j"],
            ring_order_by_j=dec["ring_order_by_j"],
            offsets_by_j=dec["offsets_by_j"],
            cycle_s=dec["cycle_s"],
            coord_strength=dec["coord_strength"],
        )
        self.last_cycle_s = float(dec["cycle_s"])
        self.last_cs = float(dec["coord_strength"])
        self.last_trims = list(dec["trims_s"])

        run_ticks = max(1, min(int(round(self.last_cycle_s)), self.num_seconds - self.sim_t))
        for _ in range(run_ticks):
            st_map = self.ctrl.step_all(traci, self.vsc)
            for j, st in st_map.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            self.auditor.check_tick(self.sim_t, st_map)
            traci.simulationStep()
            self.teleports_total += int(traci.simulation.getStartingTeleportNumber())
            self.collisions_total += int(traci.simulation.getCollidingVehiclesNumber())
            self.tracker.record_tick(traci, self.ctrl)
            self.sim_t += 1

        reward = self.tracker.compute_reward()
        bp_next = self.ctrl._compute_plan()
        self.ctrl.last_base_plan = bp_next
        obs = self.tracker.build_grid_obs(traci, self.ctrl, self.vsc, self.last_cycle_s, self.last_cs, self.last_trims, bp_next)
        self.tracker.reset_window(len(traci.simulation.getPendingVehicles()))
        done = self.sim_t >= self.num_seconds
        return obs, reward, False, done, {"sim_t": self.sim_t, "decoded": dec}

    def close(self) -> None:
        self._close_sumo()
        self._tmp_dir.cleanup()


def _vec_worker_fn(conn, worker_id: int, cfg_path: str, train_seed_start: int, num_seconds: int, warmup_s: int) -> None:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config(Path(cfg_path))
    env = StageDGridEnv(cfg=cfg, num_seconds=num_seconds, warmup_s=warmup_s, worker_id=worker_id, train_seed_start=train_seed_start)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "step":
                obs, rew, term, trunc, info = env.step(data)
                if term or trunc:
                    obs, _ = env.reset()
                conn.send((obs, rew, term or trunc, {"TimeLimit.truncated": bool(trunc and not term)}))
            elif cmd == "reset":
                obs, _ = env.reset()
                conn.send(obs)
            elif cmd == "close":
                env.close()
                conn.close()
                break
    except Exception:
        env.close()
        conn.close()


class StageDGridVecEnv(VecEnv):
    """Multi-worker SubprocVecEnv for fast CPU training of Stage D on the Chandigarh 3x2 grid."""

    def __init__(self, n_workers: int, cfg_path: Path, train_seed_start: int, num_seconds: int = 1380, warmup_s: int = 180) -> None:
        self.n_workers = int(n_workers)
        obs_sp = spaces.Box(low=-2.5, high=2.5, shape=(GRID_OBS_DIM,), dtype=np.float32)
        act_sp = spaces.Box(low=-1.0, high=1.0, shape=(GRID_ACT_DIM,), dtype=np.float32)
        super().__init__(self.n_workers, obs_sp, act_sp)
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for wid in range(self.n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_vec_worker_fn, args=(child, wid, str(cfg_path), train_seed_start, num_seconds, warmup_s))
            p.daemon = True
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self._pending_actions = None

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.stack([c.recv() for c in self.conns], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = actions
        for c, a in zip(self.conns, actions):
            c.send(("step", a))

    def step_wait(self):
        results = [c.recv() for c in self.conns]
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs, axis=0), np.asarray(rews, dtype=np.float32), np.asarray(dones, dtype=bool), list(infos)

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)

    def get_attr(self, attr_name, indices=None):
        return [None] * self.n_workers

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.n_workers

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.n_workers


def evaluate_grid_ppo_episode(
    model,
    route_file: str,
    seed: int,
    cfg: dict[str, Any],
    specs: dict[str, JunctionNetSpec],
    warmup_s: int = 300,
    total_s: int = 3900,
    tripinfo_file: Optional[str] = None,
    mode: str = "retuned_grid",
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
) -> dict[str, Any]:
    """Evaluate either retuned 6-junction Stage D PPO OR frozen 3-junction Stage D v2 zero-shot."""
    st_cfg = cfg["signal_timings"]
    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if tripinfo_file is None else None
    ti_path = Path(tripinfo_file) if tripinfo_file is not None else (Path(tmp_ctx.name) / "ti.xml")
    ti_path.parent.mkdir(parents=True, exist_ok=True)

    sensor = SensorFeed(sensor_noise_cfg)
    ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False, sensor_noise_cfg=sensor_noise_cfg)
    tracker = _GridCycleTracker(specs, sensor)
    auditor = GridSafetyAuditor(specs, int(st_cfg["yellow_time"]), int(st_cfg["all_red_time"]),
                                int(st_cfg["min_green"]), int(st_cfg["max_green"]))
    j_ids = list(specs.keys())
    vsc: dict[str, float] = {}
    cmd = [
        "sumo",
        "-n", str(ROOT / cfg["network"]["net_file"]),
        "-r", str(route_file),
        "--seed", str(int(seed)),
        "--step-length", "1.0",
        "--lateral-resolution", "0",
        "--time-to-teleport", str(int(st_cfg.get("time_to_teleport", 300))),
        "--no-warnings", "true",
        "--no-step-log", "true",
        "--tripinfo-output", str(ti_path),
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
    ]

    teleports = collisions = pending_start = pending_end = switches = 0
    halted_sum = 0.0
    meas_ticks = 0
    prev_g: dict[str, bool] = {}
    last_cyc = 82.0
    last_cs = 0.0
    last_trims = [0.0] * 5
    next_decision_t = warmup_s
    r12_d = r23_d = r12_u = r23_u = 0.0

    traci.start(cmd)
    try:
        for t in range(int(total_s)):
            if t == next_decision_t:
                bp = ctrl._compute_plan()
                ctrl.last_base_plan = bp
                if mode == "zeroshot_frozen_v2":
                    # Map Dakshin (D1,D2,D3) & Udyog (U1,U2,U3) independently into frozen 171-D -> 43-D policy!
                    obs_d = tracker.build_corridor_171d_obs(traci, ctrl, ("D1", "D2", "D3"), vsc, last_cyc, r12_d, r23_d, last_cs, bp)
                    obs_u = tracker.build_corridor_171d_obs(traci, ctrl, ("U1", "U2", "U3"), vsc, last_cyc, r12_u, r23_u, last_cs, bp)
                    act_d, _ = model.predict(obs_d, deterministic=True)
                    act_u, _ = model.predict(obs_u, deterministic=True)
                    cd, gd, od, cyc_d, off_d, cs_d = _apply_frozen_43d_to_corridor(act_d, ("D1", "D2", "D3"), bp)
                    cu, gu, ou, cyc_u, off_u, cs_u = _apply_frozen_43d_to_corridor(act_u, ("U1", "U2", "U3"), bp)
                    last_cyc = float(int(round(0.5 * (cyc_d + cyc_u))))
                    last_cs = float(0.5 * (cs_d + cs_u))
                    r12_d = off_d["D2"]; r23_d = (off_d["D3"] - off_d["D2"]) % last_cyc
                    r12_u = off_u["U2"]; r23_u = (off_u["U3"] - off_u["U2"]) % last_cyc
                    ctrl.apply_tuner_params(
                        mov_max_greens_by_j={**cd, **cu},
                        max_gap_by_j={**gd, **gu},
                        ring_order_by_j={**od, **ou},
                        offsets_by_j={**off_d, **off_u},
                        cycle_s=last_cyc,
                        coord_strength=last_cs,
                    )
                else:
                    obs = tracker.build_grid_obs(traci, ctrl, vsc, last_cyc, last_cs, last_trims, bp)
                    act, _ = model.predict(obs, deterministic=True)
                    dec = decode_grid_action(act, j_ids, bp, ctrl.min_green, ctrl.max_green)
                    last_cyc = float(dec["cycle_s"])
                    last_cs = float(dec["coord_strength"])
                    last_trims = list(dec["trims_s"])
                    ctrl.apply_tuner_params(
                        mov_max_greens_by_j=dec["mov_max_greens_by_j"],
                        max_gap_by_j=dec["max_gap_by_j"],
                        ring_order_by_j=dec["ring_order_by_j"],
                        offsets_by_j=dec["offsets_by_j"],
                        cycle_s=last_cyc,
                        coord_strength=last_cs,
                    )
                tracker.reset_window(len(traci.simulation.getPendingVehicles()))
                next_decision_t = t + max(15, int(round(last_cyc)))

            st_map = ctrl.step_all(traci, vsc)
            for j, st in st_map.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            auditor.check_tick(t, st_map)
            traci.simulationStep()
            teleports += int(traci.simulation.getStartingTeleportNumber())
            collisions += int(traci.simulation.getCollidingVehiclesNumber())
            tracker.record_tick(traci, ctrl)

            if t == warmup_s:
                pending_start = int(len(traci.simulation.getPendingVehicles()))
            if t >= warmup_s:
                meas_ticks += 1
                halted_sum += sum(int(traci.lane.getLastStepHaltingNumber(l)) for l in tracker.all_unique_lanes)
                for j, st in st_map.items():
                    hg = ("G" in st) or ("g" in st)
                    if j in prev_g and not prev_g[j] and hg:
                        switches += 1
                    prev_g[j] = hg
            if t == total_s - 1:
                pending_end = int(len(traci.simulation.getPendingVehicles()))
    finally:
        traci.close()

    root = ET.parse(ti_path).getroot()
    waits, durs, dds = [], [], []
    max_w = 0.0
    unfin = undep = total_dem = 0
    for trip in root.findall("tripinfo"):
        dep = float(trip.attrib["depart"])
        arr = float(trip.attrib["arrival"])
        wt = float(trip.attrib["waitingTime"])
        dur = float(trip.attrib["duration"])
        dd = float(trip.attrib["departDelay"])
        if dep < 0:
            undep += 1
        elif arr < 0:
            unfin += 1
            max_w = max(max_w, wt)
        elif warmup_s <= arr <= total_s:
            waits.append(wt); durs.append(dur); dds.append(dd)
            max_w = max(max_w, wt)
        if warmup_s <= max(0.0, dep) <= total_s:
            total_dem += 1

    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_h = len(waits) / meas_h
    dem_h = total_dem / meas_h
    tput_pct = 100.0 * tput_h / dem_h if dem_h > 0 else 100.0
    collapsed = bool(tput_pct < 95.0 or (pending_end - pending_start) > 25)
    disq = bool(teleports > 0 or collisions > 0 or len(auditor.violations) > 0 or collapsed)

    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    return {
        "seed": int(seed),
        "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(max_w), 4),
        "avg_depart_delay_s": round(float(np.mean(dds)) if dds else 0.0, 4),
        "avg_queue_total": round(halted_sum / max(1, meas_ticks), 2),
        "throughput_per_hour": round(tput_h, 2),
        "demand_per_hour": round(dem_h, 2),
        "throughput_pct_of_demand": round(tput_pct, 2),
        "pending_start": int(pending_start),
        "pending_end": int(pending_end),
        "unfinished_count": int(unfin),
        "undeparted_count": int(undep),
        "switches_per_hour": round(switches / meas_h, 1),
        "safety_violations": int(len(auditor.violations)),
        "teleports": int(teleports),
        "collisions": int(collisions),
        "collapsed": collapsed,
        "disqualified": disq,
        "recall_triggers": int(ctrl.recall_triggers),
        "backstop_triggers": int(ctrl.backstop_triggers),
    }
