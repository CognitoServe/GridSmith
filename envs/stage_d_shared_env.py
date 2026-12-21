"""Parameter-shared 6-junction cycle-level Stage D environment for Chandigarh 3x2 grid.

ONE PPO network controls ALL 6 junctions (D1-D3 on 3-lane Dakshin Marg, U1-U3 on 2-lane
Udyog Path) every cycle, tuning CoordinatedActuatedGridController underneath while keeping
ALL 8 hard safety rules strictly enforced at every 1-second tick.

Per-junction observation (104-D, clipped to [-2.5, 2.5]):
  - 48: own 8 movements x [flow/1800, h_mean/25, h_max/25, res_mean/10, res_max/10, maxW/120]
  -  3: junction-type id [is_dakshin_3l, is_udyog_2l, has_cross_nbr]
  - 44: 4 neighbours (NW, SE, SW, NE), each 11 floats padded to 0 when absent/comm-dropped:
        [mask, nb_is_dakshin, in_dens, in_moving/25, in_halted/25, out_fullness,
         nb_main_sl_flow/1800, nb_main_sl_h/25, nb_cross_sl_h/25, nb_maxW/120, rel_off/60]
  -  9: own cycle/plan/backlog context:
        [last_cyc/120, last_cs, own_pend/25, own_served_vph/5000, base_cyc/120,
         base_spd/14, base_ds, base_cs, base_own_off_rel/60]

Per-junction action (16-D in [-1, 1]):
  -  0..7 : 8 movement max-green adjustments around base_plan split ([lo, base, 60])
  -     8 : junction gap time (< -0.22 -> 2.0, > 0.22 -> 4.0, else 3.0 s)
  -  9..12: 4 ring pair orders (MAIN R1/R2, CROSS R1/R2)
  -    13 : cycle delta suggestion (averaged across all 6 junctions -> common corridor cycle)
  -    14 : offset trim relative to base wave offset (+-20 s, anchored so D1 trim = 0)
  -    15 : coord strength adjustment (averaged across all 6 junctions)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import traci

from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    BAR_RING_KEYS,
    GRID_NEIGHBOURS,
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

JUNCTION_IDS: tuple[str, ...] = ("D1", "D2", "D3", "U1", "U2", "U3")
NBR_DIRS: tuple[str, ...] = ("NW", "SE", "SW", "NE")
# Incoming direction INTO junction j from neighbour in direction d:
# e.g., neighbour to the NW sends cars heading SE INTO j.
FROM_NBR_TO_IN_DIR: dict[str, str] = {"NW": "SE_SL", "SE": "NW_SL", "SW": "NE_SL", "NE": "SW_SL"}
# Outgoing direction FROM junction j TOWARD neighbour in direction d:
# e.g., going toward neighbour to the NW uses NW_SL/NW_R.
TO_NBR_OUT_MOV: dict[str, str] = {"NW": "NW_SL", "SE": "SE_SL", "SW": "SW_SL", "NE": "NE_SL"}

# Map outer entry stub edge -> junction receiving those pending vehicles
STUB_TO_JUNCTION: dict[str, str] = {
    "D_NW_to_D1": "D1", "S1_SW_to_D1": "D1",
    "S2_SW_to_D2": "D2",
    "D_SE_to_D3": "D3", "S3_SW_to_D3": "D3",
    "U_NW_to_U1": "U1", "S1_NE_to_U1": "U1",
    "S2_NE_to_U2": "U2",
    "U_SE_to_U3": "U3", "S3_NE_to_U3": "U3",
}

SHARED_OBS_DIM = 48 + 3 + 4 * 11 + 9  # 104
SHARED_ACT_DIM = 8 + 1 + 4 + 1 + 1 + 1  # 16


def _signed_mod_diff(target: float, ref: float, cyc: float) -> float:
    if cyc <= 1.0:
        return 0.0
    d = (float(target) - float(ref)) % float(cyc)
    if d > 0.5 * cyc:
        d -= cyc
    return d


def _pending_by_junction(sumo, j_ids: list[str], orig_cache: dict[str, str]) -> dict[str, int]:
    counts = {j: 0 for j in j_ids}
    p_ids = sumo.simulation.getPendingVehicles()
    if not p_ids:
        return counts
    for vid in p_ids:
        j = orig_cache.get(vid)
        if j is None:
            try:
                rt = sumo.vehicle.getRoute(vid)
                j = STUB_TO_JUNCTION.get(rt[0], "") if rt else ""
            except Exception:
                j = ""
            orig_cache[vid] = j
        if j in counts:
            counts[j] += 1
    return counts


def decode_shared_actions(
    actions_6x16: np.ndarray,
    j_ids: list[str],
    base_plan: dict[str, Any],
    min_g: int = 8,
    max_g: int = 60,
) -> dict[str, Any]:
    """Decode (6, 16) parameter-shared outputs into coordinated-actuated controller parameters."""
    arr = np.clip(np.asarray(actions_6x16, dtype=np.float32), -1.0, 1.0)
    assert arr.shape == (len(j_ids), SHARED_ACT_DIM), f"Expected ({len(j_ids)}, {SHARED_ACT_DIM}), got {arr.shape}"

    splits = base_plan.get("splits_by_j", {})
    base_off = base_plan.get("offsets_by_j", {})
    base_c = float(base_plan.get("cycle_s", 82.0))
    cs_base = float(np.clip(float(base_plan.get("coord_strength", 0.0)), 0.0, 1.0))

    mov_max_greens: dict[str, list[int]] = {}
    gaps: dict[str, float] = {}
    orders: dict[str, dict[tuple[str, int], tuple[int, ...]]] = {}
    cyc_suggestions: list[float] = []
    cs_suggestions: list[float] = []
    raw_trims: dict[str, float] = {}

    for ji, j in enumerate(j_ids):
        a = arr[ji]
        js = splits.get(j, {})
        caps: list[int] = []
        for mi, mn in enumerate(MOVEMENT_NAMES):
            lo = 12 if mn.endswith("_SL") else min_g
            hi = max_g
            bc = float(max(lo, min(hi, int(js.get(mn, 20)))))
            av = float(a[mi])
            vf = bc + (av * (hi - bc) if av >= 0.0 else av * (bc - lo))
            caps.append(max(min_g, min(max_g, int(round(vf)))))
        mov_max_greens[j] = caps

        ag = float(a[8])
        gaps[j] = 2.0 if ag < -0.22 else (4.0 if ag > 0.22 else 3.0)

        om: dict[tuple[str, int], tuple[int, ...]] = {}
        for ki, key in enumerate(BAR_RING_KEYS):
            seq = RING_MOVEMENTS[key]
            om[key] = seq if float(a[9 + ki]) >= 0.0 else tuple(reversed(seq))
        orders[j] = om

        cyc_suggestions.append(float(a[13]))
        raw_trims[j] = round(float(a[14]) * 20.0 * 2.0) / 2.0
        cs_suggestions.append(float(a[15]))

    a_cyc = float(np.mean(cyc_suggestions))
    cycle_s = float(int(round(np.clip(base_c + a_cyc * 24.0, 56.0, 150.0))))

    anchor = raw_trims.get("D1", 0.0)
    offsets: dict[str, float] = {}
    for j in j_ids:
        t_rel = raw_trims[j] - anchor
        offsets[j] = 0.0 if j == "D1" else float((float(base_off.get(j, 0.0)) + t_rel) % cycle_s)

    a_cs = float(np.mean(cs_suggestions))
    cs = float(np.clip(cs_base + (a_cs * (1.0 - cs_base) if a_cs >= 0.0 else a_cs * cs_base), 0.0, 1.0))

    return {
        "mov_max_greens_by_j": mov_max_greens,
        "max_gap_by_j": gaps,
        "ring_order_by_j": orders,
        "cycle_s": cycle_s,
        "offsets_by_j": offsets,
        "trims_s": [raw_trims[j] - anchor for j in j_ids],
        "coord_strength": cs,
    }


class _SharedCycleTracker:
    """Tracks per-junction queues, served flows, residual queues, waits, backlog, collisions, teleports."""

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
        self.orig_cache: dict[str, str] = {}
        self.reset_window({j: 0 for j in self.j_ids})

    def reset_window(self, pending_by_j: dict[str, int]) -> None:
        self.ticks = 0
        self.served = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.halted_sum = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.halted_max = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.res_q_sum = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.res_q_max = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.res_q_cnt = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.max_wait_s = {j: np.zeros(8, dtype=np.float64) for j in self.j_ids}
        self.j_halted_sum = {j: 0.0 for j in self.j_ids}
        self.j_excess_sum = {j: 0.0 for j in self.j_ids}
        self.j_res_qs: dict[str, list[float]] = {j: [] for j in self.j_ids}
        self.pending_start = {j: int(pending_by_j.get(j, 0)) for j in self.j_ids}
        self.pending_end = dict(self.pending_start)
        self.teleports_sum = 0
        self.collisions_sum = 0

    def record_tick(self, sumo, ctrl: CoordinatedActuatedGridController, active_j_mask: Optional[set[str]] = None) -> None:
        self.ticks += 1
        self.teleports_sum += int(sumo.simulation.getStartingTeleportNumber())
        self.collisions_sum += int(sumo.simulation.getCollidingVehiclesNumber())
        for j in self.j_ids:
            k = ctrl.kernels[j]
            for l_id in self.unique_lanes[j]:
                self.j_halted_sum[j] += float(sumo.lane.getLastStepHaltingNumber(l_id))
                for vid in sumo.lane.getLastStepVehicleIDs(l_id):
                    w = float(sumo.vehicle.getWaitingTime(vid))
                    if w > self.fairness_thresh_s:
                        self.j_excess_sum[j] += (w - self.fairness_thresh_s)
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
                    self.j_res_qs[j].append(float(h_m))
                self.prev_vehs[j][m] = curr_v
                self.prev_states[j][m] = st

    def build_shared_obs(
        self,
        sumo,
        ctrl: CoordinatedActuatedGridController,
        vsc: dict[str, float],
        last_cycle_s: float,
        last_cs: float,
        base_plan: dict[str, Any],
        pending_by_j: dict[str, int],
        comm_drop_junctions: Optional[set[str]] = None,
    ) -> np.ndarray:
        """Return (6, 104) float32 observation matrix, one row per junction."""
        dt = max(1.0, float(self.ticks))
        obs_mat = np.zeros((len(self.j_ids), SHARED_OBS_DIM), dtype=np.float32)
        base_off = base_plan.get("offsets_by_j", {})
        cur_off = ctrl.offsets_by_j
        drop_set = comm_drop_junctions or set()

        for ji, j in enumerate(self.j_ids):
            feats: list[float] = []
            tot_served = 0.0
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

            # Junction-type ID: [is_dakshin_3l, is_udyog_2l, has_cross_neighbour]
            is_d = 1.0 if j.startswith("D") else 0.0
            is_u = 1.0 - is_d
            nbrs = GRID_NEIGHBOURS[j]
            has_cross = 1.0 if (nbrs["SW"] is not None or nbrs["NE"] is not None) else 0.0
            feats.extend([is_d, is_u, has_cross])

            # 4 padded neighbour slots with mask bits (zeroed if missing OR comm-dropped!)
            comm_lost = (j in drop_set)
            for d_name in NBR_DIRS:
                nb = nbrs[d_name]
                if nb is None or comm_lost or (nb in drop_set):
                    feats.extend([0.0] * 11)
                    continue
                nb_is_d = 1.0 if nb.startswith("D") else 0.0
                # Incoming link INTO j from nb
                k_j = ctrl.kernels[j]
                in_mi = MOVEMENT_INDEX[FROM_NBR_TO_IN_DIR[d_name]]
                in_mr = MOVEMENT_INDEX[FROM_NBR_TO_IN_DIR[d_name].replace("_SL", "_R")]
                in_lanes = tuple(dict.fromkeys(k_j.spec.mov_in_lanes[in_mi] + k_j.spec.mov_in_lanes[in_mr]))
                halted = moving = 0
                occ_m = tot_len = 0.0
                for l_id in in_lanes:
                    tot_len += k_j.spec.lane_lengths[l_id]
                    vids = self.sensor.lane_vehicle_ids(sumo, l_id) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(l_id)
                    hl = sum(1 for v in vids if float(sumo.vehicle.getSpeed(v)) < 0.1)
                    halted += hl
                    moving += max(0, len(vids) - hl)
                    occ_m += len(vids) * 6.5
                in_dens = (occ_m / tot_len) if tot_len > 0 else 0.0
                out_mi = MOVEMENT_INDEX[TO_NBR_OUT_MOV[d_name]]
                out_full = float(k_j.movement_downstream_fullness(sumo, out_mi, vsc))

                nb_main_flow = 0.5 * (self.served[nb][0] + self.served[nb][1]) * (3600.0 / dt)
                nb_main_h = 0.5 * (self.halted_sum[nb][0] + self.halted_sum[nb][1]) / dt
                nb_cross_h = 0.5 * (self.halted_sum[nb][4] + self.halted_sum[nb][5]) / dt
                nb_mw = float(np.max(self.max_wait_s[nb]))
                rel_off = _signed_mod_diff(cur_off.get(nb, 0.0), cur_off.get(j, 0.0), last_cycle_s)
                feats.extend([
                    1.0,
                    nb_is_d,
                    in_dens,
                    moving / 25.0,
                    halted / 25.0,
                    out_full,
                    nb_main_flow / 1800.0,
                    nb_main_h / 25.0,
                    nb_cross_h / 25.0,
                    nb_mw / 120.0,
                    rel_off / 60.0,
                ])

            # 9-dim own context
            base_c = float(base_plan.get("cycle_s", 82.0))
            base_ref_off = _signed_mod_diff(base_off.get(j, 0.0), base_off.get("D1", 0.0), base_c)
            feats.extend([
                float(last_cycle_s) / 120.0,
                float(last_cs),
                float(pending_by_j.get(j, 0)) / 25.0,
                (tot_served * 3600.0 / dt) / 5000.0,
                base_c / 120.0,
                float(base_plan.get("measured_speed_mps", 12.0)) / 14.0,
                float(base_plan.get("busiest_ds", 0.9)),
                float(base_plan.get("coord_strength", 0.0)),
                base_ref_off / 60.0,
            ])
            obs_mat[ji] = np.clip(np.asarray(feats, dtype=np.float32), -2.5, 2.5)
        return obs_mat

    def compute_rewards(self, pending_end_by_j: dict[str, int]) -> np.ndarray:
        """Cooperative per-junction reward (0.70 own + 0.30 mean neighbour cost)."""
        dt = max(1.0, float(self.ticks))
        scale_t = 60.0 / max(15.0, dt)
        own_costs: dict[str, float] = {}
        for j in self.j_ids:
            mean_h = self.j_halted_sum[j] / dt
            mean_ex = self.j_excess_sum[j] / dt
            mean_rq = float(np.mean(self.j_res_qs[j])) if self.j_res_qs[j] else 0.0
            p_start = float(self.pending_start.get(j, 0))
            p_end = float(pending_end_by_j.get(j, 0))
            bl_grow = max(0.0, p_end - p_start)
            # Strong backlog penalty on the specific entry junction experiencing queue overflow!
            own_costs[j] = (
                1.0 * mean_h
                + 0.08 * mean_ex
                + 0.35 * (bl_grow * scale_t + 0.20 * p_end)
                + 5.0 * max(0.0, mean_rq - 1.5)
                + 50.0 * float(self.teleports_sum + self.collisions_sum) * scale_t / len(self.j_ids)
            )
        rews = np.zeros(len(self.j_ids), dtype=np.float32)
        for ji, j in enumerate(self.j_ids):
            nbr_ids = [nb for nb in GRID_NEIGHBOURS[j].values() if nb is not None]
            nb_c = float(np.mean([own_costs[nb] for nb in nbr_ids])) if nbr_ids else own_costs[j]
            rews[ji] = float(-0.05 * (0.70 * own_costs[j] + 0.30 * nb_c))
        return rews


class _SharedGridSim:
    """One 6-junction SUMO instance driven by 6 parameter-shared actions per cycle."""

    def __init__(
        self,
        cfg: dict[str, Any],
        worker_id: int,
        train_seed_start: int,
        num_seconds: int = 1380,
        warmup_s: int = 180,
    ) -> None:
        self.cfg = cfg
        self.j_ids = list(cfg["network"]["junction_ids"])
        self.specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], self.j_ids)
        self.worker_id = int(worker_id)
        self.train_seed_start = int(train_seed_start)
        self.num_seconds = int(num_seconds)
        self.warmup_s = int(warmup_s)
        self.sensor = SensorFeed(None)
        self._ep_idx = 0
        self._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._sumo_active = False
        self.ctrl: Optional[CoordinatedActuatedGridController] = None
        self.tracker: Optional[_SharedCycleTracker] = None
        self.auditor: Optional[GridSafetyAuditor] = None
        self.vsc: dict[str, float] = {}
        self.sim_t = 0
        self.last_cycle_s = 82.0
        self.last_cs = 0.0

    def _close_sumo(self) -> None:
        if self._sumo_active:
            try:
                traci.close()
            except Exception:
                pass
            self._sumo_active = False

    def reset(self) -> np.ndarray:
        self._close_sumo()
        sc_list = ("morning", "evening", "offpeak")
        sc = sc_list[(self.worker_id + self._ep_idx) % 3]
        run_seed = self.train_seed_start + self.worker_id * 1000 + self._ep_idx
        self._ep_idx += 1
        r_p = Path(self._tmp_dir.name) / f"sw{self.worker_id}.rou.xml"
        generate_scenario_file(self.cfg, sc, run_seed, r_p, duration_s=self.num_seconds)
        ti_p = Path(self._tmp_dir.name) / f"sti_{self.worker_id}.xml"
        st_cfg = self.cfg["signal_timings"]
        cmd = [
            "sumo",
            "-n", str(ROOT / self.cfg["network"]["net_file"]),
            "-r", str(r_p),
            "--seed", str(int(run_seed)),
            "--step-length", "1.0",
            "--lateral-resolution", "0",
            "--time-to-teleport", str(int(st_cfg.get("time_to_teleport", 300))),
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--tripinfo-output", str(ti_p),
        ]
        traci.start(cmd)
        self._sumo_active = True
        self.ctrl = CoordinatedActuatedGridController(self.specs, self.cfg, auto_update=False)
        self.tracker = _SharedCycleTracker(self.specs, self.sensor)
        self.auditor = GridSafetyAuditor(
            self.specs, int(st_cfg["yellow_time"]), int(st_cfg["all_red_time"]),
            int(st_cfg["min_green"]), int(st_cfg["max_green"]),
        )
        self.vsc = {}
        self.sim_t = 0
        self.last_cycle_s = 82.0
        self.last_cs = 0.0

        for _ in range(self.warmup_s):
            st_map = self.ctrl.step_all(traci, self.vsc)
            for j, st in st_map.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            self.auditor.check_tick(self.sim_t, st_map)
            traci.simulationStep()
            self.tracker.record_tick(traci, self.ctrl)
            self.sim_t += 1

        bp = self.ctrl._compute_plan()
        self.ctrl.last_base_plan = bp
        p_by_j = _pending_by_junction(traci, self.j_ids, self.tracker.orig_cache)
        obs = self.tracker.build_shared_obs(traci, self.ctrl, self.vsc, self.last_cycle_s, self.last_cs, bp, p_by_j)
        self.tracker.reset_window(p_by_j)
        return obs

    def step(self, actions_6x16: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        assert self.ctrl is not None and self.tracker is not None and self.auditor is not None
        bp = self.ctrl.last_base_plan
        dec = decode_shared_actions(actions_6x16, self.j_ids, bp, self.ctrl.min_green, self.ctrl.max_green)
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

        run_ticks = max(1, min(int(round(self.last_cycle_s)), self.num_seconds - self.sim_t))
        for _ in range(run_ticks):
            st_map = self.ctrl.step_all(traci, self.vsc)
            for j, st in st_map.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            self.auditor.check_tick(self.sim_t, st_map)
            traci.simulationStep()
            self.tracker.record_tick(traci, self.ctrl)
            self.sim_t += 1

        p_by_j = _pending_by_junction(traci, self.j_ids, self.tracker.orig_cache)
        rews = self.tracker.compute_rewards(p_by_j)
        bp_next = self.ctrl._compute_plan()
        self.ctrl.last_base_plan = bp_next
        obs = self.tracker.build_shared_obs(traci, self.ctrl, self.vsc, self.last_cycle_s, self.last_cs, bp_next, p_by_j)
        self.tracker.reset_window(p_by_j)
        done = self.sim_t >= self.num_seconds
        return obs, rews, done, {"TimeLimit.truncated": bool(done), "violations": len(self.auditor.violations)}

    def close(self) -> None:
        self._close_sumo()
        self._tmp_dir.cleanup()


def _shared_worker_fn(conn, worker_id: int, cfg_path: str, train_seed_start: int, num_seconds: int, warmup_s: int) -> None:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config(Path(cfg_path))
    sim = _SharedGridSim(cfg, worker_id, train_seed_start, num_seconds=num_seconds, warmup_s=warmup_s)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(sim.reset())
            elif cmd == "step":
                obs, rews, done, info = sim.step(data)
                if done:
                    info["terminal_observation"] = obs
                    obs = sim.reset()
                conn.send((obs, rews, done, info))
            elif cmd == "close":
                sim.close()
                conn.close()
                break
    except Exception:
        sim.close()
        conn.close()


class StageDSharedGridVecEnv(VecEnv):
    """Parameter-shared SB3 VecEnv: n_workers SUMO sims = 6 * n_workers parallel junction streams."""

    def __init__(self, n_workers: int, cfg_path: Path, train_seed_start: int, num_seconds: int = 1380, warmup_s: int = 180) -> None:
        self.n_workers = int(n_workers)
        self.n_junctions = 6
        obs_sp = spaces.Box(low=-2.5, high=2.5, shape=(SHARED_OBS_DIM,), dtype=np.float32)
        act_sp = spaces.Box(low=-1.0, high=1.0, shape=(SHARED_ACT_DIM,), dtype=np.float32)
        super().__init__(self.n_workers * self.n_junctions, obs_sp, act_sp)
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for wid in range(self.n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_shared_worker_fn,
                args=(child, wid, str(cfg_path), train_seed_start, num_seconds, warmup_s),
            )
            p.daemon = True
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        arr = np.asarray(actions, dtype=np.float32).reshape(self.n_workers, self.n_junctions, SHARED_ACT_DIM)
        for c, a in zip(self.conns, arr):
            c.send(("step", a))

    def step_wait(self):
        obs_l, rew_l, done_l, info_l = [], [], [], []
        for c in self.conns:
            obs, rews, done, info = c.recv()
            obs_l.append(obs)
            rew_l.append(rews)
            done_l.append(np.full(self.n_junctions, bool(done), dtype=bool))
            term_obs = info.get("terminal_observation")
            for ji in range(self.n_junctions):
                di = {"TimeLimit.truncated": bool(info.get("TimeLimit.truncated", False))}
                if term_obs is not None:
                    di["terminal_observation"] = term_obs[ji]
                info_l.append(di)
        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(rew_l, axis=0).astype(np.float32),
            np.concatenate(done_l, axis=0),
            info_l,
        )

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def evaluate_shared_ppo_episode(
    model,
    route_file: str,
    seed: int,
    cfg: dict[str, Any],
    specs: dict[str, JunctionNetSpec],
    warmup_s: int = 300,
    total_s: int = 3900,
    tripinfo_file: Optional[str] = None,
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
    recall_mode_override: Optional[str] = None,
    backstop_interval_s: float = 0.0,
    backstop_movements: Optional[set[str]] = None,
    outage_window_s: Optional[tuple[int, int]] = None,
    comm_drop_junctions: Optional[set[str]] = None,
    dead_detector_window: Optional[tuple[str, int, int]] = None,
    blocked_lane_cfg: Optional[dict[str, Any]] = None,
    step_hook: Optional[Callable[[int, Any, dict[str, str], CoordinatedActuatedGridController], None]] = None,
    extra_sumo_args: Optional[list[str]] = None,
    sensor_feed_override: Optional[SensorFeed] = None,
) -> dict[str, Any]:
    """Evaluate parameter-shared Stage D policy on one 3x2 grid episode with robustness hooks."""
    st_cfg = cfg["signal_timings"]
    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if tripinfo_file is None else None
    ti_path = Path(tripinfo_file) if tripinfo_file is not None else (Path(tmp_ctx.name) / "ti.xml")
    ti_path.parent.mkdir(parents=True, exist_ok=True)

    sensor = sensor_feed_override if sensor_feed_override is not None else SensorFeed(sensor_noise_cfg)
    ctrl = CoordinatedActuatedGridController(
        specs, cfg, auto_update=False,
        sensor_noise_cfg=sensor_noise_cfg,
        recall_mode_override=recall_mode_override,
        backstop_interval_s=backstop_interval_s,
        backstop_movements=backstop_movements,
    )
    if sensor_feed_override is not None:
        ctrl.sensor = sensor_feed_override
    tracker = _SharedCycleTracker(specs, sensor)
    auditor = GridSafetyAuditor(
        specs, int(st_cfg["yellow_time"]), int(st_cfg["all_red_time"]),
        int(st_cfg["min_green"]), int(st_cfg["max_green"]),
    )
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
    if extra_sumo_args:
        cmd.extend(extra_sumo_args)

    teleports = collisions = pending_start = pending_end = switches = 0
    halted_sum = 0.0
    meas_ticks = 0
    prev_g: dict[str, bool] = {}
    last_cyc = 82.0
    last_cs = 0.0
    next_decision_t = warmup_s
    outage_active = False
    dead_j_active = False
    bn_active = False
    dead_j_saved_params: dict[str, Any] = {}
    max_internal_fullness = 0.0
    internal_over80_ticks = 0
    junction_box_halted_ticks = 0

    traci.start(cmd)
    try:
        for t in range(int(total_s)):
            # Optional 15-min lane block
            if blocked_lane_cfg is not None:
                b_start, b_end, b_lane = int(blocked_lane_cfg["start_s"]), int(blocked_lane_cfg["end_s"]), str(blocked_lane_cfg["lane_id"])
                if t == b_start and not bn_active:
                    traci.lane.setDisallowed(b_lane, ["all"]); bn_active = True
                elif t == b_end and bn_active:
                    traci.lane.setDisallowed(b_lane, []); bn_active = False

            # Optional 10-min AI outage -> immediate clean fallback to plain actuated
            in_outage = outage_window_s is not None and (outage_window_s[0] <= t < outage_window_s[1])
            if in_outage and not outage_active:
                ctrl.apply_plain_actuated_defaults()
                outage_active = True
            elif not in_outage and outage_active:
                outage_active = False
                next_decision_t = t

            # Optional single-junction total detector failure -> only that junction runs safe local fallback
            if dead_detector_window is not None:
                dj, d_start, d_end = dead_detector_window
                if t == d_start and not dead_j_active:
                    dead_j_saved_params = {
                        "caps": list(ctrl.mov_max_greens[dj]),
                        "gap": float(ctrl.gap_by_j[dj]),
                        "ord": dict(ctrl.ring_order_by_j[dj]),
                        "off": float(ctrl.offsets_by_j[dj]),
                    }
                    # Fixed safe local rotation (recall-backed, ignoring dead loop inputs)
                    ctrl.mov_max_greens[dj] = [20, 20, 12, 12, 14, 14, 10, 10]
                    dead_j_active = True
                elif t == d_end and dead_j_active:
                    ctrl.mov_max_greens[dj] = dead_j_saved_params["caps"]
                    ctrl.gap_by_j[dj] = dead_j_saved_params["gap"]
                    ctrl.ring_order_by_j[dj] = dead_j_saved_params["ord"]
                    ctrl.offsets_by_j[dj] = dead_j_saved_params["off"]
                    dead_j_active = False

            if not in_outage and t >= next_decision_t:
                bp = ctrl._compute_plan()
                ctrl.last_base_plan = bp
                p_by_j = _pending_by_junction(traci, j_ids, tracker.orig_cache)
                obs_mat = tracker.build_shared_obs(
                    traci, ctrl, vsc, last_cyc, last_cs, bp, p_by_j, comm_drop_junctions=comm_drop_junctions
                )
                acts, _ = model.predict(obs_mat, deterministic=True)
                dec = decode_shared_actions(acts, j_ids, bp, ctrl.min_green, ctrl.max_green)
                if dead_j_active and dead_detector_window is not None:
                    dj = dead_detector_window[0]
                    dec["mov_max_greens_by_j"][dj] = [20, 20, 12, 12, 14, 14, 10, 10]
                last_cyc = float(dec["cycle_s"])
                last_cs = float(dec["coord_strength"])
                ctrl.apply_tuner_params(
                    mov_max_greens_by_j=dec["mov_max_greens_by_j"],
                    max_gap_by_j=dec["max_gap_by_j"],
                    ring_order_by_j=dec["ring_order_by_j"],
                    offsets_by_j=dec["offsets_by_j"],
                    cycle_s=last_cyc,
                    coord_strength=last_cs,
                )
                tracker.reset_window(p_by_j)
                next_decision_t = t + max(15, int(round(last_cyc)))

            if dead_j_active and dead_detector_window is not None:
                # Force periodic safe local fallback rotation for the dead-detector junction ONLY
                dj = dead_detector_window[0]
                k_d = ctrl.kernels[dj]
                cy_pos = (t - int(dead_detector_window[1])) % 80
                if cy_pos < 20:
                    req_d = frozenset((0, 1))
                elif cy_pos < 26:
                    req_d = frozenset()
                elif cy_pos < 36:
                    req_d = frozenset((2, 3))
                elif cy_pos < 42:
                    req_d = frozenset()
                elif cy_pos < 56:
                    req_d = frozenset((4, 5))
                elif cy_pos < 62:
                    req_d = frozenset()
                elif cy_pos < 72:
                    req_d = frozenset((6, 7))
                else:
                    req_d = frozenset()
                # Step other 5 junctions normally, override dj safely via kernel
                orig_j_ids = ctrl.j_ids
                ctrl.j_ids = [jj for jj in orig_j_ids if jj != dj]
                st_map = ctrl.step_all(traci, vsc)
                ctrl.j_ids = orig_j_ids
                st_map[dj] = k_d.step_second(traci, req_d, vsc)
            else:
                st_map = ctrl.step_all(traci, vsc)

            for j, st in st_map.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            auditor.check_tick(t, st_map)
            if step_hook is not None:
                step_hook(t, traci, st_map, ctrl)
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
                if t % 10 == 0:
                    for j in j_ids:
                        for m in range(8):
                            f = ctrl.kernels[j].movement_downstream_fullness(traci, m, vsc)
                            if f > max_internal_fullness:
                                max_internal_fullness = f
                            if f > 0.80:
                                internal_over80_ticks += 1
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
        "backstop_by_jm": dict(ctrl.backstop_by_jm),
        "max_internal_fullness": round(float(max_internal_fullness), 4),
        "internal_over80_samples": int(internal_over80_ticks),
    }
