"""Stage D cycle-level corridor environment tuning 1s Actuated Dual-Ring underneath."""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from pathlib import Path
from typing import Any, Callable, Optional, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from baselines.actuated_dual_ring import ActuatedDualRingController
from baselines.coordinated_actuated import CoordinatedActuatedController
from demand.generate_demand import generate_scenario_file
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    load_config,
    load_dual_ring_spec,
)
from envs.sensor_noise import SensorFeed, SensorNoiseConfig


ROOT = Path(__file__).resolve().parent.parent
BAR_RING_KEYS: tuple[tuple[str, int], ...] = (
    ("MAIN", 1),
    ("MAIN", 2),
    ("CROSS", 1),
    ("CROSS", 2),
)


def _resolve_stage_d_cfg(cfg: dict, exp_name: str = "stage_d") -> dict[str, Any]:
    """Return [training.<exp_name>] from cfg or fall back to canonical config/settings.toml."""
    sd = cfg.get("training", {}).get(exp_name)
    if sd is not None:
        return sd
    return load_config(ROOT / "config" / "settings.toml")["training"][exp_name]


def _decode_common_prefix(
    arr: np.ndarray,
    j_ids: tuple[str, ...],
    spec,
    sd_cfg: dict[str, Any],
    min_green_limit: int,
    max_green_limit: int,
    base_splits_by_j: Optional[dict[str, dict[str, int]]] = None,
) -> tuple[dict[str, list[int]], dict[str, float], dict[str, dict[tuple[str, int], tuple[int, ...]]], int]:
    """Decode per-movement max-greens (optionally anchored to rule splits), gaps, and ring orders."""
    sl_lo, sl_hi = [int(v) for v in sd_cfg.get("sl_max_green_bounds_s", [12, 60])]
    r_lo, r_hi = [int(v) for v in sd_cfg.get("r_max_green_bounds_s", [8, 60])]
    sl_lo = max(min_green_limit, min(max_green_limit, sl_lo))
    sl_hi = max(sl_lo, min(max_green_limit, sl_hi))
    r_lo = max(min_green_limit, min(max_green_limit, r_lo))
    r_hi = max(r_lo, min(max_green_limit, r_hi))

    gap_lo, gap_hi = [float(v) for v in sd_cfg.get("gap_bounds_s", [2.0, 4.0])]
    round_gap = bool(sd_cfg.get("round_gap_to_int", True))

    idx = 0
    mov_max_greens_by_j: dict[str, list[int]] = {}
    for j_id in j_ids:
        caps: list[int] = []
        j_splits = base_splits_by_j.get(j_id, {}) if base_splits_by_j else {}
        for m_name in spec.movement_names:
            lo, hi = (sl_lo, sl_hi) if m_name.endswith("_SL") else (r_lo, r_hi)
            a_m = float(arr[idx])
            if base_splits_by_j is not None and m_name in j_splits:
                base_cap = float(max(lo, min(hi, int(j_splits[m_name]))))
                val_f = base_cap + (a_m * (hi - base_cap) if a_m >= 0.0 else a_m * (base_cap - lo))
            else:
                val_f = lo + 0.5 * (a_m + 1.0) * (hi - lo)
            caps.append(max(min_green_limit, min(max_green_limit, int(round(val_f)))))
            idx += 1
        mov_max_greens_by_j[j_id] = caps

    max_gap_by_j: dict[str, float] = {}
    for j_id in j_ids:
        raw_a = float(arr[idx])
        if round_gap and int(round(gap_hi - gap_lo)) == 2:
            if raw_a < -0.22:
                gap_val = float(gap_lo)
            elif raw_a > 0.22:
                gap_val = float(gap_hi)
            else:
                gap_val = float(0.5 * (gap_lo + gap_hi))
        elif round_gap:
            unit = 0.5 * (raw_a + 1.0)
            n_bins = max(1, int(round(gap_hi - gap_lo)) + 1)
            bin_idx = min(n_bins - 1, max(0, int(np.floor(unit * n_bins))))
            gap_val = float(min(gap_hi, gap_lo + bin_idx))
        else:
            unit = 0.5 * (raw_a + 1.0)
            gap_val = float(np.clip(gap_lo + unit * (gap_hi - gap_lo), gap_lo, gap_hi))
        max_gap_by_j[j_id] = gap_val
        idx += 1

    ring_order_by_j: dict[str, dict[tuple[str, int], tuple[int, ...]]] = {}
    for j_id in j_ids:
        order_map: dict[tuple[str, int], tuple[int, ...]] = {}
        for key in BAR_RING_KEYS:
            default_seq = spec.ring_movements[key]
            order_map[key] = default_seq if float(arr[idx]) >= 0.0 else tuple(reversed(default_seq))
            idx += 1
        ring_order_by_j[j_id] = order_map

    return mov_max_greens_by_j, max_gap_by_j, ring_order_by_j, idx


def decode_stage_d_action(
    action: np.ndarray,
    cfg: dict,
    spec,
    min_green_limit: int = 8,
    max_green_limit: int = 60,
    exp_name: str = "stage_d",
) -> dict[str, Any]:
    """Decode normalized 43-D corridor action [-1, 1] into actuated dual-ring parameters."""
    sd_cfg = _resolve_stage_d_cfg(cfg, exp_name)
    j_ids = tuple(str(j) for j in cfg["network"]["junction_ids"])
    n_j = len(j_ids)
    n_mov = len(spec.movement_names)

    cyc_lo, cyc_hi = [float(v) for v in sd_cfg.get("cycle_bounds_s", [50.0, 106.0])]
    off_lo, off_hi = [float(v) for v in sd_cfg.get("rel_offset_bounds_s", [-55.0, 55.0])]
    cs_lo, cs_hi = [float(v) for v in sd_cfg.get("coord_strength_bounds", [0.0, 1.0])]

    expected_dim = n_j * n_mov + n_j + n_j * len(BAR_RING_KEYS) + 4
    arr = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if arr.size != expected_dim:
        raise ValueError(f"Expected Stage D action dim {expected_dim}, got {arr.size}")

    mov_max_greens_by_j, max_gap_by_j, ring_order_by_j, idx = _decode_common_prefix(
        arr, j_ids, spec, sd_cfg, min_green_limit, max_green_limit, base_splits_by_j=None
    )

    cyc_unit = 0.5 * (float(arr[idx]) + 1.0)
    cycle_s = float(int(round(cyc_lo + cyc_unit * (cyc_hi - cyc_lo))))
    idx += 1

    rel_12 = round((off_lo + 0.5 * (float(arr[idx]) + 1.0) * (off_hi - off_lo)) * 2.0) / 2.0
    rel_23 = round((off_lo + 0.5 * (float(arr[idx + 1]) + 1.0) * (off_hi - off_lo)) * 2.0) / 2.0
    idx += 2

    cs_unit = 0.5 * (float(arr[idx]) + 1.0)
    coord_strength = float(np.clip(cs_lo + cs_unit * (cs_hi - cs_lo), cs_lo, cs_hi))

    offsets_by_j: dict[str, float] = {}
    if n_j >= 1:
        offsets_by_j[j_ids[0]] = 0.0
    if n_j >= 2:
        offsets_by_j[j_ids[1]] = float(rel_12 % cycle_s)
    if n_j >= 3:
        offsets_by_j[j_ids[2]] = float((rel_12 + rel_23) % cycle_s)
    for k in range(3, n_j):
        offsets_by_j[j_ids[k]] = float(((k * rel_23) % cycle_s))

    return {
        "mov_max_greens_by_j": mov_max_greens_by_j,
        "max_gap_by_j": max_gap_by_j,
        "ring_order_by_j": ring_order_by_j,
        "cycle_s": cycle_s,
        "rel_12_s": float(rel_12),
        "rel_23_s": float(rel_23),
        "offsets_by_j": offsets_by_j,
        "coord_strength": coord_strength,
    }


def decode_stage_d_v2_action(
    action: np.ndarray,
    cfg: dict,
    spec,
    base_plan: dict[str, Any],
    min_green_limit: int = 8,
    max_green_limit: int = 60,
    exp_name: str = "stage_d_v2",
) -> dict[str, Any]:
    """Decode normalized 43-D action around CoordinatedActuatedController's rule-based cycle/wave plan."""
    sd_cfg = _resolve_stage_d_cfg(cfg, exp_name)
    j_ids = tuple(str(j) for j in cfg["network"]["junction_ids"])
    n_j = len(j_ids)
    n_mov = len(spec.movement_names)

    cyc_lo, cyc_hi = [float(v) for v in sd_cfg.get("cycle_bounds_s", [50.0, 150.0])]
    d_cyc_lo, d_cyc_hi = [float(v) for v in sd_cfg.get("cycle_delta_bounds_s", [-24.0, 24.0])]
    trim_lo, trim_hi = [float(v) for v in sd_cfg.get("offset_trim_bounds_s", [-20.0, 20.0])]
    cs_lo, cs_hi = [float(v) for v in sd_cfg.get("coord_strength_bounds", [0.0, 1.0])]

    expected_dim = n_j * n_mov + n_j + n_j * len(BAR_RING_KEYS) + 4
    arr = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if arr.size != expected_dim:
        raise ValueError(f"Expected Stage D v2 action dim {expected_dim}, got {arr.size}")

    mov_max_greens_by_j, max_gap_by_j, ring_order_by_j, idx = _decode_common_prefix(
        arr,
        j_ids,
        spec,
        sd_cfg,
        min_green_limit,
        max_green_limit,
        base_splits_by_j=base_plan.get("splits_by_j"),
    )

    a_cyc = float(arr[idx])
    d_cyc = (a_cyc * d_cyc_hi) if a_cyc >= 0.0 else (-a_cyc * d_cyc_lo)
    base_c = float(base_plan.get("cycle_s", 74.0))
    cycle_s = float(int(round(np.clip(base_c + d_cyc, cyc_lo, cyc_hi))))
    idx += 1

    a_t12 = float(arr[idx])
    a_t23 = float(arr[idx + 1])
    d_rel_12 = round(((a_t12 * trim_hi) if a_t12 >= 0.0 else (-a_t12 * trim_lo)) * 2.0) / 2.0
    d_rel_23 = round(((a_t23 * trim_hi) if a_t23 >= 0.0 else (-a_t23 * trim_lo)) * 2.0) / 2.0
    idx += 2

    base_r12 = float(base_plan.get("base_rel_12_s", 0.0))
    base_r23 = float(base_plan.get("base_rel_23_s", 0.0))
    rel_12 = base_r12 + d_rel_12
    rel_23 = base_r23 + d_rel_23

    a_cs = float(arr[idx])
    cs_base = float(np.clip(float(base_plan.get("coord_strength", 0.0)), cs_lo, cs_hi))
    coord_strength = float(
        np.clip(
            cs_base + (a_cs * (cs_hi - cs_base) if a_cs >= 0.0 else a_cs * (cs_base - cs_lo)),
            cs_lo,
            cs_hi,
        )
    )

    offsets_by_j: dict[str, float] = {}
    if n_j >= 1:
        offsets_by_j[j_ids[0]] = 0.0
    if n_j >= 2:
        offsets_by_j[j_ids[1]] = float(rel_12 % cycle_s)
    if n_j >= 3:
        offsets_by_j[j_ids[2]] = float((rel_12 + rel_23) % cycle_s)
    for k in range(3, n_j):
        offsets_by_j[j_ids[k]] = float(((k * rel_23) % cycle_s))

    return {
        "mov_max_greens_by_j": mov_max_greens_by_j,
        "max_gap_by_j": max_gap_by_j,
        "ring_order_by_j": ring_order_by_j,
        "cycle_s": cycle_s,
        "rel_12_s": float(rel_12),
        "rel_23_s": float(rel_23),
        "d_rel_12_s": float(d_rel_12),
        "d_rel_23_s": float(d_rel_23),
        "base_cycle_s": float(base_c),
        "base_rel_12_s": float(base_r12),
        "base_rel_23_s": float(base_r23),
        "base_speed_mps": float(base_plan.get("measured_speed_mps", 13.89)),
        "base_busiest_ds": float(base_plan.get("busiest_ds", 0.9)),
        "offsets_by_j": offsets_by_j,
        "coord_strength": coord_strength,
    }


def compute_stage_d_dimensions(cfg: dict, spec=None, exp_name: str = "stage_d") -> tuple[int, int]:
    """Return (obs_dim, act_dim) for the central Stage D corridor environment."""
    spec = spec or load_dual_ring_spec(cfg)
    sd_cfg = _resolve_stage_d_cfg(cfg, exp_name)
    j_ids = tuple(str(j) for j in cfg["network"]["junction_ids"])
    n_j = len(j_ids)
    n_mov = len(spec.movement_names)
    n_links = max(0, 2 * (n_j - 1))  # directed internal EB/WB corridor approaches
    extra_base_dims = 5 if str(sd_cfg.get("tuner_mode", "actuated_dual_ring")) == "coordinated_actuated" else 0
    obs_dim = n_j * n_mov * 6 + n_links * 4 + 6 + extra_base_dims
    act_dim = n_j * n_mov + n_j + n_j * len(BAR_RING_KEYS) + 4
    return obs_dim, act_dim


class _CycleTelemetryTracker:
    """Collect per-tick cycle metrics for observations and reward without duplicate loops."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        cfg: dict,
        exp_name: str = "stage_d",
        sensor_feed: Optional[SensorFeed] = None,
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.sd_cfg = _resolve_stage_d_cfg(cfg, exp_name)
        self.sensor = sensor_feed if sensor_feed is not None else SensorFeed(None)
        self.spec = env.dual_ring_spec
        self.j_ids = tuple(str(j) for j in env.ts_ids)
        self.n_mov = len(self.spec.movement_names)
        self.fairness_thresh = float(self.sd_cfg.get("fairness_threshold_s", 90.0))

        self.unique_lanes_by_j: dict[str, tuple[str, ...]] = {}
        for ts_id in self.j_ids:
            kernel = env.traffic_signals[ts_id].kernel
            assert kernel is not None
            seen: list[str] = []
            seen_set: set[str] = set()
            for m in range(self.n_mov):
                for l_id in kernel.mov_in_lanes[m]:
                    if l_id not in seen_set:
                        seen_set.add(l_id)
                        seen.append(l_id)
            self.unique_lanes_by_j[ts_id] = tuple(seen)

        # Internal corridor links: (upstream -> downstream incoming movement index).
        eb_idx = self.spec.movement_index["EB_SL"]
        eb_r_idx = self.spec.movement_index["EB_R"]
        wb_idx = self.spec.movement_index["WB_SL"]
        wb_r_idx = self.spec.movement_index["WB_R"]
        self.internal_slots: list[tuple[str, int, tuple[str, ...]]] = []
        for idx in range(len(self.j_ids) - 1):
            j_west = self.j_ids[idx]
            j_east = self.j_ids[idx + 1]
            k_east = env.traffic_signals[j_east].kernel
            k_west = env.traffic_signals[j_west].kernel
            assert k_east is not None and k_west is not None
            eb_lanes = tuple(dict.fromkeys(k_east.mov_in_lanes[eb_idx] + k_east.mov_in_lanes[eb_r_idx]))
            wb_lanes = tuple(dict.fromkeys(k_west.mov_in_lanes[wb_idx] + k_west.mov_in_lanes[wb_r_idx]))
            self.internal_slots.append((j_east, eb_idx, eb_lanes))
            self.internal_slots.append((j_west, wb_idx, wb_lanes))

        self.prev_states: dict[str, list[str]] = {
            ts_id: list(env.traffic_signals[ts_id].kernel.states) for ts_id in self.j_ids
        }
        self.prev_mov_vehs: dict[str, list[set[str]]] = {
            ts_id: [set() for _ in range(self.n_mov)] for ts_id in self.j_ids
        }
        self.reset_window()

    def reset_window(self) -> None:
        self.ticks = 0
        self.served_counts: dict[str, np.ndarray] = {
            ts_id: np.zeros(self.n_mov, dtype=np.float64) for ts_id in self.j_ids
        }
        self.halted_sum: dict[str, np.ndarray] = {
            ts_id: np.zeros(self.n_mov, dtype=np.float64) for ts_id in self.j_ids
        }
        self.res_q_sum: dict[str, np.ndarray] = {
            ts_id: np.zeros(self.n_mov, dtype=np.float64) for ts_id in self.j_ids
        }
        self.res_q_events: dict[str, np.ndarray] = {
            ts_id: np.zeros(self.n_mov, dtype=np.float64) for ts_id in self.j_ids
        }
        self.res_q_max: dict[str, np.ndarray] = {
            ts_id: np.zeros(self.n_mov, dtype=np.float64) for ts_id in self.j_ids
        }
        self.corridor_halted_sum = 0.0
        self.corridor_excess_wait_sum = 0.0
        self.teleports_sum = 0
        self.all_res_queues: list[int] = []
        self.pending_start = len(self.env.sumo.simulation.getPendingVehicles())
        self.pending_end = self.pending_start

    def seed_initial_vehicles(self) -> None:
        sumo = self.env.sumo
        for ts_id in self.j_ids:
            kernel = self.env.traffic_signals[ts_id].kernel
            assert kernel is not None
            self.prev_states[ts_id] = list(kernel.states)
            for m in range(self.n_mov):
                vehs: set[str] = set()
                for lane in kernel.mov_in_lanes[m]:
                    vehs.update(self.sensor.lane_vehicle_ids(sumo, lane))
                self.prev_mov_vehs[ts_id][m] = vehs

    def record_tick(self) -> None:
        sumo = self.env.sumo
        self.ticks += 1
        self.teleports_sum += int(sumo.simulation.getStartingTeleportNumber())
        self.pending_end = int(self.sensor.scale_count(len(sumo.simulation.getPendingVehicles()), as_int=True))

        tick_halted_unique = 0
        tick_excess_wait = 0.0
        for ts_id in self.j_ids:
            kernel = self.env.traffic_signals[ts_id].kernel
            assert kernel is not None
            # Per-unique-lane totals for clean corridor waiting & fairness rate (no double counting).
            for lane in self.unique_lanes_by_j[ts_id]:
                h = self.sensor.lane_halting_count(sumo, lane)
                tick_halted_unique += h
                for veh_id in self.sensor.lane_vehicle_ids(sumo, lane):
                    if float(sumo.vehicle.getSpeed(veh_id)) <= 0.1:
                        w = self.sensor.vehicle_wait_s(sumo, veh_id)
                        if w > self.fairness_thresh:
                            tick_excess_wait += w - self.fairness_thresh

            # Per-movement telemetry (flows, halted sum, residual queue on GREEN -> y).
            for m in range(self.n_mov):
                curr_state = kernel.states[m]
                prev_state = self.prev_states[ts_id][m]
                curr_vehs: set[str] = set()
                mov_halting = 0
                for lane in kernel.mov_in_lanes[m]:
                    mov_halting += self.sensor.lane_halting_count(sumo, lane)
                    curr_vehs.update(self.sensor.lane_vehicle_ids(sumo, lane))

                self.halted_sum[ts_id][m] += float(mov_halting)
                if prev_state in ("GREEN", "YELLOW") or curr_state in ("GREEN", "YELLOW"):
                    exited = self.prev_mov_vehs[ts_id][m] - curr_vehs
                    if exited:
                        self.served_counts[ts_id][m] += float(len(exited))

                if prev_state == "GREEN" and curr_state == "YELLOW":
                    res_meas = float(mov_halting)
                    self.res_q_sum[ts_id][m] += res_meas
                    self.res_q_events[ts_id][m] += 1.0
                    if res_meas > self.res_q_max[ts_id][m]:
                        self.res_q_max[ts_id][m] = res_meas
                    self.all_res_queues.append(int(round(res_meas)))

                self.prev_states[ts_id][m] = curr_state
                self.prev_mov_vehs[ts_id][m] = curr_vehs

        self.corridor_halted_sum += float(tick_halted_unique)
        self.corridor_excess_wait_sum += float(tick_excess_wait)

    def build_observation(
        self,
        last_cycle_s: float,
        last_rel_12_s: float,
        last_rel_23_s: float,
        last_coord_strength: float,
        ca_base_plan: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        sumo = self.env.sumo
        dt = max(1.0, float(self.ticks))
        flow_norm = float(self.sd_cfg.get("obs_flow_norm_vph", 1800.0))
        q_norm = float(self.sd_cfg.get("obs_queue_norm_cars", 25.0))
        res_norm = float(self.sd_cfg.get("obs_res_queue_norm_cars", 10.0))
        w_norm = float(self.sd_cfg.get("obs_max_wait_norm_s", 120.0))
        clip_val = float(self.sd_cfg.get("obs_clip", 2.5))

        feats: list[float] = []
        total_served = 0.0
        for ts_id in self.j_ids:
            kernel = self.env.traffic_signals[ts_id].kernel
            assert kernel is not None
            for m in range(self.n_mov):
                served = float(self.sensor.scale_count(self.served_counts[ts_id][m], as_int=False))
                total_served += served
                flow_vph = served * (3600.0 / dt)

                cur_halt = 0
                max_wait = 0.0
                for lane in kernel.mov_in_lanes[m]:
                    cur_halt += self.sensor.lane_halting_count(sumo, lane)
                    for veh_id in self.sensor.lane_vehicle_ids(sumo, lane):
                        if float(sumo.vehicle.getSpeed(veh_id)) <= 0.1:
                            w = self.sensor.vehicle_wait_s(sumo, veh_id)
                            if w > max_wait:
                                max_wait = w

                mean_q = float(self.halted_sum[ts_id][m]) / dt
                ev_n = float(self.res_q_events[ts_id][m])
                res_mean = float(self.res_q_sum[ts_id][m]) / ev_n if ev_n > 0.0 else 0.0
                res_max = float(self.res_q_max[ts_id][m])

                feats.extend(
                    [
                        flow_vph / flow_norm,
                        float(cur_halt) / q_norm,
                        mean_q / q_norm,
                        res_mean / res_norm,
                        res_max / res_norm,
                        max_wait / w_norm,
                    ]
                )

        # Internal corridor link state (neighbour platoon & downstream fullness).
        for j_down, mov_idx, lanes in self.internal_slots:
            kernel_down = self.env.traffic_signals[j_down].kernel
            assert kernel_down is not None
            halted = 0
            moving = 0
            occ_m = 0.0
            total_len = 0.0
            for lane in lanes:
                total_len += kernel_down.lane_lengths[lane]
                h_lane = self.sensor.lane_halting_count(sumo, lane)
                vehs = self.sensor.lane_vehicle_ids(sumo, lane)
                vis_cnt = int(self.sensor.scale_count(len(vehs), as_int=True)) if self.sensor.enabled else len(vehs)
                halted += h_lane
                moving += max(0, vis_cnt - h_lane)
                occ_m += float(vis_cnt) * 7.0
            density = (occ_m / total_len) if total_len > 0.0 else 0.0
            down_full = float(kernel_down.movement_downstream_fullness(mov_idx))
            feats.extend(
                [
                    density,
                    float(moving) / 20.0,
                    float(halted) / 20.0,
                    down_full,
                ]
            )

        pending_now = int(self.sensor.scale_count(len(sumo.simulation.getPendingVehicles()), as_int=True))
        corridor_flow_vph = total_served * (3600.0 / dt)
        feats.extend(
            [
                float(last_cycle_s) / 120.0,
                float(last_rel_12_s) / 60.0,
                float(last_rel_23_s) / 60.0,
                float(last_coord_strength),
                float(pending_now) / 20.0,
                corridor_flow_vph / 5000.0,
            ]
        )
        if ca_base_plan is not None:
            feats.extend(
                [
                    float(ca_base_plan.get("cycle_s", 74.0)) / 120.0,
                    float(ca_base_plan.get("measured_speed_mps", 13.89)) / 14.0,
                    float(ca_base_plan.get("busiest_ds", 0.9)),
                    float(ca_base_plan.get("base_rel_12_s", 0.0)) / 60.0,
                    float(ca_base_plan.get("coord_strength", 0.0)),
                ]
            )

        vec = np.clip(np.asarray(feats, dtype=np.float32), -clip_val, clip_val)
        return vec

    def compute_reward_breakdown(self) -> dict[str, float]:
        dt = max(1.0, float(self.ticks))
        mean_halted = self.corridor_halted_sum / dt
        mean_excess = self.corridor_excess_wait_sum / dt
        mean_res_q = float(np.mean(self.all_res_queues)) if self.all_res_queues else 0.0
        backlog_growth = max(0.0, float(self.pending_end - self.pending_start))

        w_wait = float(self.sd_cfg.get("wait_rate_weight", 1.0))
        w_fair = float(self.sd_cfg.get("fairness_rate_weight", 0.08))
        w_back = float(self.sd_cfg.get("collapse_backlog_weight", 0.15))
        w_tput = float(self.sd_cfg.get("collapse_tput_weight", 5.0))
        w_tele = float(self.sd_cfg.get("collapse_teleport_weight", 50.0))
        scale = float(self.sd_cfg.get("reward_scale", 0.05))

        # Time-averaged per-second rates + collapse cost: invariant to cycle duration dt
        # under infinite-horizon discounting (with TimeLimit.truncated = True).
        wait_cost = w_wait * mean_halted
        fair_cost = w_fair * mean_excess
        collapse_cost = (
            w_back * (backlog_growth * (60.0 / max(15.0, dt)) + 0.1 * float(self.pending_end))
            + w_tput * max(0.0, mean_res_q - 1.5)
            + w_tele * float(self.teleports_sum) * (60.0 / max(15.0, dt))
        )
        total = -scale * (wait_cost + fair_cost + collapse_cost)
        return {
            "total": float(total),
            "wait_term": float(-scale * wait_cost),
            "fairness_term": float(-scale * fair_cost),
            "collapse_term": float(-scale * collapse_cost),
            "mean_halted": float(mean_halted),
            "mean_excess_wait": float(mean_excess),
            "mean_res_q": float(mean_res_q),
            "backlog_growth": float(backlog_growth),
            "pending_end": float(self.pending_end),
            "teleports_cycle": float(self.teleports_sum),
            "step_ticks": int(self.ticks),
        }


class StageDCorridorEnv(gym.Env):
    """Single-agent central corridor environment stepping 1 cycle of ActuatedDualRingController."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        route_file: Optional[Union[str, Path]] = None,
        num_seconds: Optional[int] = None,
        sumo_seed: int = 1000,
        worker_id: int = 0,
        n_workers: int = 1,
        train_seed_start: Optional[int] = None,
        route_scratch_dir: Optional[Union[str, Path]] = None,
        step_callback: Optional[Callable[[SafeSumoEnvironment], None]] = None,
        additional_sumo_cmd: Optional[str] = None,
        use_gui: bool = False,
        on_start: Optional[Callable[[SafeSumoEnvironment], None]] = None,
        track_spillback_exposure: bool = False,
        dynamic_countdown_s: int = 0,
        dynamic_countdown_effect: bool = False,
        exp_name: str = "stage_d",
        sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
        ai_outage_windows: Optional[tuple[tuple[int, int], ...]] = None,
        safety_recall_override: Optional[float] = None,
        recall_mode_override: Optional[str] = None,
        backstop_interval_s: float = 0.0,
        backstop_movements: Optional[set[str]] = None,
    ) -> None:
        super().__init__()
        self.exp_name = str(exp_name)
        self.config_path = Path(config_path) if config_path else (ROOT / "config" / "settings.toml")
        self.cfg = load_config(self.config_path)
        self.sd_cfg = _resolve_stage_d_cfg(self.cfg, self.exp_name)
        self.tuner_mode = str(self.sd_cfg.get("tuner_mode", "actuated_dual_ring"))
        self.spec = load_dual_ring_spec(self.cfg)

        self.fixed_route_file = str(route_file) if route_file is not None else None
        self.warmup_actuated_s = int(self.sd_cfg.get("warmup_actuated_s", 120))
        self.chunk_seconds = int(self.sd_cfg.get("chunk_seconds", 1200))
        if num_seconds is not None:
            self.num_seconds = int(num_seconds)
        else:
            self.num_seconds = self.warmup_actuated_s + self.chunk_seconds

        self.base_seed = int(sumo_seed)
        self.worker_id = int(worker_id)
        self.n_workers = max(1, int(n_workers))
        self.train_seed_start = int(
            train_seed_start if train_seed_start is not None else self.sd_cfg.get("train_seed_start", 1000)
        )
        self.scenarios = list(self.sd_cfg.get("scenarios", ["morning", "evening", "offpeak"]))
        self.forbidden_seeds: set[int] = {
            int(s) for s in self.cfg["demand"].get("seeds", [])
        } | {
            int(s) for s in self.sd_cfg.get("val_seeds", [])
        }

        if route_scratch_dir is not None:
            self.scratch_dir = Path(route_scratch_dir)
        else:
            self.scratch_dir = ROOT / self.sd_cfg.get("results_dir", "results/stage_d") / "_worker_routes"

        self.step_callback = step_callback
        self.additional_sumo_cmd = additional_sumo_cmd
        self.use_gui = bool(use_gui)
        self.on_start = on_start
        self.track_spillback_exposure = bool(track_spillback_exposure)
        self.dynamic_countdown_s = max(0, int(dynamic_countdown_s))
        self.dynamic_countdown_effect = bool(self.dynamic_countdown_s > 0 and dynamic_countdown_effect)
        self.sensor_noise_cfg = sensor_noise_cfg
        self.sensor = SensorFeed(sensor_noise_cfg)
        self.ai_outage_windows = tuple((int(a), int(b)) for a, b in (ai_outage_windows or ()))
        self.fallback_active = False
        self.fallback_activations = 0
        self.fallback_ticks = 0
        self.safety_recall_override = safety_recall_override
        self.recall_mode_override = recall_mode_override
        self.backstop_interval_s = max(0.0, float(backstop_interval_s))
        self.backstop_movements = set(backstop_movements) if backstop_movements else None

        obs_dim, act_dim = compute_stage_d_dimensions(self.cfg, self.spec, exp_name=self.exp_name)
        clip_val = float(self.sd_cfg.get("obs_clip", 2.5))
        self.observation_space = spaces.Box(
            low=-clip_val,
            high=clip_val,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(act_dim,),
            dtype=np.float32,
        )

        self.env: Optional[SafeSumoEnvironment] = None
        self.controller: Optional[ActuatedDualRingController] = None
        self.tracker: Optional[_CycleTelemetryTracker] = None
        self.current_base_plan: Optional[dict[str, Any]] = None
        self.episode_idx = 0
        self.last_cycle_s = float(np.mean(self.sd_cfg.get("cycle_bounds_s", [50.0, 106.0])))
        self.last_rel_12_s = 0.0
        self.last_rel_23_s = 0.0
        self.last_coord_strength = 0.0
        self.last_scenario = "fixed"
        self.last_episode_seed = self.base_seed

    def _next_training_route(self) -> tuple[str, int, str]:
        ep = self.episode_idx
        self.episode_idx += 1
        scenario = self.scenarios[(self.worker_id + ep) % len(self.scenarios)]
        ep_seed = self.train_seed_start * 1000 + self.worker_id * 1000 + ep
        while ep_seed in self.forbidden_seeds:
            ep_seed += 1000000
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.scratch_dir / f"w{self.worker_id}_{self.train_seed_start}.rou.xml"
        cfg_chunk = load_config(self.config_path)
        cfg_chunk["demand"]["warmup_seconds"] = self.warmup_actuated_s
        cfg_chunk["demand"]["measure_seconds"] = self.chunk_seconds
        generate_scenario_file(cfg_chunk, scenario, ep_seed, out_path)
        return str(out_path), ep_seed, scenario

    def _close_sumo(self) -> None:
        if self.env is not None:
            try:
                self.env.close()
            finally:
                self.env = None
                self.controller = None
                self.tracker = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._close_sumo()

        if self.fixed_route_file is not None:
            route_path = self.fixed_route_file
            run_seed = int(seed if seed is not None else self.base_seed)
            self.last_scenario = "fixed"
        else:
            route_path, run_seed, sc = self._next_training_route()
            self.last_scenario = sc
        self.last_episode_seed = run_seed

        self.env = SafeSumoEnvironment(
            route_file=route_path,
            config_path=self.config_path,
            num_seconds=self.num_seconds,
            use_gui=self.use_gui,
            fixed_ts=False,
            single_agent=False,
            add_system_info=False,
            add_per_agent_info=False,
            step_callback=self.step_callback,
            sumo_warnings=False,
            sumo_seed=run_seed,
            delta_time=1,
            observation_class=NullObservationFunction,
            reward_fn=lambda _ts: 0.0,
            skip_empty_movements=bool(
                self.cfg["baselines"]["actuated_dual_ring"].get("skip_empty_movements", True)
            ),
            track_spillback_exposure=self.track_spillback_exposure,
            countdown_enabled=self.dynamic_countdown_effect,
            dynamic_countdown_only=True,
            additional_sumo_cmd=self.additional_sumo_cmd,
        )
        self.env.reset(seed=run_seed)
        if self.on_start is not None:
            self.on_start(self.env)

        if self.tuner_mode == "coordinated_actuated":
            self.controller = CoordinatedActuatedController(
                self.env,
                self.cfg,
                dynamic_countdown_s=self.dynamic_countdown_s,
                auto_update=True,
                sensor_noise_cfg=self.sensor_noise_cfg,
                safety_recall_override=self.safety_recall_override,
                recall_mode_override=self.recall_mode_override,
                backstop_interval_s=self.backstop_interval_s,
                backstop_movements=self.backstop_movements,
            )
        else:
            self.controller = ActuatedDualRingController(
                self.env,
                self.cfg,
                dynamic_countdown_s=self.dynamic_countdown_s,
                sensor_noise_cfg=self.sensor_noise_cfg,
                safety_recall_override=self.safety_recall_override,
                recall_mode_override=self.recall_mode_override,
                backstop_interval_s=self.backstop_interval_s,
                backstop_movements=self.backstop_movements,
            )
        self.tracker = _CycleTelemetryTracker(
            self.env, self.cfg, exp_name=self.exp_name, sensor_feed=self.sensor
        )
        self.tracker.seed_initial_vehicles()
        self.fallback_active = False
        self.fallback_activations = 0
        self.fallback_ticks = 0

        self.last_cycle_s = float(np.mean(self.sd_cfg.get("cycle_bounds_s", [50.0, 106.0])))
        self.last_rel_12_s = 0.0
        self.last_rel_23_s = 0.0
        self.last_coord_strength = 0.0
        self.current_base_plan = None

        # Warm up initial actuated ticks; reset observation accumulator for final steady cycle.
        obs_window_s = min(75, self.warmup_actuated_s)
        reset_at = max(0, self.warmup_actuated_s - obs_window_s)
        for tick_i in range(self.warmup_actuated_s):
            if tick_i == reset_at:
                self.tracker.reset_window()
            actions = self.controller.select_actions()
            _, _, done, _ = self.env.step(actions)
            self.tracker.record_tick()
            if done.get("__all__", False):
                break

        if isinstance(self.controller, CoordinatedActuatedController):
            self.controller.auto_update = False
            self.current_base_plan = self.controller.compute_and_reset_round(int(round(self.env.sim_step)))
            self.last_cycle_s = float(self.current_base_plan["cycle_s"])
            self.last_rel_12_s = float(self.current_base_plan["base_rel_12_s"])
            self.last_rel_23_s = float(self.current_base_plan["base_rel_23_s"])
            self.last_coord_strength = float(self.current_base_plan["coord_strength"])

        obs = self.tracker.build_observation(
            self.last_cycle_s,
            self.last_rel_12_s,
            self.last_rel_23_s,
            self.last_coord_strength,
            ca_base_plan=self.current_base_plan,
        )
        info = {
            "scenario": self.last_scenario,
            "episode_seed": self.last_episode_seed,
            "sim_step": int(self.env.sim_step),
        }
        return obs, info

    def is_in_ai_outage(self, sim_t: Optional[int] = None) -> bool:
        """Return True if simulation time falls inside a configured AI outage window."""
        if not self.ai_outage_windows:
            return False
        t_val = int(round(self.env.sim_step)) if sim_t is None and self.env is not None else int(sim_t or 0)
        return any(a <= t_val < b for a, b in self.ai_outage_windows)

    def _activate_plain_actuated_fallback(self) -> None:
        """Switch the underlying corridor controller immediately to plain Actuated Dual-Ring."""
        assert self.controller is not None
        self.controller.apply_plain_actuated_defaults()
        if isinstance(self.controller, CoordinatedActuatedController):
            self.controller.auto_update = False
        if not self.fallback_active:
            self.fallback_activations += 1
        self.fallback_active = True

    def step(self, action: Optional[np.ndarray]):
        assert self.env is not None and self.controller is not None and self.tracker is not None
        fallback_used = False
        if action is None:
            fallback_used = True
            self._activate_plain_actuated_fallback()
            cycle_len = max(
                float(self.env.min_green),
                float(self.sd_cfg.get("warmup_actuated_s", 60) if self.last_cycle_s <= 1.0 else self.last_cycle_s),
            )
            decoded = {
                "cycle_s": float(cycle_len),
                "mov_max_greens_by_j": {
                    ts_id: list(self.controller.mov_max_greens[ts_id]) for ts_id in self.env.ts_ids
                },
                "max_gap_by_j": {ts_id: float(self.controller.gap_by_ts[ts_id]) for ts_id in self.env.ts_ids},
                "ring_order_by_j": {
                    ts_id: dict(self.controller.ring_order_by_ts[ts_id]) for ts_id in self.env.ts_ids
                },
                "offsets_by_j": {ts_id: 0.0 for ts_id in self.env.ts_ids},
                "rel_12_s": 0.0,
                "rel_23_s": 0.0,
                "coord_strength": 0.0,
                "fallback": True,
            }
        else:
            self.fallback_active = False
            if isinstance(self.controller, CoordinatedActuatedController):
                assert self.current_base_plan is not None
                decoded = decode_stage_d_v2_action(
                    action,
                    self.cfg,
                    self.spec,
                    self.current_base_plan,
                    min_green_limit=self.env.min_green,
                    max_green_limit=self.env.max_green,
                    exp_name=self.exp_name,
                )
                self.controller.current_cycle_s = int(round(decoded["cycle_s"]))
            else:
                decoded = decode_stage_d_action(
                    action,
                    self.cfg,
                    self.spec,
                    min_green_limit=self.env.min_green,
                    max_green_limit=self.env.max_green,
                    exp_name=self.exp_name,
                )
            self.controller.apply_tuner_params(
                mov_max_greens_by_j=decoded["mov_max_greens_by_j"],
                max_gap_by_j=decoded["max_gap_by_j"],
                ring_order_by_j=decoded["ring_order_by_j"],
                offsets_by_j=decoded["offsets_by_j"],
                cycle_s=decoded["cycle_s"],
                coord_strength=decoded["coord_strength"],
            )

        self.tracker.reset_window()
        n_ticks = max(1, int(round(decoded["cycle_s"])))
        truncated = False
        for _ in range(n_ticks):
            t_now = int(round(self.env.sim_step))
            in_outage = self.is_in_ai_outage(t_now)
            if in_outage:
                fallback_used = True
                self._activate_plain_actuated_fallback()
                self.fallback_ticks += 1
            elif self.ai_outage_windows and self.fallback_active:
                self.fallback_active = False
                break
            elif action is None:
                self.fallback_ticks += 1
            actions = self.controller.select_actions()
            _, _, done, _ = self.env.step(actions)
            self.tracker.record_tick()
            if done.get("__all__", False):
                truncated = True
                break

        if action is not None and not self.is_in_ai_outage():
            self.fallback_active = False

        if isinstance(self.controller, CoordinatedActuatedController):
            self.current_base_plan = self.controller.compute_and_reset_round(int(round(self.env.sim_step)))

        self.last_cycle_s = float(decoded["cycle_s"])
        self.last_rel_12_s = float(decoded["rel_12_s"])
        self.last_rel_23_s = float(decoded["rel_23_s"])
        self.last_coord_strength = float(decoded["coord_strength"])

        obs = self.tracker.build_observation(
            self.last_cycle_s,
            self.last_rel_12_s,
            self.last_rel_23_s,
            self.last_coord_strength,
            ca_base_plan=self.current_base_plan,
        )
        rw = self.tracker.compute_reward_breakdown()
        info = {
            "decoded": decoded,
            "fallback_used": fallback_used,
            "fallback_activations": int(self.fallback_activations),
            "fallback_ticks": int(self.fallback_ticks),
            "reward_wait": rw["wait_term"],
            "reward_fairness": rw["fairness_term"],
            "reward_collapse": rw["collapse_term"],
            "mean_halted": rw["mean_halted"],
            "mean_excess_wait": rw["mean_excess_wait"],
            "mean_res_q": rw["mean_res_q"],
            "backlog_growth": rw["backlog_growth"],
            "pending_end": rw["pending_end"],
            "teleports_cycle": rw["teleports_cycle"],
            "step_ticks": rw["step_ticks"],
            "sim_step": int(self.env.sim_step),
            "scenario": self.last_scenario,
            "episode_seed": self.last_episode_seed,
        }
        return obs, float(rw["total"]), False, truncated, info

    def close(self) -> None:
        self._close_sumo()
        super().close()


def _stage_d_worker(remote, parent_remote, env_kwargs: dict) -> None:
    parent_remote.close()
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    env = StageDCorridorEnv(**env_kwargs)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                done = bool(terminated or truncated)
                if done:
                    info["terminal_observation"] = obs
                    info["TimeLimit.truncated"] = bool(truncated and not terminated)
                    obs, _ = env.reset()
                remote.send((obs, reward, done, info))
            elif cmd == "reset":
                obs, info = env.reset(seed=data)
                remote.send((obs, info))
            elif cmd == "close":
                env.close()
                remote.send(None)
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            else:
                raise NotImplementedError(f"Unknown StageD worker cmd: {cmd}")
    except Exception:
        remote.send(("__ERROR__", traceback.format_exc()))
    finally:
        env.close()
        remote.close()


class StageDCorridorVecEnv(VecEnv):
    """Spawn-based Subproc VecEnv running parallel Stage D libsumo corridor workers."""

    def __init__(
        self,
        n_workers: int,
        config_path: Optional[Union[str, Path]] = None,
        train_seed_start: int = 1000,
        route_scratch_dir: Optional[Union[str, Path]] = None,
        exp_name: str = "stage_d",
    ) -> None:
        self.n_workers = max(1, int(n_workers))
        self.exp_name = str(exp_name)
        self.config_path = Path(config_path) if config_path else (ROOT / "config" / "settings.toml")
        self.cfg = load_config(self.config_path)
        self.sd_cfg = _resolve_stage_d_cfg(self.cfg, self.exp_name)
        self.spec = load_dual_ring_spec(self.cfg)
        obs_dim, act_dim = compute_stage_d_dimensions(self.cfg, self.spec, exp_name=self.exp_name)
        clip_val = float(self.sd_cfg.get("obs_clip", 2.5))
        obs_space = spaces.Box(low=-clip_val, high=clip_val, shape=(obs_dim,), dtype=np.float32)
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)

        self.closed = False
        self.waiting = False
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_workers)])
        self.processes = []
        for idx, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            env_kwargs = {
                "config_path": str(self.config_path),
                "worker_id": idx,
                "n_workers": self.n_workers,
                "train_seed_start": int(train_seed_start),
                "route_scratch_dir": str(route_scratch_dir) if route_scratch_dir is not None else None,
                "exp_name": self.exp_name,
            }
            proc = ctx.Process(target=_stage_d_worker, args=(work_remote, remote, env_kwargs), daemon=True)
            proc.start()
            work_remote.close()
            self.processes.append(proc)

        super().__init__(self.n_workers, obs_space, act_space)

    def _recv_checked(self, remote):
        msg = remote.recv()
        if isinstance(msg, tuple) and len(msg) == 2 and isinstance(msg[0], str) and msg[0] == "__ERROR__":
            raise RuntimeError(f"Stage D worker crashed:\n{msg[1]}")
        return msg

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        results = [self._recv_checked(r) for r in self.remotes]
        obs = np.stack([res[0] for res in results], axis=0)
        self.reset_infos = [res[1] for res in results]
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        for r, act in zip(self.remotes, actions):
            r.send(("step", np.asarray(act, dtype=np.float32)))
        self.waiting = True

    def step_wait(self):
        results = [self._recv_checked(r) for r in self.remotes]
        self.waiting = False
        obs = np.stack([res[0] for res in results], axis=0)
        rews = np.asarray([res[1] for res in results], dtype=np.float32)
        dones = np.asarray([res[2] for res in results], dtype=bool)
        infos = [res[3] for res in results]
        return obs, rews, dones, infos

    def close(self) -> None:
        if self.closed:
            return
        if self.waiting:
            for r in self.remotes:
                try:
                    self._recv_checked(r)
                except Exception:
                    pass
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for r in self.remotes:
            try:
                r.recv()
            except Exception:
                pass
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.closed = True

    def get_attr(self, attr_name: str, indices=None):
        indices = self._get_indices(indices)
        return [getattr(self, attr_name, None) for _ in indices]

    def set_attr(self, attr_name: str, value, indices=None) -> None:
        return None

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        return [None for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


def run_stage_d_episode(
    route_file: str,
    seed: int,
    total_seconds: int,
    model,
    step_callback=None,
    tripinfo_file: Optional[str] = None,
    config_path: Optional[Union[str, Path]] = None,
    on_start=None,
    deterministic: bool = True,
    dynamic_countdown_s: int = 0,
    dynamic_countdown_effect: bool = False,
    exp_name: str = "stage_d",
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
    ai_outage_windows: Optional[tuple[tuple[int, int], ...]] = None,
    predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    fallback_on_error: bool = True,
    safety_recall_override: Optional[float] = None,
    recall_mode_override: Optional[str] = None,
    backstop_interval_s: float = 0.0,
    backstop_movements: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Run one complete evaluation/watch episode under a Stage D PPO policy."""
    additional_cmd = None
    if tripinfo_file is not None:
        additional_cmd = (
            f"--tripinfo-output {tripinfo_file} "
            "--tripinfo-output.write-unfinished "
            "--tripinfo-output.write-undeparted"
        )
    env = StageDCorridorEnv(
        config_path=config_path,
        route_file=route_file,
        num_seconds=total_seconds,
        sumo_seed=seed,
        step_callback=step_callback,
        additional_sumo_cmd=additional_cmd,
        on_start=on_start,
        track_spillback_exposure=True,
        dynamic_countdown_s=dynamic_countdown_s,
        dynamic_countdown_effect=dynamic_countdown_effect,
        exp_name=exp_name,
        sensor_noise_cfg=sensor_noise_cfg,
        ai_outage_windows=ai_outage_windows,
        safety_recall_override=safety_recall_override,
        recall_mode_override=recall_mode_override,
        backstop_interval_s=backstop_interval_s,
        backstop_movements=backstop_movements,
    )
    cycle_logs: list[dict[str, Any]] = []
    ai_predict_errors = 0
    try:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action: Optional[np.ndarray]
            if env.is_in_ai_outage():
                action = None
            else:
                try:
                    if predict_fn is not None:
                        action = predict_fn(obs)
                    else:
                        action, _ = model.predict(obs, deterministic=deterministic)
                    if action is None or not np.all(np.isfinite(action)):
                        raise ValueError("Non-finite Stage D AI action")
                except Exception:
                    if not fallback_on_error:
                        raise
                    ai_predict_errors += 1
                    action = None
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            cycle_logs.append(
                {
                    "sim_step": int(info["sim_step"]),
                    "reward": float(reward),
                    "decoded": info["decoded"],
                    "fallback_used": bool(info.get("fallback_used", False)),
                }
            )
        assert env.env is not None and env.controller is not None
        return {
            "sim_step": int(env.env.sim_step),
            "guard_overrides": 0,
            "gap_outs": int(env.controller.gap_outs),
            "extensions_granted": int(env.controller.extensions_granted),
            "empty_skips": int(env.controller.empty_skips),
            "recall_triggers": int(env.controller.recall_triggers),
            "recall_force_offs": int(env.controller.recall_force_offs),
            "backstop_triggers": int(env.controller.backstop_triggers),
            "backstop_triggers_by_j_mov": {
                f"{j}:{m}": int(v) for (j, m), v in env.controller.backstop_triggers_by_j_mov.items()
            },
            "tuned_max_outs": int(env.controller.tuned_max_outs),
            "coord_force_offs": int(env.controller.coord_force_offs),
            "coord_cross_defers": int(env.controller.coord_cross_defers),
            "ai_predict_errors": int(ai_predict_errors),
            "fallback_activations": int(env.fallback_activations),
            "fallback_seconds": int(env.fallback_ticks),
            "cycle_logs": cycle_logs,
            **env.controller.get_dynamic_countdown_stats(),
            **env.env.get_spillback_stats(),
        }
    finally:
        env.close()
