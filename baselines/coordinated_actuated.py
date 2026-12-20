"""Rule-based Coordinated-Actuated Dual-Ring controller with dynamic cycle, speed-based offsets, and split limits."""

from __future__ import annotations

from typing import Any, Optional

from baselines.actuated_dual_ring import ActuatedDualRingController
from baselines.scats import compute_scats_offsets, compute_scats_splits, step_scats_cycle
from envs.safe_env import NullObservationFunction, SafeSumoEnvironment, load_config
from envs.sensor_noise import SensorNoiseConfig


class CoordinatedActuatedController(ActuatedDualRingController):
    """Per-cycle demand/speed coordinator framing 1s Actuated Dual-Ring junctions."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        cfg: dict,
        green_extension_override: Optional[float] = None,
        max_gap_override: Optional[float] = None,
        dynamic_countdown_s: int = 0,
        auto_update: bool = True,
        sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
        safety_recall_override: Optional[float] = None,
        recall_mode_override: Optional[str] = None,
        backstop_interval_s: float = 0.0,
        backstop_movements: Optional[set[str]] = None,
    ) -> None:
        super().__init__(
            env,
            cfg,
            green_extension_override=green_extension_override,
            max_gap_override=max_gap_override,
            dynamic_countdown_s=dynamic_countdown_s,
            sensor_noise_cfg=sensor_noise_cfg,
            safety_recall_override=safety_recall_override,
            recall_mode_override=recall_mode_override,
            backstop_interval_s=backstop_interval_s,
            backstop_movements=backstop_movements,
        )
        self.cfg = cfg
        self.auto_update = bool(auto_update)
        self.j_ids = list(env.ts_ids)
        ca_cfg = cfg["baselines"]["coordinated_actuated"]

        self.min_cycle_s = int(ca_cfg.get("min_cycle_s", 50))
        self.max_cycle_s = int(ca_cfg.get("max_cycle_s", 150))
        self.target_low = float(ca_cfg.get("target_ds_low", 0.85))
        self.target_high = float(ca_cfg.get("target_ds_high", 0.95))
        self.midpoint = float(ca_cfg.get("ds_midpoint", 0.90))
        self.max_step_s = int(ca_cfg.get("max_cycle_step_s", 12))
        self.ema_alpha = float(ca_cfg.get("ema_alpha", 0.45))
        self.speed_ema_alpha = float(ca_cfg.get("speed_ema_alpha", 0.40))
        self.min_moving_speed_mps = float(ca_cfg.get("min_moving_speed_mps", 2.0))
        self.min_wave_speed_mps = float(ca_cfg.get("min_wave_speed_mps", 8.0))
        self.util_zone_m = float(ca_cfg.get("stopbar_util_zone_m", 14.0))
        self.bias_ratio = float(ca_cfg.get("directional_bias_ratio", 1.15))
        self.headway_s = float(ca_cfg.get("headway_cal_s", 2.0))
        self.sat_2l = float(ca_cfg.get("sat_flow_straight_2l", 3400.0))
        self.sat_1l = float(ca_cfg.get("sat_flow_single_1l", 1650.0))
        self.coord_strength_directional = float(ca_cfg.get("coord_strength_directional", 0.65))
        self.dynamic_countdown_s = max(0, int(dynamic_countdown_s))

        self.clr = int(env.yellow_time) + int(env.all_red_time)
        self.min_g = int(env.min_green)
        self.max_g = int(env.max_green)
        self.floor_cycle_s = max(self.min_cycle_s, 2 * (2 * self.min_g + self.clr) + 2 * self.clr)
        self.current_cycle_s = max(
            self.floor_cycle_s,
            min(self.max_cycle_s, int(ca_cfg.get("initial_cycle_s", 80))),
        )
        self.spacing_m = float(cfg["network"]["junction_spacing_m"])
        self.nominal_speed_mps = float(cfg["network"]["main_road_speed_mps"])
        self.measured_speed_mps = self.nominal_speed_mps

        n_mov = len(self.spec.movement_names)
        self.sat_flows = {
            m: (self.sat_2l if m in ("EB_SL", "WB_SL") else self.sat_1l)
            for m in self.spec.movement_names
        }
        self.lane_counts = {
            m: (2 if m in ("EB_SL", "WB_SL") else 1)
            for m in self.spec.movement_names
        }

        self.mov_lanes: dict[str, list[list[str]]] = {}
        self.lane_lengths: dict[str, float] = {}
        for ts_id, ts in env.traffic_signals.items():
            assert ts.kernel is not None
            self.mov_lanes[ts_id] = [list(lanes) for lanes in ts.kernel.mov_in_lanes]
            self.lane_lengths.update(ts.kernel.lane_lengths)

        # Internal corridor straight+left lanes (J1<->J2, J2<->J3) for real-time platoon speed measurement.
        eb_idx = self.spec.movement_index["EB_SL"]
        wb_idx = self.spec.movement_index["WB_SL"]
        speed_lanes: list[str] = []
        for idx in range(len(self.j_ids) - 1):
            j_w = self.j_ids[idx]
            j_e = self.j_ids[idx + 1]
            speed_lanes.extend(self.mov_lanes[j_e][eb_idx])
            speed_lanes.extend(self.mov_lanes[j_w][wb_idx])
        self.corridor_speed_lanes: tuple[str, ...] = tuple(dict.fromkeys(speed_lanes))

        self.round_start_t = 0
        self.busy_secs = {j: [0] * n_mov for j in self.j_ids}
        self.green_secs = {j: [0] * n_mov for j in self.j_ids}
        self.res_q_sum = {j: [0.0] * n_mov for j in self.j_ids}
        self.res_q_cnt = {j: [0] * n_mov for j in self.j_ids}
        self.served_cnt = {j: [0] * n_mov for j in self.j_ids}
        self.prev_mov_green = {j: [False] * n_mov for j in self.j_ids}
        self.prev_mov_vehs: dict[str, list[set[str]]] = {
            j: [set() for _ in range(n_mov)] for j in self.j_ids
        }
        self.speed_sum_round = 0.0
        self.speed_samples_round = 0

        init_y = 0.12
        self.y_ema = {j: {m: init_y for m in self.spec.movement_names} for j in self.j_ids}
        self.ds_ema = {j: {m: self.midpoint for m in self.spec.movement_names} for j in self.j_ids}

        self.lags = {j: 0 for j in self.j_ids}
        self.current_splits: dict[str, dict[str, int]] = {}
        self.round_history: list[dict] = []
        self._apply_coordinated_frame(self.current_cycle_s, self.lags, coord_strength=0.0)

    def _apply_coordinated_frame(
        self,
        cycle_target_s: int,
        new_lags: dict[str, int],
        coord_strength: float,
    ) -> dict[str, list[int]]:
        """Compute proportional per-movement limits and apply them to ActuatedDualRingController."""
        mov_max_greens: dict[str, list[int]] = {}
        for j in self.j_ids:
            splits = compute_scats_splits(
                self.y_ema[j], cycle_s=cycle_target_s, clr=self.clr, min_g=self.min_g, max_g=self.max_g
            )
            self.current_splits[j] = splits
            mov_max_greens[j] = [
                max(self.min_g, min(self.max_g, int(splits[m]))) for m in self.spec.movement_names
            ]
        self.current_cycle_s = int(cycle_target_s)
        self.lags = dict(new_lags)
        self.apply_tuner_params(
            mov_max_greens_by_j=mov_max_greens,
            offsets_by_j={j: float(new_lags[j]) for j in self.j_ids},
            cycle_s=float(self.current_cycle_s),
            coord_strength=float(coord_strength),
        )
        return mov_max_greens

    def _observe_second(self) -> None:
        """Record 1s detector occupancy, discharge counts, green-end residual queues, and platoon speed."""
        sumo = self.env.sumo
        for lane in self.corridor_speed_lanes:
            for vid in self.sensor.lane_vehicle_ids(sumo, lane):
                spd = float(sumo.vehicle.getSpeed(vid))
                if spd >= self.min_moving_speed_mps:
                    self.speed_sum_round += spd
                    self.speed_samples_round += 1

        for j_id in self.j_ids:
            ts = self.env.traffic_signals[j_id]
            kernel = ts.kernel
            assert kernel is not None
            for m_idx in range(kernel.n_mov):
                lanes = self.mov_lanes[j_id][m_idx]
                curr_vehs: set[str] = set()
                halting = 0
                busy = False
                for lane in lanes:
                    vids = self.sensor.lane_vehicle_ids(sumo, lane)
                    curr_vehs.update(vids)
                    halting += self.sensor.lane_halting_count(sumo, lane)
                    if not busy and vids:
                        l_len = self.lane_lengths[lane]
                        for vid in vids:
                            dist = l_len - float(sumo.vehicle.getLanePosition(vid))
                            if dist <= self.util_zone_m:
                                busy = True
                                break

                is_g = kernel.states[m_idx] == "GREEN"
                was_g = self.prev_mov_green[j_id][m_idx]
                if is_g:
                    self.green_secs[j_id][m_idx] += 1
                    if busy:
                        self.busy_secs[j_id][m_idx] += 1
                    crossed = len(self.prev_mov_vehs[j_id][m_idx] - curr_vehs)
                    self.served_cnt[j_id][m_idx] += crossed
                elif was_g:
                    self.res_q_sum[j_id][m_idx] += halting
                    self.res_q_cnt[j_id][m_idx] += 1

                self.prev_mov_green[j_id][m_idx] = is_g
                self.prev_mov_vehs[j_id][m_idx] = curr_vehs

    def _compute_next_plan(self, t_now: int) -> tuple[int, dict[str, int], float, float, float, float]:
        """Update smoothed DS/demands/speed and return (cycle_s, offsets, coord_strength, busiest_ds, eb_dem, wb_dem)."""
        round_dur = max(1, t_now - self.round_start_t)
        scale_h = 3600.0 / float(round_dur)
        a = self.ema_alpha
        busiest_ds = 0.0
        eb_total_dem = 0.0
        wb_total_dem = 0.0

        sumo = self.env.sumo
        for j_id in self.j_ids:
            kernel = self.env.traffic_signals[j_id].kernel
            assert kernel is not None
            for m_idx, m_name in enumerate(self.spec.movement_names):
                g_s = self.green_secs[j_id][m_idx]
                busy_s = self.busy_secs[j_id][m_idx]
                avg_res = (
                    (self.res_q_sum[j_id][m_idx] / self.res_q_cnt[j_id][m_idx])
                    if self.res_q_cnt[j_id][m_idx] > 0
                    else 0.0
                )
                if g_s >= self.min_g:
                    is_curr_green = kernel.states[m_idx] == "GREEN"
                    live_q = (
                        sum(self.sensor.lane_halting_count(sumo, l) for l in self.mov_lanes[j_id][m_idx])
                        if (self.res_q_cnt[j_id][m_idx] == 0 and is_curr_green)
                        else 0
                    )
                    eff_res = max(avg_res, float(live_q))
                    n_l = self.lane_counts[m_name]
                    ds_meas = (float(busy_s) + eff_res * (self.headway_s / n_l)) / float(g_s)
                    self.ds_ema[j_id][m_name] = (1.0 - a) * self.ds_ema[j_id][m_name] + a * ds_meas
                if self.ds_ema[j_id][m_name] > busiest_ds:
                    busiest_ds = self.ds_ema[j_id][m_name]

                served_meas = self.sensor.scale_count(self.served_cnt[j_id][m_idx], as_int=False)
                veh_demand_round = float(served_meas) + avg_res
                q_h = veh_demand_round * scale_h
                y_meas = max(0.015, q_h / self.sat_flows[m_name])
                self.y_ema[j_id][m_name] = (1.0 - a) * self.y_ema[j_id][m_name] + a * y_meas
                if m_name == "EB_SL":
                    eb_total_dem += self.y_ema[j_id][m_name] * self.sat_flows[m_name]
                elif m_name == "WB_SL":
                    wb_total_dem += self.y_ema[j_id][m_name] * self.sat_flows[m_name]

        if self.speed_samples_round > 0:
            raw_spd = self.speed_sum_round / float(self.speed_samples_round)
            clamped_spd = max(self.min_wave_speed_mps, min(self.nominal_speed_mps, raw_spd))
            av = self.speed_ema_alpha
            self.measured_speed_mps = (1.0 - av) * self.measured_speed_mps + av * clamped_spd

        next_c = step_scats_cycle(
            current_cycle_s=self.current_cycle_s,
            busiest_ds=busiest_ds,
            min_cycle_s=self.min_cycle_s,
            max_cycle_s=self.max_cycle_s,
            target_low=self.target_low,
            target_high=self.target_high,
            midpoint=self.midpoint,
            max_step_s=self.max_step_s,
            floor_cycle_s=self.floor_cycle_s,
        )
        new_lags = compute_scats_offsets(
            j_ids=self.j_ids,
            spacing_m=self.spacing_m,
            speed_mps=self.measured_speed_mps,
            eb_demand=eb_total_dem,
            wb_demand=wb_total_dem,
            bias_ratio=self.bias_ratio,
        )
        has_direction = any(v > 0 for v in new_lags.values())
        coord_str = self.coord_strength_directional if has_direction else 0.0
        return next_c, new_lags, coord_str, busiest_ds, eb_total_dem, wb_total_dem

    def _reset_round_accumulators(self, t_now: int) -> None:
        n_mov = len(self.spec.movement_names)
        self.round_start_t = t_now
        self.busy_secs = {j: [0] * n_mov for j in self.j_ids}
        self.green_secs = {j: [0] * n_mov for j in self.j_ids}
        self.res_q_sum = {j: [0.0] * n_mov for j in self.j_ids}
        self.res_q_cnt = {j: [0] * n_mov for j in self.j_ids}
        self.served_cnt = {j: [0] * n_mov for j in self.j_ids}
        self.speed_sum_round = 0.0
        self.speed_samples_round = 0

    def compute_and_reset_round(self, t_now: int) -> dict[str, Any]:
        """Recompute cycle/offsets/splits from last round telemetry, reset stats, and return plan dict."""
        next_c, new_lags, coord_str, busiest_ds, eb_dem, wb_dem = self._compute_next_plan(t_now)
        splits_by_j: dict[str, dict[str, int]] = {}
        for j in self.j_ids:
            splits_by_j[j] = compute_scats_splits(
                self.y_ema[j], cycle_s=next_c, clr=self.clr, min_g=self.min_g, max_g=self.max_g
            )
            self.current_splits[j] = dict(splits_by_j[j])
        self.current_cycle_s = int(next_c)
        self.lags = dict(new_lags)
        base_rel_12 = float(new_lags[self.j_ids[1]] - new_lags[self.j_ids[0]]) if len(self.j_ids) >= 2 else 0.0
        base_rel_23 = float(new_lags[self.j_ids[2]] - new_lags[self.j_ids[1]]) if len(self.j_ids) >= 3 else 0.0
        self._reset_round_accumulators(t_now)
        return {
            "cycle_s": float(next_c),
            "lags": dict(new_lags),
            "splits_by_j": splits_by_j,
            "base_rel_12_s": base_rel_12,
            "base_rel_23_s": base_rel_23,
            "coord_strength": float(coord_str),
            "busiest_ds": float(busiest_ds),
            "measured_speed_mps": float(self.measured_speed_mps),
            "eb_demand_sum": float(eb_dem),
            "wb_demand_sum": float(wb_dem),
        }

    def _update_round_plan(self, t_now: int) -> None:
        plan = self.compute_and_reset_round(t_now)
        mov_max_greens = {
            j: [
                max(self.min_g, min(self.max_g, int(plan["splits_by_j"][j][m])))
                for m in self.spec.movement_names
            ]
            for j in self.j_ids
        }
        self.apply_tuner_params(
            mov_max_greens_by_j=mov_max_greens,
            offsets_by_j={j: float(plan["lags"][j]) for j in self.j_ids},
            cycle_s=float(plan["cycle_s"]),
            coord_strength=float(plan["coord_strength"]),
        )
        self.round_history.append(
            {
                "t_s": t_now,
                "busiest_ds": round(plan["busiest_ds"], 3),
                "cycle_s": int(self.current_cycle_s),
                "measured_speed_mps": round(plan["measured_speed_mps"], 3),
                "eb_demand_sum": round(plan["eb_demand_sum"], 1),
                "wb_demand_sum": round(plan["wb_demand_sum"], 1),
                "lags": dict(self.lags),
                "coord_strength": round(plan["coord_strength"], 3),
            }
        )

    def select_actions(self) -> dict[str, frozenset[int]]:
        """Update 1s demand/speed stats, roll corridor cycle if due, and step actuated dual-ring."""
        t_now = int(round(self.env.sim_step))
        if t_now > 0:
            self._observe_second()
        if self.auto_update and (t_now - self.round_start_t >= self.current_cycle_s):
            self._update_round_plan(t_now)
        return super().select_actions()


def run_episode(
    route_file: str,
    seed: int,
    total_seconds: int,
    step_callback,
    tripinfo_file: str,
    config_path=None,
    on_start=None,
    max_green_override: Optional[int] = None,
    min_green_override: Optional[int] = None,
    green_durations_override: Optional[list[int]] = None,
    scenario: Optional[str] = None,
    spillback_enabled_override: Optional[bool] = None,
    track_spillback_exposure: bool = False,
    countdown_enabled: bool = False,
    green_extension_override: Optional[float] = None,
    max_gap_override: Optional[float] = None,
    dynamic_countdown_s: int = 0,
    dynamic_countdown_effect: Optional[bool] = None,
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
    safety_recall_override: Optional[float] = None,
    recall_mode_override: Optional[str] = None,
    backstop_interval_s: float = 0.0,
    backstop_movements: Optional[set[str]] = None,
) -> dict:
    """Run one 1s Coordinated-Actuated Dual-Ring episode and return telemetry."""
    if countdown_enabled and dynamic_countdown_s <= 0:
        raise ValueError(
            "Coordinated-Actuated varies green end times dynamically; use dynamic 8s countdown instead of full-red countdown."
        )
    cfg = load_config(config_path)
    ca_cfg = cfg["baselines"]["coordinated_actuated"]
    step_s = int(ca_cfg.get("step_seconds", 1))
    use_dyn_effect = bool(
        dynamic_countdown_s > 0
        and (countdown_enabled if dynamic_countdown_effect is None else dynamic_countdown_effect)
    )
    env_kwargs: dict = {
        "delta_time": step_s,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": bool(cfg["baselines"]["actuated_dual_ring"].get("skip_empty_movements", True)),
        "track_spillback_exposure": bool(track_spillback_exposure),
        "countdown_enabled": use_dyn_effect,
        "dynamic_countdown_only": True,
    }
    if max_green_override is not None:
        env_kwargs["max_green"] = int(max_green_override)
    if min_green_override is not None:
        env_kwargs["min_green"] = int(min_green_override)
    if spillback_enabled_override is not None:
        env_kwargs["spillback_enabled"] = bool(spillback_enabled_override)

    env = SafeSumoEnvironment(
        route_file=route_file,
        config_path=config_path,
        num_seconds=total_seconds,
        fixed_ts=False,
        single_agent=False,
        add_system_info=False,
        add_per_agent_info=False,
        step_callback=step_callback,
        sumo_warnings=False,
        sumo_seed=seed,
        additional_sumo_cmd=(
            f"--tripinfo-output {tripinfo_file} "
            "--tripinfo-output.write-unfinished "
            "--tripinfo-output.write-undeparted"
        ),
        **env_kwargs,
    )
    try:
        env.reset(seed=seed)
        if on_start is not None:
            on_start(env)
        controller = CoordinatedActuatedController(
            env,
            cfg,
            green_extension_override=green_extension_override,
            max_gap_override=max_gap_override,
            dynamic_countdown_s=dynamic_countdown_s,
            sensor_noise_cfg=sensor_noise_cfg,
            safety_recall_override=safety_recall_override,
            recall_mode_override=recall_mode_override,
            backstop_interval_s=backstop_interval_s,
            backstop_movements=backstop_movements,
        )
        done = {"__all__": False}
        while not done["__all__"]:
            actions = controller.select_actions()
            _, _, done, _ = env.step(actions)
        rounds = controller.round_history
        final_cycle = float(rounds[-1]["cycle_s"]) if rounds else float(controller.current_cycle_s)
        return {
            "sim_step": env.sim_step,
            "guard_overrides": 0,
            "gap_outs": int(controller.gap_outs),
            "extensions_granted": int(controller.extensions_granted),
            "empty_skips": int(controller.empty_skips),
            "tuned_max_outs": int(controller.tuned_max_outs),
            "coord_force_offs": int(controller.coord_force_offs),
            "coord_cross_defers": int(controller.coord_cross_defers),
            "ca_final_cycle_s": final_cycle,
            "ca_final_speed_mps": float(controller.measured_speed_mps),
            "ca_rounds": len(rounds),
            "recall_triggers": int(controller.recall_triggers),
            "recall_force_offs": int(controller.recall_force_offs),
            "backstop_triggers": int(controller.backstop_triggers),
            "backstop_triggers_by_j_mov": {
                f"{j}:{m}": int(v) for (j, m), v in controller.backstop_triggers_by_j_mov.items()
            },
            **controller.get_dynamic_countdown_stats(),
            **env.get_spillback_stats(),
        }
    finally:
        env.close()
