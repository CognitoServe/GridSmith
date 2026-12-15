"""SCATS-style rule-based corridor cycle controller on dual-ring safety kernel."""

import math
from typing import Optional

from baselines.fixed_time import build_dual_ring_timeline
from envs.safe_env import DualRingSpec, NullObservationFunction, SafeSumoEnvironment, load_config


def compute_scats_offsets(
    j_ids: list[str],
    spacing_m: float,
    speed_mps: float,
    eb_demand: float,
    wb_demand: float,
    bias_ratio: float = 1.15,
) -> dict[str, int]:
    """Compute corridor green-wave offsets from free-flow travel time (500 m / 13.89 m/s = 36 s)."""
    step_lag = round(float(spacing_m) / max(0.1, float(speed_mps)))
    if eb_demand > bias_ratio * max(1.0, wb_demand):
        ordered = j_ids
    elif wb_demand > bias_ratio * max(1.0, eb_demand):
        ordered = list(reversed(j_ids))
    else:
        return {j: 0 for j in j_ids}
    return {j: idx * step_lag for idx, j in enumerate(ordered)}


def _split_pair(
    budget: int,
    w1: float,
    w2: float,
    min_g: int,
    max_g: int,
) -> tuple[int, int]:
    """Split a ring green budget between two sequential movements within [min_g, max_g]."""
    tot = max(1e-6, w1 + w2)
    g1 = round(budget * w1 / tot)
    g1 = max(min_g, min(max_g, g1))
    g2 = budget - g1
    if g2 < min_g:
        g2 = min_g
        g1 = max(min_g, min(max_g, budget - g2))
    elif g2 > max_g:
        g2 = max_g
        g1 = max(min_g, min(max_g, budget - g2))
    return int(g1), int(g2)


def compute_scats_splits(
    demand_ratios: dict[str, float],
    cycle_s: int,
    clr: int,
    min_g: int,
    max_g: int,
) -> dict[str, int]:
    """Allocate junction dual-ring green durations proportionally to movement flow ratios inside cycle_s."""
    bar_min = 2 * min_g + clr
    bar_max = 2 * max_g + clr
    avail = max(2 * bar_min, int(cycle_s) - 2 * clr)

    y_main = max(
        demand_ratios["EB_SL"] + demand_ratios["WB_R"],
        demand_ratios["WB_SL"] + demand_ratios["EB_R"],
        1e-4,
    )
    y_cross = max(
        demand_ratios["NB_SL"] + demand_ratios["SB_R"],
        demand_ratios["SB_SL"] + demand_ratios["NB_R"],
        1e-4,
    )
    target_main = round(avail * y_main / (y_main + y_cross))
    lo_main = max(bar_min, avail - bar_max)
    hi_main = min(bar_max, avail - bar_min)

    best_score: tuple[float, int] | None = None
    best_splits: dict[str, int] | None = None
    for cand_main in range(lo_main, hi_main + 1):
        cand_cross = avail - cand_main
        m_b = cand_main - clr
        c_b = cand_cross - clr
        eb_sl, wb_r = _split_pair(m_b, demand_ratios["EB_SL"], demand_ratios["WB_R"], min_g, max_g)
        wb_sl, eb_r = _split_pair(m_b, demand_ratios["WB_SL"], demand_ratios["EB_R"], min_g, max_g)
        nb_sl, sb_r = _split_pair(c_b, demand_ratios["NB_SL"], demand_ratios["SB_R"], min_g, max_g)
        sb_sl, nb_r = _split_pair(c_b, demand_ratios["SB_SL"], demand_ratios["NB_R"], min_g, max_g)
        worst_ds_ratio = max(
            demand_ratios["EB_SL"] / eb_sl,
            demand_ratios["WB_R"] / wb_r,
            demand_ratios["WB_SL"] / wb_sl,
            demand_ratios["EB_R"] / eb_r,
            demand_ratios["NB_SL"] / nb_sl,
            demand_ratios["SB_R"] / sb_r,
            demand_ratios["SB_SL"] / sb_sl,
            demand_ratios["NB_R"] / nb_r,
        )
        # Equisaturate bottleneck DS across all 8 dual-ring movements; break ties by flow ratio.
        score = (round(worst_ds_ratio, 6), abs(cand_main - target_main))
        if best_score is None or score < best_score:
            best_score = score
            best_splits = {
                "EB_SL": eb_sl,
                "WB_SL": wb_sl,
                "EB_R": eb_r,
                "WB_R": wb_r,
                "NB_SL": nb_sl,
                "SB_SL": sb_sl,
                "NB_R": nb_r,
                "SB_R": sb_r,
            }

    assert best_splits is not None
    return best_splits


def step_scats_cycle(
    current_cycle_s: int,
    busiest_ds: float,
    min_cycle_s: int,
    max_cycle_s: int,
    target_low: float = 0.85,
    target_high: float = 0.95,
    midpoint: float = 0.90,
    max_step_s: int = 12,
    floor_cycle_s: int = 56,
) -> int:
    """Adjust common corridor cycle each round to keep busiest movement inside [0.85, 0.95] DS."""
    eff_min = max(int(min_cycle_s), int(floor_cycle_s))
    c_now = int(current_cycle_s)
    if busiest_ds > target_high:
        raw = max(4, round(c_now * (busiest_ds - midpoint)))
        c_next = c_now + min(int(max_step_s), raw)
    elif busiest_ds < target_low:
        raw = max(4, round(c_now * (midpoint - busiest_ds)))
        c_next = c_now - min(int(max_step_s), raw)
    else:
        c_next = c_now
    return max(eff_min, min(int(max_cycle_s), c_next))


class ScatsController:
    """SCATS-style round-based controller updating corridor cycle, splits, and offsets online."""

    def __init__(self, env: SafeSumoEnvironment, cfg: dict) -> None:
        self.env = env
        self.cfg = cfg
        self.spec: DualRingSpec = env.dual_ring_spec
        self.j_ids = list(env.ts_ids)
        sc_cfg = cfg["baselines"]["scats"]

        self.min_cycle_s = int(sc_cfg.get("min_cycle_s", 50))
        self.max_cycle_s = int(sc_cfg.get("max_cycle_s", 150))
        self.target_low = float(sc_cfg.get("target_ds_low", 0.85))
        self.target_high = float(sc_cfg.get("target_ds_high", 0.95))
        self.midpoint = float(sc_cfg.get("ds_midpoint", 0.90))
        self.max_step_s = int(sc_cfg.get("max_cycle_step_s", 12))
        self.ema_alpha = float(sc_cfg.get("ema_alpha", 0.45))
        self.util_zone_m = float(sc_cfg.get("stopbar_util_zone_m", 14.0))
        self.bias_ratio = float(sc_cfg.get("directional_bias_ratio", 1.15))
        self.headway_s = float(sc_cfg.get("headway_cal_s", 2.0))
        self.sat_2l = float(sc_cfg.get("sat_flow_straight_2l", 3400.0))
        self.sat_1l = float(sc_cfg.get("sat_flow_single_1l", 1650.0))

        self.clr = int(env.yellow_time) + int(env.all_red_time)
        self.min_g = int(env.min_green)
        self.max_g = int(env.max_green)
        self.floor_cycle_s = 2 * (2 * self.min_g + self.clr) + 2 * self.clr
        self.current_cycle_s = max(
            self.floor_cycle_s,
            min(self.max_cycle_s, int(sc_cfg.get("initial_cycle_s", 80))),
        )
        self.spacing_m = float(cfg["network"]["junction_spacing_m"])
        self.speed_mps = float(cfg["network"]["main_road_speed_mps"])

        n_mov = len(self.spec.movement_names)
        self.sat_flows = {
            m: (self.sat_2l if m in ("EB_SL", "WB_SL") else self.sat_1l)
            for m in self.spec.movement_names
        }
        self.lane_counts = {
            m: (2 if m in ("EB_SL", "WB_SL") else 1)
            for m in self.spec.movement_names
        }

        # Precompute per-junction incoming lanes & lengths for 1s loop/DS telemetry.
        self.mov_lanes: dict[str, list[list[str]]] = {}
        self.lane_lengths: dict[str, float] = {}
        for ts_id, ts in env.traffic_signals.items():
            assert ts.kernel is not None
            self.mov_lanes[ts_id] = [list(lanes) for lanes in ts.kernel.mov_in_lanes]
            self.lane_lengths.update(ts.kernel.lane_lengths)

        # Round-level accumulators reset after each corridor round.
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

        # Exponentially smoothed hourly flow ratio y_ema = flow_veh_h / sat_flow per movement.
        init_y = 0.12
        self.y_ema = {j: {m: init_y for m in self.spec.movement_names} for j in self.j_ids}
        self.ds_ema = {j: {m: self.midpoint for m in self.spec.movement_names} for j in self.j_ids}

        # Build initial balanced schedules across all junctions.
        self.lags = {j: 0 for j in self.j_ids}
        self.timelines: dict[str, list[tuple[frozenset[int], list[str], list[int]]]] = {}
        self.round_history: list[dict] = []
        self._build_corridor_schedules(self.current_cycle_s, self.lags)

    def _build_corridor_schedules(self, cycle_target_s: int, new_lags: dict[str, int]) -> None:
        """Build per-junction dual-ring timelines sharing the exact common cycle length."""
        built_cycles: set[int] = set()
        for j in self.j_ids:
            greens = compute_scats_splits(
                self.y_ema[j], cycle_s=cycle_target_s, clr=self.clr, min_g=self.min_g, max_g=self.max_g
            )
            tl, realized_c = build_dual_ring_timeline(
                self.spec, greens, yellow_s=self.env.yellow_time, all_red_s=self.env.all_red_time
            )
            self.timelines[j] = tl
            built_cycles.add(realized_c)
        self.current_cycle_s = max(built_cycles)
        self.lags = dict(new_lags)

    def _observe_second(self) -> None:
        """Collect 1-second loop utilization, departures, and green-end residual queues."""
        sumo = self.env.sumo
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
                    vids = list(sumo.lane.getLastStepVehicleIDs(lane))
                    curr_vehs.update(vids)
                    halting += int(sumo.lane.getLastStepHaltingNumber(lane))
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

    def _update_round_plan(self, t_now: int) -> None:
        """Compute round DS, smooth demands, step common cycle C, and update splits + offsets."""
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
                # Ignore truncated boundary greens (< min_g) caused by offset shifts when updating DS.
                if g_s >= self.min_g:
                    is_curr_green = kernel.states[m_idx] == "GREEN"
                    live_q = (
                        sum(int(sumo.lane.getLastStepHaltingNumber(l)) for l in self.mov_lanes[j_id][m_idx])
                        if (self.res_q_cnt[j_id][m_idx] == 0 and is_curr_green)
                        else 0
                    )
                    eff_res = max(avg_res, float(live_q))
                    n_l = self.lane_counts[m_name]
                    ds_meas = (float(busy_s) + eff_res * (self.headway_s / n_l)) / float(g_s)
                    self.ds_ema[j_id][m_name] = (1.0 - a) * self.ds_ema[j_id][m_name] + a * ds_meas
                if self.ds_ema[j_id][m_name] > busiest_ds:
                    busiest_ds = self.ds_ema[j_id][m_name]

                veh_demand_round = float(self.served_cnt[j_id][m_idx]) + avg_res
                q_h = veh_demand_round * scale_h
                y_meas = max(0.015, q_h / self.sat_flows[m_name])
                self.y_ema[j_id][m_name] = (1.0 - a) * self.y_ema[j_id][m_name] + a * y_meas
                if m_name == "EB_SL":
                    eb_total_dem += self.y_ema[j_id][m_name] * self.sat_flows[m_name]
                elif m_name == "WB_SL":
                    wb_total_dem += self.y_ema[j_id][m_name] * self.sat_flows[m_name]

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
            speed_mps=self.speed_mps,
            eb_demand=eb_total_dem,
            wb_demand=wb_total_dem,
            bias_ratio=self.bias_ratio,
        )
        self._build_corridor_schedules(next_c, new_lags)
        self.round_history.append(
            {
                "t_s": t_now,
                "busiest_ds": round(busiest_ds, 3),
                "cycle_s": self.current_cycle_s,
                "eb_demand_sum": round(eb_total_dem, 1),
                "wb_demand_sum": round(wb_total_dem, 1),
                "lags": dict(self.lags),
            }
        )

        n_mov = len(self.spec.movement_names)
        self.round_start_t = t_now
        self.busy_secs = {j: [0] * n_mov for j in self.j_ids}
        self.green_secs = {j: [0] * n_mov for j in self.j_ids}
        self.res_q_sum = {j: [0.0] * n_mov for j in self.j_ids}
        self.res_q_cnt = {j: [0] * n_mov for j in self.j_ids}
        self.served_cnt = {j: [0] * n_mov for j in self.j_ids}

    def select_actions(self) -> dict[str, frozenset[int]]:
        """Update 1s DS telemetry, trigger round cycle update when due, and return active movements."""
        t_now = int(round(self.env.sim_step))
        if t_now > 0:
            self._observe_second()
        if t_now - self.round_start_t >= self.current_cycle_s:
            self._update_round_plan(t_now)

        t_rel = t_now - self.round_start_t
        actions: dict[str, frozenset[int]] = {}
        for ts_id in self.j_ids:
            tl = self.timelines[ts_id]
            tau = (t_rel - int(self.lags.get(ts_id, 0))) % len(tl)
            actions[ts_id] = tl[tau][0]
        return actions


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
) -> dict:
    """Run one 1s SCATS-style corridor episode with hard dual-ring safety and optional countdown."""
    cfg = load_config(config_path)
    env_kwargs: dict = {
        "delta_time": 1,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": False,
        "track_spillback_exposure": bool(track_spillback_exposure),
        "countdown_enabled": bool(countdown_enabled),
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
        controller = ScatsController(env, cfg)
        if on_start is not None:
            on_start(env)
        done = {"__all__": False}
        while not done["__all__"]:
            _, _, done, _ = env.step(controller.select_actions())

        rounds = controller.round_history
        final_cycle = float(rounds[-1]["cycle_s"]) if rounds else float(controller.current_cycle_s)
        return {
            "sim_step": env.sim_step,
            "guard_overrides": 0,
            "scats_final_cycle_s": final_cycle,
            "scats_rounds": len(rounds),
            **env.get_spillback_stats(),
        }
    finally:
        env.close()
