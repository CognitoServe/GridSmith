"""Max-Pressure baseline controller adapted for the 8-pair dual-ring left-hand phase design."""

from typing import Optional

from envs.safe_env import NullObservationFunction, SafeSumoEnvironment, load_config


class MaxPressureController:
    """Selects among the 8 dual-ring allowed pairs using per-movement pressure + empty skipping + 90s guard."""

    def __init__(self, env: SafeSumoEnvironment, max_red_wait: int = 90) -> None:
        self.env = env
        self.max_red_wait = int(max_red_wait)
        self.spec = env.dual_ring_spec
        self.n_mov = len(self.spec.movement_names)
        self.all_controlled_in_lanes: set[str] = {
            lane for ts in env.traffic_signals.values() for lane in ts.lanes
        }
        # For each junction and movement m, store list of (in_lane, [out_lanes])
        self.mov_links: dict[str, list[list[tuple[str, list[str]]]]] = {}
        self.red_wait: dict[str, list[int]] = {}
        self.guard_overrides = 0

        for ts_id in env.ts_ids:
            links = env.sumo.trafficlight.getControlledLinks(ts_id)
            per_mov: list[list[tuple[str, list[str]]]] = []
            for link_group in self.spec.link_groups:
                in_to_outs: dict[str, list[str]] = {}
                for link_idx in link_group:
                    for in_lane, out_lane, _via in links[link_idx]:
                        outs = in_to_outs.setdefault(in_lane, [])
                        if out_lane not in outs:
                            outs.append(out_lane)
                per_mov.append(list(in_to_outs.items()))
            self.mov_links[ts_id] = per_mov
            self.red_wait[ts_id] = [0] * self.n_mov

    def select_actions(self) -> dict[str, int]:
        """Compute pressure for all 8 dual-ring pairs while skipping empty movements and capping waits."""
        sumo = self.env.sumo
        halting_counts: dict[str, int] = {}

        def get_halting(lane_id: str) -> int:
            if lane_id not in halting_counts:
                halting_counts[lane_id] = int(sumo.lane.getLastStepHaltingNumber(lane_id))
            return halting_counts[lane_id]

        actions: dict[str, int] = {}
        for ts_id, ts in self.env.traffic_signals.items():
            kernel = ts.kernel
            assert kernel is not None
            in_queues: list[int] = [0] * self.n_mov
            mov_pressures: list[float] = [0.0] * self.n_mov
            has_call: list[bool] = [False] * self.n_mov
            is_blocked: list[bool] = [False] * self.n_mov

            for m_idx, movements in enumerate(self.mov_links[ts_id]):
                total_in = 0
                pressure = 0.0
                for in_lane, out_lanes in movements:
                    in_q = get_halting(in_lane)
                    total_in += in_q
                    internal_outs = [
                        get_halting(out_l) if out_l in self.all_controlled_in_lanes else 0
                        for out_l in out_lanes
                    ]
                    avg_out = sum(internal_outs) / len(internal_outs) if internal_outs else 0.0
                    pressure += in_q - avg_out

                in_queues[m_idx] = total_in
                mov_pressures[m_idx] = pressure
                raw_call = (not ts.skip_empty_movements) or kernel.movement_has_call(m_idx)
                blocked = kernel.is_spillback_blocked(m_idx)
                is_blocked[m_idx] = blocked
                if blocked and raw_call:
                    if kernel.states[m_idx] == "GREEN" and kernel.elapsed[m_idx] >= kernel.min_green:
                        kernel._tick_cut[m_idx] = True
                    else:
                        kernel.note_controller_spillback_skip(m_idx)
                has_call[m_idx] = raw_call and (not blocked)

                if kernel.states[m_idx] == "GREEN":
                    self.red_wait[ts_id][m_idx] = 0
                elif total_in > 0:
                    self.red_wait[ts_id][m_idx] += ts.delta_time
                else:
                    self.red_wait[ts_id][m_idx] = 0

            def pair_score(p_idx: int) -> tuple[bool, float, bool]:
                m1, m2 = self.spec.pair_movements[p_idx]
                active_movs = [m for m in (m1, m2) if has_call[m] and kernel.cooldown_s[m] <= 0]
                any_call = len(active_movs) > 0
                total_p = sum(mov_pressures[m] for m in active_movs)
                is_curr = p_idx == ts.green_phase
                return (any_call, total_p, is_curr)

            best_phase = max(range(len(self.spec.pair_movements)), key=pair_score)

            # Anti-starvation check across individual non-blocked movements.
            chosen = best_phase
            starved = [
                (self.red_wait[ts_id][m], m)
                for m in range(self.n_mov)
                if in_queues[m] > 0 and self.red_wait[ts_id][m] >= self.max_red_wait and not is_blocked[m]
            ]
            if starved:
                starved_m = max(starved)[1]
                containing_pairs = [
                    p_idx
                    for p_idx, (m1, m2) in enumerate(self.spec.pair_movements)
                    if starved_m in (m1, m2)
                ]
                forced_phase = max(containing_pairs, key=pair_score)
                if forced_phase != best_phase and ts.phase_state == "GREEN" and ts.green_elapsed >= ts.min_green:
                    self.guard_overrides += 1
                chosen = forced_phase

            actions[ts_id] = chosen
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
    """Run one dual-ring Max-Pressure episode and return telemetry."""
    if countdown_enabled:
        raise ValueError("Max-Pressure adjusts greens dynamically and cannot show a reliable countdown timer.")
    cfg = load_config(config_path)
    max_red_wait = int(cfg["baselines"]["max_pressure"]["max_red_wait"])
    eff_min_green = (
        int(min_green_override)
        if min_green_override is not None
        else int(cfg["baselines"]["max_pressure"].get("min_green", cfg["signal_timings"]["min_green"]))
    )
    env_kwargs: dict = {
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "min_green": eff_min_green,
        "track_spillback_exposure": bool(track_spillback_exposure),
    }
    if max_green_override is not None:
        env_kwargs["max_green"] = int(max_green_override)
    if spillback_enabled_override is not None:
        env_kwargs["spillback_enabled"] = bool(spillback_enabled_override)

    env = SafeSumoEnvironment(
        route_file=route_file,
        config_path=config_path,
        num_seconds=total_seconds,
        fixed_ts=False,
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
        controller = MaxPressureController(env, max_red_wait=max_red_wait)
        done = {"__all__": False}
        while not done["__all__"]:
            actions = controller.select_actions()
            _, _, done, _ = env.step(actions)
        return {
            "sim_step": env.sim_step,
            "guard_overrides": int(controller.guard_overrides),
            **env.get_spillback_stats(),
        }
    finally:
        env.close()
