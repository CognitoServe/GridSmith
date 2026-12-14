"""Fixed-Time baseline controller enforcing dual-ring safety and 80% downstream spillback."""

from typing import Optional

from envs.safe_env import DualRingSpec, NullObservationFunction, SafeSumoEnvironment, SafeTrafficSignal, load_config


FIXED_PAIR_INDICES = (0, 1, 4, 5)  # P1_EW_SL, P2_EW_R, P5_NS_SL, P6_NS_R


def resolve_fixed_green_durations(
    cfg: dict,
    max_green_override: Optional[int] = None,
    min_green_override: Optional[int] = None,
) -> list[int]:
    """Return [P1, P2, P5, P6] green durations, expanding P1 for max_green and clamping >= min_green."""
    durations = [int(d) for d in cfg["baselines"]["fixed_time"]["green_durations"]]
    if max_green_override is not None:
        min_g = int(min_green_override if min_green_override is not None else cfg["signal_timings"]["min_green"])
        durations = [int(max_green_override), min_g, min_g, min_g]
    elif min_green_override is not None:
        min_g = int(min_green_override)
        durations = [max(d, min_g) for d in durations]
    return durations


def build_static_timeline(
    spec: DualRingSpec,
    green_durations: list[int],
    yellow_s: int,
    all_red_s: int,
) -> tuple[list[tuple[str, frozenset[int], int]], int]:
    """Build a 1-second-resolution per-cycle table of (slot_kind, requested_movs, elapsed_in_slot)."""
    intergreen = int(yellow_s) + int(all_red_s)
    slots: list[tuple[str, frozenset[int], int]] = []
    for pair_idx, g_dur in zip(FIXED_PAIR_INDICES, green_durations):
        movs = frozenset(spec.pair_movements[pair_idx])
        for sec in range(int(g_dur)):
            slots.append(("GREEN", movs, sec))
        for sec in range(int(yellow_s)):
            slots.append(("YELLOW", movs, sec))
        for sec in range(int(all_red_s)):
            slots.append(("CLEARING", movs, sec))
    if intergreen <= 0 and not slots:
        raise ValueError("Static schedule cannot be empty")
    return slots, len(slots)


def init_static_schedule_offsets(
    env: SafeSumoEnvironment,
    timeline: list[tuple[str, frozenset[int], int]],
    lags: dict[str, int],
) -> None:
    """Initialize each junction's DualRingMovementKernel state to match its t=0 cycle offset."""
    cycle_s = len(timeline)
    for ts_id, ts in env.traffic_signals.items():
        kernel = ts.kernel
        assert kernel is not None
        lag = int(lags.get(ts_id, 0))
        tau = (-lag) % cycle_s
        kind, movs, slot_elapsed = timeline[tau]

        if kind == "GREEN":
            kernel.reset_state(set(movs), initial_elapsed=slot_elapsed)
            ts._manual_mode = True
            ts._manual_requested = movs
        elif kind == "YELLOW":
            kernel.reset_state(None)
            for m in movs:
                kernel.states[m] = "YELLOW"
                kernel.elapsed[m] = slot_elapsed
            ts._manual_mode = True
            ts._manual_requested = frozenset()
        else:
            kernel.reset_state(None)
            for m in movs:
                kernel.states[m] = "CLEARING"
                kernel.elapsed[m] = slot_elapsed
            ts._manual_mode = True
            ts._manual_requested = frozenset()

        state_str = kernel.render_state()
        ts._refresh_summary_state(state_str)
        env.sumo.trafficlight.setRedYellowGreenState(ts_id, state_str)


class StaticScheduleController:
    """1s static Fixed-Time / Coordinated FT controller using the dual-ring safety kernel."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        green_durations: list[int],
        lags: Optional[dict[str, int]] = None,
    ) -> None:
        self.env = env
        self.lags = lags or {ts_id: 0 for ts_id in env.ts_ids}
        self.timeline, self.cycle_s = build_static_timeline(
            env.dual_ring_spec,
            green_durations,
            yellow_s=env.yellow_time,
            all_red_s=env.all_red_time,
        )
        if lags:
            init_static_schedule_offsets(env, self.timeline, self.lags)

    def select_actions(self) -> dict[str, frozenset[int]]:
        """Return desired movement sets for each junction at the current simulation second."""
        t_now = int(round(self.env.sim_step))
        actions: dict[str, frozenset[int]] = {}
        for ts_id in self.env.ts_ids:
            tau = (t_now - int(self.lags.get(ts_id, 0))) % self.cycle_s
            kind, movs, _ = self.timeline[tau]
            actions[ts_id] = movs if kind == "GREEN" else frozenset()
        return actions


def run_static_episode(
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
    lags: Optional[dict[str, int]] = None,
    spillback_enabled_override: Optional[bool] = None,
    track_spillback_exposure: bool = False,
) -> dict:
    """Run one 1s-resolution static Fixed-Time (or Coordinated FT) episode through SafeSumoEnvironment."""
    cfg = load_config(config_path)
    green_durations = (
        [int(d) for d in green_durations_override]
        if green_durations_override is not None
        else resolve_fixed_green_durations(cfg, max_green_override, min_green_override)
    )
    env_kwargs: dict = {
        "delta_time": 1,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": False,
        "track_spillback_exposure": bool(track_spillback_exposure),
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
        controller = StaticScheduleController(env, green_durations, lags=lags)
        if on_start is not None:
            on_start(env)

        done = {"__all__": False}
        while not done["__all__"]:
            _, _, done, _ = env.step(controller.select_actions())

        return {"sim_step": env.sim_step, "guard_overrides": 0, **env.get_spillback_stats()}
    finally:
        env.close()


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
) -> dict:
    """Run one Fixed-Time episode enforcing hard safety and downstream spillback rules."""
    return run_static_episode(
        route_file=route_file,
        seed=seed,
        total_seconds=total_seconds,
        step_callback=step_callback,
        tripinfo_file=tripinfo_file,
        config_path=config_path,
        on_start=on_start,
        max_green_override=max_green_override,
        min_green_override=min_green_override,
        green_durations_override=green_durations_override,
        lags=None,
        spillback_enabled_override=spillback_enabled_override,
        track_spillback_exposure=track_spillback_exposure,
    )
