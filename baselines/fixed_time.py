"""Fixed-Time baseline controller using safe 4-phase durations from config."""

from typing import Optional

from envs.safe_env import SafeSumoEnvironment, load_config


def resolve_fixed_green_durations(cfg: dict, max_green_override: Optional[int] = None) -> list[int]:
    """Return [P1, P2, P3, P4] green durations, expanding P1 when testing another max_green."""
    durations = [int(d) for d in cfg["baselines"]["fixed_time"]["green_durations"]]
    if max_green_override is not None:
        min_green = int(cfg["signal_timings"]["min_green"])
        durations = [int(max_green_override), min_green, min_green, min_green]
    return durations


def apply_fixed_time_program(env: SafeSumoEnvironment, green_durations: list[int]) -> list[int]:
    """Set static 4-phase safe program (green -> yellow -> all-red) and return phase durations."""
    yellow_s = int(env.yellow_time)
    all_red_s = int(env.all_red_time)
    phase_durations: list[int] = []

    for ts_idx, ts_id in enumerate(env.ts_ids):
        logic = env.sumo.trafficlight.getAllProgramLogics(ts_id)[0]
        green_states = [
            p.state
            for p in logic.phases
            if "y" not in p.state and (p.state.count("r") + p.state.count("s") != len(p.state))
        ]
        all_red_state = "r" * len(green_states[0])
        new_phases = []
        if ts_idx == 0:
            phase_durations = []
        for idx, state in enumerate(green_states):
            g_dur = int(green_durations[idx])
            new_phases.append(env.sumo.trafficlight.Phase(g_dur, state))
            yellow_state = "".join("y" if ch in ("G", "g") else "r" for ch in state)
            new_phases.append(env.sumo.trafficlight.Phase(yellow_s, yellow_state))
            if ts_idx == 0:
                phase_durations.extend([g_dur, yellow_s])
            if all_red_s > 0:
                new_phases.append(env.sumo.trafficlight.Phase(all_red_s, all_red_state))
                if ts_idx == 0:
                    phase_durations.append(all_red_s)

        logic.type = 0
        logic.phases = new_phases
        env.sumo.trafficlight.setProgramLogic(ts_id, logic)
        env.sumo.trafficlight.setPhase(ts_id, 0)

    return phase_durations


def run_episode(
    route_file: str,
    seed: int,
    total_seconds: int,
    step_callback,
    tripinfo_file: str,
    config_path=None,
    on_start=None,
    max_green_override: Optional[int] = None,
    scenario: Optional[str] = None,
) -> dict:
    """Run one Fixed-Time episode and return simulation info."""
    cfg = load_config(config_path)
    green_durations = resolve_fixed_green_durations(cfg, max_green_override)
    env_kwargs = {}
    if max_green_override is not None:
        env_kwargs["max_green"] = int(max_green_override)

    env = SafeSumoEnvironment(
        route_file=route_file,
        config_path=config_path,
        num_seconds=total_seconds,
        fixed_ts=True,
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
        apply_fixed_time_program(env, green_durations)
        if on_start is not None:
            on_start(env)
        done = {"__all__": False}
        while not done["__all__"]:
            _, _, done, _ = env.step({})
        return {"sim_step": env.sim_step}
    finally:
        env.close()
