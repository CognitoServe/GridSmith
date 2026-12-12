"""Fixed-Time baseline controller using safe 4-phase durations from config."""

from envs.safe_env import SafeSumoEnvironment, load_config


def apply_fixed_time_program(env: SafeSumoEnvironment, green_durations: list[int]) -> None:
    """Set static 4-phase safe program (green -> yellow -> all-red) on J1, J2, J3."""
    yellow_s = int(env.yellow_time)
    all_red_s = int(env.all_red_time)

    for ts_id in env.ts_ids:
        logic = env.sumo.trafficlight.getAllProgramLogics(ts_id)[0]
        green_states = [
            p.state
            for p in logic.phases
            if "y" not in p.state and (p.state.count("r") + p.state.count("s") != len(p.state))
        ]
        all_red_state = "r" * len(green_states[0])
        new_phases = []
        for idx, state in enumerate(green_states):
            new_phases.append(env.sumo.trafficlight.Phase(int(green_durations[idx]), state))
            yellow_state = "".join("y" if ch in ("G", "g") else "r" for ch in state)
            new_phases.append(env.sumo.trafficlight.Phase(yellow_s, yellow_state))
            if all_red_s > 0:
                new_phases.append(env.sumo.trafficlight.Phase(all_red_s, all_red_state))

        logic.type = 0
        logic.phases = new_phases
        env.sumo.trafficlight.setProgramLogic(ts_id, logic)
        env.sumo.trafficlight.setPhase(ts_id, 0)


def run_episode(
    route_file: str,
    seed: int,
    total_seconds: int,
    step_callback,
    tripinfo_file: str,
    config_path=None,
    on_start=None,
) -> dict:
    """Run one Fixed-Time episode and return simulation info."""
    cfg = load_config(config_path)
    green_durations = [int(d) for d in cfg["baselines"]["fixed_time"]["green_durations"]]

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
        additional_sumo_cmd=f"--tripinfo-output {tripinfo_file} --tripinfo-output.write-unfinished",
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
