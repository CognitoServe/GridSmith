"""Coordinated Fixed-Time baseline with green-wave offsets between J1, J2, J3."""

from typing import Optional

from baselines.fixed_time import apply_fixed_time_program, resolve_fixed_green_durations
from envs.safe_env import SafeSumoEnvironment, load_config


def compute_green_wave_lags(cfg: dict, scenario: str) -> dict[str, int]:
    """Compute per-junction P1 start lag (s) from junction spacing and main-road speed."""
    j_ids = list(cfg["network"]["junction_ids"])
    spacing_m = float(cfg["network"]["junction_spacing_m"])
    speed_mps = float(cfg["network"]["main_road_speed_mps"])
    step_lag = round(spacing_m / speed_mps)

    if scenario == "evening":
        ordered = list(reversed(j_ids))
    else:
        ordered = j_ids

    return {j_id: idx * step_lag for idx, j_id in enumerate(ordered)}


def apply_offsets_at_start(
    env: SafeSumoEnvironment, phase_durations: list[int], lags: dict[str, int]
) -> None:
    """Shift each signal's initial cycle position so P1 starts at t = lag (mod cycle)."""
    cycle_s = sum(phase_durations)
    for ts_id in env.ts_ids:
        lag = lags.get(ts_id, 0)
        tau = (-lag) % cycle_s
        elapsed = 0
        for p_idx, dur in enumerate(phase_durations):
            if tau < elapsed + dur:
                remaining = (elapsed + dur) - tau
                env.sumo.trafficlight.setPhase(ts_id, p_idx)
                env.sumo.trafficlight.setPhaseDuration(ts_id, remaining)
                break
            elapsed += dur


def run_episode(
    route_file: str,
    seed: int,
    total_seconds: int,
    step_callback,
    tripinfo_file: str,
    config_path=None,
    on_start=None,
    max_green_override: Optional[int] = None,
    scenario: str = "morning",
) -> dict:
    """Run one Coordinated Fixed-Time episode and return simulation info."""
    cfg = load_config(config_path)
    green_durations = resolve_fixed_green_durations(cfg, max_green_override)
    lags = compute_green_wave_lags(cfg, scenario)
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
        phase_durations = apply_fixed_time_program(env, green_durations)
        apply_offsets_at_start(env, phase_durations, lags)
        if on_start is not None:
            on_start(env)
        done = {"__all__": False}
        while not done["__all__"]:
            _, _, done, _ = env.step({})
        return {"sim_step": env.sim_step}
    finally:
        env.close()
