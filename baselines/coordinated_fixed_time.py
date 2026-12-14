"""Coordinated Fixed-Time baseline with green-wave offsets, dual-ring safety, and 80% spillback."""

from typing import Optional

from baselines.fixed_time import run_static_episode
from envs.safe_env import load_config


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
    scenario: str = "morning",
    spillback_enabled_override: Optional[bool] = None,
    track_spillback_exposure: bool = False,
    countdown_enabled: bool = False,
) -> dict:
    """Run one Coordinated Fixed-Time episode through SafeSumoEnvironment."""
    cfg = load_config(config_path)
    lags = compute_green_wave_lags(cfg, scenario)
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
        lags=lags,
        spillback_enabled_override=spillback_enabled_override,
        track_spillback_exposure=track_spillback_exposure,
        scenario=scenario or "morning",
        countdown_enabled=countdown_enabled,
    )
