"""Committed-green countdown rule-based dual-ring controller (4s + 2s per queued car)."""

from typing import Optional

from baselines.actuated_dual_ring import ActuatedDualRingController
from envs.safe_env import NullObservationFunction, SafeSumoEnvironment, SafeTrafficSignal, load_config


def compute_committed_green_s(
    queued_cars: int,
    base_green_s: float = 4.0,
    per_queued_car_s: float = 2.0,
    min_green: int = 8,
    max_green: int = 60,
) -> int:
    """Compute locked green duration = 4s + 2s * queued_cars clamped to [min_green, max_green]."""
    raw = round(float(base_green_s) + float(per_queued_car_s) * max(0, int(queued_cars)))
    return max(int(min_green), min(int(max_green), int(raw)))


class CommittedGreenController(ActuatedDualRingController):
    """Dual-ring rule-based controller locking each movement's green at onset for valid countdowns."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        cfg: dict,
        base_green_override: Optional[float] = None,
        per_queued_car_override: Optional[float] = None,
    ) -> None:
        super().__init__(env, cfg)
        cg_cfg = cfg.get("baselines", {}).get("committed_green", {})
        self.base_green_s = float(
            base_green_override if base_green_override is not None else cg_cfg.get("base_green_s", 4.0)
        )
        self.per_queued_car_s = float(
            per_queued_car_override
            if per_queued_car_override is not None
            else cg_cfg.get("per_queued_car_s", 2.0)
        )
        self.skip_empty = bool(cg_cfg.get("skip_empty_movements", True))
        n_mov = len(self.spec.movement_names)
        self.committed_dur: dict[str, list[Optional[int]]] = {
            ts_id: [None] * n_mov for ts_id in env.ts_ids
        }
        self.committed_greens_started = 0
        self.committed_durations_sum_s = 0
        self.committed_queued_cars_sum = 0

    def _on_movement_start(self, ts: SafeTrafficSignal, mov_idx: int) -> None:
        """Count queued halted vehicles at green onset and lock the committed duration."""
        kernel = ts.kernel
        assert kernel is not None
        q_cars = kernel.movement_halting_count(mov_idx)
        dur = compute_committed_green_s(
            queued_cars=q_cars,
            base_green_s=self.base_green_s,
            per_queued_car_s=self.per_queued_car_s,
            min_green=kernel.min_green,
            max_green=kernel.max_green,
        )
        self.committed_dur[ts.id][mov_idx] = dur
        self.committed_greens_started += 1
        self.committed_durations_sum_s += dur
        self.committed_queued_cars_sum += q_cars

    def _should_retire_green(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Retire movement strictly when elapsed reaches its pre-committed countdown duration."""
        kernel = ts.kernel
        assert kernel is not None
        if kernel.states[mov_idx] != "GREEN":
            self.committed_dur[ts.id][mov_idx] = None
            return False
        target = self.committed_dur[ts.id][mov_idx]
        if target is None:
            return kernel.elapsed[mov_idx] >= kernel.min_green
        if kernel.elapsed[mov_idx] >= target:
            self.committed_dur[ts.id][mov_idx] = None
            return True
        return False

    def countdown_remaining_s(self, ts_id: str, mov_idx: int) -> Optional[int]:
        """Return exact remaining green countdown seconds for an active movement (or None if not GREEN)."""
        ts = self.env.traffic_signals[ts_id]
        kernel = ts.kernel
        assert kernel is not None
        if kernel.states[mov_idx] != "GREEN":
            return None
        target = self.committed_dur[ts_id][mov_idx]
        if target is None:
            return None
        return max(0, int(target) - int(kernel.elapsed[mov_idx]))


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
    base_green_override: Optional[float] = None,
    per_queued_car_override: Optional[float] = None,
) -> dict:
    """Run one 1s Committed-Green Dual-Ring episode with optional Bangkok countdown start-up."""
    cfg = load_config(config_path)
    cg_cfg = cfg.get("baselines", {}).get("committed_green", {})
    step_s = int(cg_cfg.get("step_seconds", 1))
    env_kwargs: dict = {
        "delta_time": step_s,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": bool(cg_cfg.get("skip_empty_movements", True)),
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
        if on_start is not None:
            on_start(env)
        controller = CommittedGreenController(
            env,
            cfg,
            base_green_override=base_green_override,
            per_queued_car_override=per_queued_car_override,
        )
        done = {"__all__": False}
        while not done["__all__"]:
            _, _, done, _ = env.step(controller.select_actions())
        n_started = max(1, controller.committed_greens_started)
        return {
            "sim_step": env.sim_step,
            "guard_overrides": 0,
            "gap_outs": 0,
            "extensions_granted": 0,
            "empty_skips": int(controller.empty_skips),
            "committed_greens_started": int(controller.committed_greens_started),
            "committed_mean_duration_s": round(controller.committed_durations_sum_s / n_started, 2),
            "committed_mean_queued_cars": round(controller.committed_queued_cars_sum / n_started, 2),
            **env.get_spillback_stats(),
        }
    finally:
        env.close()
