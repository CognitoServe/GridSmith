"""Actuated dual-ring baseline controller using ~2.5s arrival extension, gap-out, and empty skipping."""

from typing import Optional

from envs.safe_env import NullObservationFunction, SafeSumoEnvironment, SafeTrafficSignal, load_config


class ActuatedDualRingController:
    """Two-ring per-movement actuated controller behind a Main/Cross barrier."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        cfg: dict,
        green_extension_override: Optional[float] = None,
        max_gap_override: Optional[float] = None,
    ) -> None:
        self.env = env
        self.spec = env.dual_ring_spec
        act_cfg = cfg["baselines"]["actuated_dual_ring"]
        self.detector_zone_m = float(act_cfg.get("detector_zone_m", 35.0))
        self.stopbar_hold_m = float(act_cfg.get("stopbar_hold_m", 12.0))
        self.green_extension_s = (
            float(green_extension_override)
            if green_extension_override is not None
            else float(act_cfg.get("green_extension_s", 2.5))
        )
        self.max_gap_s = (
            float(max_gap_override)
            if max_gap_override is not None
            else float(act_cfg.get("max_gap_s", 3.5))
        )
        self.skip_empty = bool(act_cfg.get("skip_empty_movements", True))

        n_mov = len(self.spec.movement_names)
        self.barrier: dict[str, str] = {ts: "IDLE" for ts in env.ts_ids}
        self.ring_choice: dict[str, dict[int, Optional[int]]] = {
            ts: {1: None, 2: None} for ts in env.ts_ids
        }
        self.served_in_visit: dict[str, set[int]] = {ts: set() for ts in env.ts_ids}
        self.seen_arrivals: dict[str, list[set[str]]] = {
            ts: [set() for _ in range(n_mov)] for ts in env.ts_ids
        }
        self.hold_until: dict[str, list[float]] = {
            ts: [float(env.min_green)] * n_mov for ts in env.ts_ids
        }
        self.last_active: dict[str, list[float]] = {
            ts: [0.0] * n_mov for ts in env.ts_ids
        }
        self.gap_outs = 0
        self.extensions_granted = 0
        self.empty_skips = 0

    def _update_movement_detectors(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Update vehicle extension / gap timers for one GREEN movement; return True if gapped out."""
        kernel = ts.kernel
        assert kernel is not None
        ts_id = ts.id
        if kernel.states[mov_idx] != "GREEN":
            self.seen_arrivals[ts_id][mov_idx].clear()
            self.hold_until[ts_id][mov_idx] = float(kernel.min_green)
            self.last_active[ts_id][mov_idx] = 0.0
            return False

        elapsed = float(kernel.elapsed[mov_idx])
        halting = 0
        in_det_zone: set[str] = set()
        queue_discharging = False
        sumo = self.env.sumo

        for lane in kernel.mov_in_lanes[mov_idx]:
            halting += int(sumo.lane.getLastStepHaltingNumber(lane))
            lane_len = kernel.lane_lengths[lane]
            for veh_id in sumo.lane.getLastStepVehicleIDs(lane):
                dist_to_stop = lane_len - float(sumo.vehicle.getLanePosition(veh_id))
                if dist_to_stop <= self.detector_zone_m:
                    in_det_zone.add(veh_id)
                speed = float(sumo.vehicle.getSpeed(veh_id))
                if speed < 1.0 or dist_to_stop <= self.stopbar_hold_m:
                    queue_discharging = True

        seen = self.seen_arrivals[ts_id][mov_idx]
        new_arrivals = in_det_zone - seen
        if new_arrivals:
            seen.update(new_arrivals)
            self.hold_until[ts_id][mov_idx] = max(
                self.hold_until[ts_id][mov_idx],
                elapsed + self.green_extension_s,
            )
            self.extensions_granted += len(new_arrivals)

        if halting > 0 or queue_discharging:
            self.last_active[ts_id][mov_idx] = elapsed
            if halting > 0:
                self.hold_until[ts_id][mov_idx] = max(
                    self.hold_until[ts_id][mov_idx],
                    elapsed + 1.5,
                )
        elif in_det_zone:
            self.last_active[ts_id][mov_idx] = elapsed

        return (
            elapsed >= kernel.min_green
            and elapsed >= self.hold_until[ts_id][mov_idx]
            and (elapsed - self.last_active[ts_id][mov_idx]) >= self.max_gap_s
        )

    def _should_retire_green(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Return True if an active GREEN movement should retire this tick."""
        kernel = ts.kernel
        assert kernel is not None
        gapped = self._update_movement_detectors(ts, mov_idx)
        if gapped and kernel.states[mov_idx] == "GREEN":
            self.gap_outs += 1
            return True
        return False

    def _on_movement_start(self, ts: SafeTrafficSignal, mov_idx: int) -> None:
        """Hook invoked when a RED movement is committed to start GREEN."""
        return None

    def _has_call(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Check whether a movement has demand and is not blocked by downstream spillback."""
        kernel = ts.kernel
        assert kernel is not None
        raw_call = (not self.skip_empty) or kernel.movement_has_call(mov_idx)
        if not raw_call:
            return False
        if kernel.is_spillback_blocked(mov_idx):
            kernel.note_controller_spillback_skip(mov_idx)
            return False
        return True

    def _barrier_clear(self, ts: SafeTrafficSignal, barrier_name: str) -> bool:
        """Return True when every movement in the barrier is completely RED."""
        assert ts.kernel is not None
        return all(
            ts.kernel.states[m] == "RED"
            for m in self.spec.barrier_movements[barrier_name]
        )

    def _barrier_has_call(self, ts: SafeTrafficSignal, barrier_name: str, unserved_only: bool = False) -> bool:
        """Check if any (optionally unserved) movement in a barrier is waiting for green."""
        served = self.served_in_visit[ts.id]
        for m in self.spec.barrier_movements[barrier_name]:
            if unserved_only and m in served:
                continue
            if self._has_call(ts, m):
                return True
        return False

    def _assign_free_rings(self, ts: SafeTrafficSignal, bar_name: str, check_served: bool = True) -> None:
        """Assign each idle ring to its next eligible movement within bar_name."""
        kernel = ts.kernel
        assert kernel is not None
        r_choice = self.ring_choice[ts.id]
        served = self.served_in_visit[ts.id]
        for r in (1, 2):
            if r_choice[r] is not None:
                continue
            for cand in self.spec.ring_movements[(bar_name, r)]:
                if check_served and cand in served:
                    continue
                if kernel.cooldown_s[cand] > 0:
                    continue
                if not self._has_call(ts, cand):
                    self.empty_skips += 1
                    continue
                if all(kernel.states[f] == "RED" for f in kernel.mov_foes[cand]):
                    r_choice[r] = cand
                    served.add(cand)
                    self._on_movement_start(ts, cand)
                    break

    def select_actions(self) -> dict[str, frozenset[int]]:
        """Update Ring 1 / Ring 2 decisions for each junction and return requested movements."""
        actions: dict[str, frozenset[int]] = {}
        for ts_id, ts in self.env.traffic_signals.items():
            kernel = ts.kernel
            assert kernel is not None

            r_choice = self.ring_choice[ts_id]
            retire = [self._should_retire_green(ts, m) for m in range(kernel.n_mov)]

            # 1. Retire movements that maxed out, finished green, or hit downstream spillback after min_green.
            for r in (1, 2):
                curr = r_choice[r]
                if curr is None:
                    continue
                if kernel.states[curr] != "GREEN":
                    r_choice[r] = None
                elif kernel.elapsed[curr] >= kernel.min_green and kernel.is_spillback_blocked(curr):
                    r_choice[r] = None
                    kernel._tick_cut[curr] = True
                elif retire[curr]:
                    r_choice[r] = None

            bar = self.barrier[ts_id]
            if bar == "IDLE":
                if self._barrier_has_call(ts, "MAIN"):
                    bar = "MAIN"
                    self.barrier[ts_id] = bar
                    self.served_in_visit[ts_id].clear()
                elif self._barrier_has_call(ts, "CROSS"):
                    bar = "CROSS"
                    self.barrier[ts_id] = bar
                    self.served_in_visit[ts_id].clear()

            if bar in ("MAIN", "CROSS"):
                other_bar = "CROSS" if bar == "MAIN" else "MAIN"
                self._assign_free_rings(ts, bar, check_served=True)

                # When both rings are idle and no unserved waiting calls remain in this barrier, cross or rest.
                if (
                    r_choice[1] is None
                    and r_choice[2] is None
                    and not self._barrier_has_call(ts, bar, unserved_only=True)
                    and self._barrier_clear(ts, bar)
                ):
                    if self._barrier_has_call(ts, other_bar):
                        self.barrier[ts_id] = other_bar
                        self.served_in_visit[ts_id].clear()
                    elif self._barrier_has_call(ts, bar):
                        self.served_in_visit[ts_id].clear()
                    else:
                        self.barrier[ts_id] = "IDLE"
                        self.served_in_visit[ts_id].clear()

                    new_bar = self.barrier[ts_id]
                    if new_bar in ("MAIN", "CROSS"):
                        self._assign_free_rings(ts, new_bar, check_served=False)

            req = frozenset(m for m in (r_choice[1], r_choice[2]) if m is not None)
            actions[ts_id] = req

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
    green_extension_override: Optional[float] = None,
    max_gap_override: Optional[float] = None,
) -> dict:
    """Run one Actuated Dual-Ring episode at 1s loop resolution and return telemetry."""
    if countdown_enabled:
        raise ValueError("Actuated Dual-Ring varies green end times dynamically and cannot show a reliable countdown timer.")
    cfg = load_config(config_path)
    act_cfg = cfg["baselines"]["actuated_dual_ring"]
    step_s = int(act_cfg.get("step_seconds", 1))
    env_kwargs: dict = {
        "delta_time": step_s,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": bool(act_cfg.get("skip_empty_movements", True)),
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
        if on_start is not None:
            on_start(env)
        controller = ActuatedDualRingController(
            env,
            cfg,
            green_extension_override=green_extension_override,
            max_gap_override=max_gap_override,
        )
        done = {"__all__": False}
        while not done["__all__"]:
            actions = controller.select_actions()
            _, _, done, _ = env.step(actions)
        return {
            "sim_step": env.sim_step,
            "guard_overrides": 0,
            "gap_outs": int(controller.gap_outs),
            "extensions_granted": int(controller.extensions_granted),
            "empty_skips": int(controller.empty_skips),
            **env.get_spillback_stats(),
        }
    finally:
        env.close()
