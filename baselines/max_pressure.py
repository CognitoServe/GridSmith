"""Max-Pressure rule-based controller obeying all SafeSumoEnvironment phase rules."""

from typing import Optional

from envs.safe_env import SafeSumoEnvironment, load_config


class MaxPressureController:
    """Selects the safe green phase using halting-queue pressure + anti-starvation guard."""

    def __init__(self, env: SafeSumoEnvironment, max_red_wait: int = 90) -> None:
        """Precompute incoming and internal downstream lanes per junction and phase."""
        self.env = env
        self.max_red_wait = max_red_wait
        self.all_controlled_in_lanes: set[str] = {
            lane for ts in env.traffic_signals.values() for lane in ts.lanes
        }
        self.phase_movements: dict[str, list[list[tuple[str, list[str]]]]] = {}
        self.red_wait: dict[str, list[int]] = {}
        self.guard_overrides = 0

        for ts_id, ts in env.traffic_signals.items():
            links = env.sumo.trafficlight.getControlledLinks(ts_id)
            phases_for_ts: list[list[tuple[str, list[str]]]] = []
            for green_phase in ts.green_phases:
                state = green_phase.state
                in_to_outs: dict[str, list[str]] = {}
                for link_idx, ch in enumerate(state):
                    if ch not in ("G", "g"):
                        continue
                    for in_lane, out_lane, _via in links[link_idx]:
                        outs = in_to_outs.setdefault(in_lane, [])
                        if out_lane not in outs:
                            outs.append(out_lane)
                phases_for_ts.append(list(in_to_outs.items()))
            self.phase_movements[ts_id] = phases_for_ts
            self.red_wait[ts_id] = [0] * ts.num_green_phases

    def select_actions(self) -> dict[str, int]:
        """Compute halting-queue pressure per phase while preventing minor-lane starvation."""
        sumo = self.env.sumo
        halting_counts: dict[str, int] = {}

        def get_halting(lane_id: str) -> int:
            if lane_id not in halting_counts:
                halting_counts[lane_id] = int(sumo.lane.getLastStepHaltingNumber(lane_id))
            return halting_counts[lane_id]

        actions: dict[str, int] = {}
        for ts_id, ts in self.env.traffic_signals.items():
            in_queues: list[int] = []
            pressures: list[float] = []

            for phase_idx, movements in enumerate(self.phase_movements[ts_id]):
                total_in = 0
                pressure = 0.0
                for in_lane, out_lanes in movements:
                    in_q = get_halting(in_lane)
                    total_in += in_q
                    # Network exit links lead to sinks outside the corridor -> 0 downstream queue.
                    internal_outs = [
                        get_halting(out_l) if out_l in self.all_controlled_in_lanes else 0
                        for out_l in out_lanes
                    ]
                    avg_out = sum(internal_outs) / len(internal_outs) if internal_outs else 0.0
                    pressure += in_q - avg_out

                in_queues.append(total_in)
                pressures.append(pressure)
                if phase_idx == ts.green_phase and ts.phase_state == "GREEN":
                    self.red_wait[ts_id][phase_idx] = 0
                elif total_in > 0:
                    self.red_wait[ts_id][phase_idx] += ts.delta_time
                else:
                    self.red_wait[ts_id][phase_idx] = 0

            best_phase = ts.green_phase
            best_pressure = float("-inf")
            for phase_idx, pressure in enumerate(pressures):
                if pressure > best_pressure or (
                    pressure == best_pressure and phase_idx == ts.green_phase
                ):
                    best_pressure = pressure
                    best_phase = phase_idx

            # Anti-starvation check: serve any queued phase waiting >= max_red_wait.
            chosen = best_phase
            starved = [
                (self.red_wait[ts_id][idx], idx)
                for idx in range(ts.num_green_phases)
                if in_queues[idx] > 0 and self.red_wait[ts_id][idx] >= self.max_red_wait
            ]
            if starved:
                forced_phase = max(starved)[1]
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
    scenario: Optional[str] = None,
) -> dict:
    """Run one Max-Pressure episode and return simulation info."""
    cfg = load_config(config_path)
    max_red_wait = int(cfg["baselines"]["max_pressure"]["max_red_wait"])
    env_kwargs = {}
    if max_green_override is not None:
        env_kwargs["max_green"] = int(max_green_override)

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
        return {"sim_step": env.sim_step, "guard_overrides": int(controller.guard_overrides)}
    finally:
        env.close()
