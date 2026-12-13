"""SUMO-RL wrapper that enforces all-red clearance and hard max_green from config."""

import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
from gymnasium import spaces
from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import ObservationFunction
from sumo_rl.environment.traffic_signal import TrafficSignal


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "settings.toml"


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """Load simulation and signal timing settings from config/settings.toml."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "rb") as f:
        return tomllib.load(f)


def resolve_exp_run_dir(
    cfg: dict,
    exp_name: str,
    train_seed: Optional[int] = None,
    results_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve artifact directory for an experiment run (default seed keeps legacy folder)."""
    if results_dir is not None:
        out_path = Path(results_dir)
        return out_path if out_path.is_absolute() else (ROOT / out_path)
    exp_cfg = cfg["training"][exp_name]
    default_seed = int(exp_cfg["train_seed_start"])
    effective_seed = default_seed if train_seed is None else int(train_seed)
    if effective_seed == default_seed:
        return ROOT / exp_cfg["results_dir"]
    rob_root = ROOT / cfg.get("robustness", {}).get("results_dir", "results/robustness")
    return rob_root / exp_name / f"seed_{effective_seed}"


def load_network_foes(net_file: Union[str, Path]) -> dict[str, list[set[int]]]:
    """Read SUMO's per-junction foe matrix from the .net.xml file."""
    tree = ET.parse(net_file)
    root = tree.getroot()
    foes_by_tl: dict[str, list[set[int]]] = {}

    for junction in root.findall("junction"):
        if junction.attrib.get("type") != "traffic_light":
            continue
        reqs = sorted(junction.findall("request"), key=lambda r: int(r.attrib["index"]))
        n_links = len(reqs)
        tl_foes: list[set[int]] = []
        for req in reqs:
            foe_bits = req.attrib["foes"]
            # SUMO stores foe bitstrings from highest link index (left) down to 0 (right).
            conflicts = {j for j in range(n_links) if foe_bits[n_links - 1 - j] == "1"}
            tl_foes.append(conflicts)
        foes_by_tl[junction.attrib["id"]] = tl_foes

    return foes_by_tl


def find_state_conflicts(state: str, foes_by_link: list[set[int]]) -> list[tuple[int, int]]:
    """Return any pairs of link indices (i, j) that are both green and marked as foes."""
    green_indices = [idx for idx, ch in enumerate(state) if ch in ("G", "g")]
    conflicts: list[tuple[int, int]] = []
    for pos, i in enumerate(green_indices):
        for j in green_indices[pos + 1 :]:
            if j in foes_by_link[i]:
                conflicts.append((i, j))
    return conflicts


class SafeObservationFunction(ObservationFunction):
    """Observation with accurate min_green readiness, optional max wait, and optional neighbour state."""

    def _neighbour_topology(self) -> tuple[list[str], list[tuple[Optional[str], list[str], list[str]]]]:
        """Resolve ordered junction IDs and (neighbour_id, incoming_from_nbr, outgoing_to_nbr) slots."""
        cached = getattr(self, "_cached_topology", None)
        if cached is not None:
            return cached

        env = self.ts.env
        corridor_ids = list(getattr(env, "corridor_junction_ids", env.ts_ids))
        if self.ts.id not in corridor_ids:
            corridor_ids = list(env.ts_ids)

        idx = corridor_ids.index(self.ts.id)
        nbr_candidates: list[Optional[str]] = [
            corridor_ids[idx - 1] if idx > 0 else None,
            corridor_ids[idx + 1] if idx + 1 < len(corridor_ids) else None,
        ]

        my_in_set = set(self.ts.lanes)
        my_out_set = set(self.ts.out_lanes)
        slots: list[tuple[Optional[str], list[str], list[str]]] = []
        for nbr_id in nbr_candidates:
            if nbr_id is None or nbr_id not in env.traffic_signals:
                slots.append((None, [], []))
                continue
            nbr_ts = env.traffic_signals[nbr_id]
            nbr_in_set = set(nbr_ts.lanes)
            nbr_out_set = set(nbr_ts.out_lanes)
            in_from_nbr = [lane for lane in self.ts.lanes if lane in nbr_out_set]
            out_to_nbr = [lane for lane in self.ts.out_lanes if lane in nbr_in_set]
            slots.append((nbr_id, in_from_nbr, out_to_nbr))

        cached = (corridor_ids, slots)
        self._cached_topology = cached
        return cached

    def _link_capacity(self, lanes: list[str]) -> float:
        """Compute vehicle capacity across all lanes of a directional link using SUMO-RL spacing."""
        sumo = self.ts.sumo
        cap = 0.0
        for lane in lanes:
            length = self.ts.lanes_length.get(lane)
            if length is None:
                length = float(sumo.lane.getLength(lane))
            mean_veh_len = float(sumo.lane.getLastStepLength(lane))
            cap += float(length) / (self.ts.MIN_GAP + max(1.0, mean_veh_len))
        return max(1.0, cap)

    def _neighbour_features(self) -> list[float]:
        """Build [position_one_hot, west_slot(7), east_slot(7)] with 0s for missing neighbours."""
        env = self.ts.env
        sumo = self.ts.sumo
        corridor_ids, slots = self._neighbour_topology()
        pos_one_hot = [1.0 if j_id == self.ts.id else 0.0 for j_id in corridor_ids]
        slot_width = self.ts.num_green_phases + 3

        feats: list[float] = list(pos_one_hot)
        for nbr_id, in_from_nbr, out_to_nbr in slots:
            if nbr_id is None:
                feats.extend([0.0] * slot_width)
                continue

            nbr_ts = env.traffic_signals[nbr_id]
            nbr_phase = [1.0 if nbr_ts.green_phase == i else 0.0 for i in range(self.ts.num_green_phases)]
            if getattr(nbr_ts, "phase_state", "GREEN") == "GREEN":
                nbr_elapsed = float(getattr(nbr_ts, "green_elapsed", 0))
                nbr_time = min(1.0, nbr_elapsed / max(1.0, float(nbr_ts.max_green)))
            else:
                nbr_time = 0.0

            if in_from_nbr:
                moving = sum(
                    max(0, int(sumo.lane.getLastStepVehicleNumber(l)) - int(sumo.lane.getLastStepHaltingNumber(l)))
                    for l in in_from_nbr
                )
                in_moving_norm = min(1.0, moving / self._link_capacity(in_from_nbr))
            else:
                in_moving_norm = 0.0

            if out_to_nbr:
                out_halting = sum(int(sumo.lane.getLastStepHaltingNumber(l)) for l in out_to_nbr)
                out_queue_norm = min(1.0, out_halting / self._link_capacity(out_to_nbr))
            else:
                out_queue_norm = 0.0

            feats.extend(nbr_phase + [nbr_time, in_moving_norm, out_queue_norm])
        return feats

    def __call__(self) -> np.ndarray:
        """Return local obs plus optional per-lane max wait and Stage B neighbour features."""
        phase_id = [1 if self.ts.green_phase == i else 0 for i in range(self.ts.num_green_phases)]
        phase_state = getattr(self.ts, "phase_state", "GREEN")
        green_elapsed = getattr(self.ts, "green_elapsed", self.ts.time_since_last_phase_change)
        ready = 1 if (phase_state == "GREEN" and green_elapsed >= self.ts.min_green) else 0
        density = self.ts.get_lanes_density()
        queue = self.ts.get_lanes_queue()
        obs = phase_id + [ready] + density + queue
        if getattr(self.ts.env, "obs_include_max_wait", False):
            norm_s = float(getattr(self.ts.env, "obs_max_wait_norm_s", 180.0))
            obs = obs + self.ts.get_lanes_max_wait(norm_s)
        if getattr(self.ts.env, "obs_include_neighbours", False):
            obs = obs + self._neighbour_features()
        return np.array(obs, dtype=np.float32)

    def observation_space(self) -> spaces.Box:
        """Return observation space bounds matching enabled features."""
        mult = 3 if getattr(self.ts.env, "obs_include_max_wait", False) else 2
        size = self.ts.num_green_phases + 1 + mult * len(self.ts.lanes)
        if getattr(self.ts.env, "obs_include_neighbours", False):
            n_corridor = len(getattr(self.ts.env, "corridor_junction_ids", self.ts.env.ts_ids))
            size += n_corridor + 2 * (self.ts.num_green_phases + 3)
        return spaces.Box(
            low=np.zeros(size, dtype=np.float32),
            high=np.ones(size, dtype=np.float32),
        )


class SafeTrafficSignal(TrafficSignal):
    """TrafficSignal that enforces yellow -> all-red clearance, min_green, and max_green."""

    def __init__(
        self,
        env,
        ts_id: str,
        delta_time: int,
        yellow_time: int,
        all_red_time: int,
        min_green: int,
        max_green: int,
        begin_time: int,
        reward_fn: Union[str, Callable],
        sumo,
        fairness_threshold_s: float = 90.0,
        fairness_weight: float = 0.0,
        switch_penalty_weight: float = 0.0,
        pressure_weight: float = 0.0,
    ) -> None:
        """Initialize signal with hard safety transition state and reward tracking."""
        self.all_red_time = all_red_time
        self.fairness_threshold_s = float(fairness_threshold_s)
        self.fairness_weight = float(fairness_weight)
        self.switch_penalty_weight = float(switch_penalty_weight)
        self.pressure_weight = float(pressure_weight)
        self._switched_last_step = False
        self.last_reward_parts = {
            "wait_reward": 0.0,
            "fairness_penalty": 0.0,
            "switch_penalty": 0.0,
            "pressure_penalty": 0.0,
            "neighbour_reward": 0.0,
            "total_reward": 0.0,
        }
        self.phase_state = "GREEN"
        self.green_elapsed = 0
        self.clearance_elapsed = 0
        self.target_green_phase = 0
        self.all_red_state = ""
        if reward_fn in (
            "diff_waiting_time_plus_fairness",
            "diff_waiting_time_plus_fairness_plus_switch",
            "diff_waiting_time_plus_fairness_plus_pressure",
        ):
            resolved_reward = self._diff_waiting_time_plus_fairness_reward
        elif reward_fn == "diff-waiting-time":
            resolved_reward = self._diff_waiting_time_reward
        else:
            resolved_reward = reward_fn
        super().__init__(
            env=env,
            ts_id=ts_id,
            delta_time=delta_time,
            yellow_time=yellow_time,
            min_green=min_green,
            max_green=max_green,
            begin_time=begin_time,
            reward_fn=resolved_reward,
            sumo=sumo,
        )

    def get_lanes_max_wait(self, norm_s: float) -> list[float]:
        """Return normalized [0, 1] longest stopped wait (speed < 0.1 m/s) per incoming lane."""
        denom = max(1.0, float(norm_s))
        out: list[float] = []
        for lane in self.lanes:
            if self.sumo.lane.getLastStepHaltingNumber(lane) <= 0:
                out.append(0.0)
                continue
            max_w = 0.0
            for veh_id in self.sumo.lane.getLastStepVehicleIDs(lane):
                if self.sumo.vehicle.getSpeed(veh_id) < 0.1:
                    w = float(self.sumo.vehicle.getWaitingTime(veh_id))
                    if w > max_w:
                        max_w = w
            out.append(min(1.0, max_w / denom))
        return out

    def _consume_switch_penalty(self) -> float:
        """Return Step 3 switching penalty if the agent initiated a switch this step, then reset."""
        penalty = -self.switch_penalty_weight if self._switched_last_step else 0.0
        self._switched_last_step = False
        return penalty

    def _internal_out_lanes(self) -> list[str]:
        """Return outgoing lanes connected to downstream controlled junctions (cached)."""
        cached = getattr(self, "_cached_internal_out_lanes", None)
        if cached is not None:
            return cached
        all_in = {lane for ts in self.env.traffic_signals.values() for lane in ts.lanes}
        cached = [lane for lane in self.out_lanes if lane in all_in]
        self._cached_internal_out_lanes = cached
        return cached

    def _compute_pressure_penalty(self) -> float:
        """Stage C1 pressure penalty: -w * |Q_in - Q_out_internal| / 100.0."""
        if self.pressure_weight <= 0.0:
            return 0.0
        q_in = sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in self.lanes)
        q_out = sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in self._internal_out_lanes())
        return -self.pressure_weight * abs(q_in - q_out) / 100.0

    def _diff_waiting_time_reward(self, _ts=None):
        """Step 1 waiting-time reduction reward (+ optional Step 3 switch penalty / pressure)."""
        wait_r = float(super()._diff_waiting_time_reward())
        switch_p = self._consume_switch_penalty()
        pressure_p = self._compute_pressure_penalty()
        total_r = wait_r + switch_p + pressure_p
        self.last_reward_parts = {
            "wait_reward": wait_r,
            "fairness_penalty": 0.0,
            "switch_penalty": switch_p,
            "pressure_penalty": pressure_p,
            "neighbour_reward": 0.0,
            "total_reward": total_r,
        }
        return total_r

    def _diff_waiting_time_plus_fairness_reward(self, _ts=None) -> float:
        """Reward Steps 2-3 + C1: diff-wait minus >90s fairness, optional switch, optional pressure."""
        wait_r = float(super()._diff_waiting_time_reward())
        excess_100s = 0.0
        for lane in self.lanes:
            if self.sumo.lane.getLastStepHaltingNumber(lane) <= 0:
                continue
            for veh_id in self.sumo.lane.getLastStepVehicleIDs(lane):
                veh_wait = float(self.sumo.vehicle.getWaitingTime(veh_id))
                if veh_wait > self.fairness_threshold_s:
                    excess_100s += (veh_wait - self.fairness_threshold_s) / 100.0
        fairness_p = -self.fairness_weight * excess_100s
        switch_p = self._consume_switch_penalty()
        pressure_p = self._compute_pressure_penalty()
        total_r = wait_r + fairness_p + switch_p + pressure_p
        self.last_reward_parts = {
            "wait_reward": wait_r,
            "fairness_penalty": fairness_p,
            "switch_penalty": switch_p,
            "pressure_penalty": pressure_p,
            "neighbour_reward": 0.0,
            "total_reward": total_r,
        }
        return total_r

    def _build_phases(self) -> None:
        """Load safe green phases (ignoring yellow/all-red) and build transition states."""
        phases = self.sumo.trafficlight.getAllProgramLogics(self.id)[0].phases
        green_states = [
            p.state
            for p in phases
            if "y" not in p.state and (p.state.count("r") + p.state.count("s") != len(p.state))
        ]
        if self.env.fixed_ts:
            self.num_green_phases = len(green_states)
            return

        self.green_phases = [self.sumo.trafficlight.Phase(self.max_green, s) for s in green_states]
        self.num_green_phases = len(self.green_phases)
        self.all_red_state = "r" * len(green_states[0])
        self.all_phases = self.green_phases.copy()
        self.yellow_dict = {}

        for i, p1 in enumerate(self.green_phases):
            for j, p2 in enumerate(self.green_phases):
                if i == j:
                    continue
                yellow_state = "".join(
                    "y" if (p1.state[k] in ("G", "g") and p2.state[k] in ("r", "s")) else p1.state[k]
                    for k in range(len(p1.state))
                )
                self.yellow_dict[(i, j)] = len(self.all_phases)
                self.all_phases.append(self.sumo.trafficlight.Phase(self.yellow_time, yellow_state))

        logic = self.sumo.trafficlight.getAllProgramLogics(self.id)[0]
        logic.type = 0
        logic.phases = self.all_phases
        self.sumo.trafficlight.setProgramLogic(self.id, logic)
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.green_phases[0].state)

    def _start_transition(self, new_phase: int) -> None:
        """Begin yellow clearance before switching to new_phase."""
        yellow_idx = self.yellow_dict[(self.green_phase, new_phase)]
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[yellow_idx].state)
        self.target_green_phase = new_phase
        self.green_phase = new_phase
        self.phase_state = "YELLOW"
        self.is_yellow = True
        self.clearance_elapsed = 0
        self.time_since_last_phase_change = 0

    def update(self) -> None:
        """Advance signal timers by 1 simulation second and enforce clearance/max_green."""
        self.time_since_last_phase_change += 1

        if self.phase_state == "YELLOW":
            self.clearance_elapsed += 1
            if self.clearance_elapsed >= self.yellow_time:
                if self.all_red_time > 0:
                    self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_red_state)
                    self.phase_state = "ALL_RED"
                    self.is_yellow = False
                    self.clearance_elapsed = 0
                else:
                    self._activate_target_green()
            return

        if self.phase_state == "ALL_RED":
            self.clearance_elapsed += 1
            if self.clearance_elapsed >= self.all_red_time:
                self._activate_target_green()
            return

        if self.phase_state == "GREEN":
            self.green_elapsed += 1
            if self.green_elapsed >= self.max_green:
                next_phase = (self.green_phase + 1) % self.num_green_phases
                self._start_transition(next_phase)

    def _activate_target_green(self) -> None:
        """Switch signal from clearance to the target green phase."""
        self.sumo.trafficlight.setRedYellowGreenState(
            self.id, self.green_phases[self.target_green_phase].state
        )
        self.phase_state = "GREEN"
        self.is_yellow = False
        self.green_elapsed = 0

    def set_next_phase(self, new_phase: int) -> None:
        """Accept a phase change only while GREEN and after min_green has elapsed."""
        self.next_action_time = self.env.sim_step + self.delta_time
        self._switched_last_step = False
        if self.phase_state != "GREEN":
            return

        new_phase = int(new_phase)
        if new_phase == self.green_phase or self.green_elapsed < self.min_green:
            return

        self._switched_last_step = True
        self._start_transition(new_phase)


class SafeSumoEnvironment(SumoEnvironment):
    """SumoEnvironment wrapper loading timings from config and enforcing SafeTrafficSignal."""

    def __init__(
        self,
        route_file: str,
        config_path: Optional[Union[str, Path]] = None,
        net_file: Optional[str] = None,
        step_callback: Optional[Callable[[float, dict[str, str]], None]] = None,
        **kwargs,
    ) -> None:
        """Create a SafeSumoEnvironment using timings from config/settings.toml."""
        cfg = load_config(config_path)
        timings = cfg["signal_timings"]

        self.all_red_time = int(kwargs.pop("all_red_time", timings["all_red_time"]))
        self.fairness_threshold_s = float(kwargs.pop("fairness_threshold_s", 90.0))
        self.fairness_weight = float(kwargs.pop("fairness_weight", 0.0))
        self.switch_penalty_weight = float(kwargs.pop("switch_penalty_weight", 0.0))
        self.pressure_weight = float(kwargs.pop("pressure_weight", 0.0))
        self.neighbour_reward_weight = float(kwargs.pop("neighbour_reward_weight", 0.0))
        self.guard_max_red_wait = int(kwargs.pop("guard_max_red_wait", 0))
        self.obs_include_max_wait = bool(kwargs.pop("obs_include_max_wait", False))
        self.obs_max_wait_norm_s = float(kwargs.pop("obs_max_wait_norm_s", 180.0))
        self.obs_include_neighbours = bool(kwargs.pop("obs_include_neighbours", False))
        self.corridor_junction_ids = list(cfg["network"]["junction_ids"])
        self.step_callback = step_callback
        self.guard_phase_in_lanes: dict[str, list[list[str]]] = {}
        self.guard_red_wait: dict[str, list[int]] = {}
        self.guard_override_count = 0

        resolved_net = net_file or str(ROOT / cfg["network"]["net_file"])
        kwargs.setdefault("delta_time", int(timings["delta_time"]))
        kwargs.setdefault("yellow_time", int(timings["yellow_time"]))
        kwargs.setdefault("min_green", int(timings["min_green"]))
        kwargs.setdefault("max_green", int(timings["max_green"]))
        kwargs.setdefault("time_to_teleport", int(timings.get("time_to_teleport", 300)))
        kwargs.setdefault("observation_class", SafeObservationFunction)

        raw_reward_fn = kwargs.get("reward_fn", "diff-waiting-time")
        if raw_reward_fn in (
            "diff_waiting_time_plus_fairness",
            "diff_waiting_time_plus_fairness_plus_switch",
            "diff_waiting_time_plus_fairness_plus_pressure",
        ):
            kwargs["reward_fn"] = "diff-waiting-time"

        super().__init__(net_file=resolved_net, route_file=route_file, **kwargs)
        self.reward_fn = raw_reward_fn

    def reset(self, seed: Optional[int] = None, **kwargs):
        """Reset simulation and attach SafeTrafficSignal controllers."""
        super(SumoEnvironment, self).reset(seed=seed, **kwargs)

        if self.episode != 0:
            self.close()
            self.save_csv(self.out_csv_name, self.episode)
        self.episode += 1
        self.metrics = []

        if seed is not None:
            self.sumo_seed = seed
        self._start_simulation()

        if isinstance(self.reward_fn, dict):
            self.traffic_signals = {
                ts: SafeTrafficSignal(
                    self, ts, self.delta_time, self.yellow_time, self.all_red_time,
                    self.min_green, self.max_green, self.begin_time, self.reward_fn[ts], self.sumo,
                    fairness_threshold_s=self.fairness_threshold_s,
                    fairness_weight=self.fairness_weight,
                    switch_penalty_weight=self.switch_penalty_weight,
                    pressure_weight=self.pressure_weight,
                )
                for ts in self.ts_ids
            }
        else:
            self.traffic_signals = {
                ts: SafeTrafficSignal(
                    self, ts, self.delta_time, self.yellow_time, self.all_red_time,
                    self.min_green, self.max_green, self.begin_time, self.reward_fn, self.sumo,
                    fairness_threshold_s=self.fairness_threshold_s,
                    fairness_weight=self.fairness_weight,
                    switch_penalty_weight=self.switch_penalty_weight,
                    pressure_weight=self.pressure_weight,
                )
                for ts in self.ts_ids
            }

        self.guard_override_count = 0
        self.guard_phase_in_lanes = {}
        self.guard_red_wait = {}
        if self.guard_max_red_wait > 0 and not self.fixed_ts:
            for ts_id, ts in self.traffic_signals.items():
                links = self.sumo.trafficlight.getControlledLinks(ts_id)
                phase_lanes: list[list[str]] = []
                for green_phase in ts.green_phases:
                    seen: list[str] = []
                    for link_idx, ch in enumerate(green_phase.state):
                        if ch not in ("G", "g"):
                            continue
                        for in_lane, _out, _via in links[link_idx]:
                            if in_lane not in seen:
                                seen.append(in_lane)
                    phase_lanes.append(seen)
                self.guard_phase_in_lanes[ts_id] = phase_lanes
                self.guard_red_wait[ts_id] = [0] * ts.num_green_phases

        self.vehicles = dict()
        obs = self._compute_observations()
        if self.single_agent:
            return obs[self.ts_ids[0]], self._compute_info()
        return obs

    def _apply_actions(self, actions) -> None:
        """Apply chosen actions, enforcing the 90s anti-starvation guard if configured."""
        if self.guard_max_red_wait <= 0 or self.fixed_ts:
            super()._apply_actions(actions)
            return

        guarded = dict(actions)
        for ts_id, ts in self.traffic_signals.items():
            if ts.time_to_act:
                phase_lanes = self.guard_phase_in_lanes[ts_id]
                in_queues = [
                    sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in lanes)
                    for lanes in phase_lanes
                ]
                red_waits = self.guard_red_wait[ts_id]
                for p_idx in range(ts.num_green_phases):
                    if p_idx == ts.green_phase and ts.phase_state == "GREEN":
                        red_waits[p_idx] = 0
                    elif in_queues[p_idx] > 0:
                        red_waits[p_idx] += ts.delta_time
                    else:
                        red_waits[p_idx] = 0

                starved = [
                    (red_waits[p_idx], p_idx)
                    for p_idx in range(ts.num_green_phases)
                    if in_queues[p_idx] > 0 and red_waits[p_idx] >= self.guard_max_red_wait
                ]
                if starved:
                    forced_phase = max(starved)[1]
                    if forced_phase != int(guarded[ts_id]) and ts.phase_state == "GREEN" and ts.green_elapsed >= ts.min_green:
                        self.guard_override_count += 1
                    guarded[ts_id] = forced_phase

        super()._apply_actions(guarded)

    def _compute_rewards(self) -> dict[str, float]:
        """Compute per-signal rewards and optionally blend neighbour rewards (Stage C2)."""
        rewards = super()._compute_rewards()
        if self.neighbour_reward_weight <= 0.0 or not rewards:
            return rewards

        own_rewards = {ts_id: float(val) for ts_id, val in rewards.items()}
        corridor = list(getattr(self, "corridor_junction_ids", self.ts_ids))
        idx_map = {j_id: pos for pos, j_id in enumerate(corridor)}
        shared: dict[str, float] = {}
        for ts_id, own_r in own_rewards.items():
            pos = idx_map.get(ts_id)
            nbrs: list[str] = []
            if pos is not None:
                if pos > 0 and corridor[pos - 1] in own_rewards:
                    nbrs.append(corridor[pos - 1])
                if pos + 1 < len(corridor) and corridor[pos + 1] in own_rewards:
                    nbrs.append(corridor[pos + 1])
            nbr_mean = sum(own_rewards[n] for n in nbrs) / len(nbrs) if nbrs else 0.0
            nbr_bonus = self.neighbour_reward_weight * nbr_mean
            total_r = own_r + nbr_bonus
            self.rewards[ts_id] = total_r
            self.traffic_signals[ts_id].last_reward_parts["neighbour_reward"] = nbr_bonus
            self.traffic_signals[ts_id].last_reward_parts["total_reward"] = total_r
            shared[ts_id] = total_r
        return shared

    def _sumo_step(self) -> None:
        """Advance SUMO by 1 second and optionally report live signal states."""
        super()._sumo_step()
        if self.step_callback is not None:
            states = {ts: self.sumo.trafficlight.getRedYellowGreenState(ts) for ts in self.ts_ids}
            self.step_callback(self.sim_step, states)
