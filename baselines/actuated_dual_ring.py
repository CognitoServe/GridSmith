"""Actuated dual-ring baseline controller using ~2.5s arrival extension, gap-out, and empty skipping."""

from typing import Optional

from envs.safe_env import NullObservationFunction, SafeSumoEnvironment, SafeTrafficSignal, load_config
from envs.sensor_noise import SensorFeed, SensorNoiseConfig


class ActuatedDualRingController:
    """Two-ring per-movement actuated controller behind a Main/Cross barrier."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        cfg: dict,
        green_extension_override: Optional[float] = None,
        max_gap_override: Optional[float] = None,
        dynamic_countdown_s: int = 0,
        sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
        safety_recall_override: Optional[float] = None,
        recall_mode_override: Optional[str] = None,
        backstop_interval_s: float = 0.0,
        backstop_movements: Optional[set[str]] = None,
    ) -> None:
        self.env = env
        self.spec = env.dual_ring_spec
        self.sensor = SensorFeed(sensor_noise_cfg)
        act_cfg = cfg["baselines"]["actuated_dual_ring"]
        st_cfg = cfg.get("signal_timings", {})
        rec_cfg = st_cfg.get("recall", {})
        self.recall_mode: str = str(
            recall_mode_override
            if recall_mode_override is not None
            else rec_cfg.get("mode", "blind_probe")
        ).strip().lower()
        if safety_recall_override is not None:
            self.safety_recall_interval_s = float(safety_recall_override)
            if self.safety_recall_interval_s <= 0.0 and recall_mode_override is None:
                self.recall_mode = "none"
        else:
            self.safety_recall_interval_s = float(
                rec_cfg.get("interval_s", act_cfg.get("safety_recall_interval_s", st_cfg.get("safety_recall_interval_s", 0.0)))
            )
        self.accounting_timeout_s = float(rec_cfg.get("accounting_timeout_s", 60.0))
        self.accounting_zone_m = float(rec_cfg.get("accounting_zone_m", 100.0))
        self.accounting_upstream_independent = bool(rec_cfg.get("accounting_upstream_independent", True))
        self.health_silent_thresh_s = float(rec_cfg.get("health_silent_thresh_s", 150.0))
        self.health_nbr_min_vehs = int(rec_cfg.get("health_nbr_min_vehs", 8))
        self.backstop_interval_s = max(0.0, float(backstop_interval_s))
        self.backstop_movements: frozenset[str] = frozenset(backstop_movements) if backstop_movements else frozenset()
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

        # Dynamic Stage D parameterization hooks (neutral defaults keep stock behavior unchanged).
        self.gap_by_ts: dict[str, float] = {ts: self.max_gap_s for ts in env.ts_ids}
        self.mov_max_greens: dict[str, list[int]] = {
            ts: [int(env.max_green)] * n_mov for ts in env.ts_ids
        }
        self.ring_order_by_ts: dict[str, dict[tuple[str, int], tuple[int, ...]]] = {
            ts: dict(self.spec.ring_movements) for ts in env.ts_ids
        }
        self.coord_cycle_s: float = 0.0
        self.coord_ref_time: float = 0.0
        self.offsets_by_ts: dict[str, float] = {ts: 0.0 for ts in env.ts_ids}
        self.coord_strength: float = 0.0
        self.coord_yield_extra_s: float = float(act_cfg.get("coord_yield_extra_s", 4.0))
        self.coord_inhibit_extra_s: float = float(act_cfg.get("coord_inhibit_extra_s", 7.0))
        self.coord_post_wave_s: float = float(act_cfg.get("coord_post_wave_s", 4.0))
        self.coord_approach_m: float = float(act_cfg.get("coord_approach_m", 180.0))
        self.coord_cross_wait_cap_s: float = float(act_cfg.get("coord_cross_wait_cap_s", 55.0))

        self.dynamic_countdown_s: int = max(0, int(dynamic_countdown_s))
        self.countdown_end_at: dict[str, list[Optional[int]]] = {
            ts: [None] * n_mov for ts in env.ts_ids
        }
        self.locked_terminating: dict[str, list[bool]] = {
            ts: [False] * n_mov for ts in env.ts_ids
        }

        self.gap_outs = 0
        self.extensions_granted = 0
        self.empty_skips = 0
        self.tuned_max_outs = 0
        self.coord_force_offs = 0
        self.coord_cross_defers = 0
        self.recall_triggers = 0
        self.recall_force_offs = 0
        self.backstop_triggers = 0
        self.backstop_triggers_by_j_mov: dict[tuple[str, str], int] = {}
        self._recall_tick_started = False
        self._recall_step_tick = 0
        self.time_since_green: dict[str, list[int]] = {ts: [0] * n_mov for ts in env.ts_ids}
        self._last_start_was_recall: dict[str, list[bool]] = {ts: [False] * n_mov for ts in env.ts_ids}
        self._last_start_was_backstop: dict[str, list[bool]] = {ts: [False] * n_mov for ts in env.ts_ids}
        self._active_is_recall: dict[str, list[bool]] = {ts: [False] * n_mov for ts in env.ts_ids}
        self._probe_saw_motion: dict[str, list[bool]] = {ts: [False] * n_mov for ts in env.ts_ids}
        self._prev_states_recall: dict[str, list[str]] = {ts: ["RED"] * n_mov for ts in env.ts_ids}

        # Option A: Vehicle accounting state per junction movement.
        self._acct_prev_vehs: dict[str, list[set[str]]] = {
            ts: [set() for _ in range(n_mov)] for ts in env.ts_ids
        }
        self._acct_balance: dict[str, list[float]] = {ts: [0.0] * n_mov for ts in env.ts_ids}
        self._acct_due_since: dict[str, list[Optional[int]]] = {ts: [None] * n_mov for ts in env.ts_ids}
        self._acct_last_served_at: dict[str, list[int]] = {ts: [-1000] * n_mov for ts in env.ts_ids}
        self._acct_last_exit_tick: dict[str, list[int]] = {ts: [-1000] * n_mov for ts in env.ts_ids}

        # Option B: Per-lane silence and neighbouring-lane activity tracking.
        self._lane_to_j_mov: dict[str, tuple[str, int]] = {}
        self._j_in_lanes: dict[str, tuple[str, ...]] = {}
        self._lane_silent_s: dict[str, int] = {}
        self._lane_suspect: dict[str, bool] = {}
        self._lane_nbr_vehs: dict[str, set[str]] = {}
        for ts_id, ts in env.traffic_signals.items():
            assert ts.kernel is not None
            j_lanes: list[str] = []
            for m_idx, lanes in enumerate(ts.kernel.mov_in_lanes):
                for l_id in lanes:
                    self._lane_to_j_mov[l_id] = (ts_id, m_idx)
                    j_lanes.append(l_id)
                    self._lane_silent_s[l_id] = 0
                    self._lane_suspect[l_id] = False
                    self._lane_nbr_vehs[l_id] = set()
            self._j_in_lanes[ts_id] = tuple(dict.fromkeys(j_lanes))
        self.dyn_cd_locks_gap_or_force = 0
        self.dyn_cd_locks_limit = 0
        self.dyn_cd_extra_green_s = 0
        self.dyn_cd_waiting_greens_with_cd = 0
        self.dyn_cd_waiting_greens_without_cd = 0

    def apply_tuner_params(
        self,
        mov_max_greens_by_j: Optional[dict[str, list[int]]] = None,
        max_gap_by_j: Optional[dict[str, float]] = None,
        ring_order_by_j: Optional[dict[str, dict[tuple[str, int], tuple[int, ...]]]] = None,
        offsets_by_j: Optional[dict[str, float]] = None,
        cycle_s: Optional[float] = None,
        coord_strength: Optional[float] = None,
    ) -> None:
        """Update per-junction bounds, gaps, pair order, and corridor coordination offsets."""
        if mov_max_greens_by_j is not None:
            for ts_id, caps in mov_max_greens_by_j.items():
                ts = self.env.traffic_signals[ts_id]
                assert ts.kernel is not None
                lo = int(ts.kernel.min_green)
                hi = int(ts.kernel.max_green)
                self.mov_max_greens[ts_id] = [max(lo, min(hi, int(c))) for c in caps]
        if max_gap_by_j is not None:
            for ts_id, gap_val in max_gap_by_j.items():
                self.gap_by_ts[ts_id] = max(1.0, min(10.0, float(gap_val)))
        if ring_order_by_j is not None:
            for ts_id, order_map in ring_order_by_j.items():
                cleaned: dict[tuple[str, int], tuple[int, ...]] = {}
                for key, default_seq in self.spec.ring_movements.items():
                    cand_seq = tuple(int(m) for m in order_map.get(key, default_seq))
                    if set(cand_seq) == set(default_seq) and len(cand_seq) == len(default_seq):
                        cleaned[key] = cand_seq
                    else:
                        cleaned[key] = default_seq
                self.ring_order_by_ts[ts_id] = cleaned
        if cycle_s is not None:
            new_cyc = max(0.0, float(cycle_s))
            if self.coord_cycle_s > 1.0 and new_cyc > 1.0:
                phase_frac = (self.coord_ref_time % self.coord_cycle_s) / self.coord_cycle_s
                self.coord_ref_time = phase_frac * new_cyc
            self.coord_cycle_s = new_cyc
        if offsets_by_j is not None:
            for ts_id, off in offsets_by_j.items():
                self.offsets_by_ts[ts_id] = float(off)
        if coord_strength is not None:
            self.coord_strength = max(0.0, min(1.0, float(coord_strength)))

    def apply_plain_actuated_defaults(self) -> None:
        """Immediately revert per-junction limits, gaps, order, and offsets to stock Actuated Dual-Ring."""
        n_mov = len(self.spec.movement_names)
        for ts_id, ts in self.env.traffic_signals.items():
            max_g = int(ts.kernel.max_green) if ts.kernel is not None else int(self.env.max_green)
            self.mov_max_greens[ts_id] = [max_g] * n_mov
            self.gap_by_ts[ts_id] = float(self.max_gap_s)
            self.ring_order_by_ts[ts_id] = dict(self.spec.ring_movements)
            self.offsets_by_ts[ts_id] = 0.0
        self.coord_strength = 0.0
        self.coord_cycle_s = 0.0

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
            halting += self.sensor.lane_halting_count(sumo, lane)
            lane_len = kernel.lane_lengths[lane]
            for veh_id in self.sensor.lane_vehicle_ids(sumo, lane):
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
            self._probe_saw_motion[ts_id][mov_idx] = True
            if halting > 0:
                self.hold_until[ts_id][mov_idx] = max(
                    self.hold_until[ts_id][mov_idx],
                    elapsed + 1.5,
                )
        elif in_det_zone:
            self.last_active[ts_id][mov_idx] = elapsed
            self._probe_saw_motion[ts_id][mov_idx] = True

        if (
            self._active_is_recall[ts_id][mov_idx]
            and elapsed >= 5.0
            and not self._probe_saw_motion[ts_id][mov_idx]
            and elapsed >= kernel.min_green
        ):
            return True

        return (
            elapsed >= kernel.min_green
            and elapsed >= self.hold_until[ts_id][mov_idx]
            and (elapsed - self.last_active[ts_id][mov_idx]) >= self.gap_by_ts.get(ts_id, self.max_gap_s)
        )

    def _barrier_max_wait_s(self, ts: SafeTrafficSignal, barrier_name: str) -> float:
        """Return max accumulated vehicle wait time (s) among lanes in barrier_name."""
        kernel = ts.kernel
        assert kernel is not None
        sumo = self.env.sumo
        max_w = 0.0
        for m in self.spec.barrier_movements[barrier_name]:
            for lane in kernel.mov_in_lanes[m]:
                for veh_id in self.sensor.lane_vehicle_ids(sumo, lane):
                    w = self.sensor.vehicle_wait_s(sumo, veh_id)
                    if w > max_w:
                        max_w = w
        return max_w

    def _main_wave_expected(self, ts: SafeTrafficSignal) -> bool:
        """Return True if MAIN already has a call or has approaching vehicles upstream."""
        if self._barrier_has_call(ts, "MAIN"):
            return True
        kernel = ts.kernel
        assert kernel is not None
        sumo = self.env.sumo
        for m in self.spec.barrier_movements["MAIN"]:
            for lane in kernel.mov_in_lanes[m]:
                lane_len = kernel.lane_lengths[lane]
                for veh_id in self.sensor.lane_vehicle_ids(sumo, lane):
                    dist = lane_len - float(sumo.vehicle.getLanePosition(veh_id))
                    if dist <= self.coord_approach_m:
                        return True
        return False

    def _coord_wants_main_now(self, ts: SafeTrafficSignal, clearance_s: float) -> tuple[bool, bool]:
        """Return (should_yield_cross, should_defer_cross_start) from coordination clock."""
        if self.coord_strength <= 0.05 or self.coord_cycle_s <= 1.0:
            return False, False
        cycle_s = self.coord_cycle_s
        sim_t = self.coord_ref_time
        offset = float(self.offsets_by_ts.get(ts.id, 0.0))
        time_to_wave = (offset - sim_t) % cycle_s
        since_wave = (sim_t - offset) % cycle_s

        yield_thresh = clearance_s + self.coord_strength * self.coord_yield_extra_s
        inhibit_pre = clearance_s + self.coord_strength * self.coord_inhibit_extra_s
        inhibit_post = self.coord_strength * self.coord_post_wave_s

        in_yield_win = time_to_wave <= yield_thresh
        in_inhibit_win = (time_to_wave <= inhibit_pre) or (since_wave <= inhibit_post)
        if not (in_yield_win or in_inhibit_win):
            return False, False
        if not self._main_wave_expected(ts):
            return False, False
        if self._barrier_has_recall_due(ts, "CROSS"):
            return False, False
        if self._barrier_max_wait_s(ts, "CROSS") >= self.coord_cross_wait_cap_s:
            return False, False
        return in_yield_win, in_inhibit_win

    def _should_retire_green(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Return True if an active GREEN movement should retire this tick."""
        kernel = ts.kernel
        assert kernel is not None
        gapped = self._update_movement_detectors(ts, mov_idx)
        if kernel.states[mov_idx] != "GREEN":
            self.countdown_end_at[ts.id][mov_idx] = None
            if kernel.states[mov_idx] == "RED":
                self.locked_terminating[ts.id][mov_idx] = False
            return False

        cap_s = self.mov_max_greens.get(ts.id, [kernel.max_green] * kernel.n_mov)[mov_idx]
        cap_s = max(int(kernel.min_green), min(int(kernel.max_green), int(cap_s)))
        el = int(kernel.elapsed[mov_idx])

        if self.dynamic_countdown_s > 0:
            cd_end = self.countdown_end_at[ts.id][mov_idx]
            if cd_end is not None:
                if cap_s < cd_end and el >= kernel.min_green:
                    cd_end = max(el, cap_s)
                    self.countdown_end_at[ts.id][mov_idx] = cd_end
                if el >= cd_end and el >= kernel.min_green:
                    if cd_end >= cap_s:
                        self.tuned_max_outs += 1
                    return True
                return False

            if (cap_s - el) <= self.dynamic_countdown_s:
                self.countdown_end_at[ts.id][mov_idx] = cap_s
                self.locked_terminating[ts.id][mov_idx] = True
                self.dyn_cd_locks_limit += 1
                if el >= cap_s and el >= kernel.min_green:
                    self.tuned_max_outs += 1
                    return True
                return False

            wants_early_end = gapped
            coord_forced = False
            if (
                not wants_early_end
                and self.spec.barriers[mov_idx] == "CROSS"
                and el >= kernel.min_green
            ):
                clearance_s = float(kernel.yellow_time + kernel.all_red_time)
                should_yield, _ = self._coord_wants_main_now(ts, clearance_s)
                if should_yield:
                    wants_early_end = True
                    coord_forced = True
                    self.coord_force_offs += 1

            if wants_early_end or coord_forced:
                if gapped:
                    self.gap_outs += 1
                lock_end = min(cap_s, el + self.dynamic_countdown_s)
                self.countdown_end_at[ts.id][mov_idx] = lock_end
                self.locked_terminating[ts.id][mov_idx] = True
                self.dyn_cd_locks_gap_or_force += 1
                self.dyn_cd_extra_green_s += max(0, lock_end - el)
                if el >= lock_end and el >= kernel.min_green:
                    return True
                return False

            return False

        if kernel.elapsed[mov_idx] >= cap_s and kernel.elapsed[mov_idx] >= kernel.min_green:
            self.tuned_max_outs += 1
            return True
        if gapped:
            self.gap_outs += 1
            return True
        if (
            self.spec.barriers[mov_idx] == "CROSS"
            and kernel.elapsed[mov_idx] >= kernel.min_green
        ):
            clearance_s = float(kernel.yellow_time + kernel.all_red_time)
            should_yield, _ = self._coord_wants_main_now(ts, clearance_s)
            if should_yield:
                self.coord_force_offs += 1
                return True
        return False

    def _on_movement_start(self, ts: SafeTrafficSignal, mov_idx: int) -> None:
        """Hook invoked when a RED movement is committed to start GREEN."""
        was_rec = bool(self._last_start_was_recall.get(ts.id, [False] * 8)[mov_idx])
        was_bs = bool(self._last_start_was_backstop.get(ts.id, [False] * 8)[mov_idx])
        self._active_is_recall[ts.id][mov_idx] = was_rec or was_bs
        self._probe_saw_motion[ts.id][mov_idx] = False
        if was_bs:
            self.backstop_triggers += 1
            mov_name = self.spec.movement_names[mov_idx]
            key = (ts.id, mov_name)
            self.backstop_triggers_by_j_mov[key] = self.backstop_triggers_by_j_mov.get(key, 0) + 1
            self._last_start_was_backstop[ts.id][mov_idx] = False
            self._last_start_was_recall[ts.id][mov_idx] = False
        elif was_rec:
            self.recall_triggers += 1
            self._last_start_was_recall[ts.id][mov_idx] = False
        if self.dynamic_countdown_s > 0:
            eligible_map = getattr(self.env, "_cd_eligible_by_ts_mov", {}).get(ts.id)
            if eligible_map and eligible_map[mov_idx]:
                self.dyn_cd_waiting_greens_with_cd += 1
            else:
                self.dyn_cd_waiting_greens_without_cd += 1
        self.countdown_end_at[ts.id][mov_idx] = None
        self.locked_terminating[ts.id][mov_idx] = False

    def _is_movement_showing_countdown(
        self, ts: SafeTrafficSignal, mov_idx: int, coord_defer_cross: bool
    ) -> bool:
        """Return True when a waiting RED movement sees a committed closing countdown."""
        kernel = ts.kernel
        assert kernel is not None
        if kernel.states[mov_idx] != "RED" or kernel.cooldown_s[mov_idx] > 0:
            return False
        if not self._has_call(ts, mov_idx):
            return False

        has_locked_foe = False
        for f in kernel.mov_foes[mov_idx]:
            st = kernel.states[f]
            if st == "RED":
                continue
            if st == "GREEN":
                if self.countdown_end_at[ts.id][f] is None:
                    return False
                has_locked_foe = True
            else:  # YELLOW or ALL_RED
                if not self.locked_terminating[ts.id][f]:
                    return False
                has_locked_foe = True
        if not has_locked_foe:
            return False

        w_bar = self.spec.barriers[mov_idx]
        curr_bar = self.barrier[ts.id]
        if w_bar == "CROSS" and coord_defer_cross and curr_bar != "CROSS":
            return False
        if curr_bar in ("MAIN", "CROSS") and w_bar != curr_bar:
            if self._barrier_has_call(ts, curr_bar, unserved_only=True):
                return False

        order_map = self.ring_order_by_ts.get(ts.id, self.spec.ring_movements)
        served = self.served_in_visit[ts.id]
        for r in (1, 2):
            seq = order_map.get((w_bar, r), ())
            if mov_idx in seq:
                for prev_m in seq:
                    if prev_m == mov_idx:
                        break
                    if w_bar == curr_bar and prev_m in served:
                        continue
                    if self._has_call(ts, prev_m):
                        return False
                break
        return True

    def _update_dynamic_countdown_witnesses(
        self, ts: SafeTrafficSignal, coord_defer_cross: bool, chosen_action: frozenset[int]
    ) -> None:
        """Track front-queue stopped vehicles that visibly witness a closing countdown before GREEN."""
        if self.dynamic_countdown_s <= 0 or not self.env.countdown_enabled:
            return
        kernel = ts.kernel
        assert kernel is not None
        sumo = self.env.sumo
        zone_m = float(self.env.countdown_zone_m)
        front_k = int(self.env.countdown_front_vehicles)

        for mov_idx in range(kernel.n_mov):
            if mov_idx in chosen_action or kernel.states[mov_idx] != "RED":
                continue
            if self._is_movement_showing_countdown(ts, mov_idx, coord_defer_cross):
                seen_ids: list[str] = []
                for lane_id in kernel.mov_in_lanes[mov_idx]:
                    lane_len = kernel.lane_lengths[lane_id]
                    vehs = list(sumo.lane.getLastStepVehicleIDs(lane_id))
                    cnt = 0
                    for vid in reversed(vehs):
                        dist_to_stop = lane_len - float(sumo.vehicle.getLanePosition(vid))
                        if dist_to_stop > zone_m:
                            break
                        if float(sumo.vehicle.getSpeed(vid)) < 1.5:
                            seen_ids.append(vid)
                            cnt += 1
                            if cnt >= front_k:
                                break
                if seen_ids:
                    self.env.record_dynamic_countdown_witnesses(ts.id, mov_idx, seen_ids)
            else:
                self.env.clear_dynamic_countdown_witnesses(ts.id, mov_idx)

    def get_dynamic_countdown_stats(self) -> dict[str, int]:
        """Return summary counters for dynamic closing countdown locks and boosted queues."""
        return {
            "dynamic_countdown_s": int(self.dynamic_countdown_s),
            "dyn_cd_locks_gap_or_force": int(self.dyn_cd_locks_gap_or_force),
            "dyn_cd_locks_limit": int(self.dyn_cd_locks_limit),
            "dyn_cd_extra_green_s": int(self.dyn_cd_extra_green_s),
            "dyn_cd_waiting_greens_with_cd": int(self.dyn_cd_waiting_greens_with_cd),
            "dyn_cd_waiting_greens_without_cd": int(self.dyn_cd_waiting_greens_without_cd),
            "countdown_boosted_greens": int(getattr(self.env, "countdown_boosted_greens", 0)),
            "countdown_boosted_vehicles_total": int(
                getattr(self.env, "countdown_boosted_vehicles_total", 0)
            ),
        }

    def _raw_call(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Check vehicle/sensor demand for movement mov_idx without recall fallback."""
        kernel = ts.kernel
        assert kernel is not None
        if not self.skip_empty:
            return True
        if self.sensor.enabled:
            return self.sensor.movement_has_call(self.env.sumo, kernel, mov_idx, kernel.call_zone_m)
        return kernel.movement_has_call(mov_idx)

    def _update_recall_state(self, ts: SafeTrafficSignal, tick_i: int) -> None:
        """Update per-movement clocks plus Option A (accounting) or Option B (detector-health) state."""
        kernel = ts.kernel
        assert kernel is not None
        ts_id = ts.id
        tsg = self.time_since_green[ts_id]
        if self._recall_tick_started:
            for m in range(kernel.n_mov):
                if kernel.states[m] == "GREEN":
                    tsg[m] = 0
                else:
                    tsg[m] += 1

        if self.recall_mode == "accounting":
            sumo = self.env.sumo
            prev_list = self._acct_prev_vehs[ts_id]
            prev_all: set[str] = set()
            for s in prev_list:
                prev_all.update(s)

            # Upstream/downstream entry/exit counters track approaching vehicles within
            # accounting_zone_m. When accounting_upstream_independent=True, entry/exit screenline
            # loops detect vehicles independent of stop-bar invisibility (still applying count noise).
            curr_by_m: list[set[str]] = []
            curr_all: set[str] = set()
            for m in range(kernel.n_mov):
                c_set: set[str] = set()
                for lane in kernel.mov_in_lanes[m]:
                    lane_len = kernel.lane_lengths[lane]
                    vids = (
                        sumo.lane.getLastStepVehicleIDs(lane)
                        if (self.accounting_upstream_independent or not self.sensor.enabled)
                        else self.sensor.lane_vehicle_ids(sumo, lane)
                    )
                    for vid in vids:
                        if (lane_len - float(sumo.vehicle.getLanePosition(vid))) <= self.accounting_zone_m:
                            c_set.add(vid)
                curr_by_m.append(c_set)
                curr_all.update(c_set)

            for m in range(kernel.n_mov):
                prev_m = prev_list[m]
                curr_m = curr_by_m[m]
                st_m = kernel.states[m]
                prev_st = self._prev_states_recall[ts_id][m]

                if not self._recall_tick_started:
                    # Seed initial warmup occupants without false entry noise.
                    self._acct_prev_vehs[ts_id][m] = set(curr_m)
                    self._prev_states_recall[ts_id][m] = st_m
                    continue

                # Only newly arriving vehicles from upstream of the zone (or lane-changing in) add +1;
                # any vehicle leaving to another movement on the same approach OR crossing exit -1.
                new_direct = len(curr_m - prev_all)
                moved_in = len((curr_m - prev_m) & prev_all)
                moved_out = len((prev_m - curr_m) & curr_all)
                crossed_out = len(prev_m - curr_all) if st_m in ("GREEN", "YELLOW") else 0
                if crossed_out > 0:
                    self._acct_last_exit_tick[ts_id][m] = tick_i

                raw_in = new_direct + moved_in
                raw_out = moved_out + crossed_out
                ent_cnt = float(self.sensor.scale_count(raw_in, as_int=True)) if raw_in else 0.0
                ext_cnt = float(self.sensor.scale_count(raw_out, as_int=True)) if raw_out else 0.0
                bal = max(0.0, self._acct_balance[ts_id][m] + ent_cnt - ext_cnt)

                if st_m == "GREEN":
                    self._acct_balance[ts_id][m] = bal
                    self._acct_due_since[ts_id][m] = None
                else:
                    self._acct_balance[ts_id][m] = bal
                    if bal >= 0.5:
                        if self._acct_due_since[ts_id][m] is None:
                            self._acct_due_since[ts_id][m] = tick_i
                    else:
                        self._acct_due_since[ts_id][m] = None

                self._acct_prev_vehs[ts_id][m] = set(curr_m)
                self._prev_states_recall[ts_id][m] = st_m

        elif self.recall_mode == "detector_health" and self._recall_tick_started:
            sumo = self.env.sumo
            j_lanes = self._j_in_lanes[ts_id]
            vis_by_lane = {l_id: self.sensor.lane_vehicle_ids(sumo, l_id) for l_id in j_lanes}
            for l_id in j_lanes:
                vids = vis_by_lane[l_id]
                if vids:
                    self._lane_silent_s[l_id] = 0
                    self._lane_suspect[l_id] = False
                    self._lane_nbr_vehs[l_id].clear()
                else:
                    self._lane_silent_s[l_id] += 1
                    nbr_set = self._lane_nbr_vehs[l_id]
                    for other_l in j_lanes:
                        if other_l != l_id:
                            nbr_set.update(vis_by_lane[other_l])
                    if (
                        self._lane_silent_s[l_id] >= self.health_silent_thresh_s
                        and len(nbr_set) >= self.health_nbr_min_vehs
                    ):
                        self._lane_suspect[l_id] = True

    def _is_layer1_recall_due(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Return True when movement mov_idx reaches its primary (Layer 1) recall condition."""
        if self.recall_mode == "none":
            return False
        kernel = ts.kernel
        assert kernel is not None
        if kernel.is_spillback_blocked(mov_idx):
            return False

        if self.recall_mode == "accounting":
            if self._raw_call(ts, mov_idx):
                return False
            since = self._acct_due_since[ts.id][mov_idx]
            if since is None:
                return False
            return (self._recall_step_tick - since) >= self.accounting_timeout_s

        if self.recall_mode == "detector_health":
            if float(self.time_since_green[ts.id][mov_idx]) < self.health_silent_thresh_s:
                return False
            return any(self._lane_suspect.get(l_id, False) for l_id in kernel.mov_in_lanes[mov_idx])

        # Default "blind" / "blind_probe" mode (120 / 180 / 240 s).
        if self.safety_recall_interval_s <= 0.0:
            return False
        return float(self.time_since_green[ts.id][mov_idx]) >= self.safety_recall_interval_s

    def _is_backstop_due(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Return True when an optional targeted Layer-2 probe backstop is due."""
        if self.backstop_interval_s <= 0.0 or not self.backstop_movements:
            return False
        kernel = ts.kernel
        assert kernel is not None
        if kernel.is_spillback_blocked(mov_idx):
            return False
        mov_name = self.spec.movement_names[mov_idx]
        if mov_name not in self.backstop_movements:
            return False
        if not kernel.mov_in_lanes[mov_idx]:
            return False
        if self._raw_call(ts, mov_idx):
            return False
        return float(self.time_since_green[ts.id][mov_idx]) > self.backstop_interval_s

    def _is_recall_due(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Return True when movement mov_idx reaches Layer 1 recall OR Layer 2 targeted backstop."""
        return self._is_layer1_recall_due(ts, mov_idx) or self._is_backstop_due(ts, mov_idx)

    def _barrier_has_recall_due(self, ts: SafeTrafficSignal, barrier_name: str) -> bool:
        return any(self._is_recall_due(ts, m) for m in self.spec.barrier_movements[barrier_name])

    def _has_call(self, ts: SafeTrafficSignal, mov_idx: int) -> bool:
        """Check whether a movement has demand or safety recall due and is not spillback-blocked."""
        kernel = ts.kernel
        assert kernel is not None
        raw_call = self._raw_call(ts, mov_idx)
        recall_due = self._is_recall_due(ts, mov_idx)
        if not raw_call and not recall_due:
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
        order_map = self.ring_order_by_ts.get(ts.id, self.spec.ring_movements)
        for r in (1, 2):
            if r_choice[r] is not None:
                continue
            ordered = sorted(
                order_map[(bar_name, r)],
                key=lambda m: (0 if self._is_recall_due(ts, m) else 1),
            )
            for cand in ordered:
                recall_due = self._is_recall_due(ts, cand)
                if check_served and cand in served and not recall_due:
                    continue
                if kernel.cooldown_s[cand] > 0:
                    continue
                if not self._has_call(ts, cand):
                    self.empty_skips += 1
                    continue
                if all(kernel.states[f] == "RED" for f in kernel.mov_foes[cand]):
                    no_raw = not self._raw_call(ts, cand)
                    l1_due = self._is_layer1_recall_due(ts, cand)
                    l2_due = self._is_backstop_due(ts, cand)
                    self._last_start_was_recall[ts.id][cand] = bool(no_raw and l1_due)
                    self._last_start_was_backstop[ts.id][cand] = bool(no_raw and l2_due and not l1_due)
                    r_choice[r] = cand
                    served.add(cand)
                    self._on_movement_start(ts, cand)
                    break

    def select_actions(self) -> dict[str, frozenset[int]]:
        """Update Ring 1 / Ring 2 decisions for each junction and return requested movements."""
        self.coord_ref_time += 1.0
        tick_i = self._recall_step_tick
        actions: dict[str, frozenset[int]] = {}
        for ts_id, ts in self.env.traffic_signals.items():
            kernel = ts.kernel
            assert kernel is not None

            self._update_recall_state(ts, tick_i)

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
                    self.countdown_end_at[ts_id][curr] = None
                    self.locked_terminating[ts_id][curr] = False
                elif retire[curr]:
                    r_choice[r] = None

            bar = self.barrier[ts_id]
            clearance_s = float(kernel.yellow_time + kernel.all_red_time)
            _coord_yield, coord_defer_cross = self._coord_wants_main_now(ts, clearance_s)
            if bar == "IDLE":
                main_due = self._barrier_has_recall_due(ts, "MAIN")
                cross_due = self._barrier_has_recall_due(ts, "CROSS")
                if cross_due and not main_due and self._barrier_has_call(ts, "CROSS"):
                    bar = "CROSS"
                    self.barrier[ts_id] = bar
                    self.served_in_visit[ts_id].clear()
                elif self._barrier_has_call(ts, "MAIN"):
                    bar = "MAIN"
                    self.barrier[ts_id] = bar
                    self.served_in_visit[ts_id].clear()
                elif self._barrier_has_call(ts, "CROSS"):
                    if coord_defer_cross:
                        self.coord_cross_defers += 1
                    else:
                        bar = "CROSS"
                        self.barrier[ts_id] = bar
                        self.served_in_visit[ts_id].clear()

            if bar in ("MAIN", "CROSS"):
                other_bar = "CROSS" if bar == "MAIN" else "MAIN"
                if not (bar == "CROSS" and coord_defer_cross):
                    self._assign_free_rings(ts, bar, check_served=True)

                # When both rings are idle and no unserved waiting calls remain in this barrier, cross or rest.
                cross_blocked_by_coord = bar == "CROSS" and coord_defer_cross
                if (
                    r_choice[1] is None
                    and r_choice[2] is None
                    and (cross_blocked_by_coord or not self._barrier_has_call(ts, bar, unserved_only=True))
                    and self._barrier_clear(ts, bar)
                ):
                    if self._barrier_has_call(ts, other_bar) and not (
                        other_bar == "CROSS" and coord_defer_cross
                    ):
                        self.barrier[ts_id] = other_bar
                        self.served_in_visit[ts_id].clear()
                    elif self._barrier_has_call(ts, bar) and not cross_blocked_by_coord:
                        self.served_in_visit[ts_id].clear()
                    else:
                        if other_bar == "CROSS" and coord_defer_cross and self._barrier_has_call(ts, "CROSS"):
                            self.coord_cross_defers += 1
                        self.barrier[ts_id] = "IDLE"
                        self.served_in_visit[ts_id].clear()

                    new_bar = self.barrier[ts_id]
                    if new_bar in ("MAIN", "CROSS"):
                        self._assign_free_rings(ts, new_bar, check_served=False)

            req = frozenset(m for m in (r_choice[1], r_choice[2]) if m is not None)
            self._update_dynamic_countdown_witnesses(ts, coord_defer_cross, req)
            actions[ts_id] = req

        self._recall_tick_started = True
        self._recall_step_tick += 1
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
    dynamic_countdown_s: int = 0,
    dynamic_countdown_effect: Optional[bool] = None,
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
    safety_recall_override: Optional[float] = None,
    recall_mode_override: Optional[str] = None,
    backstop_interval_s: float = 0.0,
    backstop_movements: Optional[set[str]] = None,
) -> dict:
    """Run one Actuated Dual-Ring episode at 1s loop resolution and return telemetry."""
    if countdown_enabled and dynamic_countdown_s <= 0:
        raise ValueError("Actuated Dual-Ring varies green end times dynamically and cannot show a reliable countdown timer.")
    cfg = load_config(config_path)
    act_cfg = cfg["baselines"]["actuated_dual_ring"]
    step_s = int(act_cfg.get("step_seconds", 1))
    use_dyn_effect = bool(
        dynamic_countdown_s > 0
        and (countdown_enabled if dynamic_countdown_effect is None else dynamic_countdown_effect)
    )
    env_kwargs: dict = {
        "delta_time": step_s,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": bool(act_cfg.get("skip_empty_movements", True)),
        "track_spillback_exposure": bool(track_spillback_exposure),
        "countdown_enabled": use_dyn_effect,
        "dynamic_countdown_only": True,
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
            dynamic_countdown_s=dynamic_countdown_s,
            sensor_noise_cfg=sensor_noise_cfg,
            safety_recall_override=safety_recall_override,
            recall_mode_override=recall_mode_override,
            backstop_interval_s=backstop_interval_s,
            backstop_movements=backstop_movements,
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
            "recall_triggers": int(controller.recall_triggers),
            "recall_force_offs": int(controller.recall_force_offs),
            "backstop_triggers": int(controller.backstop_triggers),
            "backstop_triggers_by_j_mov": {
                f"{j}:{m}": int(v) for (j, m), v in controller.backstop_triggers_by_j_mov.items()
            },
            **controller.get_dynamic_countdown_stats(),
            **env.get_spillback_stats(),
        }
    finally:
        env.close()
