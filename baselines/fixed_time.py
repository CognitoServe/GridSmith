"""Webster dual-ring Fixed-Time baseline controller with hard safety and 80% spillback."""

import math
from typing import Optional

from envs.safe_env import DualRingSpec, NullObservationFunction, SafeSumoEnvironment, load_config, load_dual_ring_spec


FIXED_PAIR_INDICES = (0, 1, 4, 5)  # Legacy 4-pair mapping: P1_EW_SL, P2_EW_R, P5_NS_SL, P6_NS_R


def compute_corridor_movement_demands(cfg: dict, scenario: str) -> dict[str, float]:
    """Compute steady-state peak hourly arrival rates (veh/h) per movement across J1..J3."""
    demand_cfg = cfg["demand"]
    sc_cfg = demand_cfg["scenarios"][scenario]
    turns = demand_cfg["turn_probs"]
    p_s = float(turns["straight"])
    p_l = float(turns["left"])
    p_r = float(turns["right"])
    n_j = len(cfg["network"]["junction_ids"])

    q_ew_in = float(sc_cfg["ew_entry_vehs_per_hour"])
    q_we_in = float(sc_cfg["we_entry_vehs_per_hour"])
    q_cross = float(sc_cfg["cross_arm_vehs_per_hour"])

    eb_flows: list[tuple[float, float]] = []
    eb = q_ew_in
    for _ in range(n_j):
        eb_flows.append((eb * (p_s + p_l), eb * p_r))
        eb = eb * p_s + q_cross * (p_l + p_r)

    wb_flows: list[tuple[float, float]] = []
    wb = q_we_in
    for _ in range(n_j):
        wb_flows.append((wb * (p_s + p_l), wb * p_r))
        wb = wb * p_s + q_cross * (p_l + p_r)

    return {
        "EB_SL": max(x[0] for x in eb_flows),
        "EB_R": max(x[1] for x in eb_flows),
        "WB_SL": max(x[0] for x in wb_flows),
        "WB_R": max(x[1] for x in wb_flows),
        "NB_SL": q_cross * (p_s + p_l),
        "SB_SL": q_cross * (p_s + p_l),
        "NB_R": q_cross * p_r,
        "SB_R": q_cross * p_r,
    }


def _distribute_ring_budget(
    m1: str,
    m2: str,
    base_greens: dict[str, int],
    flow_ratios: dict[str, float],
    ring_budget: int,
    clearance: int,
    max_g: int,
) -> tuple[int, int]:
    """Allocate spare barrier slack inside one ring proportionally to movement flow ratios."""
    g1, g2 = base_greens[m1], base_greens[m2]
    spare = (ring_budget - clearance) - (g1 + g2)
    if spare <= 0:
        return g1, g2
    w1, w2 = max(1e-4, flow_ratios[m1]), max(1e-4, flow_ratios[m2])
    add1 = min(max_g - g1, round(spare * w1 / (w1 + w2)))
    add2 = min(max_g - g2, spare - add1)
    rem = spare - add1 - add2
    if rem > 0 and g1 + add1 < max_g:
        extra = min(max_g - (g1 + add1), rem)
        add1 += extra
        rem -= extra
    if rem > 0 and g2 + add2 < max_g:
        add2 += min(max_g - (g2 + add2), rem)
    return g1 + add1, g2 + add2


def compute_webster_dual_ring_plan(
    cfg: dict,
    scenario: str = "morning",
    max_green_override: Optional[int] = None,
    min_green_override: Optional[int] = None,
    startup_delay_s: float = 0.0,
) -> dict:
    """Compute scenario-specific Webster dual-ring green splits keeping all movements < 90% v/c."""
    timings = cfg["signal_timings"]
    ft_cfg = cfg["baselines"]["fixed_time"]
    clr = int(timings["yellow_time"]) + int(timings["all_red_time"])
    min_g = int(min_green_override if min_green_override is not None else timings["min_green"])
    max_g = int(max_green_override if max_green_override is not None else timings["max_green"])
    sat_2l = float(ft_cfg.get("sat_flow_straight_2l", 3400.0))
    sat_1l = float(ft_cfg.get("sat_flow_single_1l", 1650.0))
    startup_margin = float(ft_cfg.get("webster_startup_lost_s", 2.0))
    target_vc = float(ft_cfg.get("target_max_vc", 0.78))
    min_c = int(ft_cfg.get("min_cycle_s", 56))
    max_c = int(ft_cfg.get("max_cycle_s", 140))

    spec = load_dual_ring_spec(cfg)
    q_mov = compute_corridor_movement_demands(cfg, scenario)
    sat_flows = {
        m: (sat_2l if m in ("EB_SL", "WB_SL") else sat_1l)
        for m in spec.movement_names
    }
    y = {m: q_mov[m] / sat_flows[m] for m in spec.movement_names}

    y_main = max(y["EB_SL"] + y["WB_R"], y["WB_SL"] + y["EB_R"])
    y_cross = max(y["NB_SL"] + y["SB_R"], y["SB_SL"] + y["NB_R"])
    y_total = y_main + y_cross
    eff_lost_cycle = 4.0 * (clr + startup_margin)
    c_guess = max(min_c, min(max_c, round((1.5 * eff_lost_cycle + 5.0) / max(0.15, 1.0 - y_total))))

    c_curr = c_guess
    for _ in range(4):
        g_req = {
            m: max(min_g, min(max_g, math.ceil(startup_margin + (y[m] * c_curr) / target_vc)))
            for m in spec.movement_names
        }
        main_dur = max(g_req["EB_SL"] + clr + g_req["WB_R"], g_req["WB_SL"] + clr + g_req["EB_R"])
        cross_dur = max(g_req["NB_SL"] + clr + g_req["SB_R"], g_req["SB_SL"] + clr + g_req["NB_R"])
        c_next = main_dur + clr + cross_dur + clr
        if c_next == c_curr:
            break
        c_curr = c_next

    g_eb_sl, g_wb_r = _distribute_ring_budget("EB_SL", "WB_R", g_req, y, main_dur, clr, max_g)
    g_wb_sl, g_eb_r = _distribute_ring_budget("WB_SL", "EB_R", g_req, y, main_dur, clr, max_g)
    g_nb_sl, g_sb_r = _distribute_ring_budget("NB_SL", "SB_R", g_req, y, cross_dur, clr, max_g)
    g_sb_sl, g_nb_r = _distribute_ring_budget("SB_SL", "NB_R", g_req, y, cross_dur, clr, max_g)
    mov_greens = {
        "EB_SL": g_eb_sl,
        "WB_SL": g_wb_sl,
        "EB_R": g_eb_r,
        "WB_R": g_wb_r,
        "NB_SL": g_nb_sl,
        "SB_SL": g_sb_sl,
        "NB_R": g_nb_r,
        "SB_R": g_sb_r,
    }
    vc_ratios = {
        m: round(y[m] / (max(1.0, float(mov_greens[m]) - float(startup_delay_s)) / c_curr), 4)
        for m in spec.movement_names
    }
    return {
        "scenario": scenario,
        "cycle_length_s": int(c_curr),
        "main_duration_s": int(main_dur),
        "cross_duration_s": int(cross_dur),
        "movement_greens": mov_greens,
        "demands_veh_h": q_mov,
        "saturation_flows": sat_flows,
        "flow_ratios": y,
        "vc_ratios": vc_ratios,
        "max_vc": max(vc_ratios.values()),
    }


def resolve_scenario_plan(
    cfg: dict,
    scenario: str = "morning",
    max_green_override: Optional[int] = None,
    min_green_override: Optional[int] = None,
    green_durations_override: Optional[list[int]] = None,
) -> dict:
    """Resolve either an explicit 4-pair list override or the Webster dual-ring scenario plan."""
    timings = cfg["signal_timings"]
    clr = int(timings["yellow_time"]) + int(timings["all_red_time"])
    if green_durations_override is not None:
        durs = [int(d) for d in green_durations_override]
        return {
            "mode": "legacy_4pair",
            "cycle_length_s": int(sum(durs) + len(durs) * clr),
            "green_durations": durs,
            "movement_greens": None,
        }
    plan = compute_webster_dual_ring_plan(
        cfg,
        scenario=scenario or "morning",
        max_green_override=max_green_override,
        min_green_override=min_green_override,
    )
    plan["mode"] = "webster_dual_ring"
    return plan


def resolve_fixed_green_durations(
    cfg: dict,
    max_green_override: Optional[int] = None,
    min_green_override: Optional[int] = None,
) -> list[int]:
    """Legacy 4-phase duration helper kept for explicit 4-phase list overrides."""
    durations = [int(d) for d in cfg["baselines"]["fixed_time"]["green_durations"]]
    if max_green_override is not None:
        min_g = int(min_green_override if min_green_override is not None else cfg["signal_timings"]["min_green"])
        durations = [int(max_green_override), min_g, min_g, min_g]
    elif min_green_override is not None:
        min_g = int(min_green_override)
        durations = [max(d, min_g) for d in durations]
    return durations


def _paint_interval(
    mov_states: list[list[str]],
    mov_elapsed: list[list[int]],
    mov_idx: int,
    start_t: int,
    green_s: int,
    yellow_s: int,
    all_red_s: int,
) -> None:
    """Stamp one movement's exact GREEN -> YELLOW -> CLEARING interval onto circular trace tables."""
    for s in range(green_s):
        t = start_t + s
        mov_states[t][mov_idx] = "GREEN"
        mov_elapsed[t][mov_idx] = s
    for s in range(yellow_s):
        t = start_t + green_s + s
        mov_states[t][mov_idx] = "YELLOW"
        mov_elapsed[t][mov_idx] = s
    for s in range(all_red_s):
        t = start_t + green_s + yellow_s + s
        mov_states[t][mov_idx] = "CLEARING"
        mov_elapsed[t][mov_idx] = s


def build_dual_ring_timeline(
    spec: DualRingSpec,
    movement_greens: dict[str, int],
    yellow_s: int,
    all_red_s: int,
) -> tuple[list[tuple[frozenset[int], list[str], list[int]]], int]:
    """Build 1s circular timeline for asymmetric dual-ring barrier operation."""
    clr = int(yellow_s) + int(all_red_s)
    m_idx = spec.movement_index
    g = {name: int(val) for name, val in movement_greens.items()}

    main_dur = max(g["EB_SL"] + clr + g["WB_R"], g["WB_SL"] + clr + g["EB_R"])
    cross_dur = max(g["NB_SL"] + clr + g["SB_R"], g["SB_SL"] + clr + g["NB_R"])
    cycle_s = main_dur + clr + cross_dur + clr
    n_mov = len(spec.movement_names)

    mov_states = [["RED"] * n_mov for _ in range(cycle_s)]
    mov_elapsed = [[0] * n_mov for _ in range(cycle_s)]

    _paint_interval(mov_states, mov_elapsed, m_idx["EB_SL"], 0, g["EB_SL"], yellow_s, all_red_s)
    _paint_interval(mov_states, mov_elapsed, m_idx["WB_R"], g["EB_SL"] + clr, g["WB_R"], yellow_s, all_red_s)
    _paint_interval(mov_states, mov_elapsed, m_idx["WB_SL"], 0, g["WB_SL"], yellow_s, all_red_s)
    _paint_interval(mov_states, mov_elapsed, m_idx["EB_R"], g["WB_SL"] + clr, g["EB_R"], yellow_s, all_red_s)

    cross_start = main_dur + clr
    _paint_interval(mov_states, mov_elapsed, m_idx["NB_SL"], cross_start, g["NB_SL"], yellow_s, all_red_s)
    _paint_interval(
        mov_states, mov_elapsed, m_idx["SB_R"], cross_start + g["NB_SL"] + clr, g["SB_R"], yellow_s, all_red_s
    )
    _paint_interval(mov_states, mov_elapsed, m_idx["SB_SL"], cross_start, g["SB_SL"], yellow_s, all_red_s)
    _paint_interval(
        mov_states, mov_elapsed, m_idx["NB_R"], cross_start + g["SB_SL"] + clr, g["NB_R"], yellow_s, all_red_s
    )

    slots: list[tuple[frozenset[int], list[str], list[int]]] = []
    for t in range(cycle_s):
        req = frozenset(m for m in range(n_mov) if mov_states[t][m] == "GREEN")
        slots.append((req, mov_states[t], mov_elapsed[t]))
    return slots, cycle_s


def build_static_timeline(
    spec: DualRingSpec,
    green_durations: list[int],
    yellow_s: int,
    all_red_s: int,
) -> tuple[list[tuple[frozenset[int], list[str], list[int]]], int]:
    """Build 1s circular timeline for an explicit 4-pair [P1, P2, P5, P6] schedule."""
    clr = int(yellow_s) + int(all_red_s)
    cycle_s = sum(int(d) for d in green_durations) + len(green_durations) * clr
    if cycle_s <= 0:
        raise ValueError("Static schedule cannot be empty")
    n_mov = len(spec.movement_names)
    mov_states = [["RED"] * n_mov for _ in range(cycle_s)]
    mov_elapsed = [[0] * n_mov for _ in range(cycle_s)]

    cursor = 0
    for pair_idx, g_dur in zip(FIXED_PAIR_INDICES, green_durations):
        for m in spec.pair_movements[pair_idx]:
            _paint_interval(mov_states, mov_elapsed, m, cursor, int(g_dur), int(yellow_s), int(all_red_s))
        cursor += int(g_dur) + clr

    slots = [
        (frozenset(m for m in range(n_mov) if mov_states[t][m] == "GREEN"), mov_states[t], mov_elapsed[t])
        for t in range(cycle_s)
    ]
    return slots, cycle_s


def init_static_schedule_offsets(
    env: SafeSumoEnvironment,
    timeline: list[tuple[frozenset[int], list[str], list[int]]],
    lags: dict[str, int],
) -> None:
    """Initialize each junction's DualRingMovementKernel state to match its exact t=0 cycle offset."""
    cycle_s = len(timeline)
    for ts_id, ts in env.traffic_signals.items():
        kernel = ts.kernel
        assert kernel is not None
        lag = int(lags.get(ts_id, 0))
        tau = (-lag) % cycle_s
        req_movs, st_vec, el_vec = timeline[tau]

        kernel.reset_state(None)
        kernel.states = list(st_vec)
        kernel.elapsed = list(el_vec)
        ts._manual_mode = True
        ts._manual_requested = req_movs

        state_str = kernel.render_state()
        ts._refresh_summary_state(state_str)
        env.sumo.trafficlight.setRedYellowGreenState(ts_id, state_str)


class StaticScheduleController:
    """1s Fixed-Time / Coordinated FT dual-ring controller using the hard safety kernel."""

    def __init__(
        self,
        env: SafeSumoEnvironment,
        green_durations: Optional[list[int]] = None,
        movement_greens: Optional[dict[str, int]] = None,
        lags: Optional[dict[str, int]] = None,
    ) -> None:
        self.env = env
        self.lags = lags or {ts_id: 0 for ts_id in env.ts_ids}
        if movement_greens is not None:
            self.timeline, self.cycle_s = build_dual_ring_timeline(
                env.dual_ring_spec,
                movement_greens,
                yellow_s=env.yellow_time,
                all_red_s=env.all_red_time,
            )
        elif green_durations is not None:
            self.timeline, self.cycle_s = build_static_timeline(
                env.dual_ring_spec,
                green_durations,
                yellow_s=env.yellow_time,
                all_red_s=env.all_red_time,
            )
        else:
            raise ValueError("Provide either movement_greens or green_durations")
        init_static_schedule_offsets(env, self.timeline, self.lags)

    def select_actions(self) -> dict[str, frozenset[int]]:
        """Return desired movement sets for each junction at the current simulation second."""
        t_now = int(round(self.env.sim_step))
        actions: dict[str, frozenset[int]] = {}
        for ts_id in self.env.ts_ids:
            tau = (t_now - int(self.lags.get(ts_id, 0))) % self.cycle_s
            actions[ts_id] = self.timeline[tau][0]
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
    scenario: str = "morning",
    countdown_enabled: bool = False,
) -> dict:
    """Run one 1s-resolution static Fixed-Time (or Coordinated FT) episode through SafeSumoEnvironment."""
    cfg = load_config(config_path)
    plan = resolve_scenario_plan(
        cfg,
        scenario=scenario or "morning",
        max_green_override=max_green_override,
        min_green_override=min_green_override,
        green_durations_override=green_durations_override,
    )
    env_kwargs: dict = {
        "delta_time": 1,
        "observation_class": NullObservationFunction,
        "reward_fn": lambda _ts: 0.0,
        "skip_empty_movements": False,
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
        controller = StaticScheduleController(
            env,
            green_durations=plan.get("green_durations"),
            movement_greens=plan.get("movement_greens"),
            lags=lags,
        )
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
    countdown_enabled: bool = False,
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
        scenario=scenario or "morning",
        countdown_enabled=countdown_enabled,
    )
