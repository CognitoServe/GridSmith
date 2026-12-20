"""Run Fixed-Time, Coordinated Fixed-Time, and Max-Pressure baselines for 30s and 60s max green."""

import argparse
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import actuated_dual_ring, committed_green, coordinated_actuated, coordinated_fixed_time, fixed_time, max_pressure, scats
from envs.safe_env import (
    check_dual_ring_trace_safety,
    find_state_conflicts,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)


CONTROLLER_MODULES = {
    "fixed_time": fixed_time,
    "coordinated_fixed_time": coordinated_fixed_time,
    "max_pressure": max_pressure,
    "actuated_dual_ring": actuated_dual_ring,
    "committed_green": committed_green,
    "scats": scats,
    "coordinated_actuated": coordinated_actuated,
}
CONTROLLERS = ["fixed_time", "coordinated_fixed_time", "max_pressure", "actuated_dual_ring"]
ALL_CONTROLLERS = CONTROLLERS + ["committed_green", "scats", "coordinated_actuated"]
PREDICTABLE_COUNTDOWN_CONTROLLERS = ("fixed_time", "coordinated_fixed_time", "scats", "committed_green")
SCENARIOS = ["morning", "evening", "offpeak"]
PHASE_SHORT = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")


def count_demand_in_window(route_file: Path, warmup_s: int, total_s: int) -> float:
    """Count scheduled vehicle departures in [warmup_s, total_s) normalized to vehicles/hour."""
    root = ET.parse(route_file).getroot()
    n_vehs = sum(1 for v in root.findall("vehicle") if warmup_s <= float(v.attrib["depart"]) < total_s)
    measure_hours = max(1e-6, (total_s - warmup_s) / 3600.0)
    return float(n_vehs) / measure_hours


def read_route_startup_delay(route_file: Path) -> float:
    """Read car vType startupDelay from a route XML file (SUMO default 0.0 if omitted)."""
    root = ET.parse(route_file).getroot()
    vt = root.find('./vType[@id="car"]') or root.find("vType")
    if vt is None:
        return 0.0
    return float(vt.attrib.get("startupDelay", 0.0))


def compute_entry_backlog_trend(pending_series: list[int]) -> dict[str, float | bool]:
    """Summarize entry backlog at start/end of the hour and whether it is persistently growing."""
    if not pending_series:
        return {
            "start": 0,
            "end": 0,
            "delta": 0,
            "start_5m": 0.0,
            "end_5m": 0.0,
            "slope_per_h": 0.0,
            "growing": False,
        }
    n = len(pending_series)
    start_val = int(pending_series[0])
    end_val = int(pending_series[-1])
    win = min(300, n)
    start_5m = sum(pending_series[:win]) / win
    end_5m = sum(pending_series[-win:]) / win
    mean_t = (n - 1) / 2.0 / 3600.0
    mean_y = sum(pending_series) / n
    num = 0.0
    den = 0.0
    for idx, val in enumerate(pending_series):
        dt = (idx / 3600.0) - mean_t
        num += dt * (val - mean_y)
        den += dt * dt
    slope_per_h = (num / den) if den > 1e-12 else 0.0
    growing = bool(
        (end_5m - start_5m >= 5.0 and end_val > 5 and slope_per_h > 5.0)
        or (end_val - start_val >= 10 and slope_per_h > 5.0)
    )
    return {
        "start": start_val,
        "end": end_val,
        "delta": end_val - start_val,
        "start_5m": round(start_5m, 2),
        "end_5m": round(end_5m, 2),
        "slope_per_h": round(slope_per_h, 2),
        "growing": growing,
    }


def load_phase_state_map(tll_file: Path, junction_ids: list[str]) -> dict[str, dict[str, str]]:
    """Map each junction's green signal state string from synthetic_3j.tll.xml to P1..P4."""
    root = ET.parse(tll_file).getroot()
    state_map: dict[str, dict[str, str]] = {}
    for j_id in junction_ids:
        tl_elem = root.find(f'./tlLogic[@id="{j_id}"]')
        if tl_elem is None:
            raise ValueError(f"Missing tlLogic for {j_id} in {tll_file}")
        green_states = [
            p.attrib["state"]
            for p in tl_elem.findall("phase")
            if "y" not in p.attrib["state"] and ("G" in p.attrib["state"] or "g" in p.attrib["state"])
        ]
        if len(green_states) != len(PHASE_SHORT):
            raise ValueError(f"Expected {len(PHASE_SHORT)} green phases for {j_id}, got {len(green_states)}")
        state_map[j_id] = {state: name for state, name in zip(green_states, PHASE_SHORT)}
    return state_map


def _extract_runs(states: list[str]) -> list[tuple[str, str, int, int]]:
    """Compress per-second state trace into (kind, state, start_step_1based, duration) runs."""
    runs: list[tuple[str, str, int, int]] = []
    for step_idx, state in enumerate(states, start=1):
        kind = classify_state(state)
        if runs and runs[-1][1] == state:
            k, s, start, dur = runs[-1]
            runs[-1] = (k, s, start, dur + 1)
        else:
            runs.append((kind, state, step_idx, 1))
    return runs


def summarize_trace_lost_time(
    trace: dict[str, list[str]], warmup_s: int
) -> tuple[int, int, int]:
    """Return measured-window (yellow_s, all_red_s, total_lost_s) summed across junctions."""
    yellow_s = 0
    all_red_s = 0
    for states in trace.values():
        for state in states[warmup_s:]:
            kind = classify_state(state)
            if kind == "YELLOW":
                yellow_s += 1
            elif kind == "ALL_RED":
                all_red_s += 1
    return yellow_s, all_red_s, yellow_s + all_red_s


def aggregate_junction_summary(j_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed junction telemetry across seeds per controller/scenario/junction/phase."""
    agg_kwargs = dict(
        picks_mean=("picks", "mean"),
        picks_std=("picks", "std"),
        pick_pct_mean=("pick_pct", "mean"),
        avg_green_s_mean=("avg_green_s", "mean"),
        avg_green_s_std=("avg_green_s", "std"),
        green_time_pct_mean=("green_time_pct", "mean"),
        junction_overall_avg_green_s_mean=("junction_overall_avg_green_s", "mean"),
        junction_yellow_s_mean=("junction_yellow_s", "mean"),
        junction_all_red_s_mean=("junction_all_red_s", "mean"),
        junction_lost_time_s_mean=("junction_lost_time_s", "mean"),
        junction_max_wait_s_mean=("junction_max_wait_s", "mean"),
        junction_max_wait_s_worst=("junction_max_wait_s", "max"),
    )
    if "cars_served_per_green" in j_df.columns:
        agg_kwargs["cars_served_per_green_mean"] = ("cars_served_per_green", "mean")
        agg_kwargs["cars_served_per_green_std"] = ("cars_served_per_green", "std")
    if "cars_served_green_total" in j_df.columns:
        agg_kwargs["cars_served_green_total_mean"] = ("cars_served_green_total", "mean")
    return j_df.groupby(["controller", "scenario", "junction_id", "phase"], as_index=False).agg(**agg_kwargs)


def aggregate_movement_summary(m_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-movement dual-ring telemetry across seeds per controller/scenario/junction/movement."""
    return m_df.groupby(
        ["controller", "scenario", "junction_id", "barrier", "ring", "movement"],
        as_index=False,
    ).agg(
        picks_mean=("picks", "mean"),
        picks_std=("picks", "std"),
        avg_green_s_mean=("avg_green_s", "mean"),
        avg_green_s_std=("avg_green_s", "std"),
        green_time_s_mean=("green_time_s", "mean"),
        green_time_pct_mean=("green_time_pct", "mean"),
        cars_served_total_mean=("cars_served_green_total", "mean"),
        cars_served_per_green_mean=("cars_served_per_green", "mean"),
        junction_cycle_length_s_mean=("junction_cycle_length_s", "mean"),
        junction_barrier_cycles_mean=("junction_barrier_cycles", "mean"),
        junction_split_green_pct_mean=("junction_split_green_pct", "mean"),
    )


def summarize_movement_metrics(
    trace: dict[str, list[str]],
    j_ids: list[str],
    warmup_s: int,
    scenario: str,
    seed: int,
    controller_name: str,
    served_by_j_mov: dict[str, list[int]],
    spec=None,
) -> list[dict]:
    """Compute per-junction, per-movement green picks, durations, splits, and barrier cycle lengths."""
    spec = spec or load_dual_ring_spec()
    rows: list[dict] = []
    n_mov = len(spec.movement_names)
    measure_s = max(1, len(trace[j_ids[0]]) - warmup_s)

    for j_id in j_ids:
        states = trace[j_id]
        mov_runs: list[list[tuple[str, int, int]]] = [[] for _ in range(n_mov)]
        split_secs = 0
        total_active_secs = 0
        barrier_seq: list[str] = []

        for t_idx, st in enumerate(states, start=1):
            active_m = [
                m for m, links in enumerate(spec.link_groups)
                if st[links[0]] in ("G", "g")
            ]
            if t_idx > warmup_s and active_m:
                total_active_secs += 1
                if len(active_m) == 1:
                    split_secs += 1
            if t_idx > warmup_s:
                if active_m:
                    barrier_seq.append(spec.barriers[active_m[0]])
                elif not barrier_seq or barrier_seq[-1] != "ALL_RED":
                    barrier_seq.append("ALL_RED")

            for m_idx, links in enumerate(spec.link_groups):
                ch = "G" if st[links[0]] in ("G", "g") else ("y" if st[links[0]] == "y" else "r")
                runs = mov_runs[m_idx]
                if runs and runs[-1][0] == ch:
                    c, s, d = runs[-1]
                    runs[-1] = (c, s, d + 1)
                else:
                    runs.append((ch, t_idx, 1))

        # Count barrier cycles: entering MAIN green after having visited CROSS.
        seen_cross = False
        barrier_cycles = 0
        prev_bar = None
        for b in barrier_seq:
            if b == "ALL_RED":
                continue
            if b == "CROSS":
                seen_cross = True
            elif b == "MAIN" and prev_bar != "MAIN" and seen_cross:
                barrier_cycles += 1
                seen_cross = False
            prev_bar = b
        j_cycle_s = round(measure_s / barrier_cycles, 2) if barrier_cycles > 0 else float("nan")
        split_pct = round(100.0 * split_secs / total_active_secs, 2) if total_active_secs > 0 else 0.0

        total_mov_green_secs = sum(
            max(0, min(s + d - 1, len(states)) - max(s, warmup_s + 1) + 1)
            for runs in mov_runs
            for c, s, d in runs
            if c == "G"
        )
        for m_idx, m_name in enumerate(spec.movement_names):
            picks = 0
            completed_durs: list[int] = []
            green_s = 0
            runs = mov_runs[m_idx]
            for r_i, (ch, start_step, dur) in enumerate(runs):
                if ch != "G":
                    continue
                end_step = start_step + dur - 1
                overlap = max(0, min(end_step, len(states)) - max(start_step, warmup_s + 1) + 1)
                green_s += overlap
                if start_step > warmup_s:
                    picks += 1
                    if r_i < len(runs) - 1:
                        completed_durs.append(dur)

            avg_g = round(sum(completed_durs) / len(completed_durs), 2) if completed_durs else float("nan")
            served_m = int(served_by_j_mov[j_id][m_idx])
            served_per_g = (
                round((served_m / green_s) * avg_g, 2)
                if (green_s > 0 and avg_g == avg_g)
                else float("nan")
            )
            rows.append(
                {
                    "controller": controller_name,
                    "scenario": scenario,
                    "seed": seed,
                    "junction_id": j_id,
                    "barrier": spec.barriers[m_idx],
                    "ring": spec.rings[m_idx],
                    "movement": m_name,
                    "picks": picks,
                    "avg_green_s": avg_g,
                    "green_time_s": green_s,
                    "green_time_pct": round(100.0 * green_s / total_mov_green_secs, 2)
                    if total_mov_green_secs
                    else 0.0,
                    "cars_served_green_total": served_m,
                    "cars_served_per_green": served_per_g,
                    "junction_cycle_length_s": j_cycle_s,
                    "junction_barrier_cycles": barrier_cycles,
                    "junction_split_green_pct": split_pct,
                }
            )
    return rows


def summarize_junction_metrics(
    trace: dict[str, list[str]],
    veh_j_wait: dict[str, dict[str, int]],
    phase_map: dict[str, dict[str, str]],
    j_ids: list[str],
    warmup_s: int,
    scenario: str,
    seed: int,
    controller_name: str = "stage_a_ppo",
    served_counts: dict[str, dict[str, int]] | None = None,
) -> list[dict]:
    """Compute per-junction P1-P4 pick counts, avg green durations, lost time, and max wait."""
    rows: list[dict] = []
    for j_id in j_ids:
        states = trace[j_id]
        runs = _extract_runs(states)
        picks = {p: 0 for p in PHASE_SHORT}
        durs: dict[str, list[int]] = {p: [] for p in PHASE_SHORT}
        green_secs = {p: 0 for p in PHASE_SHORT}
        all_completed_durs: list[int] = []
        j_yellow_s = sum(1 for st in states[warmup_s:] if classify_state(st) == "YELLOW")
        j_all_red_s = sum(1 for st in states[warmup_s:] if classify_state(st) == "ALL_RED")

        for idx, (kind, state, start_step, dur) in enumerate(runs):
            if kind != "GREEN":
                continue
            phase_name = phase_map[j_id].get(state)
            if phase_name is None:
                continue

            end_step = start_step + dur - 1
            overlap = max(0, min(end_step, len(states)) - max(start_step, warmup_s + 1) + 1)
            green_secs[phase_name] += overlap

            if start_step > warmup_s:
                picks[phase_name] += 1
                if idx < len(runs) - 1:
                    durs[phase_name].append(dur)
                    all_completed_durs.append(dur)

        total_picks = sum(picks.values())
        total_green_secs = sum(green_secs.values())
        overall_avg_green = (sum(all_completed_durs) / len(all_completed_durs)) if all_completed_durs else 0.0
        j_max_wait = float(max(veh_j_wait[j_id].values(), default=0))

        for phase_name in PHASE_SHORT:
            p_durs = durs[phase_name]
            avg_g_p = round(sum(p_durs) / len(p_durs), 2) if p_durs else float("nan")
            served_p = int(served_counts[j_id].get(phase_name, 0)) if served_counts else 0
            g_sec_p = green_secs[phase_name]
            served_per_g_p = (
                round((served_p / g_sec_p) * avg_g_p, 2)
                if (served_counts is not None and g_sec_p > 0 and avg_g_p == avg_g_p)
                else float("nan")
            )
            rows.append(
                {
                    "controller": controller_name,
                    "scenario": scenario,
                    "seed": seed,
                    "junction_id": j_id,
                    "phase": phase_name,
                    "picks": picks[phase_name],
                    "pick_pct": round(100.0 * picks[phase_name] / total_picks, 2) if total_picks else 0.0,
                    "avg_green_s": avg_g_p,
                    "completed_greens": len(p_durs),
                    "green_time_s": g_sec_p,
                    "green_time_pct": round(100.0 * g_sec_p / total_green_secs, 2)
                    if total_green_secs
                    else 0.0,
                    "cars_served_green_total": served_p,
                    "cars_served_per_green": served_per_g_p,
                    "junction_overall_avg_green_s": round(overall_avg_green, 2),
                    "junction_total_switches": total_picks,
                    "junction_yellow_s": j_yellow_s,
                    "junction_all_red_s": j_all_red_s,
                    "junction_lost_time_s": j_yellow_s + j_all_red_s,
                    "junction_max_wait_s": round(j_max_wait, 2),
                }
            )
    return rows


def classify_state(state: str) -> str:
    """Classify a SUMO signal state into GREEN, YELLOW, or ALL_RED."""
    if "y" in state:
        return "YELLOW"
    if "G" in state or "g" in state:
        return "GREEN"
    return "ALL_RED"


def check_trace_safety(
    trace: dict[str, list[str]],
    foes: dict[str, list[set[int]]],
    timings: dict,
    max_green_s: int,
    allow_initial_mid_cycle: bool = False,
    spec=None,
) -> int:
    """Delegate dual-ring per-movement safety verification to the canonical checker."""
    return check_dual_ring_trace_safety(
        trace=trace,
        foes=foes,
        timings=timings,
        max_green_s=max_green_s,
        spec=spec,
        allow_initial_mid_cycle=allow_initial_mid_cycle,
    )


def parse_tripinfo(
    tripinfo_path: Path, warmup_s: int, total_s: int
) -> tuple[float, float, float, float, float]:
    """Return (avg_travel, avg_wait, max_wait, throughput_per_hr, avg_depart_delay)."""
    root = ET.parse(tripinfo_path).getroot()
    completed_travel: list[float] = []
    completed_wait: list[float] = []
    depart_delays: list[float] = []
    max_wait = 0.0

    for trip in root.findall("tripinfo"):
        depart = float(trip.attrib["depart"])
        arrival = float(trip.attrib["arrival"])
        wait = float(trip.attrib["waitingTime"])
        duration = float(trip.attrib["duration"])
        depart_delay = float(trip.attrib["departDelay"])

        if warmup_s <= arrival <= total_s:
            completed_travel.append(duration)
            completed_wait.append(wait)
            depart_delays.append(depart_delay)
            if wait > max_wait:
                max_wait = wait
        elif arrival < 0 and depart >= 0:
            # Unfinished vehicle still in the network at end of horizon.
            if wait > max_wait:
                max_wait = wait

    measure_hours = (total_s - warmup_s) / 3600.0
    avg_travel = sum(completed_travel) / len(completed_travel) if completed_travel else 0.0
    avg_wait = sum(completed_wait) / len(completed_wait) if completed_wait else 0.0
    avg_depart_delay = sum(depart_delays) / len(depart_delays) if depart_delays else 0.0
    throughput = len(completed_travel) / measure_hours
    return avg_travel, avg_wait, max_wait, throughput, avg_depart_delay


def prepare_route_with_startup_delay(
    src_route: Path, dst_route: Path, startup_delay_s: float
) -> str:
    """Copy a SUMO route XML file and set ``car`` vType ``startupDelay`` to startup_delay_s."""
    tree = ET.parse(src_route)
    root = tree.getroot()
    vtype = root.find('./vType[@id="car"]')
    if vtype is None:
        vtype = root.find("vType")
    if vtype is None:
        raise ValueError(f"No <vType> found in {src_route}")
    vtype.attrib["startupDelay"] = f"{float(startup_delay_s):.2f}"
    tree.write(dst_route, encoding="utf-8", xml_declaration=True)
    return str(dst_route)


class DualRingRunRecorder:
    """Shared 1-second trace, queue, residual-queue, movement-green, pair-pick, and collapse recorder."""

    def __init__(
        self,
        cfg: dict,
        controller_name: str,
        scenario: str,
        seed: int,
        warmup_s: int,
        total_s: int,
        min_green_s: int,
        max_green_s: int,
        decision_step_s: int = 1,
        phase_map: dict[str, dict[str, str]] | None = None,
        allow_initial_mid_cycle: bool = False,
        bottleneck_cfg: dict | None = None,
        collect_junction_stats: bool = True,
    ) -> None:
        """Initialize per-junction, per-movement, and entry-backlog collectors."""
        self.cfg = cfg
        self.controller_name = controller_name
        self.scenario = scenario
        self.seed = int(seed)
        self.warmup_s = int(warmup_s)
        self.total_s = int(total_s)
        self.min_green_s = int(min_green_s)
        self.max_green_s = int(max_green_s)
        self.decision_step_s = int(decision_step_s)
        self.phase_map = phase_map
        self.allow_initial_mid_cycle = bool(allow_initial_mid_cycle)
        self.collect_junction_stats = bool(collect_junction_stats)
        self.spec = load_dual_ring_spec(cfg)
        self.j_ids = list(cfg["network"]["junction_ids"])

        self.trace: dict[str, list[str]] = {j: [] for j in self.j_ids}
        self.prev_kind: dict[str, str] = {}
        self.phase_switches = 0
        self.queue_samples: list[int] = []
        self.pending_samples: list[int] = []
        self.residual_queues: list[int] = []
        self.prev_mov_green_flags: dict[str, list[bool]] = {
            j: [False] * len(self.spec.movement_names) for j in self.j_ids
        }
        self.teleports = 0
        self.prev_in_vehs: dict[str, set[str]] = {j: set() for j in self.j_ids}
        self.prev_in_vehs_mov: dict[str, list[set[str]]] = {
            j: [set() for _ in self.spec.movement_names] for j in self.j_ids
        }
        self.served_by_j_phase: dict[str, dict[str, int]] = {
            j: {p: 0 for p in PHASE_SHORT} for j in self.j_ids
        }
        self.served_by_j_mov: dict[str, list[int]] = {
            j: [0] * len(self.spec.movement_names) for j in self.j_ids
        }
        self.desired_pair_picks: dict[str, list[int]] = {
            j: [0] * len(self.spec.pair_names) for j in self.j_ids
        }

        net_root = ET.parse(ROOT / cfg["network"]["net_file"]).getroot()
        self.in_lanes_by_j: dict[str, list[str]] = {}
        self.in_lanes_by_j_mov: dict[str, list[list[str]]] = {}
        in_lane_set: set[str] = set()
        link_to_mov = {
            k: m_idx for m_idx, links in enumerate(self.spec.link_groups) for k in links
        }
        for j_id in self.j_ids:
            conns = net_root.findall(f'./connection[@tl="{j_id}"]')
            j_lanes = {f"{c.attrib['from']}_{c.attrib['fromLane']}" for c in conns}
            mov_lane_sets: list[set[str]] = [set() for _ in self.spec.movement_names]
            for c in conns:
                m_idx = link_to_mov[int(c.attrib["linkIndex"])]
                mov_lane_sets[m_idx].add(f"{c.attrib['from']}_{c.attrib['fromLane']}")
            self.in_lanes_by_j[j_id] = sorted(j_lanes)
            self.in_lanes_by_j_mov[j_id] = [sorted(s) for s in mov_lane_sets]
            in_lane_set.update(j_lanes)
        self.in_lanes = sorted(in_lane_set)
        self.veh_j_wait: dict[str, dict[str, int]] = {j: {} for j in self.j_ids}

        self.sumo = None
        self.env = None
        self.warmup_sb: dict | None = None
        self._tick_lane_vehs: dict[str, list[str]] = {}
        self._tick_halting: dict[str, int] = {}
        self._tick_stopped_vehs: set[str] = set()
        self.bottleneck_cfg = bottleneck_cfg
        self.bn_active = False
        self.bn_edge = str(bottleneck_cfg.get("bottleneck_edge", "")) if bottleneck_cfg else ""
        self.bn_speed = float(bottleneck_cfg.get("bottleneck_speed_mps", 0.0)) if bottleneck_cfg else 0.0
        self.bn_lane = str(bottleneck_cfg.get("blocked_lane", "")) if bottleneck_cfg else ""
        self.bn_start = (
            int(bottleneck_cfg.get("bottleneck_start_s", bottleneck_cfg.get("block_start_s", 0)))
            if bottleneck_cfg
            else 0
        )
        self.bn_end = (
            int(bottleneck_cfg.get("bottleneck_end_s", bottleneck_cfg.get("block_end_s", 0)))
            if bottleneck_cfg
            else 0
        )
        self.orig_edge_speed = float(cfg["network"]["main_road_speed_mps"])

    def attach(self, env) -> None:
        """Bind live SUMO connection and environment handle after env.reset()."""
        self.env = env
        self.sumo = env.sumo

    def record_pair_choices(self, sim_step: float, actions: dict[str, int]) -> None:
        """Record discrete P1..P8 pair action counts during the measured window."""
        if sim_step >= self.warmup_s:
            for j_id, act in actions.items():
                self.desired_pair_picks[j_id][int(act) % len(self.spec.pair_names)] += 1

    def on_step(self, sim_step: float, states: dict[str, str]) -> None:
        """Record 1 simulation second of signals, queues, residual queues, and served vehicles."""
        sumo = self.sumo
        t_sec = int(round(sim_step))
        if self.bottleneck_cfg and sumo is not None:
            if self.bn_start <= t_sec < self.bn_end and not self.bn_active:
                if self.bn_edge:
                    sumo.edge.setMaxSpeed(self.bn_edge, self.bn_speed)
                if self.bn_lane:
                    sumo.lane.setDisallowed(self.bn_lane, ["passenger"])
                self.bn_active = True
            elif t_sec >= self.bn_end and self.bn_active:
                if self.bn_edge:
                    sumo.edge.setMaxSpeed(self.bn_edge, self.orig_edge_speed)
                if self.bn_lane:
                    sumo.lane.setDisallowed(self.bn_lane, [])
                self.bn_active = False
        if t_sec == self.warmup_s and self.env is not None and self.warmup_sb is None:
            self.warmup_sb = self.env.get_spillback_stats()

        teleported_now: set[str] = set()
        if sumo is not None:
            teleported_now = set(sumo.simulation.getStartingTeleportIDList())
            self.teleports += int(sumo.simulation.getStartingTeleportNumber())

        for j_id, state in states.items():
            self.trace[j_id].append(state)
            kind = classify_state(state)
            if sim_step > self.warmup_s and self.prev_kind.get(j_id) not in (None, "GREEN") and kind == "GREEN":
                self.phase_switches += 1
            self.prev_kind[j_id] = kind

        if sumo is not None:
            curr_by_j: dict[str, set[str]] = {}
            curr_by_j_mov: dict[str, list[set[str]]] = {}
            lane_vehs_cache = {l: list(sumo.lane.getLastStepVehicleIDs(l)) for l in self.in_lanes}

            for j_id in self.j_ids:
                vehs: set[str] = set()
                for lane in self.in_lanes_by_j[j_id]:
                    vehs.update(lane_vehs_cache[lane])
                curr_by_j[j_id] = vehs
                mov_sets: list[set[str]] = []
                for m_lanes in self.in_lanes_by_j_mov[j_id]:
                    mv: set[str] = set()
                    for lane in m_lanes:
                        mv.update(lane_vehs_cache[lane])
                    mov_sets.append(mv)
                curr_by_j_mov[j_id] = mov_sets

            if sim_step > self.warmup_s:
                for j_id in self.j_ids:
                    crossed = (self.prev_in_vehs[j_id] - curr_by_j[j_id]) - teleported_now
                    st = states[j_id]
                    if self.phase_map and classify_state(st) == "GREEN":
                        p_name = self.phase_map[j_id].get(st)
                        if p_name is not None:
                            self.served_by_j_phase[j_id][p_name] += len(crossed)
                    for m_idx, links in enumerate(self.spec.link_groups):
                        if st[links[0]] in ("G", "g"):
                            crossed_m = (self.prev_in_vehs_mov[j_id][m_idx] - curr_by_j_mov[j_id][m_idx]) - teleported_now
                            self.served_by_j_mov[j_id][m_idx] += len(crossed_m)

                halting_by_lane = {l: int(sumo.lane.getLastStepHaltingNumber(l)) for l in self.in_lanes}
                self._tick_lane_vehs = lane_vehs_cache
                self._tick_halting = halting_by_lane
                self._tick_stopped_vehs.clear()
                self.queue_samples.append(sum(halting_by_lane.values()))
                self.pending_samples.append(len(sumo.simulation.getPendingVehicles()))

                for j_id in self.j_ids:
                    st = states[j_id]
                    prev_flags = self.prev_mov_green_flags[j_id]
                    for m_idx, links in enumerate(self.spec.link_groups):
                        ch = st[links[0]]
                        is_g = ch in ("G", "g")
                        if prev_flags[m_idx] and ch == "y":
                            res_q = sum(halting_by_lane[l] for l in self.in_lanes_by_j_mov[j_id][m_idx])
                            self.residual_queues.append(int(res_q))
                        prev_flags[m_idx] = is_g

                if self.collect_junction_stats:
                    for j_id in self.j_ids:
                        j_waits = self.veh_j_wait[j_id]
                        for lane in self.in_lanes_by_j[j_id]:
                            if halting_by_lane[lane] <= 0:
                                continue
                            for veh_id in lane_vehs_cache[lane]:
                                if sumo.vehicle.getSpeed(veh_id) < 0.1:
                                    j_waits[veh_id] = j_waits.get(veh_id, 0) + 1
                                    self._tick_stopped_vehs.add(veh_id)
            else:
                for j_id in self.j_ids:
                    st = states[j_id]
                    prev_flags = self.prev_mov_green_flags[j_id]
                    for m_idx, links in enumerate(self.spec.link_groups):
                        prev_flags[m_idx] = st[links[0]] in ("G", "g")

            self.prev_in_vehs.update(curr_by_j)
            self.prev_in_vehs_mov.update(curr_by_j_mov)

    def summarize_pair_usage(self) -> list[dict]:
        """Summarize per-junction discrete pair choices P1..P8 and executed active pair/split state shares."""
        pair_map = {tuple(sorted(pm)): pname for pm, pname in zip(self.spec.pair_movements, self.spec.pair_names)}
        rows: list[dict] = []
        for j_id in self.j_ids:
            picks = self.desired_pair_picks[j_id]
            total_decisions = sum(picks)
            exec_secs = [0] * len(self.spec.pair_names)
            single_secs = 0
            clear_secs = 0
            for st in self.trace[j_id][self.warmup_s:]:
                active_m = tuple(sorted(m for m, links in enumerate(self.spec.link_groups) if st[links[0]] in ("G", "g")))
                if not active_m:
                    clear_secs += 1
                elif len(active_m) == 1:
                    single_secs += 1
                else:
                    pname = pair_map.get(active_m)
                    if pname is not None:
                        exec_secs[self.spec.pair_names.index(pname)] += 1
            active_total = sum(exec_secs) + single_secs
            for p_idx, pname in enumerate(self.spec.pair_names):
                rows.append(
                    {
                        "controller": self.controller_name,
                        "scenario": self.scenario,
                        "seed": self.seed,
                        "junction_id": j_id,
                        "pair": pname,
                        "action_picks": picks[p_idx],
                        "action_pick_pct": round(100.0 * picks[p_idx] / total_decisions, 2) if total_decisions else 0.0,
                        "executed_pair_s": exec_secs[p_idx],
                        "executed_active_pct": round(100.0 * exec_secs[p_idx] / active_total, 2) if active_total else 0.0,
                        "single_ring_split_s": single_secs,
                        "clearance_s": clear_secs,
                    }
                )
        return rows

    def finalize(
        self,
        tripinfo_path: Path,
        route_file: Path,
        foes: dict[str, list[set[int]]],
        phase_map: dict[str, dict[str, str]],
        timings: dict,
        ep_info: dict | None = None,
        collect_details: bool = False,
        cycle_length_override: float | None = None,
        spillback_enabled_val: bool = True,
        countdown_enabled: bool = False,
        extra_fields: dict | None = None,
    ) -> tuple[dict, list[dict], list[dict], list[dict]]:
        """Compute all run, movement, pair-usage, and legacy junction summary dicts."""
        avg_travel, avg_wait, max_wait, throughput, avg_depart_delay = parse_tripinfo(
            tripinfo_path, self.warmup_s, self.total_s
        )
        eff_startup = read_route_startup_delay(route_file)
        demand_per_hour = count_demand_in_window(route_file, self.warmup_s, self.total_s)
        safety_violations = check_trace_safety(
            self.trace,
            foes,
            timings,
            max_green_s=self.max_green_s,
            allow_initial_mid_cycle=self.allow_initial_mid_cycle,
            spec=self.spec,
        )
        avg_queue = sum(self.queue_samples) / len(self.queue_samples) if self.queue_samples else 0.0
        avg_pending = sum(self.pending_samples) / len(self.pending_samples) if self.pending_samples else 0.0
        max_pending = max(self.pending_samples) if self.pending_samples else 0
        backlog = compute_entry_backlog_trend(self.pending_samples)
        res_q_mean = sum(self.residual_queues) / len(self.residual_queues) if self.residual_queues else 0.0
        res_q_max = max(self.residual_queues) if self.residual_queues else 0
        pct_res_pos = (
            100.0 * sum(1 for q in self.residual_queues if q > 0) / len(self.residual_queues)
            if self.residual_queues
            else 0.0
        )
        tput_pct_demand = 100.0 * throughput / max(1e-6, demand_per_hour)
        min_tput_pct = float(self.cfg.get("startup_delay_study", {}).get("collapse_min_throughput_pct", 95.0))
        low_tput = tput_pct_demand < min_tput_pct
        growing_backlog = bool(backlog["growing"])
        collapsed = bool(low_tput or growing_backlog)
        reasons: list[str] = []
        if low_tput:
            reasons.append(f"LOW_THROUGHPUT (<{min_tput_pct:.0f}%)")
        if growing_backlog:
            reasons.append("GROWING_ENTRY_BACKLOG")
        collapse_reason = "+".join(reasons) if reasons else "NONE"

        ep_info = ep_info or {}
        guard_overrides = int(ep_info.get("guard_overrides", 0))
        yellow_s, all_red_s, lost_time_total_s = summarize_trace_lost_time(self.trace, self.warmup_s)

        computed_m_rows = summarize_movement_metrics(
            self.trace,
            self.j_ids,
            self.warmup_s,
            self.scenario,
            self.seed,
            controller_name=self.controller_name,
            served_by_j_mov=self.served_by_j_mov,
            spec=self.spec,
        )
        n_mov = len(self.spec.movement_names)
        mov_avg_greens = [r["avg_green_s"] for r in computed_m_rows if r["avg_green_s"] == r["avg_green_s"]]
        avg_green_all = round(sum(mov_avg_greens) / len(mov_avg_greens), 2) if mov_avg_greens else float("nan")
        cycle_vals = [
            r["junction_cycle_length_s"]
            for r in computed_m_rows[::n_mov]
            if r["junction_cycle_length_s"] == r["junction_cycle_length_s"]
        ]
        emp_cycle_s = round(sum(cycle_vals) / len(cycle_vals), 2) if cycle_vals else float("nan")
        split_vals = [r["junction_split_green_pct"] for r in computed_m_rows[::n_mov]]
        split_pct = round(sum(split_vals) / len(split_vals), 2) if split_vals else 0.0
        mov_picks_total = sum(int(r["picks"]) for r in computed_m_rows)
        total_served_mov = sum(self.served_by_j_mov[j][m] for j in self.j_ids for m in range(n_mov))
        total_mov_green_secs = sum(int(r["green_time_s"]) for r in computed_m_rows)
        cars_served_per_mov_green = (
            round((total_served_mov / total_mov_green_secs) * avg_green_all, 2)
            if total_mov_green_secs > 0 and avg_green_all == avg_green_all
            else 0.0
        )

        junction_rows: list[dict] = []
        movement_rows: list[dict] = []
        pair_rows: list[dict] = []
        if collect_details:
            movement_rows = computed_m_rows
            pair_rows = self.summarize_pair_usage()
            junction_rows = summarize_junction_metrics(
                self.trace,
                self.veh_j_wait,
                phase_map,
                self.j_ids,
                self.warmup_s,
                self.scenario,
                self.seed,
                controller_name=self.controller_name,
                served_counts=self.served_by_j_phase,
            )

        warm_sb = self.warmup_sb or {}
        sb_triggers = max(0, int(ep_info.get("spillback_triggers", 0)) - int(warm_sb.get("spillback_triggers", 0)))
        sb_cutoffs = max(0, int(ep_info.get("spillback_cutoffs", 0)) - int(warm_sb.get("spillback_cutoffs", 0)))
        sb_denials = max(0, int(ep_info.get("spillback_denials", 0)) - int(warm_sb.get("spillback_denials", 0)))
        sb_blocked_s = max(0, int(ep_info.get("spillback_blocked_s", 0)) - int(warm_sb.get("spillback_blocked_s", 0)))
        sb_demand_blk_s = max(
            0, int(ep_info.get("spillback_demand_blocked_s", 0)) - int(warm_sb.get("spillback_demand_blocked_s", 0))
        )
        sb_over_80_s = max(
            0, int(ep_info.get("spillback_over_thresh_s", 0)) - int(warm_sb.get("spillback_over_thresh_s", 0))
        )
        sb_max_full_pct = round(100.0 * float(ep_info.get("max_downstream_fullness", 0.0)), 2)

        row = {
            "min_green_s": self.min_green_s,
            "max_green_s": self.max_green_s,
            "decision_step_s": self.decision_step_s,
            "startup_delay_s": round(eff_startup, 2),
            "countdown_active": bool(countdown_enabled),
            "spillback_enabled": bool(spillback_enabled_val),
            "controller": self.controller_name,
            "scenario": self.scenario,
            "seed": self.seed,
            "demand_per_hour": round(demand_per_hour, 1),
            "avg_travel_time_s": round(avg_travel, 2),
            "avg_waiting_time_s": round(avg_wait, 2),
            "max_waiting_time_s": round(max_wait, 2),
            "avg_queue_length": round(avg_queue, 2),
            "avg_waiting_to_enter": round(avg_pending, 2),
            "max_waiting_to_enter": int(max_pending),
            "waiting_to_enter_start": int(backlog["start"]),
            "waiting_to_enter_end": int(backlog["end"]),
            "waiting_to_enter_delta": int(backlog["delta"]),
            "waiting_to_enter_start_5m": float(backlog["start_5m"]),
            "waiting_to_enter_end_5m": float(backlog["end_5m"]),
            "waiting_to_enter_slope_per_h": float(backlog["slope_per_h"]),
            "entry_backlog_growing": growing_backlog,
            "avg_depart_delay_s": round(avg_depart_delay, 2),
            "throughput_per_hour": round(throughput, 1),
            "throughput_pct_demand": round(tput_pct_demand, 2),
            "residual_queue_after_green_mean": round(res_q_mean, 2),
            "residual_queue_after_green_max": int(res_q_max),
            "pct_greens_with_residual": round(pct_res_pos, 2),
            "residual_greens_total": len(self.residual_queues),
            "collapsed": collapsed,
            "collapse_reason": collapse_reason,
            "num_phase_switches": self.phase_switches,
            "movement_picks_total": mov_picks_total,
            "split_green_pct": split_pct,
            "yellow_time_total_s": yellow_s,
            "all_red_time_total_s": all_red_s,
            "lost_time_total_s": lost_time_total_s,
            "lost_time_per_junction_s": round(lost_time_total_s / len(self.j_ids), 2),
            "avg_green_length_s": avg_green_all,
            "cycle_length_s": float(cycle_length_override) if cycle_length_override is not None else emp_cycle_s,
            "cars_served_green_total": total_served_mov,
            "cars_served_per_green": cars_served_per_mov_green,
            "gap_outs": int(ep_info.get("gap_outs", 0)),
            "extensions_granted": int(ep_info.get("extensions_granted", 0)),
            "empty_skips": int(ep_info.get("empty_skips", 0)),
            "recall_triggers": int(ep_info.get("recall_triggers", 0)),
            "recall_force_offs": int(ep_info.get("recall_force_offs", 0)),
            "backstop_triggers": int(ep_info.get("backstop_triggers", 0)),
            "recall_force_offs": int(ep_info.get("recall_force_offs", 0)),
            "guard_overrides": guard_overrides,
            "spillback_triggers": sb_triggers,
            "spillback_cutoffs": sb_cutoffs,
            "spillback_denials": sb_denials,
            "spillback_blocked_s": sb_blocked_s,
            "spillback_demand_blocked_s": sb_demand_blk_s,
            "spillback_over_thresh_s": sb_over_80_s,
            "max_downstream_fullness_pct": sb_max_full_pct,
            "safety_violations": safety_violations,
            "teleports": self.teleports,
        }
        if self.teleports > 0:
            print(
                f"  [FLAG: TELEPORTS={self.teleports}] minG={self.min_green_s}s maxG={self.max_green_s}s | "
                f"{self.controller_name} | {self.scenario} | seed={self.seed} -- demand may be too heavy or blocked!",
                flush=True,
            )
        if safety_violations > 0:
            print(
                f"  [FLAG: SAFETY VIOLATIONS={safety_violations}] minG={self.min_green_s}s maxG={self.max_green_s}s | "
                f"{self.controller_name} | {self.scenario} | seed={self.seed}",
                flush=True,
            )

        if extra_fields:
            row.update(extra_fields)
        return row, junction_rows, movement_rows, pair_rows


def evaluate_run(
    controller_name: str,
    scenario: str,
    seed: int,
    max_green_s: int,
    cfg: dict,
    foes: dict[str, list[set[int]]],
    phase_map: dict[str, dict[str, str]] | None = None,
    collect_junction_stats: bool = False,
    min_green_override: int | None = None,
    green_durations_override: list[int] | None = None,
    route_dir: Path | None = None,
    spillback_enabled_override: bool | None = None,
    track_spillback_exposure: bool = False,
    bottleneck_cfg: dict | None = None,
    startup_delay_s: float | None = None,
    countdown_enabled: bool = False,
    act_ext_s: float | None = None,
    act_gap_s: float | None = None,
    config_path: str | Path | None = None,
    tripinfo_save_path: str | Path | None = None,
    sensor_noise_cfg=None,
    recorder_override=None,
    safety_recall_override: float | None = None,
    recall_mode_override: str | None = None,
    backstop_interval_s: float = 0.0,
    backstop_movements: set[str] | None = None,
) -> tuple[dict, list[dict]]:
    """Run one (max_green, controller, scenario, seed) simulation and collect all metrics."""
    if countdown_enabled and controller_name not in PREDICTABLE_COUNTDOWN_CONTROLLERS:
        raise ValueError(
            f"Controller '{controller_name}' changes greens dynamically and cannot show a reliable countdown."
        )
    demand_cfg = cfg["demand"]
    timings = dict(cfg["signal_timings"])
    if min_green_override is not None:
        timings["min_green"] = int(min_green_override)
    elif controller_name == "max_pressure" and "min_green" in cfg.get("baselines", {}).get("max_pressure", {}):
        timings["min_green"] = int(cfg["baselines"]["max_pressure"]["min_green"])
    min_green_s = int(timings["min_green"])
    warmup_s = int(demand_cfg["warmup_seconds"])
    measure_s = int(demand_cfg["measure_seconds"])
    total_s = warmup_s + measure_s
    r_dir = route_dir if route_dir is not None else (ROOT / demand_cfg["output_dir"])
    route_file = str(r_dir / f"{scenario}_seed{seed}.rou.xml")

    if phase_map is None:
        tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
        phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))

    if controller_name == "actuated_dual_ring":
        dec_step = int(cfg["baselines"]["actuated_dual_ring"].get("step_seconds", 1))
    elif controller_name == "max_pressure":
        dec_step = int(timings["delta_time"])
    else:
        dec_step = 1

    recorder = (
        recorder_override
        if recorder_override is not None
        else DualRingRunRecorder(
            cfg=cfg,
            controller_name=controller_name,
            scenario=scenario,
            seed=seed,
            warmup_s=warmup_s,
            total_s=total_s,
            min_green_s=min_green_s,
            max_green_s=max_green_s,
            decision_step_s=dec_step,
            phase_map=phase_map,
            allow_initial_mid_cycle=(controller_name in ("coordinated_fixed_time", "scats")),
            bottleneck_cfg=bottleneck_cfg,
            collect_junction_stats=collect_junction_stats,
        )
    )

    runner_mod = CONTROLLER_MODULES[controller_name]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        tripinfo_path = Path(tripinfo_save_path) if tripinfo_save_path is not None else (tmp_dir / "tripinfo.xml")
        tripinfo_path.parent.mkdir(parents=True, exist_ok=True)
        run_route_file = route_file
        if startup_delay_s is not None:
            run_route_file = prepare_route_with_startup_delay(
                Path(route_file), tmp_dir / "route_with_startup.rou.xml", float(startup_delay_s)
            )
        ep_kwargs: dict = dict(
            route_file=run_route_file,
            seed=seed,
            total_seconds=total_s,
            step_callback=recorder.on_step,
            tripinfo_file=str(tripinfo_path),
            on_start=recorder.attach,
            config_path=config_path,
            max_green_override=max_green_s,
            min_green_override=min_green_override,
            green_durations_override=green_durations_override,
            scenario=scenario,
            spillback_enabled_override=spillback_enabled_override,
            track_spillback_exposure=track_spillback_exposure,
            countdown_enabled=countdown_enabled,
        )
        if controller_name == "actuated_dual_ring" and (act_ext_s is not None or act_gap_s is not None):
            ep_kwargs["green_extension_override"] = act_ext_s
            ep_kwargs["max_gap_override"] = act_gap_s
        if sensor_noise_cfg is not None and controller_name in ("actuated_dual_ring", "coordinated_actuated"):
            ep_kwargs["sensor_noise_cfg"] = sensor_noise_cfg
        if safety_recall_override is not None and controller_name in ("actuated_dual_ring", "coordinated_actuated"):
            ep_kwargs["safety_recall_override"] = safety_recall_override
        if recall_mode_override is not None and controller_name in ("actuated_dual_ring", "coordinated_actuated"):
            ep_kwargs["recall_mode_override"] = recall_mode_override
        if backstop_interval_s > 0.0 and controller_name in ("actuated_dual_ring", "coordinated_actuated"):
            ep_kwargs["backstop_interval_s"] = float(backstop_interval_s)
            ep_kwargs["backstop_movements"] = backstop_movements
        ep_info = runner_mod.run_episode(**ep_kwargs)
        cycle_override = None
        if controller_name in ("fixed_time", "coordinated_fixed_time"):
            plan = fixed_time.resolve_scenario_plan(
                cfg,
                scenario=scenario,
                max_green_override=max_green_s,
                min_green_override=min_green_override,
                green_durations_override=green_durations_override,
            )
            cycle_override = float(plan["cycle_length_s"])

        sb_enabled = bool(
            cfg["signal_timings"].get("spillback_enabled", True)
            if spillback_enabled_override is None
            else spillback_enabled_override
        )
        row, junction_rows, movement_rows, _ = recorder.finalize(
            tripinfo_path=tripinfo_path,
            route_file=Path(run_route_file),
            foes=foes,
            phase_map=phase_map,
            timings=timings,
            ep_info=ep_info,
            collect_details=collect_junction_stats,
            cycle_length_override=cycle_override,
            spillback_enabled_val=sb_enabled,
            countdown_enabled=countdown_enabled,
        )

    if controller_name == "actuated_dual_ring":
        row["act_extension_s"] = (
            float(act_ext_s) if act_ext_s is not None else float(cfg["baselines"]["actuated_dual_ring"]["green_extension_s"])
        )
        row["act_max_gap_s"] = (
            float(act_gap_s) if act_gap_s is not None else float(cfg["baselines"]["actuated_dual_ring"]["max_gap_s"])
        )
    row["_movement_rows"] = movement_rows
    return row, junction_rows


def _format_row(res: dict) -> str:
    """Format one run summary line for console progress."""
    cd_tag = " CD" if res.get("countdown_active") else ""
    status = f" COLLAPSED({res['collapse_reason']})" if res.get("collapsed") else ""
    return (
        f"maxG={res['max_green_s']}s | {res['controller']:22s}{cd_tag:3s} | {res['scenario']:7s} | "
        f"seed={res['seed']:<3d} | wait={res['avg_waiting_time_s']:6.1f}s | maxW={res['max_waiting_time_s']:6.1f}s | "
        f"tput={res['throughput_per_hour']:6.0f}/{res.get('demand_per_hour', 0):4.0f} ({res.get('throughput_pct_demand', 0):5.1f}%) | "
        f"ent={res.get('waiting_to_enter_start', 0)}->{res.get('waiting_to_enter_end', 0)} | "
        f"resQ={res.get('residual_queue_after_green_mean', 0.0):4.2f} | "
        f"viol={res['safety_violations']} | tel={res['teleports']}{status}"
    )


def make_comparison_chart(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Render a 2x3 comparison chart showing 30s vs 60s side by side for all 3 baselines."""
    series = [
        (30, "fixed_time", "Fixed-Time 30s", "#e66101"),
        (60, "fixed_time", "Fixed-Time 60s", "#fdb863"),
        (30, "coordinated_fixed_time", "Coord FT 30s", "#2b83ba"),
        (60, "coordinated_fixed_time", "Coord FT 60s", "#abdda4"),
        (30, "max_pressure", "Max-Pressure 30s", "#1b7837"),
        (60, "max_pressure", "Max-Pressure 60s", "#7fbf7b"),
    ]
    metrics = [
        ("avg_travel_time_s", "Seconds", "Average Travel Time"),
        ("avg_waiting_time_s", "Seconds", "Average Waiting Time"),
        ("max_waiting_time_s", "Seconds", "Max Waiting Time (Trip Total)"),
        ("avg_queue_length", "Stopped Cars (J1+J2+J3)", "Average Queue Length"),
        ("throughput_per_hour", "Vehicles / Hour", "Throughput per Hour"),
        ("avg_depart_delay_s", "Seconds", "Avg Depart Delay"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    x = list(range(len(SCENARIOS)))
    n_bars = len(series)
    width = 0.13

    for ax, (col, ylabel, title) in zip(axes.flat, metrics):
        for idx, (mg, ctrl, label, color) in enumerate(series):
            means, stds = [], []
            for sc in SCENARIOS:
                row = summary_df[
                    (summary_df["max_green_s"] == mg)
                    & (summary_df["controller"] == ctrl)
                    & (summary_df["scenario"] == sc)
                ]
                means.append(float(row[f"{col}_mean"].iloc[0]))
                stds.append(float(row[f"{col}_std"].iloc[0]))
            offset = (idx - (n_bars - 1) / 2.0) * width
            xs = [pos + offset for pos in x]
            ax.bar(xs, means, width, yerr=stds, capsize=2, label=label, color=color, edgecolor="black", linewidth=0.3)

        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=8.5)
    fig.suptitle(
        "Phase 5 Baselines: Uncoordinated vs Coordinated Fixed-Time vs Max-Pressure (30s vs 60s Max Green, 5 seeds)",
        fontsize=13,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _resolve_ctrl_min_green(summary_df: pd.DataFrame, ctrl: str, default: int = 8) -> int:
    """Return min_green_s recorded for ctrl in summary_df if present."""
    if "min_green_s" not in summary_df.columns:
        return default
    sub = summary_df[summary_df["controller"] == ctrl]
    return int(sub["min_green_s"].iloc[0]) if not sub.empty else default


def make_dual_ring_val_chart(summary_df: pd.DataFrame, move_sum_df: pd.DataFrame, out_path: Path) -> None:
    """Render 2x3 comparison chart across all evaluated controllers on validation seeds."""
    mp_mg = _resolve_ctrl_min_green(summary_df, "max_pressure", default=8)
    all_series = [
        ("fixed_time", "Fixed-Time (8s/60s)", "#bababa"),
        ("coordinated_fixed_time", "Coordinated FT (8s/60s)", "#fdae61"),
        ("max_pressure", f"Max-Pressure DR (minG={mp_mg}s)", "#1b7837"),
        ("actuated_dual_ring", "Actuated Dual-Ring (8s/60s)", "#2b83ba"),
        ("scats", "SCATS Cycle (8s/60s)", "#7570b3"),
    ]
    present = set(summary_df["controller"].unique())
    series = [s for s in all_series if s[0] in present]
    metrics = [
        ("avg_waiting_time_s", "Seconds", "Average Waiting Time (Val 5 seeds)"),
        ("max_waiting_time_s", "Seconds", "Max Waiting Time (Trip Total)"),
        ("avg_travel_time_s", "Seconds", "Average Travel Time"),
        ("avg_queue_length", "Stopped Cars (J1+J2+J3)", "Average Queue Length"),
        ("throughput_per_hour", "Vehicles / Hour", "Throughput per Hour"),
        ("cycle_length_s", "Seconds", "Mean Barrier / Cycle Length"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4))
    x = list(range(len(SCENARIOS)))
    n_s = max(1, len(series))
    width = min(0.34, 0.78 / n_s)

    for ax, (col, ylabel, title) in zip(axes.flat, metrics):
        max_top = 1.0
        for idx, (ctrl, label, color) in enumerate(series):
            means, stds = [], []
            for sc in SCENARIOS:
                row = summary_df[(summary_df["controller"] == ctrl) & (summary_df["scenario"] == sc)]
                means.append(float(row[f"{col}_mean"].iloc[0]) if not row.empty else 0.0)
                stds.append(float(row[f"{col}_std"].iloc[0]) if not row.empty else 0.0)
            offset = (idx - (n_s - 1) / 2.0) * width
            xs = [pos + offset for pos in x]
            ax.bar(xs, means, width, yerr=stds, capsize=2.5, label=label, color=color, edgecolor="black", linewidth=0.4)
            top = max([m + s for m, s in zip(means, stds)] + [1.0])
            max_top = max(max_top, top)
            for pos, m, s in zip(xs, means, stds):
                txt = f"{m:.0f}" if abs(m) >= 500 else f"{m:.1f}"
                ax.text(pos, m + s + 0.015 * top, txt, ha="center", va="bottom", fontsize=6.5)
        ax.set_ylim(0, max(ax.get_ylim()[1], 1.14 * max_top))

        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=n_s, fontsize=9.0)
    mg_note = f"minG=8s (MP minG={mp_mg}s)" if mp_mg != 8 else "minG=8s"
    fig.suptitle(
        f"All Controllers with Hard 80% Spillback Gate (Val Seeds 501-905 | {mg_note}, Y=4s, AR=2s, maxG=60s)",
        fontsize=12.5,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_val_paired_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Actuated Dual-Ring vs Max-Pressure seed-by-seed on validation seeds."""
    act = df[df["controller"] == "actuated_dual_ring"].set_index(["scenario", "seed"])
    mp = df[df["controller"] == "max_pressure"].set_index(["scenario", "seed"])
    common = sorted(set(act.index) & set(mp.index), key=lambda k: (SCENARIOS.index(k[0]), k[1]))
    pair_rows: list[dict] = []
    for sc, seed in common:
        a = act.loc[(sc, seed)]
        m = mp.loc[(sc, seed)]
        a_tel = int(a["teleports"])
        m_tel = int(m["teleports"])
        diff = float(a["avg_waiting_time_s"]) - float(m["avg_waiting_time_s"])
        if a_tel > 0 and m_tel == 0:
            winner = "max_pressure"
        elif m_tel > 0 and a_tel == 0:
            winner = "actuated_dual_ring"
        elif a_tel > 0 and m_tel > 0:
            winner = "DISQUALIFIED"
        else:
            winner = "actuated_dual_ring" if diff < 0 else ("max_pressure" if diff > 0 else "tie")
        pair_rows.append(
            {
                "scenario": sc,
                "seed": seed,
                "actuated_wait_s": float(a["avg_waiting_time_s"]),
                "max_pressure_wait_s": float(m["avg_waiting_time_s"]),
                "wait_diff_act_minus_mp_s": round(diff, 2),
                "actuated_max_wait_s": float(a["max_waiting_time_s"]),
                "max_pressure_max_wait_s": float(m["max_waiting_time_s"]),
                "actuated_teleports": a_tel,
                "max_pressure_teleports": m_tel,
                "pair_winner": winner,
            }
        )
    pair_df = pd.DataFrame(pair_rows)
    if pair_df.empty:
        return pair_df, pd.DataFrame()
    sum_rows = []
    for sc in SCENARIOS:
        sub = pair_df[pair_df["scenario"] == sc]
        if sub.empty:
            continue
        sum_rows.append(
            {
                "scenario": sc,
                "seeds": len(sub),
                "actuated_wins": int((sub["pair_winner"] == "actuated_dual_ring").sum()),
                "max_pressure_wins": int((sub["pair_winner"] == "max_pressure").sum()),
                "wait_diff_mean_s": round(float(sub["wait_diff_act_minus_mp_s"].mean()), 2),
                "wait_diff_std_s": round(float(sub["wait_diff_act_minus_mp_s"].std()), 2),
                "actuated_teleports_total": int(sub["actuated_teleports"].sum()),
                "max_pressure_teleports_total": int(sub["max_pressure_teleports"].sum()),
            }
        )
    return pair_df, pd.DataFrame(sum_rows)


def _run_task(task: tuple) -> tuple[dict, list[dict]]:
    """Worker entrypoint for parallel baseline execution (10, 11, or 13-tuple with optional overrides)."""
    act_ext_s = None
    act_gap_s = None
    if len(task) == 10:
        max_green_s, ctrl, scenario, seed, route_dir_str, sb_override, track_exp, bn_cfg, sd_s, cd_en = task
        min_green_ov = None
    elif len(task) == 11:
        max_green_s, ctrl, scenario, seed, route_dir_str, sb_override, track_exp, bn_cfg, sd_s, cd_en, min_green_ov = task
    else:
        max_green_s, ctrl, scenario, seed, route_dir_str, sb_override, track_exp, bn_cfg, sd_s, cd_en, min_green_ov, act_ext_s, act_gap_s = task
    cfg = load_config()
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))
    r_dir = Path(route_dir_str) if route_dir_str else None
    return evaluate_run(
        ctrl,
        scenario,
        seed,
        max_green_s,
        cfg,
        foes,
        phase_map=phase_map,
        collect_junction_stats=(int(max_green_s) == 60),
        min_green_override=min_green_ov,
        route_dir=r_dir,
        spillback_enabled_override=sb_override,
        track_spillback_exposure=track_exp,
        bottleneck_cfg=bn_cfg,
        startup_delay_s=sd_s,
        countdown_enabled=bool(cd_en),
        act_ext_s=act_ext_s,
        act_gap_s=act_gap_s,
    )


def build_summary(df: pd.DataFrame, extra_group_cols: Optional[list[str]] = None) -> pd.DataFrame:
    """Aggregate mean and std across seeds per controller, scenario, and collapse counts."""
    agg_cols = [
        "demand_per_hour",
        "avg_travel_time_s",
        "avg_waiting_time_s",
        "max_waiting_time_s",
        "avg_queue_length",
        "avg_waiting_to_enter",
        "max_waiting_to_enter",
        "waiting_to_enter_start",
        "waiting_to_enter_end",
        "waiting_to_enter_delta",
        "waiting_to_enter_slope_per_h",
        "avg_depart_delay_s",
        "throughput_per_hour",
        "throughput_pct_demand",
        "residual_queue_after_green_mean",
        "residual_queue_after_green_max",
        "pct_greens_with_residual",
        "num_phase_switches",
        "movement_picks_total",
        "split_green_pct",
        "yellow_time_total_s",
        "all_red_time_total_s",
        "lost_time_total_s",
        "lost_time_per_junction_s",
        "avg_green_length_s",
        "cycle_length_s",
        "cars_served_green_total",
        "cars_served_per_green",
        "gap_outs",
        "extensions_granted",
        "empty_skips",
        "guard_overrides",
        "spillback_triggers",
        "spillback_cutoffs",
        "spillback_denials",
        "spillback_blocked_s",
        "spillback_demand_blocked_s",
        "spillback_over_thresh_s",
        "max_downstream_fullness_pct",
        "safety_violations",
        "teleports",
    ]
    base_cols = ["min_green_s", "max_green_s"] if "min_green_s" in df.columns else ["max_green_s"]
    if extra_group_cols:
        base_cols.extend(extra_group_cols)
    group_cols = base_cols + ["controller", "scenario"]
    present_cols = [c for c in agg_cols if c in df.columns]
    summary = df.groupby(group_cols, as_index=False)[present_cols].agg(["mean", "std"])
    summary.columns = [
        f"{col}_{stat}" if stat else col for col, stat in summary.columns.to_flat_index()
    ]
    if "collapsed" in df.columns:
        c_agg = df.groupby(group_cols, as_index=False).agg(
            collapsed_runs=("collapsed", "sum"),
            entry_backlog_growing_runs=("entry_backlog_growing", "sum"),
            total_runs=("collapsed", "count"),
        )
        c_agg["collapsed_runs"] = c_agg["collapsed_runs"].astype(int)
        c_agg["entry_backlog_growing_runs"] = c_agg["entry_backlog_growing_runs"].astype(int)
        c_agg["total_runs"] = c_agg["total_runs"].astype(int)
        summary = summary.merge(c_agg, on=group_cols, how="left")
    return summary


def build_spillback_effect_table(stress_df: pd.DataFrame) -> pd.DataFrame:
    """Pair OFF vs ON (80% threshold) by (controller, scenario, seed) to show jam & teleport impact."""
    off_df = stress_df[~stress_df["spillback_enabled"]].set_index(["controller", "scenario", "seed"])
    on_df = stress_df[stress_df["spillback_enabled"]].set_index(["controller", "scenario", "seed"])
    common = sorted(
        set(off_df.index) & set(on_df.index),
        key=lambda k: (CONTROLLERS.index(k[0]), SCENARIOS.index(k[1]), k[2]),
    )
    rows: list[dict] = []
    for ctrl, sc, seed in common:
        off_r = off_df.loc[(ctrl, sc, seed)]
        on_r = on_df.loc[(ctrl, sc, seed)]
        rows.append(
            {
                "controller": ctrl,
                "scenario": sc,
                "seed": seed,
                "off_teleports": int(off_r["teleports"]),
                "on_teleports": int(on_r["teleports"]),
                "teleport_reduction": int(off_r["teleports"]) - int(on_r["teleports"]),
                "off_avg_queue": float(off_r["avg_queue_length"]),
                "on_avg_queue": float(on_r["avg_queue_length"]),
                "off_max_pending": int(off_r["max_waiting_to_enter"]),
                "on_max_pending": int(on_r["max_waiting_to_enter"]),
                "off_avg_wait_s": float(off_r["avg_waiting_time_s"]),
                "on_avg_wait_s": float(on_r["avg_waiting_time_s"]),
                "off_max_wait_s": float(off_r["max_waiting_time_s"]),
                "on_max_wait_s": float(on_r["max_waiting_time_s"]),
                "off_throughput_h": float(off_r["throughput_per_hour"]),
                "on_throughput_h": float(on_r["throughput_per_hour"]),
                "on_spillback_triggers": int(on_r["spillback_triggers"]),
                "on_spillback_blocked_s": int(on_r["spillback_blocked_s"]),
                "off_max_fullness_pct": float(off_r["max_downstream_fullness_pct"]),
                "on_max_fullness_pct": float(on_r["max_downstream_fullness_pct"]),
            }
        )
    return pd.DataFrame(rows)


def make_spillback_stress_chart(stress_summary_df: pd.DataFrame, out_path: Path) -> None:
    """Render 2x2 chart comparing Spillback OFF vs ON across all 4 controllers under bottleneck stress."""
    ctrls = [c for c in CONTROLLERS if c in set(stress_summary_df["controller"])]
    labels_short = {
        "fixed_time": "Fixed-Time",
        "coordinated_fixed_time": "Coord. FT",
        "max_pressure": "Max-Pressure",
        "actuated_dual_ring": "Actuated DR",
    }
    panels = [
        ("teleports", "Teleports (5-seed mean)", "Gridlock Teleports (0 = Clean)"),
        ("max_downstream_fullness_pct", "Peak Fullness (%)", "Peak Downstream Lane Fullness (%)"),
        ("avg_queue_length", "Stopped Cars", "Average Intersection Queue (J1+J2+J3)"),
        ("spillback_triggers", "Discrete Gate Triggers", "Spillback 80% Gate Triggers (ON Mode)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    x = list(range(len(ctrls)))
    width = 0.35

    for ax, (col, ylabel, title) in zip(axes.flat, panels):
        modes = [(True, "Spillback ON (80%)", "#1b7837")] if col == "spillback_triggers" else [
            (False, "Spillback OFF", "#d7191c"),
            (True, "Spillback ON (80%)", "#1b7837"),
        ]
        max_top = 1.0
        for idx, (enabled, lbl, color) in enumerate(modes):
            means, stds = [], []
            for ctrl in ctrls:
                sub = stress_summary_df[
                    (stress_summary_df["controller"] == ctrl)
                    & (stress_summary_df["spillback_enabled"] == enabled)
                ]
                means.append(float(sub[f"{col}_mean"].iloc[0]) if not sub.empty else 0.0)
                stds.append(float(sub[f"{col}_std"].iloc[0]) if not sub.empty else 0.0)
            offset = 0.0 if len(modes) == 1 else (idx - 0.5) * width
            w_bar = width * 1.4 if len(modes) == 1 else width
            xs = [pos + offset for pos in x]
            ax.bar(xs, means, w_bar, yerr=stds, capsize=3, label=lbl, color=color, edgecolor="black", linewidth=0.4)
            top = max([m + s for m, s in zip(means, stds)] + [1.0])
            max_top = max(max_top, top)
            for pos, m, s in zip(xs, means, stds):
                ax.text(pos, m + s + 0.02 * max_top, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
        if col == "max_downstream_fullness_pct":
            ax.axhline(80.0, color="black", linestyle="--", linewidth=1.1, label="80% threshold")
            max_top = max(max_top, 102.0)
        ax.set_ylim(0, 1.18 * max_top)
        ax.set_xticks(x)
        ax.set_xticklabels([labels_short[c] for c in ctrls])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=9.0)
    fig.suptitle(
        "Downstream Exit Bottleneck Stress Test (Val Morning 5 seeds | J3_to_E throttled t=300..2400s)",
        fontsize=12.5,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_startup_paired_vs_mp(startup_df: pd.DataFrame) -> pd.DataFrame:
    """Compare each controller vs Max-Pressure across each (startup_delay_s, scenario, seed)."""
    mp = startup_df[startup_df["controller"] == "max_pressure"].set_index(
        ["startup_delay_s", "scenario", "seed"]
    )
    rows: list[dict] = []
    for sd in sorted(startup_df["startup_delay_s"].unique()):
        for ctrl in [c for c in CONTROLLERS if c != "max_pressure"]:
            sub = startup_df[
                (startup_df["startup_delay_s"] == sd) & (startup_df["controller"] == ctrl)
            ].set_index(["startup_delay_s", "scenario", "seed"])
            common = set(sub.index) & set(mp.index)
            if not common:
                continue
            for sc in SCENARIOS:
                keys = [(sd, sc, seed) for (d, s, seed) in common if s == sc]
                if not keys:
                    continue
                ctrl_wins = 0
                mp_wins = 0
                diffs: list[float] = []
                ctrl_tel = 0
                mp_tel = 0
                for k in keys:
                    cr, mr = sub.loc[k], mp.loc[k]
                    ct, mt = int(cr["teleports"]), int(mr["teleports"])
                    ctrl_tel += ct
                    mp_tel += mt
                    diff = float(cr["avg_waiting_time_s"]) - float(mr["avg_waiting_time_s"])
                    diffs.append(diff)
                    if ct == 0 and mt > 0:
                        ctrl_wins += 1
                    elif mt == 0 and ct > 0:
                        mp_wins += 1
                    elif ct == 0 and mt == 0:
                        if diff < 0:
                            ctrl_wins += 1
                        elif diff > 0:
                            mp_wins += 1
                rows.append(
                    {
                        "startup_delay_s": float(sd),
                        "controller": ctrl,
                        "scenario": sc,
                        "seeds": len(keys),
                        "ctrl_wins_vs_mp": ctrl_wins,
                        "mp_wins": mp_wins,
                        "wait_diff_ctrl_minus_mp_s": round(sum(diffs) / len(diffs), 2),
                        "ctrl_teleports_total": ctrl_tel,
                        "mp_teleports_total": mp_tel,
                    }
                )
    return pd.DataFrame(rows)


def build_countdown_comparison(
    all_df: pd.DataFrame,
    base_delays: list[float],
    reduction_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare countdown-enabled (-25%) static controllers vs full-delay dynamic controllers."""
    rows: list[dict] = []
    for base_d in base_delays:
        cd_delay = round(float(base_d) * (1.0 - float(reduction_frac)), 2)
        for ctrl in CONTROLLERS:
            can_countdown = ctrl in ("fixed_time", "coordinated_fixed_time")
            eff_d = cd_delay if can_countdown else float(base_d)
            sub = all_df[
                (all_df["controller"] == ctrl) & ((all_df["startup_delay_s"] - eff_d).abs() < 1e-6)
            ]
            for sc in SCENARIOS:
                ssub = sub[sub["scenario"] == sc]
                if ssub.empty:
                    continue
                for r in ssub.to_dict("records"):
                    r_copy = dict(r)
                    r_copy["base_startup_delay_s"] = float(base_d)
                    r_copy["countdown_active"] = bool(can_countdown)
                    r_copy["effective_startup_delay_s"] = float(eff_d)
                    rows.append(r_copy)
    cd_df = pd.DataFrame(rows)
    if cd_df.empty:
        return cd_df, pd.DataFrame()
    sum_df = build_summary(
        cd_df, extra_group_cols=["base_startup_delay_s", "countdown_active", "effective_startup_delay_s"]
    )
    return cd_df, sum_df


def build_calibrated_paired_table(all_df: pd.DataFrame) -> pd.DataFrame:
    """Compare each (controller, countdown_active) paired seed-by-seed against Actuated Dual-Ring."""
    act = all_df[
        (all_df["controller"] == "actuated_dual_ring") & (~all_df["countdown_active"])
    ].set_index(["scenario", "seed"])
    rows: list[dict] = []
    for cd_flag in (False, True):
        for ctrl in CONTROLLERS:
            sub = all_df[
                (all_df["controller"] == ctrl) & (all_df["countdown_active"] == cd_flag)
            ]
            if sub.empty:
                continue
            sub_idx = sub.set_index(["scenario", "seed"])
            for sc in SCENARIOS:
                keys = [(sc, s) for (s_c, s) in sub_idx.index if s_c == sc and (sc, s) in act.index]
                if not keys:
                    continue
                wins_vs_act, act_wins = 0, 0
                diffs = []
                for k in keys:
                    r_c, r_a = sub_idx.loc[k], act.loc[k]
                    diff = float(r_c["avg_waiting_time_s"]) - float(r_a["avg_waiting_time_s"])
                    diffs.append(diff)
                    c_ok = (int(r_c["teleports"]) == 0) and (not bool(r_c["collapsed"]))
                    a_ok = (int(r_a["teleports"]) == 0) and (not bool(r_a["collapsed"]))
                    if c_ok and not a_ok:
                        wins_vs_act += 1
                    elif a_ok and not c_ok:
                        act_wins += 1
                    elif c_ok and a_ok:
                        if diff < 0:
                            wins_vs_act += 1
                        elif diff > 0:
                            act_wins += 1
                sc_sub = sub[sub["scenario"] == sc]
                rows.append(
                    {
                        "controller": ctrl,
                        "countdown_active": cd_flag,
                        "scenario": sc,
                        "seeds": len(keys),
                        "ctrl_wins_vs_actuated": wins_vs_act,
                        "actuated_wins": act_wins,
                        "wait_diff_minus_actuated_s": round(sum(diffs) / len(diffs), 2),
                        "ctrl_collapsed_runs": int(sc_sub["collapsed"].sum()),
                        "ctrl_teleports_total": int(sc_sub["teleports"].sum()),
                    }
                )
    return pd.DataFrame(rows)


def _paired_against_refs(
    target_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    refs: list[tuple[str, bool, str]],
    cd_col: str,
    wins_col: str,
    diff_col: str,
    res_diff_col: str,
    col_col: str,
    tel_col: str,
) -> list[dict]:
    """Build seed-by-seed paired comparisons across scenarios and countdown settings."""
    rows: list[dict] = []
    for cd_flag in (False, True):
        t_sub = target_df[target_df["countdown_active"] == cd_flag].set_index(["scenario", "seed"])
        if t_sub.empty:
            continue
        for ref_ctrl, ref_cd, ref_label in refs:
            r_sub = ref_df[
                (ref_df["controller"] == ref_ctrl) & (ref_df["countdown_active"] == ref_cd)
            ].set_index(["scenario", "seed"])
            for sc in SCENARIOS:
                keys = [k for k in t_sub.index if k[0] == sc and k in r_sub.index]
                if not keys:
                    continue
                t_wins, r_wins, diffs, res_diffs = 0, 0, [], []
                for k in keys:
                    rt, rr = t_sub.loc[k], r_sub.loc[k]
                    diff = float(rt["avg_waiting_time_s"]) - float(rr["avg_waiting_time_s"])
                    diffs.append(diff)
                    res_diffs.append(
                        float(rt["residual_queue_after_green_mean"]) - float(rr["residual_queue_after_green_mean"])
                    )
                    t_ok = (int(rt["teleports"]) == 0) and (not bool(rt["collapsed"]))
                    r_ok = (int(rr["teleports"]) == 0) and (not bool(rr["collapsed"]))
                    if t_ok and not r_ok:
                        t_wins += 1
                    elif r_ok and not t_ok:
                        r_wins += 1
                    elif t_ok and r_ok:
                        if diff < 0:
                            t_wins += 1
                        elif diff > 0:
                            r_wins += 1
                t_only = t_sub.loc[[k for k in keys]]
                rows.append(
                    {
                        cd_col: bool(cd_flag),
                        "vs_baseline": ref_label,
                        "scenario": sc,
                        "seeds": len(keys),
                        wins_col: t_wins,
                        "baseline_wins": r_wins,
                        diff_col: round(sum(diffs) / len(diffs), 2),
                        res_diff_col: round(sum(res_diffs) / len(res_diffs), 3),
                        col_col: int(t_only["collapsed"].sum()),
                        tel_col: int(t_only["teleports"].sum()),
                    }
                )
    return rows


def build_scats_paired_table(scats_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    """Compare SCATS (No CD and CD) seed-by-seed against Actuated DR, Coord FT (CD), and Max-Pressure."""
    refs = [
        ("actuated_dual_ring", False, "actuated_dual_ring"),
        ("coordinated_fixed_time", True, "coordinated_fixed_time_cd"),
        ("max_pressure", False, "max_pressure"),
    ]
    return pd.DataFrame(
        _paired_against_refs(
            scats_df,
            ref_df,
            refs=refs,
            cd_col="scats_countdown",
            wins_col="scats_wins",
            diff_col="wait_diff_scats_minus_ref_s",
            res_diff_col="resq_diff_scats_minus_ref",
            col_col="scats_collapsed_runs",
            tel_col="scats_teleports_total",
        )
    )


def select_best_actuated_tuning(
    tune_df: pd.DataFrame,
    default_ext: float = 2.5,
    default_gap: float = 3.5,
) -> pd.DataFrame:
    """Rank (act_extension_s, act_max_gap_s) candidates requiring 0 collapses, 0 teleports, and 0 violations."""
    rows: list[dict] = []
    for (ext_s, gap_s), sub in tune_df.groupby(["act_extension_s", "act_max_gap_s"]):
        sc_waits = {sc: float(sub[sub["scenario"] == sc]["avg_waiting_time_s"].mean()) for sc in SCENARIOS if not sub[sub["scenario"] == sc].empty}
        sc_resq = {sc: float(sub[sub["scenario"] == sc]["residual_queue_after_green_mean"].mean()) for sc in SCENARIOS if not sub[sub["scenario"] == sc].empty}
        cols = int(sub["collapsed"].sum())
        tel = int(sub["teleports"].sum())
        viol = int(sub["safety_violations"].sum())
        eligible = (cols == 0) and (tel == 0) and (viol == 0)
        overall_wait = round(sum(sc_waits.values()) / max(1, len(sc_waits)), 3)
        rows.append(
            {
                "act_extension_s": float(ext_s),
                "act_max_gap_s": float(gap_s),
                "eligible": eligible,
                "overall_avg_wait_s": overall_wait,
                "morning_avg_wait_s": round(sc_waits.get("morning", float("nan")), 2),
                "evening_avg_wait_s": round(sc_waits.get("evening", float("nan")), 2),
                "offpeak_avg_wait_s": round(sc_waits.get("offpeak", float("nan")), 2),
                "overall_max_wait_s": round(float(sub["max_waiting_time_s"].mean()), 2),
                "res_q_mean": round(sum(sc_resq.values()) / max(1, len(sc_resq)), 4),
                "res_q_worst_max": int(sub["residual_queue_after_green_max"].max()),
                "throughput_pct_mean": round(float(sub["throughput_pct_demand"].mean()), 2),
                "avg_green_s": round(float(sub["avg_green_length_s"].mean()), 2),
                "gap_outs_mean": round(float(sub["gap_outs"].mean()), 1),
                "collapsed_runs": cols,
                "teleports_total": tel,
                "violations_total": viol,
                "total_runs": len(sub),
                "selected": False,
            }
        )
    sel_df = pd.DataFrame(rows)
    if sel_df.empty:
        return sel_df
    # Prefer eligible, lowest overall_avg_wait_s, then lower max_wait, and break exact 1s-grid ties toward current default.
    elig = sel_df[sel_df["eligible"]].copy()
    if not elig.empty:
        elig["is_non_default"] = [
            0 if (abs(r.act_extension_s - default_ext) < 1e-6 and abs(r.act_max_gap_s - default_gap) < 1e-6) else 1
            for r in elig.itertuples(index=False)
        ]
        winner = elig.sort_values(
            ["overall_avg_wait_s", "overall_max_wait_s", "is_non_default", "act_extension_s", "act_max_gap_s"]
        ).iloc[0]
        win_mask = (
            (sel_df["act_extension_s"] == winner["act_extension_s"])
            & (sel_df["act_max_gap_s"] == winner["act_max_gap_s"])
        )
        sel_df.loc[win_mask, "selected"] = True
    return sel_df.sort_values(
        ["eligible", "overall_avg_wait_s", "act_extension_s", "act_max_gap_s"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)


def make_actuated_tuning_heatmap(tune_summary_df: pd.DataFrame, sel_df: pd.DataFrame, out_path: Path) -> None:
    """Plot extension x gap average waiting time heatmaps across all 3 scenarios + overall mean."""
    exts = sorted(tune_summary_df["act_extension_s"].unique())
    gaps = sorted(tune_summary_df["act_max_gap_s"].unique())
    panels = list(SCENARIOS) + ["overall"]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    winner_row = sel_df[sel_df["selected"]]
    win_key = (
        (float(winner_row["act_extension_s"].iloc[0]), float(winner_row["act_max_gap_s"].iloc[0]))
        if not winner_row.empty
        else None
    )
    for ax, panel in zip(axes, panels):
        grid = []
        for e in exts:
            row_vals = []
            for g in gaps:
                if panel == "overall":
                    sub = sel_df[(sel_df["act_extension_s"] == e) & (sel_df["act_max_gap_s"] == g)]
                    row_vals.append(float(sub["overall_avg_wait_s"].iloc[0]) if not sub.empty else float("nan"))
                else:
                    sub = tune_summary_df[
                        (tune_summary_df["act_extension_s"] == e)
                        & (tune_summary_df["act_max_gap_s"] == g)
                        & (tune_summary_df["scenario"] == panel)
                    ]
                    row_vals.append(float(sub["avg_waiting_time_s_mean"].iloc[0]) if not sub.empty else float("nan"))
            grid.append(row_vals)
        im = ax.imshow(grid, cmap="YlGnBu", aspect="auto")
        for i, e in enumerate(exts):
            for j, g in enumerate(gaps):
                val = grid[i][j]
                is_win = win_key == (float(e), float(g))
                lbl = f"{val:.2f}s*" if is_win else f"{val:.2f}s"
                ax.text(j, i, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold" if is_win else "normal", color="black")
        ax.set_xticks(range(len(gaps))); ax.set_xticklabels([f"{g:.1f}s" for g in gaps])
        ax.set_yticks(range(len(exts))); ax.set_yticklabels([f"{e:.1f}s" for e in exts])
        ax.set_xlabel("Max Gap (s)"); ax.set_ylabel("Extension (s)")
        ax.set_title("Overall 3-Scenario Mean" if panel == "overall" else f"{panel.capitalize()} Avg Wait")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Actuated Dual-Ring Grid Tuning: Extension (s) x Max Gap (s) | Val Seeds 501-905 (* = Selected)", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_countdown_comparison_grid(
    summary_df: pd.DataFrame,
    series: list[tuple[str, bool, str, str]],
    xticks: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Render shared 2x3 Avg Wait & Throughput % Demand comparison grid across scenarios."""
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.5), squeeze=False)
    for c_i, sc in enumerate(SCENARIOS):
        ax_w, ax_t = axes[0, c_i], axes[1, c_i]
        w_vals, w_errs, t_vals, t_errs, colors, col_flags = [], [], [], [], [], []
        for ctrl, is_cd, _lbl, col in series:
            row = summary_df[
                (summary_df["controller"] == ctrl)
                & (summary_df["countdown_active"] == is_cd)
                & (summary_df["scenario"] == sc)
            ]
            if row.empty:
                w_vals.append(0.0); w_errs.append(0.0); t_vals.append(0.0); t_errs.append(0.0)
                col_flags.append(0)
            else:
                w_vals.append(float(row["avg_waiting_time_s_mean"].iloc[0]))
                w_errs.append(float(row["avg_waiting_time_s_std"].iloc[0]))
                t_vals.append(float(row["throughput_pct_demand_mean"].iloc[0]))
                t_errs.append(float(row["throughput_pct_demand_std"].iloc[0]))
                col_flags.append(int(row.get("collapsed_runs", pd.Series([0])).iloc[0]))
            colors.append(col)

        xs = list(range(len(series)))
        bars_w = ax_w.bar(xs, w_vals, 0.66, yerr=w_errs, capsize=3, color=colors, edgecolor="black", linewidth=0.5)
        for bar, cf in zip(bars_w, col_flags):
            if cf > 0:
                bar.set_hatch("//"); bar.set_edgecolor("#b2182b"); bar.set_linewidth(1.3)
        top_w = max([v + e for v, e in zip(w_vals, w_errs)] + [10.0])
        for xv, v, e, cf in zip(xs, w_vals, w_errs, col_flags):
            tag = f"{v:.1f}\n(COL {cf}/5)" if cf > 0 else f"{v:.1f}"
            ax_w.text(xv, v + e + 0.02 * top_w, tag, ha="center", va="bottom", fontsize=7.5, fontweight="bold" if cf > 0 else "normal")
        ax_w.set_ylim(0, 1.24 * top_w)
        ax_w.set_xticks(xs); ax_w.set_xticklabels(xticks, fontsize=8.0)
        ax_w.set_ylabel("Average Waiting Time (s)")
        ax_w.set_title(f"{sc.capitalize()} — Avg Wait")
        ax_w.grid(axis="y", linestyle="--", alpha=0.4)

        bars_t = ax_t.bar(xs, t_vals, 0.66, yerr=t_errs, capsize=3, color=colors, edgecolor="black", linewidth=0.5)
        for bar, cf in zip(bars_t, col_flags):
            if cf > 0:
                bar.set_hatch("//"); bar.set_edgecolor("#b2182b"); bar.set_linewidth(1.3)
        ax_t.axhline(95.0, color="#b2182b", linestyle="--", linewidth=1.2)
        for xv, v, e in zip(xs, t_vals, t_errs):
            ax_t.text(xv, v + e + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax_t.set_ylim(0, 114.0)
        ax_t.set_xticks(xs); ax_t.set_xticklabels(xticks, fontsize=8.0)
        ax_t.set_ylabel("Throughput (% of Demand)")
        ax_t.set_title(f"{sc.capitalize()} — Throughput vs Demand")
        ax_t.grid(axis="y", linestyle="--", alpha=0.4)

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=col, edgecolor="black", label=lbl) for _, _, lbl, col in series]
    fig.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=8.5)
    fig.suptitle(title, fontsize=12.0, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_committed_green_paired_table(cg_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    """Compare Committed-Green (No CD and Countdown) seed-by-seed vs Actuated DR, Coord FT (CD), SCATS (CD), and NoCD vs CD."""
    refs = [
        ("actuated_dual_ring", False, "actuated_dual_ring"),
        ("coordinated_fixed_time", True, "coordinated_fixed_time_cd"),
        ("scats", True, "scats_cd"),
        ("max_pressure", False, "max_pressure"),
    ]
    rows = _paired_against_refs(
        cg_df,
        ref_df,
        refs=refs,
        cd_col="committed_countdown",
        wins_col="cg_wins",
        diff_col="wait_diff_cg_minus_ref_s",
        res_diff_col="resq_diff_cg_minus_ref",
        col_col="cg_collapsed_runs",
        tel_col="cg_teleports_total",
    )
    # Direct paired effect of Countdown start-up within Committed-Green (CD minus No CD).
    no_cd_ref = cg_df[~cg_df["countdown_active"]].assign(controller="committed_green_no_cd", countdown_active=False)
    yes_cd = cg_df[cg_df["countdown_active"]].copy()
    rows.extend(
        _paired_against_refs(
            yes_cd,
            no_cd_ref,
            refs=[("committed_green_no_cd", False, "committed_green_no_cd")],
            cd_col="committed_countdown",
            wins_col="cg_wins",
            diff_col="wait_diff_cg_minus_ref_s",
            res_diff_col="resq_diff_cg_minus_ref",
            col_col="cg_collapsed_runs",
            tel_col="cg_teleports_total",
        )
    )
    return pd.DataFrame(rows)


def make_committed_green_chart(combined_sum_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Committed-Green (No CD & Countdown) vs Actuated DR, Coord FT (CD), and SCATS (CD)."""
    series = [
        ("actuated_dual_ring", False, "Actuated DR (2.0/3.0)", "#2b83ba"),
        ("committed_green", True, "Committed Green (CD)", "#d95f02"),
        ("committed_green", False, "Committed Green (No CD)", "#fdae6b"),
        ("coordinated_fixed_time", True, "Coord FT (CD)", "#7570b3"),
        ("scats", True, "SCATS (CD)", "#54278f"),
    ]
    xticks = ["Act\nDR", "Comm\nCD", "Comm\nNoCD", "CFT\nCD", "SCATS\nCD"]
    _plot_countdown_comparison_grid(
        combined_sum_df,
        series,
        xticks,
        "Committed-Green (4s + 2s/car, No CD & Countdown) vs Actuated Dual-Ring | Val Seeds 501-905",
        out_path,
    )


def build_coordinated_actuated_paired_table(ca_df: pd.DataFrame, ref_df: pd.DataFrame, stage_d_df: pd.DataFrame) -> pd.DataFrame:
    """Compare Coordinated-Actuated seed-by-seed vs Actuated DR, Stage D, Coord FT (CD), and SCATS (CD)."""
    refs = [
        ("actuated_dual_ring", False, "actuated_dual_ring"),
        ("coordinated_fixed_time", True, "coordinated_fixed_time_cd"),
        ("scats", True, "scats_cd"),
    ]
    rows = _paired_against_refs(
        ca_df,
        ref_df,
        refs=refs,
        cd_col="countdown_active",
        wins_col="ca_wins",
        diff_col="wait_diff_ca_minus_ref_s",
        res_diff_col="resq_diff_ca_minus_ref",
        col_col="ca_collapsed_runs",
        tel_col="ca_teleports_total",
    )
    if not stage_d_df.empty:
        ca_idx = ca_df.set_index(["scenario", "seed"])
        for sc in SCENARIOS:
            sd_sc = stage_d_df[stage_d_df["scenario"] == sc]
            if sd_sc.empty:
                continue
            diffs, res_diffs, wins, losses = [], [], 0, 0
            per_sd_diffs = {}
            for r in sd_sc.itertuples(index=False):
                k = (r.scenario, r.seed)
                if k not in ca_idx.index:
                    continue
                rc = ca_idx.loc[k]
                dw = float(rc["avg_waiting_time_s"]) - float(r.avg_waiting_time_s)
                dr = float(rc["residual_queue_after_green_mean"]) - float(r.residual_queue_after_green_mean)
                diffs.append(dw)
                res_diffs.append(dr)
                per_sd_diffs.setdefault(int(r.train_seed), []).append(dw)
                if dw < 0:
                    wins += 1
                elif dw > 0:
                    losses += 1
            if diffs:
                ca_only = ca_df[ca_df["scenario"] == sc]
                rows.append(
                    {
                        "countdown_active": False,
                        "vs_baseline": "stage_d",
                        "scenario": sc,
                        "seeds": len(diffs),
                        "ca_wins": wins,
                        "baseline_wins": losses,
                        "wait_diff_ca_minus_ref_s": round(sum(diffs) / len(diffs), 2),
                        "resq_diff_ca_minus_ref": round(sum(res_diffs) / len(res_diffs), 3),
                        "ca_collapsed_runs": int(ca_only["collapsed"].sum()),
                        "ca_teleports_total": int(ca_only["teleports"].sum()),
                    }
                )
    return pd.DataFrame(rows)


def make_coordinated_actuated_chart(combined_sum_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Coordinated-Actuated vs Actuated DR, Stage D, Coord FT (CD), and SCATS (CD)."""
    series = [
        ("actuated_dual_ring", False, "Actuated DR", "#2b83ba"),
        ("coordinated_actuated", False, "Coord-Actuated", "#e66101"),
        ("stage_d", False, "Stage D (3 runs)", "#1b7837"),
        ("coordinated_fixed_time", True, "Coord FT (CD)", "#7570b3"),
        ("scats", True, "SCATS (CD)", "#54278f"),
    ]
    xticks = ["Act\nDR", "Coord\nAct", "Stage\nD", "CFT\nCD", "SCATS\nCD"]
    _plot_countdown_comparison_grid(
        combined_sum_df,
        series,
        xticks,
        "Coordinated-Actuated vs Actuated Dual-Ring & Stage D | Val Seeds 501-905",
        out_path,
    )


def make_scats_comparison_chart(combined_sum_df: pd.DataFrame, out_path: Path) -> None:
    """Plot SCATS (No CD and Countdown) vs official calibrated baselines on val seeds."""
    mp_mg = _resolve_ctrl_min_green(combined_sum_df, "max_pressure", default=12)
    series = [
        ("actuated_dual_ring", False, "Actuated DR", "#2b83ba"),
        ("coordinated_fixed_time", True, "Coord FT (CD)", "#e6550d"),
        ("scats", True, "SCATS (CD)", "#54278f"),
        ("scats", False, "SCATS (No CD)", "#9e9ac8"),
        ("max_pressure", False, f"Max-Pressure ({mp_mg}s)", "#1b7837"),
        ("fixed_time", True, "Fixed-Time (CD)", "#636363"),
    ]
    xticks = ["Act\nDR", "CFT\nCD", "SCATS\nCD", "SCATS\nNoCD", f"MP\n{mp_mg}s", "FT\nCD"]
    _plot_countdown_comparison_grid(
        combined_sum_df,
        series,
        xticks,
        "SCATS Rule-Based Cycle Controller (No Countdown & Countdown) vs Calibrated Baselines | Val Seeds 501-905",
        out_path,
    )


def make_calibrated_countdown_chart(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Avg Wait & Throughput % Demand across all 4 controllers (no countdown vs Bangkok countdown)."""
    mp_mg = _resolve_ctrl_min_green(summary_df, "max_pressure", default=8)
    series = [
        ("fixed_time", False, "FT (No CD)", "#bdbdbd"),
        ("fixed_time", True, "FT (Countdown)", "#636363"),
        ("coordinated_fixed_time", False, "Coord FT (No CD)", "#fdae6b"),
        ("coordinated_fixed_time", True, "Coord FT (Countdown)", "#e6550d"),
        ("actuated_dual_ring", False, "Actuated DR (Dynamic, minG=8s)", "#2b83ba"),
        ("max_pressure", False, f"Max-Pressure (Dynamic, minG={mp_mg}s)", "#1b7837"),
    ]
    xticks = ["FT", "FT\nCD", "CFT", "CFT\nCD", "Act\nDR", f"MP\n{mp_mg}s"]
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.6), squeeze=False)
    for c_i, sc in enumerate(SCENARIOS):
        ax_w = axes[0, c_i]
        ax_t = axes[1, c_i]
        w_vals, w_errs, t_vals, t_errs, colors, col_flags = [], [], [], [], [], []
        for ctrl, is_cd, _lbl, col in series:
            row = summary_df[
                (summary_df["controller"] == ctrl)
                & (summary_df["countdown_active"] == is_cd)
                & (summary_df["scenario"] == sc)
            ]
            if row.empty:
                w_vals.append(0.0); w_errs.append(0.0); t_vals.append(0.0); t_errs.append(0.0)
                col_flags.append(0)
            else:
                w_vals.append(float(row["avg_waiting_time_s_mean"].iloc[0]))
                w_errs.append(float(row["avg_waiting_time_s_std"].iloc[0]))
                t_vals.append(float(row["throughput_pct_demand_mean"].iloc[0]))
                t_errs.append(float(row["throughput_pct_demand_std"].iloc[0]))
                col_flags.append(int(row.get("collapsed_runs", pd.Series([0])).iloc[0]))
            colors.append(col)

        xs = list(range(len(series)))
        bars_w = ax_w.bar(xs, w_vals, 0.68, yerr=w_errs, capsize=3, color=colors, edgecolor="black", linewidth=0.5)
        for bar, cf in zip(bars_w, col_flags):
            if cf > 0:
                bar.set_hatch("//")
                bar.set_edgecolor("#b2182b")
                bar.set_linewidth(1.3)
        top_w = max([v + e for v, e in zip(w_vals, w_errs)] + [10.0])
        for xv, v, e, cf in zip(xs, w_vals, w_errs, col_flags):
            tag = f"{v:.1f}\n(COL {cf}/5)" if cf > 0 else f"{v:.1f}"
            ax_w.text(xv, v + e + 0.02 * top_w, tag, ha="center", va="bottom", fontsize=7.3, fontweight="bold" if cf > 0 else "normal")
        ax_w.set_ylim(0, 1.24 * top_w)
        ax_w.set_xticks(xs)
        ax_w.set_xticklabels(xticks, fontsize=8)
        ax_w.set_ylabel("Average Waiting Time (s)")
        ax_w.set_title(f"{sc.capitalize()} — Avg Wait (Hatched = Collapsed)")
        ax_w.grid(axis="y", linestyle="--", alpha=0.4)

        bars_t = ax_t.bar(xs, t_vals, 0.68, yerr=t_errs, capsize=3, color=colors, edgecolor="black", linewidth=0.5)
        for bar, cf in zip(bars_t, col_flags):
            if cf > 0:
                bar.set_hatch("//")
                bar.set_edgecolor("#b2182b")
                bar.set_linewidth(1.3)
        ax_t.axhline(95.0, color="#b2182b", linestyle="--", linewidth=1.2, label="95% Collapse Threshold")
        for xv, v, e in zip(xs, t_vals, t_errs):
            ax_t.text(xv, v + e + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3)
        ax_t.set_ylim(0, 114.0)
        ax_t.set_xticks(xs)
        ax_t.set_xticklabels(xticks, fontsize=8)
        ax_t.set_ylabel("Throughput (% of Demand)")
        ax_t.set_title(f"{sc.capitalize()} — Throughput vs Demand")
        ax_t.grid(axis="y", linestyle="--", alpha=0.4)

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=col, edgecolor="black", label=lbl) for _, _, lbl, col in series]
    fig.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=8.5)
    fig.suptitle(
        "Calibrated Realistic Default (L1~4.2s, h~2.0s): No Countdown vs Bangkok Countdown (L1~2.9s) | Val Seeds 501-905",
        fontsize=12.0,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def select_best_mp_min_green(mp_df: pd.DataFrame, candidates: list[int]) -> pd.DataFrame:
    """Rank Max-Pressure min_green settings on validation results (0 collapses, lowest avg wait)."""
    rows: list[dict] = []
    for mg_val in sorted({int(x) for x in mp_df["min_green_s"].unique()}):
        sub = mp_df[mp_df["min_green_s"] == mg_val]
        sc_waits = {
            sc: round(float(sub[sub["scenario"] == sc]["avg_waiting_time_s"].mean()), 2)
            for sc in SCENARIOS
            if not sub[sub["scenario"] == sc].empty
        }
        cols = int(sub["collapsed"].sum())
        tels = int(sub["teleports"].sum())
        viols = int(sub["safety_violations"].sum())
        is_candidate = mg_val in candidates
        eligible = is_candidate and (cols == 0) and (tels == 0) and (viols == 0)
        rows.append(
            {
                "min_green_s": mg_val,
                "role": "candidate" if is_candidate else "reference",
                "runs": len(sub),
                "collapsed_runs": cols,
                "teleports_total": tels,
                "safety_violations_total": viols,
                "eligible": eligible,
                "overall_avg_wait_s": round(float(sub["avg_waiting_time_s"].mean()), 2),
                "morning_avg_wait_s": sc_waits.get("morning", float("nan")),
                "evening_avg_wait_s": sc_waits.get("evening", float("nan")),
                "offpeak_avg_wait_s": sc_waits.get("offpeak", float("nan")),
                "worst_max_wait_s": round(float(sub["max_waiting_time_s"].max()), 1),
                "min_throughput_pct_demand": round(float(sub["throughput_pct_demand"].min()), 2),
                "avg_green_length_s": round(float(sub["avg_green_length_s"].mean()), 2),
                "cars_served_per_green": round(float(sub["cars_served_per_green"].mean()), 2),
                "guard_overrides_mean": round(float(sub["guard_overrides"].mean()), 2),
                "selected": False,
            }
        )
    sel_df = pd.DataFrame(rows)
    eligible_df = sel_df[sel_df["eligible"]]
    if not eligible_df.empty:
        best_idx = int(eligible_df["overall_avg_wait_s"].idxmin())
        sel_df.loc[best_idx, "selected"] = True
    return sel_df


def make_mp_min_green_chart(summary_df: pd.DataFrame, selection_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Max-Pressure validation sweep across min_green = 8 (ref), 10, 12, 15 s."""
    sel_map = {int(r["min_green_s"]): bool(r["selected"]) for _, r in selection_df.iterrows()}
    mg_vals = sorted(int(v) for v in summary_df["min_green_s"].unique())
    palette = {8: "#d73027", 10: "#1b7837", 12: "#2b83ba", 15: "#762a83"}

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), squeeze=False)
    xs = list(range(len(mg_vals)))
    tick_labels = [
        f"{mg}s\n(BEST)" if sel_map.get(mg, False) else (f"{mg}s\n(Ref)" if mg == 8 else f"{mg}s")
        for mg in mg_vals
    ]

    for c_i, sc in enumerate(SCENARIOS):
        ax_w, ax_t = axes[0, c_i], axes[1, c_i]
        w_m, w_s, t_m, t_s, cols, bar_colors = [], [], [], [], [], []
        for mg in mg_vals:
            row = summary_df[(summary_df["min_green_s"] == mg) & (summary_df["scenario"] == sc)]
            w_m.append(float(row["avg_waiting_time_s_mean"].iloc[0]))
            w_s.append(float(row["avg_waiting_time_s_std"].iloc[0]))
            t_m.append(float(row["throughput_pct_demand_mean"].iloc[0]))
            t_s.append(float(row["throughput_pct_demand_std"].iloc[0]))
            cols.append(int(row["collapsed_runs"].iloc[0]))
            bar_colors.append(palette.get(mg, "#636363"))

        bars_w = ax_w.bar(xs, w_m, 0.58, yerr=w_s, capsize=3, color=bar_colors, edgecolor="black", linewidth=0.6)
        top_w = max(m + s for m, s in zip(w_m, w_s))
        for idx, (bar, cf, mg) in enumerate(zip(bars_w, cols, mg_vals)):
            if cf > 0:
                bar.set_hatch("//")
                bar.set_edgecolor("#b2182b")
                bar.set_linewidth(1.5)
            elif sel_map.get(mg, False):
                bar.set_linewidth(1.8)
            tag = f"{w_m[idx]:.1f}\n(COL {cf}/5)" if cf > 0 else f"{w_m[idx]:.1f}"
            ax_w.text(xs[idx], w_m[idx] + w_s[idx] + 0.02 * top_w, tag, ha="center", va="bottom", fontsize=8.0, fontweight="bold" if (cf > 0 or sel_map.get(mg, False)) else "normal")
        ax_w.set_ylim(0, 1.24 * top_w)
        ax_w.set_xticks(xs)
        ax_w.set_xticklabels(tick_labels, fontsize=8.5)
        ax_w.set_ylabel("Average Waiting Time (s)")
        ax_w.set_title(f"{sc.capitalize()} — Avg Wait (Hatched = Collapsed)")
        ax_w.grid(axis="y", linestyle="--", alpha=0.4)

        bars_t = ax_t.bar(xs, t_m, 0.58, yerr=t_s, capsize=3, color=bar_colors, edgecolor="black", linewidth=0.6)
        for bar, cf in zip(bars_t, cols):
            if cf > 0:
                bar.set_hatch("//")
                bar.set_edgecolor("#b2182b")
                bar.set_linewidth(1.5)
        ax_t.axhline(95.0, color="#b2182b", linestyle="--", linewidth=1.2)
        for idx in range(len(mg_vals)):
            ax_t.text(xs[idx], t_m[idx] + t_s[idx] + 1.0, f"{t_m[idx]:.1f}%", ha="center", va="bottom", fontsize=8.0)
        ax_t.set_ylim(85.0, 108.0)
        ax_t.set_xticks(xs)
        ax_t.set_xticklabels(tick_labels, fontsize=8.5)
        ax_t.set_ylabel("Throughput (% of Demand)")
        ax_t.set_title(f"{sc.capitalize()} — Throughput vs Demand")
        ax_t.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Max-Pressure Min-Green Calibration on Calibrated Drivers (Val Seeds 501-905 | maxG=60s, Y=4s, AR=2s)",
        fontsize=12.5,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run baseline evaluations (--dual-ring-val, --mp-min-green-sweep, --spillback-stress, or --calibrated-countdown)."""
    parser = argparse.ArgumentParser(description="Run baseline traffic signal evaluations.")
    parser.add_argument("--dual-ring-val", action="store_true", help="Run baselines on calibrated validation seeds only.")
    parser.add_argument(
        "--mp-min-green-sweep",
        action="store_true",
        help="Re-run Max-Pressure with min_green in config candidates (10, 12, 15 s) vs 8 s reference on val seeds.",
    )
    parser.add_argument("--spillback-stress", action="store_true", help="Run bottleneck OFF vs ON stress test on val seeds.")
    parser.add_argument(
        "--startup-delay-study",
        "--calibrated-countdown",
        dest="calibrated_countdown",
        action="store_true",
        help="Run calibrated no-countdown vs Bangkok countdown comparison on val seeds.",
    )
    parser.add_argument(
        "--actuated-tune",
        action="store_true",
        help="Tune Actuated Dual-Ring green_extension_s x max_gap_s grid on validation seeds.",
    )
    parser.add_argument(
        "--scats-val",
        action="store_true",
        help="Run SCATS-style rule-based cycle controller (No CD and Countdown) on calibrated validation seeds.",
    )
    parser.add_argument(
        "--committed-green-val",
        action="store_true",
        help="Run Committed-Green rule-based countdown test (4s + 2s/car, No CD and CD) on calibrated val seeds.",
    )
    parser.add_argument(
        "--coordinated-actuated-val",
        action="store_true",
        help="Run Coordinated-Actuated Dual-Ring (DS 85-95%, 500m/speed offsets) on calibrated val seeds.",
    )
    parser.add_argument("--controllers", nargs="+", default=None, choices=ALL_CONTROLLERS)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--max-greens", nargs="+", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()

    cfg = load_config()
    cached_base_df = pd.DataFrame()
    if args.calibrated_countdown:
        sd_cfg = cfg["startup_delay_study"]
        controllers = args.controllers or CONTROLLERS
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_greens = args.max_greens or [int(cfg["signal_timings"]["max_green"])]
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / sd_cfg["results_dir"]
        default_sd = float(cfg["demand"]["vehicle_type"]["startup_delay"])

        val_runs_path = ROOT / cfg["baselines"]["dual_ring_val_results_dir"] / "val_runs.csv"
        if val_runs_path.exists():
            vdf = pd.read_csv(val_runs_path)
            if {"collapsed", "residual_queue_after_green_mean", "countdown_active", "startup_delay_s"} <= set(vdf.columns):
                sub0 = vdf[
                    (vdf["controller"].isin(controllers))
                    & (vdf["scenario"].isin(scenarios))
                    & (vdf["seed"].isin(seeds))
                    & (vdf["max_green_s"].isin(max_greens))
                    & (~vdf["countdown_active"])
                    & ((vdf["startup_delay_s"] - default_sd).abs() < 1e-6)
                ]
                if len(sub0) == len(controllers) * len(scenarios) * len(seeds) * len(max_greens):
                    cached_base_df = sub0.copy()

        tasks = []
        if cached_base_df.empty:
            tasks.extend(
                (mg, ctrl, sc, seed, str(route_dir), True, False, None, None, False)
                for mg in max_greens
                for sc in scenarios
                for seed in seeds
                for ctrl in controllers
            )
        tasks.extend(
            (mg, ctrl, sc, seed, str(route_dir), True, False, None, None, True)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
            for ctrl in [c for c in controllers if c in PREDICTABLE_COUNTDOWN_CONTROLLERS]
        )
    elif args.spillback_stress:
        sb_cfg = cfg["spillback_stress"]
        controllers = args.controllers or CONTROLLERS
        scenarios = args.scenarios or ["morning"]
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_greens = args.max_greens or [int(cfg["signal_timings"]["max_green"])]
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / sb_cfg["results_dir"]
        tasks = [
            (mg, ctrl, sc, seed, str(route_dir), enabled, True, sb_cfg, None, False)
            for enabled in (False, True)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
            for ctrl in controllers
        ]
    elif args.mp_min_green_sweep:
        mp_cfg = cfg["baselines"]["max_pressure"]
        candidates = [int(m) for m in mp_cfg["min_greens_to_test"]]
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_green_s = int(cfg["signal_timings"]["max_green"])
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / mp_cfg["mp_min_green_results_dir"]
        default_sd = float(cfg["demand"]["vehicle_type"]["startup_delay"])

        val_runs_path = ROOT / cfg["baselines"]["dual_ring_val_results_dir"] / "val_runs.csv"
        if val_runs_path.exists():
            vdf = pd.read_csv(val_runs_path)
            sub8 = vdf[
                (vdf["controller"] == "max_pressure")
                & (vdf["min_green_s"] == 8)
                & (vdf["scenario"].isin(scenarios))
                & (vdf["seed"].isin(seeds))
                & (vdf["max_green_s"] == max_green_s)
                & (~vdf["countdown_active"])
                & ((vdf["startup_delay_s"] - default_sd).abs() < 1e-6)
            ]
            if len(sub8) == len(scenarios) * len(seeds):
                cached_base_df = sub8.copy()

        run_min_greens = list(candidates) if not cached_base_df.empty else [8] + list(candidates)
        tasks = [
            (max_green_s, "max_pressure", sc, seed, str(route_dir), True, True, None, None, False, mg_min)
            for mg_min in run_min_greens
            for sc in scenarios
            for seed in seeds
        ]
    elif args.actuated_tune:
        act_cfg = cfg["baselines"]["actuated_dual_ring"]
        exts = [float(v) for v in act_cfg["tune_extensions_s"]]
        gaps = [float(v) for v in act_cfg["tune_max_gaps_s"]]
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_green_s = int(cfg["signal_timings"]["max_green"])
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / act_cfg["tuning_results_dir"]
        tasks = [
            (max_green_s, "actuated_dual_ring", sc, seed, str(route_dir), True, True, None, None, False, None, ext_s, gap_s)
            for ext_s in exts
            for gap_s in gaps
            for sc in scenarios
            for seed in seeds
        ]
    elif args.scats_val:
        sc_cfg = cfg["baselines"]["scats"]
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_greens = args.max_greens or [int(cfg["signal_timings"]["max_green"])]
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / sc_cfg["results_dir"]
        tasks = [
            (mg, "scats", sc, seed, str(route_dir), True, True, None, None, cd_en)
            for cd_en in (False, True)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
        ]
    elif args.committed_green_val:
        cg_cfg = cfg["baselines"]["committed_green"]
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_greens = args.max_greens or [int(cfg["signal_timings"]["max_green"])]
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / cg_cfg["results_dir"]
        tasks = [
            (mg, "committed_green", sc, seed, str(route_dir), True, True, None, None, cd_en)
            for cd_en in (False, True)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
        ]
    elif args.coordinated_actuated_val:
        ca_cfg = cfg["baselines"]["coordinated_actuated"]
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_greens = args.max_greens or [int(cfg["signal_timings"]["max_green"])]
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / ca_cfg["results_dir"]
        tasks = [
            (mg, "coordinated_actuated", sc, seed, str(route_dir), True, True, None, None, False)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
        ]
    elif args.dual_ring_val:
        controllers = args.controllers or CONTROLLERS
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["training"]["stage_c1"]["val_seeds"]]
        max_greens = args.max_greens or [int(cfg["signal_timings"]["max_green"])]
        route_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]
        out_dir = ROOT / cfg["baselines"]["dual_ring_val_results_dir"]
        tasks = [
            (mg, ctrl, sc, seed, str(route_dir), True, True, None, None, False)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
            for ctrl in controllers
        ]
    else:
        controllers = args.controllers or CONTROLLERS
        scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
        seeds = args.seeds or [int(s) for s in cfg["demand"]["seeds"]]
        max_greens = [int(m) for m in (args.max_greens or [30, 60])]
        route_dir = ROOT / cfg["demand"]["output_dir"]
        out_dir = ROOT / cfg["baselines"]["results_dir"]
        tasks = [
            (mg, ctrl, sc, seed, str(route_dir), None, False, None, None, False)
            for mg in max_greens
            for sc in scenarios
            for seed in seeds
            for ctrl in controllers
        ]
    rows: list[dict] = []
    j_rows_60s: list[dict] = []
    m_rows_60s: list[dict] = []

    def handle_result(res: dict, j_rows: list[dict]) -> None:
        m_rows = res.pop("_movement_rows", [])
        rows.append(res)
        j_rows_60s.extend(j_rows)
        m_rows_60s.extend(m_rows)
        print(_format_row(res), flush=True)

    if args.workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            res, j_rows = _run_task(task)
            handle_result(res, j_rows)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futures = [pool.submit(_run_task, task) for task in tasks]
            for fut in as_completed(futures):
                res, j_rows = fut.result()
                handle_result(res, j_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    sc_order = {name: i for i, name in enumerate(SCENARIOS)}
    ctrl_order = {name: i for i, name in enumerate(ALL_CONTROLLERS)}
    new_df = pd.DataFrame(rows)
    if (args.calibrated_countdown or args.mp_min_green_sweep) and not cached_base_df.empty:
        new_df = pd.concat([cached_base_df, new_df], ignore_index=True)
    new_df = new_df.sort_values(
        by=["countdown_active", "startup_delay_s", "spillback_enabled", "min_green_s", "max_green_s", "scenario", "seed", "controller"],
        key=lambda col: (
            col.map(sc_order) if col.name == "scenario"
            else col.map(ctrl_order) if col.name == "controller"
            else col
        ),
    ).reset_index(drop=True)

    if args.actuated_tune:
        new_df = new_df.sort_values(["act_extension_s", "act_max_gap_s", "scenario", "seed"]).reset_index(drop=True)
        new_df.to_csv(out_dir / "tuning_runs.csv", index=False)
        tune_sum = build_summary(new_df, extra_group_cols=["act_extension_s", "act_max_gap_s"])
        tune_sum.to_csv(out_dir / "tuning_summary.csv", index=False)
        sel_df = select_best_actuated_tuning(
            new_df,
            default_ext=float(cfg["baselines"]["actuated_dual_ring"]["green_extension_s"]),
            default_gap=float(cfg["baselines"]["actuated_dual_ring"]["max_gap_s"]),
        )
        sel_df.to_csv(out_dir / "tuning_selection.csv", index=False)
        make_actuated_tuning_heatmap(tune_sum, sel_df, out_dir / "tuning_heatmap.png")
        chosen = sel_df[sel_df["selected"]]
        best_msg = (
            f"selected ext={float(chosen['act_extension_s'].iloc[0]):.1f}s, gap={float(chosen['act_max_gap_s'].iloc[0]):.1f}s "
            f"(overall avg_wait={float(chosen['overall_avg_wait_s'].iloc[0]):.3f}s)"
            if not chosen.empty
            else "NO eligible candidate"
        )
        print(f"Saved Actuated Dual-Ring tuning ({len(new_df)} runs) -> {best_msg} to {out_dir}")
        return

    if args.scats_val:
        new_df.to_csv(out_dir / "scats_runs.csv", index=False)
        scats_sum = build_summary(new_df, extra_group_cols=["countdown_active"])
        scats_sum.to_csv(out_dir / "scats_summary.csv", index=False)
        if j_rows_60s:
            pd.DataFrame(j_rows_60s).to_csv(out_dir / "scats_junction_phases.csv", index=False)
        if m_rows_60s:
            m_df = pd.DataFrame(m_rows_60s)
            m_df.to_csv(out_dir / "scats_movements.csv", index=False)
            aggregate_movement_summary(m_df).to_csv(out_dir / "scats_movement_summary.csv", index=False)

        ref_frames: list[pd.DataFrame] = []
        cd_runs_path = ROOT / cfg["startup_delay_study"]["results_dir"] / "countdown_runs.csv"
        val_runs_path = ROOT / cfg["baselines"]["dual_ring_val_results_dir"] / "val_runs.csv"
        if cd_runs_path.exists():
            ref_frames.append(pd.read_csv(cd_runs_path))
        elif val_runs_path.exists():
            ref_frames.append(pd.read_csv(val_runs_path))
        ref_df = pd.concat(ref_frames, ignore_index=True) if ref_frames else pd.DataFrame()
        if not ref_df.empty:
            ref_df = ref_df.drop_duplicates(subset=["controller", "countdown_active", "scenario", "seed"])
            build_scats_paired_table(new_df, ref_df).to_csv(out_dir / "scats_paired_vs_baselines.csv", index=False)
            combined_df = pd.concat([ref_df, new_df], ignore_index=True)
        else:
            combined_df = new_df.copy()
        comb_sum = build_summary(combined_df, extra_group_cols=["countdown_active"])
        comb_sum.to_csv(out_dir / "scats_vs_all_summary.csv", index=False)
        make_scats_comparison_chart(comb_sum, out_dir / "scats_comparison.png")
        n_col = int(new_df["collapsed"].sum())
        n_tel = int(new_df["teleports"].sum())
        print(f"Saved SCATS validation results ({len(new_df)} runs, {n_col} collapsed, {n_tel} teleports) to {out_dir}")
        return

    if args.committed_green_val:
        new_df.to_csv(out_dir / "committed_green_runs.csv", index=False)
        cg_sum = build_summary(new_df, extra_group_cols=["countdown_active"])
        cg_sum.to_csv(out_dir / "committed_green_summary.csv", index=False)
        if m_rows_60s:
            m_df = pd.DataFrame(m_rows_60s)
            m_df.to_csv(out_dir / "committed_green_movements.csv", index=False)
            aggregate_movement_summary(m_df).to_csv(out_dir / "committed_green_movement_summary.csv", index=False)

        ref_frames: list[pd.DataFrame] = []
        for p in (
            ROOT / cfg["baselines"]["dual_ring_val_results_dir"] / "val_runs.csv",
            ROOT / cfg["startup_delay_study"]["results_dir"] / "countdown_runs.csv",
            ROOT / cfg["baselines"]["scats"]["results_dir"] / "scats_runs.csv",
        ):
            if p.exists():
                ref_frames.append(pd.read_csv(p))
        ref_df = pd.concat(ref_frames, ignore_index=True) if ref_frames else pd.DataFrame()
        if not ref_df.empty:
            ref_df = ref_df.drop_duplicates(subset=["controller", "countdown_active", "scenario", "seed"])
            build_committed_green_paired_table(new_df, ref_df).to_csv(
                out_dir / "committed_green_paired_vs_baselines.csv", index=False
            )
            combined_df = pd.concat([ref_df, new_df], ignore_index=True)
        else:
            combined_df = new_df.copy()
        comb_sum = build_summary(combined_df, extra_group_cols=["countdown_active"])
        comb_sum.to_csv(out_dir / "committed_green_vs_all_summary.csv", index=False)
        make_committed_green_chart(comb_sum, out_dir / "committed_green_comparison.png")
        n_col = int(new_df["collapsed"].sum())
        n_tel = int(new_df["teleports"].sum())
        print(f"Saved Committed-Green validation results ({len(new_df)} runs, {n_col} collapsed, {n_tel} teleports) to {out_dir}")
        return

    if args.coordinated_actuated_val:
        new_df.to_csv(out_dir / "coordinated_actuated_runs.csv", index=False)
        ca_sum = build_summary(new_df)
        ca_sum.to_csv(out_dir / "coordinated_actuated_summary.csv", index=False)
        if m_rows_60s:
            m_df = pd.DataFrame(m_rows_60s)
            m_df.to_csv(out_dir / "coordinated_actuated_movements.csv", index=False)
            aggregate_movement_summary(m_df).to_csv(out_dir / "coordinated_actuated_movement_summary.csv", index=False)

        ref_frames: list[pd.DataFrame] = []
        for p in (
            ROOT / cfg["baselines"]["dual_ring_val_results_dir"] / "val_runs.csv",
            ROOT / cfg["startup_delay_study"]["results_dir"] / "countdown_runs.csv",
            ROOT / cfg["baselines"]["scats"]["results_dir"] / "scats_runs.csv",
        ):
            if p.exists():
                ref_frames.append(pd.read_csv(p))
        ref_df = pd.concat(ref_frames, ignore_index=True) if ref_frames else pd.DataFrame()
        if not ref_df.empty:
            ref_df = ref_df.drop_duplicates(subset=["controller", "countdown_active", "scenario", "seed"])

        sd_path = ROOT / cfg["training"]["stage_d"]["results_dir"] / "stage_d_val_runs.csv"
        stage_d_df = pd.read_csv(sd_path) if sd_path.exists() else pd.DataFrame()
        if not ref_df.empty:
            build_coordinated_actuated_paired_table(new_df, ref_df, stage_d_df).to_csv(
                out_dir / "coordinated_actuated_paired_vs_refs.csv", index=False
            )
            combined_parts = [ref_df, new_df]
            if not stage_d_df.empty:
                combined_parts.append(stage_d_df)
            combined_df = pd.concat(combined_parts, ignore_index=True)
        else:
            combined_df = new_df.copy()
        comb_sum = build_summary(combined_df, extra_group_cols=["countdown_active"])
        comb_sum.to_csv(out_dir / "coordinated_actuated_vs_all_summary.csv", index=False)
        make_coordinated_actuated_chart(comb_sum, out_dir / "coordinated_actuated_comparison.png")
        n_col = int(new_df["collapsed"].sum())
        n_tel = int(new_df["teleports"].sum())
        print(f"Saved Coordinated-Actuated validation results ({len(new_df)} runs, {n_col} collapsed, {n_tel} teleports) to {out_dir}")
        return

    if args.mp_min_green_sweep:
        new_df.to_csv(out_dir / "mp_min_green_runs.csv", index=False)
        mp_sum = build_summary(new_df)
        mp_sum.to_csv(out_dir / "mp_min_green_summary.csv", index=False)
        sel_df = select_best_mp_min_green(new_df, [int(m) for m in cfg["baselines"]["max_pressure"]["min_greens_to_test"]])
        sel_df.to_csv(out_dir / "mp_min_green_selection.csv", index=False)
        make_mp_min_green_chart(mp_sum, sel_df, out_dir / "mp_min_green_comparison.png")
        chosen = sel_df[sel_df["selected"]]
        best_msg = f"selected min_green={int(chosen['min_green_s'].iloc[0])}s (avg_wait={float(chosen['overall_avg_wait_s'].iloc[0]):.2f}s)" if not chosen.empty else "NO eligible min_green with 0 collapses"
        print(f"Saved Max-Pressure min_green sweep ({len(new_df)} total rows) -> {best_msg} to {out_dir}")
        return

    if args.calibrated_countdown:
        new_df.to_csv(out_dir / "countdown_runs.csv", index=False)
        cd_sum = build_summary(new_df, extra_group_cols=["countdown_active"])
        cd_sum.to_csv(out_dir / "countdown_summary.csv", index=False)
        build_calibrated_paired_table(new_df).to_csv(out_dir / "countdown_paired_vs_actuated.csv", index=False)
        make_calibrated_countdown_chart(cd_sum, out_dir / "countdown_comparison.png")
        n_col = int(new_df["collapsed"].sum())
        print(f"Saved calibrated countdown comparison ({len(new_df)} total rows, {n_col} collapsed runs) to {out_dir}")
        return

    if args.spillback_stress:
        new_df.to_csv(out_dir / "stress_runs.csv", index=False)
        stress_sum = build_summary(new_df, extra_group_cols=["spillback_enabled"])
        stress_sum.to_csv(out_dir / "stress_summary.csv", index=False)
        effect_df = build_spillback_effect_table(new_df)
        effect_df.to_csv(out_dir / "stress_paired_effect.csv", index=False)
        make_spillback_stress_chart(stress_sum, out_dir / "spillback_comparison.png")
        print(f"Saved spillback stress results ({len(new_df)} runs) + chart to {out_dir}")
        return

    summary = build_summary(new_df)

    if args.dual_ring_val:
        val_runs_path = out_dir / "val_runs.csv"
        is_subset = bool(args.controllers or args.scenarios or args.seeds or args.max_greens)
        if is_subset and val_runs_path.exists():
            old_vdf = pd.read_csv(val_runs_path)
            r_keys = set(zip(new_df["max_green_s"], new_df["controller"], new_df["scenario"], new_df["seed"]))
            keep_v = [(r.max_green_s, r.controller, r.scenario, r.seed) not in r_keys for r in old_vdf.itertuples(index=False)]
            new_df = pd.concat([old_vdf[keep_v], new_df], ignore_index=True).sort_values(
                by=["countdown_active", "startup_delay_s", "spillback_enabled", "max_green_s", "scenario", "seed", "controller"],
                key=lambda col: col.map(sc_order) if col.name == "scenario" else (col.map(ctrl_order) if col.name == "controller" else col),
            ).reset_index(drop=True)
        summary = build_summary(new_df)
        new_df.to_csv(val_runs_path, index=False)
        summary.to_csv(out_dir / "val_summary.csv", index=False)
        pair_runs, pair_sum = build_val_paired_comparison(new_df)
        pair_runs.to_csv(out_dir / "val_paired_runs.csv", index=False)
        pair_sum.to_csv(out_dir / "val_paired_summary.csv", index=False)

        if j_rows_60s:
            j_df = pd.DataFrame(j_rows_60s)
            j_path = out_dir / "val_junction_phases.csv"
            if is_subset and j_path.exists():
                old_j = pd.read_csv(j_path)
                j_keys = set(zip(j_df["controller"], j_df["scenario"], j_df["seed"]))
                keep_j = [(r.controller, r.scenario, r.seed) not in j_keys for r in old_j.itertuples(index=False)]
                j_df = pd.concat([old_j[keep_j], j_df], ignore_index=True)
            j_df.to_csv(j_path, index=False)
            aggregate_junction_summary(j_df).to_csv(out_dir / "val_junction_summary.csv", index=False)
        m_sum = pd.DataFrame()
        m_path = out_dir / "val_movements.csv"
        if m_rows_60s:
            m_df = pd.DataFrame(m_rows_60s)
            if is_subset and m_path.exists():
                old_m = pd.read_csv(m_path)
                m_keys = set(zip(m_df["controller"], m_df["scenario"], m_df["seed"]))
                keep_m = [(r.controller, r.scenario, r.seed) not in m_keys for r in old_m.itertuples(index=False)]
                m_df = pd.concat([old_m[keep_m], m_df], ignore_index=True)
            m_df.to_csv(m_path, index=False)
            m_sum = aggregate_movement_summary(m_df)
            m_sum.to_csv(out_dir / "val_movement_summary.csv", index=False)
        elif m_path.exists():
            m_sum = aggregate_movement_summary(pd.read_csv(m_path))

        chart_path = out_dir / "dual_ring_baselines_val.png"
        make_dual_ring_val_chart(summary, m_sum, chart_path)
        print(f"Saved dual-ring validation results ({len(new_df)} runs) + chart to {out_dir}")
        return

    runs_path = out_dir / "runs.csv"
    if (controllers != CONTROLLERS or set(max_greens) != {30, 60}) and runs_path.exists():
        old_df = pd.read_csv(runs_path)
        keys = set(zip(new_df["max_green_s"], new_df["controller"], new_df["scenario"], new_df["seed"]))
        keep_mask = [
            (r.max_green_s, r.controller, r.scenario, r.seed) not in keys
            for r in old_df.itertuples(index=False)
        ]
        df = pd.concat([old_df[keep_mask], new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(runs_path, index=False)
    build_summary(df).to_csv(out_dir / "summary.csv", index=False)
    for mg in sorted(df["max_green_s"].unique()):
        sub = df[df["max_green_s"] == mg]
        sub.to_csv(out_dir / f"runs_{int(mg)}s.csv", index=False)
        build_summary(sub).to_csv(out_dir / f"summary_{int(mg)}s.csv", index=False)
    if j_rows_60s:
        j_df = pd.DataFrame(j_rows_60s)
        j_df.to_csv(out_dir / "junction_phases_60s.csv", index=False)
        aggregate_junction_summary(j_df).to_csv(out_dir / "junction_summary_60s.csv", index=False)
    print(f"Saved {len(df)} total rows ({len(new_df)} newly run) to {out_dir}")


if __name__ == "__main__":
    main()
