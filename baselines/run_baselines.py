"""Run Fixed-Time, Coordinated Fixed-Time, and Max-Pressure baselines for 30s and 60s max green."""

import argparse
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import coordinated_fixed_time, fixed_time, max_pressure
from envs.safe_env import find_state_conflicts, load_config, load_network_foes


CONTROLLER_MODULES = {
    "fixed_time": fixed_time,
    "coordinated_fixed_time": coordinated_fixed_time,
    "max_pressure": max_pressure,
}
CONTROLLERS = ["fixed_time", "coordinated_fixed_time", "max_pressure"]
SCENARIOS = ["morning", "evening", "offpeak"]
PHASE_SHORT = ("P1", "P2", "P3", "P4")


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
    return (
        j_df.groupby(["controller", "scenario", "junction_id", "phase"], as_index=False)
        .agg(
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
    )


def summarize_junction_metrics(
    trace: dict[str, list[str]],
    veh_j_wait: dict[str, dict[str, int]],
    phase_map: dict[str, dict[str, str]],
    j_ids: list[str],
    warmup_s: int,
    scenario: str,
    seed: int,
    controller_name: str = "stage_a_ppo",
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
            rows.append(
                {
                    "controller": controller_name,
                    "scenario": scenario,
                    "seed": seed,
                    "junction_id": j_id,
                    "phase": phase_name,
                    "picks": picks[phase_name],
                    "pick_pct": round(100.0 * picks[phase_name] / total_picks, 2) if total_picks else 0.0,
                    "avg_green_s": round(sum(p_durs) / len(p_durs), 2) if p_durs else float("nan"),
                    "completed_greens": len(p_durs),
                    "green_time_s": green_secs[phase_name],
                    "green_time_pct": round(100.0 * green_secs[phase_name] / total_green_secs, 2)
                    if total_green_secs
                    else 0.0,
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
) -> int:
    """Count safety violations (conflicts, skipped yellow/all-red, min/max green breaches)."""
    violations = 0
    yellow_s = int(timings["yellow_time"])
    all_red_s = int(timings["all_red_time"])
    min_green_s = int(timings["min_green"])

    for _j_id, states in trace.items():
        for state in states:
            if find_state_conflicts(state, foes[_j_id]):
                violations += 1

        runs: list[tuple[str, str, int]] = []
        for state in states:
            kind = classify_state(state)
            if runs and runs[-1][1] == state:
                k, s, c = runs[-1]
                runs[-1] = (k, s, c + 1)
            else:
                runs.append((kind, state, 1))

        for idx, (kind, _s, dur) in enumerate(runs):
            is_first = idx == 0
            is_last = idx == len(runs) - 1
            if kind == "GREEN":
                if dur > max_green_s:
                    violations += 1
                if not is_last:
                    min_ok = (dur >= min_green_s) or (allow_initial_mid_cycle and is_first)
                    if not min_ok or runs[idx + 1][0] != "YELLOW":
                        violations += 1
            elif kind == "YELLOW" and not is_last:
                if dur != yellow_s or runs[idx + 1][0] != "ALL_RED":
                    violations += 1
            elif kind == "ALL_RED" and not is_last:
                if dur != all_red_s or runs[idx + 1][0] != "GREEN":
                    violations += 1

    return violations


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


def evaluate_run(
    controller_name: str,
    scenario: str,
    seed: int,
    max_green_s: int,
    cfg: dict,
    foes: dict[str, list[set[int]]],
    phase_map: dict[str, dict[str, str]] | None = None,
    collect_junction_stats: bool = False,
) -> tuple[dict, list[dict]]:
    """Run one (max_green, controller, scenario, seed) simulation and collect all metrics."""
    demand_cfg = cfg["demand"]
    timings = cfg["signal_timings"]
    warmup_s = int(demand_cfg["warmup_seconds"])
    measure_s = int(demand_cfg["measure_seconds"])
    total_s = warmup_s + measure_s
    route_file = str(ROOT / demand_cfg["output_dir"] / f"{scenario}_seed{seed}.rou.xml")

    j_ids = list(cfg["network"]["junction_ids"])
    trace: dict[str, list[str]] = {j: [] for j in j_ids}
    prev_kind: dict[str, str] = {}
    phase_switches = 0
    queue_samples: list[int] = []
    pending_samples: list[int] = []
    teleports = 0

    net_root = ET.parse(ROOT / cfg["network"]["net_file"]).getroot()
    in_lanes_by_j: dict[str, list[str]] = {}
    in_lane_set: set[str] = set()
    for j_id in j_ids:
        j_lanes = {
            f"{conn.attrib['from']}_{conn.attrib['fromLane']}"
            for conn in net_root.findall(f'./connection[@tl="{j_id}"]')
        }
        in_lanes_by_j[j_id] = sorted(j_lanes)
        in_lane_set.update(j_lanes)
    in_lanes = sorted(in_lane_set)
    veh_j_wait: dict[str, dict[str, int]] = {j: {} for j in j_ids}

    state_holder: dict = {"sumo": None}

    def on_step(sim_step: float, states: dict[str, str]) -> None:
        nonlocal phase_switches, teleports
        sumo = state_holder["sumo"]
        if sumo is not None:
            teleports += int(sumo.simulation.getStartingTeleportNumber())

        for j_id, state in states.items():
            trace[j_id].append(state)
            kind = classify_state(state)
            if sim_step > warmup_s and prev_kind.get(j_id) not in (None, "GREEN") and kind == "GREEN":
                phase_switches += 1
            prev_kind[j_id] = kind

        if sim_step > warmup_s and sumo is not None:
            halting_by_lane = {l: int(sumo.lane.getLastStepHaltingNumber(l)) for l in in_lanes}
            queue_samples.append(sum(halting_by_lane.values()))
            pending_samples.append(len(sumo.simulation.getPendingVehicles()))

            if collect_junction_stats:
                for j_id in j_ids:
                    j_waits = veh_j_wait[j_id]
                    for lane in in_lanes_by_j[j_id]:
                        if halting_by_lane[lane] <= 0:
                            continue
                        for veh_id in sumo.lane.getLastStepVehicleIDs(lane):
                            if sumo.vehicle.getSpeed(veh_id) < 0.1:
                                j_waits[veh_id] = j_waits.get(veh_id, 0) + 1

    runner_mod = CONTROLLER_MODULES[controller_name]
    with tempfile.TemporaryDirectory() as tmp:
        tripinfo_path = Path(tmp) / "tripinfo.xml"

        def on_start(env) -> None:
            state_holder["sumo"] = env.sumo

        ep_info = runner_mod.run_episode(
            route_file=route_file,
            seed=seed,
            total_seconds=total_s,
            step_callback=on_step,
            tripinfo_file=str(tripinfo_path),
            on_start=on_start,
            max_green_override=max_green_s,
            scenario=scenario,
        )
        avg_travel, avg_wait, max_wait, throughput, avg_depart_delay = parse_tripinfo(
            tripinfo_path, warmup_s, total_s
        )

    safety_violations = check_trace_safety(
        trace,
        foes,
        timings,
        max_green_s=max_green_s,
        allow_initial_mid_cycle=(controller_name == "coordinated_fixed_time"),
    )
    avg_queue = sum(queue_samples) / len(queue_samples) if queue_samples else 0.0
    avg_pending = sum(pending_samples) / len(pending_samples) if pending_samples else 0.0
    max_pending = max(pending_samples) if pending_samples else 0
    guard_overrides = int((ep_info or {}).get("guard_overrides", 0))
    yellow_s, all_red_s, lost_time_total_s = summarize_trace_lost_time(trace, warmup_s)

    junction_rows: list[dict] = []
    avg_green_all = float("nan")
    if collect_junction_stats and phase_map is not None:
        junction_rows = summarize_junction_metrics(
            trace, veh_j_wait, phase_map, j_ids, warmup_s, scenario, seed, controller_name=controller_name
        )
        completed_greens = [r["junction_overall_avg_green_s"] for r in junction_rows[:: len(PHASE_SHORT)]]
        avg_green_all = round(sum(completed_greens) / len(completed_greens), 2) if completed_greens else float("nan")

    if teleports > 0:
        print(
            f"  [FLAG: TELEPORTS={teleports}] maxG={max_green_s}s | {controller_name} | "
            f"{scenario} | seed={seed} -- demand may be too heavy or blocked!",
            flush=True,
        )
    if safety_violations > 0:
        print(
            f"  [FLAG: SAFETY VIOLATIONS={safety_violations}] maxG={max_green_s}s | "
            f"{controller_name} | {scenario} | seed={seed}",
            flush=True,
        )

    row = {
        "max_green_s": max_green_s,
        "controller": controller_name,
        "scenario": scenario,
        "seed": seed,
        "avg_travel_time_s": round(avg_travel, 2),
        "avg_waiting_time_s": round(avg_wait, 2),
        "max_waiting_time_s": round(max_wait, 2),
        "avg_queue_length": round(avg_queue, 2),
        "avg_waiting_to_enter": round(avg_pending, 2),
        "max_waiting_to_enter": int(max_pending),
        "avg_depart_delay_s": round(avg_depart_delay, 2),
        "throughput_per_hour": round(throughput, 1),
        "num_phase_switches": phase_switches,
        "yellow_time_total_s": yellow_s,
        "all_red_time_total_s": all_red_s,
        "lost_time_total_s": lost_time_total_s,
        "lost_time_per_junction_s": round(lost_time_total_s / len(j_ids), 2),
        "avg_green_length_s": avg_green_all,
        "guard_overrides": guard_overrides,
        "safety_violations": safety_violations,
        "teleports": teleports,
    }
    return row, junction_rows


def _format_row(res: dict) -> str:
    """Format one run summary line for console progress."""
    return (
        f"maxG={res['max_green_s']}s | {res['controller']:22s} | {res['scenario']:7s} | "
        f"seed={res['seed']:<3d} | travel={res['avg_travel_time_s']:6.1f}s | "
        f"wait={res['avg_waiting_time_s']:5.1f}s | maxWait={res['max_waiting_time_s']:6.1f}s | "
        f"q={res['avg_queue_length']:5.1f} | pend={res['avg_waiting_to_enter']:4.2f} | "
        f"depDel={res['avg_depart_delay_s']:4.2f}s | tput={res['throughput_per_hour']:6.0f}/h | "
        f"sw={res['num_phase_switches']:3d} | ov={res.get('guard_overrides', 0):2d} | "
        f"viol={res['safety_violations']} | tel={res['teleports']}"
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


def _run_task(task: tuple[int, str, str, int]) -> tuple[dict, list[dict]]:
    """Worker entrypoint for parallel baseline execution."""
    max_green_s, ctrl, scenario, seed = task
    cfg = load_config()
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))
    return evaluate_run(
        ctrl,
        scenario,
        seed,
        max_green_s,
        cfg,
        foes,
        phase_map=phase_map,
        collect_junction_stats=(int(max_green_s) == 60),
    )


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean and std across seeds per (max_green_s, controller, scenario)."""
    agg_cols = [
        "avg_travel_time_s",
        "avg_waiting_time_s",
        "max_waiting_time_s",
        "avg_queue_length",
        "avg_waiting_to_enter",
        "max_waiting_to_enter",
        "avg_depart_delay_s",
        "throughput_per_hour",
        "num_phase_switches",
        "yellow_time_total_s",
        "all_red_time_total_s",
        "lost_time_total_s",
        "lost_time_per_junction_s",
        "avg_green_length_s",
        "guard_overrides",
        "safety_violations",
        "teleports",
    ]
    present_cols = [c for c in agg_cols if c in df.columns]
    summary = df.groupby(["max_green_s", "controller", "scenario"], as_index=False)[present_cols].agg(
        ["mean", "std"]
    )
    summary.columns = [
        f"{col}_{stat}" if stat else col for col, stat in summary.columns.to_flat_index()
    ]
    return summary


def main() -> None:
    """Run baseline evaluations, save 30s/60s/combined CSVs, and render comparison chart."""
    parser = argparse.ArgumentParser(description="Run Phase 5 baseline evaluations.")
    parser.add_argument("--controllers", nargs="+", default=None, choices=CONTROLLERS)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--max-greens", nargs="+", type=int, default=[30, 60])
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()

    cfg = load_config()
    controllers = args.controllers or CONTROLLERS
    scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
    seeds = args.seeds or [int(s) for s in cfg["demand"]["seeds"]]
    max_greens = [int(m) for m in args.max_greens]

    tasks = [
        (mg, ctrl, sc, seed)
        for mg in max_greens
        for sc in scenarios
        for seed in seeds
        for ctrl in controllers
    ]
    rows: list[dict] = []
    j_rows_60s: list[dict] = []

    if args.workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            res, j_rows = _run_task(task)
            rows.append(res)
            j_rows_60s.extend(j_rows)
            print(_format_row(res), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futures = [pool.submit(_run_task, task) for task in tasks]
            for fut in as_completed(futures):
                res, j_rows = fut.result()
                rows.append(res)
                j_rows_60s.extend(j_rows)
                print(_format_row(res), flush=True)

    out_dir = ROOT / cfg["baselines"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.csv"

    new_df = pd.DataFrame(rows)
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

    sc_order = {name: i for i, name in enumerate(SCENARIOS)}
    ctrl_order = {name: i for i, name in enumerate(CONTROLLERS)}
    df = df.sort_values(
        by=["max_green_s", "scenario", "seed", "controller"],
        key=lambda col: (
            col.map(sc_order) if col.name == "scenario"
            else col.map(ctrl_order) if col.name == "controller"
            else col
        ),
    ).reset_index(drop=True)

    df.to_csv(runs_path, index=False)
    summary = build_summary(df)
    summary.to_csv(out_dir / "summary.csv", index=False)

    for mg in sorted(df["max_green_s"].unique()):
        sub = df[df["max_green_s"] == mg]
        sub.to_csv(out_dir / f"runs_{int(mg)}s.csv", index=False)
        build_summary(sub).to_csv(out_dir / f"summary_{int(mg)}s.csv", index=False)

    if set(df["max_green_s"].unique()) >= {30, 60} and set(df["scenario"].unique()) == set(SCENARIOS):
        chart_path = out_dir / "comparison.png"
        make_comparison_chart(summary, chart_path)
        print(f"Saved chart: {chart_path}")

    if j_rows_60s:
        j_new = pd.DataFrame(j_rows_60s)
        j_path = out_dir / "junction_phases_60s.csv"
        if controllers != CONTROLLERS and j_path.exists():
            j_old = pd.read_csv(j_path)
            j_keys = set(zip(j_new["controller"], j_new["scenario"], j_new["seed"], j_new["junction_id"], j_new["phase"]))
            j_mask = [
                (r.controller, r.scenario, r.seed, r.junction_id, r.phase) not in j_keys
                for r in j_old.itertuples(index=False)
            ]
            j_df = pd.concat([j_old[j_mask], j_new], ignore_index=True)
        else:
            j_df = j_new
        j_df = j_df.sort_values(
            by=["scenario", "seed", "controller", "junction_id", "phase"],
            key=lambda c: c.map(sc_order) if c.name == "scenario" else c.map(ctrl_order) if c.name == "controller" else c,
        ).reset_index(drop=True)
        j_df.to_csv(j_path, index=False)

        j_sum = aggregate_junction_summary(j_df)
        j_sum.to_csv(out_dir / "junction_summary_60s.csv", index=False)

    print(f"Saved {len(df)} total rows ({len(new_df)} newly run) to {out_dir}")


if __name__ == "__main__":
    main()
