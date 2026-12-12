"""Run Fixed-Time and Max-Pressure baselines across all scenarios and seeds."""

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

from baselines import fixed_time, max_pressure
from envs.safe_env import find_state_conflicts, load_config, load_network_foes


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
) -> int:
    """Count safety violations (conflicts, skipped yellow/all-red, min/max green breaches)."""
    violations = 0
    yellow_s = int(timings["yellow_time"])
    all_red_s = int(timings["all_red_time"])
    min_green_s = int(timings["min_green"])
    max_green_s = int(timings["max_green"])

    for j_id, states in trace.items():
        for state in states:
            if find_state_conflicts(state, foes[j_id]):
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
            is_last = idx == len(runs) - 1
            if kind == "GREEN":
                if dur > max_green_s:
                    violations += 1
                if not is_last:
                    if dur < min_green_s or runs[idx + 1][0] != "YELLOW":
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
) -> tuple[float, float, float, float]:
    """Compute (avg_travel_time_s, avg_waiting_time_s, max_waiting_time_s, throughput_per_hr)."""
    root = ET.parse(tripinfo_path).getroot()
    completed_travel: list[float] = []
    completed_wait: list[float] = []
    max_wait = 0.0

    for trip in root.findall("tripinfo"):
        arrival = float(trip.attrib["arrival"])
        wait = float(trip.attrib["waitingTime"])
        duration = float(trip.attrib["duration"])

        if warmup_s <= arrival <= total_s:
            completed_travel.append(duration)
            completed_wait.append(wait)
            if wait > max_wait:
                max_wait = wait
        elif arrival < 0:
            # Unfinished vehicle still in the network at end of horizon.
            if wait > max_wait:
                max_wait = wait

    measure_hours = (total_s - warmup_s) / 3600.0
    avg_travel = sum(completed_travel) / len(completed_travel) if completed_travel else 0.0
    avg_wait = sum(completed_wait) / len(completed_wait) if completed_wait else 0.0
    throughput = len(completed_travel) / measure_hours
    return avg_travel, avg_wait, max_wait, throughput


def evaluate_run(
    controller_name: str,
    scenario: str,
    seed: int,
    cfg: dict,
    foes: dict[str, list[set[int]]],
) -> dict:
    """Run one (controller, scenario, seed) simulation and collect all 8 required metrics."""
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
    teleports = 0

    # Lazy reference populated once SUMO starts inside run_episode; resolved via net lanes.
    in_lanes: list[str] = []
    net_root = ET.parse(ROOT / cfg["network"]["net_file"]).getroot()
    in_lane_set: set[str] = set()
    for j_id in j_ids:
        for conn in net_root.findall(f'./connection[@tl="{j_id}"]'):
            in_lane_set.add(f"{conn.attrib['from']}_{conn.attrib['fromLane']}")
    in_lanes = sorted(in_lane_set)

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
            q_total = sum(int(sumo.lane.getLastStepHaltingNumber(l)) for l in in_lanes)
            queue_samples.append(q_total)

    runner_mod = fixed_time if controller_name == "fixed_time" else max_pressure

    # Wrap SafeSumoEnvironment lookup via traci connection inside step_callback by hooking run_episode.
    with tempfile.TemporaryDirectory() as tmp:
        tripinfo_path = Path(tmp) / "tripinfo.xml"

        def on_start(env) -> None:
            state_holder["sumo"] = env.sumo

        runner_mod.run_episode(
            route_file=route_file,
            seed=seed,
            total_seconds=total_s,
            step_callback=on_step,
            tripinfo_file=str(tripinfo_path),
            on_start=on_start,
        )
        avg_travel, avg_wait, max_wait, throughput = parse_tripinfo(
            tripinfo_path, warmup_s, total_s
        )

    safety_violations = check_trace_safety(trace, foes, timings)
    avg_queue = sum(queue_samples) / len(queue_samples) if queue_samples else 0.0

    if teleports > 0:
        print(
            f"  [FLAG: TELEPORTS={teleports}] {controller_name} | {scenario} | seed={seed} "
            f"-- demand may be too heavy or blocked!"
        )
    if safety_violations > 0:
        print(f"  [FLAG: SAFETY VIOLATIONS={safety_violations}] {controller_name} | {scenario} | seed={seed}")

    return {
        "controller": controller_name,
        "scenario": scenario,
        "seed": seed,
        "avg_travel_time_s": round(avg_travel, 2),
        "avg_waiting_time_s": round(avg_wait, 2),
        "max_waiting_time_s": round(max_wait, 2),
        "avg_queue_length": round(avg_queue, 2),
        "throughput_per_hour": round(throughput, 1),
        "num_phase_switches": phase_switches,
        "safety_violations": safety_violations,
        "teleports": teleports,
    }


def make_comparison_chart(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Create a 2x2 comparison chart across scenarios with mean +/- std error bars."""
    scenarios = ["morning", "evening", "offpeak"]
    controllers = ["fixed_time", "max_pressure"]
    labels = {"fixed_time": "Fixed-Time (30/15/15/15)", "max_pressure": "Max-Pressure"}
    colors = {"fixed_time": "#d95f02", "max_pressure": "#1b9e77"}

    metrics = [
        ("avg_travel_time_s", "Avg Travel Time (s)", "Average Travel Time"),
        ("avg_waiting_time_s", "Avg Waiting Time (s)", "Average Waiting Time"),
        ("avg_queue_length", "Avg Stopped Cars (J1+J2+J3)", "Average Queue Length"),
        ("throughput_per_hour", "Vehicles / Hour", "Throughput per Hour"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    x = list(range(len(scenarios)))
    width = 0.35

    for ax, (col, ylabel, title) in zip(axes.flat, metrics):
        for offset_idx, ctrl in enumerate(controllers):
            means = []
            stds = []
            for sc in scenarios:
                row = summary_df[(summary_df["controller"] == ctrl) & (summary_df["scenario"] == sc)]
                means.append(float(row[f"{col}_mean"].iloc[0]))
                stds.append(float(row[f"{col}_std"].iloc[0]))
            xs = [pos + (offset_idx - 0.5) * width for pos in x]
            ax.bar(
                xs, means, width, yerr=stds, capsize=4,
                label=labels[ctrl], color=colors[ctrl], alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0, 0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Phase 5 Baselines: Fixed-Time vs Max-Pressure (5 seeds per scenario)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_task(task: tuple[str, str, int]) -> dict:
    """Worker entrypoint for parallel baseline execution."""
    ctrl, scenario, seed = task
    cfg = load_config()
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    return evaluate_run(ctrl, scenario, seed, cfg, foes)


def main() -> None:
    """Run all baseline evaluations, save CSVs, and render comparison chart."""
    parser = argparse.ArgumentParser(description="Run Phase 5 baseline evaluations.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenarios (e.g. morning).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of seeds (e.g. 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 1),
        help="Number of parallel SUMO workers.",
    )
    args = parser.parse_args()

    cfg = load_config()
    scenarios = args.scenarios or list(cfg["demand"]["scenarios"].keys())
    seeds = args.seeds or [int(s) for s in cfg["demand"]["seeds"]]
    controllers = ["fixed_time", "max_pressure"]

    tasks = [(ctrl, sc, seed) for sc in scenarios for seed in seeds for ctrl in controllers]
    rows: list[dict] = []

    if args.workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            res = _run_task(task)
            rows.append(res)
            print(
                f"{res['controller']:12s} | {res['scenario']:7s} | seed={res['seed']:<3d} | "
                f"travel={res['avg_travel_time_s']:6.1f}s | wait={res['avg_waiting_time_s']:5.1f}s | "
                f"maxWait={res['max_waiting_time_s']:6.1f}s | queue={res['avg_queue_length']:5.1f} | "
                f"tput={res['throughput_per_hour']:6.0f}/h | sw={res['num_phase_switches']:3d} | "
                f"viol={res['safety_violations']} | tel={res['teleports']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futures = [pool.submit(_run_task, task) for task in tasks]
            for fut in as_completed(futures):
                res = fut.result()
                rows.append(res)
                print(
                    f"{res['controller']:12s} | {res['scenario']:7s} | seed={res['seed']:<3d} | "
                    f"travel={res['avg_travel_time_s']:6.1f}s | wait={res['avg_waiting_time_s']:5.1f}s | "
                    f"maxWait={res['max_waiting_time_s']:6.1f}s | queue={res['avg_queue_length']:5.1f} | "
                    f"tput={res['throughput_per_hour']:6.0f}/h | sw={res['num_phase_switches']:3d} | "
                    f"viol={res['safety_violations']} | tel={res['teleports']}",
                    flush=True,
                )

    sc_order = {name: i for i, name in enumerate(scenarios)}
    ctrl_order = {name: i for i, name in enumerate(controllers)}
    rows.sort(key=lambda r: (sc_order[r["scenario"]], r["seed"], ctrl_order[r["controller"]]))

    df = pd.DataFrame(rows)
    out_dir = ROOT / cfg["baselines"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = out_dir / "runs.csv"
    df.to_csv(runs_csv, index=False)

    agg_cols = [
        "avg_travel_time_s",
        "avg_waiting_time_s",
        "max_waiting_time_s",
        "avg_queue_length",
        "throughput_per_hour",
        "num_phase_switches",
        "safety_violations",
        "teleports",
    ]
    summary = df.groupby(["controller", "scenario"], as_index=False)[agg_cols].agg(["mean", "std"])
    summary.columns = [
        f"{col}_{stat}" if stat else col for col, stat in summary.columns.to_flat_index()
    ]
    summary_csv = out_dir / "summary.csv"
    summary.to_csv(summary_csv, index=False)

    if set(scenarios) == {"morning", "evening", "offpeak"}:
        chart_path = out_dir / "comparison.png"
        make_comparison_chart(summary, chart_path)
        print(f"Saved chart: {chart_path}")

    print(f"Saved per-run CSV: {runs_csv}")
    print(f"Saved summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
