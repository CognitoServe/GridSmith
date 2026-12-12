"""Deterministic validation checkpoint selection and test evaluation for Stage A PPO."""

import argparse
import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.run_baselines import (
    SCENARIOS,
    build_summary,
    check_trace_safety,
    classify_state,
    parse_tripinfo,
)
from demand.generate_demand import generate_scenario_file
from envs.safe_env import SafeSumoEnvironment, load_config, load_network_foes

PHASE_SHORT = ("P1", "P2", "P3", "P4")
_MODEL_CACHE: dict[str, PPO] = {}


def _get_cached_model(model_path: str) -> PPO:
    """Load PPO model once per worker process and keep PyTorch single-threaded."""
    if model_path not in _MODEL_CACHE:
        torch.set_num_threads(1)
        _MODEL_CACHE[model_path] = PPO.load(model_path, device="cpu")
    return _MODEL_CACHE[model_path]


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


def validate_seed_separation(cfg: dict) -> tuple[list[int], list[int]]:
    """Ensure training, validation, and test seeds are strictly disjoint."""
    stage_cfg = cfg["training"]["stage_a"]
    test_seeds = [int(s) for s in cfg["demand"]["seeds"]]
    val_seeds = [int(s) for s in stage_cfg["val_seeds"]]
    train_seed_start = int(stage_cfg["train_seed_start"])

    overlap = set(test_seeds) & set(val_seeds)
    if overlap:
        raise ValueError(f"Validation and test seeds overlap: {sorted(overlap)}")
    if max(test_seeds) >= train_seed_start or max(val_seeds) >= train_seed_start:
        raise ValueError("Both validation and test seeds must be strictly below train_seed_start")
    return val_seeds, test_seeds


def generate_validation_demand(cfg: dict) -> Path:
    """Create the held-out 1-hour + 5-min warmup validation route files in demand/val/."""
    val_seeds, _ = validate_seed_separation(cfg)
    val_dir = ROOT / cfg["training"]["stage_a"]["val_demand_dir"]
    val_dir.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        for seed in val_seeds:
            out_path = val_dir / f"{scenario}_seed{seed}.rou.xml"
            generate_scenario_file(cfg, scenario, seed, out_path)
    return val_dir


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


def summarize_junction_metrics(
    trace: dict[str, list[str]],
    veh_j_wait: dict[str, dict[str, int]],
    phase_map: dict[str, dict[str, str]],
    j_ids: list[str],
    warmup_s: int,
    scenario: str,
    seed: int,
) -> list[dict]:
    """Compute per-junction P1-P4 pick counts, avg green durations, and max wait."""
    rows: list[dict] = []
    for j_id in j_ids:
        states = trace[j_id]
        runs = _extract_runs(states)
        picks = {p: 0 for p in PHASE_SHORT}
        durs: dict[str, list[int]] = {p: [] for p in PHASE_SHORT}
        green_secs = {p: 0 for p in PHASE_SHORT}
        all_completed_durs: list[int] = []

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
                    "junction_max_wait_s": round(j_max_wait, 2),
                }
            )
    return rows


def evaluate_ppo_episode(
    ckpt_label: str,
    ckpt_step: int,
    ckpt_path: str,
    split_name: str,
    scenario: str,
    seed: int,
    route_dir: Path,
    cfg: dict,
    foes: dict[str, list[set[int]]],
    phase_map: dict[str, dict[str, str]],
    collect_junction_stats: bool = False,
) -> tuple[dict, list[dict]]:
    """Run one deterministic PPO episode and return run metrics + optional junction stats."""
    demand_cfg = cfg["demand"]
    timings = cfg["signal_timings"]
    max_green_s = int(timings["max_green"])
    warmup_s = int(demand_cfg["warmup_seconds"])
    measure_s = int(demand_cfg["measure_seconds"])
    total_s = warmup_s + measure_s
    route_file = str(route_dir / f"{scenario}_seed{seed}.rou.xml")

    j_ids = list(cfg["network"]["junction_ids"])
    trace: dict[str, list[str]] = {j: [] for j in j_ids}
    prev_kind: dict[str, str] = {}
    phase_switches = 0
    queue_samples: list[int] = []
    pending_samples: list[int] = []
    teleports = 0

    net_root = ET.parse(ROOT / cfg["network"]["net_file"]).getroot()
    in_lanes_by_j: dict[str, list[str]] = {}
    all_in_lane_set: set[str] = set()
    for j_id in j_ids:
        j_lanes = {
            f"{conn.attrib['from']}_{conn.attrib['fromLane']}"
            for conn in net_root.findall(f'./connection[@tl="{j_id}"]')
        }
        in_lanes_by_j[j_id] = sorted(j_lanes)
        all_in_lane_set.update(j_lanes)
    in_lanes = sorted(all_in_lane_set)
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

    model = _get_cached_model(ckpt_path)

    with tempfile.TemporaryDirectory() as tmp:
        tripinfo_path = Path(tmp) / "tripinfo.xml"
        env = SafeSumoEnvironment(
            route_file=route_file,
            num_seconds=total_s,
            fixed_ts=False,
            single_agent=False,
            add_system_info=False,
            add_per_agent_info=False,
            step_callback=on_step,
            sumo_warnings=False,
            sumo_seed=seed,
            additional_sumo_cmd=(
                f"--tripinfo-output {tripinfo_path} "
                "--tripinfo-output.write-unfinished "
                "--tripinfo-output.write-undeparted"
            ),
        )
        try:
            obs_dict = env.reset(seed=seed)
            state_holder["sumo"] = env.sumo
            done = {"__all__": False}
            while not done["__all__"]:
                obs_arr = np.stack([obs_dict[j] for j in j_ids], axis=0).astype(np.float32)
                actions, _ = model.predict(obs_arr, deterministic=True)
                action_dict = {j_id: int(actions[i]) for i, j_id in enumerate(j_ids)}
                obs_dict, _rews, done, _infos = env.step(action_dict)
        finally:
            env.close()

        avg_travel, avg_wait, max_wait, throughput, avg_depart_delay = parse_tripinfo(
            tripinfo_path, warmup_s, total_s
        )

    safety_violations = check_trace_safety(
        trace,
        foes,
        timings,
        max_green_s=max_green_s,
        allow_initial_mid_cycle=False,
    )
    avg_queue = sum(queue_samples) / len(queue_samples) if queue_samples else 0.0
    avg_pending = sum(pending_samples) / len(pending_samples) if pending_samples else 0.0
    max_pending = max(pending_samples) if pending_samples else 0

    junction_rows: list[dict] = []
    avg_green_all = float("nan")
    if collect_junction_stats:
        junction_rows = summarize_junction_metrics(
            trace, veh_j_wait, phase_map, j_ids, warmup_s, scenario, seed
        )
        completed_greens = [r["junction_overall_avg_green_s"] for r in junction_rows[:: len(PHASE_SHORT)]]
        avg_green_all = round(sum(completed_greens) / len(completed_greens), 2) if completed_greens else float("nan")

    run_row = {
        "split": split_name,
        "checkpoint": ckpt_label,
        "step": ckpt_step,
        "max_green_s": max_green_s,
        "controller": "stage_a_ppo",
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
        "avg_green_length_s": avg_green_all,
        "safety_violations": safety_violations,
        "teleports": teleports,
    }
    return run_row, junction_rows


def _eval_worker(task: tuple) -> tuple[dict, list[dict]]:
    """Worker wrapper for parallel deterministic evaluation."""
    ckpt_label, ckpt_step, ckpt_path, split_name, scenario, seed, route_dir_str, collect_j = task
    cfg = load_config()
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))
    return evaluate_ppo_episode(
        ckpt_label=ckpt_label,
        ckpt_step=ckpt_step,
        ckpt_path=ckpt_path,
        split_name=split_name,
        scenario=scenario,
        seed=seed,
        route_dir=Path(route_dir_str),
        cfg=cfg,
        foes=foes,
        phase_map=phase_map,
        collect_junction_stats=collect_j,
    )


def discover_checkpoints(stage_dir: Path) -> list[tuple[str, int, Path]]:
    """Return sorted [(label, step, path)] from results/stage_a/checkpoints/ckpt_*.zip."""
    ckpt_dir = stage_dir / "checkpoints"
    ckpts: list[tuple[str, int, Path]] = []
    for p in sorted(ckpt_dir.glob("ckpt_*.zip")):
        stem = p.stem
        try:
            step = int(stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        ckpts.append((stem, step, p))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
    return sorted(ckpts, key=lambda x: x[1])


def plot_validation_curve(val_summary_df: pd.DataFrame, best_ckpt: str, out_path: Path) -> None:
    """Plot validation waiting time and max wait across training checkpoints."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    df = val_summary_df.sort_values("step").reset_index(drop=True)
    best_row = df[df["checkpoint"] == best_ckpt].iloc[0]

    axes[0].plot(df["step"], df["avg_waiting_time_s_mean"], marker="o", color="#1f77b4", linewidth=2)
    axes[0].scatter([best_row["step"]], [best_row["avg_waiting_time_s_mean"]], s=140, color="#d62728", zorder=5, label=f"Best ({best_ckpt})")
    axes[0].set_title("Validation Mean Waiting Time (3 scenarios x 5 val seeds)")
    axes[0].set_xlabel("Training Timesteps")
    axes[0].set_ylabel("Avg Waiting Time (s)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(df["step"], df["max_waiting_time_s_mean"], marker="s", color="#d95f02", linewidth=2)
    axes[1].scatter([best_row["step"]], [best_row["max_waiting_time_s_mean"]], s=140, color="#d62728", zorder=5, label=f"Best ({best_ckpt})")
    axes[1].set_title("Validation Mean Max-Wait (Trip Total)")
    axes[1].set_xlabel("Training Timesteps")
    axes[1].set_ylabel("Max Waiting Time (s)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("Stage A Checkpoint Selection on Held-Out Validation Seeds (Deterministic PPO)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_baseline_comparison(comp_summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Stage A PPO vs Fixed-Time, Coordinated FT, and Max-Pressure at 60s."""
    series = [
        ("fixed_time", "Fixed-Time 60s", "#e66101"),
        ("coordinated_fixed_time", "Coordinated FT 60s", "#2b83ba"),
        ("max_pressure", "Max-Pressure 60s", "#1b7837"),
        ("stage_a_ppo", "Stage A PPO 60s", "#7570b3"),
    ]
    metrics = [
        ("avg_travel_time_s", "Seconds", "Average Travel Time"),
        ("avg_waiting_time_s", "Seconds", "Average Waiting Time"),
        ("max_waiting_time_s", "Seconds", "Max Waiting Time (Trip Total)"),
        ("avg_queue_length", "Stopped Cars (J1+J2+J3)", "Average Queue Length"),
        ("throughput_per_hour", "Vehicles / Hour", "Throughput per Hour"),
        ("num_phase_switches", "Switches / Hour (J1+J2+J3)", "Phase Switches"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    x = list(range(len(SCENARIOS)))
    width = 0.19

    for ax, (col, ylabel, title) in zip(axes.flat, metrics):
        for idx, (ctrl, label, color) in enumerate(series):
            means, stds = [], []
            for sc in SCENARIOS:
                row = comp_summary_df[
                    (comp_summary_df["controller"] == ctrl) & (comp_summary_df["scenario"] == sc)
                ]
                means.append(float(row[f"{col}_mean"].iloc[0]))
                stds.append(float(row[f"{col}_std"].iloc[0]))
            offset = (idx - (len(series) - 1) / 2.0) * width
            xs = [pos + offset for pos in x]
            ax.bar(xs, means, width, yerr=stds, capsize=2.5, label=label, color=color, edgecolor="black", linewidth=0.4)

        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=9.5)
    fig.suptitle(
        "Stage A PPO vs 60s Baselines (Fixed-Time, Coordinated FT, Max-Pressure) -- 5 Unseen Test Seeds",
        fontsize=13,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_phase_usage(j_summary_df: pd.DataFrame, j_ids: list[str], out_path: Path) -> None:
    """Plot per-junction P1-P4 pick share (%) and average green length (s)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    phase_colors = {"P1": "#1f77b4", "P2": "#ff7f0e", "P3": "#2ca02c", "P4": "#d62728"}
    combos = [(sc, j_id) for sc in SCENARIOS for j_id in j_ids]
    labels = [f"{sc[:3].title()}-{j}" for sc, j in combos]
    x = list(range(len(combos)))

    bottoms = np.zeros(len(combos))
    for phase in PHASE_SHORT:
        vals = [
            float(
                j_summary_df[
                    (j_summary_df["scenario"] == sc)
                    & (j_summary_df["junction_id"] == j)
                    & (j_summary_df["phase"] == phase)
                ]["pick_pct_mean"].iloc[0]
            )
            for sc, j in combos
        ]
        axes[0].bar(x, vals, bottom=bottoms, color=phase_colors[phase], label=phase, width=0.65, edgecolor="white", linewidth=0.4)
        bottoms += np.array(vals)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Share of Phase Activations (%)")
    axes[0].set_title("How Often Each Phase (P1-P4) Is Picked")
    axes[0].set_ylim(0, 105)
    axes[0].legend(ncol=4, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    bar_w = 0.2
    for idx, phase in enumerate(PHASE_SHORT):
        vals = [
            float(
                j_summary_df[
                    (j_summary_df["scenario"] == sc)
                    & (j_summary_df["junction_id"] == j)
                    & (j_summary_df["phase"] == phase)
                ]["avg_green_s_mean"].iloc[0]
            )
            for sc, j in combos
        ]
        xs = [pos + (idx - 1.5) * bar_w for pos in x]
        axes[1].bar(xs, vals, bar_w, color=phase_colors[phase], label=phase, edgecolor="black", linewidth=0.3)
    axes[1].axhline(15, color="gray", linestyle=":", linewidth=1.2, label="min_green (15s)")
    axes[1].axhline(60, color="black", linestyle="--", linewidth=1.2, label="max_green (60s)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Average Green Length (s)")
    axes[1].set_title("Average Green Duration per Phase & Junction")
    axes[1].legend(ncol=3, fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Stage A PPO Test Policy Behaviour per Junction (5 Unseen Test Seeds)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def select_best_checkpoint(val_summary: pd.DataFrame) -> tuple[pd.Series, str]:
    """Select best checkpoint strictly from validation (0 violations; prefer 0 teleports)."""
    no_viol = val_summary[val_summary["safety_violations_sum"] == 0]
    if no_viol.empty:
        raise RuntimeError("No validation checkpoint achieved 0 safety violations!")

    zero_tel = no_viol[no_viol["teleports_sum"] == 0]
    if not zero_tel.empty:
        best_row = zero_tel.sort_values(
            ["avg_waiting_time_s_mean", "avg_travel_time_s_mean", "max_waiting_time_s_mean"]
        ).iloc[0]
        criterion = "min validation mean avg_waiting_time_s among checkpoints with 0 safety_violations and 0 teleports"
    else:
        best_row = no_viol.sort_values(
            ["teleports_sum", "avg_waiting_time_s_mean", "avg_travel_time_s_mean", "max_waiting_time_s_mean"]
        ).iloc[0]
        criterion = (
            "no checkpoint achieved 0 teleports; chose min validation teleports_sum "
            "then min avg_waiting_time_s among checkpoints with 0 safety_violations"
        )
    return best_row, criterion


def run_validation(workers: int, scenarios: Optional[list[str]] = None, seeds: Optional[list[int]] = None, ckpt_filter: Optional[list[str]] = None) -> Path:
    """Evaluate all checkpoints on held-out validation seeds and copy best model."""
    cfg = load_config()
    stage_cfg = cfg["training"]["stage_a"]
    stage_dir = ROOT / stage_cfg["results_dir"]
    val_dir = generate_validation_demand(cfg)
    val_seeds, _ = validate_seed_separation(cfg)

    use_scenarios = scenarios or list(SCENARIOS)
    use_seeds = seeds or val_seeds
    ckpts = discover_checkpoints(stage_dir)
    if ckpt_filter:
        ckpts = [c for c in ckpts if c[0] in set(ckpt_filter)]

    tasks = [
        (label, step, str(path), "val", sc, seed, str(val_dir), False)
        for label, step, path in ckpts
        for sc in use_scenarios
        for seed in use_seeds
    ]
    print(f"Running validation: {len(ckpts)} checkpoints x {len(use_scenarios)} scenarios x {len(use_seeds)} val seeds = {len(tasks)} runs", flush=True)

    rows: list[dict] = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r, _ = _eval_worker(t)
            rows.append(r)
            print(f"VAL | {r['checkpoint']} | {r['scenario']:7s} | seed={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futures):
                r, _ = fut.result()
                rows.append(r)
                print(f"VAL | {r['checkpoint']} | {r['scenario']:7s} | seed={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)

    val_df = pd.DataFrame(rows).sort_values(["step", "scenario", "seed"]).reset_index(drop=True)
    val_df.to_csv(stage_dir / "validation_runs.csv", index=False)

    val_summary = (
        val_df.groupby(["checkpoint", "step"], as_index=False)
        .agg(
            runs=("seed", "count"),
            avg_travel_time_s_mean=("avg_travel_time_s", "mean"),
            avg_waiting_time_s_mean=("avg_waiting_time_s", "mean"),
            avg_waiting_time_s_std=("avg_waiting_time_s", "std"),
            max_waiting_time_s_mean=("max_waiting_time_s", "mean"),
            avg_queue_length_mean=("avg_queue_length", "mean"),
            throughput_per_hour_mean=("throughput_per_hour", "mean"),
            num_phase_switches_mean=("num_phase_switches", "mean"),
            safety_violations_sum=("safety_violations", "sum"),
            teleports_sum=("teleports", "sum"),
        )
        .sort_values("step")
        .reset_index(drop=True)
    )

    best_row, criterion = select_best_checkpoint(val_summary)
    best_ckpt = str(best_row["checkpoint"])
    best_path = next(p for lbl, _st, p in ckpts if lbl == best_ckpt)

    val_summary["is_best"] = val_summary["checkpoint"] == best_ckpt
    val_summary.to_csv(stage_dir / "validation_summary.csv", index=False)

    best_dest = stage_dir / "best_stage_a_ppo.zip"
    shutil.copy2(best_path, best_dest)

    selection_meta = {
        "best_checkpoint": best_ckpt,
        "best_step": int(best_row["step"]),
        "source_path": str(best_path),
        "best_model_path": str(best_dest),
        "selection_criterion": criterion,
        "val_seeds": [int(s) for s in use_seeds],
        "val_avg_waiting_time_s": round(float(best_row["avg_waiting_time_s_mean"]), 3),
        "val_avg_travel_time_s": round(float(best_row["avg_travel_time_s_mean"]), 3),
        "val_max_waiting_time_s": round(float(best_row["max_waiting_time_s_mean"]), 3),
        "val_teleports_sum": int(best_row["teleports_sum"]),
    }
    with open(stage_dir / "validation_selected.json", "w", encoding="utf-8") as f:
        json.dump(selection_meta, f, indent=2)

    plot_validation_curve(val_summary, best_ckpt, stage_dir / "validation_curve.png")
    print(f"Selected best checkpoint strictly from validation: {best_ckpt} (step={best_row['step']}, val_avg_wait={best_row['avg_waiting_time_s_mean']:.2f}s) -> {best_dest}", flush=True)
    return best_dest


def run_test(workers: int, model_path: Optional[Path] = None, scenarios: Optional[list[str]] = None, seeds: Optional[list[int]] = None) -> None:
    """Evaluate the chosen Stage A model ONCE on held-out test seeds and compare vs 60s baselines."""
    cfg = load_config()
    stage_cfg = cfg["training"]["stage_a"]
    stage_dir = ROOT / stage_cfg["results_dir"]
    demand_dir = ROOT / cfg["demand"]["output_dir"]
    _, test_seeds = validate_seed_separation(cfg)

    use_scenarios = scenarios or list(SCENARIOS)
    use_seeds = seeds or test_seeds
    chosen_model = model_path or (stage_dir / "best_stage_a_ppo.zip")
    if not chosen_model.exists():
        raise FileNotFoundError(f"Chosen model not found at {chosen_model}; run validation first.")

    ckpt_step = int(stage_cfg["long_train_timesteps"])
    sel_json = stage_dir / "validation_selected.json"
    if sel_json.exists() and model_path is None:
        meta = json.loads(sel_json.read_text(encoding="utf-8"))
        ckpt_step = int(meta["best_step"])

    tasks = [
        (chosen_model.stem, ckpt_step, str(chosen_model), "test", sc, seed, str(demand_dir), True)
        for sc in use_scenarios
        for seed in use_seeds
    ]
    print(f"Running final test evaluation on {chosen_model.name}: {len(tasks)} runs (seeds={use_seeds})", flush=True)

    run_rows: list[dict] = []
    junction_rows: list[dict] = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r, j_rows = _eval_worker(t)
            run_rows.append(r)
            junction_rows.extend(j_rows)
            print(f"TEST | {r['scenario']:7s} | seed={r['seed']} | travel={r['avg_travel_time_s']:5.1f}s | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | avgG={r['avg_green_length_s']:4.1f}s | sw={r['num_phase_switches']} | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futures):
                r, j_rows = fut.result()
                run_rows.append(r)
                junction_rows.extend(j_rows)
                print(f"TEST | {r['scenario']:7s} | seed={r['seed']} | travel={r['avg_travel_time_s']:5.1f}s | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | avgG={r['avg_green_length_s']:4.1f}s | sw={r['num_phase_switches']} | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)

    test_df = pd.DataFrame(run_rows).sort_values(["scenario", "seed"]).reset_index(drop=True)
    test_df.to_csv(stage_dir / "test_runs.csv", index=False)

    test_summary = build_summary(test_df)
    avg_green_summary = test_df.groupby(
        ["max_green_s", "controller", "scenario"], as_index=False
    ).agg(
        avg_green_length_s_mean=("avg_green_length_s", "mean"),
        avg_green_length_s_std=("avg_green_length_s", "std"),
    )
    test_summary = test_summary.merge(avg_green_summary, on=["max_green_s", "controller", "scenario"], how="left")
    test_summary.to_csv(stage_dir / "test_summary.csv", index=False)

    j_df = pd.DataFrame(junction_rows).sort_values(["scenario", "seed", "junction_id", "phase"]).reset_index(drop=True)
    j_df.to_csv(stage_dir / "test_junction_phases.csv", index=False)

    j_summary = (
        j_df.groupby(["scenario", "junction_id", "phase"], as_index=False)
        .agg(
            picks_mean=("picks", "mean"),
            picks_std=("picks", "std"),
            pick_pct_mean=("pick_pct", "mean"),
            avg_green_s_mean=("avg_green_s", "mean"),
            avg_green_s_std=("avg_green_s", "std"),
            green_time_pct_mean=("green_time_pct", "mean"),
            junction_overall_avg_green_s_mean=("junction_overall_avg_green_s", "mean"),
            junction_max_wait_s_mean=("junction_max_wait_s", "mean"),
            junction_max_wait_s_worst=("junction_max_wait_s", "max"),
        )
    )
    j_summary.to_csv(stage_dir / "test_junction_summary.csv", index=False)

    baselines_60_path = ROOT / cfg["baselines"]["results_dir"] / "runs_60s.csv"
    if baselines_60_path.exists() and set(use_scenarios) == set(SCENARIOS):
        base_df = pd.read_csv(baselines_60_path)
        common_cols = [
            "max_green_s", "controller", "scenario", "seed",
            "avg_travel_time_s", "avg_waiting_time_s", "max_waiting_time_s",
            "avg_queue_length", "avg_waiting_to_enter", "max_waiting_to_enter",
            "avg_depart_delay_s", "throughput_per_hour", "num_phase_switches",
            "safety_violations", "teleports",
        ]
        comp_runs = pd.concat([base_df[common_cols], test_df[common_cols]], ignore_index=True)
        comp_summary = build_summary(comp_runs)
        ctrl_order = {"fixed_time": 0, "coordinated_fixed_time": 1, "max_pressure": 2, "stage_a_ppo": 3}
        sc_order = {name: i for i, name in enumerate(SCENARIOS)}
        comp_summary = comp_summary.sort_values(
            by=["scenario", "controller"],
            key=lambda c: c.map(sc_order) if c.name == "scenario" else c.map(ctrl_order),
        ).reset_index(drop=True)
        comp_summary.to_csv(stage_dir / "comparison_vs_baselines_60s.csv", index=False)
        plot_baseline_comparison(comp_summary, stage_dir / "comparison_vs_baselines_60s.png")

    if set(use_scenarios) == set(SCENARIOS):
        plot_phase_usage(j_summary, list(cfg["network"]["junction_ids"]), stage_dir / "phase_usage_chart.png")

    print(f"Saved test evaluation CSVs and charts to {stage_dir}", flush=True)


def main() -> None:
    """CLI entrypoint for validation checkpoint selection and final test evaluation."""
    parser = argparse.ArgumentParser(description="Validate checkpoints and evaluate Stage A PPO.")
    parser.add_argument("--mode", choices=["validate", "test", "all"], default="all")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--ckpts", nargs="+", default=None)
    args = parser.parse_args()

    if args.mode in ("validate", "all"):
        best_model = run_validation(
            workers=args.workers,
            scenarios=args.scenarios,
            seeds=args.seeds,
            ckpt_filter=args.ckpts,
        )
    else:
        best_model = Path(args.model) if args.model else None

    if args.mode in ("test", "all"):
        run_test(
            workers=args.workers,
            model_path=best_model if args.mode == "validate" else (Path(args.model) if args.model else None),
            scenarios=args.scenarios,
            seeds=args.seeds,
        )


if __name__ == "__main__":
    main()
