"""Deterministic validation checkpoint selection, test evaluation, and cross-controller comparison."""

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
    DualRingRunRecorder,
    PHASE_SHORT,
    SCENARIOS,
    aggregate_junction_summary,
    aggregate_movement_summary,
    build_summary,
    check_trace_safety,
    classify_state,
    load_phase_state_map,
    parse_tripinfo,
    summarize_junction_metrics,
    summarize_trace_lost_time,
)
from demand.generate_demand import generate_scenario_file
from envs.safe_env import SafeSumoEnvironment, load_config, load_network_foes, resolve_exp_run_dir

EXPERIMENT_CONTROLLER_NAMES = {
    "stage_a": "stage_a_ppo",
    "exp_a": "exp_a_fairness_reward",
    "exp_b": "exp_b_hard_guard",
    "exp_c": "exp_c_fairness_obs",
    "exp_d": "exp_d_fairness_obs_guard",
    "exp_e_small": "exp_e_small",
    "exp_e_medium": "exp_e_medium",
    "exp_e_large": "exp_e_large",
    "stage_b": "stage_b_ppo",
    "stage_c1": "stage_c1_pressure",
    "stage_c2": "stage_c2_shared",
    "stage_c1_dr": "stage_c1_dr",
}
EXP_E_VARIANTS = ("exp_e_small", "exp_e_medium", "exp_e_large")
ACTIVE_COMPARE_EXPS = ("stage_a", "exp_b", "exp_c", "exp_e_small", "exp_e_medium", "exp_e_large", "stage_b", "stage_c1", "stage_c2")
_MODEL_CACHE: dict[str, PPO] = {}


def _get_cached_model(model_path: str) -> PPO:
    """Load PPO model once per worker process and keep PyTorch single-threaded."""
    if model_path not in _MODEL_CACHE:
        torch.set_num_threads(1)
        _MODEL_CACHE[model_path] = PPO.load(model_path, device="cpu")
    return _MODEL_CACHE[model_path]


def _best_model_filename(exp_name: str) -> str:
    """Return consistent winning checkpoint filename for the experiment."""
    return "best_stage_a_ppo.zip" if exp_name == "stage_a" else f"best_{exp_name}_ppo.zip"


def validate_seed_separation(
    cfg: dict, exp_name: str = "stage_a", train_seed_override: Optional[int] = None
) -> tuple[list[int], list[int]]:
    """Ensure training, validation, and test seeds are strictly disjoint."""
    exp_cfg = cfg["training"][exp_name]
    test_seeds = [int(s) for s in cfg["demand"]["seeds"]]
    val_seeds = [int(s) for s in exp_cfg["val_seeds"]]
    train_seed_start = (
        int(train_seed_override) if train_seed_override is not None else int(exp_cfg["train_seed_start"])
    )

    overlap = set(test_seeds) & set(val_seeds)
    if overlap:
        raise ValueError(f"Validation and test seeds overlap: {sorted(overlap)}")
    if max(test_seeds) >= train_seed_start or max(val_seeds) >= train_seed_start:
        raise ValueError("Both validation and test seeds must be strictly below train_seed_start")
    return val_seeds, test_seeds


def generate_validation_demand(cfg: dict, exp_name: str = "stage_a", overwrite: bool = False) -> Path:
    """Create the held-out 1-hour + 5-min warmup validation route files in demand/val/."""
    val_seeds, _ = validate_seed_separation(cfg, exp_name=exp_name)
    val_dir = ROOT / cfg["training"][exp_name]["val_demand_dir"]
    val_dir.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        for seed in val_seeds:
            out_path = val_dir / f"{scenario}_seed{seed}.rou.xml"
            if overwrite or not out_path.exists() or out_path.stat().st_size == 0:
                generate_scenario_file(cfg, scenario, seed, out_path)
    return val_dir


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
    exp_name: str = "stage_a",
    bottleneck_cfg: dict | None = None,
) -> tuple[dict, list[dict]]:
    """Run one deterministic PPO episode under experiment settings and collect full dual-ring metrics."""
    exp_cfg = cfg["training"][exp_name]
    ctrl_name = EXPERIMENT_CONTROLLER_NAMES.get(exp_name, f"{exp_name}_ppo")
    demand_cfg = cfg["demand"]
    timings = cfg["signal_timings"]
    min_green_s = int(timings["min_green"])
    max_green_s = int(timings["max_green"])
    dec_step_s = int(exp_cfg.get("delta_time", timings["delta_time"]))
    warmup_s = int(demand_cfg["warmup_seconds"])
    measure_s = int(demand_cfg["measure_seconds"])
    total_s = warmup_s + measure_s
    route_file = str(route_dir / f"{scenario}_seed{seed}.rou.xml")
    j_ids = list(cfg["network"]["junction_ids"])

    recorder = DualRingRunRecorder(
        cfg=cfg,
        controller_name=ctrl_name,
        scenario=scenario,
        seed=seed,
        warmup_s=warmup_s,
        total_s=total_s,
        min_green_s=min_green_s,
        max_green_s=max_green_s,
        decision_step_s=dec_step_s,
        phase_map=phase_map,
        allow_initial_mid_cycle=False,
        bottleneck_cfg=bottleneck_cfg,
        collect_junction_stats=collect_junction_stats,
    )
    model = _get_cached_model(ckpt_path)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tripinfo_path = Path(tmp) / "tripinfo.xml"
        env = SafeSumoEnvironment(
            route_file=route_file,
            num_seconds=total_s,
            delta_time=dec_step_s,
            fixed_ts=False,
            single_agent=False,
            reward_fn=str(exp_cfg["reward_fn"]),
            fairness_threshold_s=float(exp_cfg.get("fairness_threshold_s", 90.0)),
            fairness_weight=float(exp_cfg.get("fairness_weight", 0.0)),
            switch_penalty_weight=float(exp_cfg.get("switch_penalty_weight", 0.0)),
            pressure_weight=float(exp_cfg.get("pressure_weight", 0.0)),
            neighbour_reward_weight=float(exp_cfg.get("neighbour_reward_weight", 0.0)),
            guard_max_red_wait=int(exp_cfg.get("guard_max_red_wait", 0)),
            obs_include_max_wait=bool(exp_cfg.get("obs_include_max_wait", False)),
            obs_max_wait_norm_s=float(exp_cfg.get("obs_max_wait_norm_s", 180.0)),
            obs_include_neighbours=bool(exp_cfg.get("obs_include_neighbours", False)),
            add_system_info=False,
            add_per_agent_info=False,
            step_callback=recorder.on_step,
            track_spillback_exposure=True,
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
            recorder.attach(env)
            done = {"__all__": False}
            while not done["__all__"]:
                obs_arr = np.stack([obs_dict[j] for j in j_ids], axis=0).astype(np.float32)
                actions, _ = model.predict(obs_arr, deterministic=True)
                action_dict = {j_id: int(actions[i]) for i, j_id in enumerate(j_ids)}
                recorder.record_pair_choices(env.sim_step, action_dict)
                obs_dict, _rews, done, _infos = env.step(action_dict)
            ep_info = {
                "guard_overrides": int(env.guard_override_count),
                **env.get_spillback_stats(),
            }
        finally:
            env.close()

        run_row, junction_rows, movement_rows, pair_rows = recorder.finalize(
            tripinfo_path=tripinfo_path,
            route_file=Path(route_file),
            foes=foes,
            phase_map=phase_map,
            timings=timings,
            ep_info=ep_info,
            collect_details=collect_junction_stats,
            spillback_enabled_val=bool(timings.get("spillback_enabled", True)),
            countdown_enabled=False,
            extra_fields={"split": split_name, "checkpoint": ckpt_label, "step": ckpt_step},
        )
    run_row["_movement_rows"] = movement_rows
    run_row["_pair_rows"] = pair_rows
    return run_row, junction_rows


def _eval_worker(task: tuple) -> tuple[dict, list[dict]]:
    """Worker wrapper for parallel deterministic evaluation."""
    ckpt_label, ckpt_step, ckpt_path, split_name, scenario, seed, route_dir_str, collect_j, exp_name = task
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
        exp_name=exp_name,
    )


def discover_checkpoints(exp_dir: Path) -> list[tuple[str, int, Path]]:
    """Return sorted [(label, step, path)] from <exp_dir>/checkpoints/ckpt_*.zip."""
    ckpt_dir = exp_dir / "checkpoints"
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


def plot_validation_curve(
    val_summary_df: pd.DataFrame,
    best_ckpt: Optional[str],
    out_path: Path,
    exp_name: str,
) -> None:
    """Plot validation waiting time and teleports across training checkpoints."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    df = val_summary_df.sort_values("step").reset_index(drop=True)

    axes[0].plot(df["step"], df["avg_waiting_time_s_mean"], marker="o", color="#1f77b4", linewidth=2)
    axes[0].set_title("Validation Mean Waiting Time")
    axes[0].set_xlabel("Training Timesteps")
    axes[0].set_ylabel("Avg Waiting Time (s)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(df["step"], df["max_waiting_time_s_mean"], marker="s", color="#d95f02", linewidth=2)
    axes[1].set_title("Validation Mean Max-Wait")
    axes[1].set_xlabel("Training Timesteps")
    axes[1].set_ylabel("Max Waiting Time (s)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].plot(df["step"], df["teleports_sum"], marker="^", color="#7f0000", linewidth=2)
    axes[2].axhline(0, color="green", linestyle=":", linewidth=1.2, label="0-teleport rule")
    axes[2].set_title("Total Validation Teleports (15 runs)")
    axes[2].set_xlabel("Training Timesteps")
    axes[2].set_ylabel("Total Teleports")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(fontsize=8.5)

    if best_ckpt is not None:
        best_row = df[df["checkpoint"] == best_ckpt].iloc[0]
        for ax, col in [
            (axes[0], "avg_waiting_time_s_mean"),
            (axes[1], "max_waiting_time_s_mean"),
            (axes[2], "teleports_sum"),
        ]:
            ax.scatter([best_row["step"]], [best_row[col]], s=140, color="#2ca02c", zorder=5, label=f"Best ({best_ckpt})")
            ax.legend(fontsize=8.5)
        subtitle = f"{exp_name}: Selected {best_ckpt} (0 validation teleports)"
    else:
        subtitle = f"{exp_name}: NO QUALIFYING CHECKPOINT (all checkpoints had validation teleports > 0)"

    fig.suptitle(subtitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_phase_usage(j_summary_df: pd.DataFrame, j_ids: list[str], out_path: Path, title_label: str) -> None:
    """Plot per-junction P1-P4 pick share (%) and average green length (s)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f")
    phase_colors = {p: palette[i % len(palette)] for i, p in enumerate(PHASE_SHORT)}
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
    axes[0].set_title(f"How Often Each Phase ({PHASE_SHORT[0]}-{PHASE_SHORT[-1]}) Is Picked")
    axes[0].set_ylim(0, 105)
    axes[0].legend(ncol=4, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    bar_w = min(0.2, 0.8 / max(1, len(PHASE_SHORT)))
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
        xs = [pos + (idx - (len(PHASE_SHORT) - 1) / 2.0) * bar_w for pos in x]
        axes[1].bar(xs, vals, bar_w, color=phase_colors[phase], label=phase, edgecolor="black", linewidth=0.3)
    axes[1].axhline(8, color="gray", linestyle=":", linewidth=1.2, label="min_green (8s)")
    axes[1].axhline(60, color="black", linestyle="--", linewidth=1.2, label="max_green (60s)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Average Green Length (s)")
    axes[1].set_title("Average Green Duration per Phase & Junction")
    axes[1].legend(ncol=3, fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"{title_label} Policy Behaviour per Junction (5 Unseen Test Seeds)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_multi_controller_comparison(comp_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot baselines + RL experiments side by side, marking teleport-disqualified controllers."""
    palette = [
        ("fixed_time", "Fixed-Time 60s", "#e66101"),
        ("coordinated_fixed_time", "Coordinated FT 60s", "#2b83ba"),
        ("max_pressure", "Max-Pressure 60s", "#1b7837"),
        ("stage_a_ppo", "Stage A PPO", "#7570b3"),
        ("exp_a_fairness_reward", "Exp A (Fair Reward)", "#e7298a"),
        ("exp_b_hard_guard", "Exp B (90s Guard)", "#17becf"),
        ("exp_c_fairness_obs", "Exp C (Obs+Fair Base)", "#bcbd22"),
        ("exp_d_fairness_obs_guard", "Exp D (Obs+Fair+Guard)", "#8c564b"),
        ("exp_e_small", "Exp E (Switch w=0.2)", "#ff1493"),
        ("exp_e_medium", "Exp E (Switch w=0.5)", "#008080"),
        ("exp_e_large", "Exp E (Switch w=1.5)", "#800080"),
        ("stage_b_ppo", "Stage B (Neighbour Obs)", "#111827"),
        ("stage_c1_pressure", "Stage C1 (Queue-Balance)", "#d62728"),
        ("stage_c2_shared", "Stage C2 (Shared Reward)", "#008b8b"),
    ]
    present = [item for item in palette if item[0] in set(comp_summary["controller"])]
    metrics = [
        ("avg_travel_time_s", "Seconds", "Average Travel Time"),
        ("avg_waiting_time_s", "Seconds", "Average Waiting Time"),
        ("max_waiting_time_s", "Seconds", "Max Waiting Time (Trip Total)"),
        ("avg_queue_length", "Stopped Cars (J1+J2+J3)", "Average Queue Length"),
        ("throughput_per_hour", "Vehicles / Hour", "Throughput per Hour"),
        ("teleports", "Avg Teleports / Run (must be 0 to win)", "Teleports (Reported Separately)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.8))
    x = list(range(len(SCENARIOS)))
    n_bars = len(present)
    width = 0.80 / max(1, n_bars)

    for ax, (col, ylabel, title) in zip(axes.flat, metrics):
        for idx, (ctrl, label, color) in enumerate(present):
            means, stds, disq = [], [], []
            for sc in SCENARIOS:
                row = comp_summary[(comp_summary["controller"] == ctrl) & (comp_summary["scenario"] == sc)]
                means.append(float(row[f"{col}_mean"].iloc[0]))
                stds.append(float(row[f"{col}_std"].iloc[0]))
                disq.append(float(row["teleports_total"].iloc[0]) > 0)

            offset = (idx - (n_bars - 1) / 2.0) * width
            xs = [pos + offset for pos in x]
            bars = ax.bar(xs, means, width, yerr=stds, capsize=2, label=label, color=color, edgecolor="black", linewidth=0.4)
            for bar, is_disq in zip(bars, disq):
                if is_disq:
                    bar.set_hatch("//")
                    bar.set_alpha(0.72)

        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=min(4, len(present)), fontsize=9)
    present_set = set(comp_summary["controller"])
    if "stage_c1_pressure" in present_set or "stage_c2_shared" in present_set:
        title_prefix = "Stage C (Queue-Balance / Shared Reward) vs Stage B / Exp C / 60s Baselines"
    elif "stage_b_ppo" in present_set:
        title_prefix = "Stage B (Neighbour Obs) vs Exp C / Exp E / Stage A / 60s Baselines"
    else:
        title_prefix = "Exp E (Switching Penalty) & Exp C Base vs Exp B / Stage A / 60s Baselines"
    fig.suptitle(
        f"{title_prefix} (5 Test Seeds; hatched = teleports > 0)",
        fontsize=12.5,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_guard_overrides_comparison(comp_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot 90s anti-starvation guard overrides per run across Max-Pressure, Exp B, Exp C, and Exp D."""
    candidates = [
        ("max_pressure", "Max-Pressure 60s", "#1b7837"),
        ("exp_b_hard_guard", "Exp B (90s Guard)", "#17becf"),
        ("exp_c_fairness_obs", "Exp C (No Guard)", "#bcbd22"),
        ("exp_d_fairness_obs_guard", "Exp D (Obs+Fair+Guard)", "#8c564b"),
    ]
    present = [c for c in candidates if c[0] in set(comp_summary["controller"]) and "guard_overrides_mean" in comp_summary.columns]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = list(range(len(SCENARIOS)))
    n_bars = len(present)
    width = 0.72 / max(1, n_bars)

    for idx, (ctrl, label, color) in enumerate(present):
        means, stds = [], []
        for sc in SCENARIOS:
            row = comp_summary[(comp_summary["controller"] == ctrl) & (comp_summary["scenario"] == sc)]
            means.append(float(row["guard_overrides_mean"].iloc[0]))
            stds.append(float(row["guard_overrides_std"].iloc[0]) if "guard_overrides_std" in row else 0.0)
        offset = (idx - (n_bars - 1) / 2.0) * width
        xs = [pos + offset for pos in x]
        ax.bar(xs, means, width, yerr=stds, capsize=3, label=label, color=color, edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
    ax.set_ylabel("90s Guard Overrides / Run (3900s episode)")
    ax.set_title("Reliance on the 90s Anti-Starvation Hand Rule (Lower = Less Hand-Holding)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=len(present), fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_paired_comparison(
    all_runs: pd.DataFrame,
    baseline_ctrl: str = "max_pressure",
    rl_order: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each RL controller against a reference controller seed by seed on identical scenarios & seeds."""
    base_df = all_runs[all_runs["controller"] == baseline_ctrl].copy()
    if base_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    for col, default_val in (("guard_overrides", 0), ("lost_time_total_s", float("nan")), ("num_phase_switches", 0)):
        if col not in base_df.columns:
            base_df[col] = default_val

    prefix_map = {
        "max_pressure": "mp",
        "actuated_dual_ring": "act",
        "coordinated_fixed_time": "cft",
        "coordinated_fixed_time_cd": "cft_cd",
    }
    prefix = prefix_map.get(baseline_ctrl, "base")
    default_order = [
        "stage_a_ppo",
        "exp_a_fairness_reward",
        "exp_b_hard_guard",
        "exp_c_fairness_obs",
        "exp_d_fairness_obs_guard",
        "exp_e_small",
        "exp_e_medium",
        "exp_e_large",
        "stage_b_ppo",
        "stage_c1_pressure",
        "stage_c2_shared",
        "stage_c1_dr",
    ]
    present_rl = [
        c for c in (rl_order or default_order)
        if c in set(all_runs["controller"]) and c != baseline_ctrl
    ]
    sc_rank = {name: i for i, name in enumerate(SCENARIOS)}

    opt_cols = (
        ("guard_overrides", 0),
        ("lost_time_total_s", float("nan")),
        ("num_phase_switches", 0),
        ("residual_queue_after_green_mean", float("nan")),
        ("residual_queue_after_green_max", 0),
        ("collapsed", False),
    )
    for col, default_val in opt_cols:
        if col not in base_df.columns:
            base_df[col] = default_val

    pair_rows: list[dict] = []
    for ctrl in present_rl:
        rl_df = all_runs[all_runs["controller"] == ctrl].copy()
        for col, default_val in opt_cols:
            if col not in rl_df.columns:
                rl_df[col] = default_val

        merged = rl_df.merge(
            base_df[
                [
                    "scenario",
                    "seed",
                    "avg_waiting_time_s",
                    "avg_travel_time_s",
                    "max_waiting_time_s",
                    "throughput_per_hour",
                    "num_phase_switches",
                    "lost_time_total_s",
                    "guard_overrides",
                    "residual_queue_after_green_mean",
                    "residual_queue_after_green_max",
                    "collapsed",
                    "teleports",
                ]
            ],
            on=["scenario", "seed"],
            suffixes=("_rl", "_base"),
        )
        for row in merged.itertuples(index=False):
            wait_diff = round(float(row.avg_waiting_time_s_rl) - float(row.avg_waiting_time_s_base), 3)
            base_wait = float(row.avg_waiting_time_s_base)
            wait_diff_pct = round(100.0 * wait_diff / base_wait, 2) if base_wait > 0 else 0.0
            rl_tel = int(row.teleports_rl)
            base_tel = int(row.teleports_base)
            rl_ok = (rl_tel == 0) and (not bool(row.collapsed_rl))
            base_ok = (base_tel == 0) and (not bool(row.collapsed_base))

            # Respect strict 0-teleport & 0-collapse winner eligibility even on individual seeds.
            if not rl_ok and base_ok:
                winner = baseline_ctrl
            elif not base_ok and rl_ok:
                winner = "rl"
            elif not rl_ok and not base_ok:
                winner = baseline_ctrl if (rl_tel > 0 and base_tel == 0) else ("rl" if (base_tel > 0 and rl_tel == 0) else "DISQUALIFIED")
            elif abs(wait_diff) <= 1e-6:
                winner = "tie"
            elif wait_diff < 0:
                winner = "rl"
            else:
                winner = baseline_ctrl

            pair_rows.append(
                {
                    "controller": ctrl,
                    "baseline": baseline_ctrl,
                    "scenario": row.scenario,
                    "seed": int(row.seed),
                    "rl_avg_wait_s": round(float(row.avg_waiting_time_s_rl), 2),
                    f"{prefix}_avg_wait_s": round(base_wait, 2),
                    "wait_diff_s": wait_diff,
                    "wait_diff_pct": wait_diff_pct,
                    "rl_avg_travel_s": round(float(row.avg_travel_time_s_rl), 2),
                    f"{prefix}_avg_travel_s": round(float(row.avg_travel_time_s_base), 2),
                    "travel_diff_s": round(float(row.avg_travel_time_s_rl) - float(row.avg_travel_time_s_base), 3),
                    "rl_max_wait_s": round(float(row.max_waiting_time_s_rl), 2),
                    f"{prefix}_max_wait_s": round(float(row.max_waiting_time_s_base), 2),
                    "max_wait_diff_s": round(float(row.max_waiting_time_s_rl) - float(row.max_waiting_time_s_base), 2),
                    "rl_throughput_per_hour": round(float(row.throughput_per_hour_rl), 1),
                    f"{prefix}_throughput_per_hour": round(float(row.throughput_per_hour_base), 1),
                    "throughput_diff": round(float(row.throughput_per_hour_rl) - float(row.throughput_per_hour_base), 1),
                    "rl_res_q_mean": float(row.residual_queue_after_green_mean_rl),
                    f"{prefix}_res_q_mean": float(row.residual_queue_after_green_mean_base),
                    "rl_res_q_max": int(row.residual_queue_after_green_max_rl),
                    f"{prefix}_res_q_max": int(row.residual_queue_after_green_max_base),
                    "rl_collapsed": bool(row.collapsed_rl),
                    f"{prefix}_collapsed": bool(row.collapsed_base),
                    "rl_switches": int(row.num_phase_switches_rl),
                    f"{prefix}_switches": int(row.num_phase_switches_base),
                    "switches_diff": int(row.num_phase_switches_rl) - int(row.num_phase_switches_base),
                    "rl_lost_time_s": float(row.lost_time_total_s_rl),
                    f"{prefix}_lost_time_s": float(row.lost_time_total_s_base),
                    "lost_time_diff_s": float(row.lost_time_total_s_rl) - float(row.lost_time_total_s_base),
                    "rl_guard_overrides": int(row.guard_overrides_rl),
                    f"{prefix}_guard_overrides": int(row.guard_overrides_base),
                    "overrides_diff": int(row.guard_overrides_rl) - int(row.guard_overrides_base),
                    "rl_teleports": rl_tel,
                    f"{prefix}_teleports": base_tel,
                    "pair_winner": winner,
                }
            )

    if not pair_rows:
        return pd.DataFrame(), pd.DataFrame()

    ctrl_rank = {name: i for i, name in enumerate(default_order)}
    runs_out = (
        pd.DataFrame(pair_rows)
        .sort_values(
            by=["controller", "scenario", "seed"],
            key=lambda c: c.map(ctrl_rank) if c.name == "controller" else c.map(sc_rank) if c.name == "scenario" else c,
        )
        .reset_index(drop=True)
    )

    sum_rows: list[dict] = []
    for (ctrl, sc), grp in runs_out.groupby(["controller", "scenario"], sort=False):
        sum_rows.append(
            {
                "controller": ctrl,
                "baseline": baseline_ctrl,
                "scenario": sc,
                "seeds_total": len(grp),
                "rl_wins": int((grp["pair_winner"] == "rl").sum()),
                f"{prefix}_wins": int((grp["pair_winner"] == baseline_ctrl).sum()),
                "ties": int((grp["pair_winner"] == "tie").sum()),
                "wait_diff_mean_s": round(float(grp["wait_diff_s"].mean()), 3),
                "wait_diff_std_s": round(float(grp["wait_diff_s"].std(ddof=1)) if len(grp) > 1 else 0.0, 3),
                "wait_diff_min_s": round(float(grp["wait_diff_s"].min()), 3),
                "wait_diff_max_s": round(float(grp["wait_diff_s"].max()), 3),
                "wait_diff_pct_mean": round(float(grp["wait_diff_pct"].mean()), 2),
                "travel_diff_mean_s": round(float(grp["travel_diff_s"].mean()), 3),
                "travel_diff_std_s": round(float(grp["travel_diff_s"].std(ddof=1)) if len(grp) > 1 else 0.0, 3),
                "max_wait_diff_mean_s": round(float(grp["max_wait_diff_s"].mean()), 2),
                "rl_switches_mean": round(float(grp["rl_switches"].mean()), 2),
                f"{prefix}_switches_mean": round(float(grp[f"{prefix}_switches"].mean()), 2),
                "switches_diff_mean": round(float(grp["switches_diff"].mean()), 2),
                "rl_lost_time_mean_s": round(float(grp["rl_lost_time_s"].mean()), 2),
                f"{prefix}_lost_time_mean_s": round(float(grp[f"{prefix}_lost_time_s"].mean()), 2),
                "lost_time_diff_mean_s": round(float(grp["lost_time_diff_s"].mean()), 2),
                "rl_overrides_mean": round(float(grp["rl_guard_overrides"].mean()), 2),
                f"{prefix}_overrides_mean": round(float(grp[f"{prefix}_guard_overrides"].mean()), 2),
                "overrides_diff_mean": round(float(grp["overrides_diff"].mean()), 2),
                "rl_teleports_total": int(grp["rl_teleports"].sum()),
                f"{prefix}_teleports_total": int(grp[f"{prefix}_teleports"].sum()),
            }
        )

    summary_out = (
        pd.DataFrame(sum_rows)
        .sort_values(
            by=["controller", "scenario"],
            key=lambda c: c.map(ctrl_rank) if c.name == "controller" else c.map(sc_rank),
        )
        .reset_index(drop=True)
    )
    return runs_out, summary_out


def select_best_checkpoint(val_summary: pd.DataFrame) -> tuple[Optional[pd.Series], str]:
    """Fixed selection rule: lowest validation avg wait among checkpoints with 0 teleports, 0 collapses & 0 violations."""
    mask = (val_summary["safety_violations_sum"] == 0) & (val_summary["teleports_sum"] == 0)
    if "collapsed_runs_sum" in val_summary.columns:
        mask = mask & (val_summary["collapsed_runs_sum"] == 0)
    qualifying = val_summary[mask]
    if qualifying.empty:
        return (
            None,
            "NO_QUALIFYING_CHECKPOINT: no checkpoint achieved 0 validation teleports, 0 collapsed runs, and 0 safety violations",
        )
    best_row = qualifying.sort_values(
        ["avg_waiting_time_s_mean", "avg_travel_time_s_mean", "max_waiting_time_s_mean"]
    ).iloc[0]
    return (
        best_row,
        "lowest validation avg_waiting_time_s among checkpoints with 0 validation teleports, 0 collapsed runs, and 0 safety violations",
    )


def run_validation(
    workers: int,
    exp_name: str = "stage_a",
    scenarios: Optional[list[str]] = None,
    seeds: Optional[list[int]] = None,
    ckpt_filter: Optional[list[str]] = None,
    train_seed: Optional[int] = None,
    results_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Evaluate all checkpoints on held-out validation seeds under strict 0-teleport rule."""
    cfg = load_config()
    exp_cfg = cfg["training"][exp_name]
    effective_seed = int(train_seed) if train_seed is not None else int(exp_cfg["train_seed_start"])
    exp_dir = resolve_exp_run_dir(cfg, exp_name, train_seed=effective_seed, results_dir=results_dir)
    val_dir = generate_validation_demand(cfg, exp_name=exp_name)
    val_seeds, _ = validate_seed_separation(cfg, exp_name=exp_name, train_seed_override=effective_seed)

    use_scenarios = scenarios or list(SCENARIOS)
    use_seeds = seeds or val_seeds
    ckpts = discover_checkpoints(exp_dir)
    if ckpt_filter:
        ckpts = [c for c in ckpts if c[0] in set(ckpt_filter)]

    tasks = [
        (label, step, str(path), "val", sc, seed, str(val_dir), False, exp_name)
        for label, step, path in ckpts
        for sc in use_scenarios
        for seed in use_seeds
    ]
    print(f"[{exp_name}] Running validation: {len(ckpts)} ckpts x {len(use_scenarios)} scenarios x {len(use_seeds)} seeds = {len(tasks)} runs", flush=True)

    rows: list[dict] = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r, _ = _eval_worker(t)
            r.pop("_movement_rows", None)
            r.pop("_pair_rows", None)
            rows.append(r)
            print(f"VAL[{exp_name}] | {r['checkpoint']} | {r['scenario']:7s} | seed={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | tput={r['throughput_pct_demand']:5.1f}% | resQ={r['residual_queue_after_green_mean']:4.2f}({r['residual_queue_after_green_max']:2d}) | col={int(r['collapsed'])} | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futures):
                r, _ = fut.result()
                r.pop("_movement_rows", None)
                r.pop("_pair_rows", None)
                rows.append(r)
                print(f"VAL[{exp_name}] | {r['checkpoint']} | {r['scenario']:7s} | seed={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | tput={r['throughput_pct_demand']:5.1f}% | resQ={r['residual_queue_after_green_mean']:4.2f}({r['residual_queue_after_green_max']:2d}) | col={int(r['collapsed'])} | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)

    val_df = pd.DataFrame(rows).sort_values(["step", "scenario", "seed"]).reset_index(drop=True)
    val_df.to_csv(exp_dir / "validation_runs.csv", index=False)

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
            throughput_pct_demand_mean=("throughput_pct_demand", "mean"),
            throughput_pct_demand_min=("throughput_pct_demand", "min"),
            residual_queue_after_green_mean_mean=("residual_queue_after_green_mean", "mean"),
            residual_queue_after_green_max_max=("residual_queue_after_green_max", "max"),
            pct_greens_with_residual_mean=("pct_greens_with_residual", "mean"),
            avg_green_length_s_mean=("avg_green_length_s", "mean"),
            cycle_length_s_mean=("cycle_length_s", "mean"),
            split_green_pct_mean=("split_green_pct", "mean"),
            num_phase_switches_mean=("num_phase_switches", "mean"),
            yellow_time_total_s_mean=("yellow_time_total_s", "mean"),
            all_red_time_total_s_mean=("all_red_time_total_s", "mean"),
            lost_time_total_s_mean=("lost_time_total_s", "mean"),
            lost_time_per_junction_s_mean=("lost_time_per_junction_s", "mean"),
            guard_overrides_mean=("guard_overrides", "mean"),
            collapsed_runs_sum=("collapsed", "sum"),
            safety_violations_sum=("safety_violations", "sum"),
            teleports_sum=("teleports", "sum"),
        )
        .sort_values("step")
        .reset_index(drop=True)
    )

    best_row, criterion = select_best_checkpoint(val_summary)
    best_dest = exp_dir / _best_model_filename(exp_name)

    if best_row is None:
        val_summary["is_best"] = False
        val_summary.to_csv(exp_dir / "validation_summary.csv", index=False)
        if best_dest.exists():
            best_dest.unlink()
        selection_meta = {
            "status": "NO_QUALIFYING_CHECKPOINT",
            "exp": exp_name,
            "train_seed": effective_seed,
            "best_checkpoint": None,
            "best_step": None,
            "selection_criterion": criterion,
            "val_seeds": [int(s) for s in use_seeds],
        }
        with open(exp_dir / "validation_selected.json", "w", encoding="utf-8") as f:
            json.dump(selection_meta, f, indent=2)
        plot_validation_curve(val_summary, None, exp_dir / "validation_curve.png", exp_name)
        print(f"[{exp_name}] {criterion}", flush=True)
        return None

    best_ckpt = str(best_row["checkpoint"])
    best_path = next(p for lbl, _st, p in ckpts if lbl == best_ckpt)
    val_summary["is_best"] = val_summary["checkpoint"] == best_ckpt
    val_summary.to_csv(exp_dir / "validation_summary.csv", index=False)
    shutil.copy2(best_path, best_dest)

    selection_meta = {
        "status": "QUALIFIED",
        "exp": exp_name,
        "train_seed": effective_seed,
        "best_checkpoint": best_ckpt,
        "best_step": int(best_row["step"]),
        "source_path": str(best_path),
        "best_model_path": str(best_dest),
        "selection_criterion": criterion,
        "val_seeds": [int(s) for s in use_seeds],
        "val_avg_waiting_time_s": round(float(best_row["avg_waiting_time_s_mean"]), 3),
        "val_avg_travel_time_s": round(float(best_row["avg_travel_time_s_mean"]), 3),
        "val_max_waiting_time_s": round(float(best_row["max_waiting_time_s_mean"]), 3),
        "val_residual_queue_mean": round(float(best_row["residual_queue_after_green_mean_mean"]), 3),
        "val_residual_queue_max": int(best_row["residual_queue_after_green_max_max"]),
        "val_collapsed_runs_sum": int(best_row["collapsed_runs_sum"]),
        "val_teleports_sum": int(best_row["teleports_sum"]),
    }
    with open(exp_dir / "validation_selected.json", "w", encoding="utf-8") as f:
        json.dump(selection_meta, f, indent=2)

    plot_validation_curve(val_summary, best_ckpt, exp_dir / "validation_curve.png", exp_name)

    # Collect per-movement and P1..P8 pair usage telemetry once for the selected checkpoint on validation seeds.
    det_tasks = [
        (best_ckpt, int(best_row["step"]), str(best_path), "val_best", sc, seed, str(val_dir), True, exp_name)
        for sc in use_scenarios
        for seed in use_seeds
    ]
    det_runs, det_movs, det_pairs = [], [], []
    if workers <= 1 or len(det_tasks) <= 1:
        for dt_t in det_tasks:
            r, _ = _eval_worker(dt_t)
            det_movs.extend(r.pop("_movement_rows", []))
            det_pairs.extend(r.pop("_pair_rows", []))
            det_runs.append(r)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(det_tasks))) as pool:
            for r, _ in pool.map(_eval_worker, det_tasks):
                det_movs.extend(r.pop("_movement_rows", []))
                det_pairs.extend(r.pop("_pair_rows", []))
                det_runs.append(r)

    if det_runs:
        det_df = pd.DataFrame(det_runs).sort_values(["scenario", "seed"]).reset_index(drop=True)
        det_df.to_csv(exp_dir / "val_best_runs.csv", index=False)
        build_summary(det_df).to_csv(exp_dir / "val_best_summary.csv", index=False)
    if det_movs:
        m_df = pd.DataFrame(det_movs)
        m_df.to_csv(exp_dir / "val_best_movements.csv", index=False)
        aggregate_movement_summary(m_df).to_csv(exp_dir / "val_best_movement_summary.csv", index=False)
    if det_pairs:
        p_df = pd.DataFrame(det_pairs)
        p_df.to_csv(exp_dir / "val_best_pairs.csv", index=False)
        p_df.groupby(["controller", "scenario", "junction_id", "pair"], as_index=False).agg(
            action_picks_mean=("action_picks", "mean"),
            action_pick_pct_mean=("action_pick_pct", "mean"),
            executed_pair_s_mean=("executed_pair_s", "mean"),
            executed_active_pct_mean=("executed_active_pct", "mean"),
        ).to_csv(exp_dir / "val_best_pair_summary.csv", index=False)

    print(
        f"[{exp_name}] Selected best checkpoint: {best_ckpt} "
        f"(step={best_row['step']}, val_avg_wait={best_row['avg_waiting_time_s_mean']:.2f}s, "
        f"resQ={best_row['residual_queue_after_green_mean_mean']:.2f}, col=0, val_tel=0) -> {best_dest}",
        flush=True,
    )
    return best_dest


def run_test(
    workers: int,
    exp_name: str = "stage_a",
    model_path: Optional[Path] = None,
    scenarios: Optional[list[str]] = None,
    seeds: Optional[list[int]] = None,
    train_seed: Optional[int] = None,
    results_dir: Optional[Path] = None,
) -> None:
    """Evaluate the chosen experiment model ONCE on held-out test seeds and save metrics + plots."""
    cfg = load_config()
    exp_cfg = cfg["training"][exp_name]
    effective_seed = int(train_seed) if train_seed is not None else int(exp_cfg["train_seed_start"])
    exp_dir = resolve_exp_run_dir(cfg, exp_name, train_seed=effective_seed, results_dir=results_dir)
    demand_dir = ROOT / cfg["demand"]["output_dir"]
    _, test_seeds = validate_seed_separation(cfg, exp_name=exp_name, train_seed_override=effective_seed)

    use_scenarios = scenarios or list(SCENARIOS)
    use_seeds = seeds or test_seeds
    chosen_model = model_path or (exp_dir / _best_model_filename(exp_name))
    if not chosen_model.exists():
        raise FileNotFoundError(f"No qualifying model at {chosen_model}; cannot evaluate on test seeds.")

    ckpt_step = int(exp_cfg["long_train_timesteps"])
    sel_json = exp_dir / "validation_selected.json"
    if chosen_model.stem.startswith("ckpt_"):
        try:
            ckpt_step = int(chosen_model.stem.split("_")[1])
        except (IndexError, ValueError):
            pass
    elif sel_json.exists() and model_path is None:
        meta = json.loads(sel_json.read_text(encoding="utf-8"))
        if meta.get("status") == "NO_QUALIFYING_CHECKPOINT":
            raise RuntimeError(f"Experiment {exp_name} has no qualifying 0-teleport checkpoint; skipping test.")
        ckpt_step = int(meta["best_step"])

    tasks = [
        (chosen_model.stem, ckpt_step, str(chosen_model), "test", sc, seed, str(demand_dir), True, exp_name)
        for sc in use_scenarios
        for seed in use_seeds
    ]
    print(f"[{exp_name}] Final test evaluation on {chosen_model.name}: {len(tasks)} runs (seeds={use_seeds})", flush=True)

    run_rows: list[dict] = []
    junction_rows: list[dict] = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r, j_rows = _eval_worker(t)
            r.pop("_movement_rows", None)
            r.pop("_pair_rows", None)
            run_rows.append(r)
            junction_rows.extend(j_rows)
            print(f"TEST[{exp_name}] | {r['scenario']:7s} | seed={r['seed']} | travel={r['avg_travel_time_s']:5.1f}s | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | avgG={r['avg_green_length_s']:4.1f}s | ov={r['guard_overrides']:2d} | sw={r['num_phase_switches']} | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futures):
                r, j_rows = fut.result()
                r.pop("_movement_rows", None)
                r.pop("_pair_rows", None)
                run_rows.append(r)
                junction_rows.extend(j_rows)
                print(f"TEST[{exp_name}] | {r['scenario']:7s} | seed={r['seed']} | travel={r['avg_travel_time_s']:5.1f}s | wait={r['avg_waiting_time_s']:5.1f}s | maxW={r['max_waiting_time_s']:5.1f}s | avgG={r['avg_green_length_s']:4.1f}s | ov={r['guard_overrides']:2d} | sw={r['num_phase_switches']} | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)

    test_df = pd.DataFrame(run_rows).sort_values(["scenario", "seed"]).reset_index(drop=True)
    test_df.to_csv(exp_dir / "test_runs.csv", index=False)

    test_summary = build_summary(test_df)
    extra_summary = test_df.groupby(
        ["max_green_s", "controller", "scenario"], as_index=False
    ).agg(
        teleports_total=("teleports", "sum"),
        safety_violations_total=("safety_violations", "sum"),
    )
    extra_summary["winner_eligible"] = (
        (extra_summary["teleports_total"] == 0) & (extra_summary["safety_violations_total"] == 0)
    )
    test_summary = test_summary.merge(extra_summary, on=["max_green_s", "controller", "scenario"], how="left")
    test_summary.to_csv(exp_dir / "test_summary.csv", index=False)

    j_df = pd.DataFrame(junction_rows).sort_values(["scenario", "seed", "junction_id", "phase"]).reset_index(drop=True)
    j_df.to_csv(exp_dir / "test_junction_phases.csv", index=False)

    j_summary = aggregate_junction_summary(j_df)
    j_summary.to_csv(exp_dir / "test_junction_summary.csv", index=False)

    if set(use_scenarios) == set(SCENARIOS):
        plot_phase_usage(j_summary, list(cfg["network"]["junction_ids"]), exp_dir / "phase_usage_chart.png", exp_name.upper())

    print(f"[{exp_name}] Saved test CSVs and phase chart to {exp_dir}", flush=True)


def plot_weight_sweep(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Exp C (w=0) and Exp E small/medium/large validation switches, lost time, and wait."""
    if sweep_df.empty:
        return
    df = sweep_df.sort_values("switch_penalty_weight").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    xs = list(range(len(df)))
    labels = [f"{r.exp}\n(w={r.switch_penalty_weight})" for r in df.itertuples(index=False)]

    axes[0].plot(xs, df["val_switches_mean"], marker="o", color="#1f77b4", linewidth=2, label="Switches / hr")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Phase Switches / Hour (J1+J2+J3)")
    axes[0].set_title("Phase Switches vs Penalty Weight")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(xs, df["val_avg_wait_s"], marker="s", color="#d95f02", linewidth=2, label="Avg Wait (s)")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Validation Avg Waiting Time (s)")
    axes[1].set_title("Avg Waiting Time (Best Validating Ckpt)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].plot(xs, df["val_lost_time_per_junction_s"], marker="^", color="#7570b3", linewidth=2, label="Lost s / jct")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylabel("Lost Time (Yellow+Red s / junction / hr)")
    axes[2].set_title("Clearance Lost Time vs Weight")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Exp E Switching-Penalty Sweep (Held-out Validation Seeds, NO Hard Guard)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def select_best_across_experiments(
    exp_names: tuple[str, ...] = EXP_E_VARIANTS,
    base_exp: str = "exp_c",
    out_dir: Optional[Path] = None,
) -> dict:
    """Apply fixed 0-teleport selection rule across all Exp E weights and checkpoints combined."""
    cfg = load_config()
    summary_dir = out_dir or (ROOT / "results" / "exp_e_summary")
    summary_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[pd.DataFrame] = []
    sweep_rows: list[dict] = []
    scen_sweep_rows: list[dict] = []

    for exp_key in (base_exp, *exp_names):
        exp_cfg = cfg["training"][exp_key]
        exp_dir = ROOT / exp_cfg["results_dir"]
        val_sum_path = exp_dir / "validation_summary.csv"
        val_runs_path = exp_dir / "validation_runs.csv"
        if not val_sum_path.exists():
            if exp_key in exp_names:
                raise FileNotFoundError(f"Missing {val_sum_path}; validate {exp_key} first.")
            continue

        sw_weight = float(exp_cfg.get("switch_penalty_weight", 0.0))
        vdf = pd.read_csv(val_sum_path)
        vdf.insert(0, "exp", exp_key)
        vdf.insert(1, "switch_penalty_weight", sw_weight)
        # Fallback lost-time from 6s * switches for legacy Exp C validation CSV if column absent.
        if "lost_time_total_s_mean" not in vdf.columns:
            vdf["lost_time_total_s_mean"] = vdf["num_phase_switches_mean"] * 6.0
        if "lost_time_per_junction_s_mean" not in vdf.columns:
            vdf["lost_time_per_junction_s_mean"] = vdf["lost_time_total_s_mean"] / len(cfg["network"]["junction_ids"])

        if exp_key in exp_names:
            all_rows.append(vdf)

        best_for_w, _reason = select_best_checkpoint(vdf)
        if best_for_w is not None:
            sweep_rows.append(
                {
                    "exp": exp_key,
                    "switch_penalty_weight": sw_weight,
                    "best_checkpoint": str(best_for_w["checkpoint"]),
                    "best_step": int(best_for_w["step"]),
                    "val_avg_wait_s": round(float(best_for_w["avg_waiting_time_s_mean"]), 3),
                    "val_avg_travel_s": round(float(best_for_w["avg_travel_time_s_mean"]), 3),
                    "val_max_wait_s": round(float(best_for_w["max_waiting_time_s_mean"]), 2),
                    "val_switches_mean": round(float(best_for_w["num_phase_switches_mean"]), 2),
                    "val_lost_time_total_s": round(float(best_for_w["lost_time_total_s_mean"]), 2),
                    "val_lost_time_per_junction_s": round(float(best_for_w["lost_time_per_junction_s_mean"]), 2),
                    "val_teleports_sum": int(best_for_w["teleports_sum"]),
                    "qualifying_checkpoints": int(((vdf["safety_violations_sum"] == 0) & (vdf["teleports_sum"] == 0)).sum()),
                    "total_checkpoints": len(vdf),
                }
            )
            if val_runs_path.exists():
                vr = pd.read_csv(val_runs_path)
                vr_best = vr[vr["checkpoint"] == str(best_for_w["checkpoint"])].copy()
                if "lost_time_total_s" not in vr_best.columns:
                    vr_best["lost_time_total_s"] = vr_best["num_phase_switches"] * 6.0
                for sc, grp in vr_best.groupby("scenario"):
                    scen_sweep_rows.append(
                        {
                            "exp": exp_key,
                            "switch_penalty_weight": sw_weight,
                            "checkpoint": str(best_for_w["checkpoint"]),
                            "scenario": sc,
                            "val_avg_wait_s": round(float(grp["avg_waiting_time_s"].mean()), 3),
                            "val_max_wait_s": round(float(grp["max_waiting_time_s"].mean()), 2),
                            "val_switches_mean": round(float(grp["num_phase_switches"].mean()), 2),
                            "val_lost_time_total_s": round(float(grp["lost_time_total_s"].mean()), 2),
                            "val_teleports_sum": int(grp["teleports"].sum()),
                        }
                    )
        else:
            sweep_rows.append(
                {
                    "exp": exp_key,
                    "switch_penalty_weight": sw_weight,
                    "best_checkpoint": "NONE_QUALIFIED",
                    "best_step": -1,
                    "val_avg_wait_s": float("nan"),
                    "val_avg_travel_s": float("nan"),
                    "val_max_wait_s": float("nan"),
                    "val_switches_mean": float("nan"),
                    "val_lost_time_total_s": float("nan"),
                    "val_lost_time_per_junction_s": float("nan"),
                    "val_teleports_sum": int(vdf["teleports_sum"].min()),
                    "qualifying_checkpoints": 0,
                    "total_checkpoints": len(vdf),
                }
            )

    combined_df = pd.concat(all_rows, ignore_index=True)
    best_row, criterion = select_best_checkpoint(combined_df)
    sweep_df = pd.DataFrame(sweep_rows).sort_values("switch_penalty_weight").reset_index(drop=True)
    sweep_df.to_csv(summary_dir / "weight_sweep_validation.csv", index=False)
    if scen_sweep_rows:
        pd.DataFrame(scen_sweep_rows).to_csv(summary_dir / "weight_sweep_validation_by_scenario.csv", index=False)
    plot_weight_sweep(sweep_df[sweep_df["best_checkpoint"] != "NONE_QUALIFIED"], summary_dir / "weight_sweep_chart.png")

    best_dest = summary_dir / "best_exp_e_ppo.zip"
    if best_row is None:
        combined_df["is_global_best"] = False
        combined_df.to_csv(summary_dir / "exp_e_validation_all.csv", index=False)
        if best_dest.exists():
            best_dest.unlink()
        meta = {
            "status": "NO_QUALIFYING_CHECKPOINT",
            "best_exp": None,
            "switch_penalty_weight": None,
            "best_checkpoint": None,
            "best_step": None,
            "selection_criterion": f"across all weights {list(exp_names)} and checkpoints: {criterion}",
        }
    else:
        best_exp = str(best_row["exp"])
        best_ckpt = str(best_row["checkpoint"])
        combined_df["is_global_best"] = (combined_df["exp"] == best_exp) & (combined_df["checkpoint"] == best_ckpt)
        combined_df.to_csv(summary_dir / "exp_e_validation_all.csv", index=False)
        src_path = ROOT / cfg["training"][best_exp]["results_dir"] / "checkpoints" / f"{best_ckpt}.zip"
        shutil.copy2(src_path, best_dest)
        meta = {
            "status": "QUALIFIED",
            "best_exp": best_exp,
            "switch_penalty_weight": float(best_row["switch_penalty_weight"]),
            "best_checkpoint": best_ckpt,
            "best_step": int(best_row["step"]),
            "source_path": str(src_path),
            "best_model_path": str(best_dest),
            "selection_criterion": f"across all weights {list(exp_names)} and checkpoints: {criterion}",
            "val_avg_waiting_time_s": round(float(best_row["avg_waiting_time_s_mean"]), 3),
            "val_avg_travel_time_s": round(float(best_row["avg_travel_time_s_mean"]), 3),
            "val_max_waiting_time_s": round(float(best_row["max_waiting_time_s_mean"]), 3),
            "val_switches_mean": round(float(best_row["num_phase_switches_mean"]), 2),
            "val_lost_time_total_s": round(float(best_row["lost_time_total_s_mean"]), 2),
            "val_teleports_sum": int(best_row["teleports_sum"]),
        }

    with open(summary_dir / "exp_e_validation_selected.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[exp_e] Selection status={meta['status']} -> {meta.get('best_exp')} / {meta.get('best_checkpoint')}", flush=True)
    return meta


def plot_switches_and_lost_time(comp_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot phase switches per hour and lost clearance time (yellow + all-red seconds) per controller."""
    if "num_phase_switches_mean" not in comp_summary.columns or "lost_time_total_s_mean" not in comp_summary.columns:
        return
    palette = [
        ("fixed_time", "Fixed-Time 60s", "#e66101"),
        ("coordinated_fixed_time", "Coordinated FT 60s", "#2b83ba"),
        ("max_pressure", "Max-Pressure 60s", "#1b7837"),
        ("stage_a_ppo", "Stage A PPO", "#7570b3"),
        ("exp_b_hard_guard", "Exp B (90s Guard)", "#17becf"),
        ("exp_c_fairness_obs", "Exp C (Obs+Fair Base)", "#bcbd22"),
        ("exp_e_small", "Exp E (Switch w=0.2)", "#ff1493"),
        ("exp_e_medium", "Exp E (Switch w=0.5)", "#008080"),
        ("exp_e_large", "Exp E (Switch w=1.5)", "#800080"),
        ("stage_b_ppo", "Stage B (Neighbour Obs)", "#111827"),
        ("stage_c1_pressure", "Stage C1 (Queue-Balance)", "#d62728"),
        ("stage_c2_shared", "Stage C2 (Shared Reward)", "#008b8b"),
    ]
    present = [c for c in palette if c[0] in set(comp_summary["controller"])]
    valid_df = comp_summary.dropna(subset=["lost_time_total_s_mean"])
    present = [c for c in present if len(valid_df[valid_df["controller"] == c[0]]) == len(SCENARIOS)]
    if not present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    x = list(range(len(SCENARIOS)))
    width = 0.80 / max(1, len(present))
    panels = [
        ("num_phase_switches_mean", "num_phase_switches_std", "Switches / Hour (J1+J2+J3)", "Phase Switches per Hour"),
        ("lost_time_total_s_mean", "lost_time_total_s_std", "Lost Time (Yellow + All-Red s / hr, 3 Jcts)", "Total Clearance Lost Time"),
    ]
    for ax, (col, std_col, ylabel, title) in zip(axes, panels):
        for idx, (ctrl, label, color) in enumerate(present):
            means, stds = [], []
            for sc in SCENARIOS:
                row = valid_df[(valid_df["controller"] == ctrl) & (valid_df["scenario"] == sc)]
                means.append(float(row[col].iloc[0]))
                stds.append(float(row[std_col].iloc[0]) if std_col in row else 0.0)
            xs = [pos + (idx - (len(present) - 1) / 2.0) * width for pos in x]
            ax.bar(xs, means, width, yerr=stds, capsize=2, label=label, color=color, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=min(4, len(present)), fontsize=8.5)
    fig.suptitle("Phase Switches and Clearance Lost Time (Yellow + All-Red Seconds per Hour)", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compare_all_controllers(compare_dir: Optional[Path] = None) -> None:
    """Build combined baselines + active RL comparison tables (paired vs Max-Pressure & vs Exp C) and charts."""
    cfg = load_config()
    out_dir = compare_dir or (ROOT / "results" / "phase7")
    out_dir.mkdir(parents=True, exist_ok=True)

    common_cols = [
        "max_green_s", "controller", "scenario", "seed",
        "avg_travel_time_s", "avg_waiting_time_s", "max_waiting_time_s",
        "avg_queue_length", "avg_waiting_to_enter", "max_waiting_to_enter",
        "avg_depart_delay_s", "throughput_per_hour", "num_phase_switches",
        "yellow_time_total_s", "all_red_time_total_s", "lost_time_total_s",
        "lost_time_per_junction_s", "avg_green_length_s", "guard_overrides",
        "safety_violations", "teleports",
    ]
    def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
        for col in ("guard_overrides", "yellow_time_total_s", "all_red_time_total_s", "lost_time_total_s", "lost_time_per_junction_s", "avg_green_length_s"):
            if col not in df.columns:
                df[col] = 0 if col == "guard_overrides" else float("nan")
        return df

    frames: list[pd.DataFrame] = []
    base_dir = ROOT / cfg["baselines"]["results_dir"]
    base_path = base_dir / "runs_60s.csv"
    if base_path.exists():
        frames.append(_normalize_frame(pd.read_csv(base_path))[common_cols])

    j_frames: list[pd.DataFrame] = []
    base_j_path = base_dir / "junction_summary_60s.csv"
    if base_j_path.exists():
        j_frames.append(pd.read_csv(base_j_path))

    for exp_key in ACTIVE_COMPARE_EXPS:
        ctrl_name = EXPERIMENT_CONTROLLER_NAMES[exp_key]
        exp_dir = ROOT / cfg["training"][exp_key]["results_dir"]
        runs_path = exp_dir / "test_runs.csv"
        if runs_path.exists():
            df = _normalize_frame(pd.read_csv(runs_path))
            df["controller"] = ctrl_name
            frames.append(df[common_cols])
        j_sum_path = exp_dir / "test_junction_summary.csv"
        if j_sum_path.exists():
            j_df = pd.read_csv(j_sum_path)
            if "controller" not in j_df.columns:
                j_df.insert(0, "controller", ctrl_name)
            j_frames.append(j_df)

    all_runs = pd.concat(frames, ignore_index=True)
    summary = build_summary(all_runs)
    tel_totals = all_runs.groupby(["max_green_s", "controller", "scenario"], as_index=False).agg(
        teleports_total=("teleports", "sum"),
        safety_violations_total=("safety_violations", "sum"),
    )
    tel_totals["winner_eligible"] = (tel_totals["teleports_total"] == 0) & (tel_totals["safety_violations_total"] == 0)
    summary = summary.merge(tel_totals, on=["max_green_s", "controller", "scenario"], how="left")

    ctrl_order = {
        "fixed_time": 0,
        "coordinated_fixed_time": 1,
        "max_pressure": 2,
        "stage_a_ppo": 3,
        "exp_a_fairness_reward": 4,
        "exp_b_hard_guard": 5,
        "exp_c_fairness_obs": 6,
        "exp_d_fairness_obs_guard": 7,
        "exp_e_small": 8,
        "exp_e_medium": 9,
        "exp_e_large": 10,
        "stage_b_ppo": 11,
        "stage_c1_pressure": 12,
        "stage_c2_shared": 13,
    }
    sc_order = {name: i for i, name in enumerate(SCENARIOS)}
    summary = summary.sort_values(
        by=["scenario", "controller"],
        key=lambda c: c.map(sc_order) if c.name == "scenario" else c.map(ctrl_order),
    ).reset_index(drop=True)

    summary.to_csv(out_dir / "comparison_all_60s.csv", index=False)
    plot_multi_controller_comparison(summary, out_dir / "comparison_all_60s.png")
    plot_guard_overrides_comparison(summary, out_dir / "guard_overrides_comparison.png")
    plot_switches_and_lost_time(summary, out_dir / "lost_time_and_switches.png")

    paired_mp_runs, paired_mp_sum = build_paired_comparison(all_runs, baseline_ctrl="max_pressure")
    if not paired_mp_runs.empty:
        paired_mp_runs.to_csv(out_dir / "paired_vs_max_pressure_runs.csv", index=False)
        paired_mp_sum.to_csv(out_dir / "paired_vs_max_pressure_summary.csv", index=False)

    paired_c_runs, paired_c_sum = build_paired_comparison(all_runs, baseline_ctrl="exp_c_fairness_obs")
    if not paired_c_runs.empty:
        paired_c_runs.to_csv(out_dir / "paired_vs_exp_c_runs.csv", index=False)
        paired_c_sum.to_csv(out_dir / "paired_vs_exp_c_summary.csv", index=False)

    paired_b_runs, paired_b_sum = build_paired_comparison(all_runs, baseline_ctrl="stage_b_ppo")
    if not paired_b_runs.empty:
        paired_b_runs.to_csv(out_dir / "paired_vs_stage_b_runs.csv", index=False)
        paired_b_sum.to_csv(out_dir / "paired_vs_stage_b_summary.csv", index=False)

    if j_frames:
        j_all = pd.concat(j_frames, ignore_index=True)
        j_all = j_all.sort_values(
            by=["scenario", "controller", "junction_id", "phase"],
            key=lambda c: c.map(sc_order) if c.name == "scenario" else c.map(ctrl_order) if c.name == "controller" else c,
        ).reset_index(drop=True)
        j_all.to_csv(out_dir / "junction_phases_all.csv", index=False)

    print(f"Saved combined comparison CSVs, paired tables (vs MP, Exp C & Stage B), and charts to {out_dir}", flush=True)


def _load_calibrated_val_baselines(cfg: dict) -> pd.DataFrame:
    """Load non-countdown calibrated baselines plus Countdown Fixed-Time variants from val CSVs."""
    val_runs = pd.read_csv(ROOT / cfg["baselines"]["dual_ring_val_results_dir"] / "val_runs.csv")
    cd_path = ROOT / cfg["startup_delay_study"]["results_dir"] / "countdown_runs.csv"
    frames = [val_runs]
    if cd_path.exists():
        cd_df = pd.read_csv(cd_path)
        cd_only = cd_df[cd_df["countdown_active"]].copy()
        cd_only["controller"] = cd_only["controller"].astype(str) + "_cd"
        frames.append(cd_only)
    return pd.concat(frames, ignore_index=True)


def evaluate_model_on_val(
    workers: int,
    exp_name: str,
    model_path: Path,
    scenarios: Optional[list[str]] = None,
    seeds: Optional[list[int]] = None,
    out_prefix: str = "model_val",
) -> Path:
    """Evaluate a single PPO .zip model on validation seeds only and save full metrics + movements + pairs."""
    cfg = load_config()
    val_dir = generate_validation_demand(cfg, exp_name=exp_name)
    val_seeds, _ = validate_seed_separation(cfg, exp_name=exp_name)
    use_scenarios = scenarios or list(SCENARIOS)
    use_seeds = seeds or val_seeds
    tasks = [
        (model_path.stem, 0, str(model_path), "val_model", sc, seed, str(val_dir), True, exp_name)
        for sc in use_scenarios
        for seed in use_seeds
    ]
    rows, movs, pairs = [], [], []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r, _ = _eval_worker(t)
            movs.extend(r.pop("_movement_rows", []))
            pairs.extend(r.pop("_pair_rows", []))
            rows.append(r)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for r, _ in pool.map(_eval_worker, tasks):
                movs.extend(r.pop("_movement_rows", []))
                pairs.extend(r.pop("_pair_rows", []))
                rows.append(r)

    out_dir = model_path.parent
    df = pd.DataFrame(rows).sort_values(["scenario", "seed"]).reset_index(drop=True)
    df.to_csv(out_dir / f"{out_prefix}_runs.csv", index=False)
    build_summary(df).to_csv(out_dir / f"{out_prefix}_summary.csv", index=False)
    if movs:
        m_df = pd.DataFrame(movs)
        m_df.to_csv(out_dir / f"{out_prefix}_movements.csv", index=False)
        aggregate_movement_summary(m_df).to_csv(out_dir / f"{out_prefix}_movement_summary.csv", index=False)
    if pairs:
        pd.DataFrame(pairs).to_csv(out_dir / f"{out_prefix}_pairs.csv", index=False)
    return out_dir / f"{out_prefix}_summary.csv"


def compare_dual_ring_c1_val(
    exp_name: str = "stage_c1_dr",
    compare_dir: Optional[Path] = None,
) -> Path:
    """Aggregate multi-seed C1 dual-ring validation results and pair vs Actuated DR, Coord FT (CD), and MP (12s)."""
    cfg = load_config()
    exp_cfg = cfg["training"][exp_name]
    ctrl_name = EXPERIMENT_CONTROLLER_NAMES.get(exp_name, exp_name)
    train_seeds = [int(s) for s in exp_cfg.get("train_seeds", [exp_cfg["train_seed_start"]])]
    out_dir = compare_dir or (ROOT / exp_cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_df = _load_calibrated_val_baselines(cfg)
    run_frames, pair_frames, mov_frames = [], [], []
    seed_meta_rows = []
    p_act_runs, p_cft_runs, p_mp_runs = [], [], []

    for ts in train_seeds:
        run_dir = resolve_exp_run_dir(cfg, exp_name, train_seed=ts)
        sel_path = run_dir / "validation_selected.json"
        if not sel_path.exists():
            continue
        meta = json.loads(sel_path.read_text(encoding="utf-8"))
        seed_meta_rows.append(
            {
                "train_seed": ts,
                "status": meta.get("status", "UNKNOWN"),
                "best_checkpoint": meta.get("best_checkpoint"),
                "best_step": meta.get("best_step"),
                "val_avg_waiting_time_s": meta.get("val_avg_waiting_time_s"),
                "val_residual_queue_mean": meta.get("val_residual_queue_mean"),
                "val_residual_queue_max": meta.get("val_residual_queue_max"),
                "val_collapsed_runs_sum": meta.get("val_collapsed_runs_sum"),
                "val_teleports_sum": meta.get("val_teleports_sum"),
            }
        )
        if meta.get("status") != "QUALIFIED":
            continue
        best_runs_path = run_dir / "val_best_runs.csv"
        df_r = pd.read_csv(best_runs_path if best_runs_path.exists() else (run_dir / "validation_runs.csv"))
        if "val_best_runs.csv" != best_runs_path.name or not best_runs_path.exists():
            df_r = df_r[df_r["checkpoint"] == meta["best_checkpoint"]].copy()
        df_r["train_seed"] = ts
        run_frames.append(df_r)

        if (run_dir / "val_best_pairs.csv").exists():
            pf = pd.read_csv(run_dir / "val_best_pairs.csv")
            pf["train_seed"] = ts
            pair_frames.append(pf)
        if (run_dir / "val_best_movements.csv").exists():
            mf = pd.read_csv(run_dir / "val_best_movements.csv")
            mf["train_seed"] = ts
            mov_frames.append(mf)

        comb = pd.concat([base_df, df_r], ignore_index=True)
        for target_ctrl, bucket in (
            ("actuated_dual_ring", p_act_runs),
            ("coordinated_fixed_time_cd", p_cft_runs),
            ("max_pressure", p_mp_runs),
        ):
            pr, _ = build_paired_comparison(comb, baseline_ctrl=target_ctrl, rl_order=[ctrl_name])
            if not pr.empty:
                pr["train_seed"] = ts
                bucket.append(pr)

    pd.DataFrame(seed_meta_rows).to_csv(out_dir / "c1_seed_selection_summary.csv", index=False)
    if not run_frames:
        raise RuntimeError(f"No qualified validation runs found for {exp_name} under {out_dir}")

    all_c1_runs = pd.concat(run_frames, ignore_index=True)
    all_c1_runs.to_csv(out_dir / "c1_val_all_runs.csv", index=False)

    per_seed_scen = (
        all_c1_runs.groupby(["train_seed", "scenario"], as_index=False)
        .agg(
            avg_waiting_time_s=("avg_waiting_time_s", "mean"),
            max_waiting_time_s=("max_waiting_time_s", "mean"),
            avg_travel_time_s=("avg_travel_time_s", "mean"),
            throughput_per_hour=("throughput_per_hour", "mean"),
            throughput_pct_demand=("throughput_pct_demand", "mean"),
            waiting_to_enter_end=("waiting_to_enter_end", "mean"),
            residual_queue_after_green_mean=("residual_queue_after_green_mean", "mean"),
            residual_queue_after_green_max=("residual_queue_after_green_max", "max"),
            pct_greens_with_residual=("pct_greens_with_residual", "mean"),
            avg_green_length_s=("avg_green_length_s", "mean"),
            cycle_length_s=("cycle_length_s", "mean"),
            split_green_pct=("split_green_pct", "mean"),
            num_phase_switches=("num_phase_switches", "mean"),
            lost_time_total_s=("lost_time_total_s", "mean"),
            collapsed_runs=("collapsed", "sum"),
            safety_violations_sum=("safety_violations", "sum"),
            teleports_sum=("teleports", "sum"),
        )
    )
    per_seed_scen.to_csv(out_dir / "c1_val_per_run_scenario.csv", index=False)

    across_runs = (
        per_seed_scen.groupby("scenario", as_index=False)
        .agg(
            runs_qualified=("train_seed", "count"),
            avg_waiting_time_s_mean=("avg_waiting_time_s", "mean"),
            avg_waiting_time_s_std=("avg_waiting_time_s", "std"),
            max_waiting_time_s_mean=("max_waiting_time_s", "mean"),
            max_waiting_time_s_std=("max_waiting_time_s", "std"),
            avg_travel_time_s_mean=("avg_travel_time_s", "mean"),
            throughput_pct_demand_mean=("throughput_pct_demand", "mean"),
            throughput_pct_demand_min=("throughput_pct_demand", "min"),
            residual_queue_after_green_mean=("residual_queue_after_green_mean", "mean"),
            residual_queue_after_green_max_worst=("residual_queue_after_green_max", "max"),
            pct_greens_with_residual_mean=("pct_greens_with_residual", "mean"),
            avg_green_length_s_mean=("avg_green_length_s", "mean"),
            cycle_length_s_mean=("cycle_length_s", "mean"),
            split_green_pct_mean=("split_green_pct", "mean"),
            collapsed_runs_total=("collapsed_runs", "sum"),
            safety_violations_total=("safety_violations_sum", "sum"),
            teleports_total=("teleports_sum", "sum"),
        )
    )
    across_runs.to_csv(out_dir / "c1_val_across_runs_summary.csv", index=False)

    for label, bucket in (
        ("vs_actuated_dual_ring", p_act_runs),
        ("vs_coordinated_ft_cd", p_cft_runs),
        ("vs_max_pressure_12s", p_mp_runs),
    ):
        if not bucket:
            continue
        pr_df = pd.concat(bucket, ignore_index=True)
        pr_df.to_csv(out_dir / f"c1_paired_{label}_runs.csv", index=False)
        p_sum = (
            pr_df.groupby(["baseline", "scenario"], as_index=False)
            .agg(
                total_seed_pairs=("seed", "count"),
                c1_wins=("pair_winner", lambda s: int((s == "rl").sum())),
                baseline_wins=("pair_winner", lambda s: int((s == pr_df["baseline"].iloc[0]).sum())),
                wait_diff_mean_s=("wait_diff_s", "mean"),
                wait_diff_std_s=("wait_diff_s", "std"),
                max_wait_diff_mean_s=("max_wait_diff_s", "mean"),
                c1_res_q_mean=("rl_res_q_mean", "mean"),
                c1_res_q_max=("rl_res_q_max", "max"),
            )
        )
        p_sum.to_csv(out_dir / f"c1_paired_{label}_summary.csv", index=False)

    if pair_frames:
        pf_all = pd.concat(pair_frames, ignore_index=True)
        pf_all.groupby(["scenario", "pair"], as_index=False).agg(
            action_pick_pct_mean=("action_pick_pct", "mean"),
            executed_active_pct_mean=("executed_active_pct", "mean"),
        ).to_csv(out_dir / "c1_val_pair_usage_summary.csv", index=False)

    if mov_frames:
        mf_all = pd.concat(mov_frames, ignore_index=True)
        mf_all.groupby(["scenario", "barrier", "ring", "movement"], as_index=False).agg(
            picks_mean=("picks", "mean"),
            avg_green_s_mean=("avg_green_s", "mean"),
            green_time_pct_mean=("green_time_pct", "mean"),
            cars_served_per_green_mean=("cars_served_per_green", "mean"),
            junction_cycle_length_s_mean=("junction_cycle_length_s", "mean"),
            junction_split_green_pct_mean=("junction_split_green_pct", "mean"),
        ).to_csv(out_dir / "c1_val_movement_summary.csv", index=False)

    # Render clean validation comparison chart (Avg Wait, Max Wait, Residual Queue After Green).
    series_spec = [
        ("fixed_time", "Fixed-Time (8s)", "#bababa"),
        ("coordinated_fixed_time", "Coord FT (No CD)", "#fdae6b"),
        ("coordinated_fixed_time_cd", "Coord FT (CD)", "#e6550d"),
        ("max_pressure", "Max-Pressure (12s)", "#1b7837"),
        (ctrl_name, f"C1 Dual-Ring ({across_runs['runs_qualified'].iloc[0]}/3 runs)", "#762a83"),
        ("actuated_dual_ring", "Actuated DR (Official Bar)", "#2b83ba"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    x = list(range(len(SCENARIOS)))
    w_bar = 0.13
    panels = [
        ("avg_waiting_time_s", "Seconds", "Average Waiting Time (Val 5 seeds)"),
        ("max_waiting_time_s", "Seconds", "Max Waiting Time (Trip Total)"),
        ("residual_queue_after_green_mean", "Stopped Cars Left / Green", "Residual Queue After Green"),
    ]
    base_sum = base_df.groupby(["controller", "scenario"], as_index=False).agg(
        avg_waiting_time_s_mean=("avg_waiting_time_s", "mean"),
        avg_waiting_time_s_std=("avg_waiting_time_s", "std"),
        max_waiting_time_s_mean=("max_waiting_time_s", "mean"),
        max_waiting_time_s_std=("max_waiting_time_s", "std"),
        residual_queue_after_green_mean_mean=("residual_queue_after_green_mean", "mean"),
        residual_queue_after_green_mean_std=("residual_queue_after_green_mean", "std"),
    )
    for ax, (col, ylabel, title) in zip(axes, panels):
        top = 0.5
        for idx, (c_key, lbl, color) in enumerate(series_spec):
            means, stds = [], []
            for sc in SCENARIOS:
                if c_key == ctrl_name:
                    r = across_runs[across_runs["scenario"] == sc]
                    if r.empty:
                        means.append(0.0); stds.append(0.0)
                    else:
                        m_col = "residual_queue_after_green_mean" if col == "residual_queue_after_green_mean" else f"{col}_mean"
                        s_col = f"{col}_std"
                        means.append(float(r[m_col].iloc[0]))
                        stds.append(float(r[s_col].iloc[0]) if s_col in r.columns and pd.notna(r[s_col].iloc[0]) else 0.0)
                else:
                    r = base_sum[(base_sum["controller"] == c_key) & (base_sum["scenario"] == sc)]
                    means.append(float(r[f"{col}_mean"].iloc[0]) if not r.empty else 0.0)
                    stds.append(float(r[f"{col}_std"].iloc[0]) if not r.empty else 0.0)
            xs = [pos + (idx - (len(series_spec) - 1) / 2.0) * w_bar for pos in x]
            ax.bar(xs, means, w_bar, yerr=stds, capsize=2, label=lbl, color=color, edgecolor="black", linewidth=0.4)
            top = max(top, max([m + s for m, s in zip(means, stds)] + [0.1]))
            for px, m, s in zip(xs, means, stds):
                ax.text(px, m + s + 0.02 * top, f"{m:.2f}" if "residual" in col else f"{m:.1f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
        ax.set_ylim(0, top * 1.24)
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=6, fontsize=8.0)
    fig.suptitle("Step 2: Stage C1 Dual-Ring vs Calibrated Baselines (Val Seeds 501-905 | C1 No Countdown)", fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out_dir / "c1_val_comparison.png", dpi=150)
    plt.close(fig)

    return out_dir / "c1_val_across_runs_summary.csv"


def main() -> None:
    """CLI entrypoint for validation checkpoint selection, final test eval, and comparison."""
    parser = argparse.ArgumentParser(description="Validate checkpoints and evaluate RL controllers.")
    parser.add_argument("--exp", default="stage_a", help="Experiment key under [training.<exp>].")
    parser.add_argument(
        "--mode",
        choices=["validate", "test", "all", "compare-all", "compare-val", "eval-model-val", "select-exp-e", "eval-exp-e-winner"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--ckpts", nargs="+", default=None)
    parser.add_argument("--train-seed", type=int, default=None, help="Training seed whose run directory should be validated/tested.")
    parser.add_argument("--results-dir", type=str, default=None, help="Explicit run directory override for validate/test.")
    parser.add_argument("--compare-dir", type=str, default=None, help="Output folder for compare-all (default: results/phase7).")
    args = parser.parse_args()

    run_dir_out = Path(args.results_dir) if args.results_dir else None
    if run_dir_out is not None and not run_dir_out.is_absolute():
        run_dir_out = ROOT / run_dir_out

    compare_out = Path(args.compare_dir) if args.compare_dir else None
    if compare_out is not None and not compare_out.is_absolute():
        compare_out = ROOT / compare_out

    if args.mode == "compare-all":
        compare_all_controllers(compare_dir=compare_out)
        return

    if args.mode == "compare-val":
        out = compare_dual_ring_c1_val(exp_name=args.exp, compare_dir=compare_out)
        print(f"Saved dual-ring C1 validation comparison to {out}")
        return

    if args.mode == "eval-model-val":
        if not args.model:
            raise ValueError("--model is required with --mode eval-model-val")
        out = evaluate_model_on_val(
            workers=args.workers,
            exp_name=args.exp,
            model_path=Path(args.model),
            scenarios=args.scenarios,
            seeds=args.seeds,
        )
        print(f"Saved single-model validation summary to {out}")
        return

    if args.mode in ("select-exp-e", "eval-exp-e-winner"):
        meta = select_best_across_experiments()
        if args.mode == "eval-exp-e-winner":
            if meta["status"] != "QUALIFIED":
                print(f"[exp_e] Skipping test evaluation: {meta['selection_criterion']}", flush=True)
                return
            run_test(
                workers=args.workers,
                exp_name=str(meta["best_exp"]),
                model_path=Path(meta["source_path"]),
                scenarios=args.scenarios,
                seeds=args.seeds,
            )
            compare_all_controllers()
        return

    best_model: Optional[Path] = Path(args.model) if args.model else None
    if args.mode in ("validate", "all"):
        best_model = run_validation(
            workers=args.workers,
            exp_name=args.exp,
            scenarios=args.scenarios,
            seeds=args.seeds,
            ckpt_filter=args.ckpts,
            train_seed=args.train_seed,
            results_dir=run_dir_out,
        )

    if args.mode in ("test", "all"):
        if args.mode == "all" and best_model is None:
            print(f"[{args.exp}] Skipping test evaluation because no checkpoint qualified (0 validation teleports required).", flush=True)
            return
        run_test(
            workers=args.workers,
            exp_name=args.exp,
            model_path=Path(args.model) if args.model else None,
            scenarios=args.scenarios,
            seeds=args.seeds,
            train_seed=args.train_seed,
            results_dir=run_dir_out,
        )


if __name__ == "__main__":
    main()
