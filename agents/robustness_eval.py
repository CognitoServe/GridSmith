"""Multi-seed robustness evaluation across training seeds for Exp C, Stage B, Stage C1, and Stage C2."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.run_baselines import SCENARIOS, build_summary
from envs.safe_env import load_config, resolve_exp_run_dir

METHOD_LABELS = {
    "fixed_time": "Fixed-Time 60s",
    "coordinated_fixed_time": "Coordinated FT 60s",
    "max_pressure": "Max-Pressure 60s",
    "exp_c": "Exp C (Obs+Fair)",
    "stage_b": "Stage B (Nbr Obs)",
    "stage_c1": "Stage C1 (Queue-Balance)",
    "stage_c2": "Stage C2 (Shared Rew)",
}
METHOD_COLORS = {
    "fixed_time": "#e66101",
    "coordinated_fixed_time": "#2b83ba",
    "max_pressure": "#1b7837",
    "exp_c": "#bcbd22",
    "stage_b": "#111827",
    "stage_c1": "#d62728",
    "stage_c2": "#008b8b",
}


def check_robustness_seed_disjointness(cfg: dict, episodes_per_worker: int = 80) -> dict:
    """Verify training episode seeds across all robustness runs never overlap each other or val/test seeds."""
    rob_cfg = cfg["robustness"]
    train_seeds = [int(s) for s in rob_cfg["train_seeds"]]
    test_seeds = {int(s) for s in cfg["demand"]["seeds"]}
    first_method = rob_cfg["methods"][0]
    val_seeds = {int(s) for s in cfg["training"][first_method]["val_seeds"]}
    held_out = test_seeds | val_seeds

    n_workers = int(cfg["training"][first_method]["n_workers"])
    seen_by_run: dict[int, set[int]] = {}
    all_seen: dict[int, int] = {}

    for base_seed in train_seeds:
        if base_seed <= max(held_out):
            raise ValueError(f"train_seed {base_seed} must exceed held-out val/test seeds {sorted(held_out)}")
        ep_seeds: set[int] = set()
        for wid in range(n_workers):
            for ep_idx in range(episodes_per_worker):
                ep_seed = base_seed + wid * 10000 + ep_idx
                if ep_seed in held_out:
                    raise ValueError(f"Episode seed {ep_seed} (base={base_seed}) collides with val/test {sorted(held_out)}")
                if ep_seed in all_seen and all_seen[ep_seed] != base_seed:
                    raise ValueError(
                        f"Episode seed {ep_seed} collides between train_seed={all_seen[ep_seed]} and {base_seed}"
                    )
                ep_seeds.add(ep_seed)
                all_seen[ep_seed] = base_seed
        seen_by_run[base_seed] = ep_seeds

    return {
        "train_seeds": train_seeds,
        "val_seeds": sorted(val_seeds),
        "test_seeds": sorted(test_seeds),
        "episodes_checked_per_run": n_workers * episodes_per_worker,
    }


def _load_mp_baseline_runs(cfg: dict) -> pd.DataFrame:
    """Load the 60s baseline runs table so every RL run can be paired with identical test seeds."""
    base_path = ROOT / cfg["baselines"]["results_dir"] / "runs_60s.csv"
    if not base_path.exists():
        raise FileNotFoundError(f"Missing baseline file {base_path}; run baselines/run_baselines.py first.")
    df = pd.read_csv(base_path)
    for col in ("guard_overrides", "lost_time_total_s", "avg_green_length_s"):
        if col not in df.columns:
            df[col] = 0 if col == "guard_overrides" else float("nan")
    return df


def collect_method_runs(
    cfg: dict,
    methods: Optional[list[str]] = None,
    train_seeds: Optional[list[int]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read validation selection and test run CSVs for each (method, train_seed)."""
    rob_cfg = cfg["robustness"]
    use_methods = methods or list(rob_cfg["methods"])
    use_seeds = [int(s) for s in (train_seeds or rob_cfg["train_seeds"])]

    val_rows: list[dict] = []
    run_frames: list[pd.DataFrame] = []

    for method in use_methods:
        for t_seed in use_seeds:
            run_dir = resolve_exp_run_dir(cfg, method, train_seed=t_seed)
            sel_path = run_dir / "validation_selected.json"
            test_path = run_dir / "test_runs.csv"
            if not sel_path.exists():
                raise FileNotFoundError(f"Missing {sel_path}; validate {method} seed={t_seed} first.")

            meta = json.loads(sel_path.read_text(encoding="utf-8"))
            status = str(meta.get("status", "UNKNOWN"))
            try:
                rel_dir = str(run_dir.relative_to(ROOT)).replace("\\", "/")
            except ValueError:
                rel_dir = str(run_dir)
            val_rows.append(
                {
                    "method": method,
                    "train_seed": t_seed,
                    "results_dir": rel_dir,
                    "status": status,
                    "best_checkpoint": meta.get("best_checkpoint"),
                    "best_step": meta.get("best_step"),
                    "val_avg_waiting_time_s": meta.get("val_avg_waiting_time_s"),
                    "val_avg_travel_time_s": meta.get("val_avg_travel_time_s"),
                    "val_max_waiting_time_s": meta.get("val_max_waiting_time_s"),
                    "val_teleports_sum": meta.get("val_teleports_sum"),
                }
            )
            if status == "QUALIFIED":
                if not test_path.exists():
                    raise FileNotFoundError(f"Missing {test_path}; run test evaluation for {method} seed={t_seed}.")
                tdf = pd.read_csv(test_path)
                tdf["method"] = method
                tdf["train_seed"] = t_seed
                tdf["best_checkpoint"] = str(meta.get("best_checkpoint"))
                run_frames.append(tdf)

    val_df = pd.DataFrame(val_rows)
    test_df = pd.concat(run_frames, ignore_index=True) if run_frames else pd.DataFrame()
    return val_df, test_df


def summarize_per_run(test_df: pd.DataFrame, base_runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize each training seed's 5-seed test performance and its paired margin vs Max-Pressure."""
    if test_df.empty:
        return pd.DataFrame()

    mp_runs = base_runs[base_runs["controller"] == "max_pressure"][
        ["scenario", "seed", "avg_waiting_time_s", "avg_travel_time_s", "max_waiting_time_s", "guard_overrides", "teleports"]
    ].rename(
        columns={
            "avg_waiting_time_s": "mp_wait_s",
            "avg_travel_time_s": "mp_travel_s",
            "max_waiting_time_s": "mp_max_wait_s",
            "guard_overrides": "mp_guard_overrides",
            "teleports": "mp_teleports",
        }
    )

    merged = test_df.merge(mp_runs, on=["scenario", "seed"], how="left")
    merged["wait_diff_vs_mp_s"] = merged["avg_waiting_time_s"] - merged["mp_wait_s"]
    merged["rl_beats_mp"] = (
        (merged["teleports"] == 0)
        & (merged["safety_violations"] == 0)
        & ((merged["mp_teleports"] > 0) | (merged["wait_diff_vs_mp_s"] < -1e-6))
    )

    sc_order = {s: i for i, s in enumerate(SCENARIOS)}
    per_run = (
        merged.groupby(["method", "controller", "train_seed", "best_checkpoint", "scenario"], as_index=False)
        .agg(
            test_seeds=("seed", "count"),
            avg_travel_time_s=("avg_travel_time_s", "mean"),
            avg_waiting_time_s=("avg_waiting_time_s", "mean"),
            max_waiting_time_s=("max_waiting_time_s", "mean"),
            avg_queue_length=("avg_queue_length", "mean"),
            throughput_per_hour=("throughput_per_hour", "mean"),
            num_phase_switches=("num_phase_switches", "mean"),
            lost_time_total_s=("lost_time_total_s", "mean"),
            avg_green_length_s=("avg_green_length_s", "mean"),
            guard_overrides=("guard_overrides", "mean"),
            mp_wait_s=("mp_wait_s", "mean"),
            wait_diff_vs_mp_s=("wait_diff_vs_mp_s", "mean"),
            seed_wins_vs_mp=("rl_beats_mp", "sum"),
            safety_violations_total=("safety_violations", "sum"),
            teleports_total=("teleports", "sum"),
        )
        .sort_values(by=["method", "scenario", "train_seed"], key=lambda c: c.map(sc_order) if c.name == "scenario" else c)
        .reset_index(drop=True)
    )
    per_run["winner_eligible"] = (per_run["teleports_total"] == 0) & (per_run["safety_violations_total"] == 0)
    per_run["run_beats_mp"] = per_run["winner_eligible"] & (per_run["wait_diff_vs_mp_s"] < -1e-6)
    return per_run


def summarize_across_runs(
    per_run_df: pd.DataFrame,
    val_df: pd.DataFrame,
    base_runs: pd.DataFrame,
    methods: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute across-training-run mean ± std and paired vs Max-Pressure stats per method & scenario."""
    sc_order = {s: i for i, s in enumerate(SCENARIOS)}
    robust_rows: list[dict] = []
    mp_rows: list[dict] = []

    base_summary = build_summary(base_runs)
    for b_ctrl in ("fixed_time", "coordinated_fixed_time", "max_pressure"):
        b_sub = base_summary[base_summary["controller"] == b_ctrl]
        for row in b_sub.itertuples(index=False):
            b_raw = base_runs[(base_runs["controller"] == b_ctrl) & (base_runs["scenario"] == row.scenario)]
            robust_rows.append(
                {
                    "method": b_ctrl,
                    "label": METHOD_LABELS[b_ctrl],
                    "scenario": row.scenario,
                    "runs_planned": 1,
                    "runs_qualified": 1,
                    "avg_travel_mean_s": round(float(row.avg_travel_time_s_mean), 3),
                    "avg_travel_std_s": round(float(row.avg_travel_time_s_std), 3),
                    "avg_wait_mean_s": round(float(row.avg_waiting_time_s_mean), 3),
                    "avg_wait_std_s": round(float(row.avg_waiting_time_s_std), 3),
                    "avg_wait_min_s": round(float(row.avg_waiting_time_s_mean), 3),
                    "avg_wait_max_s": round(float(row.avg_waiting_time_s_mean), 3),
                    "max_wait_mean_s": round(float(row.max_waiting_time_s_mean), 3),
                    "max_wait_std_s": round(float(row.max_waiting_time_s_std), 3),
                    "avg_queue_mean": round(float(row.avg_queue_length_mean), 3),
                    "throughput_mean": round(float(row.throughput_per_hour_mean), 2),
                    "switches_mean": round(float(row.num_phase_switches_mean), 2),
                    "lost_time_mean_s": round(float(row.lost_time_total_s_mean), 2),
                    "avg_green_mean_s": round(float(row.avg_green_length_s_mean), 2),
                    "guard_overrides_mean": round(float(row.guard_overrides_mean), 2),
                    "teleports_total": int(b_raw["teleports"].sum()),
                    "safety_violations_total": int(b_raw["safety_violations"].sum()),
                    "spread_note": "Deterministic / non-learning baseline (std over 5 test seeds shown in avg_wait_std_s)",
                }
            )

    for method in methods:
        n_planned = int((val_df["method"] == method).sum())
        m_df = per_run_df[per_run_df["method"] == method]
        for sc in SCENARIOS:
            grp = m_df[m_df["scenario"] == sc]
            if grp.empty:
                continue
            n_q = len(grp)
            robust_rows.append(
                {
                    "method": method,
                    "label": METHOD_LABELS[method],
                    "scenario": sc,
                    "runs_planned": n_planned,
                    "runs_qualified": n_q,
                    "avg_travel_mean_s": round(float(grp["avg_travel_time_s"].mean()), 3),
                    "avg_travel_std_s": round(float(grp["avg_travel_time_s"].std(ddof=1)) if n_q > 1 else 0.0, 3),
                    "avg_wait_mean_s": round(float(grp["avg_waiting_time_s"].mean()), 3),
                    "avg_wait_std_s": round(float(grp["avg_waiting_time_s"].std(ddof=1)) if n_q > 1 else 0.0, 3),
                    "avg_wait_min_s": round(float(grp["avg_waiting_time_s"].min()), 3),
                    "avg_wait_max_s": round(float(grp["avg_waiting_time_s"].max()), 3),
                    "max_wait_mean_s": round(float(grp["max_waiting_time_s"].mean()), 3),
                    "max_wait_std_s": round(float(grp["max_waiting_time_s"].std(ddof=1)) if n_q > 1 else 0.0, 3),
                    "avg_queue_mean": round(float(grp["avg_queue_length"].mean()), 3),
                    "throughput_mean": round(float(grp["throughput_per_hour"].mean()), 2),
                    "switches_mean": round(float(grp["num_phase_switches"].mean()), 2),
                    "lost_time_mean_s": round(float(grp["lost_time_total_s"].mean()), 2),
                    "avg_green_mean_s": round(float(grp["avg_green_length_s"].mean()), 2),
                    "guard_overrides_mean": round(float(grp["guard_overrides"].mean()), 2),
                    "teleports_total": int(grp["teleports_total"].sum()),
                    "safety_violations_total": int(grp["safety_violations_total"].sum()),
                    "spread_note": f"Mean +- std across N={n_q} training seeds",
                }
            )

            diffs = grp["wait_diff_vs_mp_s"]
            mp_w = float(grp["mp_wait_s"].mean())
            diff_mean = float(diffs.mean())
            per_seed_text = ", ".join(
                f"s{int(r.train_seed)}:{int(r.seed_wins_vs_mp)}/5" for r in grp.sort_values("train_seed").itertuples(index=False)
            )
            mp_rows.append(
                {
                    "method": method,
                    "label": METHOD_LABELS[method],
                    "scenario": sc,
                    "runs_qualified": n_q,
                    "rl_wait_mean_s": round(float(grp["avg_waiting_time_s"].mean()), 3),
                    "mp_wait_mean_s": round(mp_w, 3),
                    "wait_diff_mean_s": round(diff_mean, 3),
                    "wait_diff_std_s": round(float(diffs.std(ddof=1)) if n_q > 1 else 0.0, 3),
                    "wait_diff_pct_mean": round(100.0 * diff_mean / mp_w, 2) if mp_w > 0 else 0.0,
                    "wait_diff_min_s": round(float(diffs.min()), 3),
                    "wait_diff_max_s": round(float(diffs.max()), 3),
                    "runs_beating_mp": int(grp["run_beats_mp"].sum()),
                    "seed_pairs_total": int(grp["test_seeds"].sum()),
                    "seed_wins_vs_mp": int(grp["seed_wins_vs_mp"].sum()),
                    "per_run_seed_wins": per_seed_text,
                    "teleports_total": int(grp["teleports_total"].sum()),
                }
            )

    order_map = {k: i for i, k in enumerate(["fixed_time", "coordinated_fixed_time", "max_pressure", *methods])}
    rob_df = pd.DataFrame(robust_rows).sort_values(
        by=["scenario", "method"],
        key=lambda c: c.map(sc_order) if c.name == "scenario" else c.map(order_map),
    ).reset_index(drop=True)
    mp_df = pd.DataFrame(mp_rows).sort_values(
        by=["scenario", "method"],
        key=lambda c: c.map(sc_order) if c.name == "scenario" else c.map(order_map),
    ).reset_index(drop=True)
    return rob_df, mp_df


def compare_methods_vs_spread(per_run_df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Compare every pair of RL methods per scenario and 3-scenario overall against run-to-run spread."""
    if per_run_df.empty:
        return pd.DataFrame()

    # Add synthetic "overall" scenario averaging morning/evening/offpeak per training seed.
    overall_df = (
        per_run_df.groupby(["method", "train_seed"], as_index=False)
        .agg(
            avg_waiting_time_s=("avg_waiting_time_s", "mean"),
            avg_travel_time_s=("avg_travel_time_s", "mean"),
            max_waiting_time_s=("max_waiting_time_s", "mean"),
            teleports_total=("teleports_total", "sum"),
        )
    )
    overall_df["scenario"] = "overall"
    combined = pd.concat(
        [per_run_df[["method", "train_seed", "scenario", "avg_waiting_time_s", "teleports_total"]],
         overall_df[["method", "train_seed", "scenario", "avg_waiting_time_s", "teleports_total"]]],
        ignore_index=True,
    )

    rows: list[dict] = []
    for sc in [*SCENARIOS, "overall"]:
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                ma, mb = methods[i], methods[j]
                ga = combined[(combined["method"] == ma) & (combined["scenario"] == sc)].sort_values("train_seed")
                gb = combined[(combined["method"] == mb) & (combined["scenario"] == sc)].sort_values("train_seed")
                if ga.empty or gb.empty:
                    continue
                wa, wb = ga["avg_waiting_time_s"].to_numpy(), gb["avg_waiting_time_s"].to_numpy()
                mean_a, mean_b = float(wa.mean()), float(wb.mean())
                std_a = float(wa.std(ddof=1)) if len(wa) > 1 else 0.0
                std_b = float(wb.std(ddof=1)) if len(wb) > 1 else 0.0
                min_a, max_a = float(wa.min()), float(wa.max())
                min_b, max_b = float(wb.min()), float(wb.max())

                diff = mean_a - mean_b
                pooled_std = math.sqrt((std_a ** 2 + std_b ** 2) / 2.0)
                signal_to_spread = abs(diff) / pooled_std if pooled_std > 1e-9 else float("inf")
                ranges_overlap = max(min_a, min_b) <= min(max_a, max_b)

                paired = ga.merge(gb, on="train_seed", suffixes=("_a", "_b"))
                n_paired = len(paired)
                a_wins_paired = int((paired["avg_waiting_time_s_a"] < paired["avg_waiting_time_s_b"] - 1e-6).sum())
                b_wins_paired = int((paired["avg_waiting_time_s_b"] < paired["avg_waiting_time_s_a"] - 1e-6).sum())

                # Conservative rule: call difference real only if effect > pooled run std AND runs do not overlap
                # AND all matched training seeds agree on direction.
                consistent_all_runs = (a_wins_paired == n_paired) or (b_wins_paired == n_paired)
                holds_across_runs = (
                    len(wa) >= 3
                    and len(wb) >= 3
                    and signal_to_spread >= 1.0
                    and (not ranges_overlap)
                    and consistent_all_runs
                )
                verdict = (
                    f"{mb if diff > 0 else ma} CLEARLY BETTER"
                    if holds_across_runs
                    else "WITHIN RUN-TO-RUN NOISE"
                )
                rows.append(
                    {
                        "scenario": sc,
                        "method_a": ma,
                        "method_b": mb,
                        "mean_a_s": round(mean_a, 3),
                        "std_a_s": round(std_a, 3),
                        "range_a": f"[{min_a:.2f}, {max_a:.2f}]",
                        "mean_b_s": round(mean_b, 3),
                        "std_b_s": round(std_b, 3),
                        "range_b": f"[{min_b:.2f}, {max_b:.2f}]",
                        "diff_a_minus_b_s": round(diff, 3),
                        "pooled_run_std_s": round(pooled_std, 3),
                        "signal_to_spread": round(signal_to_spread, 2),
                        "ranges_overlap": ranges_overlap,
                        "paired_wins_a_vs_b": f"{a_wins_paired}/{n_paired}",
                        "holds_across_runs": holds_across_runs,
                        "verdict": verdict,
                    }
                )
    return pd.DataFrame(rows)


def plot_robustness_summary(
    rob_df: pd.DataFrame,
    per_run_df: pd.DataFrame,
    mp_df: pd.DataFrame,
    methods: list[str],
    out_path: Path,
) -> None:
    """Plot 3-seed mean ± std + individual seed dots alongside baselines and Max-Pressure margins."""
    fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(16.2, 8.6))
    top_order = ["fixed_time", "coordinated_fixed_time", "max_pressure", *methods]

    for col_idx, sc in enumerate(SCENARIOS):
        ax_top = axes[0, col_idx]
        x_pos = list(range(len(top_order)))
        for idx, m in enumerate(top_order):
            row = rob_df[(rob_df["method"] == m) & (rob_df["scenario"] == sc)]
            if row.empty:
                continue
            mean_v = float(row["avg_wait_mean_s"].iloc[0])
            std_v = float(row["avg_wait_std_s"].iloc[0])
            is_rl = m in methods
            ax_top.bar(
                idx,
                mean_v,
                width=0.66,
                yerr=std_v if (is_rl or m == "max_pressure") else None,
                capsize=4,
                color=METHOD_COLORS[m],
                alpha=0.82,
                edgecolor="black",
                linewidth=0.6,
            )
            if is_rl:
                pts = per_run_df[(per_run_df["method"] == m) & (per_run_df["scenario"] == sc)].sort_values("train_seed")
                offsets = np.linspace(-0.14, 0.14, len(pts))
                ax_top.scatter(
                    idx + offsets,
                    pts["avg_waiting_time_s"],
                    color="white",
                    edgecolor="black",
                    s=36,
                    zorder=5,
                    label="Individual train seed (3 runs)" if (col_idx == 0 and idx == len(top_order) - 1) else None,
                )

        ax_top.set_xticks(x_pos)
        ax_top.set_xticklabels([METHOD_LABELS[m].replace(" 60s", "") for m in top_order], rotation=28, ha="right", fontsize=8)
        ax_top.set_ylabel("Avg Waiting Time (s)")
        ax_top.set_title(f"{sc.capitalize()} Peak" if sc != "offpeak" else "Off-Peak")
        ax_top.grid(axis="y", linestyle="--", alpha=0.4)

        ax_bot = axes[1, col_idx]
        ax_bot.axhline(0.0, color="#1b7837", linestyle="--", linewidth=1.4, label="Max-Pressure parity (0 s)")
        for idx, m in enumerate(methods):
            row = mp_df[(mp_df["method"] == m) & (mp_df["scenario"] == sc)]
            if row.empty:
                continue
            d_mean = float(row["wait_diff_mean_s"].iloc[0])
            d_std = float(row["wait_diff_std_s"].iloc[0])
            ax_bot.bar(
                idx,
                d_mean,
                width=0.58,
                yerr=d_std,
                capsize=4,
                color=METHOD_COLORS[m],
                alpha=0.82,
                edgecolor="black",
                linewidth=0.6,
            )
            pts = per_run_df[(per_run_df["method"] == m) & (per_run_df["scenario"] == sc)].sort_values("train_seed")
            offsets = np.linspace(-0.14, 0.14, len(pts))
            ax_bot.scatter(
                idx + offsets,
                pts["wait_diff_vs_mp_s"],
                color="white",
                edgecolor="black",
                s=36,
                zorder=5,
            )

        ax_bot.set_xticks(list(range(len(methods))))
        ax_bot.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=22, ha="right", fontsize=8)
        ax_bot.set_ylabel("RL - Max-Pressure Wait (s)")
        ax_bot.set_title(f"{sc.capitalize()}: Margin vs Max-Pressure (< 0 = faster)")
        ax_bot.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Multi-Seed Robustness Check (3 Training Seeds x 5 Test Seeds; Dots = Individual Training Runs, Error Bars = +-1 Run Std)",
        fontsize=12.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_robustness_report(
    cfg: Optional[dict] = None,
    out_dir: Optional[Path] = None,
    methods: Optional[list[str]] = None,
    train_seeds: Optional[list[int]] = None,
) -> dict:
    """Aggregate all robustness training seeds, compare vs Max-Pressure and run spread, and write outputs."""
    cfg = cfg or load_config()
    rob_cfg = cfg["robustness"]
    use_methods = methods or list(rob_cfg["methods"])
    use_seeds = [int(s) for s in (train_seeds or rob_cfg["train_seeds"])]
    target_dir = out_dir or (ROOT / rob_cfg["results_dir"])
    target_dir.mkdir(parents=True, exist_ok=True)

    seed_info = check_robustness_seed_disjointness(cfg)
    base_runs = _load_mp_baseline_runs(cfg)
    val_df, test_df = collect_method_runs(cfg, methods=use_methods, train_seeds=use_seeds)
    per_run_df = summarize_per_run(test_df, base_runs)
    rob_df, mp_df = summarize_across_runs(per_run_df, val_df, base_runs, use_methods)
    pair_df = compare_methods_vs_spread(per_run_df, use_methods)

    val_df.to_csv(target_dir / "per_run_validation.csv", index=False)
    per_run_df.to_csv(target_dir / "per_run_test_summary.csv", index=False)
    rob_df.to_csv(target_dir / "robustness_summary.csv", index=False)
    mp_df.to_csv(target_dir / "paired_vs_max_pressure_robustness.csv", index=False)
    pair_df.to_csv(target_dir / "method_vs_method_robustness.csv", index=False)
    if not per_run_df.empty:
        plot_robustness_summary(rob_df, per_run_df, mp_df, use_methods, target_dir / "robustness_wait_and_spread.png")

    print(f"Saved robustness tables and chart to {target_dir}", flush=True)
    return {
        "seed_info": seed_info,
        "out_dir": str(target_dir),
        "val_runs": len(val_df),
        "qualified_runs": int((val_df["status"] == "QUALIFIED").sum()),
    }


def main() -> None:
    """CLI entrypoint for multi-seed robustness analysis."""
    parser = argparse.ArgumentParser(description="Aggregate 3-seed RL robustness runs and compare against spread.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output folder (default: results/robustness).")
    parser.add_argument("--methods", nargs="+", default=None, help="Subset of methods (default: from settings.toml).")
    parser.add_argument("--train-seeds", nargs="+", type=int, default=None, help="Subset of train seeds.")
    args = parser.parse_args()
    out_path = Path(args.out_dir) if args.out_dir else None
    if out_path is not None and not out_path.is_absolute():
        out_path = ROOT / out_path
    run_robustness_report(out_dir=out_path, methods=args.methods, train_seeds=args.train_seeds)


if __name__ == "__main__":
    main()
