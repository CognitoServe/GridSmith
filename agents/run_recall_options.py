"""Compare recall options A (accounting), B (detector-health), and C (180s/240s blind probe)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.run_final_eval import _run_parallel_tasks, build_paired_vs_actuated, get_seed_sets
from agents.verify_tripinfo import verify_holdout_csv
from baselines.run_baselines import build_summary
from envs.safe_env import load_config


RECALL_OPTIONS: tuple[tuple[str, str, float | None, str], ...] = (
    ("opt_a_accounting", "accounting", None, "A: Accounting (>60s)"),
    ("opt_b_health", "detector_health", None, "B: Detector-Health (180s)"),
    ("opt_c_180", "blind_probe", 180.0, "C: Blind Probe (180s, 8s minG)"),
    ("opt_c_240", "blind_probe", 240.0, "C: Blind Probe (240s, 8s minG)"),
)


def make_options_comparison_chart(comp_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 10%-invisible teleports, normal wait cost %, and recall firing rate across all options."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    fig.suptitle(
        "Smarter Safety Recall Options Comparison (Actuated DR & Frozen Stage D v2, 15 Hold-Out Seeds × 3 Scenarios)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Order includes prior 120s baseline reference + A, B, C-180, C-240
    opts = list(comp_df["option_label"].drop_duplicates())
    x = np.arange(len(opts))
    w = 0.36
    act_rows = comp_df[comp_df["base_ctrl"] == "actuated_dual_ring"].set_index("option_label").loc[opts]
    sd_rows = comp_df[comp_df["base_ctrl"] == "stage_d_v2"].set_index("option_label").loc[opts]

    # Panel A: 10% Invisible Teleports (Target = 0)
    ax = axes[0]
    b1 = ax.bar(x - w / 2, act_rows["noisy_teleports_sum"], width=w, label="Actuated DR", color="#2ca02c")
    b2 = ax.bar(x + w / 2, sd_rows["noisy_teleports_sum"], width=w, label="Stage D v2", color="#1f77b4")
    max_tel = max(7, int(max(act_rows["noisy_teleports_sum"].max(), sd_rows["noisy_teleports_sum"].max())))
    for bars in (b1, b2):
        for bar in bars:
            v = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylim(0, max_tel + 2.0)
    ax.set_xticks(x)
    ax.set_xticklabels(opts, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Total Teleports across 45 Noisy Runs")
    ax.set_title("A. 10% Invisible Cars: Teleports (Target = 0)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: Normal Traffic Wait Cost (%) vs No Recall (Target < 3%)
    ax = axes[1]
    b1 = ax.bar(x - w / 2, act_rows["clean_cost_pct"], width=w, label="Actuated DR", color="#2ca02c")
    b2 = ax.bar(x + w / 2, sd_rows["clean_cost_pct"], width=w, label="Stage D v2", color="#1f77b4")
    for bars, dx_off in ((b1, -0.02), (b2, 0.02)):
        for bar in bars:
            v = float(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2 + dx_off, v + 0.45, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(3.0, color="#d62728", ls="--", lw=1.3, label="Target < +3%")
    ax.set_ylim(0, 24.5)
    ax.set_xticks(x)
    ax.set_xticklabels(opts, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Normal Wait Cost vs No Recall (%)")
    ax.set_title("B. Normal Hold-Out Traffic Cost (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Normal Recall Triggers / Hour
    ax = axes[2]
    b1 = ax.bar(x - w / 2, act_rows["clean_recalls_per_h"], width=w, label="Actuated DR", color="#2ca02c")
    b2 = ax.bar(x + w / 2, sd_rows["clean_recalls_per_h"], width=w, label="Stage D v2", color="#1f77b4")
    for bars in (b1, b2):
        for bar in bars:
            v = float(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(opts, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Recall Fires / Hour (Normal Traffic)")
    ax.set_title("C. Normal-Traffic Recall Firing Rate (/h)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    chart_path = out_dir / "recall_options_comparison.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)
    return chart_path


def run_options_comparison(
    cfg: dict,
    workers: int = 10,
    options_filter: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate selected recall options across clean and 10%-invisible hold-out runs."""
    fe = cfg["final_eval"]
    out_dir = ROOT / fe["results_dir"]
    tripinfo_dir = ROOT / fe["tripinfo_dir"] / "recall_options"
    tripinfo_dir.mkdir(parents=True, exist_ok=True)
    old_seeds, _, all_seeds = get_seed_sets(cfg)
    old_set = set(old_seeds)

    hold_df = pd.read_csv(out_dir / "final_holdout_runs.csv")
    rob_df = pd.read_csv(out_dir / "robustness_runs.csv")
    prior_rec_df = pd.read_csv(out_dir / "recall_runs.csv")

    chosen_opts = [
        o for o in RECALL_OPTIONS if (options_filter is None or o[0] in options_filter)
    ]

    tasks: list[dict[str, Any]] = []
    for opt_id, mode_str, interval_val, _ in chosen_opts:
        for base_ctrl in ("stage_d_v2", "actuated_dual_ring"):
            for noisy, cond_sfx in ((False, "clean"), (True, "noisy")):
                ctrl_label = f"{base_ctrl}_{opt_id}_{cond_sfx}"
                for sc in fe["scenarios"]:
                    for seed in all_seeds:
                        tasks.append(
                            {
                                "ctrl_label": ctrl_label,
                                "base_ctrl": base_ctrl,
                                "countdown": False,
                                "scenario": sc,
                                "seed": seed,
                                "seed_split": "old_5" if seed in old_set else "new_10",
                                "collect_hacks": False,
                                "tripinfo_path": str(tripinfo_dir / f"{ctrl_label}_{sc}_seed{seed}.xml"),
                                "noisy_sensors": noisy,
                                "ai_outage_windows": None,
                                "safety_recall_override": interval_val,
                                "recall_mode_override": mode_str,
                                "condition": f"{opt_id}_{cond_sfx}",
                            }
                        )

    res_list = _run_parallel_tasks(
        tasks, workers=workers, label=f"Recall Options ({len(chosen_opts)}x2x2x45={len(tasks)})"
    )
    new_df = pd.DataFrame([r["row"] for r in res_list])
    runs_csv = out_dir / "recall_options_runs.csv"
    if options_filter is not None and runs_csv.exists():
        old_df = pd.read_csv(runs_csv)
        new_ctrls = set(new_df["controller"].unique())
        opt_runs_df = pd.concat(
            [old_df[~old_df["controller"].isin(new_ctrls)], new_df],
            ignore_index=True,
        )
        summary_opts = RECALL_OPTIONS
    else:
        opt_runs_df = new_df
        summary_opts = chosen_opts
    opt_runs_df.to_csv(runs_csv, index=False)

    opt_summary = build_summary(opt_runs_df, extra_group_cols=["condition"])
    opt_summary.to_csv(out_dir / "recall_options_summary.csv", index=False)

    warmup_s = float(cfg["demand"]["warmup_seconds"])
    total_s = warmup_s + float(cfg["demand"]["measure_seconds"])
    tol_s = max(0.015, float(fe.get("tripinfo_tol_s", 0.01)) + 0.005)
    ver_rows = verify_holdout_csv(
        runs_csv=runs_csv,
        tripinfo_dir=tripinfo_dir,
        out_csv=out_dir / "recall_options_tripinfo_verification.csv",
        warmup_s=warmup_s,
        total_s=total_s,
        tol_s=tol_s,
    )
    print(f"Verified all {len(ver_rows)} option raw tripinfo XML files cleanly.", flush=True)

    # Build unified comparison table: Prior Blind 120s + A + B + C-180 + C-240
    comp_rows: list[dict[str, Any]] = []
    all_entries: list[tuple[str, str, pd.DataFrame, str]] = [
        ("blind_120", "Blind 120s (Prev)", prior_rec_df, "prev_120"),
    ] + [(o[0], o[3], opt_runs_df, o[0]) for o in summary_opts]

    paired_chunks: list[pd.DataFrame] = []
    for entry_id, entry_label, src_df, prefix in all_entries:
        for base_ctrl in ("actuated_dual_ring", "stage_d_v2"):
            if entry_id == "blind_120":
                c_sub = src_df[src_df["controller"] == f"{base_ctrl}_recall"]
                n_sub = src_df[src_df["controller"] == f"{base_ctrl}_noisy_recall"]
            else:
                c_sub = src_df[src_df["controller"] == f"{base_ctrl}_{prefix}_clean"]
                n_sub = src_df[src_df["controller"] == f"{base_ctrl}_{prefix}_noisy"]

            b_clean = hold_df[hold_df["controller"] == base_ctrl].set_index(["scenario", "seed"])
            b_noisy = rob_df[rob_df["controller"] == f"{base_ctrl}_noisy"].set_index(["scenario", "seed"])

            p_clean = build_paired_vs_actuated(c_sub, baseline_df=b_clean.reset_index(), baseline_ctrl=base_ctrl)
            p_clean["option_id"] = entry_id
            p_clean["pair_type"] = "clean_vs_no_recall"
            paired_chunks.append(p_clean)

            c_idx = c_sub.set_index(["scenario", "seed"])
            diff_wait = c_idx["avg_waiting_time_s"] - b_clean.loc[c_idx.index, "avg_waiting_time_s"]
            clean_mean = float(c_sub["avg_waiting_time_s"].mean())
            base_clean_mean = float(b_clean["avg_waiting_time_s"].mean())
            cost_s = clean_mean - base_clean_mean
            cost_pct = 100.0 * cost_s / base_clean_mean

            sc_costs = {}
            for sc in fe["scenarios"]:
                cm = float(c_sub[c_sub["scenario"] == sc]["avg_waiting_time_s"].mean())
                bm = float(b_clean.loc[sc, "avg_waiting_time_s"].mean())
                sc_costs[sc] = 100.0 * (cm - bm) / bm

            comp_rows.append(
                {
                    "option_id": entry_id,
                    "option_label": entry_label,
                    "base_ctrl": base_ctrl,
                    "noisy_wait_mean_s": round(float(n_sub["avg_waiting_time_s"].mean()), 2),
                    "noisy_max_wait_mean_s": round(float(n_sub["max_waiting_time_s"].mean()), 1),
                    "noisy_max_wait_worst_s": round(float(n_sub["max_waiting_time_s"].max()), 1),
                    "noisy_teleports_sum": int(n_sub["teleports"].sum()),
                    "noisy_collapsed_sum": int(n_sub["collapsed"].sum()),
                    "noisy_violations_sum": int(n_sub["safety_violations"].sum()),
                    "noisy_recalls_per_h": round(float(n_sub["recall_triggers"].mean()), 2),
                    "clean_wait_mean_s": round(clean_mean, 2),
                    "no_recall_wait_mean_s": round(base_clean_mean, 2),
                    "clean_cost_s": round(cost_s, 3),
                    "clean_cost_pct": round(cost_pct, 2),
                    "clean_cost_std_s": round(float(diff_wait.std(ddof=1)), 2),
                    "clean_morning_cost_pct": round(sc_costs["morning"], 2),
                    "clean_evening_cost_pct": round(sc_costs["evening"], 2),
                    "clean_offpeak_cost_pct": round(sc_costs["offpeak"], 2),
                    "clean_recalls_per_h": round(float(c_sub["recall_triggers"].mean()), 2),
                    "clean_teleports_sum": int(c_sub["teleports"].sum()),
                    "clean_collapsed_sum": int(c_sub["collapsed"].sum()),
                    "clean_violations_sum": int(c_sub["safety_violations"].sum()),
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "recall_options_comparison.csv", index=False)
    paired_df = pd.concat(paired_chunks, ignore_index=True)
    paired_df.to_csv(out_dir / "recall_options_paired.csv", index=False)
    make_options_comparison_chart(comp_df, out_dir)
    return comp_df, paired_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare recall options A, B, C on actuated and Stage D v2.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--options", nargs="+", default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    out_dir = ROOT / cfg["final_eval"]["results_dir"]
    if args.report_only:
        comp_df = pd.read_csv(out_dir / "recall_options_comparison.csv")
        chart = make_options_comparison_chart(comp_df, out_dir)
        print(f"Regenerated {chart}", flush=True)
        return
    comp_df, _ = run_options_comparison(
        cfg, workers=max(1, min(10, int(args.workers))), options_filter=args.options
    )
    print(comp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
