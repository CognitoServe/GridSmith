"""Evaluate Item 2: Dynamic 8s Closing Countdown across Actuated, Coordinated-Actuated, and Stage D."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from agents.eval_stage_d import _get_cached_model, _summarize_stage_d_cycles
from baselines.actuated_dual_ring import run_episode as run_actuated_episode
from baselines.coordinated_actuated import run_episode as run_coord_actuated_episode
from baselines.run_baselines import DualRingRunRecorder, load_phase_state_map
from envs.safe_env import load_config, load_dual_ring_spec, load_network_foes
from envs.stage_d_env import run_stage_d_episode


SCENARIO_ORDER = ["morning", "evening", "offpeak"]


def _worker_eval(task: tuple) -> dict[str, Any]:
    (
        ctrl_base,
        variant_tag,
        train_seed,
        ckpt_label,
        ckpt_path,
        scenario,
        val_seed,
        lock_s,
        effect_on,
    ) = task
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    cfg = load_config()
    spec = load_dual_ring_spec(cfg)
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))

    warmup_s = int(cfg["demand"]["warmup_seconds"])
    measure_s = int(cfg["demand"]["measure_seconds"])
    total_s = warmup_s + measure_s
    min_g = int(cfg["signal_timings"]["min_green"])
    max_g = int(cfg["signal_timings"]["max_green"])
    val_dir = ROOT / cfg["training"]["stage_d"].get("val_demand_dir", "demand/val")
    route_path = val_dir / f"{scenario}_seed{val_seed}.rou.xml"

    rec = DualRingRunRecorder(
        cfg=cfg,
        controller_name=ctrl_base,
        scenario=scenario,
        seed=int(val_seed),
        warmup_s=warmup_s,
        total_s=total_s,
        min_green_s=min_g,
        max_green_s=max_g,
        decision_step_s=1,
        phase_map=phase_map,
        collect_junction_stats=False,
    )

    fd, tf_name = tempfile.mkstemp(suffix=".xml")
    os.close(fd)
    try:
        extra: dict[str, Any] = {
            "variant": variant_tag,
            "train_seed": int(train_seed),
            "ckpt_label": ckpt_label,
        }
        if ctrl_base == "stage_d":
            model = _get_cached_model(ckpt_path)
            ep_info = run_stage_d_episode(
                route_file=str(route_path),
                seed=int(val_seed),
                total_seconds=total_s,
                model=model,
                step_callback=rec.on_step,
                tripinfo_file=tf_name,
                on_start=rec.attach,
                deterministic=True,
                dynamic_countdown_s=int(lock_s),
                dynamic_countdown_effect=bool(effect_on),
            )
            cyc_logs = ep_info.pop("cycle_logs", [])
            extra.update(_summarize_stage_d_cycles(cyc_logs, spec))
        elif ctrl_base == "actuated_dual_ring":
            ep_info = run_actuated_episode(
                route_file=str(route_path),
                seed=int(val_seed),
                total_seconds=total_s,
                step_callback=rec.on_step,
                tripinfo_file=tf_name,
                on_start=rec.attach,
                scenario=scenario,
                track_spillback_exposure=True,
                dynamic_countdown_s=int(lock_s),
                dynamic_countdown_effect=bool(effect_on),
            )
        elif ctrl_base == "coordinated_actuated":
            ep_info = run_coord_actuated_episode(
                route_file=str(route_path),
                seed=int(val_seed),
                total_seconds=total_s,
                step_callback=rec.on_step,
                tripinfo_file=tf_name,
                on_start=rec.attach,
                scenario=scenario,
                track_spillback_exposure=True,
                dynamic_countdown_s=int(lock_s),
                dynamic_countdown_effect=bool(effect_on),
            )
        else:
            raise ValueError(f"Unsupported controller for dynamic countdown: {ctrl_base}")

        for k in (
            "dynamic_countdown_s",
            "dyn_cd_locks_gap_or_force",
            "dyn_cd_locks_limit",
            "dyn_cd_extra_green_s",
            "dyn_cd_waiting_greens_with_cd",
            "dyn_cd_waiting_greens_without_cd",
            "countdown_boosted_greens",
            "countdown_boosted_vehicles_total",
        ):
            extra[k] = int(ep_info.get(k, 0))

        row, _, _, _ = rec.finalize(
            tripinfo_path=Path(tf_name),
            route_file=route_path,
            foes=foes,
            phase_map=phase_map,
            timings=cfg["signal_timings"],
            ep_info=ep_info,
            collect_details=False,
            countdown_enabled=bool(effect_on),
            extra_fields=extra,
        )
        return row
    finally:
        if os.path.exists(tf_name):
            os.remove(tf_name)


def _strict_wins(df_merged: pd.DataFrame, lhs_col: str, rhs_col: str) -> tuple[int, int]:
    lhs_w = 0
    rhs_w = 0
    for _, r in df_merged.iterrows():
        l_bad = int(r[f"teleports_{lhs_col}"]) > 0 or bool(r[f"collapsed_{lhs_col}"])
        r_bad = int(r[f"teleports_{rhs_col}"]) > 0 or bool(r[f"collapsed_{rhs_col}"])
        if l_bad and not r_bad:
            rhs_w += 1
        elif r_bad and not l_bad:
            lhs_w += 1
        elif not l_bad and not r_bad:
            if float(r[f"avg_waiting_time_s_{lhs_col}"]) < float(r[f"avg_waiting_time_s_{rhs_col}"]):
                lhs_w += 1
            elif float(r[f"avg_waiting_time_s_{rhs_col}"]) < float(r[f"avg_waiting_time_s_{lhs_col}"]):
                rhs_w += 1
    return lhs_w, rhs_w


def _load_stock_runs(cfg: dict) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    sd_runs = pd.read_csv(ROOT / cfg["startup_delay_study"]["results_dir"] / "countdown_runs.csv")
    act = sd_runs[(sd_runs["controller"] == "actuated_dual_ring") & (sd_runs["countdown_active"] == False)].copy()
    act["variant"] = "stock"
    act["train_seed"] = 0
    frames.append(act)

    ca_runs = pd.read_csv(ROOT / cfg["baselines"]["coordinated_actuated"]["results_dir"] / "coordinated_actuated_runs.csv").copy()
    ca_runs["variant"] = "stock"
    ca_runs["train_seed"] = 0
    frames.append(ca_runs)

    sd_val = pd.read_csv(ROOT / cfg["training"]["stage_d"]["results_dir"] / "stage_d_val_runs.csv").copy()
    sd_val["variant"] = "stock"
    frames.append(sd_val)

    return pd.concat(frames, ignore_index=True)


def _build_chart(summary_df: pd.DataFrame, out_path: Path) -> None:
    ctrls = ["actuated_dual_ring", "coordinated_actuated", "stage_d"]
    ctrl_labels = {
        "actuated_dual_ring": "Actuated DR",
        "coordinated_actuated": "Coord-Actuated",
        "stage_d": "Stage D v1 (3 runs)",
    }
    variants = ["stock", "dyn8_nocd", "dyn8_cd"]
    var_labels = {
        "stock": "Stock (no 8s lock, no CD)",
        "dyn8_nocd": "Dyn 8s Lock (no CD boost)",
        "dyn8_cd": "Dyn 8s Lock + Queue CD",
    }
    colors = {"stock": "#4C72B0", "dyn8_nocd": "#DD8452", "dyn8_cd": "#55A868"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    x = np.arange(len(ctrls))
    width = 0.25

    for ax, sc in zip(axes, SCENARIO_ORDER):
        sub = summary_df[summary_df["scenario"] == sc]
        for idx, var in enumerate(variants):
            vals = []
            errs = []
            for ctrl in ctrls:
                row = sub[(sub["controller"] == ctrl) & (sub["variant"] == var)]
                vals.append(float(row["avg_wait_s_mean"].iloc[0]) if not row.empty else 0.0)
                errs.append(float(row["avg_wait_s_std"].iloc[0]) if not row.empty else 0.0)
            bars = ax.bar(
                x + (idx - 1) * width,
                vals,
                width,
                yerr=errs,
                capsize=3,
                label=var_labels[var] if sc == "morning" else None,
                color=colors[var],
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_title(sc.title())
        ax.set_xticks(x)
        ax.set_xticklabels([ctrl_labels[c] for c in ctrls], rotation=12, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Validation Avg Waiting Time (s)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Item 2: Dynamic 8s Closing Countdown (Validation Seeds 501..905)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Item 2 Dynamic 8s Countdown.")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    cfg = load_config()
    lock_s = int(cfg["startup_delay_study"].get("dynamic_countdown_lock_s", 8))
    out_dir = ROOT / cfg["startup_delay_study"].get("dynamic_countdown_results_dir", "results/dynamic_countdown_val")
    out_dir.mkdir(parents=True, exist_ok=True)
    val_seeds = [int(s) for s in cfg["training"]["stage_d"]["val_seeds"]]

    sel_df = pd.read_csv(ROOT / cfg["training"]["stage_d"]["results_dir"] / "stage_d_seed_selection.csv")
    selected_ckpts = sel_df[sel_df["selected"] == True].sort_values("train_seed")

    tasks: list[tuple] = []
    for variant_tag, effect_on in (("dyn8_cd", True), ("dyn8_nocd", False)):
        for ctrl in ("actuated_dual_ring", "coordinated_actuated"):
            for sc in SCENARIO_ORDER:
                for vs in val_seeds:
                    tasks.append((ctrl, variant_tag, 0, "rule", "", sc, vs, lock_s, effect_on))
        for _, ck in selected_ckpts.iterrows():
            for sc in SCENARIO_ORDER:
                for vs in val_seeds:
                    tasks.append(
                        (
                            "stage_d",
                            variant_tag,
                            int(ck["train_seed"]),
                            str(ck["ckpt_label"]),
                            str(ck["ckpt_path"]),
                            sc,
                            vs,
                            lock_s,
                            effect_on,
                        )
                    )

    print(f"Running {len(tasks)} Dynamic {lock_s}s Countdown runs on {args.workers} workers...")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        futs = [pool.submit(_worker_eval, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            if len(rows) % 15 == 0 or len(rows) == len(tasks):
                print(f"  Completed {len(rows)}/{len(tasks)} runs...")

    dyn_df = pd.DataFrame(rows).sort_values(
        ["controller", "variant", "train_seed", "scenario", "seed"]
    )
    dyn_df.to_csv(out_dir / "dynamic_countdown_runs.csv", index=False)

    stock_df = _load_stock_runs(cfg)
    combined_df = pd.concat([stock_df, dyn_df], ignore_index=True)

    summary_rows = []
    for ctrl in ("actuated_dual_ring", "coordinated_actuated", "stage_d"):
        for var in ("stock", "dyn8_nocd", "dyn8_cd"):
            for sc in SCENARIO_ORDER:
                sub = combined_df[
                    (combined_df["controller"] == ctrl)
                    & (combined_df["variant"] == var)
                    & (combined_df["scenario"] == sc)
                ]
                summary_rows.append(
                    {
                        "controller": ctrl,
                        "variant": var,
                        "scenario": sc,
                        "runs": int(len(sub)),
                        "avg_wait_s_mean": round(float(sub["avg_waiting_time_s"].mean()), 2),
                        "avg_wait_s_std": round(float(sub["avg_waiting_time_s"].std()), 2),
                        "max_wait_s_mean": round(float(sub["max_waiting_time_s"].mean()), 1),
                        "res_q_mean": round(float(sub["residual_queue_after_green_mean"].mean()), 3),
                        "avg_green_s_mean": round(float(sub["avg_green_length_s"].mean()), 2),
                        "cycle_s_mean": round(float(sub["cycle_length_s"].mean()), 2),
                        "switches_mean": round(float(sub["num_phase_switches"].mean()), 1),
                        "throughput_pct_mean": round(float(sub["throughput_pct_demand"].mean()), 2),
                        "locks_gap_or_force_mean": round(float(sub["dyn_cd_locks_gap_or_force"].mean()), 1)
                        if "dyn_cd_locks_gap_or_force" in sub and sub["dyn_cd_locks_gap_or_force"].notna().any()
                        else 0.0,
                        "locks_limit_mean": round(float(sub["dyn_cd_locks_limit"].mean()), 1)
                        if "dyn_cd_locks_limit" in sub and sub["dyn_cd_locks_limit"].notna().any()
                        else 0.0,
                        "extra_green_s_mean": round(float(sub["dyn_cd_extra_green_s"].mean()), 1)
                        if "dyn_cd_extra_green_s" in sub and sub["dyn_cd_extra_green_s"].notna().any()
                        else 0.0,
                        "boosted_greens_mean": round(float(sub["countdown_boosted_greens"].mean()), 1)
                        if "countdown_boosted_greens" in sub and sub["countdown_boosted_greens"].notna().any()
                        else 0.0,
                        "boosted_vehicles_mean": round(float(sub["countdown_boosted_vehicles_total"].mean()), 1)
                        if "countdown_boosted_vehicles_total" in sub and sub["countdown_boosted_vehicles_total"].notna().any()
                        else 0.0,
                        "waiting_greens_with_cd_mean": round(float(sub["dyn_cd_waiting_greens_with_cd"].mean()), 1)
                        if "dyn_cd_waiting_greens_with_cd" in sub and sub["dyn_cd_waiting_greens_with_cd"].notna().any()
                        else 0.0,
                        "waiting_greens_without_cd_mean": round(float(sub["dyn_cd_waiting_greens_without_cd"].mean()), 1)
                        if "dyn_cd_waiting_greens_without_cd" in sub and sub["dyn_cd_waiting_greens_without_cd"].notna().any()
                        else 0.0,
                        "collapsed_runs": int(sub["collapsed"].sum()),
                        "teleports_total": int(sub["teleports"].sum()),
                        "safety_violations_total": int(sub["safety_violations"].sum()),
                    }
                )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "dynamic_countdown_summary.csv", index=False)

    # Paired comparisons vs Stock (same controller) & vs Stock Actuated DR champion.
    paired_vs_stock = []
    paired_vs_act = []
    stock_act = stock_df[stock_df["controller"] == "actuated_dual_ring"]
    for ctrl in ("actuated_dual_ring", "coordinated_actuated", "stage_d"):
        st_ctrl = stock_df[stock_df["controller"] == ctrl]
        for var in ("dyn8_nocd", "dyn8_cd"):
            dv = dyn_df[(dyn_df["controller"] == ctrl) & (dyn_df["variant"] == var)]
            for sc in SCENARIO_ORDER:
                m_own = dv[dv["scenario"] == sc].merge(
                    st_ctrl[st_ctrl["scenario"] == sc],
                    on=["train_seed", "seed"],
                    suffixes=("_dyn", "_stock"),
                )
                dw_own, sw_own = _strict_wins(m_own, "dyn", "stock")
                diff_own = m_own["avg_waiting_time_s_dyn"] - m_own["avg_waiting_time_s_stock"]
                paired_vs_stock.append(
                    {
                        "controller": ctrl,
                        "variant": var,
                        "scenario": sc,
                        "pairs": int(len(m_own)),
                        "dyn_wins": dw_own,
                        "stock_wins": sw_own,
                        "wait_diff_dyn_minus_stock_s": round(float(diff_own.mean()), 2),
                        "resq_diff": round(
                            float(
                                (m_own["residual_queue_after_green_mean_dyn"] - m_own["residual_queue_after_green_mean_stock"]).mean()
                            ),
                            3,
                        ),
                        "dyn_collapsed": int(m_own["collapsed_dyn"].sum()),
                        "dyn_teleports": int(m_own["teleports_dyn"].sum()),
                    }
                )

                m_act = dv[dv["scenario"] == sc].merge(
                    stock_act[stock_act["scenario"] == sc],
                    on="seed",
                    suffixes=("_dyn", "_act"),
                )
                dw_act, aw_act = _strict_wins(m_act, "dyn", "act")
                diff_act = m_act["avg_waiting_time_s_dyn"] - m_act["avg_waiting_time_s_act"]
                paired_vs_act.append(
                    {
                        "controller": ctrl,
                        "variant": var,
                        "scenario": sc,
                        "pairs": int(len(m_act)),
                        "dyn_wins_vs_act": dw_act,
                        "act_wins": aw_act,
                        "wait_diff_vs_act_s": round(float(diff_act.mean()), 2),
                        "dyn_collapsed": int(m_act["collapsed_dyn"].sum()),
                        "dyn_teleports": int(m_act["teleports_dyn"].sum()),
                    }
                )

    # Also compute direct dyn8_cd vs dyn8_nocd (pure waiting-queue countdown effect!).
    effect_rows = []
    for ctrl in ("actuated_dual_ring", "coordinated_actuated", "stage_d"):
        dcd = dyn_df[(dyn_df["controller"] == ctrl) & (dyn_df["variant"] == "dyn8_cd")]
        dnocd = dyn_df[(dyn_df["controller"] == ctrl) & (dyn_df["variant"] == "dyn8_nocd")]
        for sc in SCENARIO_ORDER:
            m = dcd[dcd["scenario"] == sc].merge(
                dnocd[dnocd["scenario"] == sc],
                on=["train_seed", "seed"],
                suffixes=("_cd", "_nocd"),
            )
            cd_w, nocd_w = _strict_wins(m, "cd", "nocd")
            effect_rows.append(
                {
                    "controller": ctrl,
                    "scenario": sc,
                    "pairs": int(len(m)),
                    "cd_wins_over_nocd": cd_w,
                    "nocd_wins": nocd_w,
                    "cd_minus_nocd_s": round(
                        float((m["avg_waiting_time_s_cd"] - m["avg_waiting_time_s_nocd"]).mean()), 2
                    ),
                }
            )

    pd.DataFrame(paired_vs_stock).to_csv(out_dir / "dynamic_countdown_paired_vs_stock.csv", index=False)
    pd.DataFrame(paired_vs_act).to_csv(out_dir / "dynamic_countdown_paired_vs_actuated.csv", index=False)
    pd.DataFrame(effect_rows).to_csv(out_dir / "dynamic_countdown_cd_effect.csv", index=False)
    _build_chart(summary_df, out_dir / "dynamic_countdown_comparison.png")

    print("\n=== SUMMARY BY CONTROLLER x VARIANT x SCENARIO ===")
    print(
        summary_df[
            [
                "controller",
                "variant",
                "scenario",
                "avg_wait_s_mean",
                "avg_wait_s_std",
                "max_wait_s_mean",
                "res_q_mean",
                "avg_green_s_mean",
                "boosted_vehicles_mean",
                "collapsed_runs",
                "teleports_total",
            ]
        ].to_string(index=False)
    )
    print("\n=== PAIRED VS OWN STOCK (dyn8_cd / dyn8_nocd vs no-lock) ===")
    print(pd.DataFrame(paired_vs_stock).to_string(index=False))
    print("\n=== PURE COUNTDOWN DRIVER EFFECT (dyn8_cd vs dyn8_nocd) ===")
    print(pd.DataFrame(effect_rows).to_string(index=False))


if __name__ == "__main__":
    main()
