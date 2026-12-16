"""Evaluate Stage D checkpoints (strict selection, nominal val, stress suite, slip-right layout)."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.run_baselines import DualRingRunRecorder, build_summary, load_phase_state_map
from baselines.run_layout_study import LAYOUT_SCENARIO_ORDER, prepare_layout_routes
from baselines.run_stress_suite import STRESS_ORDER, prepare_stress_routes
from envs.safe_env import load_config, load_dual_ring_spec, load_network_foes
from envs.stage_d_env import run_stage_d_episode


_MODEL_CACHE: dict[str, PPO] = {}


def _get_cached_model(ckpt_path: str) -> PPO:
    torch.set_num_threads(1)
    model = _MODEL_CACHE.get(ckpt_path)
    if model is None:
        model = PPO.load(ckpt_path, device="cpu")
        _MODEL_CACHE[ckpt_path] = model
    return model


def _summarize_stage_d_cycles(cycle_logs: list[dict[str, Any]], spec) -> dict[str, float]:
    if not cycle_logs:
        return {
            "mean_cycle_s": float("nan"),
            "mean_coord_strength": float("nan"),
            "mean_rel_12_s": float("nan"),
            "mean_rel_23_s": float("nan"),
            "mean_gap_s": float("nan"),
            "mean_sl_max_green_s": float("nan"),
            "mean_r_max_green_s": float("nan"),
            "pct_swapped_pair_order": float("nan"),
        }
    sl_idx = [i for i, n in enumerate(spec.movement_names) if n.endswith("_SL")]
    r_idx = [i for i, n in enumerate(spec.movement_names) if not n.endswith("_SL")]
    cycles, cs_list, r12_list, r23_list = [], [], [], []
    gaps, sl_caps, r_caps, swaps = [], [], [], []
    d12_list, d23_list, base_c_list, base_spd_list = [], [], [], []
    for entry in cycle_logs:
        d = entry["decoded"]
        cycles.append(float(d["cycle_s"]))
        cs_list.append(float(d["coord_strength"]))
        r12_list.append(float(d["rel_12_s"]))
        r23_list.append(float(d["rel_23_s"]))
        if "d_rel_12_s" in d:
            d12_list.append(float(d["d_rel_12_s"]))
            d23_list.append(float(d["d_rel_23_s"]))
            base_c_list.append(float(d.get("base_cycle_s", d["cycle_s"])))
            base_spd_list.append(float(d.get("base_speed_mps", 13.89)))
        for j_id, g_val in d["max_gap_by_j"].items():
            gaps.append(float(g_val))
        for j_id, caps in d["mov_max_greens_by_j"].items():
            sl_caps.extend(float(caps[i]) for i in sl_idx)
            r_caps.extend(float(caps[i]) for i in r_idx)
        for j_id, omap in d["ring_order_by_j"].items():
            for key, seq in omap.items():
                swaps.append(1.0 if tuple(seq) != tuple(spec.ring_movements[key]) else 0.0)
    out = {
        "mean_cycle_s": round(float(np.mean(cycles)), 2),
        "mean_coord_strength": round(float(np.mean(cs_list)), 3),
        "mean_rel_12_s": round(float(np.mean(r12_list)), 2),
        "mean_rel_23_s": round(float(np.mean(r23_list)), 2),
        "mean_gap_s": round(float(np.mean(gaps)), 3),
        "mean_sl_max_green_s": round(float(np.mean(sl_caps)), 2),
        "mean_r_max_green_s": round(float(np.mean(r_caps)), 2),
        "pct_swapped_pair_order": round(100.0 * float(np.mean(swaps)), 2),
    }
    if d12_list:
        out["mean_d_rel_12_s"] = round(float(np.mean(d12_list)), 2)
        out["mean_d_rel_23_s"] = round(float(np.mean(d23_list)), 2)
        out["mean_base_cycle_s"] = round(float(np.mean(base_c_list)), 2)
        out["mean_base_speed_mps"] = round(float(np.mean(base_spd_list)), 3)
    return out


def _eval_episode_worker(task: tuple) -> dict[str, Any]:
    if len(task) == 13:
        (
            tag,
            train_seed,
            ckpt_label,
            ckpt_step,
            ckpt_path,
            scenario,
            seed,
            route_path_str,
            config_path_str,
            collect_details,
            bottleneck_cfg,
            extra_tag,
            exp_name,
        ) = task
    else:
        (
            tag,
            train_seed,
            ckpt_label,
            ckpt_step,
            ckpt_path,
            scenario,
            seed,
            route_path_str,
            config_path_str,
            collect_details,
            bottleneck_cfg,
            extra_tag,
        ) = task
        exp_name = "stage_d"
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    cfg_path = Path(config_path_str)
    cfg = load_config(cfg_path)
    base_cfg = load_config()
    sd_cfg = base_cfg["training"][exp_name]
    spec = load_dual_ring_spec(cfg)
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))
    total_s = int(sd_cfg.get("val_total_seconds", 3900))
    warmup_s = int(sd_cfg.get("val_warmup_seconds", 300))
    min_g = int(cfg["signal_timings"]["min_green"])
    max_g = int(cfg["signal_timings"]["max_green"])

    model = _get_cached_model(ckpt_path)
    rec = DualRingRunRecorder(
        cfg=cfg,
        controller_name=exp_name,
        scenario=scenario,
        seed=seed,
        warmup_s=warmup_s,
        total_s=total_s,
        min_green_s=min_g,
        max_green_s=max_g,
        decision_step_s=1,
        phase_map=phase_map,
        bottleneck_cfg=bottleneck_cfg,
        collect_junction_stats=bool(collect_details),
    )

    fd, tf_name = tempfile.mkstemp(suffix=".xml")
    os.close(fd)
    try:
        ep_info = run_stage_d_episode(
            route_file=route_path_str,
            seed=seed,
            total_seconds=total_s,
            model=model,
            step_callback=rec.on_step,
            tripinfo_file=tf_name,
            config_path=cfg_path,
            on_start=rec.attach,
            deterministic=True,
            exp_name=exp_name,
        )
        cyc_logs = ep_info.pop("cycle_logs", [])
        row, j_rows, m_rows, p_rows = rec.finalize(
            tripinfo_path=Path(tf_name),
            route_file=Path(route_path_str),
            foes=foes,
            phase_map=phase_map,
            timings=cfg["signal_timings"],
            ep_info=ep_info,
            collect_details=bool(collect_details),
            countdown_enabled=False,
            extra_fields={
                "train_seed": int(train_seed),
                "ckpt_label": ckpt_label,
                "ckpt_step": int(ckpt_step),
                "tuned_max_outs": int(ep_info.get("tuned_max_outs", 0)),
                "coord_force_offs": int(ep_info.get("coord_force_offs", 0)),
                "coord_cross_defers": int(ep_info.get("coord_cross_defers", 0)),
                **_summarize_stage_d_cycles(cyc_logs, spec),
            },
        )
        if extra_tag:
            row.update(extra_tag)
        if collect_details:
            for r in m_rows:
                r["train_seed"] = int(train_seed)
            for r in j_rows:
                r["train_seed"] = int(train_seed)
            for r in p_rows:
                r["train_seed"] = int(train_seed)
            row["_movement_rows"] = m_rows
            row["_junction_rows"] = j_rows
            row["_pair_rows"] = p_rows
        return row
    finally:
        if os.path.exists(tf_name):
            os.remove(tf_name)


def _discover_checkpoints(seed_dir: Path, long_steps: int) -> list[tuple[str, int, Path]]:
    ckpts: list[tuple[str, int, Path]] = []
    ckpt_dir = seed_dir / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("stage_d_*_steps.zip")):
            m = re.search(r"stage_d_(\d+)_steps", p.stem)
            step = int(m.group(1)) if m else 0
            ckpts.append((p.stem, step, p))
    final_p = seed_dir / "stage_d_final.zip"
    if final_p.exists():
        # Include final if it isn't already identical step to the last checkpoint.
        steps_present = {s for _, s, _ in ckpts}
        if long_steps not in steps_present:
            ckpts.append(("stage_d_final", long_steps, final_p))
    ckpts.sort(key=lambda item: (item[1], item[0]))
    return ckpts


def _run_tasks(tasks: list[tuple], workers: int, desc: str) -> list[dict]:
    rows: list[dict] = []
    if workers <= 1 or len(tasks) <= 1:
        for idx, t in enumerate(tasks, 1):
            r = _eval_episode_worker(t)
            rows.append(r)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"  [{desc}] {idx}/{len(tasks)} done", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_eval_episode_worker, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if idx % 15 == 0 or idx == len(tasks):
                    print(f"  [{desc}] {idx}/{len(tasks)} done", flush=True)
    return rows


def select_checkpoints(cfg: dict, out_root: Path, workers: int, exp_name: str = "stage_d") -> pd.DataFrame:
    """Evaluate all checkpoints on nominal validation seeds and apply strict qualification rule."""
    sd_cfg = cfg["training"][exp_name]
    train_seeds = [int(s) for s in sd_cfg.get("train_seeds", [1000, 2000, 3000])]
    val_seeds = [int(s) for s in sd_cfg.get("val_seeds", [501, 602, 703, 804, 905])]
    scenarios = list(sd_cfg.get("scenarios", ["morning", "evening", "offpeak"]))
    val_dir = ROOT / sd_cfg.get("val_demand_dir", "demand/val")
    long_steps = int(sd_cfg.get("long_train_timesteps", 38400))
    cfg_str = str(ROOT / "config" / "settings.toml")

    sel_rows: list[dict] = []
    for t_seed in train_seeds:
        seed_dir = out_root / f"seed_{t_seed}"
        ckpts = _discover_checkpoints(seed_dir, long_steps)
        if not ckpts:
            print(f"[Select] seed {t_seed}: no checkpoints found in {seed_dir}", flush=True)
            continue

        tasks = []
        for lbl, step, path in ckpts:
            for sc in scenarios:
                for v_seed in val_seeds:
                    r_file = str(val_dir / f"{sc}_seed{v_seed}.rou.xml")
                    tasks.append(
                        (
                            f"sel_s{t_seed}",
                            t_seed,
                            lbl,
                            step,
                            str(path),
                            sc,
                            v_seed,
                            r_file,
                            cfg_str,
                            False,
                            None,
                            None,
                            exp_name,
                        )
                    )
        print(
            f"[Select] Seed {t_seed}: evaluating {len(ckpts)} checkpoints ({len(tasks)} val episodes)...",
            flush=True,
        )
        ep_rows = _run_tasks(tasks, workers, f"select s={t_seed}")
        ep_df = pd.DataFrame(ep_rows).sort_values(["ckpt_step", "scenario", "seed"]).reset_index(drop=True)
        ep_df.to_csv(seed_dir / "checkpoint_val_episodes.csv", index=False)

        ckpt_agg: list[dict] = []
        for (lbl, step), grp in ep_df.groupby(["ckpt_label", "ckpt_step"], sort=False):
            sc_means = grp.groupby("scenario")["avg_waiting_time_s"].mean().to_dict()
            tels = int(grp["teleports"].sum())
            cols = int(grp["collapsed"].sum())
            viols = int(grp["safety_violations"].sum())
            qual = (tels == 0) and (cols == 0) and (viols == 0)
            ckpt_agg.append(
                {
                    "train_seed": t_seed,
                    "ckpt_label": lbl,
                    "ckpt_step": int(step),
                    "ckpt_path": str(seed_dir / "checkpoints" / f"{lbl}.zip")
                    if lbl != "stage_d_final"
                    else str(seed_dir / "stage_d_final.zip"),
                    "episodes": len(grp),
                    "mean_wait_all_s": round(float(grp["avg_waiting_time_s"].mean()), 3),
                    "morning_wait_s": round(float(sc_means.get("morning", float("nan"))), 2),
                    "evening_wait_s": round(float(sc_means.get("evening", float("nan"))), 2),
                    "offpeak_wait_s": round(float(sc_means.get("offpeak", float("nan"))), 2),
                    "max_wait_s": round(float(grp["max_waiting_time_s"].max()), 1),
                    "val_teleports": tels,
                    "val_collapsed": cols,
                    "val_safety_violations": viols,
                    "qualified": bool(qual),
                }
            )
        ckpt_df = pd.DataFrame(ckpt_agg).sort_values(["ckpt_step", "ckpt_label"]).reset_index(drop=True)
        ckpt_df["selected"] = False
        qual_df = ckpt_df[ckpt_df["qualified"]]
        if not qual_df.empty:
            best_idx = int(qual_df["mean_wait_all_s"].idxmin())
            ckpt_df.loc[best_idx, "selected"] = True
            best_row = ckpt_df.loc[best_idx]
            best_src = Path(str(best_row["ckpt_path"]))
            best_dst = seed_dir / f"best_{exp_name}_ppo.zip"
            shutil.copy2(best_src, best_dst)
            print(
                f"  -> Seed {t_seed} SELECTED: {best_row['ckpt_label']} "
                f"(mean={best_row['mean_wait_all_s']:.2f}s | "
                f"M={best_row['morning_wait_s']:.2f}s E={best_row['evening_wait_s']:.2f}s O={best_row['offpeak_wait_s']:.2f}s | "
                f"0 tel, 0 col, 0 viol)",
                flush=True,
            )
        else:
            print(f"  -> Seed {t_seed}: NO QUALIFIED CHECKPOINT (all failed 0-tel/0-col/0-viol).", flush=True)
        ckpt_df.to_csv(seed_dir / "checkpoint_selection.csv", index=False)
        sel_rows.extend(ckpt_df.to_dict(orient="records"))

    all_sel = pd.DataFrame(sel_rows)
    all_sel.to_csv(out_root / f"{exp_name}_seed_selection.csv", index=False)
    return all_sel


def _load_nominal_refs(include_ca_and_v1: bool = False) -> pd.DataFrame:
    cd_df = pd.read_csv(ROOT / "results" / "startup_delay_val" / "countdown_runs.csv")
    sc_df = pd.read_csv(ROOT / "results" / "scats_val" / "scats_runs.csv")
    parts = [
        cd_df[(cd_df["controller"] == "actuated_dual_ring") & (~cd_df["countdown_active"])].assign(
            ref_label="actuated_dual_ring"
        ),
        cd_df[(cd_df["controller"] == "coordinated_fixed_time") & (cd_df["countdown_active"])].assign(
            ref_label="coordinated_fixed_time_cd"
        ),
        sc_df[(sc_df["controller"] == "scats") & (sc_df["countdown_active"])].assign(
            ref_label="scats_cd"
        ),
        cd_df[(cd_df["controller"] == "max_pressure") & (~cd_df["countdown_active"])].assign(
            ref_label="max_pressure"
        ),
    ]
    if include_ca_and_v1:
        ca_p = ROOT / "results" / "coordinated_actuated_val" / "coordinated_actuated_runs.csv"
        if ca_p.exists():
            parts.append(pd.read_csv(ca_p).assign(ref_label="coordinated_actuated"))
        v1_p = ROOT / "results" / "stage_d" / "stage_d_val_runs.csv"
        if v1_p.exists():
            v1_df = pd.read_csv(v1_p)
            v1_agg = (
                v1_df.groupby(["scenario", "seed"], as_index=False)
                .agg(
                    avg_waiting_time_s=("avg_waiting_time_s", "mean"),
                    max_waiting_time_s=("max_waiting_time_s", "mean"),
                    residual_queue_after_green_mean=("residual_queue_after_green_mean", "mean"),
                    collapsed=("collapsed", "sum"),
                    teleports=("teleports", "sum"),
                )
                .assign(ref_label="stage_d")
            )
            parts.append(v1_agg)
    return pd.concat(parts, ignore_index=True)


def _pair_against_refs(
    stage_d_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    ref_labels: list[str],
    group_col: str,
    ref_group_col: str,
    ref_label_col: str = "ref_label",
) -> pd.DataFrame:
    rows: list[dict] = []
    groups = sorted(stage_d_df[group_col].astype(str).unique())
    train_seeds = sorted(int(s) for s in stage_d_df["train_seed"].unique())
    for grp_val in groups:
        sub_d_grp = stage_d_df[stage_d_df[group_col].astype(str) == grp_val]
        for ref_lbl in ref_labels:
            sub_r = ref_df[
                (ref_df[ref_group_col].astype(str) == grp_val)
                & (ref_df[ref_label_col].astype(str) == ref_lbl)
            ]
            if sub_r.empty:
                continue
            ref_by_seed = sub_r.set_index("seed")
            all_w_diffs, all_mw_diffs, all_r_diffs = [], [], []
            wins, losses, ties = 0, 0, 0
            per_run_deltas = []
            for ts in train_seeds:
                sub_ts = sub_d_grp[sub_d_grp["train_seed"] == ts].set_index("seed")
                run_w = []
                for v_seed in sorted(sub_ts.index):
                    if v_seed not in ref_by_seed.index:
                        continue
                    rd = sub_ts.loc[v_seed]
                    rr = ref_by_seed.loc[v_seed]
                    dw = float(rd["avg_waiting_time_s"]) - float(rr["avg_waiting_time_s"])
                    dmw = float(rd["max_waiting_time_s"]) - float(rr["max_waiting_time_s"])
                    dr = float(rd["residual_queue_after_green_mean"]) - float(
                        rr["residual_queue_after_green_mean"]
                    )
                    all_w_diffs.append(dw)
                    all_mw_diffs.append(dmw)
                    all_r_diffs.append(dr)
                    run_w.append(dw)
                    if dw < -1e-6:
                        wins += 1
                    elif dw > 1e-6:
                        losses += 1
                    else:
                        ties += 1
                if run_w:
                    per_run_deltas.append(float(np.mean(run_w)))
            if not all_w_diffs:
                continue
            rows.append(
                {
                    group_col: grp_val,
                    "ref_controller": ref_lbl,
                    "qualified_runs": len(train_seeds),
                    "paired_trials": len(all_w_diffs),
                    "stage_d_wait_mean_s": round(float(sub_d_grp["avg_waiting_time_s"].mean()), 2),
                    "stage_d_wait_std_s": round(float(sub_d_grp["avg_waiting_time_s"].std(ddof=1)) if len(sub_d_grp) > 1 else 0.0, 2),
                    "ref_wait_mean_s": round(float(sub_r["avg_waiting_time_s"].mean()), 2),
                    "wait_diff_d_minus_ref_s": round(float(np.mean(all_w_diffs)), 2),
                    "run_mean_diff_std_s": round(float(np.std(per_run_deltas, ddof=1)) if len(per_run_deltas) > 1 else 0.0, 2),
                    "max_wait_diff_s": round(float(np.mean(all_mw_diffs)), 2),
                    "resq_diff": round(float(np.mean(all_r_diffs)), 3),
                    "stage_d_wins": wins,
                    "ref_wins": losses,
                    "ties": ties,
                    "stage_d_collapsed": int(sub_d_grp["collapsed"].sum()),
                    "stage_d_teleports": int(sub_d_grp["teleports"].sum()),
                    "ref_collapsed": int(sub_r["collapsed"].sum()),
                    "ref_teleports": int(sub_r["teleports"].sum()),
                }
            )
    return pd.DataFrame(rows)


def _plot_bars(
    summary_df: pd.DataFrame,
    group_col: str,
    order: list[str],
    title: str,
    out_path: Path,
    exp_name: str = "stage_d",
) -> None:
    present_g = [g for g in order if g in set(summary_df[group_col].astype(str))]
    ctrls = [
        (exp_name, "Stage D v2 (No CD)" if exp_name == "stage_d_v2" else "Stage D (No CD)", "#2b5c8f"),
        ("actuated_dual_ring", "Actuated DR (No CD)", "#1b9e77"),
    ]
    if "coordinated_actuated" in set(summary_df["controller_label"].astype(str)):
        ctrls.append(("coordinated_actuated", "Coord-Actuated", "#e6ab02"))
    if exp_name == "stage_d_v2" and "stage_d" in set(summary_df["controller_label"].astype(str)):
        ctrls.append(("stage_d", "Stage D v1 (No CD)", "#66a61e"))
    ctrls.extend(
        [
            ("coordinated_fixed_time_cd", "Coord FT (CD)", "#7570b3"),
            ("scats_cd", "SCATS (CD)", "#d95f02"),
        ]
    )
    fig, axes = plt.subplots(1, len(present_g), figsize=(4.0 * len(present_g), 4.6), squeeze=False)
    for idx, g_val in enumerate(present_g):
        ax = axes[0, idx]
        sub = summary_df[summary_df[group_col].astype(str) == g_val].set_index("controller_label")
        xs = np.arange(len(ctrls))
        vals = [float(sub.loc[k, "avg_waiting_time_s"]) if k in sub.index else 0.0 for k, _, _ in ctrls]
        cols_cnt = [int(sub.loc[k, "collapsed"]) if k in sub.index else 0 for k, _, _ in ctrls]
        bars = ax.bar(xs, vals, color=[c for _, _, c in ctrls], edgecolor="black", linewidth=0.6)
        top = max(vals + [10.0])
        for bar, v, c_cnt in zip(bars, vals, cols_cnt):
            if c_cnt > 0:
                bar.set_hatch("//")
            lbl = f"{v:.1f}" + ("*" if c_cnt > 0 else "")
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02 * top, lbl, ha="center", va="bottom", fontsize=8.0)
        ax.set_ylim(0, 1.18 * top)
        ax.set_xticks(xs)
        ax.set_xticklabels([n for _, n, _ in ctrls], rotation=22, fontsize=7.6)
        if idx == 0:
            ax.set_ylabel("Avg Waiting Time (s)")
        ax.set_title(g_val.replace("_", " ").title())
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle(title, fontsize=11.0, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_selected_models(
    cfg: dict, sel_df: pd.DataFrame, out_root: Path, workers: int, exp_name: str = "stage_d"
) -> None:
    """Run selected Stage D checkpoints across nominal validation, stress suite, and slip-right layout."""
    qual_sel = sel_df[sel_df["selected"]].copy()
    if qual_sel.empty:
        print(f"[Eval] No qualified {exp_name} checkpoints to evaluate.", flush=True)
        return

    sd_cfg = cfg["training"][exp_name]
    val_seeds = [int(s) for s in sd_cfg.get("val_seeds", [501, 602, 703, 804, 905])]
    scenarios = list(sd_cfg.get("scenarios", ["morning", "evening", "offpeak"]))
    val_dir = ROOT / sd_cfg.get("val_demand_dir", "demand/val")
    cfg_str = str(ROOT / "config" / "settings.toml")

    # 1. Nominal detailed evaluation
    nom_tasks = []
    for _, row in qual_sel.iterrows():
        t_seed = int(row["train_seed"])
        best_path = str(out_root / f"seed_{t_seed}" / f"best_{exp_name}_ppo.zip")
        if not Path(best_path).exists():
            best_path = str(row["ckpt_path"])
        for sc in scenarios:
            for v_seed in val_seeds:
                nom_tasks.append(
                    (
                        "nominal",
                        t_seed,
                        str(row["ckpt_label"]),
                        int(row["ckpt_step"]),
                        best_path,
                        sc,
                        v_seed,
                        str(val_dir / f"{sc}_seed{v_seed}.rou.xml"),
                        cfg_str,
                        True,
                        None,
                        None,
                        exp_name,
                    )
                )
    print(f"[Eval Nominal {exp_name}] Running {len(nom_tasks)} detailed validation runs...", flush=True)
    nom_raw = _run_tasks(nom_tasks, workers, f"nominal_{exp_name}")
    mov_rows, junc_rows, pair_rows = [], [], []
    for r in nom_raw:
        mov_rows.extend(r.pop("_movement_rows", []))
        junc_rows.extend(r.pop("_junction_rows", []))
        pair_rows.extend(r.pop("_pair_rows", []))
    nom_df = pd.DataFrame(nom_raw).sort_values(["scenario", "train_seed", "seed"]).reset_index(drop=True)
    nom_df.to_csv(out_root / f"{exp_name}_val_runs.csv", index=False)
    if mov_rows:
        pd.DataFrame(mov_rows).to_csv(out_root / f"{exp_name}_val_movements.csv", index=False)
    if junc_rows:
        pd.DataFrame(junc_rows).to_csv(out_root / f"{exp_name}_val_junctions.csv", index=False)
    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(out_root / f"{exp_name}_val_pair_usage.csv", index=False)

    per_run_sum = build_summary(nom_df, extra_group_cols=["train_seed"])
    per_run_sum.to_csv(out_root / f"{exp_name}_val_per_run_summary.csv", index=False)
    across_rows = []
    for sc in scenarios:
        sub_r = per_run_sum[per_run_sum["scenario"] == sc]
        sub_ep = nom_df[nom_df["scenario"] == sc]
        across_rows.append(
            {
                "scenario": sc,
                "qualified_runs": len(sub_r),
                "avg_wait_mean_of_runs_s": round(float(sub_r["avg_waiting_time_s_mean"].mean()), 2),
                "avg_wait_std_across_runs_s": round(float(sub_r["avg_waiting_time_s_mean"].std(ddof=1)) if len(sub_r) > 1 else 0.0, 2),
                "avg_travel_mean_s": round(float(sub_ep["avg_travel_time_s"].mean()), 2),
                "max_wait_mean_s": round(float(sub_ep["max_waiting_time_s"].mean()), 1),
                "max_wait_worst_s": round(float(sub_ep["max_waiting_time_s"].max()), 1),
                "throughput_pct": round(float(sub_ep["throughput_pct_demand"].mean()), 2),
                "resq_mean": round(float(sub_ep["residual_queue_after_green_mean"].mean()), 3),
                "resq_max": int(sub_ep["residual_queue_after_green_max"].max()),
                "avg_green_s": round(float(sub_ep["avg_green_length_s"].mean()), 2),
                "mean_cycle_s": round(float(sub_ep["mean_cycle_s"].mean()), 2),
                "mean_coord_strength": round(float(sub_ep["mean_coord_strength"].mean()), 3),
                "mean_rel_12_s": round(float(sub_ep["mean_rel_12_s"].mean()), 2),
                "mean_rel_23_s": round(float(sub_ep["mean_rel_23_s"].mean()), 2),
                "mean_gap_s": round(float(sub_ep["mean_gap_s"].mean()), 3),
                "mean_sl_cap_s": round(float(sub_ep["mean_sl_max_green_s"].mean()), 2),
                "mean_r_cap_s": round(float(sub_ep["mean_r_max_green_s"].mean()), 2),
                "pct_swapped_order": round(float(sub_ep["pct_swapped_pair_order"].mean()), 2),
                "coord_force_offs_mean": round(float(sub_ep["coord_force_offs"].mean()), 1),
                "coord_cross_defers_mean": round(float(sub_ep["coord_cross_defers"].mean()), 1),
                "total_collapsed": int(sub_ep["collapsed"].sum()),
                "total_teleports": int(sub_ep["teleports"].sum()),
                "total_violations": int(sub_ep["safety_violations"].sum()),
                **(
                    {
                        "mean_base_cycle_s": round(float(sub_ep["mean_base_cycle_s"].mean()), 2),
                        "mean_base_speed_mps": round(float(sub_ep["mean_base_speed_mps"].mean()), 3),
                        "mean_d_rel_12_s": round(float(sub_ep["mean_d_rel_12_s"].mean()), 2),
                        "mean_d_rel_23_s": round(float(sub_ep["mean_d_rel_23_s"].mean()), 2),
                    }
                    if "mean_d_rel_12_s" in sub_ep.columns
                    else {}
                ),
            }
        )
    pd.DataFrame(across_rows).to_csv(out_root / f"{exp_name}_val_across_runs_summary.csv", index=False)

    include_ca_v1 = exp_name == "stage_d_v2"
    nom_refs = _load_nominal_refs(include_ca_and_v1=include_ca_v1)
    ref_list = ["actuated_dual_ring", "coordinated_fixed_time_cd", "scats_cd", "max_pressure"]
    if include_ca_v1:
        ref_list = ["actuated_dual_ring", "coordinated_actuated", "stage_d", "coordinated_fixed_time_cd", "scats_cd", "max_pressure"]
    nom_paired = _pair_against_refs(
        nom_df,
        nom_refs,
        ref_list,
        "scenario",
        "scenario",
    )
    nom_paired.to_csv(out_root / f"{exp_name}_nominal_paired_vs_refs.csv", index=False)

    # Combined nominal chart
    nom_chart_df = pd.concat(
        [
            nom_df.assign(controller_label=exp_name),
            nom_refs.assign(controller_label=nom_refs["ref_label"]),
        ],
        ignore_index=True,
    )
    nom_chart_sum = (
        nom_chart_df.groupby(["scenario", "controller_label"], as_index=False)
        .agg(avg_waiting_time_s=("avg_waiting_time_s", "mean"), collapsed=("collapsed", "sum"))
    )
    _plot_bars(
        nom_chart_sum,
        "scenario",
        scenarios,
        f"Nominal Validation (Seeds 501-905): {exp_name} vs Official Champion & Baselines",
        out_root / f"{exp_name}_nominal_comparison.png",
        exp_name=exp_name,
    )

    # 2. Corridor Stress Suite Evaluation
    ss_cfg = cfg["stress_suite"]
    ss_out = ROOT / ss_cfg["results_dir"]
    case_dirs = prepare_stress_routes(cfg, ss_out)
    lane_bn = {
        "blocked_lane": str(ss_cfg["blocked_lane"]),
        "block_start_s": int(ss_cfg["block_start_s"]),
        "block_end_s": int(ss_cfg["block_end_s"]),
    }
    base_sc = str(ss_cfg["base_scenario"])
    ss_seeds = [int(s) for s in ss_cfg["seeds"]]
    stress_tasks = []
    for _, row in qual_sel.iterrows():
        t_seed = int(row["train_seed"])
        best_path = str(out_root / f"seed_{t_seed}" / f"best_{exp_name}_ppo.zip")
        if not Path(best_path).exists():
            best_path = str(row["ckpt_path"])
        for c_name in STRESS_ORDER:
            bn = lane_bn if c_name == "lane_blocked_15min" else None
            for v_seed in ss_seeds:
                stress_tasks.append(
                    (
                        f"stress_{c_name}",
                        t_seed,
                        str(row["ckpt_label"]),
                        int(row["ckpt_step"]),
                        best_path,
                        base_sc,
                        v_seed,
                        str(case_dirs[c_name] / f"{base_sc}_seed{v_seed}.rou.xml"),
                        cfg_str,
                        False,
                        bn,
                        {"stress_case": c_name},
                        exp_name,
                    )
                )
    print(f"[Eval Stress {exp_name}] Running {len(stress_tasks)} stress episodes...", flush=True)
    stress_df = (
        pd.DataFrame(_run_tasks(stress_tasks, workers, f"stress_{exp_name}"))
        .sort_values(["stress_case", "train_seed", "seed"])
        .reset_index(drop=True)
    )
    stress_df.to_csv(out_root / f"{exp_name}_stress_runs.csv", index=False)
    stress_sum = build_summary(stress_df, extra_group_cols=["stress_case"])
    stress_sum.to_csv(out_root / f"{exp_name}_stress_summary.csv", index=False)
    stress_refs = pd.read_csv(ss_out / "stress_runs.csv")
    stress_ref_list = ["actuated_dual_ring", "coordinated_fixed_time_cd", "scats_cd", "max_pressure"]
    if include_ca_v1:
        v1_s_p = ROOT / "results" / "stage_d" / "stage_d_stress_runs.csv"
        if v1_s_p.exists():
            v1_s_df = pd.read_csv(v1_s_p)
            v1_s_agg = (
                v1_s_df.groupby(["stress_case", "seed"], as_index=False)
                .agg(
                    avg_waiting_time_s=("avg_waiting_time_s", "mean"),
                    max_waiting_time_s=("max_waiting_time_s", "mean"),
                    residual_queue_after_green_mean=("residual_queue_after_green_mean", "mean"),
                    collapsed=("collapsed", "sum"),
                    teleports=("teleports", "sum"),
                )
                .assign(controller_label="stage_d")
            )
            stress_refs = pd.concat([stress_refs, v1_s_agg], ignore_index=True)
        stress_ref_list = ["actuated_dual_ring", "coordinated_actuated", "stage_d", "coordinated_fixed_time_cd", "scats_cd", "max_pressure"]
    stress_paired = _pair_against_refs(
        stress_df,
        stress_refs,
        stress_ref_list,
        "stress_case",
        "stress_case",
        ref_label_col="controller_label",
    )
    stress_paired.to_csv(out_root / f"{exp_name}_stress_paired_vs_refs.csv", index=False)
    stress_chart_df = pd.concat(
        [
            stress_df.assign(controller_label=exp_name),
            stress_refs[stress_refs["controller_label"].isin([c for c in stress_ref_list if c != "max_pressure"])],
        ],
        ignore_index=True,
    )
    stress_chart_sum = (
        stress_chart_df.groupby(["stress_case", "controller_label"], as_index=False)
        .agg(avg_waiting_time_s=("avg_waiting_time_s", "mean"), collapsed=("collapsed", "sum"))
    )
    _plot_bars(
        stress_chart_sum,
        "stress_case",
        list(STRESS_ORDER),
        f"Corridor Stress Suite ({exp_name}, Morning Seeds 501-905 | Hatched/* = Collapsed Runs)",
        out_root / f"{exp_name}_stress_comparison.png",
        exp_name=exp_name,
    )

    # 3. Slip-Right Layout Transfer Evaluation (reported separately per AGENTS.md)
    layout_cfg_path = ROOT / cfg["layout_slip_right"]["config_file"]
    if layout_cfg_path.exists():
        l_cfg = load_config(layout_cfg_path)
        l_out = ROOT / l_cfg["layout_slip_right"]["results_dir"]
        l_routes = prepare_layout_routes(cfg, l_cfg, l_out)
        l_seeds = [int(s) for s in l_cfg["layout_slip_right"]["seeds"]]
        l_scs = list(LAYOUT_SCENARIO_ORDER)
        l_tasks = []
        for _, row in qual_sel.iterrows():
            t_seed = int(row["train_seed"])
            best_path = str(out_root / f"seed_{t_seed}" / f"best_{exp_name}_ppo.zip")
            if not Path(best_path).exists():
                best_path = str(row["ckpt_path"])
            for l_sc in l_scs:
                base_l_sc = "morning" if l_sc == "right_25pct" else l_sc
                for v_seed in l_seeds:
                    l_tasks.append(
                        (
                            f"layout_{l_sc}",
                            t_seed,
                            str(row["ckpt_label"]),
                            int(row["ckpt_step"]),
                            best_path,
                            base_l_sc,
                            v_seed,
                            str(l_routes / f"{l_sc}_seed{v_seed}.rou.xml"),
                            str(layout_cfg_path),
                            False,
                            None,
                            {"layout_scenario": l_sc},
                            exp_name,
                        )
                    )
        print(f"[Eval Layout {exp_name}] Running {len(l_tasks)} slip-right layout episodes...", flush=True)
        l_df = (
            pd.DataFrame(_run_tasks(l_tasks, workers, f"layout_{exp_name}"))
            .sort_values(["layout_scenario", "train_seed", "seed"])
            .reset_index(drop=True)
        )
        l_df.to_csv(out_root / f"{exp_name}_layout_runs.csv", index=False)
        l_sum = build_summary(l_df, extra_group_cols=["layout_scenario"])
        l_sum.to_csv(out_root / f"{exp_name}_layout_summary.csv", index=False)
        l_refs = pd.read_csv(l_out / "layout_runs.csv")
        l_ref_list = ["actuated_dual_ring", "coordinated_fixed_time_cd", "scats_cd", "max_pressure"]
        if include_ca_v1:
            v1_l_p = ROOT / "results" / "stage_d" / "stage_d_layout_runs.csv"
            if v1_l_p.exists():
                v1_l_df = pd.read_csv(v1_l_p)
                v1_l_agg = (
                    v1_l_df.groupby(["layout_scenario", "seed"], as_index=False)
                    .agg(
                        avg_waiting_time_s=("avg_waiting_time_s", "mean"),
                        max_waiting_time_s=("max_waiting_time_s", "mean"),
                        residual_queue_after_green_mean=("residual_queue_after_green_mean", "mean"),
                        collapsed=("collapsed", "sum"),
                        teleports=("teleports", "sum"),
                    )
                    .assign(controller_label="stage_d")
                )
                l_refs = pd.concat([l_refs, v1_l_agg], ignore_index=True)
            l_ref_list = ["actuated_dual_ring", "stage_d", "coordinated_fixed_time_cd", "scats_cd", "max_pressure"]
        l_paired = _pair_against_refs(
            l_df,
            l_refs,
            l_ref_list,
            "layout_scenario",
            "layout_scenario",
            ref_label_col="controller_label",
        )
        l_paired.to_csv(out_root / f"{exp_name}_layout_paired_vs_refs.csv", index=False)
        l_chart_df = pd.concat(
            [
                l_df.assign(controller_label=exp_name),
                l_refs[l_refs["controller_label"].isin(["actuated_dual_ring", "stage_d", "coordinated_fixed_time_cd", "scats_cd"])],
            ],
            ignore_index=True,
        )
        l_chart_sum = (
            l_chart_df.groupby(["layout_scenario", "controller_label"], as_index=False)
            .agg(avg_waiting_time_s=("avg_waiting_time_s", "mean"), collapsed=("collapsed", "sum"))
        )
        _plot_bars(
            l_chart_sum,
            "layout_scenario",
            list(LAYOUT_SCENARIO_ORDER),
            f"Free-Left Slip + 150m Right Bay Layout ({exp_name}, Separate Zero-Shot Evaluation)",
            out_root / f"{exp_name}_layout_comparison.png",
            exp_name=exp_name,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage D checkpoints cleanly on validation seeds.")
    parser.add_argument("--exp", type=str, default="stage_d", choices=("stage_d", "stage_d_v2"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--skip-selection", action="store_true", help="Reuse seed_selection CSV.")
    parser.add_argument("--quick-model", nargs="+", default=None, help="Quickly benchmark specific .zip models on val seeds.")
    args = parser.parse_args()

    cfg = load_config()
    exp_name = str(args.exp)
    if args.quick_model:
        sd_cfg = cfg["training"][exp_name]
        val_seeds = [int(s) for s in sd_cfg.get("val_seeds", [501, 602, 703, 804, 905])]
        scenarios = list(sd_cfg.get("scenarios", ["morning", "evening", "offpeak"]))
        val_dir = ROOT / sd_cfg.get("val_demand_dir", "demand/val")
        cfg_str = str(ROOT / "config" / "settings.toml")
        for m_str in args.quick_model:
            tasks = [
                ("quick", 0, Path(m_str).stem, 0, m_str, sc, vs, str(val_dir / f"{sc}_seed{vs}.rou.xml"), cfg_str, False, None, None, exp_name)
                for sc in scenarios
                for vs in val_seeds
            ]
            df = pd.DataFrame(_run_tasks(tasks, int(args.workers), Path(m_str).stem))
            print(f"\n=== {m_str} (Champion: M=37.30 E=37.05 O=16.16) ===", flush=True)
            print(
                df.groupby("scenario")[
                    ["avg_waiting_time_s", "max_waiting_time_s", "mean_cycle_s", "mean_coord_strength", "mean_rel_12_s", "mean_rel_23_s", "mean_gap_s", "collapsed", "teleports", "safety_violations"]
                ].agg(
                    {
                        "avg_waiting_time_s": "mean",
                        "max_waiting_time_s": "mean",
                        "mean_cycle_s": "mean",
                        "mean_coord_strength": "mean",
                        "mean_rel_12_s": "mean",
                        "mean_rel_23_s": "mean",
                        "mean_gap_s": "mean",
                        "collapsed": "sum",
                        "teleports": "sum",
                        "safety_violations": "sum",
                    }
                ).round(2).to_string(),
                flush=True,
            )
        return

    out_root = ROOT / cfg["training"][exp_name].get("results_dir", f"results/{exp_name}")
    sel_csv = out_root / f"{exp_name}_seed_selection.csv"
    if args.skip_selection and sel_csv.exists():
        sel_df = pd.read_csv(sel_csv)
    else:
        sel_df = select_checkpoints(cfg, out_root, workers=int(args.workers), exp_name=exp_name)
    evaluate_selected_models(cfg, sel_df, out_root, workers=int(args.workers), exp_name=exp_name)


if __name__ == "__main__":
    main()
