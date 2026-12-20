"""Goal 1 final-final evaluation: 15 fresh seeds, Option A default, stress, noise, correlated failure, and XML verification."""

from __future__ import annotations

import argparse
import copy
import os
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.eval_stage_d import _get_cached_model, _summarize_stage_d_cycles
from agents.run_final_eval import build_paired_vs_actuated
from agents.verify_tripinfo import verify_holdout_csv
from baselines.run_baselines import DualRingRunRecorder, build_summary, evaluate_run, load_phase_state_map
from baselines.run_stress_suite import STRESS_ORDER, build_surge_route_file
from demand.generate_demand import generate_scenario_file
from envs.safe_env import load_config, load_dual_ring_spec, load_network_foes
from envs.sensor_noise import sensor_config_from_cfg
from envs.stage_d_env import run_stage_d_episode


FINAL_FINAL_SEEDS: tuple[int, ...] = (
    410113,
    415217,
    420319,
    425429,
    430531,
    435641,
    440759,
    445867,
    450977,
    456083,
    461191,
    466301,
    471419,
    476527,
    481639,
)

DEMAND_DIR = ROOT / "demand" / "final_final_test"
OUT_DIR = ROOT / "results" / "final_goal1"
TRIPINFO_ROOT = OUT_DIR / "tripinfo"
STRESS_ROUTES_ROOT = OUT_DIR / "stress_routes"


def _write_toml_override(cfg: dict, out_path: Path, accounting_upstream_independent: bool) -> Path:
    """Write a temporary settings.toml with only accounting_upstream_independent toggled."""
    src_text = (ROOT / "config" / "settings.toml").read_text(encoding="utf-8")
    target = "accounting_upstream_independent = true"
    if target not in src_text:
        raise RuntimeError(f"Expected '{target}' in config/settings.toml")
    val_str = "true" if accounting_upstream_independent else "false"
    updated = src_text.replace(target, f"accounting_upstream_independent = {val_str}", 1)
    out_path.write_text(updated, encoding="utf-8")
    return out_path


class TeleportLocationRecorder(DualRingRunRecorder):
    """DualRingRunRecorder that also captures the exact junction/edge/lane/movement of every teleport."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.last_loc_by_veh: dict[str, tuple[str, str, str]] = {}
        self.teleport_events: list[dict[str, Any]] = []
        self._lane_to_jm: dict[str, tuple[str, str]] = {}
        for j_id in self.j_ids:
            for m_idx, m_name in enumerate(self.spec.movement_names):
                for lane in self.in_lanes_by_j_mov[j_id][m_idx]:
                    self._lane_to_jm[lane] = (j_id, m_name)

    def on_step(self, sim_step: float, states: dict[str, str]) -> None:
        sumo = self.sumo
        if sumo is not None:
            tp_ids = list(sumo.simulation.getStartingTeleportIDList())
            if tp_ids:
                for vid in tp_ids:
                    loc = self.last_loc_by_veh.get(vid)
                    if loc is None:
                        try:
                            lane_id = str(sumo.vehicle.getLaneID(vid))
                        except Exception:
                            lane_id = "UNKNOWN"
                        j_id, m_name = self._lane_to_jm.get(lane_id, ("UNKNOWN", "UNKNOWN"))
                    else:
                        lane_id, j_id, m_name = loc
                    edge_id = lane_id.rsplit("_", 1)[0] if "_" in lane_id and not lane_id.startswith(":") else lane_id
                    self.teleport_events.append(
                        {
                            "controller": self.controller_name,
                            "scenario": self.scenario,
                            "seed": self.seed,
                            "sim_step_s": int(round(sim_step)),
                            "veh_id": vid,
                            "junction_id": j_id,
                            "lane_id": lane_id,
                            "edge_id": edge_id,
                            "movement": m_name,
                        }
                    )
        super().on_step(sim_step, states)
        if sumo is not None:
            for lane, vids in self._tick_lane_vehs.items():
                j_id, m_name = self._lane_to_jm.get(lane, ("UNKNOWN", "UNKNOWN"))
                for vid in vids:
                    self.last_loc_by_veh[vid] = (lane, j_id, m_name)


def prepare_all_routes(cfg: dict) -> dict[str, Path]:
    """Generate fresh final-final route files (nominal + 5 stress cases)."""
    DEMAND_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = list(cfg["final_eval"]["scenarios"])
    for sc in scenarios:
        for seed in FINAL_FINAL_SEEDS:
            out_p = DEMAND_DIR / f"{sc}_seed{seed}.rou.xml"
            if not out_p.exists():
                generate_scenario_file(cfg, sc, seed, out_p)

    ss_cfg = cfg["stress_suite"]
    base_sc = str(ss_cfg["base_scenario"])
    case_dirs: dict[str, Path] = {"lane_blocked_15min": DEMAND_DIR}

    for case_name, scale_key in (("plus_20pct", "plus_20_scale"), ("plus_35pct", "plus_35_scale")):
        c_dir = STRESS_ROUTES_ROOT / case_name
        c_dir.mkdir(parents=True, exist_ok=True)
        c_cfg = copy.deepcopy(cfg)
        scale = float(ss_cfg[scale_key])
        sc_dict = c_cfg["demand"]["scenarios"][base_sc]
        for k in ("ew_entry_vehs_per_hour", "we_entry_vehs_per_hour", "cross_arm_vehs_per_hour"):
            sc_dict[k] = round(float(sc_dict[k]) * scale)
        for seed in FINAL_FINAL_SEEDS:
            out_p = c_dir / f"{base_sc}_seed{seed}.rou.xml"
            if not out_p.exists():
                generate_scenario_file(c_cfg, base_sc, seed, out_p)
        case_dirs[case_name] = c_dir

    r25_dir = STRESS_ROUTES_ROOT / "right_25pct"
    r25_dir.mkdir(parents=True, exist_ok=True)
    r25_cfg = copy.deepcopy(cfg)
    r25_cfg["demand"]["turn_probs"] = dict(ss_cfg["right_turn_probs"])
    for seed in FINAL_FINAL_SEEDS:
        out_p = r25_dir / f"{base_sc}_seed{seed}.rou.xml"
        if not out_p.exists():
            generate_scenario_file(r25_cfg, base_sc, seed, out_p)
    case_dirs["right_25pct"] = r25_dir

    surge_dir = STRESS_ROUTES_ROOT / "surge_15min"
    surge_dir.mkdir(parents=True, exist_ok=True)
    for seed in FINAL_FINAL_SEEDS:
        out_p = surge_dir / f"{base_sc}_seed{seed}.rou.xml"
        if not out_p.exists():
            build_surge_route_file(
                DEMAND_DIR / f"{base_sc}_seed{seed}.rou.xml",
                cfg,
                seed,
                out_p,
                extra_ew_veh_per_h=float(ss_cfg["surge_extra_ew_veh_per_h"]),
                surge_start_s=int(ss_cfg["surge_start_s"]),
                surge_end_s=int(ss_cfg["surge_end_s"]),
            )
    case_dirs["surge_15min"] = surge_dir
    return case_dirs


def _goal1_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    cfg_path_arg = task.get("config_path", None)
    cfg = load_config(Path(cfg_path_arg) if cfg_path_arg else None)
    fe = cfg["final_eval"]
    spec = load_dual_ring_spec(cfg)
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))

    ctrl_label = str(task["ctrl_label"])
    base_ctrl = str(task["base_ctrl"])
    scenario = str(task["scenario"])
    seed = int(task["seed"])
    condition = str(task["condition"])
    route_dir = Path(task["route_dir"])
    route_path = route_dir / f"{scenario}_seed{seed}.rou.xml"
    tripinfo_path = Path(task["tripinfo_path"])
    tripinfo_path.parent.mkdir(parents=True, exist_ok=True)
    bottleneck_cfg = task.get("bottleneck_cfg", None)
    noisy_sensors = bool(task.get("noisy_sensors", False))
    sensor_noise_cfg = sensor_config_from_cfg(cfg, seed=10_000 + seed) if noisy_sensors else None
    ai_outage_windows = task.get("ai_outage_windows", None)
    recall_mode_override = task.get("recall_mode_override", None)

    warmup_s = int(cfg["demand"]["warmup_seconds"])
    measure_s = int(cfg["demand"]["measure_seconds"])
    total_s = warmup_s + measure_s
    min_g = int(cfg["signal_timings"]["min_green"])
    max_g = int(cfg["signal_timings"]["max_green"])

    rec = TeleportLocationRecorder(
        cfg=cfg,
        controller_name=ctrl_label,
        scenario=scenario,
        seed=seed,
        warmup_s=warmup_s,
        total_s=total_s,
        min_green_s=min_g,
        max_green_s=max_g,
        decision_step_s=1,
        phase_map=phase_map,
        bottleneck_cfg=bottleneck_cfg,
        collect_junction_stats=True,
    )

    if base_ctrl == "stage_d_v2":
        model = _get_cached_model(str(ROOT / fe["frozen_model"]))
        ep_info = run_stage_d_episode(
            route_file=str(route_path),
            seed=seed,
            total_seconds=total_s,
            model=model,
            step_callback=rec.on_step,
            tripinfo_file=str(tripinfo_path),
            config_path=cfg_path_arg,
            on_start=rec.attach,
            deterministic=True,
            exp_name="stage_d_v2",
            sensor_noise_cfg=sensor_noise_cfg,
            ai_outage_windows=ai_outage_windows,
            recall_mode_override=recall_mode_override,
        )
        cyc_logs = ep_info.pop("cycle_logs", [])
        cyc_stats = _summarize_stage_d_cycles(cyc_logs, spec)
        extra_fields = {
            **cyc_stats,
            "recall_triggers": int(ep_info.get("recall_triggers", 0)),
            "recall_force_offs": int(ep_info.get("recall_force_offs", 0)),
            "ai_predict_errors": int(ep_info.get("ai_predict_errors", 0)),
            "fallback_activations": int(ep_info.get("fallback_activations", 0)),
            "fallback_seconds": int(ep_info.get("fallback_seconds", 0)),
            "condition": condition,
            "seed_split": "final_final_15",
            "tripinfo_xml": str(tripinfo_path.relative_to(ROOT)),
        }
        row, _, _, _ = rec.finalize(
            tripinfo_path=tripinfo_path,
            route_file=route_path,
            foes=foes,
            phase_map=phase_map,
            timings=cfg["signal_timings"],
            ep_info=ep_info,
            collect_details=True,
            countdown_enabled=False,
            extra_fields=extra_fields,
        )
    else:
        row, _ = evaluate_run(
            controller_name=base_ctrl,
            scenario=scenario,
            seed=seed,
            max_green_s=max_g,
            cfg=cfg,
            foes=foes,
            phase_map=phase_map,
            bottleneck_cfg=bottleneck_cfg,
            collect_junction_stats=True,
            route_dir=route_dir,
            track_spillback_exposure=True,
            countdown_enabled=False,
            config_path=cfg_path_arg,
            tripinfo_save_path=tripinfo_path,
            sensor_noise_cfg=sensor_noise_cfg,
            recorder_override=rec,
            recall_mode_override=recall_mode_override,
        )
        row.pop("_movement_rows", None)
        row["controller"] = ctrl_label
        row["condition"] = condition
        row["seed_split"] = "final_final_15"
        row["tripinfo_xml"] = str(tripinfo_path.relative_to(ROOT))

    tp_events = []
    for ev in rec.teleport_events:
        ev["condition"] = condition
        tp_events.append(ev)

    return {"row": row, "tp_events": tp_events}


def _run_batch(tasks: list[dict[str, Any]], workers: int, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    tp_events: list[dict[str, Any]] = []
    n_total = len(tasks)
    print(f"Running {n_total} episodes for [{label}] with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_goal1_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            rows.append(res["row"])
            tp_events.extend(res["tp_events"])
            done += 1
            r = res["row"]
            if done % 30 == 0 or done == n_total or r["teleports"] > 0 or r["safety_violations"] > 0 or r["collapsed"]:
                print(
                    f"  [{done:3d}/{n_total}] {r['controller']:30s} | {r['condition']:18s} | "
                    f"{r['scenario']:7s} | seed={r['seed']} | wait={r['avg_waiting_time_s']:5.2f}s | "
                    f"tel={r['teleports']} | viol={r['safety_violations']} | col={r['collapsed']} | "
                    f"rec={r.get('recall_triggers', 0)}",
                    flush=True,
                )
    return pd.DataFrame(rows), pd.DataFrame(tp_events)


def make_paired_table(df: pd.DataFrame, pairs: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Build paired stats (cand - ref) for each (label, cand_ctrl, ref_ctrl, condition_desc)."""
    out_rows: list[dict[str, Any]] = []
    for label, cand_ctrl, ref_ctrl, cond_desc in pairs:
        c_df = df[df["controller"] == cand_ctrl].copy()
        r_df = df[df["controller"] == ref_ctrl].copy()
        if c_df.empty or r_df.empty:
            continue
        c_df["seed_split"] = cond_desc
        r_df["seed_split"] = cond_desc
        p = build_paired_vs_actuated(c_df, baseline_df=r_df, baseline_ctrl=ref_ctrl)
        if not p.empty:
            p["comparison"] = label
            out_rows.append(p)
        # Add combined ALL-scenario row for convenience
        merged = c_df.merge(
            r_df[["scenario", "seed", "avg_waiting_time_s", "max_waiting_time_s", "throughput_per_hour", "teleports"]],
            on=["scenario", "seed"],
            suffixes=("_c", "_r"),
        )
        if not merged.empty:
            dw = merged["avg_waiting_time_s_c"] - merged["avg_waiting_time_s_r"]
            dm = merged["max_waiting_time_s_c"] - merged["max_waiting_time_s_r"]
            ref_mean = float(merged["avg_waiting_time_s_r"].mean())
            out_rows.append(
                pd.DataFrame(
                    [
                        {
                            "comparison": label,
                            "controller": cand_ctrl,
                            "baseline_controller": ref_ctrl,
                            "seed_split": cond_desc,
                            "scenario": "ALL",
                            "n_seeds": int(len(merged)),
                            "ctrl_mean_wait_s": round(float(merged["avg_waiting_time_s_c"].mean()), 2),
                            "base_mean_wait_s": round(ref_mean, 2),
                            "paired_diff_wait_s": round(float(dw.mean()), 2),
                            "paired_diff_wait_std_s": round(float(dw.std(ddof=1)) if len(dw) > 1 else 0.0, 2),
                            "pct_change_vs_base": round(100.0 * float(dw.mean()) / ref_mean if ref_mean > 0 else 0.0, 2),
                            "ctrl_wins": int((dw < 0).sum()),
                            "base_wins": int((dw > 0).sum()),
                            "ties": int((dw == 0).sum()),
                            "paired_diff_max_wait_s": round(float(dm.mean()), 2),
                        }
                    ]
                )
            )
    return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()


def verify_all_tripinfo(runs_df: pd.DataFrame, cfg: dict, out_csv: Path) -> pd.DataFrame:
    """Verify every episode's raw SUMO tripinfo.xml independently using verify_tripinfo.py."""
    warmup_s = float(cfg["demand"]["warmup_seconds"])
    total_s = warmup_s + float(cfg["demand"]["measure_seconds"])
    tol_s = max(0.015, float(cfg.get("final_eval", {}).get("tripinfo_tol_s", 0.01)) + 0.005)
    # Build a flat directory of symlinks/copies or group by parent tripinfo folder.
    all_verified: list[pd.DataFrame] = []
    for folder_str, grp in runs_df.groupby(runs_df["tripinfo_xml"].map(lambda s: str(Path(s).parent))):
        tmp_runs = OUT_DIR / f"_tmp_verify_{Path(folder_str).name}.csv"
        tmp_out = OUT_DIR / f"_tmp_verout_{Path(folder_str).name}.csv"
        grp.to_csv(tmp_runs, index=False)
        ver_rows = verify_holdout_csv(
            runs_csv=tmp_runs,
            tripinfo_dir=ROOT / folder_str,
            out_csv=tmp_out,
            warmup_s=warmup_s,
            total_s=total_s,
            tol_s=tol_s,
        )
        vdf = pd.DataFrame(ver_rows)
        vdf["suite_folder"] = folder_str
        all_verified.append(vdf)
        tmp_runs.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
    full_vdf = pd.concat(all_verified, ignore_index=True)
    full_vdf.to_csv(out_csv, index=False)
    return full_vdf


def make_goal1_chart(
    hold_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Create 3-panel summary chart for Goal 1 fresh-seed evaluation."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle(
        "Goal 1 Final-Final Evaluation (15 Never-Used Seeds, Option A Default, Frozen Stage D v2)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Clean, Noisy (10% blind Opt A), Outage (10m) avg wait
    ax = axes[0]
    cats = ["Clean\nMorn", "Clean\nEven", "Clean\nOffPk", "Noisy\nMorn", "Noisy\nEven", "Noisy\nOffPk"]
    act_vals = [
        hold_df[(hold_df["controller"] == "actuated_dual_ring") & (hold_df["scenario"] == "morning")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "actuated_dual_ring") & (hold_df["scenario"] == "evening")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "actuated_dual_ring") & (hold_df["scenario"] == "offpeak")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "actuated_dual_ring_noisy") & (hold_df["scenario"] == "morning")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "actuated_dual_ring_noisy") & (hold_df["scenario"] == "evening")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "actuated_dual_ring_noisy") & (hold_df["scenario"] == "offpeak")]["avg_waiting_time_s"].mean(),
    ]
    sd_vals = [
        hold_df[(hold_df["controller"] == "stage_d_v2") & (hold_df["scenario"] == "morning")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "stage_d_v2") & (hold_df["scenario"] == "evening")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "stage_d_v2") & (hold_df["scenario"] == "offpeak")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "stage_d_v2_noisy") & (hold_df["scenario"] == "morning")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "stage_d_v2_noisy") & (hold_df["scenario"] == "evening")]["avg_waiting_time_s"].mean(),
        hold_df[(hold_df["controller"] == "stage_d_v2_noisy") & (hold_df["scenario"] == "offpeak")]["avg_waiting_time_s"].mean(),
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, act_vals, width=w, label="Actuated DR (Opt A)", color="#2ca02c")
    ax.bar(x + w / 2, sd_vals, width=w, label="Stage D v2 (Opt A)", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Avg Waiting Time (s)")
    ax.set_title("A. Hold-Out & Sensor Noise (15 Fresh Seeds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: 5 Stress Conditions (Morning base, 15 fresh seeds)
    ax = axes[1]
    st_labels = ["+20%", "+35%", "15m\nSurge", "15m Lane\nBlock", "25%\nRight"]
    st_act = [stress_df[(stress_df["condition"] == c) & (stress_df["base_ctrl"] == "actuated_dual_ring")]["avg_waiting_time_s"].mean() for c in STRESS_ORDER]
    st_sd = [stress_df[(stress_df["condition"] == c) & (stress_df["base_ctrl"] == "stage_d_v2")]["avg_waiting_time_s"].mean() for c in STRESS_ORDER]
    xs = np.arange(len(STRESS_ORDER))
    ax.bar(xs - w / 2, st_act, width=w, label="Actuated DR", color="#2ca02c")
    ax.bar(xs + w / 2, st_sd, width=w, label="Stage D v2", color="#1f77b4")
    ax.set_xticks(xs)
    ax.set_xticklabels(st_labels, fontsize=8)
    ax.set_ylabel("Avg Waiting Time (s)")
    ax.set_title("B. Stress Suite (Morning, 15 Fresh Seeds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Correlated Sensor Failure Teleports (45 runs each)
    ax = axes[2]
    c_labels = ["Actuated\nOpt A", "Stage D v2\nOpt A", "Actuated\nNo Recall", "Stage D v2\nNo Recall"]
    c_keys = [
        "actuated_dual_ring_corr_opt_a",
        "stage_d_v2_corr_opt_a",
        "actuated_dual_ring_corr_no_recall",
        "stage_d_v2_corr_no_recall",
    ]
    c_tels = [int(corr_df[corr_df["controller"] == k]["teleports"].sum()) for k in c_keys]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
    bars = ax.bar(np.arange(len(c_keys)), c_tels, color=colors, width=0.58)
    for b, v in zip(bars, c_tels):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(c_keys)))
    ax.set_xticklabels(c_labels, fontsize=8)
    ax.set_ylabel("Total Teleports (across 45 Runs)")
    ax.set_ylim(0, max(c_tels) * 1.18 + 5)
    ax.set_title("C. Correlated 10% Failure (Both Sensors Blind)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Goal 1 final-final evaluation on 15 fresh seeds.")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    workers = max(1, min(10, int(args.workers)))

    cfg = load_config()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TRIPINFO_ROOT.mkdir(parents=True, exist_ok=True)
    scenarios = list(cfg["final_eval"]["scenarios"])
    fe = cfg["final_eval"]
    outage_win = ((int(fe["ai_outage_start_s"]), int(fe["ai_outage_end_s"])),)

    # 1. Routes
    stress_dirs = prepare_all_routes(cfg)
    print(f"Prepared 45 fresh final-final routes in {DEMAND_DIR} and stress routes in {STRESS_ROUTES_ROOT}.", flush=True)

    # 2. Clean hold-out (90) + Sensor noise Option A (90) + 10-min AI outage (45) = 225 episodes
    hold_tasks: list[dict[str, Any]] = []
    hold_specs = [
        ("actuated_dual_ring", "actuated_dual_ring", False, None, "holdout"),
        ("stage_d_v2", "stage_d_v2", False, None, "holdout"),
        ("actuated_dual_ring_noisy", "actuated_dual_ring", True, None, "sensor_noise"),
        ("stage_d_v2_noisy", "stage_d_v2", True, None, "sensor_noise"),
        ("stage_d_v2_outage_10m", "stage_d_v2", False, outage_win, "ai_outage_10m"),
    ]
    for ctrl_label, base_ctrl, noisy, win, cond in hold_specs:
        for sc in scenarios:
            for seed in FINAL_FINAL_SEEDS:
                hold_tasks.append(
                    {
                        "ctrl_label": ctrl_label,
                        "base_ctrl": base_ctrl,
                        "scenario": sc,
                        "seed": seed,
                        "condition": cond,
                        "route_dir": str(DEMAND_DIR),
                        "tripinfo_path": str(TRIPINFO_ROOT / "holdout" / f"{ctrl_label}_{sc}_seed{seed}.xml"),
                        "noisy_sensors": noisy,
                        "ai_outage_windows": win,
                        "recall_mode_override": None,
                        "bottleneck_cfg": None,
                        "config_path": None,
                    }
                )
    hold_df, hold_tp_df = _run_batch(hold_tasks, workers=workers, label="Hold-out + Noise + 10m Outage (225)")
    hold_df.to_csv(OUT_DIR / "holdout_and_robustness_runs.csv", index=False)
    build_summary(hold_df, extra_group_cols=["condition"]).to_csv(
        OUT_DIR / "holdout_and_robustness_summary.csv", index=False
    )
    hold_paired = make_paired_table(
        hold_df,
        [
            ("clean_sd_vs_act", "stage_d_v2", "actuated_dual_ring", "holdout"),
            ("noisy_sd_vs_noisy_act", "stage_d_v2_noisy", "actuated_dual_ring_noisy", "sensor_noise"),
            ("noisy_act_vs_clean_act", "actuated_dual_ring_noisy", "actuated_dual_ring", "noise_vs_clean"),
            ("noisy_sd_vs_clean_sd", "stage_d_v2_noisy", "stage_d_v2", "noise_vs_clean"),
            ("outage_sd_vs_clean_act", "stage_d_v2_outage_10m", "actuated_dual_ring", "ai_outage_10m"),
            ("outage_sd_vs_clean_sd", "stage_d_v2_outage_10m", "stage_d_v2", "ai_outage_10m"),
        ],
    )
    hold_paired.to_csv(OUT_DIR / "holdout_and_robustness_paired.csv", index=False)

    # 3. Stress suite (5 cases x 15 fresh seeds x 2 controllers = 150 episodes)
    ss_cfg = cfg["stress_suite"]
    base_sc = str(ss_cfg["base_scenario"])
    stress_tasks: list[dict[str, Any]] = []
    for case_name in STRESS_ORDER:
        bn_cfg = None
        if case_name == "lane_blocked_15min":
            bn_cfg = {
                "blocked_lane": str(ss_cfg["blocked_lane"]),
                "bottleneck_start_s": int(ss_cfg["block_start_s"]),
                "bottleneck_end_s": int(ss_cfg["block_end_s"]),
            }
        for base_ctrl in ("actuated_dual_ring", "stage_d_v2"):
            ctrl_label = f"{base_ctrl}_{case_name}"
            for seed in FINAL_FINAL_SEEDS:
                stress_tasks.append(
                    {
                        "ctrl_label": ctrl_label,
                        "base_ctrl": base_ctrl,
                        "scenario": base_sc,
                        "seed": seed,
                        "condition": case_name,
                        "route_dir": str(stress_dirs[case_name]),
                        "tripinfo_path": str(TRIPINFO_ROOT / "stress" / f"{ctrl_label}_{base_sc}_seed{seed}.xml"),
                        "noisy_sensors": False,
                        "ai_outage_windows": None,
                        "recall_mode_override": None,
                        "bottleneck_cfg": bn_cfg,
                        "config_path": None,
                    }
                )
    stress_df, stress_tp_df = _run_batch(stress_tasks, workers=workers, label="Stress Suite (150)")
    stress_df["base_ctrl"] = stress_df["controller"].map(
        lambda c: "stage_d_v2" if c.startswith("stage_d_v2_") else "actuated_dual_ring"
    )
    stress_df.to_csv(OUT_DIR / "stress_runs.csv", index=False)
    build_summary(stress_df, extra_group_cols=["condition", "base_ctrl"]).to_csv(
        OUT_DIR / "stress_summary.csv", index=False
    )
    stress_paired = make_paired_table(
        stress_df,
        [
            (f"{c}_sd_vs_act", f"stage_d_v2_{c}", f"actuated_dual_ring_{c}", c)
            for c in STRESS_ORDER
        ],
    )
    stress_paired.to_csv(OUT_DIR / "stress_paired.csv", index=False)

    # 4. Correlated failure test: BOTH stop-bar detector AND upstream counter miss same 10% of cars (180 episodes)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        corr_cfg_path = _write_toml_override(
            cfg, Path(tmp_dir) / "settings_corr_failure.toml", accounting_upstream_independent=False
        )
        corr_tasks: list[dict[str, Any]] = []
        corr_specs = [
            ("actuated_dual_ring_corr_opt_a", "actuated_dual_ring", "accounting", "corr_opt_a"),
            ("stage_d_v2_corr_opt_a", "stage_d_v2", "accounting", "corr_opt_a"),
            ("actuated_dual_ring_corr_no_recall", "actuated_dual_ring", "none", "corr_no_recall"),
            ("stage_d_v2_corr_no_recall", "stage_d_v2", "none", "corr_no_recall"),
        ]
        for ctrl_label, base_ctrl, rec_mode, cond in corr_specs:
            for sc in scenarios:
                for seed in FINAL_FINAL_SEEDS:
                    corr_tasks.append(
                        {
                            "ctrl_label": ctrl_label,
                            "base_ctrl": base_ctrl,
                            "scenario": sc,
                            "seed": seed,
                            "condition": cond,
                            "route_dir": str(DEMAND_DIR),
                            "tripinfo_path": str(TRIPINFO_ROOT / "correlated" / f"{ctrl_label}_{sc}_seed{seed}.xml"),
                            "noisy_sensors": True,
                            "ai_outage_windows": None,
                            "recall_mode_override": rec_mode,
                            "bottleneck_cfg": None,
                            "config_path": str(corr_cfg_path),
                        }
                    )
        corr_df, corr_tp_df = _run_batch(corr_tasks, workers=workers, label="Correlated 10% Failure (180)")
    corr_df.to_csv(OUT_DIR / "correlated_failure_runs.csv", index=False)
    build_summary(corr_df, extra_group_cols=["condition"]).to_csv(
        OUT_DIR / "correlated_failure_summary.csv", index=False
    )
    corr_paired = make_paired_table(
        corr_df,
        [
            ("corr_opt_a_sd_vs_act", "stage_d_v2_corr_opt_a", "actuated_dual_ring_corr_opt_a", "corr_opt_a"),
            ("corr_norec_sd_vs_act", "stage_d_v2_corr_no_recall", "actuated_dual_ring_corr_no_recall", "corr_no_recall"),
        ],
    )
    corr_paired.to_csv(OUT_DIR / "correlated_failure_paired.csv", index=False)

    # Save all teleport location events across all suites
    all_tp = pd.concat([hold_tp_df, stress_tp_df, corr_tp_df], ignore_index=True)
    all_tp.to_csv(OUT_DIR / "teleport_locations.csv", index=False)

    # 5. Independent raw SUMO tripinfo XML verification on ALL 555 runs
    all_runs = pd.concat([hold_df, stress_df.drop(columns=["base_ctrl"]), corr_df], ignore_index=True)
    all_runs.to_csv(OUT_DIR / "all_goal1_runs.csv", index=False)
    ver_df = verify_all_tripinfo(all_runs, cfg, OUT_DIR / "tripinfo_verification.csv")
    print(
        f"Verified ALL {len(ver_df)} raw SUMO tripinfo.xml files! "
        f"exact_match={bool(ver_df['exact_match'].all())}, "
        f"max|d_wait|={ver_df['diff_avg_wait_s'].max():.4f}s, "
        f"max|d_travel|={ver_df['diff_avg_travel_s'].max():.4f}s, "
        f"max|d_maxW|={ver_df['diff_max_wait_s'].max():.4f}s",
        flush=True,
    )

    # 6. Chart
    chart_p = make_goal1_chart(hold_df, stress_df, corr_df, OUT_DIR / "goal1_summary.png")
    print(f"Saved chart: {chart_p}", flush=True)


if __name__ == "__main__":
    main()
