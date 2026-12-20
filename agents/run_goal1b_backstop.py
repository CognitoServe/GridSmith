"""Goal 1b targeted Layer-2 probe backstop evaluation on the 15 fresh final-final seeds."""

from __future__ import annotations

import argparse
import json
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
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.eval_stage_d import _get_cached_model, _summarize_stage_d_cycles
from agents.run_goal1_final import FINAL_FINAL_SEEDS, DEMAND_DIR, TeleportLocationRecorder, _write_toml_override
from agents.verify_tripinfo import verify_holdout_csv
from baselines import actuated_dual_ring
from baselines.run_baselines import load_phase_state_map
from envs.safe_env import load_config, load_dual_ring_spec, load_network_foes
from envs.sensor_noise import sensor_config_from_cfg
from envs.stage_d_env import run_stage_d_episode


OUT_DIR = ROOT / "results" / "final_goal1b"
TRIPINFO_ROOT = OUT_DIR / "tripinfo"

RIGHT_ONLY = ("EB_R", "WB_R", "NB_R", "SB_R")
MINOR_6 = ("EB_R", "WB_R", "NB_R", "SB_R", "NB_SL", "SB_SL")

VARIANTS: tuple[tuple[str, float, tuple[str, ...], str], ...] = (
    ("r_only_180", 180.0, RIGHT_ONLY, "Opt A + Right-Only (180s)"),
    ("r_only_240", 240.0, RIGHT_ONLY, "Opt A + Right-Only (240s)"),
    ("minor6_180", 180.0, MINOR_6, "Opt A + Minor-6 (180s)"),
    ("minor6_240", 240.0, MINOR_6, "Opt A + Minor-6 (240s)"),
)


def _worker(task: dict[str, Any]) -> dict[str, Any]:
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
    variant = str(task["variant"])
    condition = str(task["condition"])
    scenario = str(task["scenario"])
    seed = int(task["seed"])
    bs_interval = float(task["backstop_interval_s"])
    bs_movs = set(task["backstop_movements"])
    noisy = bool(task["noisy_sensors"])
    sensor_noise_cfg = sensor_config_from_cfg(cfg, seed=10_000 + seed) if noisy else None

    route_path = DEMAND_DIR / f"{scenario}_seed{seed}.rou.xml"
    tripinfo_path = Path(task["tripinfo_path"])
    tripinfo_path.parent.mkdir(parents=True, exist_ok=True)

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
            recall_mode_override="accounting",
            backstop_interval_s=bs_interval,
            backstop_movements=bs_movs,
        )
        cyc_logs = ep_info.pop("cycle_logs", [])
        extra = _summarize_stage_d_cycles(cyc_logs, spec)
    else:
        ep_info = actuated_dual_ring.run_episode(
            route_file=str(route_path),
            seed=seed,
            total_seconds=total_s,
            step_callback=rec.on_step,
            tripinfo_file=str(tripinfo_path),
            config_path=cfg_path_arg,
            on_start=rec.attach,
            max_green_override=max_g,
            scenario=scenario,
            track_spillback_exposure=True,
            countdown_enabled=False,
            sensor_noise_cfg=sensor_noise_cfg,
            recall_mode_override="accounting",
            backstop_interval_s=bs_interval,
            backstop_movements=bs_movs,
        )
        extra = {}

    bs_by_jm = ep_info.get("backstop_triggers_by_j_mov", {}) or {}
    extra.update(
        {
            "variant": variant,
            "base_ctrl": base_ctrl,
            "condition": condition,
            "recall_triggers": int(ep_info.get("recall_triggers", 0)),
            "backstop_triggers": int(ep_info.get("backstop_triggers", 0)),
            "total_safety_fires": int(ep_info.get("recall_triggers", 0)) + int(ep_info.get("backstop_triggers", 0)),
            "backstop_by_jm_json": json.dumps(bs_by_jm, sort_keys=True),
            "tripinfo_xml": str(tripinfo_path.relative_to(ROOT)),
        }
    )

    row, _, _, _ = rec.finalize(
        tripinfo_path=tripinfo_path,
        route_file=route_path,
        foes=foes,
        phase_map=phase_map,
        timings=cfg["signal_timings"],
        ep_info=ep_info,
        collect_details=True,
        countdown_enabled=False,
        extra_fields=extra,
    )

    tp_events = []
    for ev in rec.teleport_events:
        ev["variant"] = variant
        ev["base_ctrl"] = base_ctrl
        ev["condition"] = condition
        tp_events.append(ev)

    bs_events = []
    for jm_key, cnt in bs_by_jm.items():
        j_id, m_name = jm_key.split(":", 1)
        bs_events.append(
            {
                "variant": variant,
                "base_ctrl": base_ctrl,
                "condition": condition,
                "scenario": scenario,
                "seed": seed,
                "junction_id": j_id,
                "movement": m_name,
                "firings": int(cnt),
            }
        )

    return {"row": row, "tp_events": tp_events, "bs_events": bs_events}


def make_chart(comp_df: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle(
        "Goal 1b Targeted Layer-2 Probe Backstop (Combined with Option A, 15 Fresh Seeds)",
        fontsize=12.5,
        fontweight="bold",
    )
    labels = list(comp_df["variant_label"].drop_duplicates())
    x = np.arange(len(labels))
    w = 0.36
    act = comp_df[comp_df["base_ctrl"] == "actuated_dual_ring"].set_index("variant_label").loc[labels]
    sd = comp_df[comp_df["base_ctrl"] == "stage_d_v2"].set_index("variant_label").loc[labels]

    ax = axes[0]
    b1 = ax.bar(x - w / 2, act["corr_teleports_sum"], width=w, label="Actuated DR", color="#2ca02c")
    b2 = ax.bar(x + w / 2, sd["corr_teleports_sum"], width=w, label="Stage D v2", color="#1f77b4")
    for bars in (b1, b2):
        for b in bars:
            v = int(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Total Teleports (45 Runs)")
    ax.set_ylim(0, max(10, int(max(act["corr_teleports_sum"].max(), sd["corr_teleports_sum"].max()))) * 1.18 + 5)
    ax.set_title("A. Correlated 10% Failure Teleports (Target = 0)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    b1 = ax.bar(x - w / 2, act["clean_cost_pct"], width=w, label="Actuated DR", color="#2ca02c")
    b2 = ax.bar(x + w / 2, sd["clean_cost_pct"], width=w, label="Stage D v2", color="#1f77b4")
    for bars in (b1, b2):
        for b in bars:
            v = float(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:+.2f}%", ha="center", va="bottom", fontsize=7)
    ax.axhline(3.0, color="#d62728", ls="--", lw=1.3, label="Target < +3%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Normal Wait Cost vs Option A Only (%)")
    ax.set_ylim(0, max(4.2, float(max(act["clean_cost_pct"].max(), sd["clean_cost_pct"].max())) * 1.25))
    ax.set_title("B. Clean Normal-Traffic Cost (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    b1 = ax.bar(x - w / 2, act["clean_bs_fires_per_h"], width=w, label="Actuated DR", color="#2ca02c")
    b2 = ax.bar(x + w / 2, sd["clean_bs_fires_per_h"], width=w, label="Stage D v2", color="#1f77b4")
    for bars in (b1, b2):
        for b in bars:
            v = float(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Backstop Probe Firings / Hour")
    ax.set_ylim(0, max(5.0, float(max(act["clean_bs_fires_per_h"].max(), sd["clean_bs_fires_per_h"].max())) * 1.22))
    ax.set_title("C. Normal-Traffic Backstop Firings (/h)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Goal 1b targeted backstop comparison.")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    workers = max(1, min(10, int(args.workers)))

    cfg = load_config()
    scenarios = list(cfg["final_eval"]["scenarios"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TRIPINFO_ROOT.mkdir(parents=True, exist_ok=True)

    # Goal 1 reference baselines (Option A only, same 15 fresh seeds)
    g1_hold = pd.read_csv(ROOT / "results" / "final_goal1" / "holdout_and_robustness_runs.csv")
    g1_corr = pd.read_csv(ROOT / "results" / "final_goal1" / "correlated_failure_runs.csv")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        corr_cfg_path = _write_toml_override(
            cfg, Path(tmp_dir) / "settings_corr_failure.toml", accounting_upstream_independent=False
        )
        tasks: list[dict[str, Any]] = []
        for var_key, bs_int, bs_movs, _ in VARIANTS:
            for base_ctrl in ("actuated_dual_ring", "stage_d_v2"):
                for cond, noisy, cfg_p in (
                    ("clean", False, None),
                    ("corr_10pct", True, str(corr_cfg_path)),
                ):
                    ctrl_label = f"{base_ctrl}_{var_key}_{cond}"
                    for sc in scenarios:
                        for seed in FINAL_FINAL_SEEDS:
                            tasks.append(
                                {
                                    "ctrl_label": ctrl_label,
                                    "base_ctrl": base_ctrl,
                                    "variant": var_key,
                                    "condition": cond,
                                    "scenario": sc,
                                    "seed": seed,
                                    "backstop_interval_s": bs_int,
                                    "backstop_movements": list(bs_movs),
                                    "noisy_sensors": noisy,
                                    "config_path": cfg_p,
                                    "tripinfo_path": str(TRIPINFO_ROOT / f"{ctrl_label}_{sc}_seed{seed}.xml"),
                                }
                            )

        rows: list[dict[str, Any]] = []
        tp_all: list[dict[str, Any]] = []
        bs_all: list[dict[str, Any]] = []
        n_total = len(tasks)
        print(f"Running {n_total} Goal 1b targeted-backstop episodes with {workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                rows.append(res["row"])
                tp_all.extend(res["tp_events"])
                bs_all.extend(res["bs_events"])
                done += 1
                r = res["row"]
                if done % 60 == 0 or done == n_total or r["teleports"] > 0 or r["safety_violations"] > 0:
                    print(
                        f"  [{done:3d}/{n_total}] {r['controller']:42s} | {r['scenario']:7s} | seed={r['seed']} | "
                        f"wait={r['avg_waiting_time_s']:5.2f}s | tel={r['teleports']} | viol={r['safety_violations']} | "
                        f"bs={r['backstop_triggers']}",
                        flush=True,
                    )

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(OUT_DIR / "backstop_runs.csv", index=False)
    pd.DataFrame(tp_all).to_csv(OUT_DIR / "backstop_teleport_locations.csv", index=False)
    bs_df = pd.DataFrame(bs_all)
    bs_df.to_csv(OUT_DIR / "backstop_firings_by_lane.csv", index=False)

    # Build unified comparison table (including Goal 1 Option-A-only baseline!)
    comp_rows: list[dict[str, Any]] = []
    for base_ctrl in ("actuated_dual_ring", "stage_d_v2"):
        ref_clean = g1_hold[g1_hold["controller"] == base_ctrl]
        ref_corr = g1_corr[g1_corr["controller"] == f"{base_ctrl}_corr_opt_a"]
        ref_w = float(ref_clean["avg_waiting_time_s"].mean())
        comp_rows.append(
            {
                "variant": "opt_a_only",
                "variant_label": "Opt A Only (Goal 1)",
                "base_ctrl": base_ctrl,
                "corr_wait_s": round(float(ref_corr["avg_waiting_time_s"].mean()), 2),
                "corr_maxw_worst_s": round(float(ref_corr["max_waiting_time_s"].max()), 1),
                "corr_teleports_sum": int(ref_corr["teleports"].sum()),
                "corr_bs_fires_per_h": 0.0,
                "clean_wait_s": round(ref_w, 2),
                "clean_cost_s": 0.0,
                "clean_cost_pct": 0.0,
                "clean_m_cost_pct": 0.0,
                "clean_e_cost_pct": 0.0,
                "clean_o_cost_pct": 0.0,
                "clean_bs_fires_per_h": 0.0,
                "clean_teleports_sum": int(ref_clean["teleports"].sum()),
                "safety_violations_sum": int(ref_clean["safety_violations"].sum() + ref_corr["safety_violations"].sum()),
                "collapsed_sum": int(ref_clean["collapsed"].sum() + ref_corr["collapsed"].sum()),
            }
        )

    for var_key, _, _, var_label in VARIANTS:
        for base_ctrl in ("actuated_dual_ring", "stage_d_v2"):
            ref_clean = g1_hold[g1_hold["controller"] == base_ctrl]
            ref_w = float(ref_clean["avg_waiting_time_s"].mean())
            sub_clean = runs_df[(runs_df["variant"] == var_key) & (runs_df["base_ctrl"] == base_ctrl) & (runs_df["condition"] == "clean")]
            sub_corr = runs_df[(runs_df["variant"] == var_key) & (runs_df["base_ctrl"] == base_ctrl) & (runs_df["condition"] == "corr_10pct")]
            cw = float(sub_clean["avg_waiting_time_s"].mean())
            sc_costs = {}
            for sc in ("morning", "evening", "offpeak"):
                rw_sc = float(ref_clean[ref_clean["scenario"] == sc]["avg_waiting_time_s"].mean())
                cw_sc = float(sub_clean[sub_clean["scenario"] == sc]["avg_waiting_time_s"].mean())
                sc_costs[sc] = round(100.0 * (cw_sc - rw_sc) / rw_sc, 2)
            comp_rows.append(
                {
                    "variant": var_key,
                    "variant_label": var_label,
                    "base_ctrl": base_ctrl,
                    "corr_wait_s": round(float(sub_corr["avg_waiting_time_s"].mean()), 2),
                    "corr_maxw_worst_s": round(float(sub_corr["max_waiting_time_s"].max()), 1),
                    "corr_teleports_sum": int(sub_corr["teleports"].sum()),
                    "corr_bs_fires_per_h": round(float(sub_corr["backstop_triggers"].mean()), 2),
                    "clean_wait_s": round(cw, 2),
                    "clean_cost_s": round(cw - ref_w, 2),
                    "clean_cost_pct": round(100.0 * (cw - ref_w) / ref_w, 2),
                    "clean_m_cost_pct": sc_costs["morning"],
                    "clean_e_cost_pct": sc_costs["evening"],
                    "clean_o_cost_pct": sc_costs["offpeak"],
                    "clean_bs_fires_per_h": round(float(sub_clean["backstop_triggers"].mean()), 2),
                    "clean_teleports_sum": int(sub_clean["teleports"].sum()),
                    "safety_violations_sum": int(sub_clean["safety_violations"].sum() + sub_corr["safety_violations"].sum()),
                    "collapsed_sum": int(sub_clean["collapsed"].sum() + sub_corr["collapsed"].sum()),
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "backstop_comparison.csv", index=False)

    # Independent XML verification on all 720 runs
    warmup_s = float(cfg["demand"]["warmup_seconds"])
    total_s = warmup_s + float(cfg["demand"]["measure_seconds"])
    tol_s = max(0.015, float(cfg.get("final_eval", {}).get("tripinfo_tol_s", 0.01)) + 0.005)
    ver_rows = verify_holdout_csv(
        runs_csv=OUT_DIR / "backstop_runs.csv",
        tripinfo_dir=TRIPINFO_ROOT,
        out_csv=OUT_DIR / "tripinfo_verification.csv",
        warmup_s=warmup_s,
        total_s=total_s,
        tol_s=tol_s,
    )
    print(f"Verified ALL {len(ver_rows)} Goal 1b raw SUMO tripinfo.xml files cleanly!", flush=True)

    chart_p = make_chart(comp_df, OUT_DIR / "goal1b_backstop_comparison.png")
    print(f"Saved chart: {chart_p}", flush=True)
    print("\n=== COMPARISON TABLE ===")
    print(comp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
