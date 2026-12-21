"""Stage 2 runner for Chandigarh 3x2 grid: no-AI demand sweep, baselines, frozen Stage D v2 zero-shot, and retuned Stage D."""

from __future__ import annotations

import argparse
import copy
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
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    ActuatedGridController,
    CoordinatedActuatedGridController,
    FixedTimeGridController,
    compute_webster_grid_plan,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)
from envs.stage_d_grid_env import evaluate_grid_ppo_episode

SWEEP_SEEDS = (610003, 610027, 610051)
VAL_SEEDS = (650113, 652217, 654319, 656429, 658531)
EVAL_SEEDS = (660119, 662231, 664337, 666449, 668557, 670667, 672773, 674887, 676993, 679109)
SCENARIOS = ("morning", "evening", "offpeak")
EVAL_DEMAND_DIR = ROOT / "demand" / "chandigarh_3x2" / "eval"
OUT_DIR = ROOT / "results" / "chandigarh_3x2"
TRIPINFO_DIR = OUT_DIR / "tripinfo"
FROZEN_V2_PATH = ROOT / "results" / "final" / "frozen_stage_d_v2_seed2000_51200.zip"


def _sweep_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = copy.deepcopy(load_grid_config(Path(task["cfg_path"])))
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    m = cfg["demand"]["scenarios"]["morning"]
    m["arterial_nw_vph"] = int(task["nw"])
    m["arterial_se_vph"] = int(task["se"])
    m["cross_arm_vph"] = int(task["cr"])
    greens, offsets, cyc = compute_webster_grid_plan(cfg, "morning")
    seed = int(task["seed"])
    rp = Path(task["route_path"])
    ctrl_name = str(task["ctrl"])
    if ctrl_name == "fixed_time":
        ctrl = FixedTimeGridController(specs, cfg, greens, offsets)
    else:
        ctrl = ActuatedGridController(specs, cfg, green_extension_s=2.0, max_gap_s=3.0)
    r = run_grid_episode(str(rp), seed, ctrl, cfg, specs, warmup_s=300, total_s=3900)
    g_d_sl, g_d_r = greens["D2"][0], greens["D2"][1]
    g_u_sl = greens["U2"][0]
    vc_d_sl = (task["nw"] * 0.85) / (4200.0 * 0.88 * (g_d_sl / cyc))
    vc_d_r = (task["nw"] * 0.15) / (1450.0 * 0.72 * (g_d_r / cyc))
    vc_u_sl = (task["nw"] * 0.85) / (2850.0 * 0.88 * (g_u_sl / cyc))
    r.update({
        "scale": float(task["scale"]),
        "nw_vph": int(task["nw"]),
        "se_vph": int(task["se"]),
        "cr_vph": int(task["cr"]),
        "controller": ctrl_name,
        "cyc_s": int(cyc),
        "g_d_sl": int(g_d_sl),
        "g_d_r": int(g_d_r),
        "vc_d_sl": round(vc_d_sl, 3),
        "vc_d_r": round(vc_d_r, 3),
        "vc_u_sl": round(vc_u_sl, 3),
    })
    return r


def run_demand_sweep(cfg_path: Path, workers: int) -> pd.DataFrame:
    cfg = load_grid_config(cfg_path)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scales = [0.60, 0.75, 0.85, 0.95, 1.05, 1.15]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tasks: list[dict[str, Any]] = []
        for sc_val in scales:
            nw = int(round(1100 * sc_val))
            se = int(round(400 * sc_val))
            cr = int(round(220 * sc_val))
            c = copy.deepcopy(cfg)
            m = c["demand"]["scenarios"]["morning"]
            m["arterial_nw_vph"] = nw
            m["arterial_se_vph"] = se
            m["cross_arm_vph"] = cr
            for seed in SWEEP_SEEDS:
                rp = Path(td) / f"m_{sc_val:.2f}_{seed}.rou.xml"
                generate_scenario_file(c, "morning", seed, rp)
                for ctrl_name in ("fixed_time", "actuated"):
                    tasks.append({
                        "cfg_path": str(cfg_path), "scale": sc_val, "nw": nw, "se": se, "cr": cr,
                        "seed": seed, "route_path": str(rp), "ctrl": ctrl_name,
                    })
        print(f"[Sweep] Running {len(tasks)} no-AI episodes with {workers} workers...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, fut in enumerate(as_completed([ex.submit(_sweep_worker, t) for t in tasks]), 1):
                r = fut.result()
                rows.append(r)
                if i % 6 == 0 or i == len(tasks):
                    print(f"  [{i:2d}/{len(tasks)}] scale={r['scale']:.2f} {r['controller']:10s} wait={r['avg_waiting_time_s']:.2f}s vc_D={r['vc_d_sl']:.2f} vc_U={r['vc_u_sl']:.2f} tel={r['teleports']} col={r['collisions']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "demand_sweep_no_ai.csv", index=False)
    g = df.groupby(["scale", "nw_vph", "se_vph", "cr_vph", "controller", "cyc_s", "vc_d_sl", "vc_d_r", "vc_u_sl"]).agg(
        wait_s=("avg_waiting_time_s", "mean"),
        maxw_s=("max_waiting_time_s", "max"),
        tput_pct=("throughput_pct_of_demand", "mean"),
        pend_end=("pending_end", "mean"),
        tel=("teleports", "sum"),
        col=("collisions", "sum"),
        collapsed=("collapsed", "sum"),
    ).reset_index()
    g.to_csv(OUT_DIR / "demand_sweep_summary.csv", index=False)
    print("\n=== NO-AI DEMAND SWEEP SUMMARY ===")
    print(g.round(2).to_string(index=False), flush=True)
    return df


def _eval_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    cfg = load_grid_config(Path(task["cfg_path"]))
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    ctrl_label = str(task["ctrl_label"])
    kind = str(task["kind"])
    sc = str(task["scenario"])
    seed = int(task["seed"])
    rp = str(task["route_path"])
    ti = str(task["tripinfo_path"])

    if kind == "fixed_time":
        greens, offsets, _ = compute_webster_grid_plan(cfg, sc)
        ctrl = FixedTimeGridController(specs, cfg, greens, offsets)
        r = run_grid_episode(rp, seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=ti)
    elif kind == "actuated":
        ctrl = ActuatedGridController(
            specs, cfg,
            green_extension_s=float(task.get("ext_s", 2.0)),
            max_gap_s=float(task.get("gap_s", 3.0)),
        )
        r = run_grid_episode(rp, seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=ti)
    elif kind == "coordinated_actuated":
        ctrl = CoordinatedActuatedGridController(
            specs, cfg,
            green_extension_s=float(task.get("ext_s", 2.0)),
            max_gap_s=float(task.get("gap_s", 3.0)),
        )
        r = run_grid_episode(rp, seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=ti)
    elif kind == "frozen_v2_zeroshot":
        model = PPO.load(str(FROZEN_V2_PATH), device="cpu")
        r = evaluate_grid_ppo_episode(model, rp, seed, cfg, specs, warmup_s=300, total_s=3900,
                                      tripinfo_file=ti, mode="zeroshot_frozen_v2")
    elif kind == "retuned_grid_ppo":
        model = PPO.load(str(task["model_path"]), device="cpu")
        r = evaluate_grid_ppo_episode(model, rp, seed, cfg, specs, warmup_s=300, total_s=3900,
                                      tripinfo_file=ti, mode="retuned_grid")
    else:
        raise ValueError(f"Unknown kind: {kind}")

    r["controller"] = ctrl_label
    r["scenario"] = sc
    r["tripinfo_xml"] = str(Path(ti).relative_to(ROOT))
    return r


def run_actuated_tuning(cfg_path: Path, workers: int) -> tuple[float, float]:
    cfg = load_grid_config(cfg_path)
    val_dir = ROOT / "demand" / "chandigarh_3x2" / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    for sc in SCENARIOS:
        for s in VAL_SEEDS:
            rp = val_dir / f"{sc}_seed{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(cfg, sc, s, rp)
    grid = [(ext, gap) for ext in (1.5, 2.0, 2.5, 3.0) for gap in (2.5, 3.0, 3.5)]
    tasks = []
    for ext, gap in grid:
        for sc in SCENARIOS:
            for s in VAL_SEEDS:
                tasks.append({
                    "cfg_path": str(cfg_path),
                    "ctrl_label": f"act_e{ext}_g{gap}",
                    "kind": "actuated",
                    "ext_s": ext, "gap_s": gap,
                    "scenario": sc, "seed": s,
                    "route_path": str(val_dir / f"{sc}_seed{s}.rou.xml"),
                    "tripinfo_path": str(TRIPINFO_DIR / "tuning" / f"act_e{ext}_g{gap}_{sc}_s{s}.xml"),
                })
    print(f"[Actuated Tuning] Running {len(tasks)} val episodes ({len(grid)} configs) with {workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_eval_worker, t) for t in tasks]):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "actuated_tuning_val_runs.csv", index=False)
    summ = df.groupby("controller").agg(
        wait_s=("avg_waiting_time_s", "mean"),
        m_wait=("avg_waiting_time_s", lambda s: df.loc[s.index][df.loc[s.index, "scenario"] == "morning"]["avg_waiting_time_s"].mean()),
        tel=("teleports", "sum"),
        col=("collisions", "sum"),
        viol=("safety_violations", "sum"),
        collapsed=("collapsed", "sum"),
    ).reset_index()
    summ["qualified"] = (summ["tel"] == 0) & (summ["col"] == 0) & (summ["viol"] == 0) & (summ["collapsed"] == 0)
    summ = summ.sort_values(["qualified", "wait_s"], ascending=[False, True])
    summ.to_csv(OUT_DIR / "actuated_tuning_val_summary.csv", index=False)
    print(summ.round(2).to_string(index=False), flush=True)
    best_lbl = str(summ.iloc[0]["controller"])
    parts = best_lbl.split("_")
    best_ext = float(parts[1][1:])
    best_gap = float(parts[2][1:])
    print(f"[Actuated Tuning] Selected ext={best_ext}s, gap={best_gap}s", flush=True)
    return best_ext, best_gap


def run_eval_all(cfg_path: Path, workers: int, act_ext: float, act_gap: float, include_retuned: bool) -> pd.DataFrame:
    cfg = load_grid_config(cfg_path)
    EVAL_DEMAND_DIR.mkdir(parents=True, exist_ok=True)
    for sc in SCENARIOS:
        for s in EVAL_SEEDS:
            rp = EVAL_DEMAND_DIR / f"{sc}_seed{s}.rou.xml"
            if not rp.exists():
                generate_scenario_file(cfg, sc, s, rp)

    specs_list: list[tuple[str, str, str | None]] = [
        ("fixed_time_webster", "fixed_time", None),
        ("actuated_dual_ring", "actuated", None),
        ("coordinated_actuated", "coordinated_actuated", None),
        ("frozen_stage_d_v2_zeroshot", "frozen_v2_zeroshot", None),
    ]
    if include_retuned:
        sel_csv = OUT_DIR / "stage_d_grid" / "seed_selection_summary.csv"
        if sel_csv.exists():
            sdf = pd.read_csv(sel_csv)
            for row in sdf.itertuples(index=False):
                if str(row.status) == "QUALIFIED":
                    specs_list.append((f"retuned_stage_d_s{int(row.train_seed)}", "retuned_grid_ppo", str(row.best_path)))

    tasks = []
    for lbl, kind, mpath in specs_list:
        for sc in SCENARIOS:
            for s in EVAL_SEEDS:
                tasks.append({
                    "cfg_path": str(cfg_path),
                    "ctrl_label": lbl,
                    "kind": kind,
                    "model_path": mpath,
                    "ext_s": act_ext, "gap_s": act_gap,
                    "scenario": sc, "seed": s,
                    "route_path": str(EVAL_DEMAND_DIR / f"{sc}_seed{s}.rou.xml"),
                    "tripinfo_path": str(TRIPINFO_DIR / "eval" / f"{lbl}_{sc}_s{s}.xml"),
                })

    print(f"[Eval] Running {len(tasks)} episodes across {len(specs_list)} controllers with {workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_eval_worker, t) for t in tasks]), 1):
            r = fut.result()
            rows.append(r)
            if i % 30 == 0 or i == len(tasks) or r["disqualified"]:
                print(
                    f"  [{i:3d}/{len(tasks)}] {r['controller']:28s} | {r['scenario']:7s} | s={r['seed']} | "
                    f"wait={r['avg_waiting_time_s']:5.2f}s | tel={r['teleports']} | col={r['collisions']} | "
                    f"viol={r['safety_violations']} | collapse={r['collapsed']}",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / ("stage2_full_eval_runs.csv" if include_retuned else "stage2_baselines_and_zeroshot_runs.csv")
    df.to_csv(out_csv, index=False)

    g = df.groupby(["controller", "scenario"]).agg(
        wait_mean=("avg_waiting_time_s", "mean"),
        wait_std=("avg_waiting_time_s", "std"),
        travel_mean=("avg_travel_time_s", "mean"),
        maxw_mean=("max_waiting_time_s", "mean"),
        maxw_worst=("max_waiting_time_s", "max"),
        tput_h=("throughput_per_hour", "mean"),
        tel=("teleports", "sum"),
        col=("collisions", "sum"),
        viol=("safety_violations", "sum"),
        collapsed=("collapsed", "sum"),
        disq=("disqualified", "sum"),
    ).reset_index()
    g.to_csv(OUT_DIR / ("stage2_full_eval_summary.csv" if include_retuned else "stage2_baselines_and_zeroshot_summary.csv"), index=False)
    print("\n=== STAGE 2 EVAL SUMMARY (10 brand-new eval seeds x 3 scenarios) ===")
    print(g.round(2).to_string(index=False), flush=True)

    # Paired vs actuated_dual_ring
    act = df[df["controller"] == "actuated_dual_ring"]
    p_rows = []
    for ctrl in sorted(df["controller"].unique()):
        if ctrl == "actuated_dual_ring":
            continue
        sub = df[df["controller"] == ctrl]
        m = sub.merge(act[["scenario", "seed", "avg_waiting_time_s", "teleports", "collisions"]], on=["scenario", "seed"], suffixes=("_c", "_a"))
        for sc, sg in list(m.groupby("scenario")) + [("ALL", m)]:
            dw = sg["avg_waiting_time_s_c"] - sg["avg_waiting_time_s_a"]
            ref = float(sg["avg_waiting_time_s_a"].mean())
            p_rows.append({
                "controller": ctrl,
                "scenario": sc,
                "n": len(sg),
                "cand_wait_s": round(float(sg["avg_waiting_time_s_c"].mean()), 2),
                "act_wait_s": round(ref, 2),
                "diff_s": round(float(dw.mean()), 2),
                "pct": round(100.0 * float(dw.mean()) / ref, 2),
                "wins": f"{int((dw < 0).sum())}/{len(sg)}",
                "cand_tel": int(sg["teleports_c"].sum()),
                "cand_col": int(sg["collisions_c"].sum()),
            })
    pdf = pd.DataFrame(p_rows)
    pdf.to_csv(OUT_DIR / ("stage2_full_paired_vs_actuated.csv" if include_retuned else "stage2_zeroshot_paired_vs_actuated.csv"), index=False)
    print("\n=== PAIRED VS RETUNED ACTUATED DUAL-RING ===")
    print(pdf.to_string(index=False), flush=True)

    if include_retuned:
        make_stage2_chart(g, OUT_DIR / "stage2_comparison.png")
    return df


def make_stage2_chart(g: pd.DataFrame, out_path: Path) -> None:
    ctrls = [c for c in g["controller"].unique()]
    sc_order = ["morning", "evening", "offpeak"]
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    x = np.arange(len(sc_order))
    w = 0.82 / max(1, len(ctrls))
    for i, c in enumerate(ctrls):
        vals = [float(g[(g["controller"] == c) & (g["scenario"] == s)]["wait_mean"].iloc[0]) for s in sc_order]
        ax.bar(x + (i - (len(ctrls) - 1) / 2.0) * w, vals, width=w, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels([s.title() for s in sc_order], fontsize=10)
    ax.set_ylabel("Avg Waiting Time (s)")
    ax.set_title("Stage 2 — Chandigarh-Style 3×2 Grid (10 Fresh Eval Seeds, Real Geometry, Synthetic Demand)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "chandigarh_3x2.toml"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--tune-actuated", action="store_true")
    parser.add_argument("--eval-baselines", action="store_true")
    parser.add_argument("--eval-all", action="store_true")
    parser.add_argument("--act-ext", type=float, default=2.0)
    parser.add_argument("--act-gap", type=float, default=3.0)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    w = max(1, min(10, int(args.workers)))
    if args.sweep:
        run_demand_sweep(cfg_path, w)
    if args.tune_actuated:
        run_actuated_tuning(cfg_path, w)
    if args.eval_baselines:
        run_eval_all(cfg_path, w, args.act_ext, args.act_gap, include_retuned=False)
    if args.eval_all:
        run_eval_all(cfg_path, w, args.act_ext, args.act_gap, include_retuned=True)


if __name__ == "__main__":
    main()
