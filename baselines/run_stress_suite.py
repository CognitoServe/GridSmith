"""Corridor stress-test suite for all baselines and qualified C1 dual-ring models on validation seeds."""

import argparse
import copy
import os
import random
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.eval_stage_a import evaluate_ppo_episode
from baselines.run_baselines import build_summary, evaluate_run, load_phase_state_map
from demand.generate_demand import build_turn_map, generate_scenario_file, sample_vehicle_route
from envs.safe_env import load_config, load_network_foes, resolve_exp_run_dir

STRESS_ORDER = [
    "plus_20pct",
    "plus_35pct",
    "surge_15min",
    "lane_blocked_15min",
    "right_25pct",
]
STRESS_LABELS = {
    "plus_20pct": "+20% Demand",
    "plus_35pct": "+35% Demand",
    "surge_15min": "15m Main Surge",
    "lane_blocked_15min": "15m Lane Block",
    "right_25pct": "25% Right Turns",
}


def build_surge_route_file(
    base_route_path: Path,
    cfg: dict,
    seed: int,
    out_path: Path,
    extra_ew_veh_per_h: float,
    surge_start_s: int,
    surge_end_s: int,
) -> int:
    """Append Poisson eastbound main-road surge vehicles in [surge_start_s, surge_end_s) and sort by depart."""
    tree = ET.parse(base_route_path)
    root = tree.getroot()
    j_ids = list(cfg["network"]["junction_ids"])
    turn_map = build_turn_map(j_ids)
    turn_probs = cfg["demand"]["turn_probs"]
    turn_weights = [float(turn_probs["straight"]), float(turn_probs["left"]), float(turn_probs["right"])]
    rng = random.Random(int(seed) + 99001)
    dummy_counts = {"straight": 0, "left": 0, "right": 0}
    rate_s = max(0.0, float(extra_ew_veh_per_h)) / 3600.0
    t = float(surge_start_s)
    added = 0
    while rate_s > 0.0:
        t += rng.expovariate(rate_s)
        if t >= float(surge_end_s):
            break
        edges = sample_vehicle_route(rng, "W", j_ids[0], set(j_ids), turn_map, turn_weights, dummy_counts)
        veh = ET.Element(
            "vehicle",
            id=f"surge_eb_s{seed}_{added:04d}",
            type="car",
            depart=f"{t:.2f}",
            departLane="best",
            departSpeed="max",
        )
        ET.SubElement(veh, "route", edges=" ".join(edges))
        root.append(veh)
        added += 1

    vtype_els = [el for el in list(root) if el.tag != "vehicle"]
    veh_els = sorted((el for el in list(root) if el.tag == "vehicle"), key=lambda e: float(e.attrib["depart"]))
    root[:] = vtype_els + veh_els
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="    ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return added


def prepare_stress_routes(cfg: dict, stress_dir: Path) -> dict[str, Path]:
    """Generate deterministic stress-scenario route directories for validation seeds."""
    ss_cfg = cfg["stress_suite"]
    scenario = str(ss_cfg["base_scenario"])
    seeds = [int(s) for s in ss_cfg["seeds"]]
    routes_root = stress_dir / "routes"
    base_val_dir = ROOT / cfg["training"]["stage_c1"]["val_demand_dir"]

    case_dirs: dict[str, Path] = {"lane_blocked_15min": base_val_dir}

    for case_name, scale_key in (("plus_20pct", "plus_20_scale"), ("plus_35pct", "plus_35_scale")):
        c_dir = routes_root / case_name
        c_cfg = copy.deepcopy(cfg)
        scale = float(ss_cfg[scale_key])
        sc_dict = c_cfg["demand"]["scenarios"][scenario]
        for k in ("ew_entry_vehs_per_hour", "we_entry_vehs_per_hour", "cross_arm_vehs_per_hour"):
            sc_dict[k] = round(float(sc_dict[k]) * scale)
        for seed in seeds:
            out_p = c_dir / f"{scenario}_seed{seed}.rou.xml"
            generate_scenario_file(c_cfg, scenario, seed, out_p)
        case_dirs[case_name] = c_dir

    r25_dir = routes_root / "right_25pct"
    r25_cfg = copy.deepcopy(cfg)
    r25_cfg["demand"]["turn_probs"] = dict(ss_cfg["right_turn_probs"])
    for seed in seeds:
        generate_scenario_file(r25_cfg, scenario, seed, r25_dir / f"{scenario}_seed{seed}.rou.xml")
    case_dirs["right_25pct"] = r25_dir

    surge_dir = routes_root / "surge_15min"
    for seed in seeds:
        base_r = base_val_dir / f"{scenario}_seed{seed}.rou.xml"
        build_surge_route_file(
            base_r,
            cfg,
            seed,
            surge_dir / f"{scenario}_seed{seed}.rou.xml",
            extra_ew_veh_per_h=float(ss_cfg["surge_extra_ew_veh_per_h"]),
            surge_start_s=int(ss_cfg["surge_start_s"]),
            surge_end_s=int(ss_cfg["surge_end_s"]),
        )
    case_dirs["surge_15min"] = surge_dir
    return case_dirs


def _resolve_qualified_c1_models(cfg: dict) -> list[tuple[int, str]]:
    """Return qualified C1 dual-ring (train_seed, best_checkpoint_path) pairs from selection summary."""
    c1_dir = ROOT / cfg["training"]["stage_c1_dr"]["results_dir"]
    sel_csv = c1_dir / "c1_seed_selection_summary.csv"
    found: list[tuple[int, str]] = []
    if sel_csv.exists():
        sdf = pd.read_csv(sel_csv)
        for row in sdf.itertuples(index=False):
            if str(row.status) == "QUALIFIED":
                t_seed = int(row.train_seed)
                best_ckpt = str(row.best_checkpoint)
                ckpt_p = resolve_exp_run_dir(cfg, "stage_c1_dr", train_seed=t_seed) / "checkpoints" / f"{best_ckpt}.zip"
                if ckpt_p.exists():
                    found.append((t_seed, str(ckpt_p)))
    return found


def _run_stress_task(task: tuple) -> dict:
    """Worker evaluating one (stress_case, controller_label, seed) episode."""
    case_name, ctrl_label, ctrl_kind, cd_flag, seed, route_dir_str, bn_cfg, c1_seed, ckpt_path = task
    cfg = load_config()
    scenario = str(cfg["stress_suite"]["base_scenario"])
    max_g = int(cfg["signal_timings"]["max_green"])
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(cfg["network"]["junction_ids"]))
    r_dir = Path(route_dir_str)

    if ctrl_kind == "stage_c1_dr":
        row, _ = evaluate_ppo_episode(
            ckpt_label="stress_best",
            ckpt_step=0,
            ckpt_path=ckpt_path,
            split_name="val_stress",
            scenario=scenario,
            seed=seed,
            route_dir=r_dir,
            cfg=cfg,
            foes=foes,
            phase_map=phase_map,
            collect_junction_stats=False,
            exp_name="stage_c1_dr",
            bottleneck_cfg=bn_cfg,
        )
        row["train_seed"] = int(c1_seed)
    else:
        row, _ = evaluate_run(
            ctrl_kind,
            scenario,
            seed,
            max_g,
            cfg,
            foes,
            phase_map=phase_map,
            collect_junction_stats=False,
            route_dir=r_dir,
            spillback_enabled_override=True,
            track_spillback_exposure=True,
            bottleneck_cfg=bn_cfg,
            countdown_enabled=bool(cd_flag),
        )
        row.pop("_movement_rows", None)
        row["train_seed"] = -1

    row["stress_case"] = case_name
    row["controller_label"] = ctrl_label
    return row


def build_stress_paired_vs_actuated(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-by-seed paired comparison against Actuated Dual-Ring inside each stress scenario."""
    act = df[df["controller_label"] == "actuated_dual_ring"].set_index(["stress_case", "seed"])
    rows: list[dict] = []
    for case_name in STRESS_ORDER:
        sub_c = df[df["stress_case"] == case_name]
        for lbl in sub_c["controller_label"].unique():
            if lbl == "actuated_dual_ring":
                continue
            c_sub = sub_c[sub_c["controller_label"] == lbl]
            wins, act_wins, diffs, res_diffs = 0, 0, [], []
            for r in c_sub.itertuples(index=False):
                k = (case_name, int(r.seed))
                if k not in act.index:
                    continue
                ra = act.loc[k]
                diff = float(r.avg_waiting_time_s) - float(ra["avg_waiting_time_s"])
                diffs.append(diff)
                res_diffs.append(
                    float(r.residual_queue_after_green_mean) - float(ra["residual_queue_after_green_mean"])
                )
                c_ok = (int(r.teleports) == 0) and (not bool(r.collapsed))
                a_ok = (int(ra["teleports"]) == 0) and (not bool(ra["collapsed"]))
                if c_ok and not a_ok:
                    wins += 1
                elif a_ok and not c_ok:
                    act_wins += 1
                elif c_ok and a_ok:
                    if diff < 0:
                        wins += 1
                    elif diff > 0:
                        act_wins += 1
            if diffs:
                rows.append(
                    {
                        "stress_case": case_name,
                        "controller_label": lbl,
                        "pairs": len(diffs),
                        "ctrl_wins": wins,
                        "actuated_wins": act_wins,
                        "wait_diff_minus_actuated_s": round(sum(diffs) / len(diffs), 2),
                        "resq_diff_minus_actuated": round(sum(res_diffs) / len(res_diffs), 3),
                        "ctrl_collapsed_runs": int(c_sub["collapsed"].sum()),
                        "ctrl_teleports_total": int(c_sub["teleports"].sum()),
                    }
                )
    return pd.DataFrame(rows)


def make_stress_chart(sum_df: pd.DataFrame, out_path: Path) -> None:
    """Render 2x5 chart across all 5 stress tests showing Avg Wait and Throughput % Demand."""
    series = [
        ("actuated_dual_ring", "Act DR (2/3)", "#2b83ba"),
        ("coordinated_fixed_time_cd", "CFT (CD)", "#e6550d"),
        ("scats_cd", "SCATS (CD)", "#54278f"),
        ("max_pressure", "MP (12s)", "#1b7837"),
        ("stage_c1_dr", "C1 DR (2 runs)", "#984ea3"),
        ("fixed_time", "FT (No CD)", "#737373"),
    ]
    xticks = ["Act", "CFT\nCD", "SCATS\nCD", "MP\n12s", "C1\nDR", "FT"]
    cases = [c for c in STRESS_ORDER if c in set(sum_df["stress_case"])]
    fig, axes = plt.subplots(2, len(cases), figsize=(3.6 * len(cases), 8.2), squeeze=False)
    for col_i, case_name in enumerate(cases):
        ax_w, ax_t = axes[0, col_i], axes[1, col_i]
        w_vals, w_errs, t_vals, t_errs, colors, col_flags = [], [], [], [], [], []
        for lbl, _leg, color in series:
            r = sum_df[(sum_df["stress_case"] == case_name) & (sum_df["controller_label"] == lbl)]
            if r.empty:
                w_vals.append(0.0); w_errs.append(0.0); t_vals.append(0.0); t_errs.append(0.0)
                col_flags.append(0)
            else:
                w_vals.append(float(r["avg_waiting_time_s_mean"].iloc[0]))
                w_errs.append(float(r["avg_waiting_time_s_std"].iloc[0]))
                t_vals.append(float(r["throughput_pct_demand_mean"].iloc[0]))
                t_errs.append(float(r["throughput_pct_demand_std"].iloc[0]))
                col_flags.append(int(r["collapsed_runs"].iloc[0]))
            colors.append(color)

        xs = list(range(len(series)))
        bw = ax_w.bar(xs, w_vals, 0.66, yerr=w_errs, capsize=2.5, color=colors, edgecolor="black", linewidth=0.5)
        for bar, cf in zip(bw, col_flags):
            if cf > 0:
                bar.set_hatch("//"); bar.set_edgecolor("#b2182b"); bar.set_linewidth(1.3)
        top_w = max([v + e for v, e in zip(w_vals, w_errs)] + [10.0])
        for xv, v, e, cf in zip(xs, w_vals, w_errs, col_flags):
            tag = f"{v:.0f}\n(C{cf})" if cf > 0 else f"{v:.0f}"
            ax_w.text(xv, v + e + 0.02 * top_w, tag, ha="center", va="bottom", fontsize=7.0)
        ax_w.set_ylim(0, 1.25 * top_w)
        ax_w.set_xticks(xs); ax_w.set_xticklabels(xticks, fontsize=7.2)
        if col_i == 0:
            ax_w.set_ylabel("Avg Waiting Time (s)")
        ax_w.set_title(STRESS_LABELS.get(case_name, case_name))
        ax_w.grid(axis="y", linestyle="--", alpha=0.4)

        bt = ax_t.bar(xs, t_vals, 0.66, yerr=t_errs, capsize=2.5, color=colors, edgecolor="black", linewidth=0.5)
        for bar, cf in zip(bt, col_flags):
            if cf > 0:
                bar.set_hatch("//"); bar.set_edgecolor("#b2182b"); bar.set_linewidth(1.3)
        ax_t.axhline(95.0, color="#b2182b", linestyle="--", linewidth=1.1)
        for xv, v, e in zip(xs, t_vals, t_errs):
            ax_t.text(xv, v + e + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax_t.set_ylim(60.0, 112.0)
        ax_t.set_xticks(xs); ax_t.set_xticklabels(xticks, fontsize=7.2)
        if col_i == 0:
            ax_t.set_ylabel("Throughput (% of Demand)")
        ax_t.set_title(f"{STRESS_LABELS.get(case_name, case_name)} Tput %")
        ax_t.grid(axis="y", linestyle="--", alpha=0.4)

    from matplotlib.patches import Patch
    handles = [Patch(facecolor=col, edgecolor="black", label=leg) for _, leg, col in series]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=8.3)
    fig.suptitle(
        "Morning Corridor Stress Tests (Val Seeds 501-905 | Hatched = Collapsed Runs <95% Tput or Growing Queue)",
        fontsize=12.0,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Prepare stress routes and run all baseline + C1 models across the 5 validation stress cases."""
    parser = argparse.ArgumentParser(description="Run corridor stress-test suite on validation seeds.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--cases", nargs="+", default=None, choices=STRESS_ORDER)
    parser.add_argument("--controllers", nargs="+", default=None, help="Subset of controller labels to run and merge.")
    args = parser.parse_args()

    cfg = load_config()
    ss_cfg = cfg["stress_suite"]
    out_dir = ROOT / ss_cfg["results_dir"]
    case_dirs = prepare_stress_routes(cfg, out_dir)
    seeds = args.seeds or [int(s) for s in ss_cfg["seeds"]]
    cases = args.cases or list(STRESS_ORDER)

    lane_bn = {
        "blocked_lane": str(ss_cfg["blocked_lane"]),
        "block_start_s": int(ss_cfg["block_start_s"]),
        "block_end_s": int(ss_cfg["block_end_s"]),
    }

    controllers: list[tuple[str, str, bool, int, str]] = [
        ("fixed_time", "fixed_time", False, -1, ""),
        ("coordinated_fixed_time", "coordinated_fixed_time", False, -1, ""),
        ("coordinated_fixed_time_cd", "coordinated_fixed_time", True, -1, ""),
        ("scats", "scats", False, -1, ""),
        ("scats_cd", "scats", True, -1, ""),
        ("max_pressure", "max_pressure", False, -1, ""),
        ("actuated_dual_ring", "actuated_dual_ring", False, -1, ""),
        ("coordinated_actuated", "coordinated_actuated", False, -1, ""),
    ]
    for c1_seed, ckpt_path in _resolve_qualified_c1_models(cfg):
        controllers.append(("stage_c1_dr", "stage_c1_dr", False, c1_seed, ckpt_path))
    if args.controllers:
        allowed = set(args.controllers)
        controllers = [c for c in controllers if c[0] in allowed]

    tasks = []
    for case_name in cases:
        r_dir = str(case_dirs[case_name])
        bn_cfg = lane_bn if case_name == "lane_blocked_15min" else None
        for ctrl_lbl, ctrl_kind, cd_flag, c1_seed, ckpt_path in controllers:
            for seed in seeds:
                tasks.append((case_name, ctrl_lbl, ctrl_kind, cd_flag, seed, r_dir, bn_cfg, c1_seed, ckpt_path))

    rows: list[dict] = []
    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = _run_stress_task(t)
            rows.append(r)
            st = " COL" if r["collapsed"] else ""
            print(f"{r['stress_case']:18s} | {r['controller_label']:25s} | s={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | tput={r['throughput_pct_demand']:5.1f}% | resQ={r['residual_queue_after_green_mean']:4.2f}({r['residual_queue_after_green_max']}) | tel={r['teleports']}{st}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_run_stress_task, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                st = " COL" if r["collapsed"] else ""
                print(f"{r['stress_case']:18s} | {r['controller_label']:25s} | s={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | tput={r['throughput_pct_demand']:5.1f}% | resQ={r['residual_queue_after_green_mean']:4.2f}({r['residual_queue_after_green_max']}) | tel={r['teleports']}{st}", flush=True)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = out_dir / "stress_runs.csv"
    if (args.controllers or args.cases or args.seeds) and runs_csv.exists():
        old_df = pd.read_csv(runs_csv)
        new_keys = set(zip(df["stress_case"], df["controller_label"], df["train_seed"], df["seed"]))
        keep = [
            (r.stress_case, r.controller_label, r.train_seed, r.seed) not in new_keys
            for r in old_df.itertuples(index=False)
        ]
        df = pd.concat([old_df[keep], df], ignore_index=True)
    df = df.sort_values(["stress_case", "controller_label", "train_seed", "seed"]).reset_index(drop=True)
    df.to_csv(runs_csv, index=False)

    agg_df = df.drop(columns=["controller"]).rename(columns={"controller_label": "controller"})
    sum_df = build_summary(agg_df, extra_group_cols=["stress_case"]).rename(columns={"controller": "controller_label"})
    sum_df.to_csv(out_dir / "stress_summary.csv", index=False)
    build_stress_paired_vs_actuated(df).to_csv(out_dir / "stress_paired_vs_actuated.csv", index=False)
    make_stress_chart(sum_df, out_dir / "stress_comparison.png")
    n_col = int(df["collapsed"].sum())
    n_tel = int(df["teleports"].sum())
    print(f"Saved stress suite ({len(df)} total rows, {n_col} collapsed, {n_tel} teleports) to {out_dir}")


if __name__ == "__main__":
    main()
