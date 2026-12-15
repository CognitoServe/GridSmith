"""Evaluate all baselines on the Item 2d slip-lane + 50% longer right-turn bay layout (val seeds)."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.run_baselines import build_summary, evaluate_run, load_phase_state_map
from baselines.run_stress_suite import prepare_stress_routes
from envs.safe_env import load_config, load_network_foes
from network.build_slip_right_layout import build_layout_network, translate_route_file

LAYOUT_SCENARIO_ORDER = ["morning", "evening", "offpeak", "right_25pct"]
LAYOUT_SCENARIO_LABELS = {
    "morning": "Morning",
    "evening": "Evening",
    "offpeak": "Off-Peak",
    "right_25pct": "Morning 25% R",
}


def prepare_layout_routes(base_cfg: dict, layout_cfg: dict, out_dir: Path) -> Path:
    """Translate validation demand routes (plus 25% right-turn stress) onto the slip-right layout."""
    routes_root = out_dir / "routes"
    j_ids = list(base_cfg["network"]["junction_ids"])
    seeds = [int(s) for s in layout_cfg["layout_slip_right"]["seeds"]]
    val_dir = ROOT / base_cfg["training"]["stage_c1"]["val_demand_dir"]

    for sc in layout_cfg["layout_slip_right"]["scenarios"]:
        for seed in seeds:
            src = val_dir / f"{sc}_seed{seed}.rou.xml"
            dst = routes_root / f"{sc}_seed{seed}.rou.xml"
            translate_route_file(src, dst, j_ids)

    stress_dir = ROOT / base_cfg["stress_suite"]["results_dir"]
    r25_src_dir = stress_dir / "routes" / "right_25pct"
    if not r25_src_dir.exists():
        r25_src_dir = prepare_stress_routes(base_cfg, stress_dir)["right_25pct"]
    for seed in seeds:
        src = r25_src_dir / f"morning_seed{seed}.rou.xml"
        dst = routes_root / f"right_25pct_seed{seed}.rou.xml"
        translate_route_file(src, dst, j_ids)
    return routes_root


def _run_layout_task(task: tuple) -> dict:
    """Worker running one baseline episode on synthetic_3j_slip_right with layout settings.toml."""
    ctrl_lbl, ctrl_kind, cd_flag, sc_key, seed, routes_dir_str, layout_cfg_path_str = task
    l_cfg_path = Path(layout_cfg_path_str)
    l_cfg = load_config(l_cfg_path)
    max_g = int(l_cfg["signal_timings"]["max_green"])
    foes = load_network_foes(ROOT / l_cfg["network"]["net_file"])
    tll_file = ROOT / l_cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
    phase_map = load_phase_state_map(tll_file, list(l_cfg["network"]["junction_ids"]))

    # Map synthetic key "right_25pct" -> source route prefix while using nominal morning fixed-time plan.
    r_dir = Path(routes_dir_str)
    src_route = r_dir / f"{sc_key}_seed{seed}.rou.xml"
    plan_sc = "morning" if sc_key == "right_25pct" else sc_key
    # evaluate_run resolves route as route_dir / "{scenario}_seed{seed}.rou.xml"; symlink/pass alias cleanly via temp or rename check
    alias_dir = r_dir / "_plan_aliases" / plan_sc
    alias_dir.mkdir(parents=True, exist_ok=True)
    alias_route = alias_dir / f"{plan_sc}_seed{seed}.rou.xml"
    if sc_key == "right_25pct":
        alias_route.write_text(src_route.read_text(encoding="utf-8"), encoding="utf-8")
        use_r_dir = alias_dir
    else:
        use_r_dir = r_dir

    row, _ = evaluate_run(
        ctrl_kind,
        plan_sc,
        seed,
        max_g,
        l_cfg,
        foes,
        phase_map=phase_map,
        collect_junction_stats=False,
        route_dir=use_r_dir,
        spillback_enabled_override=True,
        track_spillback_exposure=True,
        countdown_enabled=bool(cd_flag),
        config_path=l_cfg_path,
    )
    row.pop("_movement_rows", None)
    row["layout_scenario"] = sc_key
    row["controller_label"] = ctrl_lbl
    row["layout"] = "slip_right_150m"
    return row


def _load_canonical_reference(base_cfg: dict) -> pd.DataFrame:
    """Load canonical synthetic_3j baseline runs matching the 4 layout evaluation scenarios."""
    frames: list[pd.DataFrame] = []
    cd_csv = ROOT / base_cfg["startup_delay_study"]["results_dir"] / "countdown_runs.csv"
    sc_csv = ROOT / base_cfg["baselines"]["scats"]["results_dir"] / "scats_runs.csv"
    st_csv = ROOT / base_cfg["stress_suite"]["results_dir"] / "stress_runs.csv"

    for p, is_scats in ((cd_csv, False), (sc_csv, True)):
        if p.exists():
            d = pd.read_csv(p)
            d = d.copy()
            d["layout_scenario"] = d["scenario"]
            d["controller_label"] = [
                f"{r.controller}_cd" if bool(r.countdown_active) else str(r.controller)
                for r in d.itertuples(index=False)
            ]
            frames.append(d)

    if st_csv.exists():
        sd = pd.read_csv(st_csv)
        sd = sd[(sd["stress_case"] == "right_25pct") & (sd["controller_label"] != "stage_c1_dr")].copy()
        sd["layout_scenario"] = "right_25pct"
        frames.append(sd)

    if not frames:
        return pd.DataFrame()
    ref = pd.concat(frames, ignore_index=True)
    return ref.drop_duplicates(subset=["controller_label", "layout_scenario", "seed"])


def build_layout_comparison_table(layout_df: pd.DataFrame, canon_df: pd.DataFrame) -> pd.DataFrame:
    """Compare Slip-Lane + 150m Right-Bay layout seed-by-seed against canonical synthetic_3j."""
    if canon_df.empty:
        return pd.DataFrame()
    canon_idx = canon_df.set_index(["layout_scenario", "controller_label", "seed"])
    rows: list[dict] = []
    for sc in LAYOUT_SCENARIO_ORDER:
        sub_sc = layout_df[layout_df["layout_scenario"] == sc]
        for lbl in sub_sc["controller_label"].unique():
            sub_l = sub_sc[sub_sc["controller_label"] == lbl]
            w_diffs, tt_diffs, r_diffs, l_wins, c_wins = [], [], [], 0, 0
            canon_waits, canon_travels = [], []
            for r in sub_l.itertuples(index=False):
                k = (sc, lbl, int(r.seed))
                if k not in canon_idx.index:
                    continue
                rc = canon_idx.loc[k]
                wd = float(r.avg_waiting_time_s) - float(rc["avg_waiting_time_s"])
                td = float(r.avg_travel_time_s) - float(rc["avg_travel_time_s"])
                rd = float(r.residual_queue_after_green_mean) - float(rc["residual_queue_after_green_mean"])
                w_diffs.append(wd); tt_diffs.append(td); r_diffs.append(rd)
                canon_waits.append(float(rc["avg_waiting_time_s"]))
                canon_travels.append(float(rc["avg_travel_time_s"]))
                if wd < 0:
                    l_wins += 1
                elif wd > 0:
                    c_wins += 1
            if w_diffs:
                rows.append(
                    {
                        "layout_scenario": sc,
                        "controller_label": lbl,
                        "pairs": len(w_diffs),
                        "layout_wait_s": round(float(sub_l["avg_waiting_time_s"].mean()), 2),
                        "canon_wait_s": round(sum(canon_waits) / len(canon_waits), 2),
                        "wait_diff_layout_minus_canon_s": round(sum(w_diffs) / len(w_diffs), 2),
                        "layout_travel_s": round(float(sub_l["avg_travel_time_s"].mean()), 2),
                        "canon_travel_s": round(sum(canon_travels) / len(canon_travels), 2),
                        "travel_diff_layout_minus_canon_s": round(sum(tt_diffs) / len(tt_diffs), 2),
                        "layout_wins": l_wins,
                        "canon_wins": c_wins,
                        "resq_diff": round(sum(r_diffs) / len(r_diffs), 3),
                        "layout_collapsed": int(sub_l["collapsed"].sum()),
                        "layout_teleports": int(sub_l["teleports"].sum()),
                    }
                )
    return pd.DataFrame(rows)


def make_layout_comparison_chart(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Canonical synthetic_3j vs Free-Left Slip + 150m Right-Bay wait times across scenarios."""
    ctrls = [
        ("actuated_dual_ring", "Act DR"),
        ("coordinated_fixed_time_cd", "CFT (CD)"),
        ("scats_cd", "SCATS (CD)"),
        ("max_pressure", "MP (12s)"),
        ("scats", "SCATS"),
        ("coordinated_fixed_time", "CFT"),
        ("fixed_time", "FT"),
    ]
    present = set(comp_df["controller_label"])
    ctrls = [(k, lbl) for k, lbl in ctrls if k in present]
    scs = [s for s in LAYOUT_SCENARIO_ORDER if s in set(comp_df["layout_scenario"])]
    fig, axes = plt.subplots(1, len(scs), figsize=(4.2 * len(scs), 4.8), squeeze=False)
    for idx, sc in enumerate(scs):
        ax = axes[0, idx]
        sub = comp_df[comp_df["layout_scenario"] == sc].set_index("controller_label")
        xs = list(range(len(ctrls)))
        c_vals = [float(sub.loc[k, "canon_wait_s"]) if k in sub.index else 0.0 for k, _ in ctrls]
        l_vals = [float(sub.loc[k, "layout_wait_s"]) if k in sub.index else 0.0 for k, _ in ctrls]
        w = 0.36
        ax.bar([p - w / 2 for p in xs], c_vals, w, label="Canonical 3J", color="#bdbdbd", edgecolor="black", linewidth=0.5)
        ax.bar([p + w / 2 for p in xs], l_vals, w, label="Free-Left Slip + 150m Bay", color="#1b9e77", edgecolor="black", linewidth=0.5)
        top = max(c_vals + l_vals + [10.0])
        for p, cv, lv in zip(xs, c_vals, l_vals):
            ax.text(p - w / 2, cv + 0.015 * top, f"{cv:.1f}", ha="center", va="bottom", fontsize=6.8)
            ax.text(p + w / 2, lv + 0.015 * top, f"{lv:.1f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_ylim(0, 1.2 * top)
        ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in ctrls], fontsize=7.5, rotation=20)
        if idx == 0:
            ax.set_ylabel("Avg Waiting Time (s)")
        ax.set_title(LAYOUT_SCENARIO_LABELS.get(sc, sc))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=9.0)
    fig.suptitle("Road Layout Impact: Free-Left Slip Lanes + 50% Longer (150m) Right-Turn Bays vs Canonical (Val Seeds 501-905)", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Build layout network if needed, translate val routes, and evaluate all baseline controllers."""
    parser = argparse.ArgumentParser(description="Evaluate baselines on Slip-Lane + 150m Right-Bay layout.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--scenarios", nargs="+", default=None, choices=LAYOUT_SCENARIO_ORDER)
    args = parser.parse_args()

    base_cfg = load_config()
    _net_p, _tll_p, layout_cfg_path = build_layout_network(base_cfg)
    l_cfg = load_config(layout_cfg_path)
    out_dir = ROOT / l_cfg["layout_slip_right"]["results_dir"]
    routes_dir = prepare_layout_routes(base_cfg, l_cfg, out_dir)

    seeds = args.seeds or [int(s) for s in l_cfg["layout_slip_right"]["seeds"]]
    scenarios = args.scenarios or list(LAYOUT_SCENARIO_ORDER)
    controllers = [
        ("fixed_time", "fixed_time", False),
        ("coordinated_fixed_time", "coordinated_fixed_time", False),
        ("coordinated_fixed_time_cd", "coordinated_fixed_time", True),
        ("scats", "scats", False),
        ("scats_cd", "scats", True),
        ("max_pressure", "max_pressure", False),
        ("actuated_dual_ring", "actuated_dual_ring", False),
    ]
    tasks = [
        (lbl, kind, cd, sc, seed, str(routes_dir), str(layout_cfg_path))
        for sc in scenarios
        for lbl, kind, cd in controllers
        for seed in seeds
    ]

    rows: list[dict] = []
    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = _run_layout_task(t)
            rows.append(r)
            print(f"{r['layout_scenario']:11s} | {r['controller_label']:25s} | s={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | tput={r['throughput_pct_demand']:5.1f}% | resQ={r['residual_queue_after_green_mean']:4.2f}({r['residual_queue_after_green_max']}) | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_run_layout_task, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                print(f"{r['layout_scenario']:11s} | {r['controller_label']:25s} | s={r['seed']} | wait={r['avg_waiting_time_s']:5.1f}s | tput={r['throughput_pct_demand']:5.1f}% | resQ={r['residual_queue_after_green_mean']:4.2f}({r['residual_queue_after_green_max']}) | viol={r['safety_violations']} | tel={r['teleports']}", flush=True)

    df = pd.DataFrame(rows).sort_values(["layout_scenario", "controller_label", "seed"]).reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "layout_runs.csv", index=False)

    agg_df = df.drop(columns=["controller"]).rename(columns={"controller_label": "controller"})
    sum_df = build_summary(agg_df, extra_group_cols=["layout_scenario"]).rename(columns={"controller": "controller_label"})
    sum_df.to_csv(out_dir / "layout_summary.csv", index=False)

    canon_df = _load_canonical_reference(base_cfg)
    comp_df = build_layout_comparison_table(df, canon_df)
    comp_df.to_csv(out_dir / "layout_vs_canonical.csv", index=False)
    if not comp_df.empty:
        make_layout_comparison_chart(comp_df, out_dir / "layout_comparison.png")
    n_col = int(df["collapsed"].sum())
    n_tel = int(df["teleports"].sum())
    n_viol = int(df["safety_violations"].sum())
    print(f"Saved Item 2d layout evaluation ({len(df)} runs, {n_col} collapsed, {n_tel} teleports, {n_viol} viol) to {out_dir}")


if __name__ == "__main__":
    main()
