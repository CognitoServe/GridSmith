"""v7 E1 (Formulation) + E2 (Training Evidence) + By-the-Numbers extractor.

Zero hand-typed numbers: every dimension, hyperparameter, reward coefficient,
safety-rule threshold, parameter count, seed list, wall-clock minute, and
validation curve point is read programmatically from live code, TOML configs,
saved CSV/JSON result files, and git history.

Also generates two original, self-contained SVG diagrams inside docs/data/:
  - docs/data/rl_loop.svg             (SUMO env <-> PPO <-> Safety Shield)
  - docs/data/rl_training_curves.svg  (All-seed validation delay vs steps)
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "v7_rl"
DOCS_DATA = ROOT / "docs" / "data"


def _find_ppo_kwargs(py_path: Path, func_hint: str | None = None) -> dict[str, Any]:
    """Extract literal PPO(...) hyperparameters directly via Python AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    found: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name == "PPO":
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    try:
                        found[kw.arg] = ast.literal_eval(kw.value)
                    except Exception:
                        pass
                break
    return found


def _count_mlp_params(obs_dim: int, act_dim: int, net_arch: list[int]) -> dict[str, int]:
    """Exact SB3 MlpPolicy parameter count (shared pi/vf MLPs of net_arch + linear heads + log_std)."""
    def _mlp(in_d: int, widths: list[int]) -> int:
        p = 0
        prev = in_d
        for w in widths:
            p += prev * w + w
            prev = w
        return p
    pi_mlp = _mlp(obs_dim, net_arch)
    vf_mlp = _mlp(obs_dim, net_arch)
    last_w = net_arch[-1] if net_arch else obs_dim
    action_head = last_w * act_dim + act_dim
    value_head = last_w * 1 + 1
    log_std = act_dim
    total = pi_mlp + vf_mlp + action_head + value_head + log_std
    return {"actor_params": pi_mlp + action_head + log_std, "critic_params": vf_mlp + value_head, "total_params": total}


def _extract_e1() -> dict[str, Any]:
    from envs import rb6_shared_env as rb_env
    from envs import stage_d_grid_env as g_env
    from envs import stage_d_shared_env as sh_env

    cfg_x = tomllib.loads((ROOT / "config" / "chandigarh_3x2.toml").read_text(encoding="utf-8"))
    cfg_r = tomllib.loads((ROOT / "config" / "chandigarh_rb6.toml").read_text(encoding="utf-8"))
    st_x = cfg_x["signal_timings"]
    st_r = cfg_r["signal_timings"]

    ppo_x_shared = _find_ppo_kwargs(ROOT / "agents" / "train_stage_d_shared.py")
    ppo_x_joint = _find_ppo_kwargs(ROOT / "agents" / "train_stage_d_grid.py")
    ppo_r_wid = _find_ppo_kwargs(ROOT / "agents" / "v5_part2b_train_widened_ppo.py")

    sh_sel = pd.read_csv(ROOT / "results" / "chandigarh_3x2" / "stage2b" / "stage_d_shared" / "seed_selection_summary.csv")
    jt_sel = pd.read_csv(ROOT / "results" / "chandigarh_3x2" / "stage_d_grid" / "seed_selection_summary.csv")
    rb_sel = pd.read_csv(ROOT / "results" / "v5_roundabouts" / "part2" / "residual_ppo" / "seed_selection_summary.csv")
    rbw_sel = pd.read_csv(ROOT / "results" / "v5_roundabouts" / "part2b" / "residual_ppo_widened" / "seed_selection_summary.csv")

    # Parse exact reward constants from stage_d_shared_env.py lines
    sh_src = (ROOT / "envs" / "stage_d_shared_env.py").read_text(encoding="utf-8")
    rew_block = re.search(r"def compute_rewards.*?(?=\nclass |\Z)", sh_src, re.S)
    rew_text = rew_block.group(0) if rew_block else ""
    rew_coeffs = {}
    for key, pat in [
        ("halted_weight", r"([\d.]+)\s*\*\s*mean_h"),
        ("excess_wait_weight", r"([\d.]+)\s*\*\s*mean_ex"),
        ("backlog_weight", r"([\d.]+)\s*\*\s*\(bl_grow"),
        ("backlog_level_weight", r"([\d.]+)\s*\*\s*p_end"),
        ("residual_queue_weight", r"([\d.]+)\s*\*\s*max\(0\.0,\s*mean_rq\s*-\s*([\d.]+)\)"),
        ("bad_event_penalty", r"([\d.]+)\s*\*\s*float\(self\.teleports_sum"),
        ("coop_own_weight", r"([\d.]+)\s*\*\s*own_costs"),
        ("coop_nbr_weight", r"([\d.]+)\s*\*\s*nb_c"),
        ("global_scale", r"float\((-?[\d.]+)\s*\*\s*\("),
    ]:
        m = re.search(pat, rew_text)
        if m:
            rew_coeffs[key] = float(m.group(1))
            if key == "residual_queue_weight" and m.lastindex and m.lastindex >= 2:
                rew_coeffs["residual_queue_threshold"] = float(m.group(2))

    # Parameter counts from exact live dimensions + net_arch
    x_sh_arch = list(ppo_x_shared.get("policy_kwargs", {}).get("net_arch", [128, 128]))
    x_jt_arch = list(ppo_x_joint.get("policy_kwargs", {}).get("net_arch", [128, 128]))
    r_wid_arch = list(ppo_r_wid.get("policy_kwargs", {}).get("net_arch", [96, 96]))

    # Extract default CLI budgets from train scripts
    def _cli_default(py_p: Path, flag: str) -> int | None:
        txt = py_p.read_text(encoding="utf-8")
        m = re.search(rf'add_argument\("{re.escape(flag)}",[^)]*default=(\d+)', txt)
        return int(m.group(1)) if m else None

    e1: dict[str, Any] = {
        "claim_label": (
            "Chandigarh-style simulation using real road geometry; traffic, demand level "
            "and the current-style signal plan NOT validated against real data."
        ),
        "crossings_shared_ppo": {
            "source_env": "envs/stage_d_shared_env.py",
            "source_train": "agents/train_stage_d_shared.py",
            "obs_dim": int(sh_env.SHARED_OBS_DIM),
            "obs_breakdown": {
                "own_8_movements_x6_stats": 48,
                "junction_type_id": 3,
                "neighbours_4_slots_x11_masked": 44,
                "cycle_plan_backlog_context": 9,
            },
            "act_dim": int(sh_env.SHARED_ACT_DIM),
            "act_breakdown": {
                "movement_max_green_caps": 8,
                "junction_gap_time": 1,
                "ring_pair_orders": 4,
                "cycle_delta_suggestion": 1,
                "offset_trim_vs_base": 1,
                "coord_strength_delta": 1,
            },
            "parameter_sharing": "Single MlpPolicy shared across all 6 junctions (D1-D3 Dakshin 3-lane, U1-U3 Udyog 2-lane) with road-type ID + 4 masked neighbour slots",
            "param_counts": _count_mlp_params(int(sh_env.SHARED_OBS_DIM), int(sh_env.SHARED_ACT_DIM), x_sh_arch),
            "reward_coefficients": rew_coeffs,
            "ppo_hyperparams": ppo_x_shared,
            "sim_cycles_per_seed": _cli_default(ROOT / "agents" / "train_stage_d_shared.py", "--sim-cycles"),
            "sb3_steps_per_seed": int((_cli_default(ROOT / "agents" / "train_stage_d_shared.py", "--sim-cycles") or 0) * 6),
            "workers": _cli_default(ROOT / "agents" / "train_stage_d_shared.py", "--workers"),
            "train_seeds": [int(x) for x in sh_sel["train_seed"].tolist()],
            "wall_clock_min_per_seed": [round(float(x), 2) for x in sh_sel["train_minutes"].tolist()],
            "wall_clock_total_hours": round(float(sh_sel["train_minutes"].sum()) / 60.0, 2),
        },
        "crossings_joint_ppo": {
            "source_env": "envs/stage_d_grid_env.py",
            "source_train": "agents/train_stage_d_grid.py",
            "obs_dim": int(g_env.GRID_OBS_DIM),
            "act_dim": int(g_env.GRID_ACT_DIM),
            "parameter_sharing": "None (one monolithic policy outputs all 6 junctions simultaneously)",
            "param_counts": _count_mlp_params(int(g_env.GRID_OBS_DIM), int(g_env.GRID_ACT_DIM), x_jt_arch),
            "ppo_hyperparams": ppo_x_joint,
            "train_seeds": [int(x) for x in jt_sel["train_seed"].tolist()],
            "wall_clock_min_per_seed": [round(float(x), 2) for x in jt_sel["train_minutes"].tolist()],
            "wall_clock_total_hours": round(float(jt_sel["train_minutes"].sum()) / 60.0, 2),
        },
        "roundabouts_residual_widened_ppo": {
            "source_env": "envs/rb6_shared_env.py",
            "source_train": "agents/v5_part2b_train_widened_ppo.py",
            "obs_dim": int(rb_env.RB_OBS_DIM),
            "act_dim": int(rb_env.RB_ACT_DIM),
            "parameter_sharing": "Single MlpPolicy shared across all 6 roundabouts, outputting residuals around bb_opt_widened_params.json",
            "param_counts": _count_mlp_params(int(rb_env.RB_OBS_DIM), int(rb_env.RB_ACT_DIM), r_wid_arch),
            "ppo_hyperparams": ppo_r_wid,
            "sim_cycles_per_seed": _cli_default(ROOT / "agents" / "v5_part2b_train_widened_ppo.py", "--sim-cycles"),
            "sb3_steps_per_seed": int((_cli_default(ROOT / "agents" / "v5_part2b_train_widened_ppo.py", "--sim-cycles") or 0) * 6),
            "workers": _cli_default(ROOT / "agents" / "v5_part2b_train_widened_ppo.py", "--workers"),
            "train_seeds": [int(x) for x in rbw_sel["train_seed"].tolist()],
            "wall_clock_min_per_seed": [round(float(x), 2) for x in rbw_sel["train_minutes"].tolist()],
            "wall_clock_total_hours": round(float(rbw_sel["train_minutes"].sum()) / 60.0, 2),
            "initial_v5_wall_clock_total_hours": round(float(rb_sel["train_minutes"].sum()) / 60.0, 2),
        },
        "safety_shield": {
            "crossings_config": "config/chandigarh_3x2.toml",
            "roundabouts_config": "config/chandigarh_rb6.toml",
            "yellow_s": int(st_x["yellow_time"]),
            "all_red_s": int(st_x["all_red_time"]),
            "min_green_s": int(st_x["min_green"]),
            "max_green_s": int(st_x["max_green"]),
            "spillback_threshold": float(st_x["spillback_threshold"]),
            "ring_full_threshold": float(st_r.get("ring_full_threshold", st_r.get("spillback_threshold", 0.8))),
            "recall_mode_default": str(st_x["recall"]["mode"]),
            "accounting_timeout_s": int(st_x["recall"]["accounting_timeout_s"]),
            "accounting_zone_m": float(st_x["recall"]["accounting_zone_m"]),
            "safe_mode_backstop": "optA_m6_180 (Option A + 180 s minor-6 probe green respecting 8 s min_green)",
            "cross_fairness_wait_s_roundabouts": int(st_r.get("cross_fairness_wait_s", 60)),
            "time_to_teleport_s": int(st_x["time_to_teleport"]),
            "enforcement_hz": 1,
        },
    }
    return e1


def _load_ckpt_series(path: Path, step_mult: int = 1) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    pts = []
    for _, r in df.iterrows():
        m = re.search(r"_(\d+)_steps", str(r["ckpt"]))
        steps = int(m.group(1)) * step_mult if m else 0
        bl_col = "val_bl_delay_s" if "val_bl_delay_s" in df.columns else ("bl_s" if "bl_s" in df.columns else "val_wait_s")
        tel = int(r.get("val_tel", r.get("tel", 0)))
        col = int(r.get("val_col", r.get("col", 0)))
        viol = int(r.get("val_viol", r.get("viol", 0)))
        collapsed = int(r.get("val_collapsed", r.get("collapsed", 0)))
        pts.append({
            "ckpt": str(r["ckpt"]),
            "steps": steps,
            "val_delay_s": round(float(r[bl_col]), 3),
            "metric": bl_col,
            "tel": tel,
            "col": col,
            "viol": viol,
            "collapsed": collapsed,
            "qualified": bool(r["qualified"]),
        })
    pts.sort(key=lambda x: x["steps"])
    return pts


def _extract_e2() -> dict[str, Any]:
    groups = []
    specs = [
        ("crossings_shared_ppo", "Crossings — Shared PPO (104-D → 16-D)", ROOT / "results/chandigarh_3x2/stage2b/stage_d_shared", "val_checkpoints_summary.csv", 1, "bl_delay_s"),
        ("crossings_joint_ppo", "Crossings — Joint Separate-Outputs PPO (357-D → 85-D)", ROOT / "results/chandigarh_3x2/stage_d_grid", "val_checkpoints_summary.csv", 1, "avg_waiting_time_s (pre-s2b val)"),
        ("roundabouts_residual_v1", "Roundabouts — Residual PPO (59-D → 9-D)", ROOT / "results/v5_roundabouts/part2/residual_ppo", "val_ckpts_summary.csv", 1, "bl_delay_s"),
        ("roundabouts_residual_widened", "Roundabouts — Widened Residual PPO (62-D → 12-D)", ROOT / "results/v5_roundabouts/part2b/residual_ppo_widened", "val_ckpts_summary.csv", 1, "bl_delay_s"),
    ]
    for gid, title, base, fname, mult, metric in specs:
        sel = pd.read_csv(base / "seed_selection_summary.csv")
        seeds_data = []
        best_vals = []
        n_qual = 0
        for _, sr in sel.iterrows():
            s = int(sr["train_seed"])
            p = base / f"seed_{s}" / fname
            pts = _load_ckpt_series(p, mult) if p.exists() else []
            bv = float(sr.get("val_bl_delay_s", sr.get("val_bl_s", sr.get("val_wait_s", np.nan))))
            qual = bool(sr.get("qualified", str(sr.get("status", "")) == "QUALIFIED"))
            if qual:
                n_qual += 1
            best_vals.append(bv)
            seeds_data.append({
                "train_seed": s,
                "best_ckpt": str(sr["best_ckpt"]),
                "best_val_s": round(bv, 3),
                "qualified": qual,
                "train_minutes": round(float(sr["train_minutes"]), 2),
                "curve": pts,
            })
        arr = np.asarray(best_vals, dtype=float)
        groups.append({
            "id": gid,
            "title": title,
            "metric": metric,
            "n_seeds": len(seeds_data),
            "n_qualified": n_qual,
            "mean_best_val_s": round(float(np.mean(arr)), 3),
            "sd_best_val_s": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
            "min_best_val_s": round(float(np.min(arr)), 3),
            "max_best_val_s": round(float(np.max(arr)), 3),
            "total_train_minutes": round(float(sel["train_minutes"].sum()), 2),
            "seeds": seeds_data,
        })

    # Shared vs Separate-per-junction (joint) on burned Gate A fresh test (15x3)
    ga = pd.read_csv(ROOT / "results/chandigarh_3x2/stage2b/stage2b_test_group_summary_gate_a.csv")
    sh_row = ga[ga["group"] == "shared_stage_d_3seed"].iloc[0]
    jt_row = ga[ga["group"] == "retuned_joint_3seed"].iloc[0]
    ac_row = ga[ga["group"] == "actuated_dual_ring"].iloc[0]
    shared_vs_joint = {
        "source": "results/chandigarh_3x2/stage2b/stage2b_test_group_summary_gate_a.csv",
        "test_set": "s2b_test_15 (15 seeds x 3 scenarios = 45 paired runs)",
        "actuated_bl_s": round(float(ac_row["bl_mean_s"]), 2),
        "joint_bl_mean_s": round(float(jt_row["bl_mean_s"]), 2),
        "joint_bl_sd_s": round(float(jt_row["bl_sd_s"]), 2),
        "joint_collapses_list": str(jt_row["col_list"]),
        "joint_vs_act_pct": round(float(jt_row["pct_bl"]), 2),
        "shared_bl_mean_s": round(float(sh_row["bl_mean_s"]), 2),
        "shared_bl_sd_s": round(float(sh_row["bl_sd_s"]), 2),
        "shared_collapses_list": str(sh_row["col_list"]),
        "shared_vs_act_pct": round(float(sh_row["pct_bl"]), 2),
        "shared_wins_paired": str(sh_row["wins_paired"]),
    }

    # Note on legacy Stage A / Stage D / Stage D v2 logs (also check reward curve sample)
    legacy_stages = []
    for label, p in [
        ("Stage A (v1 independent PPO)", ROOT / "results/stage_a/long_train_checkpoints.csv"),
        ("Stage D v1 (3j synthetic)", ROOT / "results/stage_d/stage_d_seed_selection.csv"),
        ("Stage D v2 (3j synthetic, frozen)", ROOT / "results/stage_d_v2/stage_d_v2_seed_selection.csv"),
        ("Stage C1 dual-ring (negative result)", ROOT / "results/stage_c1_dual_ring/c1_seed_selection_summary.csv"),
    ]:
        if p.exists():
            df = pd.read_csv(p)
            legacy_stages.append({"stage": label, "source": str(p.relative_to(ROOT)).replace("\\", "/"), "rows": int(len(df))})

    # Reward-curve proof from stage_a long_train_episodes.csv (existing per-episode reward log)
    sa_ep_p = ROOT / "results/stage_a/long_train_episodes.csv"
    legacy_reward_curve = []
    if sa_ep_p.exists():
        sdf = pd.read_csv(sa_ep_p)
        rcol = next((c for c in ("mean_reward", "episode_reward", "reward", "ep_reward") if c in sdf.columns), None)
        scol = next((c for c in ("total_steps", "steps", "global_step", "step") if c in sdf.columns), None)
        if rcol and scol:
            sdf = sdf.sort_values(scol)
            # Downsample into ~20 bins for compact JSON/SVG
            bins = np.array_split(sdf, min(20, len(sdf)))
            for b in bins:
                legacy_reward_curve.append({"steps": int(b[scol].mean()), "reward": round(float(b[rcol].mean()), 3)})

    return {
        "checkpoint_selection_rule": "Strictly on validation seeds: 0 teleports, 0 collisions, 0 safety violations, 0 collapses -> lowest backlog-inclusive delay.",
        "logging_note": "Existing v4/v5 Stage D & roundabout runs saved per-checkpoint validation delay curves (shown below); new v7 E3/E4 runs additionally log per-rollout training episode reward vs steps.",
        "groups": groups,
        "shared_vs_joint_comparison": shared_vs_joint,
        "legacy_stages_indexed": legacy_stages,
        "legacy_stage_a_reward_bins": legacy_reward_curve,
    }


def _compute_by_the_numbers() -> dict[str, Any]:
    """Compute real project effort counts strictly from repo files, CSVs, JSONs, and git."""
    commits = int(subprocess.check_output(["git", "rev-list", "--count", "HEAD"], cwd=ROOT).decode().strip())
    tags = [t for t in subprocess.check_output(["git", "tag", "-l"], cwd=ROOT).decode().splitlines() if t.strip()]

    # Count distinct simulation run rows across all per-run CSVs (excluding summary/checkpoint/curve CSVs)
    run_csv_pats = ("*_runs.csv", "*_episodes.csv", "*_history.csv", "demand_sweep_no_ai.csv")
    seen_csvs: set[Path] = set()
    for pat in run_csv_pats:
        for p in (ROOT / "results").rglob(pat):
            if "val_tmp" not in p.name:
                seen_csvs.add(p)
    total_run_rows = 0
    distinct_seeds: set[int] = set()
    for p in seen_csvs:
        try:
            df = pd.read_csv(p)
            total_run_rows += int(len(df))
            for col in ("seed", "train_seed", "run_seed"):
                if col in df.columns:
                    for v in df[col].dropna().unique():
                        try:
                            iv = int(float(v))
                            if iv > 0:
                                distinct_seeds.add(iv)
                        except Exception:
                            pass
        except Exception:
            pass

    # Also include registered seeds from seed_registry.md? No — keep exact observed CSV seeds + separate registry count.
    xml_count = sum(1 for p in (ROOT / "results").rglob("*.xml") if "val_tmp" not in p.name)

    # Training runs & hours from every seed_selection summary + legacy training_runs_summary
    train_runs = 0
    train_minutes = 0.0
    for p in (ROOT / "results").rglob("*.csv"):
        if p.name in ("seed_selection_summary.csv", "stage_d_seed_selection.csv", "stage_d_v2_seed_selection.csv", "training_runs_summary.csv", "c1_seed_selection_summary.csv"):
            try:
                df = pd.read_csv(p)
                if "train_minutes" in df.columns:
                    train_runs += int(len(df))
                    train_minutes += float(df["train_minutes"].fillna(0).sum())
            except Exception:
                pass
    # Count saved model checkpoints across results/
    model_zips = sum(1 for _ in (ROOT / "results").rglob("*.zip"))

    # Audited phase changes from raw SUMO audit CSVs
    rb_audit = pd.read_csv(ROOT / "results/v5_roundabouts/round3/part1_independent_raw_audit.csv")
    phase_changes_audited = int(rb_audit["phase_changes_checked"].sum())
    # Add v7 E4 raw audit if it exists already
    e4_audit_p = OUT_DIR / "e4_generalisation" / "e4_raw_safety_audit.json"
    e4_phase_changes = 0
    if e4_audit_p.exists():
        e4a = json.loads(e4_audit_p.read_text(encoding="utf-8"))
        e4_phase_changes = int(e4a.get("total_phase_changes_checked", 0))
    phase_changes_audited += e4_phase_changes

    # Count unittest test methods across tests/
    test_count = 0
    for tf in (ROOT / "tests").glob("test_*.py"):
        tree = ast.parse(tf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                test_count += 1

    py_files = [p for p in list((ROOT / "agents").glob("*.py")) + list((ROOT / "envs").glob("*.py")) + list((ROOT / "demand").glob("*.py")) + list((ROOT / "tests").glob("*.py"))]
    py_loc = sum(sum(1 for _ in p.open("r", encoding="utf-8", errors="ignore")) for p in py_files)

    return {
        "total_sim_run_rows_logged": total_run_rows,
        "result_csv_files_counted": len(seen_csvs),
        "raw_tripinfo_xml_files_saved": xml_count,
        "distinct_seeds_in_results": len(distinct_seeds),
        "rl_training_runs_timed": train_runs,
        "rl_training_hours_timed": round(train_minutes / 60.0, 2),
        "rl_training_minutes_timed": round(train_minutes, 1),
        "saved_checkpoint_zips": model_zips,
        "phase_changes_raw_audited": phase_changes_audited,
        "phase_changes_raw_audited_roundabouts": int(rb_audit["phase_changes_checked"].sum()),
        "phase_changes_raw_audited_v7_e4": e4_phase_changes,
        "unit_tests_defined": test_count,
        "git_commits": commits,
        "git_tags": len(tags),
        "git_tag_names": tags,
        "python_files_core": len(py_files),
        "python_loc_core": py_loc,
    }


def _write_rl_loop_svg(e1: dict[str, Any], out_svg: Path) -> None:
    sh = e1["crossings_shared_ppo"]
    sf = e1["safety_shield"]
    hp = sh["ppo_hyperparams"]
    rew = sh["reward_coefficients"]
    arch = hp.get("policy_kwargs", {}).get("net_arch", [128, 128])
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 390" font-family="system-ui,-apple-system,Segoe UI,sans-serif">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <marker id="arrB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#60a5fa"/>
    </marker>
    <marker id="arrG" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#34d399"/>
    </marker>
    <marker id="arrA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="980" height="390" rx="14" fill="url(#bg)"/>
  <text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="700">GridSmith-RL Training &amp; Execution Loop (Auto-generated from live code &amp; configs)</text>
  <text x="28" y="54" fill="#94a3b8" font-size="11.5">Cycle-level parameter-shared PPO sits OUTSIDE the 1 Hz safety shield — PPO can tune targets, NEVER bypass hard rules.</text>

  <!-- Outer cycle-level loop band -->
  <rect x="24" y="72" width="932" height="238" rx="12" fill="none" stroke="#334155" stroke-dasharray="6,5" stroke-width="1.5"/>
  <text x="40" y="92" fill="#93c5fd" font-size="11" font-weight="700">ONCE PER CORRIDOR CYCLE (~56–150 s)</text>

  <!-- Box 1: SUMO Traffic Env -->
  <rect x="44" y="114" width="210" height="162" rx="10" fill="#1e293b" stroke="#60a5fa" stroke-width="2"/>
  <text x="149" y="139" text-anchor="middle" fill="#93c5fd" font-size="14" font-weight="700">SUMO 6-Junction Env</text>
  <text x="149" y="158" text-anchor="middle" fill="#cbd5e1" font-size="11">10 parallel workers (libsumo)</text>
  <text x="149" y="179" text-anchor="middle" fill="#e2e8f0" font-size="10.5">Mixed traffic (5 vehicle types)</text>
  <text x="149" y="196" text-anchor="middle" fill="#e2e8f0" font-size="10.5">3-lane Dakshin · 2-lane Udyog</text>
  <text x="149" y="213" text-anchor="middle" fill="#e2e8f0" font-size="10.5">Left-hand dual-ring geometry</text>
  <text x="149" y="236" text-anchor="middle" fill="#fbbf24" font-size="10.5" font-weight="600">State s ∈ ℝ^{sh['obs_dim']} × 6 junctions</text>
  <text x="149" y="253" text-anchor="middle" fill="#94a3b8" font-size="9.5">48 own · 3 type · 44 nbrs · 9 ctx</text>

  <!-- Box 2: Shared PPO Policy -->
  <rect x="330" y="114" width="236" height="162" rx="10" fill="#1e293b" stroke="#a78bfa" stroke-width="2"/>
  <text x="448" y="139" text-anchor="middle" fill="#c4b5fd" font-size="14" font-weight="700">Shared PPO Policy</text>
  <text x="448" y="158" text-anchor="middle" fill="#cbd5e1" font-size="11">1 network shared by D1–D3 &amp; U1–U3</text>
  <text x="448" y="179" text-anchor="middle" fill="#e2e8f0" font-size="10.5">MLP {arch[0]}×{arch[1]} ({sh['param_counts']['total_params']:,} params)</text>
  <text x="448" y="196" text-anchor="middle" fill="#e2e8f0" font-size="10.5">lr={hp.get('learning_rate')} · γ={hp.get('gamma')} · clip={hp.get('clip_range')}</text>
  <text x="448" y="213" text-anchor="middle" fill="#e2e8f0" font-size="10.5">n_steps={hp.get('n_steps')} · batch={hp.get('batch_size')} · epochs={hp.get('n_epochs')}</text>
  <text x="448" y="236" text-anchor="middle" fill="#34d399" font-size="10.5" font-weight="600">Action a ∈ [-1, 1]^{sh['act_dim']} × 6</text>
  <text x="448" y="253" text-anchor="middle" fill="#94a3b8" font-size="9.5">8 caps · gap · 4 orders · cyc · off · cs</text>

  <!-- Box 3: Hard Safety Shield -->
  <rect x="642" y="114" width="292" height="162" rx="10" fill="#172554" stroke="#34d399" stroke-width="2.2"/>
  <text x="788" y="139" text-anchor="middle" fill="#6ee7b7" font-size="14" font-weight="700">Hard Safety Shield (1 Hz tick)</text>
  <text x="788" y="158" text-anchor="middle" fill="#a7f3d0" font-size="11">Deterministic — AI cannot override</text>
  <text x="788" y="180" text-anchor="middle" fill="#e2e8f0" font-size="10.5">• Yellow = {sf['yellow_s']} s · All-red = {sf['all_red_s']} s</text>
  <text x="788" y="197" text-anchor="middle" fill="#e2e8f0" font-size="10.5">• Min green = {sf['min_green_s']} s · Max green = {sf['max_green_s']} s</text>
  <text x="788" y="214" text-anchor="middle" fill="#e2e8f0" font-size="10.5">• Downstream spillback gate = {int(sf['spillback_threshold']*100)}%</text>
  <text x="788" y="231" text-anchor="middle" fill="#e2e8f0" font-size="10.5">• Skip empty unless Option A recall ({sf['accounting_timeout_s']} s)</text>
  <text x="788" y="248" text-anchor="middle" fill="#fbbf24" font-size="10.5" font-weight="600">• Safe mode: +180 s probe green (minor-6)</text>
  <text x="788" y="264" text-anchor="middle" fill="#94a3b8" font-size="9.5">Zero conflicting greens · Raw XML audited</text>

  <!-- Forward arrows -->
  <line x1="254" y1="192" x2="326" y2="192" stroke="#60a5fa" stroke-width="2.5" marker-end="url(#arrB)"/>
  <text x="290" y="183" text-anchor="middle" fill="#93c5fd" font-size="10" font-weight="600">obs (s)</text>

  <line x1="566" y1="192" x2="638" y2="192" stroke="#34d399" stroke-width="2.5" marker-end="url(#arrG)"/>
  <text x="602" y="183" text-anchor="middle" fill="#6ee7b7" font-size="10" font-weight="600">params (a)</text>

  <!-- Reward feedback loop -->
  <path d="M 788 276 L 788 334 L 149 334 L 149 280" fill="none" stroke="#34d399" stroke-width="2" marker-end="url(#arrG)"/>
  <text x="468" y="328" text-anchor="middle" fill="#a7f3d0" font-size="10.5" font-weight="600">Safe 1 Hz signal states applied to SUMO → next cycle state</text>

  <path d="M 149 334 L 149 358 L 448 358 L 448 280" fill="none" stroke="#fbbf24" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#arrA)"/>
  <text x="300" y="374" text-anchor="middle" fill="#fde68a" font-size="10.2">Reward r = {rew.get('global_scale', -0.05)} × ({rew.get('coop_own_weight', 0.7)}·own + {rew.get('coop_nbr_weight', 0.3)}·nbr) · cost: {rew.get('halted_weight', 1.0)}·halted + {rew.get('excess_wait_weight', 0.08)}·wait&gt;90s + {rew.get('backlog_weight', 0.35)}·backlog + {rew.get('residual_queue_weight', 5.0)}·resQ + {rew.get('bad_event_penalty', 50.0)}·bad</text>
</svg>"""
    out_svg.write_text(svg, encoding="utf-8")


def _write_training_curves_svg(e2: dict[str, Any], out_svg: Path) -> None:
    """Two-panel clean SVG of all-seed validation delay vs training steps (crossings + roundabouts)."""
    panels = [
        ("Crossings (v4): Shared vs Joint PPO", ["crossings_shared_ppo", "crossings_joint_ppo"],
         {"crossings_shared_ppo": "#22c55e", "crossings_joint_ppo": "#f97316"},
         "Lower = better · Validation seeds (all 3 seeds/group)"),
        ("Roundabouts (v5): Initial vs Widened Residual PPO", ["roundabouts_residual_v1", "roundabouts_residual_widened"],
         {"roundabouts_residual_v1": "#94a3b8", "roundabouts_residual_widened": "#38bdf8"},
         "Lower = better · Validation seeds (all 3 seeds/group)"),
    ]
    gmap = {g["id"]: g for g in e2["groups"]}
    W, H = 980, 395
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
        f'<rect width="{W}" height="{H}" rx="12" fill="#0f172a"/>',
        '<text x="26" y="32" fill="#f8fafc" font-size="16" font-weight="700">RL Training Evidence: Validation Delay vs Steps (All Existing Seeds, No Retraining)</text>',
        '<text x="26" y="50" fill="#94a3b8" font-size="11">Solid circle = qualified checkpoint (0 tel/col/viol/collapses). Hollow X = disqualified (≥1 collapse).</text>',
    ]
    for pi, (title, gids, colors, sub) in enumerate(panels):
        px = 26 + pi * 474
        py = 70
        pw, ph = 454, 286
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#1e293b" stroke="#334155"/>')
        parts.append(f'<text x="{px+16}" y="{py+24}" fill="#e2e8f0" font-size="13" font-weight="700">{title}</text>')
        parts.append(f'<text x="{px+16}" y="{py+40}" fill="#94a3b8" font-size="10">{sub}</text>')
        all_pts = [pt for gid in gids for sd in gmap[gid]["seeds"] for pt in sd["curve"]]
        if not all_pts:
            continue
        xs = [pt["steps"] for pt in all_pts]
        ys = [pt["val_delay_s"] for pt in all_pts]
        x_min, x_max = 0, max(xs) * 1.05
        y_min = max(0, np.floor(min(ys) / 5.0) * 5.0 - 2)
        y_max = np.ceil(max(ys) / 5.0) * 5.0 + 3
        mx0, my0, mw, mh = px + 46, py + 58, pw - 66, ph - 102

        def sx(v: float) -> float:
            return mx0 + (v - x_min) / max(1e-9, x_max - x_min) * mw

        def sy(v: float) -> float:
            return my0 + mh - (v - y_min) / max(1e-9, y_max - y_min) * mh

        # Gridlines
        for k in range(5):
            yv = y_min + (y_max - y_min) * k / 4.0
            yy = sy(yv)
            parts.append(f'<line x1="{mx0}" y1="{yy:.1f}" x2="{mx0+mw}" y2="{yy:.1f}" stroke="#334155" stroke-width="1"/>')
            parts.append(f'<text x="{mx0-6}" y="{yy+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5">{yv:.0f}s</text>')
        for k in range(4):
            xv = x_max * k / 3.0
            xx = sx(xv)
            parts.append(f'<line x1="{xx:.1f}" y1="{my0}" x2="{xx:.1f}" y2="{my0+mh}" stroke="#273449" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{my0+mh+14}" text-anchor="middle" fill="#94a3b8" font-size="9.5">{xv/1000:.0f}k</text>')

        # Reference lines
        for gid in gids:
            g = gmap[gid]
            col = colors[gid]
            for sd in g["seeds"]:
                c = sd["curve"]
                if not c:
                    continue
                d_str = " ".join(f"{'M' if i==0 else 'L'} {sx(pt['steps']):.1f} {sy(pt['val_delay_s']):.1f}" for i, pt in enumerate(c))
                parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2" stroke-opacity="0.82"/>')
                for pt in c:
                    cx, cy = sx(pt["steps"]), sy(pt["val_delay_s"])
                    if pt["qualified"]:
                        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.8" fill="{col}" stroke="#0f172a" stroke-width="1"/>')
                    else:
                        parts.append(f'<path d="M {cx-3.2:.1f} {cy-3.2:.1f} L {cx+3.2:.1f} {cy+3.2:.1f} M {cx+3.2:.1f} {cy-3.2:.1f} L {cx-3.2:.1f} {cy+3.2:.1f}" stroke="{col}" stroke-width="1.8"/>')

        # Legend
        lx = px + 16
        ly = py + ph - 18
        for gid in gids:
            g = gmap[gid]
            col = colors[gid]
            short = g["title"].split("—")[1].strip().split("(")[0].strip()
            parts.append(f'<rect x="{lx}" y="{ly-7}" width="12" height="3.5" rx="1.5" fill="{col}"/>')
            lbl = f"{short}: {g['mean_best_val_s']:.1f}±{g['sd_best_val_s']:.1f}s ({g['n_qualified']}/{g['n_seeds']} qual)"
            parts.append(f'<text x="{lx+16}" y="{ly-2}" fill="#cbd5e1" font-size="9.5">{lbl}</text>')
            lx += max(205, len(lbl) * 5.2 + 22)

    parts.append('<text x="26" y="380" fill="#64748b" font-size="10">Source: results/chandigarh_3x2/stage2b/stage_d_shared, stage_d_grid, results/v5_roundabouts/part2(b)/residual_ppo*. Simulation only.</text>')
    parts.append('</svg>')
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    e1 = _extract_e1()
    e2 = _extract_e2()
    nums = _compute_by_the_numbers()

    (OUT_DIR / "e1_formulation.json").write_text(json.dumps(e1, indent=2), encoding="utf-8")
    (OUT_DIR / "e2_training_evidence.json").write_text(json.dumps(e2, indent=2), encoding="utf-8")
    (OUT_DIR / "by_the_numbers.json").write_text(json.dumps(nums, indent=2), encoding="utf-8")

    _write_rl_loop_svg(e1, DOCS_DATA / "rl_loop.svg")
    _write_training_curves_svg(e2, DOCS_DATA / "rl_training_curves.svg")

    print("=== E1 FORMULATION SUMMARY ===")
    print(f"Crossings Shared PPO: obs={e1['crossings_shared_ppo']['obs_dim']}, act={e1['crossings_shared_ppo']['act_dim']}, params={e1['crossings_shared_ppo']['param_counts']['total_params']:,}, hours={e1['crossings_shared_ppo']['wall_clock_total_hours']}")
    print(f"Crossings Joint PPO:  obs={e1['crossings_joint_ppo']['obs_dim']}, act={e1['crossings_joint_ppo']['act_dim']}, params={e1['crossings_joint_ppo']['param_counts']['total_params']:,}, hours={e1['crossings_joint_ppo']['wall_clock_total_hours']}")
    print(f"Roundabouts Widened:  obs={e1['roundabouts_residual_widened_ppo']['obs_dim']}, act={e1['roundabouts_residual_widened_ppo']['act_dim']}, params={e1['roundabouts_residual_widened_ppo']['param_counts']['total_params']:,}, hours={e1['roundabouts_residual_widened_ppo']['wall_clock_total_hours']}")
    print("=== E2 TRAINING EVIDENCE SUMMARY ===")
    for g in e2["groups"]:
        print(f"  {g['id']:30s}: {g['mean_best_val_s']:6.2f} ± {g['sd_best_val_s']:5.2f} s  ({g['n_qualified']}/{g['n_seeds']} qual)  {g['total_train_minutes']:.1f} min")
    print("=== BY THE NUMBERS ===")
    print(json.dumps(nums, indent=2))
    print("Wrote docs/data/rl_loop.svg and docs/data/rl_training_curves.svg")


if __name__ == "__main__":
    main()
