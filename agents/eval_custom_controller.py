"""Evaluate a custom (or built-in) roundabout controller on validation seeds vs ft_best_val.

Usage examples:
  python agents/eval_custom_controller.py --controller bb_opt_v81 --scenario offpeak --seeds v5_val_5
  python agents/eval_custom_controller.py --controller default_actuated --scenario morning --seeds v5_val_5
  python agents/eval_custom_controller.py --spec my_mod:make_controller --scenario morning --seeds v5_val_5,v8_rb_val_extra_5

Custom factory contract:
  make_controller(specs, scenario) -> controller object implementing .step_all(traci, vsc)
  (and ideally wrapping ActuatedRoundaboutController so all hard safety rules stay enforced).

STRICT RULES:
  - Validation seeds ONLY (refuses burned test seeds unless you explicitly pass --allow-non-val).
  - Never prints confidence intervals for n < 10 (prints per-seed values instead).
  - Evaluates with the exact same SUMO network, calibrated vehicles, RoundaboutSafetyAuditor,
    and backlog-inclusive delay metric as the GridSmith benchmark.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from agents.v5_part2_tune_baselines import compute_bl_delay
from agents.v81_reopt_and_stress import apply_v81_params, get_ft_best_val_plan
from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
BB81_PATH = ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json"
OUT_TMP = ROOT / "results" / "custom_eval"

VAL_SETS: dict[str, tuple[int, ...]] = {
    "v5_val_5": (1120113, 1122217, 1124319, 1126429, 1128531),
    "v8_rb_val_extra_5": (4110113, 4112217, 4114319, 4116429, 4118531),
    "v9_rb_val_5": (6110113, 6112217, 6114319, 6116429, 6118531),
}
ALL_VAL_SEEDS = {s for grp in VAL_SETS.values() for s in grp}


def resolve_seeds(spec: str, allow_non_val: bool) -> list[int]:
    seeds: list[int] = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok in VAL_SETS:
            seeds.extend(VAL_SETS[tok])
        else:
            seeds.append(int(tok))
    # Deduplicate preserving order
    seen: set[int] = set()
    uniq = [s for s in seeds if not (s in seen or seen.add(s))]
    if not allow_non_val:
        bad = [s for s in uniq if s not in ALL_VAL_SEEDS]
        if bad:
            raise ValueError(
                f"Refusing non-validation seeds {bad}. Use validation sets "
                f"({', '.join(VAL_SETS)}) or pass --allow-non-val for exploratory checks."
            )
    return uniq


def route_path_for(scenario: str, seed: int, cfg: dict[str, Any], duration_s: int) -> Path:
    candidates = [
        ROOT / "demand" / "v5_rb6" / "val" / f"{scenario}_s{seed}.rou.xml",
        ROOT / "demand" / "v5_rb6" / "v8_val_extra" / f"{scenario}_s{seed}.rou.xml",
        ROOT / "demand" / "v5_rb6" / "v9_val" / f"{scenario}_s{seed}.rou.xml",
    ]
    for c in candidates:
        if c.exists():
            return c
    sc_cfg = cfg["demand"]["scenarios"][scenario]
    out_p = OUT_TMP / "routes" / f"{scenario}_s{seed}_{duration_s}s.rou.xml"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    generate_rb6_route(
        out_p,
        seed=seed,
        art_nw_vph=float(sc_cfg["arterial_nw_vph"]),
        art_se_vph=float(sc_cfg["arterial_se_vph"]),
        cross_arm_vph=float(sc_cfg["cross_arm_vph"]),
        duration_s=duration_s,
    )
    return out_p


def make_candidate_controller(
    specs: dict[str, Any],
    scenario: str,
    controller: str,
    spec: str,
) -> Any:
    if spec:
        mod_name, fn_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, fn_name)
        return factory(specs, scenario)
    if controller == "bb_opt_v81":
        p = json.loads(BB81_PATH.read_text(encoding="utf-8"))[scenario]
        ctrl = ActuatedRoundaboutController(
            specs,
            cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(p["synchronized_pairs"]),
            rest_in_main=bool(p["rest_in_main"]),
        )
        apply_v81_params(ctrl, p)
        return ctrl
    if controller == "default_actuated":
        return ActuatedRoundaboutController(specs, cross_fairness_wait_s=60.0)
    raise ValueError(f"Unknown --controller {controller!r} (expected bb_opt_v81 or default_actuated, or pass --spec mod:fn)")


def make_ft_controller(specs: dict[str, Any], scenario: str) -> FixedTimeRoundaboutController:
    fp = get_ft_best_val_plan(scenario)
    return FixedTimeRoundaboutController(
        specs,
        {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
        {j: int(v) for j, v in fp["offsets_by_j"].items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a roundabout controller vs tuned fixed-time on validation seeds.")
    parser.add_argument("--network", choices=["roundabouts"], default="roundabouts")
    parser.add_argument("--scenario", choices=["morning", "evening", "offpeak"], default="offpeak")
    parser.add_argument("--controller", default="bb_opt_v81", help="Built-in candidate: bb_opt_v81 or default_actuated.")
    parser.add_argument("--spec", default="", help="Custom controller factory as module_name:function_name.")
    parser.add_argument("--seeds", default="v5_val_5", help="Comma-separated val set names or seed ints.")
    parser.add_argument("--allow-non-val", action="store_true", help="Allow seeds outside the roundabout validation sets.")
    parser.add_argument("--json-out", default="", help="Optional path to save summary JSON.")
    args = parser.parse_args()

    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    specs = parse_roundabout_specs(NET, META)
    seeds = resolve_seeds(args.seeds, allow_non_val=args.allow_non_val)
    label = args.spec if args.spec else args.controller
    OUT_TMP.mkdir(parents=True, exist_ok=True)
    xml_dir = OUT_TMP / "tmp_xml"
    xml_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for sd in seeds:
        rp = route_path_for(args.scenario, sd, cfg, duration_s=3900)
        for side, ctrl_name in (("ft", "ft_best_val"), ("cand", label)):
            ctrl = make_ft_controller(specs, args.scenario) if side == "ft" else make_candidate_controller(specs, args.scenario, args.controller, args.spec)
            ti = xml_dir / f"{args.scenario}_{side}_{sd}.xml"
            res = run_roundabout_episode(NET, rp, sd, ctrl, specs, tripinfo_file=ti)
            bl, _ = compute_bl_delay(ti, rp)
            ti.unlink(missing_ok=True)
            rows.append({
                "seed": sd,
                "side": side,
                "controller": ctrl_name,
                "bl_delay_s": round(float(bl), 4),
                "avg_wait_s": round(float(res["avg_waiting_time_s"]), 4),
                "collapsed": int(res["collapsed"]),
                "teleports": int(res["teleports"]),
                "collisions": int(res["collisions"]),
                "safety_violations": int(res["safety_violations"]),
                "bad_events": int(res["teleports"] + res["collisions"] + res["safety_violations"]),
            })

    df = pd.DataFrame(rows)
    ft_df = df[df["side"] == "ft"].sort_values("seed").reset_index(drop=True)
    cd_df = df[df["side"] == "cand"].sort_values("seed").reset_index(drop=True)
    merged = ft_df[["seed", "bl_delay_s", "avg_wait_s", "collapsed", "bad_events"]].merge(
        cd_df[["seed", "bl_delay_s", "avg_wait_s", "collapsed", "bad_events"]],
        on="seed",
        suffixes=("_ft", "_cand"),
    )
    merged["delta_s"] = merged["bl_delay_s_cand"] - merged["bl_delay_s_ft"]
    merged["pct"] = (merged["delta_s"] / merged["bl_delay_s_ft"]) * 100.0

    print(f"\nGridSmith Custom Evaluation | network={args.network} | scenario={args.scenario} | n={len(seeds)}")
    print(f"Baseline: ft_best_val (tuned fixed-time)  vs  Candidate: {label}")
    print("Note: simulation only (Chandigarh-style OSM geometry; synthetic demand, not real counts).\n")
    print(merged[["seed", "bl_delay_s_ft", "bl_delay_s_cand", "delta_s", "pct", "collapsed_cand", "bad_events_cand"]].to_string(index=False))

    ft_mean = float(merged["bl_delay_s_ft"].mean())
    cd_mean = float(merged["bl_delay_s_cand"].mean())
    ft_wait = float(merged["avg_wait_s_ft"].mean())
    cd_wait = float(merged["avg_wait_s_cand"].mean())
    delta = cd_mean - ft_mean
    pct = (delta / ft_mean) * 100.0
    wins = int((merged["delta_s"] < 0).sum())
    bad_tot = int(cd_df["bad_events"].sum())
    col_tot = int(cd_df["collapsed"].sum())

    print("\nSummary:")
    print(f"  ft_best_val mean: bl_delay_s={ft_mean:.2f} s  avg_wait_s={ft_wait:.2f} s  collapses={int(ft_df['collapsed'].sum())}  bad_events={int(ft_df['bad_events'].sum())}")
    print(f"  {label:12s} mean: bl_delay_s={cd_mean:.2f} s  avg_wait_s={cd_wait:.2f} s  collapses={col_tot}  bad_events={bad_tot}")
    print(f"  Paired diff:      {delta:+.2f} s ({pct:+.1f}%) | candidate wins: {wins}/{len(seeds)}")

    ci_out: dict[str, Any] | None = None
    if len(seeds) >= 10:
        ci_out = paired_bootstrap_ci(
            cd_df["bl_delay_s"].to_numpy(dtype=float),
            ft_df["bl_delay_s"].to_numpy(dtype=float),
        )
        print(
            f"  Paired 95% CI:    [{ci_out['ci95_lo_s']:+.2f}, {ci_out['ci95_hi_s']:+.2f}] s "
            f"([{ci_out['ci95_lo_pct']:+.1f}%, {ci_out['ci95_hi_pct']:+.1f}%])"
        )
    else:
        print(f"  Paired 95% CI:    suppressed (n={len(seeds)} < 10; inspect per-seed rows above)")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "network": args.network,
            "scenario": args.scenario,
            "baseline": "ft_best_val",
            "candidate": label,
            "n": len(seeds),
            "seeds": seeds,
            "ft_mean_bl_s": round(ft_mean, 4),
            "cand_mean_bl_s": round(cd_mean, 4),
            "delta_s": round(delta, 4),
            "pct_change": round(pct, 2),
            "wins": f"{wins}/{len(seeds)}",
            "cand_collapses": col_tot,
            "cand_bad_events": bad_tot,
            "ci95": ci_out,
            "per_seed": merged.to_dict(orient="records"),
        }, indent=2), encoding="utf-8")
        print(f"  Saved JSON:       {out_p}")


if __name__ == "__main__":
    main()
