"""Tiny pandas-only offline loader & verification helper for GridSmith-Bench v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def resolve_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    here = Path(__file__).resolve().parent
    return here.parent if (here.parent / "results" / "runs.csv").exists() else Path(".")


def load_runs(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "runs.csv")


def load_paired_comparisons(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "paired_comparisons.csv")


def load_safety_audit(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "safety_audit.csv")


def load_seed_registry(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "seed_registry.csv")


def load_claims(root: str | Path | None = None) -> dict[str, Any]:
    return json.loads((resolve_root(root) / "results" / "claims.json").read_text(encoding="utf-8"))


def check_headlines(root: str | Path | None = None) -> pd.DataFrame:
    """Reproduce headline numbers from runs.csv & paired_comparisons.csv vs claims.json."""
    rp = resolve_root(root)
    runs = load_runs(rp)
    claims = load_claims(rp)
    checks: list[dict[str, Any]] = []

    def add(name: str, reproduced: float, published: float, tol: float = 0.02) -> None:
        ok = abs(reproduced - published) <= tol
        checks.append({
            "check": name,
            "reproduced": round(float(reproduced), 4),
            "published": round(float(published), 4),
            "abs_diff": round(abs(float(reproduced) - float(published)), 4),
            "match": bool(ok),
        })

    # 1. Crossings 24 h (Round 5 parity paired set: 2270113, 2272217, 2274319)
    x_ft = runs[(runs.test_round == "v6_parity_24h") & (runs.controller == "dr_ft_optA_only")]["backlog_inclusive_delay_s"].mean()
    x_ad_def = runs[(runs.test_round == "v6_parity_24h") & (runs.controller == "bb_opt_optA_only")]["backlog_inclusive_delay_s"].mean()
    x_ad_safe = runs[(runs.test_round == "v6_parity_24h") & (runs.controller == "bb_opt_optA_m6_180")]["backlog_inclusive_delay_s"].mean()
    x24_def_pub = next(r for r in claims["crossings_table"] if "optA_only default" in r["label"])
    x24_safe_pub = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    add("crossings_24h_ft_s", x_ft, x24_safe_pub["dr_ft_s"])
    add("crossings_24h_oac_default_s", x_ad_def, x24_def_pub["adaptive_s"])
    add("crossings_24h_oac_safe_s", x_ad_safe, x24_safe_pub["adaptive_s"])

    # 2. Roundabouts 24 h (Round 1 v8.1)
    rb_ft = runs[(runs.test_round == "round1_v81_24h") & (runs.controller == "ft_best_val")]["backlog_inclusive_delay_s"].mean()
    rb_ad = runs[(runs.test_round == "round1_v81_24h") & (runs.controller == "bb_opt_v81")]["backlog_inclusive_delay_s"].mean()
    rb24_pub = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    add("roundabouts_r1_24h_ft_s", rb_ft, rb24_pub["ft_s"])
    add("roundabouts_r1_24h_v81_s", rb_ad, rb24_pub["adaptive_s"])

    # 3. Roundabouts Round 2 check (v8.1 frozen on 5 fresh v9 days)
    r2_ft = runs[(runs.test_round == "round2_v9_24h") & (runs.controller == "ft_best_val_v9")]["backlog_inclusive_delay_s"].mean()
    r2_v81 = runs[(runs.test_round == "round2_v9_24h") & (runs.controller == "bb_opt_v81_ref")]["backlog_inclusive_delay_s"].mean()
    r2_pub = claims["roundabout_test_rounds"]["round2_v81_check"]
    add("roundabouts_r2_check_5d_ft_s", r2_ft, r2_pub["ft_s"])
    add("roundabouts_r2_check_5d_v81_s", r2_v81, r2_pub["v81_s"])

    # 4. Roundabouts Round 1 per-scenario (Morning / Evening / Off-peak)
    for sc, lbl_key in (("morning", "Normal Morning"), ("evening", "Normal Evening"), ("offpeak", "Normal Off-Peak")):
        pub = next(r for r in claims["roundabouts_table"] if lbl_key in r["label"])
        rep_ft = runs[(runs.test_round == "round1_v81") & (runs.scenario == f"normal_{sc}") & (runs.controller == "ft_best_val")]["backlog_inclusive_delay_s"].mean()
        rep_ad = runs[(runs.test_round == "round1_v81") & (runs.scenario == f"normal_{sc}") & (runs.controller == "bb_opt_v81")]["backlog_inclusive_delay_s"].mean()
        add(f"roundabouts_r1_{sc}_ft_s", rep_ft, pub["ft_s"])
        add(f"roundabouts_r1_{sc}_v81_s", rep_ad, pub["adaptive_s"])

    # 5. RL study E4 unseen 60 x 1 h runs
    e4 = runs[runs.test_round == "v7_e4_unseen"]
    rl_pub = claims["rl_study"]["e4_generalisation"]["overall_60_1h_rl_vs"]["bb_opt_mix"]
    rl_m = e4[e4.controller.str.startswith("rl_randmix_")]["backlog_inclusive_delay_s"].mean()
    bb_m = e4[e4.controller == "bb_opt_mix"]["backlog_inclusive_delay_s"].mean()
    add("rl_e4_60x1h_bb_opt_mix_s", bb_m, rl_pub["ref_mean_s"])
    add("rl_e4_60x1h_rl_3seed_s", rl_m, rl_pub["rl_mean_s"])

    return pd.DataFrame(checks)
