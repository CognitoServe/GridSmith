"""Permanent regression test: recompute EVERY row of docs/data/claims.json from raw results/ CSVs & runs.csv.

Also verifies:
  - ZERO n < 10 rows in public docs/data/claims.json or dataset_release/.../claims.json carry raw ci95_s arrays.
  - dataset_release/.../results/claims.json is byte-equal as JSON to docs/data/claims.json.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"
REL_CLAIMS_PATH = ROOT / "dataset_release" / "gridsmith-bench-v1" / "results" / "claims.json"
RUNS_PATH = ROOT / "dataset_release" / "gridsmith-bench-v1" / "results" / "runs.csv"


def _stats_pair(b: np.ndarray, c: np.ndarray) -> tuple[float, float, float, float, str]:
    bm, cm = float(np.mean(b)), float(np.mean(c))
    pct = (cm - bm) / bm * 100.0
    wins = f"{int(np.sum(c < b))}/{len(b)}"
    return bm, cm, cm - bm, pct, wins


def _collect_n_under_10_cis(obj: Any, path: str = "claims", out: list[str] | None = None) -> list[str]:
    if out is None:
        out = []
    if isinstance(obj, dict):
        n_val = obj.get("n")
        if n_val is None:
            n_val = obj.get("n_seeds")
        if n_val is None:
            n_val = obj.get("day_24h_n")
        if n_val is None and isinstance(obj.get("label"), str):
            m = re.search(r"n=(\d+)", obj["label"])
            if m:
                n_val = int(m.group(1))
        if "ci95_s" in obj and obj["ci95_s"] is not None and n_val is not None and int(n_val) < 10:
            out.append(f"{path}.ci95_s (n={n_val})")
        for k, v in obj.items():
            _collect_n_under_10_cis(v, f"{path}.{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _collect_n_under_10_cis(v, f"{path}[{i}]", out)
    return out


class TestClaimsRecompute(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
        cls.runs = pd.read_csv(RUNS_PATH)

    def test_no_raw_ci95_for_n_under_10_in_public_claims(self) -> None:
        hits_docs = _collect_n_under_10_cis(self.claims)
        self.assertEqual(hits_docs, [], f"Found raw n<10 ci95_s in docs/data/claims.json: {hits_docs}")
        rel_claims = json.loads(REL_CLAIMS_PATH.read_text(encoding="utf-8"))
        hits_rel = _collect_n_under_10_cis(rel_claims)
        self.assertEqual(hits_rel, [], f"Found raw n<10 ci95_s in dataset_release claims.json: {hits_rel}")
        self.assertEqual(self.claims, rel_claims, "docs/data/claims.json and dataset_release claims.json differ")

    def test_crossings_table_matches_raw_csvs_and_runs_csv(self) -> None:
        p1 = pd.read_csv(ROOT / "results/v6_round5/dr_ft_parity_runs.csv")
        p24 = pd.read_csv(ROOT / "results/v6_round5/dr_ft_parity_24h.csv")
        cases = [
            (0, p24[p24.controller == "dr_ft"], p24[(p24.controller == "bb_opt") & (p24.safety_mode == "optA_only")]),
            (1, p24[p24.controller == "dr_ft"], p24[(p24.controller == "bb_opt") & (p24.safety_mode == "optA_m6_180")]),
        ]
        for idx, tag in [(2, "normal_morning"), (3, "normal_evening"), (4, "normal_offpeak"), (5, "mm_rand25_morning"), (6, "mm_rand25_evening")]:
            sub = p1[p1.tag == tag]
            cases.append((idx, sub[sub.controller == "dr_ft"], sub[(sub.controller == "bb_opt") & (sub.safety_mode == "optA_m6_180")]))

        for idx, df_b, df_c in cases:
            row = self.claims["crossings_table"][idx]
            cols = ["seed", "bl_delay_s", "teleports", "collisions", "safety_violations"] + (["collapsed"] if "collapsed" in df_c.columns else [])
            m = pd.merge(df_b[["seed", "bl_delay_s"]], df_c[cols], on="seed", suffixes=("_b", "_c"))
            bm, cm, _dl, pct, wins = _stats_pair(m["bl_delay_s_b"].values, m["bl_delay_s_c"].values)
            bad = int(m["teleports"].fillna(0).sum() + m["collisions"].fillna(0).sum() + m["safety_violations"].fillna(0).sum() + (m["collapsed"].fillna(0).sum() if "collapsed" in m.columns else 0))
            self.assertAlmostEqual(row["dr_ft_s"], bm, delta=0.01, msg=row["label"])
            self.assertAlmostEqual(row["adaptive_s"], cm, delta=0.01, msg=row["label"])
            self.assertAlmostEqual(row["pct_change"], pct, delta=0.02, msg=row["label"])
            self.assertEqual(row["wins"], wins, msg=row["label"])
            self.assertEqual(row["bad"], bad, msg=row["label"])
            if bad > 0:
                self.assertEqual(row["verdict"], "disqualified (bad events)", msg=row["label"])

    def test_demand_sweep_matches_summary_csv(self) -> None:
        sw = pd.read_csv(ROOT / "results/v6_round5/demand_sweep_summary.csv")
        for r in self.claims["demand_sweep"]:
            sr = sw[sw.scale == r["scale"]].iloc[0]
            self.assertEqual(r["dr_ft_cyc_s"], int(sr["dr_ft_cyc_s"]))
            self.assertAlmostEqual(r["dr_ft_bl_s"], float(sr["dr_ft_bl_s"]), delta=0.01)
            self.assertAlmostEqual(r["adaptive_m6_180_bl_s"], float(sr["bb_m6_180_bl_s"]), delta=0.01)
            self.assertAlmostEqual(r["pct_change"], float(sr["pct_change"]), delta=0.01)
            self.assertEqual(r["wins"], str(sr["wins_bb"]))
            self.assertEqual(r["bad"], int(sr["bad"]))
            self.assertAlmostEqual(r["ci95_s"][0], float(sr["ci95_lo_s"]), delta=0.005)
            self.assertAlmostEqual(r["ci95_s"][1], float(sr["ci95_hi_s"]), delta=0.005)

    def test_roundabouts_table_matches_v81_csvs_and_runs_csv(self) -> None:
        rb1 = pd.read_csv(ROOT / "results/v81_roundabouts/fresh_test_all_runs.csv")
        rb24 = pd.read_csv(ROOT / "results/v81_roundabouts/fresh_test_24h_runs.csv")
        rbst = pd.read_csv(ROOT / "results/v81_roundabouts/fresh_test_stress_runs.csv")
        cases = [(0, rb24[rb24.controller == "ft_best_val"], rb24[rb24.controller == "bb_opt_v81"])]
        for idx, cond in [(1, "normal_morning"), (2, "normal_evening"), (3, "normal_offpeak")]:
            sub = rb1[rb1.cond == cond]
            cases.append((idx, sub[sub.controller == "ft_best_val"], sub[sub.controller == "bb_opt_v81"]))
        for idx, cond in [(4, "stress_1.0x"), (5, "stress_1.5x")]:
            sub = rbst[rbst.cond == cond]
            cases.append((idx, sub[sub.controller == "ft_stress"], sub[sub.controller == "bb_opt_v81_stress"]))

        for idx, df_b, df_c in cases:
            row = self.claims["roundabouts_table"][idx]
            cols = ["seed", "bl_delay_s", "teleports", "collisions", "safety_violations"] + (["collapsed"] if "collapsed" in df_c.columns else [])
            m = pd.merge(df_b[["seed", "bl_delay_s"]], df_c[cols], on="seed", suffixes=("_b", "_c"))
            bm, cm, _dl, pct, wins = _stats_pair(m["bl_delay_s_b"].values, m["bl_delay_s_c"].values)
            bad = int(m["teleports"].fillna(0).sum() + m["collisions"].fillna(0).sum() + m["safety_violations"].fillna(0).sum() + (m["collapsed"].fillna(0).sum() if "collapsed" in m.columns else 0))
            self.assertAlmostEqual(row["ft_s"], bm, delta=0.01, msg=row["label"])
            self.assertAlmostEqual(row["adaptive_s"], cm, delta=0.01, msg=row["label"])
            self.assertAlmostEqual(row["pct_change"], pct, delta=0.02, msg=row["label"])
            self.assertEqual(row["wins"], wins, msg=row["label"])
            self.assertEqual(row["bad"], bad, msg=row["label"])

    def test_round2_and_rl_e4_match_raw_csvs(self) -> None:
        v9_1 = pd.read_csv(ROOT / "results/v9_roundabouts/fresh_test_1h_runs.csv")
        v9_24 = pd.read_csv(ROOT / "results/v9_roundabouts/fresh_test_24h_runs.csv")
        r2c = self.claims["roundabout_test_rounds"]["round2_v81_check"]
        m24 = pd.merge(v9_24[v9_24.ctrl == "ft_best_val_v9"][["seed", "bl_delay_s"]], v9_24[v9_24.ctrl == "bb_opt_v81_ref"][["seed", "bl_delay_s"]], on="seed", suffixes=("_b", "_c"))
        bm, cm, _dl, pct, _w = _stats_pair(m24["bl_delay_s_b"].values, m24["bl_delay_s_c"].values)
        self.assertAlmostEqual(r2c["ft_s"], bm, delta=0.005)
        self.assertAlmostEqual(r2c["v81_s"], cm, delta=0.005)
        self.assertAlmostEqual(r2c["pct_change"], pct, delta=0.01)

        r2 = self.claims["roundabout_test_rounds"]["rounds"][1]
        m24v9 = pd.merge(v9_24[v9_24.ctrl == "ft_best_val_v9"][["seed", "bl_delay_s"]], v9_24[v9_24.ctrl == "bb_opt_v9"][["seed", "bl_delay_s"]], on="seed", suffixes=("_b", "_c"))
        bm9, cm9, _dl9, pct9, _w9 = _stats_pair(m24v9["bl_delay_s_b"].values, m24v9["bl_delay_s_c"].values)
        self.assertAlmostEqual(r2["day_24h_ft_s"], bm9, delta=0.005)
        self.assertAlmostEqual(r2["day_24h_ad_s"], cm9, delta=0.005)
        self.assertAlmostEqual(r2["day_24h_pct_change"], pct9, delta=0.01)

        r2m = self.claims["roundabout_test_rounds"]["round2_v81_morning"]
        sub_m = v9_1[v9_1.cond == "morning"]
        mm81 = pd.merge(sub_m[sub_m.ctrl == "ft_best_val_v9"][["seed", "bl_delay_s"]], sub_m[sub_m.ctrl == "bb_opt_v81_ref"][["seed", "bl_delay_s", "collapsed", "teleports", "collisions", "safety_violations"]], on="seed", suffixes=("_b", "_c"))
        bm, cm, dl, pct, wins = _stats_pair(mm81["bl_delay_s_b"].values, mm81["bl_delay_s_c"].values)
        self.assertAlmostEqual(r2m["ft_mean_s"], bm, delta=0.005)
        self.assertAlmostEqual(r2m["v81_mean_s"], cm, delta=0.005)
        self.assertAlmostEqual(r2m["delta_s"], dl, delta=0.005)
        self.assertAlmostEqual(r2m["pct_change"], pct, delta=0.01)
        self.assertEqual(r2m["wins_v81"], wins)

        e4 = pd.read_csv(ROOT / "results/v7_rl/e4_generalisation/e4_heldout_runs.csv")
        rl_cols = [c for c in sorted(e4["controller"].unique()) if c.startswith("rl_randmix")]
        rl_avg = e4[e4.controller.isin(rl_cols)].groupby(["pattern", "seed"], as_index=False)["bl_delay_s"].mean()
        ov = self.claims["rl_study"]["e4_generalisation"]["overall_60_1h_rl_vs"]
        for ref in ("bb_opt_mix", "dr_ft_mix", "dr_ft_nom", "bb_opt_nom"):
            mg = pd.merge(e4[e4.controller == ref][["pattern", "seed", "bl_delay_s"]], rl_avg, on=["pattern", "seed"], suffixes=("_b", "_c"))
            bm, cm, dl, pct, wins = _stats_pair(mg["bl_delay_s_b"].values, mg["bl_delay_s_c"].values)
            self.assertAlmostEqual(ov[ref]["ref_mean_s"], bm, delta=0.01)
            self.assertAlmostEqual(ov[ref]["rl_mean_s"], cm, delta=0.01)
            self.assertAlmostEqual(ov[ref]["delta_s"], dl, delta=0.01)
            self.assertAlmostEqual(ov[ref]["pct_change"], pct, delta=0.01)
            self.assertEqual(ov[ref]["wins_rl"], wins)

    def test_runs_csv_bad_events_invariant(self) -> None:
        expected = self.runs["teleports"].fillna(0).astype(int) + self.runs["collisions"].fillna(0).astype(int) + self.runs["collapsed"].fillna(False).astype(int)
        self.assertTrue((self.runs["bad_events"].astype(int) == expected).all(), "bad_events mismatch in runs.csv")


if __name__ == "__main__":
    unittest.main()
