"""Regression test ensuring EVERY verdict badge in claims.json compares strictly vs the BEST validation FT plan.

Fails if:
  - Any crossings/sweep badged row uses anything other than 'dr_ft'.
  - Any roundabouts badged row uses anything other than 'ft_best_val'.
  - Any reference baseline row carries a verdict badge.
  - Any roundabout row falsely claims 'way better' (against ft_best_val, 0 roundabout rows qualify).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

CLAIMS_PATH = Path(__file__).resolve().parent.parent / "docs" / "data" / "claims.json"
ALLOWED_BADGES = {
    "way better",
    "OAC wins (<10%)",
    "FT wins",
    "within noise / tie",
    "under 10%",
    "disqualified (bad events)",
    "not recommended, see Safe mode",
    "unconfirmed: stronger baseline found after test",
}


class TestClaimsBadges(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))

    def test_crossings_badges_compare_only_vs_dr_ft(self) -> None:
        best = self.claims["best_ft_baselines"]["crossings"]
        self.assertEqual(best, "dr_ft")
        for row in self.claims["crossings_table"]:
            if row.get("verdict"):
                self.assertIn(row["verdict"], ALLOWED_BADGES)
                self.assertEqual(row.get("compared_against"), "dr_ft", f"Bad baseline in {row['label']}")
            if row.get("verdict") == "way better":
                self.assertEqual(row.get("bad", 0), 0, f"way better with bad events in {row['label']}")
                self.assertLessEqual(row["pct_change"], -10.0, f"way better with <10% gain in {row['label']}")
                if "n=3" not in row["label"]:
                    self.assertLess(row["ci95_s"][1], 0.0, f"way better without CI<0 in {row['label']}")

    def test_demand_sweep_badges_compare_only_vs_dr_ft(self) -> None:
        for row in self.claims["demand_sweep"]:
            if row.get("verdict"):
                self.assertIn(row["verdict"], ALLOWED_BADGES)
                self.assertEqual(row.get("compared_against"), "dr_ft", f"Bad baseline in scale={row['scale']}")
            if row.get("verdict") == "way better":
                self.assertEqual(row.get("bad", 0), 0, f"way better with bad events in scale={row['scale']}")

    def test_roundabouts_badges_compare_only_vs_ft_best_val_strict_way_better(self) -> None:
        best = self.claims["best_ft_baselines"]["roundabouts"]
        self.assertEqual(best, "ft_best_val")
        for row in self.claims["roundabouts_table"]:
            if row.get("verdict"):
                self.assertIn(row["verdict"], ALLOWED_BADGES)
                self.assertEqual(row.get("compared_against"), "ft_best_val", f"Bad baseline in {row['label']}")
            if row.get("verdict") == "way better":
                self.assertLess(row["ci95_s"][1], 0.0, f"way better without CI<0 in {row['label']}")
                self.assertLessEqual(row["pct_change"], -10.0, f"way better with <10% gain in {row['label']}")
                self.assertEqual(row["bad"], 0, f"way better with bad events in {row['label']}")
            if "Normal Evening" in row["label"]:
                self.assertEqual(
                    row.get("verdict"),
                    "unconfirmed: stronger baseline found after test",
                    "Roundabout evening verdict must stay marked unconfirmed after post-test 80 s scan.",
                )
        r2_rounds = self.claims.get("roundabout_test_rounds", {}).get("rounds", [])
        if len(r2_rounds) > 1:
            self.assertEqual(
                r2_rounds[1].get("evening_verdict"),
                "unconfirmed: stronger baseline found after test",
            )

    def test_reference_baselines_have_no_badges(self) -> None:
        refs = self.claims["reference_baselines"]
        self.assertGreaterEqual(len(refs), 6)
        for row in refs:
            self.assertIsNone(row.get("verdict"), f"Reference row must have NO badge: {row}")

    def test_roundabout_banner_matches_table(self) -> None:
        banner = self.claims["roundabout_banner"]
        rb = self.claims["roundabouts_table"]
        h24 = next(r for r in rb if "24 h" in r["label"])
        self.assertIn("tuned fixed-time", banner)
        self.assertIn(h24["verdict"], banner)
        self.assertIn(f"{h24['adaptive_s']:.2f}", banner)

    def test_rl_study_badges_strict_when_present(self) -> None:
        rs = self.claims.get("rl_study")
        if not rs:
            return
        e4 = rs.get("e4_generalisation")
        if e4:
            for p in e4["patterns"]:
                vs = p["rl_vs_bb_opt_mix"]
                # RL may only claim 'RL wins' when CI excludes 0 AND 0 bad events
                if vs["verdict"] == "RL wins":
                    self.assertLess(vs["ci95_s"][1], 0.0, f"RL wins badge without CI<0 in {p['pattern']}")
                    self.assertEqual(vs["bad_rl"], 0)
                    self.assertEqual(vs["bad_ref"], 0)
        # Ensure exact required claim label stays preserved
        self.assertEqual(
            self.claims["claim_label"],
            "Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.",
        )


if __name__ == "__main__":
    unittest.main()
