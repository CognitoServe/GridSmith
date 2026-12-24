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
ALLOWED_BADGES = {"way better", "FT wins", "within noise / tie", "under 10%", "disqualified (bad events)"}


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

    def test_demand_sweep_badges_compare_only_vs_dr_ft(self) -> None:
        for row in self.claims["demand_sweep"]:
            if row.get("verdict"):
                self.assertIn(row["verdict"], ALLOWED_BADGES)
                self.assertEqual(row.get("compared_against"), "dr_ft", f"Bad baseline in scale={row['scale']}")

    def test_roundabouts_badges_compare_only_vs_ft_best_val_and_zero_way_better(self) -> None:
        best = self.claims["best_ft_baselines"]["roundabouts"]
        self.assertEqual(best, "ft_best_val")
        for row in self.claims["roundabouts_table"]:
            if row.get("verdict"):
                self.assertIn(row["verdict"], ALLOWED_BADGES)
                self.assertEqual(row.get("compared_against"), "ft_best_val", f"Bad baseline in {row['label']}")
            self.assertNotEqual(row.get("verdict"), "way better", f"Misleading 'way better' in {row['label']}")

    def test_reference_baselines_have_no_badges(self) -> None:
        refs = self.claims["reference_baselines"]
        self.assertGreaterEqual(len(refs), 6)
        for row in refs:
            self.assertIsNone(row.get("verdict"), f"Reference row must have NO badge: {row}")

    def test_roundabout_banner_matches_table(self) -> None:
        banner = self.claims["roundabout_banner"]
        rb = self.claims["roundabouts_table"]
        ft_wins = sum(1 for r in rb if r["verdict"] == "FT wins")
        ties = sum(1 for r in rb if r["verdict"] == "within noise / tie")
        self.assertIn("ft_best_val", banner)
        self.assertIn(f"FT wins {ft_wins}/{len(rb)}", banner)
        self.assertIn(f"ties {ties}/{len(rb)}", banner)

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
