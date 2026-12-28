"""Regression test for v8 site assets, claim integrity, and zero-CDN/zero-sub-14px rules.

Checks across all 4 pages (index.html, simulation.html, research.html, methodology.html):
  1. All local relative asset links resolve to existing files in docs/.
  2. Zero external CDN/script/font/stylesheet/image requests.
  3. Zero CSS font-size declarations below 14px in v8.css and simulation.html.
  4. All key headline numbers in claims.json match rendered data-source keys & safe bounds.
  5. Mandatory claim label present on every page.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ("index.html", "simulation.html", "research.html", "methodology.html")
EXPECTED_CLAIM = (
    "Chandigarh-style simulation using real road geometry; traffic, demand level "
    "and the current-style signal plan NOT validated against real data."
)


class TestSiteNumbersAndAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.claims = json.loads((DOCS / "data" / "claims.json").read_text(encoding="utf-8"))

    def test_local_paths_exist_and_no_external_assets(self) -> None:
        for page in PAGES:
            txt = (DOCS / page).read_text(encoding="utf-8")
            for m in re.finditer(r'(?:src|href)="(\./[^"#?]+)', txt):
                rel = m.group(1)[2:]
                self.assertTrue((DOCS / rel).exists(), f"{page} references missing file: {rel}")
            for m in re.finditer(r'(?:src|href)="(https?://[^"]+)"', txt):
                url = m.group(1)
                self.assertIn("github.com/CognitoServe/GridSmith", url, f"External asset URL in {page}: {url}")

    def test_no_sub_14px_css_font_sizes(self) -> None:
        for path in (DOCS / "assets" / "v8.css", DOCS / "simulation.html"):
            txt = path.read_text(encoding="utf-8")
            for m in re.finditer(r"font-size\s*:\s*([0-9.]+)\s*px", txt):
                val = float(m.group(1))
                self.assertGreaterEqual(val, 14.0, f"{path.name} has font-size {val}px < 14px")

    def test_claim_label_and_core_sources_present(self) -> None:
        self.assertEqual(self.claims["claim_label"], EXPECTED_CLAIM)
        # Ensure all pages load claims.json dynamically and keep mandatory honesty text
        for page in PAGES:
            txt = (DOCS / page).read_text(encoding="utf-8")
            self.assertIn("claims.json", txt, f"{page} does not load claims.json")
            self.assertIn("Not validated against real Chandigarh data", txt, f"{page} missing honesty strip")

    def test_headline_numbers_have_consistent_sources(self) -> None:
        x24 = next(r for r in self.claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
        rb24 = next(r for r in self.claims["roundabouts_table"] if "24 h" in r["label"])
        # Confirm no stale -33.6% headline leak in index.html
        idx = (DOCS / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("33.6%", idx)
        self.assertNotIn("33.55%", idx)
        self.assertAlmostEqual(round(abs(x24["pct_change"])), 23)
        self.assertGreater(rb24["adaptive_s"], 0)
        self.assertGreater(rb24["ft_s"], 0)
        # Confirm Research page anchor IDs linked from index.html actually exist
        res = (DOCS / "research.html").read_text(encoding="utf-8")
        for anchor in re.findall(r'research\.html#([a-z0-9-]+)', idx):
            self.assertIn(f'id="{anchor}"', res, f"index.html links to missing anchor #{anchor} in research.html")

    def test_readme_headlines_match_claims(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        x24 = next(r for r in self.claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
        rb24 = next(r for r in self.claims["roundabouts_table"] if "24 h" in r["label"])
        aud_total = (
            self.claims["rl_study"]["by_the_numbers"]["phase_changes_raw_audited"]
            + self.claims["roundabout_v81_audit"]["total_phase_changes_checked"]
            + self.claims["roundabout_v9_audit"]["total_phase_changes_checked"]
        )
        expected = [
            f"{x24['dr_ft_s']:.2f} s",
            f"{x24['adaptive_s']:.2f} s",
            f"{x24['pct_change']:.1f}%",
            f"{rb24['ft_s']:.2f} s",
            f"{rb24['adaptive_s']:.2f} s",
            f"{rb24['pct_change']:.1f}%",
            f"{aud_total:,}",
        ]
        for tok in expected:
            self.assertIn(tok, readme, f"README.md missing headline token from claims.json: {tok!r}")

    def test_rl_numbers_match_claims_everywhere(self) -> None:
        rl = self.claims["rl_study"]
        e2 = rl["e2_training_evidence"]["shared_vs_joint_comparison"]
        e3 = rl["e3_ablations"]
        e3_by_mode = {v["mode"]: v for v in e3["variants"]}
        e4_ov = rl["e4_generalisation"]["overall_60_1h_rl_vs"]
        h24 = next(p for p in rl["e4_generalisation"]["patterns"] if p["pattern"] == "heldout_24h_unseen")

        stale = ("47.62", "49.90", "51.62", "47.55", "103.57", "84.88", "[3, 1, 2]")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        results_md = (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
        explainer = (ROOT / "notes" / "RL_EXPLAINER.md").read_text(encoding="utf-8")
        research_html = (DOCS / "research.html").read_text(encoding="utf-8")

        for fname, txt in (("README.md", readme), ("docs/RESULTS.md", results_md), ("docs/research.html", research_html), ("notes/RL_EXPLAINER.md", explainer)):
            for bad in stale:
                self.assertNotIn(bad, txt, f"Stale RL literal {bad!r} found in {fname}")

        # README.md checks
        for tok in (
            f"{e2['shared_bl_mean_s']:.2f} s",
            f"{e2['joint_bl_mean_s']:.2f} s",
            f"{e3_by_mode['residual_bbopt']['mean_val_bl_s']:.2f} s",
            f"{e3['bb_opt_val_mean_ref_s']:.2f} s",
            f"{e4_ov['dr_ft_mix']['pct_change']:.1f}%",
            f"{e4_ov['dr_ft_nom']['pct_change']:.1f}%",
            f"+{e4_ov['bb_opt_mix']['pct_change']:.1f}%",
            f"{h24['means']['rl_randmix_3seed']['bl_s']:.1f} s",
            f"{h24['means']['bb_opt_mix']['bl_s']:.1f} s",
        ):
            self.assertIn(tok, readme, f"README.md missing RL token {tok!r}")

        # docs/RESULTS.md checks
        for tok in (
            f"{e2['shared_bl_mean_s']:.2f}",
            f"{e2['joint_bl_mean_s']:.2f}",
            e2["joint_collapses_list"],
            f"{e3_by_mode['residual_bbopt']['mean_val_bl_s']:.2f}",
            f"{e3_by_mode['direct_queue_rew']['mean_val_bl_s']:.2f}",
            f"{e3_by_mode['direct_delay_rew']['mean_val_bl_s']:.2f}",
            f"{e3['bb_opt_val_mean_ref_s']:.2f}",
            f"{e4_ov['bb_opt_mix']['rl_mean_s']:.2f} s",
            f"{e4_ov['bb_opt_mix']['ref_mean_s']:.2f} s",
            f"{e4_ov['dr_ft_mix']['ref_mean_s']:.2f} s",
            f"{e4_ov['dr_ft_nom']['ref_mean_s']:.2f} s",
            f"{h24['means']['rl_randmix_3seed']['bl_s']:.2f} s",
            f"{h24['means']['bb_opt_mix']['bl_s']:.2f} s",
        ):
            self.assertIn(tok, results_md, f"docs/RESULTS.md missing RL token {tok!r}")

        # notes/RL_EXPLAINER.md checks
        for tok in (
            f"{e2['shared_bl_mean_s']:.2f}",
            f"{e2['joint_bl_mean_s']:.2f}",
            f"{e3_by_mode['residual_bbopt']['mean_val_bl_s']:.2f}",
            f"{e3_by_mode['direct_queue_rew']['mean_val_bl_s']:.2f}",
            f"{e3_by_mode['direct_delay_rew']['mean_val_bl_s']:.2f}",
            f"{e3['bb_opt_val_mean_ref_s']:.2f}",
            f"{e4_ov['bb_opt_mix']['rl_mean_s']:.2f} s",
            f"{e4_ov['bb_opt_mix']['ref_mean_s']:.2f} s",
            f"{h24['means']['rl_randmix_3seed']['bl_s']:.2f}",
            f"{h24['means']['bb_opt_mix']['bl_s']:.2f}",
        ):
            self.assertIn(tok, explainer, f"notes/RL_EXPLAINER.md missing RL token {tok!r}")

        # docs/research.html loads E2/E3/E4 directly from claims.json keys
        for key in ("e2_training_evidence", "e3_ablations", "e4_generalisation", "bb_opt_val_mean_ref_s", "overall_60_1h_rl_vs"):
            self.assertIn(key, research_html, f"docs/research.html missing dynamic binding {key!r}")

    def test_consistency_audit_clean(self) -> None:
        import sys
        sys.path.insert(0, str(ROOT / "agents"))
        import v10_consistency_audit as audit
        findings = audit.run_audit()
        self.assertEqual(findings, [], "\n" + "\n".join(f"[{f.rule}] {f.file}:{f.line} -> {f.detail}" for f in findings[:25]))


if __name__ == "__main__":
    unittest.main()
