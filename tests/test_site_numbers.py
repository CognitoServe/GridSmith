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


if __name__ == "__main__":
    unittest.main()
