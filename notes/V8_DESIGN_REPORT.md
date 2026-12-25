# GridSmith v8 Design & Verification Report

> **Claim label:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

## 1. What changed

- **Roundabout-first framing:** The Home hero (`docs/index.html`), default Simulation tab (`docs/simulation.html`), README banner (`docs/banner.svg`), social card (`docs/social_preview.png`), and preview media (`docs/preview.mp4`, `docs/preview.gif`) all lead with the 6-junction Chandigarh-style signalised roundabout network. 4-way crossings remain untouched one tab away.
- **Calm, dark technical product design system (`notes/DESIGN_SYSTEM.md`):** `#0B0B0C` canvas, `#131315` single-level surfaces, `#232326` hairline borders, `#F2F2F0` primary text, `#A1A1A6` muted text, `#FF6A1A` orange = GridSmith OAC, `#8A8A90` grey = tuned fixed-time plan. Self-hosted SIL OFL 1.1 `Geist Variable` and `Geist Mono Variable` fonts, hard `>= 14 px` text floor everywhere, `12/12` WCAG AA contrast pairs verified (`5.41:1`–`17.55:1`).
- **Live dual-board 3D roundabout hero (`docs/assets/v8_scene.js`):** Real 36-second D2 slice (`92.9 KB` total gzipped in `docs/data/hero_rb_*.rbz`, seed `1160113`), procedural low-poly silhouettes for all 5 vehicle types (car, two-wheeler + rider, auto-rickshaw, bus, truck), dark PCB ground with subtle traces, matte dark disc islands with grey/orange identity rims, additive signal lamp halos (zero heavy post-processing), and graceful fallback to `docs/assets/hero-rb-poster.svg` under `prefers-reduced-motion` or WebGL failure.
- **Four clean static pages (all relative paths, zero external asset requests):** `docs/index.html` (Home), `docs/simulation.html` (Roundabouts default, single-row dock, instant + running-average HUD, all hotkeys & minimap preserved), `docs/research.html` (`720 px` reading column, sticky TOC, direct-label grey/orange bars, collapsed `<details>` tables), `docs/methodology.html` (safety rules, seed hygiene, evidence rules, what is NOT claimed, internal ID glossary, credits).
- **Phase R roundabout diagnosis (`notes/ROUNDABOUT_DIAGNOSIS.md`):** 180 emulation/ablation episodes + 128-eval warm-start search per scenario on 10 validation seeds (`0` safety violations, `0` teleports, `0` collisions). Uncovered off-peak search-space miss (`[55,110)` vs `34 s`), real `+1 s`/phase pre-step `elapsed` off-by-one (`2,400.0` vs `2,544.0` switches/h), `skip_empty` pair staggering (`+2.89 s` morning), and `372.9` Rule 12 overrides/h. Warm-start cut off-peak loss `19.25 s → 15.45 s` (`−19.7%`, `10/10` vs original adaptive), yet `ft_best_val` still won all 3 scenarios on validation (`14.57 / 32.15 / 36.41 s`), so **`claims.json` was left unchanged** (`FT wins` on roundabouts stands).

## 2. Before / after screenshots

- Before (v7): `notes/v8_screens/before_home.png`, `notes/v8_screens/before_research.png`
- After (v8 Phase 1 static): `notes/v8_screens/p1_home_1440_hero.png`, `notes/v8_screens/p1_home_390_full.png`
- After (v8 Phase 2 live 3D roundabout hero): `notes/v8_screens/p2_home_1440_hero.png`

## 3. Honest trade-offs & limitations

- **Webview FPS vs hardware GPU:** Inside the automated headless/webview capture environment, dual WebGL panels showed `16–23 FPS` (vs hardware desktop browsers). `Low` quality hides cab geometry, vehicle lights, and signal halos for weaker laptops.
- **No external post-processing bloom:** Additive radial halo sprites simulate lamp glow without `UnrealBloomPass` shader overhead so zero extra vendor files are bundled.
- **Roundabout `+1 s` off-by-one documented, not silently changed:** Because the v8 brief forbids altering existing frozen results or controller code mid-redesign, the `+1 s` pre-step `elapsed` fix and synchronized-pair option are documented in `notes/ROUNDABOUT_DIAGNOSIS.md` as clean next-step engineering work (with `v8_rb_test_15` and `v8_rb_24h_3` kept untouched and reserved).
- **2D schematic minimap labels:** The canvas text `D1..U3` inside the `204×160` minimap sits at `8 px` inside the canvas bitmap (not HTML text); all HTML UI text is strictly `>= 14 px`.
- **Single-page preview video:** `docs/preview.mp4` (`200 KB`) and `docs/preview.gif` (`813.5 KB`) render exact 2D top-down trajectories from the real D2 replay (`hero_rb_*.rbz`) rather than headless WebGL screen capture, keeping rendering deterministic and fast.
