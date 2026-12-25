# GridSmith v8 Design System

> **Core goal:** Make GridSmith feel like a calm, finished technical product — not a lab notebook or dashboard. A recruiter or engineer should understand what was tested, who won, and where it lost within 10 seconds.

---

## 1. Reference Study (Structure & Feel Only — Zero Assets/Code Copied)

Studied live in Chrome (`BROWSER_HOST_FACTS` verified):

1. **[heaven.dev](https://heaven.dev)**
   - **Taken:** Flat near-black canvas with restrained single-level tonal elevation; hairline `1px` borders; large tight-tracked left-aligned headline paired with primary + secondary CTAs; hero visual card framed with a subtle overlaid live-state readout panel; tech wordmark row beneath the hero; sorted horizontal comparison bars with direct right-aligned tabular labels and a single plain takeaway sentence underneath (winner anchored in orange); borderless 3×2 feature grid (icon + short title + two quiet lines); segmented-control interactive ending in one oversized tabular readout number.
   - **Adapted differently:** We use `10px` radius (not `0px`), strictly one accent (`#FF6A1A`) + fixed-time grey (`#8A8A90`) with no multi-hue competitor bars, and near-black `#0B0B0C` text on orange primary buttons for `6.87:1` WCAG contrast.

2. **[eclipse.space](https://www.eclipse.space/)** (via `siteinspire.com`)
   - **Taken:** Quiet full-width precision framing, hairline rules, tabular monospace telemetry stamps placed cleanly at corners without competing with the main visual.

3. **[atalanta.tech](https://www.atalanta.tech/)** (via `siteinspire.com`)
   - **Taken:** Disciplined section numbering/labels along a clear architectural rhythm, matte warm-dark restraint instead of glowing sci-fi clichés, terse engineering-grade prose.

4. **[albedo.com](https://albedo.com/)** (via `siteinspire.com`)
   - **Taken:** Numbered interactive selectors, compact telemetry readout cards with crisp `1px` borders, and one unmistakable accent colour reserved strictly for primary signal.

---

## 2. Colour Tokens (Dark Only — Verified WCAG AA via `agents/v8_contrast_check.py`)

| Token | Hex | Role | Verified Contrast |
|---|---|---|---|
| `--bg` | `#0B0B0C` | Page background canvas | Base |
| `--surface` | `#131315` | Card surface (ONE level only — never nested) | Base |
| `--surface-2` | `#1A1A1E` | Interactive hover / inactive segment | Subtle step |
| `--border` | `#232326` | `1px` hairline border & divider | Structural |
| `--text` | `#F2F2F0` | Primary text & headings | `17.55:1` on bg · `16.55:1` on surface |
| `--muted` | `#A1A1A6` | Secondary text, labels, footnotes | `7.65:1` on bg · `7.21:1` on surface |
| `--ft-grey` | `#8A8A90` | Fixed-time baseline bar & label | `5.73:1` on bg · `5.41:1` on surface |
| `--accent` | `#FF6A1A` | GridSmith OAC bar, primary CTA fill, focus ring | `6.87:1` on bg · `6.48:1` on surface |
| `--accent-ink` | `#0B0B0C` | Text on `--accent` primary buttons | `6.87:1` on `#FF6A1A` |
| `--loss-fg` / `--loss-bg` | `#FF8A80` / `#2A1214` | Sparing loss badge (roundabouts, optimiser beats RL) | `7.70:1` |
| `--gain-fg` / `--gain-bg` | `#6EE7A8` / `#0F241A` | Sparing gain badge (`way better` only) | `10.61:1` |
| `--warn-fg` / `--warn-bg` | `#FDBA74` / `#26180B` | Sparing caveat badge (`under 10%`) | `10.22:1` |

**Strict rules:** No purple, no cyan-on-navy, no rainbow charts, no glassmorphism, no gradient text, no glow-everything, no emojis in UI.

---

## 3. Typography (Self-Hosted OFL Variable `.woff2`, Zero External Requests)

- **Sans (`--font-sans`):** `Geist Variable` (`docs/assets/fonts/geist-latin-wght-normal.woff2`, `29.4 kB`, SIL OFL 1.1, `font-display: swap`)
- **Mono (`--font-mono`):** `Geist Mono Variable` (`docs/assets/fonts/geist-mono-latin-wght-normal.woff2`, `23.1 kB`, SIL OFL 1.1, `font-display: swap`)
- **Numbers:** `font-variant-numeric: tabular-nums;` on every metric, bar value, table cell, and HUD counter.

| Role | Desktop | Mobile (`<= 820px`) | Weight | Line Height | Tracking |
|---|---:|---:|---:|---:|---:|
| H1 | `64px` (up to `72px` at `>= 1280px`) | `40px` | `650` | `1.04` | `-0.035em` |
| H2 | `44px` | `32px` | `620` | `1.10` | `-0.025em` |
| H3 | `22px` | `20px` | `600` | `1.25` | `-0.015em` |
| Body | `18px` | `17px` | `400` | `28px` (`1.56`) | `0` |
| UI / Controls / Labels | `15px` | `15px` | `500` | `1.4` | `0` |
| Small / Footnotes | `14px` (hard floor) | `14px` (hard floor) | `400` | `1.45` | `0` |

**Hard floor:** Nothing rendered anywhere on the site (including simulation HUD, footnotes, chart labels, chips) may be smaller than `14px`.

---

## 4. Layout, Spacing & Motion

- **Max width:** `1120px` centered (`padding-inline: 24px` desktop, `16px` mobile).
- **Spacing scale:** 8-point grid (`8, 16, 24, 32, 48, 64, 96, 128px`).
- **Corner radius:** `10px` everywhere (cards, buttons, segmented controls, hero visual, inputs, badges = `6px` or `10px` pill where semantic).
- **Card rule:** **One level of cards only.** Never place a bordered/filled card inside another card.
- **Line length:** Paragraphs capped at `60–75ch` (`max-width: 68ch`).
- **Motion:** Subtle reveal fade+translate (`12px`, `0.45s cubic-bezier(0.22, 1, 0.36, 1)`), one-shot count-up on the 3 hero metrics, subtle hover state transitions (`160ms`). All animations and count-ups disable completely under `@media (prefers-reduced-motion: reduce)`.
- **Focus:** Clear `2px solid #FF6A1A` outline with `2px` offset on `:focus-visible`.

---

## 5. Visible Naming Map (Source of Truth: `docs/data/branding.json`)

| Internal ID (only inside `<details>` & Glossary) | Visible Display Name |
|---|---|
| `dr_ft` | `Tuned fixed-time plan (crossings)` |
| `ft_best_val` | `Tuned fixed-time plan (roundabouts)` |
| `bb_opt_coord_actuated` (`optA_m6_180`) | `GridSmith OAC` (never called "AI") |
| `bb_opt_mix` | `GridSmith OAC (mixed demand)` |
| `rl_randmix` / `shared_stage_d_3seed` | `GridSmith-RL (experimental)` |
| `dr_ft_mix` / `dr_ft_nom` | `Tuned fixed-time plan (mixed demand)` / `(nominal demand)` |

---

## 6. Site Architecture (All Relative Paths for `/GridSmith/` Sub-Path Hosting)

1. **`docs/index.html`** — **Home** (new product story page; hero uses crisp static poster in Phase 1, upgraded to real-replay dark circuit-board isometric 3D scene in Phase 2).
2. **`docs/simulation.html`** — **Simulation** (existing 3D side-by-side demo, restyled in Phase 3; zero features removed, all hotkeys + minimap 48/48 parity preserved).
3. **`docs/research.html`** — **Research** (readable `720px` article with sticky TOC, redrawn charts, glossary links — Phase 4).
4. **`docs/methodology.html`** — **Methodology** (safety rules, seed hygiene, CIs, what is NOT claimed, glossary, credits — Phase 4).

**Persistent honesty chip:** Slim single line near top of every page: *"Simulation. Not validated against real Chandigarh data."* Full claim label remains in the footer. Zero large orange banners anywhere.

---

## 7. Home Page Copy Deck (Phase 1 — Every Number Read From `claims.json`)

1. **Hero**
   - Headline: `Same traffic. Two signal systems.`
   - Subline: `A Chandigarh-style simulation that compares a tuned fixed-time plan with GridSmith's optimised adaptive lights.`
   - CTAs: `Watch the simulation` (primary `#FF6A1A` fill, `#0B0B0C` ink) · `Read the results` (secondary `1px` outline)
   - Hero visual label: `Real simulation output. Morning rush.`
   - Tech chips: `SUMO`, `Python`, `PPO`, `Three.js`, `OpenStreetMap`
2. **Three big numbers** (read from `claims.json`):
   - `−23%` — Average delay on 4-way crossings over a simulated 24 h day vs the tuned fixed-time plan (`3 of 3` days).
   - `0` — Safety violations in `4.5 million` audited signal changes.
   - `+9%` — On roundabouts, the tuned fixed-time plan wins. A clear loss for GridSmith.
3. **Compare (3 cards in 1 row, sorted horizontal bars, lower is better, orange winner on top, grey others, direct end labels, NO legends)**
   - **a) Crossings, 24 h & scenarios** — `GridSmith OAC` vs `Tuned fixed-time plan` (24 h Safe mode, Morning, Evening, Off-Peak). One-line takeaway + footnote + `Methodology` link.
   - **b) Roundabouts, 24 h** — `Tuned fixed-time plan` (`28.52 s`) on top vs `GridSmith OAC` (`31.06 s`). Explicitly states fixed-time wins.
   - **c) Unseen 1 h demand (RL study)** — `GridSmith OAC (mixed demand)` (`64.81 s`) vs `GridSmith-RL (experimental)` (`77.47 s`) vs `Tuned fixed-time plan (mixed demand)` (`93.16 s`). Plainly states the optimiser beat the RL policy.
4. **Try the demand** (segmented controls: `50% / 65% / 75% / 90%` × `Morning / Evening / Off-peak / 24 h`). Uses ONLY stored values from `claims.json`; unsimulated combos are disabled with explicit explanation. `90%` Morning shows existing `under 10%` badge.
5. **How it works** — 4 steps (`Sensors → Optimiser → Safety shield → Lights`), one line each.
6. **Built to be safe** — 6-item borderless grid with original inline SVG icons: Hard safety shield; Fails back to fixed-time; Independent raw-SUMO audit; Same traffic on both sides; Real Chandigarh road geometry; Open source (MIT).
7. **What the RL study showed** — 3 short cards linking to `research.html`: Parameter sharing (`49.44 s` vs `65.99 s`); Optimiser beat RL; 24 h unseen-day failure and why.
8. **Limits** — Short, plain list: simulation only, assumed demand, no pedestrians, assumed fixed-time baseline, lane-based driving.
9. **Closing CTA** — `Open the simulation` + clean footer with full claim label and credits.

---

## 8. Performance Budgets (Targets for Phases 1–6)

- **Home page first load (Phase 1):** `< 150 KB` total (zero 3D payloads, zero CDN).
- **Home page with 3D hero (Phase 2):** Hero assets `<= 3 MB` gzipped; first load `< 2.5 MB` before interaction; `43 MB` simulation data loads **only** on `simulation.html`.
- **Total `docs/`:** `< 60 MB`.
- **Frame rate:** `55+ FPS` target on Medium on integrated graphics (measured & reported honestly).
- **Accessibility:** Contrast `>= 4.5:1` on all text pairs, font size `>= 14px` everywhere, visible keyboard focus, `prefers-reduced-motion` support, Lighthouse Accessibility `>= 95`.
