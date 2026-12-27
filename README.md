<p align="center">
  <img src="docs/banner.svg" alt="GridSmith — Chandigarh-style 3D traffic signal benchmark" width="100%" />
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg" />
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" />
  <img alt="SUMO" src="https://img.shields.io/badge/simulator-SUMO-1f2937.svg" />
  <img alt="Three.js" src="https://img.shields.io/badge/3D-Three.js-000000.svg" />
  <img alt="Simulation only" src="https://img.shields.io/badge/status-simulation%20only-d97706.svg" />
</p>

**Side-by-side 3D traffic signal benchmark on real Chandigarh road geometry — zero CDN, hardware WebGL, and honest wins and losses.**

**Live demo:** https://cognitoserve.github.io/GridSmith/

<!-- DATASET_SLOT:START -->
<!-- DATASET_SLOT:END -->

> **CLAIM LABEL:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

<p align="center">
  <img src="docs/preview.gif" alt="GridSmith side-by-side preview (Roundabout D2, Seed 1160113, 2x speed)" width="100%" />
</p>

<p align="center">
  <a href="docs/preview.mp4">MP4 video (0.20 MB)</a> ·
  <a href="docs/social_preview.png">Social card</a> ·
  <a href="notes/v8_screens/p2_home_1440_hero.png">v8 Home screenshot</a> ·
  <a href="notes/ROUNDABOUT_DIAGNOSIS.md">Roundabout diagnosis</a>
</p>

## Table of Contents
- [Project at a Glance](#project-at-a-glance)
- [Key Results](#key-results)
- [RL Deep Dive (v7)](#rl-deep-dive-v7)
- [How It Works](#how-it-works)
- [Where It Does Not Help](#where-it-does-not-help)
- [Method and Fairness](#method-and-fairness)
- [Interactive Screenshots](#interactive-screenshots)
- [Reproduce Locally](#reproduce-locally)
- [Repo Structure](#repo-structure)
- [Limitations & What We Do NOT Claim](#limitations--what-we-do-not-claim)
- [FAQ](#faq)
- [Roadmap](#roadmap)
- [Credits & Licence](#credits--licence)
- [Appendix: Display Name → Internal ID Mapping](#appendix-display-name--internal-id-mapping)

---

## Project at a Glance

<!-- V7_AT_A_GLANCE:START -->
*(Computed directly from repo files, CSVs, XMLs, and git history via `agents/v7_e1_e2_extract.py`.)*

| Metric | Value |
|---|---:|
| Simulation runs logged | **28,203** (across `156` CSVs) |
| Raw SUMO `tripinfo.xml` files | **5,876** |
| Distinct seeds recorded | **1,758** |
| Timed RL training runs / hours | **21** runs (**`9.01 h`**) |
| Saved model checkpoints | **374** `.zip` archives |
| Raw-audited phase changes | **4,548,483** (`0` violations) |
| Unit tests · Git commits · Tags | **96** tests · **77** commits · **8** tags |
<!-- V7_AT_A_GLANCE:END -->

---

## Key Results

<!-- CLAIMS:START -->
*(Auto-synced from `docs/data/claims.json` via `agents/v6_build_claims.py` — Decision B / Path 1.)*

1. **4-phase crossings (24 h, Safe mode, `v1-capsemantics`):** **GridSmith OAC** cuts backlog-inclusive delay from **63.2 s → 48.6 s** (**`-23.16%`**, **3 of 3 days**, `0` bad events) vs Current-style fixed-time (assumed) (`dr_ft`).
2. **Signalised roundabouts (24 h, `v8.1`):** after fixing the `+1 s` pre-step `elapsed` off-by-one, empty-entry pair staggering, and off-peak search bounds (`0.000 s` equivalence verified across `30/30` val runs), **GridSmith OAC** hits **`26.55 s` vs `29.45 s`** (**`-9.9%`**, **3 of 3 days**, **`OAC wins (<10%)`**; pre-fix v5 controller was `33.79 s`). Off-peak: **`-12.9%` (`15/15`)**; evening: **`-2.5%` (`11/15`)**; fixed-time is level or slightly ahead at the morning peak (+1.3% round 1, +3.3% round 2). Both plans collapse at 1.1x demand with the ring only about 10 % full; the evidence points to the entry approaches, not the ring, as the limit (not directly measured). Raw audit: **`0` violations / `1,946,212` checks**.
3. **High-demand limit (`scale = 0.90`):** crossing gains narrow **under 10%** (**`-9.46%`**, `10/10` wins) as queues saturate.

![Per-scenario delay reduction: Crossings vs Roundabouts](docs/data/per_scenario_gains.svg)

![Demand sweep chart](docs/data/demand_sweep.svg)

<details>
<summary><strong>Full 4-Phase Crossings Table (strictly vs <code>dr_ft</code> best validation FT)</strong></summary>

| Condition | `dr_ft` (best FT) | GridSmith OAC | Δ % vs `dr_ft` | 95% CI (s) / Days | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h headline (optA_only default, n=3) | 63.23 s | **42.02 s** | **-33.55%** | 3 of 3 days | 3/3 | `way better` |
| 24 h headline (optA_m6_180 max-safety, n=3) | 63.23 s | **48.58 s** | **-23.16%** | 3 of 3 days | 3/3 | `way better` |
| Normal Morning (m6_180, n=15) | 72.89 s | **64.86 s** | **-11.02%** | [-9.64, -6.37] | 15/15 | `way better` |
| Normal Evening (m6_180, n=15) | 81.55 s | **60.55 s** | **-25.75%** | [-23.13, -18.91] | 15/15 | `way better` |
| Normal Off-Peak (m6_180, n=15) | 39.59 s | **33.47 s** | **-15.47%** | [-6.75, -5.51] | 15/15 | `way better` |
| Random ±25% Morning (m6_180, n=10) | 71.91 s | **61.04 s** | **-15.11%** | [-13.27, -8.10] | 10/10 | `way better` |
| Random ±25% Evening (m6_180, n=10) | 91.35 s | **62.21 s** | **-31.90%** | [-39.84, -20.45] | 10/10 | `way better` |

- **Safe mode cost (`optA_m6_180` vs `optA_only`, 24 h):** `42.02 s` → `48.58 s` (`+6.56 s`, `+15.61%`).
- **Correlated 10% failure teleports (Round 4):** `optA_only` = FT `0`, OAC `42`, RL `97`, untuned `default_actuated` `39`; **`Safe mode` = `0 / 0 / 0 / 0`**.
- **One-junction Webster hand check:** sim **`29.89 s`** vs Webster **`26.39 s`** (ratio **`1.13`**, `1076` trips).
- **Phase parity note:** adding lead-lag pairs cut FT 24 h delay from `91.99 s` → `63.23 s` (`81.2%` of legacy gap came from collapse hours `[8, 9, 17, 18, 19, 20]`).

</details>

<details>
<summary><strong>Full Demand Sweep Table (10 fresh seeds/scale, vs <code>dr_ft</code>)</strong></summary>

| Scale | `dr_ft` Cycle | `dr_ft` Delay | GridSmith OAC | Δ % | 95% CI (s) | Wins | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.50 | 68 s | 65.04 s | **46.33 s** | **-28.76%** | [-26.04, -12.57] | 10/10 | `way better` |
| 0.65 | 130 s | 67.15 s | **55.58 s** | **-17.23%** | [-12.91, -10.28] | 10/10 | `way better` |
| 0.75 | 140 s | 74.06 s | **62.19 s** | **-16.02%** | [-13.48, -10.08] | 10/10 | `way better` |
| 0.90 | 140 s | 87.62 s | **79.33 s** | **-9.46%** | [-11.06, -5.78] | 10/10 | `under 10%` |

</details>

<details>
<summary><strong>Full 6 Signalised Roundabouts Table (strictly vs <code>ft_best_val</code>)</strong></summary>

> Roundabouts (v8.1, vs tuned fixed-time plan): 24 h `26.55 s` vs `29.45 s` (`-9.9%`, `3 of 3 days`, `OAC wins (<10%)`). Off-peak: `-12.9%` (`15/15`); evening: `-2.5%` (`11/15`); fixed-time is level or slightly ahead at the morning peak (+1.3% round 1, +3.3% round 2). At `1.5x` assumed stress demand both plans collapse `10/10`. Both plans collapse at 1.1x demand with the ring only about 10 % full; the evidence points to the entry approaches, not the ring, as the limit (not directly measured).

| Condition | `ft_best_val` (best FT) | GridSmith OAC (v8.1) | Δ % vs `ft_best_val` | 95% CI (s) / Days | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h headline (v8.1 fixed, n=3) | 29.45 s | **26.55 s** | **-9.9%** | 3 of 3 days | 3/3 | `OAC wins (<10%)` |
| Normal Morning (v8.1, n=15) | 37.27 s | 37.74 s | +1.25% | [-1.15, +2.06] | 7/15 | `within noise / tie` |
| Normal Evening (v8.1, n=15) | 32.48 s | **31.68 s** | **-2.46%** | [-1.36, -0.21] | 11/15 | `OAC wins (<10%)` |
| Normal Off-Peak (v8.1, n=15) | 14.62 s | **12.74 s** | **-12.90%** | [-2.08, -1.67] | 15/15 | `way better` |
| Stress 1.0x Morning (assumed, n=10) | 34.86 s | 35.69 s | +2.39% | [-0.04, +1.81] | 3/10 | `within noise / tie` |
| Stress 1.5x Morning (assumed, n=10) | 329.03 s | 332.29 s | +0.99% | [-4.83, +12.19] | 5/10 | `disqualified (bad events)` |
| Normal Off-Peak (n=15) | **14.68 s** | 19.45 s | +32.50% | [+4.52, +5.02] | 0/15 | `FT wins` |
| Random ±25% Morning (n=10) | **49.13 s** | 52.95 s | +7.78% | [-1.15, +7.56] | 1/10 | `within noise / tie` |
| Random ±25% Evening (n=10) | **39.19 s** | 39.96 s | +1.96% | [-2.17, +3.29] | 2/10 | `within noise / tie` |

*Independent raw-SUMO timing audit (Roundabouts): Round 1 (`v8.1`) **`0 / 1,946,212`**; Round 2 (`v9`) **`0 / 3,073,684`** violations (`0` teleports, `0` collisions).*

*Round 2 (`v9`) did not beat Round 1 (`v8.1`): on 5 fresh 24 h days `v9` scored **`27.02 s`** vs `v8.1` **`26.95 s`** (`5 of 5 days` vs `FT 30.93 s`, no CI for `n < 10`; Round 2 check, 5 days: `26.95 s` vs `30.93 s`, `-12.9%`, not pooled). In round 2, 1 of 15 morning runs jammed for GridSmith (`v8.1`: `39.38 s`, `v9`: `41.74 s`, seed `6216429`); `0` of `15` jammed for the tuned fixed-time plan (`38.12 s`). Both plans collapse at 1.1x demand with the ring only about 10 % full; the evidence points to the entry approaches, not the ring, as the limit (not directly measured). **`v8.1` remains the current result.***

</details>

<details>
<summary><strong>Reference Baselines (Labelled Only — NO Verdict Badge)</strong></summary>

| Network | Baseline | 24 h Delay | Note |
|---|---|---:|---|
| Crossings (v4, 24 h) | `Legacy 4-phase FT (no lead-lag)` | 91.99 s | pre-parity ref; NO badge |
| Crossings (v4, 24 h) | `default_actuated (untuned)` | 57.32 s | untuned ref (Round 4); NO badge |
| Crossings (v4, 24 h) | `GridSmith-RL (experimental, not used in the demo) (optA_only)` | 52.69 s | 0/3 vs OAC (Round 4); NO badge |
| Crossings (v4, 24 h) | `GridSmith-RL (experimental, not used in the demo) (Safe mode)` | 60.85 s | 0/3 vs OAC (Round 4); NO badge |
| Roundabouts (v5, 24 h) | `ft_retuned_30_120 (not best FT)` | 31.04 s | non-best FT ref; NO badge |
| Roundabouts (v5, 24 h) | `default_actuated (untuned)` | 321.13 s | untuned ref; NO badge |
| Roundabouts (v5, 24 h) | `GridSmith-RL (experimental, not used in the demo) (residual)` | 31.79 s | 0/3 vs OAC; NO badge |

</details>
<!-- CLAIMS:END -->

> **Strict badge rule:** Verdict badges (`way better`, `FT wins`, `within noise / tie`, `under 10%`) compare strictly against the **best fixed-time plan on validation** (`dr_ft` for crossings; `ft_best_val` for roundabouts). Other baselines appear only as unbadged reference rows. **`GridSmith OAC`** is a **non-AI** black-box-optimised controller (never called "AI").

---

## RL Deep Dive (v7)

<!-- V7_RL_DEEP_DIVE:START -->
Full formulation, training curves, ablations, unseen-demand generalisation, and interview walkthrough live in the **`RL study`** tab on the live page and in [notes/RL_EXPLAINER.md](notes/RL_EXPLAINER.md).

![GridSmith-RL Training Loop](docs/data/rl_loop.svg)

![RL Training Evidence across existing seeds](docs/data/rl_training_curves.svg)

- **Shared vs joint (burned Gate A test, 15×3):** shared PPO **`49.44 ± 1.39 s`** (`0` collapses, `43/45` vs actuated) vs monolithic joint PPO `65.99 ± 8.61 s` (`[3, 0, 3]` collapses).
- **E3 Equal-budget ablations (`12,800` cycles, `s2b_val_5`):** `direct_queue_rew` **`51.94 ± 0.92 s`** (3/3 qual) · `residual_bbopt` **`46.46 ± 0.11 s`** (3/3 qual) · `direct_delay_rew` **`52.85 ± 2.78 s`** (3/3 qual) · static `bb_opt` ref `46.40 s`.

![E4 Generalisation under unseen held-out demand](docs/data/e4_generalisation.svg)

- **E4 Unseen demand (Safe mode, 60×1 h runs):** `rl_randmix` (3-seed mean) **`77.47 s`** vs `bb_opt_mix` **`64.81 s`** (**`+19.52%`**, 95% CI `[+10.30, +14.84] s`, `4/60`, **`bb_opt_mix wins`**). Unseen 24 h day: `123.00 s` vs `64.26 s` (`+91.41%`, `bb_opt_mix wins`).
- **E4 Raw safety audit (1 Hz lamp-state changes):** `0 / 4,516,404` violations (`0` collisions, `0` teleports across `504` runs).
<!-- V7_RL_DEEP_DIVE:END -->

---

## How It Works

<p align="center">
  <img src="docs/pipeline.svg" alt="GridSmith pipeline: Detectors -> GridSmith OAC -> Hard Safety Layer -> Signals" width="100%" />
</p>

All safety rules are enforced in code at **every 1-second simulation tick** — never learned, never bypassed:

| Rule | Crossings (`v4`) | Roundabouts (`v5`) |
|---|---|---|
| Conflict control | 8 dual-ring left-hand pairs (no right turn vs oncoming straight) | Signals on entries only (1 entry or opposite pair); ring never red |
| Yellow / All-red | `4 s` yellow + `2 s` intergreen clearance | `4 s` yellow + `2 s` intergreen clearance |
| Min / Max green | `8 s` min · `60 s` max | `8 s` min · `60 s` max |
| Empty movements | Skipped unless safety recall fires | Skipped unless safety recall fires |
| Spillback / Ring gate | Hard `80%` downstream fullness gate | Hard `80%` ring-full gate + give-way to circulating traffic |
| Fairness / Sensor safety | Option A recall + **Safe mode** (`180 s` probe green) | Rule 12 cross-road fairness guard (`60 s`) |

---

## Where It Does Not Help

- **2-phase signalised roundabouts (`v5`):** Unlike 4-phase flat crossings, roundabouts have no separate right-turn phase to skip. Against the best validation fixed-time plan (`ft_best_val`), **Current-style fixed-time (assumed) wins `4/6` scenarios** (24 h, morning, evening, off-peak) and **ties `2/6`** (±25% demand mismatch) — **`0` `way better` rows**.
- **Near-saturation crossing demand (`scale = 0.90`):** When queues stay full across most phases, adaptive gains shrink **under 10%** (`−9.46%`, `10/10` seed wins).
- **Correlated sensor failure (without Safe mode):** If *both* stop-bar and upstream detectors miss the same vehicle, Option A alone cannot detect it (`42` teleports vs `0` FT on `optA_only`). Enabling **Safe mode** (`optA_m6_180`) drops teleports to **`0 / 0 / 0 / 0`** at a clean-traffic cost (`+15.61%` over 24 h).

---

## Method and Fairness

- **Phase parity:** Legacy 4-pair fixed-time lacked lead-lag pairs. Upgrading `dr_ft` to full 8-pair dual-ring lead-lag parity cut FT's 24 h delay from **`91.99 s → 63.23 s`** (`81.2%` of the legacy gap came from peak collapse hours).
- **Equal tuning budget:** `dr_ft` received **`324` evaluations/scenario** on validation seeds `710113..718531` vs `bb_opt`'s **`308` evaluations/scenario**.
- **Fresh seed hygiene:** All final numbers use brand-new unused seeds verified via `git grep -wE` (recorded in [notes/seed_registry.md](notes/seed_registry.md)).
- **Paired bootstrap CIs:** 10,000-resample paired 95% confidence intervals on backlog-inclusive delay (`bl_delay_s`), counting vehicles stalled outside the map in entry queues.
- **Independent verification:** [agents/v6_verify_docs.py](agents/v6_verify_docs.py) verifies all `8/8` `.rbz` final frames match raw SUMO `tripinfo.xml` within `0.001–0.057 s`; [tests/test_claims_badges.py](tests/test_claims_badges.py) fails if any badge compares against a non-best baseline.
- **Real GPU performance (`v6.1`, Headless Chrome `159.0.0.0`, D3D11 ANGLE on integrated `Intel(R) UHD Graphics` — RTX 3050 faster still):** Low **`32.4 FPS`** (`41.3 MB`), Medium **`33.3 FPS`** (`42.2 MB`), High **`39.1 FPS`** (`35.6 MB`).

---

## Interactive Screenshots

| 4-Phase Crossings (`v4` Hero + Minimap, toggle `N`) | Roundabouts (`v5`: *Where it does not help*) |
|---|---|
| ![Crossings with live minimap](notes/v61_minimap_crossings.png) | ![Roundabout D2 close-up with minimap](notes/v61_minimap_roundabouts.png) |

---

## Reproduce Locally

### Run the 3D Web App (One Command)
```powershell
python -m http.server 8090 --directory docs --bind 127.0.0.1
```
Open `http://127.0.0.1:8090/`. All assets in `docs/` (`~43 MB`, zero external CDN) work offline. On GitHub, enable **Settings → Pages → Branch: `main`, Folder: `/docs`** (requires a public repo on GitHub Free).

### Rebuild Claims, Assets & Verify
```powershell
python agents/v6_build_claims.py
python agents/v62_make_branding_assets.py
python agents/v6_verify_docs.py
python -m unittest tests/test_claims_badges.py tests/test_roundabout_rules.py tests/test_chandigarh_3x2.py -v
```

### Run Full Python Simulation Stack
1. Install Eclipse SUMO (`winget install --id EclipseFoundation.SUMO -e`) and verify `SUMO_HOME`.
2. `py -3.11 -m venv .venv && .\.venv\Scripts\Activate.ps1 && pip install -r requirements.txt`
3. See [notes/ROADMAP.md](notes/ROADMAP.md), [notes/DECISIONS.md](notes/DECISIONS.md), and [notes/seed_registry.md](notes/seed_registry.md) for the complete experiment trail.

---

## Repo Structure

```text
docs/                # Zero-CDN GitHub Pages app (Three.js, .rbz replays, minimap, claims.json, SVGs)
  data/branding.json # Single source of truth for GridSmith display names
  data/claims.json   # Single source of truth for all numbers & verdict badges
agents/              # Optimisers, GridSmith-RL training, exporters, media builders, verifiers
envs/                # 1-second hard safety kernels (crossings + roundabouts)
baselines/           # Fixed-time, actuated dual-ring, max-pressure, calibration
network/             # Real OSM-geometry 3x2 crossings & 6-roundabout SUMO networks
demand/              # Seeded synthetic route generators (morning / evening / off-peak)
results/             # Saved CSVs, JSONs, charts, audit reports
tests/               # Exhaustive safety, roundabout, and badge regression tests (90+ tests)
notes/               # DECISIONS.md, seed_registry.md, MORNING_REPORT.md, screenshots
```

---

## Limitations & What We Do NOT Claim

**Limitations:**
1. **No pedestrians:** zebra crossings are painted only; pedestrian crossing phases are not simulated.
2. **Not validated against real counts:** demand levels, vehicle mix, and directional peaks are simulation assumptions.
3. **Lane-based traffic:** SUMO lane discipline is used (no sublane filtering for two-wheelers or autos).
4. **Sensor failure:** Option A requires independent counters; correlated failure needs **Safe mode** (`optA_m6_180`).
5. **Detector dependency:** total detector failure requires falling back to fixed-time timing plans.
6. **Crossings cap semantics (`v1-capsemantics`):** in the crossings adaptive controller (`envs/grid_3x2_env.py:800`), configured green caps are effectively `1 s` longer than stated; all reported crossing results describe the controller as it ran; the effect is estimated at `0.5-1.5 %`, not re-measured.

**What we do NOT claim:**
- Real-world Chandigarh travel-time savings or deployment readiness.
- That RL outperformed simple parameter optimisation (**GridSmith OAC** beat **GridSmith-RL** over 24 h).
- That adaptive control helps every junction type (it loses/ties on 2-phase signalised roundabouts).
- Pedestrian safety or sublane two-wheeler filtering.

---

## FAQ

**Is this better than real Chandigarh?**
No — we cannot claim that. This project tests control logic inside a Chandigarh-style simulation using real OpenStreetMap road geometry, synthetic demand assumptions, lane-based driving, and no pedestrians. Evaluating real Chandigarh requires measured traffic counts, mixed lane-less calibration, pedestrian timing, and real signal timing logs.

**Why isn't GridSmith OAC called "AI"?**
Because a non-AI black-box optimiser outperformed the learned PPO policy (**GridSmith-RL**) by `~22–24%` over 24 h (`0/3` RL wins). Naming it truthfully keeps the benchmark honest.

---

## Roadmap
- **Real traffic counts & signal timings:** video counts (morning/evening/off-peak) and current real-world timing logs from Sector 33 corridors.
- **Pedestrians & mixed lane-less traffic:** pedestrian call phases + SUMO sublane calibration for two-wheelers and autos.
- **Detector failure resilience:** hardware-independent health monitoring and automatic fallback triggers.

---

## Credits & Licence
- **Licence:** [MIT License](LICENSE)
- **Map geometry:** `© OpenStreetMap contributors` ([ODbL](https://opendatabasecommons.org/licenses/odbl/))
- **3D rendering:** `Three.js` (MIT License, bundled locally in `docs/vendor/`)
- **Traffic simulator:** Eclipse `SUMO` (EPL-2.0)

---

## Appendix: Display Name → Internal ID Mapping

| Display Name | Internal ID | Role |
|---|---|---|
| **GridSmith** | `Traffic_Management (v6.2)` | Project & interactive 3D replay |
| **GridSmith OAC (Optimised Adaptive Control)** | `bb_opt_coord_actuated` (`v1-capsemantics`) / `bb_opt_v81` | Non-AI black-box-optimised adaptive controller (crossings / roundabouts) |
| **Safe mode** | `optA_m6_180` | Option A vehicle-accounting recall + `180 s` low-volume/right-turn probe green |
| **GridSmith-RL (experimental, not used in the demo)** | `shared_stage_d_3seed` / `residual_ppo_3seed` | Parameter-shared PPO policy (reference only; outperformed by OAC) |
| **Current-style fixed-time (assumed)** | `dr_ft` (crossings) / `ft_best_val` (roundabouts) | Best validation fixed-time baseline used for all verdict badges |
