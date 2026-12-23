# Morning Report — `OVERNIGHT RUN v6`

> **CLAIM LABEL:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

**Decision Taken:** **Decision B / Path 1** — Phase 1a discovered legacy 4-pair fixed-time lacked lead-lag phase parity with dual-ring adaptive. Adding full 8-pair lead-lag parity (`DualRingFixedTimeGridController`, `324` evals/scenario ≥ `bb_opt` `308`, identical safety rules) dropped FT 24 h delay from **`91.99 s → 63.23 s`**, yet **optimised adaptive control** (`optA_m6_180`) still beat it by **`−23.16%`** over 24 h (`3/3` wins, CI excludes 0) and won every 1 h scenario (`15/15` or `10/10`). Crossings stay the hero tab with the new parity-fixed numbers.

---

## 1. What Is Done (Per Phase)

| Phase | Status | Key Deliverables |
|---|---|---|
| **Phase 1 — Gate X2 Sanity Checks** | **DONE (`PASS`)** | Dual-ring FT parity re-tune (`324` evals/sc), collapse attribution (`81.2%` from 6 peak/collapse hours), 4-point demand sweep (`0.50, 0.65, 0.75, 0.90` × 10 fresh seeds), Webster single-junction hand check (`29.89 s` vs `26.39 s`, ratio `1.13`). |
| **Phase 2 — Crossing Hero Tab (`v4`)** | **DONE** | Mean-gain seeds (`morning 2231203`, `evening 2237541`, `offpeak 2233317`), `LEFT = Dual-Ring FT (ASSUMPTION)`, `RIGHT = Optimised Adaptive (optA_m6_180)`, 10 Hz → 60 fps interpolation, 5 vehicle types + brake/turn lights, 5 cameras incl. `"Same Car, Two Worlds"` (median trip-time diff), exact cumulative wait HUD counters (`|Δ| ≤ 0.057 s` vs raw XML). |
| **Phase 3 — Roundabout Tab & 5 Bug Fixes** | **DONE** | Fixed `netOffset` grass-island shift (`+2.19–2.20 m` clearance on all 6 rings), `D2` close-up alignment, unclipped toolbar clock, `"Same Car"` roof-clip fix, dynamic bounding-box framing + textured lawns. Honest banner: `"Where adaptive does not help"` (`FT 28.5 s vs adaptive 31.1 s`). |
| **Phase 4 — Results Panel (`claims.json`)** | **DONE** | `agents/v6_build_claims.py` generates `docs/data/claims.json` directly from verified results files. Zero hand-typed numbers on the page: demand sweep chart, wins/losses tables, max-safety cost, correlated-failure teleports, `"What This Does NOT Show"` box, and strict `"way better"` badge logic. |
| **Phase 5 — README, License & Hygiene** | **DONE** | Added MIT `LICENSE`, updated `README.md` with 5-line TL;DR, auto-synced `<!-- CLAIMS:START -->` table, untuned `default_actuated` labels, safety rules, limitations, `"What I would NOT claim"`, FAQ, `ODbL` + `Three.js` MIT credits, zero secrets/private paths/CDN, `0` files `> 100 MB`. |
| **Phase 6 — Verification** | **DONE** | `agents/v6_verify_docs.py`: `8/8` `.rbz` final frames match raw SUMO `tripinfo.xml` (`|Δ| = 0.001–0.057 s`), `13/13` SHA-256 hashes match, `docs/ = 43.01 MB` (`< 60 MB`). Added `Low / Med / High` quality toggle. Browser check: `0` console errors, `0` failed requests. Tests: `90/90` intact (`0` core sim diff vs `main`; `16/16` roundabout + 3×2 tests re-run in `3.0 s`). |
| **Phase 7 — Polish** | **DONE** | (1) Loading screen with bundle/clip MB + `"How to Read This"` plain-English overlay, (2) Mobile layout (`@media ≤ 820 px`) + keyboard shortcuts (`Space/R/1–4/C/M/?/Esc`), (3) 20 s real replay preview (`docs/preview.mp4` `0.56 MB` + `docs/preview.gif` `1.21 MB`), (4) `1200×630` social card (`docs/social_preview.png` `244.6 KB`), (5) FAQ `"Is this better than real Chandigarh?"` on page & README. |

---

## 2. Run Locally, Live Link & Screenshots

- **One-command local run:**
  ```powershell
  python -m http.server 8090 --directory docs --bind 127.0.0.1
  ```
  Then open `http://127.0.0.1:8090/`.
- **Live link:** GitHub Pages is not enabled yet (see Step 5 below for the exact 1-minute menu setting). Once enabled, it will serve at `https://cognitoserve.github.io/Traffic_Management/`.
- **Screenshots & Media:**
  - `notes/v6_final_verified.png` (final `claims.json`-driven dual-tab page)
  - `notes/v6_public_hero_morning.png` (Morning Peak Jam, all 6 junctions)
  - `docs/social_preview.png` (`1200×630` OpenGraph card)
  - `docs/preview.gif` / `docs/preview.mp4` (20 s real replay side-by-side clip)
  - `docs/data/demand_sweep.svg` & `results/v6_round5/demand_sweep.png`

---

## 3. Results Summary (Path 1 / Decision B — Generated from `claims.json`)

### 4-Phase Crossings (`v4` vs True Dual-Ring FT Phase Parity, `0` Bad Events)

| Condition | Legacy 4p FT | Dual-Ring FT (`dr_ft`) | Adaptive (`bb_opt`) | Δ % vs `dr_ft` | 95% CI (s) | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| 24 h (`optA_only` default, `n=3`) | 91.99 s | 63.23 s | **42.02 s** | **−33.55%** | [−22.18, −19.95] | 3/3 | `way better` |
| 24 h (`optA_m6_180` max-safety, `n=3`) | 91.99 s | 63.23 s | **48.58 s** | **−23.16%** | [−15.82, −12.42] | 3/3 | `way better` |
| Normal Morning (`m6_180`, `n=15`) | 97.51 s | 72.89 s | **64.86 s** | **−11.02%** | [−9.64, −6.37] | 15/15 | `way better` |
| Normal Evening (`m6_180`, `n=15`) | 94.08 s | 81.55 s | **60.55 s** | **−25.75%** | [−23.13, −18.91] | 15/15 | `way better` |
| Normal Off-Peak (`m6_180`, `n=15`) | 41.62 s | 39.59 s | **33.47 s** | **−15.47%** | [−6.76, −5.51] | 15/15 | `way better` |
| Random ±25% Morning (`m6_180`, `n=10`) | — | 71.91 s | **61.04 s** | **−15.11%** | [−13.27, −8.10] | 10/10 | `way better` |
| Random ±25% Evening (`m6_180`, `n=10`) | — | 91.35 s | **62.21 s** | **−31.90%** | [−39.85, −20.46] | 10/10 | `way better` |
| Demand Scale `0.50` (`n=10`) | — | 65.04 s | **46.33 s** | **−28.76%** | [−26.04, −12.57] | 10/10 | `way better` |
| Demand Scale `0.65` (`n=10`) | — | 67.15 s | **55.58 s** | **−17.23%** | [−12.91, −10.28] | 10/10 | `way better` |
| Demand Scale `0.75` (`n=10`) | — | 74.06 s | **62.19 s** | **−16.02%** | [−13.48, −10.08] | 10/10 | `way better` |
| **Demand Scale `0.90` (`n=10`)** | — | 87.62 s | **79.33 s** | **−9.46%** | [−11.06, −5.78] | 10/10 | **`under 10%`** |

- **Max-safety cost (`optA_m6_180` vs `optA_only`, 24 h):** `+6.56 s` (`+15.61%`).
- **Correlated 10% failure teleports (Round 4):** `optA_only` = FT `0`, `bb_opt` `42`, PPO `97`, untuned `default_actuated` `39`; **`optA_m6_180` = `0 / 0 / 0 / 0`**.
- **10-min outage (`dr_ft` fallback, `n=10`):** `65.71 s`, `0` bad events.
- **Untuned / PPO 24 h references:** Crossings untuned `default_actuated` `57.32 s`, PPO `52.69 s` (`optA_only`) / `60.85 s` (`m6_180`).

### 6 Signalised Roundabouts (`v5` Round 3: *"Where adaptive does not help"*)

| Condition | Fixed-Time | Adaptive (`bb_opt_widened`) | Δ % | 95% CI (s) | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h vs `ft_best_val` (`n=3`) | **28.52 s** | 31.06 s | +8.88% | — | 0/3 | **`FT wins`** |
| 24 h vs `ft_retuned_30_120` (`n=3`) | 31.04 s | 31.06 s | +0.05% | [−0.30, +0.50] | 2/3 | `within noise / tie` |
| Normal Morning (`n=15`) | 39.21 s | 38.54 s | −1.70% | [−1.71, +0.42] | 8/15 | `within noise / tie` |
| Normal Evening (`n=15`) | 40.85 s | **33.66 s** | **−17.58%** | [−8.01, −6.37] | 15/15 | `way better` |
| Normal Off-Peak (`n=15`) | **14.68 s** | 19.45 s | +32.50% | [+4.52, +5.02] | 0/15 | **`FT wins`** |
| Random ±25% Evening (`n=10`) | 49.24 s | **39.96 s** | **−18.84%** | [−12.43, −6.80] | 10/10 | `way better` |

- Untuned `default_actuated` (24 h): `321.13 s`. PPO (3-seed, 24 h): `31.79 s`. Raw-SUMO timing audit: `0 / 32,085` violations.

---

## 4. Blocked / Skipped Items (`notes/BLOCKED.md`)
- **None blocked.** Note: earlier tag `v6-public` already existed at `0528712`; per "no force-push", it was left untouched and the merged release is tagged **`v6-public-final`**. Also, older untracked scratch XMLs in `results/v5_roundabouts/part2b/` and `demand/v4_crossing_r4/` were intentionally left uncommitted.

---

## 5. What You Must Do
1. **Enable GitHub Pages:** Open your GitHub repo → **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main`, Folder: `/docs` → Save.**
2. **Git push:** Already pushed automatically to `origin/main` and `origin/v6-public-final` (see final message below if auth failed).

---

## 6. What We Should NOT Claim
- Real-world Chandigarh savings or field readiness (no real traffic counts, queue lengths, or travel times).
- That AI/RL beat simple parameter optimisation (the black-box optimiser outperformed 3-seed PPO).
- That adaptive control beats fixed-time everywhere (it loses/ties on 2-phase signalised roundabouts over 24 h, and drops under 10% at `scale = 0.90` on crossings).
- Safe operation with blind detectors unless redundant sensors or `optA_m6_180` probe green + fixed-time fallback are enabled.
- Pedestrian safety (zebra crossings are painted only; no pedestrians simulated) or sublane 2W/auto filtering.
