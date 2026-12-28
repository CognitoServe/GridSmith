# GridSmith — Full Results, Tables & Reference Notes

> **CLAIM LABEL:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

Back to [README.md](../README.md) · Live demo: https://cognitoserve.github.io/GridSmith/

---

## Project at a Glance

<!-- V7_AT_A_GLANCE:START -->
*(Every count below is reproducible directly from files committed in `main`; raw SUMO `.xml` tripinfo files and `.zip` model checkpoints are gitignored and live only as a local snapshot, not in the repo.)*

| Metric | Value | How to reproduce in repo |
|---|---:|---|
| Logged CSV rows under `results/` | **100,158** (across `521` CSV files) | `python -c "import pathlib; cs=list(pathlib.Path('results').rglob('*.csv')); print(len(cs), sum(max(0, sum(1 for _ in p.open())-1) for p in cs))"` |
| Evaluation dataset (`GridSmith-Bench v1`) | **3,506** runs (`190` distinct seeds in `runs.csv`; `231` registered; `24` paired rows) | `python -c "import pandas as pd; print(len(pd.read_csv('dataset_release/gridsmith-bench-v1/results/runs.csv')))"` |
| Raw-audited phase changes (disjoint total) | **9,568,379** across **847** runs (`0` violations) | Sum in `docs/data/claims.json` (`roundabout_raw_audit` + `rl_study.by_the_numbers`) |
| Unit test modules | **21** test files (**112** tests; `.\.venv\Scripts\python.exe -m unittest discover -s tests`) | `.\.venv\Scripts\python.exe -m unittest discover -s tests` *(venv has `sumo_rl`)* |

*Audit breakdown (zero overlap between sets): Roundabouts v5 Round 3 **`32,079`** (`9` runs) + Crossings v7 E4 **`4,516,404`** (`504` runs) + Roundabouts v8.1 **`1,946,212`** (`184` runs) + Roundabouts v9 **`3,073,684`** (`150` runs) = **`9,568,379`** (`0` violations). Local snapshot, not in repo: `results/` on the build machine also held **`5,843`** un-committed `.xml` tripinfo outputs and `.zip` checkpoints excluded by `.gitignore`.*
<!-- V7_AT_A_GLANCE:END -->

---

## Key Results & Full Tables

<!-- CLAIMS:START -->
*(Synced from `docs/data/claims.json`.)*

1. **4-phase crossings (24 h, Safe mode, `v1-capsemantics`):** **GridSmith OAC** cuts backlog-inclusive delay from **63.23 s → 48.58 s** (**`-23.16%`**, **3 of 3 days**, `0` bad events) vs the tuned fixed-time plan (`dr_ft`).
2. **Signalised roundabouts (24 h, `v8.1`):**
   - **Headline:** **`26.55 s` vs `29.45 s`** (**`-9.9%`**, **3 of 3 days**, `OAC wins (<10%)`; pre-fix v5 controller was `33.79 s`).
   - **By time of day:** off-peak **`-12.9%` (`15/15`)**; evening **`-2.5%` (`11/15`, unconfirmed: stronger baseline found after test)**; fixed-time is level or slightly ahead at the morning peak (`+1.3%` round 1, `+3.3%` round 2).
   - **Fixes & audit:** `+1 s` pre-step `elapsed` off-by-one fixed, optional synchronised pairs added, `0.000 s` **equivalence test** passed across `30/30` validation runs, and **`0` violations / `1,946,212` audited changes**.
   - **Capacity limit:** Both plans collapse at `1.1x` demand with the ring only `9.4%` full; the evidence points to the entry approaches, not the ring, as the limit (not directly measured).
3. **High-demand limit (`scale = 0.90`):** crossing gains narrow **under 10%** (**`-9.46%`**, `10/10` wins) as queues saturate.

![Per-scenario delay reduction: Roundabouts vs Crossings](data/per_scenario_gains.svg)

![Demand sweep chart](data/demand_sweep.svg)

### Full 4-Phase Crossings Table (strictly vs `dr_ft` best validation FT)

| Condition | Tuned FT (`dr_ft`) | GridSmith OAC | Δ % vs `dr_ft` | 95% CI (s) / Days | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h headline (`optA_only` default, n=3) | 63.23 s | **42.02 s** | **-33.55%** | 3 of 3 days | 3/3 | not recommended, see Safe mode |
| 24 h headline (`optA_m6_180` Safe mode, n=3) | 63.23 s | **48.58 s** | **-23.16%** | 3 of 3 days | 3/3 | `way better` |
| Normal Morning (Safe mode, n=15) | 72.89 s | **64.86 s** | **-11.02%** | [-9.64, -6.37] | 15/15 | `way better` |
| Normal Evening (Safe mode, n=15) | 81.55 s | **60.55 s** | **-25.75%** | [-23.13, -18.91] | 15/15 | `way better` |
| Normal Off-Peak (Safe mode, n=15) | 39.59 s | **33.47 s** | **-15.47%** | [-6.75, -5.51] | 15/15 | `way better` |
| Random ±25% Morning (Safe mode, n=10) | 71.91 s | **61.04 s** | **-15.11%** | [-13.27, -8.10] | 10/10 | `way better` |
| Random ±25% Evening (Safe mode, n=10) | 91.35 s | **62.21 s** | **-31.90%** | [-39.84, -20.45] | 10/10 | `disqualified (bad events)` *(1 collapse on seed `2254449`, vs 2 for `dr_ft`)* |

- **Safe mode cost (`optA_m6_180` vs `optA_only`, 24 h):** `42.02 s` → `48.58 s` (`+6.56 s`, `+15.61%`).
- **Correlated 10% failure teleports (Round 4):** `optA_only` = FT `0`, OAC `42`, RL `97`, untuned `default_actuated` `39`; **Safe mode = `0 / 0 / 0 / 0`**.
- **One-junction Webster hand check:** sim **`29.89 s`** vs Webster **`26.39 s`** (ratio **`1.13`**, `1,076` trips).
- **Phase parity note:** adding lead-lag pairs cut FT 24 h delay from `91.99 s` → `63.23 s` (`81.2%` of the legacy gap came from collapse hours `[8, 9, 17, 18, 19, 20]`).
- **Crossings baseline history (exact numbers & sources):** early Round 4 default recall (`optA_only`, `43.06 s`) vs legacy 4-phase FT (`106.06 s`) looked like `-59.4%` (`results/v4_crossing_r4/part2_24h_headline_stats.json`). Re-running on Round 5 fresh days, legacy 4-phase FT without lead-lag was `91.99 s` (`results/v6_round5/gate_x2_summary.json`); adding lead-lag parity cut tuned FT to `63.23 s`, and Safe mode (`optA_m6_180`) scored `48.58 s` (`-23.2%`, `results/v6_round5/dr_ft_parity_24h.csv`).

### Full Demand Sweep Table (10 fresh seeds/scale, vs `dr_ft`)

| Scale | `dr_ft` Cycle | Tuned FT (`dr_ft`) | GridSmith OAC | Δ % | 95% CI (s) | Wins | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.50 | 68 s | 65.04 s | **46.33 s** | **-28.76%** | [-26.04, -12.57] | 10/10 | `way better` |
| 0.65 | 130 s | 67.15 s | **55.58 s** | **-17.23%** | [-12.91, -10.28] | 10/10 | `way better` |
| 0.75 | 140 s | 74.06 s | **62.19 s** | **-16.02%** | [-13.48, -10.08] | 10/10 | `way better` |
| 0.90 | 140 s | 87.62 s | **79.33 s** | **-9.46%** | [-11.06, -5.78] | 10/10 | `under 10%` |

*The demand-sweep fixed-time plan is chosen from 8 cycle lengths (68–150 s); 150 s was tested and lost.*

### Full 6 Signalised Roundabouts Table — Current `v8.1` (strictly vs `ft_best_val`)

| Condition | Tuned FT (`ft_best_val`) | GridSmith OAC (`v8.1`) | Δ % vs `ft_best_val` | 95% CI (s) / Days | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h headline (`v8.1` fixed, n=3) | 29.45 s | **26.55 s** | **-9.9%** | 3 of 3 days | 3/3 | `OAC wins (<10%)` |
| Normal Morning (`v8.1`, n=15) | 37.27 s | 37.74 s | +1.25% | [-1.15, +2.06] | 7/15 | `within noise / tie` |
| Normal Evening (`v8.1`, n=15) | 32.48 s | **31.68 s** | **-2.46%** | [-1.36, -0.21] | 11/15 | `unconfirmed: stronger baseline found after test` |
| Normal Off-Peak (`v8.1`, n=15) | 14.62 s | **12.74 s** | **-12.90%** | [-2.08, -1.67] | 15/15 | `way better` |
| Stress 1.0x Morning (assumed, n=10) | 34.86 s | 35.69 s | +2.39% | [-0.04, +1.81] | 3/10 | `within noise / tie` |
| Stress 1.5x Morning (assumed, n=10) | 329.03 s | 332.29 s | +0.99% | [-4.83, +12.19] | 5/10 | `disqualified (bad events)` |

*Round 2 (`v9`) did not beat Round 1 (`v8.1`): on 5 fresh 24 h days `v9` scored **`27.02 s`** vs `v8.1` **`26.95 s`** (`5 of 5 days` vs `FT 30.93 s`, no CI for `n < 10`; Round 2 check, 5 days: `26.95 s` vs `30.93 s`, `-12.9%`, not pooled). On 15 fresh morning seeds `v9` scored **`41.74 s`** vs `v8.1` **`39.38 s`** (`FT 38.12 s`). Collapse = throughput under 95% of demand or entry backlog growth over 25 vehicles. On round-2 morning seed `6216429`, fixed-time was `51.46 s` (not flagged, longest wait `509 s`), `v8.1` was `53.18 s` (flagged, longest wait `315 s`), and `v9` was `60.36 s` (flagged); both plans were near the threshold (`0` teleports, `0` collisions, `0` safety violations). **`v8.1` remains the current result.***

*Validation-only fixed-time fairness check (`v5_val_5`, `n = 5`, no CIs printed, `ft_best_val` unchanged):* A wider-range `[28, 125] s` fixed-time re-search with `128` evaluations per scenario did not beat the current `90 s` `ft_best_val` plan (`morning`: `92 s`, `D=(57,23)`, `U=(52,28)`, `43.98 s` bl, `2/5` collapses vs `36.78 s`, `0/5` collapses; `evening`: `97 s`, `D=(58,27)`, `U=(55,30)`, `36.24 s` vs `32.22 s`, both `0/5` collapses), showing that the 9-parameter random search is noisy at `128` evaluations. A clean proportional cycle scan (`50, 60, 70, 80, 88, 90 s`, keeping `ft_best_val` split proportions and offsets `0`, `0` bad events across all `60` runs) found: **morning** `76.31 s` (`5/5` col) / `56.83 s` (`5/5` col) / `43.56 s` (`3/5` col) / `38.12 s` (`0/5` col) / `36.76 s` (`0/5` col, seeds `36.14, 33.82, 37.06, 33.23, 43.55`) / `36.78 s` current (`0/5` col, seeds `37.42, 37.04, 36.21, 32.79, 40.43`); **evening** `50.57 s` (`3/5` col) / `37.76 s` (`0/5` col) / `32.24 s` (`0/5` col) / `31.00 s` (`0/5` col, seeds `31.48, 34.62, 26.51, 34.14, 28.25`) / `32.36 s` (`0/5` col) / `32.23 s` current (`0/5` col, seeds `32.78, 33.43, 28.87, 34.87, 31.18`). In morning peak, `88 s` essentially ties `90 s`; in evening peak, `80 s` (outside the original `90–120 s` grid) was `1.23 s` lower than `90 s` on `4/5` validation seeds (`ft_best_val` is kept unchanged and no test seeds were touched). Full per-seed data live in `results/v10_ft_fairness_val/`.

### Old v5 Roundabout Controller (superseded, defective — NO badge)

| Historical condition (pre-fix `v5`) | Tuned FT (`ft_best_val`) | Old `v5` adaptive (`bb_opt_widened`) | Δ % | 95% CI (s) | Wins |
|---|---:|---:|---:|---:|---:|
| Normal Off-Peak (`v5`, n=15) | 14.68 s | 19.45 s | +32.50% | [+4.52, +5.02] | 0/15 |
| Random ±25% Morning (`v5`, n=10) | 49.13 s | 52.95 s | +7.78% | [-1.15, +7.56] | 1/10 |
| Random ±25% Evening (`v5`, n=10) | 39.19 s | 39.96 s | +1.96% | [-2.17, +3.29] | 2/10 |

### Reference Baselines (Labelled Only — NO Verdict Badge)

| Network | Baseline | 24 h Delay | Note |
|---|---|---:|---|
| Crossings (v4, 24 h) | Legacy 4-phase fixed-time (no lead-lag) | 91.99 s | pre-parity reference; no badge |
| Crossings (v4, 24 h) | Default actuated (untuned) | 57.32 s | untuned reference (Round 4); no badge |
| Crossings (v4, 24 h) | GridSmith-RL (experimental, default recall) | 52.69 s | 0 of 3 days vs OAC (Round 4); no badge |
| Crossings (v4, 24 h) | GridSmith-RL (experimental, Safe mode) | 60.85 s | 0 of 3 days vs OAC (Round 4); no badge |
| Roundabouts (v5, 24 h) | Retuned fixed-time (30–120 s cycle) | 31.04 s | non-best fixed-time reference; no badge |
| Roundabouts (v5, 24 h) | Default actuated (untuned) | 321.13 s | untuned reference; no badge |
| Roundabouts (v5, 24 h) | GridSmith-RL (experimental, residual) | 31.79 s | 0 of 3 days vs OAC; no badge |
| Roundabouts (v8.1, 24 h) | GridSmith OAC (pre-fix v5 reference) | 33.79 s | before `v8.1` fixes (same 3 days); no badge |
| Roundabouts (v9, 24 h) | Round 2 check (`v8.1`, 5 fresh days) | 26.95 s | vs FT `30.93 s` (`-12.9%`, 5 of 5 days, not pooled); no badge |
| Roundabouts (v9, 24 h) | GridSmith OAC (Round 2, not promoted) | 27.02 s | vs FT `30.93 s` (5 fresh days); no badge |
<!-- CLAIMS:END -->

---

## RL Deep Dive (v7)

<!-- V7_RL_DEEP_DIVE:START -->
Full formulation, training curves, ablations, unseen-demand generalisation, and walkthrough live on the **`Research`** page ([research.html](research.html)) and in [notes/RL_EXPLAINER.md](../notes/RL_EXPLAINER.md). Every number below is generated from `docs/data/claims.json`.

![GridSmith-RL Training Loop](data/rl_loop.svg)

![RL Training Evidence across existing seeds](data/rl_training_curves.svg)

- **Shared vs joint (burned Gate A test, 15×3):** shared PPO **`49.44 ± 1.39 s`** (`0` collapses, `43/45`, `-20.70%` vs **untuned actuated dual-ring (`62.34 s`)**) vs monolithic joint PPO `65.99 ± 8.61 s` (`[3, 0, 3]` = `6` collapses). *(This comparison is against untuned actuated dual-ring, not fixed-time; the tuned fixed-time comparison is the unseen-demand test below.)*
- **E3 Equal-budget ablations (`12,800` cycles, `s2b_val_5`):** `residual_bbopt` **`46.46 ± 0.11 s`** (3/3 qual) · `direct_queue_rew` `51.94 ± 0.92 s` (3/3 qual) · `direct_delay_rew` `52.85 ± 2.78 s` (3/3 qual) · static `bb_opt` ref `46.40 s`.

![E4 Generalisation under unseen held-out demand](data/e4_generalisation.svg)

- **E4 Unseen demand (Safe mode, 60×1 h runs):** `rl_randmix` (3-seed mean) **`77.47 s`** vs `bb_opt_mix` **`64.81 s`** (**`+19.52%`**, 95% CI `[+10.30, +14.84] s`, `4/60`, **optimiser wins**); vs `dr_ft_mix` (`93.16 s`, **`-16.84%`**, `58/60`) and `dr_ft_nom` (`94.68 s`, **`-18.18%`**, `53/60`). Unseen 24 h day: `123.00 s` vs `bb_opt_mix` `64.26 s` (**`+91.41%`**, `0/3`, RL failed a full 24 h day).
- **E4 Raw safety audit (1 Hz lamp-state changes):** `0 / 4,516,404` violations (`0` collisions, `0` teleports across `504` runs).
<!-- V7_RL_DEEP_DIVE:END -->

---

## Method & Seed Hygiene
- **Separate seed pools:** Most fresh evaluation sets are recorded in `notes/seed_registry.md` and verified unused before running. *(Historical typo disclosure: `notes/seed_registry.md:13` originally wrote `2010113, 2012217, 2014319` for `v4x_r4_24h_3`, whereas `agents/v4x_r4_part2_fresh_test.py:74` actually executed `2010113, 2020227, 2030341`; an appended footnote records the exact executed IDs.)*
- **Independent verification:** [agents/v6_verify_docs.py](../agents/v6_verify_docs.py) verifies `.rbz` final frames match raw SUMO `tripinfo.xml` (check `[2]` was run at `v6.1` and now prints a clear `SKIPPED` notice whenever historical local export XMLs are absent from `main`).

---

## FAQ
- **How did GridSmith OAC compare head-to-head with GridSmith-RL?** On the same-seed Round 4 24 h day, OAC beat RL **`43.06 s` vs `52.69 s`** (default recall) and **`49.25 s` vs `60.85 s`** (Safe mode), winning `3 of 3 days` in both modes.
- **Why isn't GridSmith OAC called "AI"?** Because it is an optimisation-based adaptive controller that tunes timing parameters with black-box search, not a learned neural network. Only the experimental PPO controller (`GridSmith-RL`) is learned.
- **Is this better than real Chandigarh?** No — synthetic SUMO demand, lane-based driving, no pedestrians, and no real signal logs.

---

## Appendix: Display Name → Internal ID Mapping

| Display Name (as shown on site) | Internal ID | Role |
|---|---|---|
| **GridSmith** | `Traffic_Management` (`v8.1` / `v9`) | Project & interactive 3D replay |
| **GridSmith OAC** | `bb_opt_coord_actuated` (`v1-capsemantics`) / `bb_opt_v81` | Optimisation-based adaptive controller (crossings / roundabouts) |
| **GridSmith OAC (Safe mode)** | `optA_m6_180` | Option A vehicle-accounting recall + `180 s` low-volume probe green |
| **GridSmith-RL (experimental)** | `shared_stage_d_3seed` / `residual_ppo_3seed` | Parameter-shared PPO policy (reference only; outperformed by OAC) |
| **Tuned fixed-time plan** | `dr_ft` (crossings) / `ft_best_val` (roundabouts) | Best validation fixed-time baseline used for all verdict badges |
