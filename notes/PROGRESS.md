# Progress Log — Chandigarh 3×2 Grid Full Run

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*
> Never write "validated in Chandigarh". Safety rules unchanged (`yellow 4 s`, `all-red 2 s`, `min_green 8 s`, `max_green 60 s`, `skip_empty`, `spillback 0.80`, Option A recall). Pedestrians are **NOT modelled**.

---

## PART 1: Fix the Evaluation (Stage 2b) — **GATE A PASSED**

### 1. Stage 2 Audit Answers
- **Was `s630000` chosen on the 10 eval seeds?** **No.** It was selected strictly on Stage 2 validation seeds `[650113..658531]` (`val_wait = 57.717 s` vs `62.955 s` for `s620000` and `61.004 s` for `s640000`).
- **Stage 2 re-reported with backlog-inclusive delay** (`departDelay + waitingTime` across finished, unfinished, and undeparted vehicles; full per-approach table in `results/chandigarh_3x2/stage2b/stage2_per_approach_waits.csv`):
  - `fixed_time_webster`: `avg_wait = 119.78 s` → `bl_delay = 163.51 s` (`20/30` collapsed)
  - `coordinated_actuated`: `86.67 s` → `128.20 s` (`10/30` collapsed)
  - `actuated_dual_ring`: `63.47 s` → `65.21 s` (`2/30` collapsed)
  - `frozen_stage_d_v2_zeroshot`: `58.99 s` → `60.66 s` (`4/30` collapsed)
  - `retuned_stage_d` 3-seed mean ± SD: `65.49 ± 4.45 s` wait → **`68.72 ± 6.33 s`** backlog-inclusive (`s620000: 73.74`, `s630000: 61.62`, `s640000: 70.80`).
- **Why all 4 `frozen_stage_d_v2_zeroshot` collapses happened:** 100% occurred on **2-lane Udyog Path** outer entry stubs (`morning`: `U_SE_to_U3` on seeds `662231/666449/670667`, `33/38/45` undeparted; `evening`: `U_NW_to_U1` on seed `672773`, `30` undeparted). Frozen `Stage D v2` was trained on a 3-lane corridor and applies 3-lane timing to 2-lane Udyog Path carrying the same `825 vph` peak load.
- **Why the retuned joint policy had `±4.45 s` (`±6.33 s` bl) spread:** Huge `357-D → 85-D` joint continuous action space trained for only `25,600` cycle steps (~`1,700` episodes, `2` checkpoints/seed). `s620000` picked the half-trained `12.8k` checkpoint (`25.6k` rejected with `3` collapses); `s640000` suffered high morning variance (`102.86 ± 45.88 s`, `max 195.2 s`).

### 2. Fair Coordinated Fixed-Time Baseline (chosen on `s2b_val_5 = [710113..718531]`)
- Initial Webster-ratio sweep cut off-peak to **`42.63 s`** (`C64_O0_B0`, `0/5` collapsed) but starved cross SL in peaks (`P3=13–15 s`, `maxW=1470 s`).
- Balanced peak-split refinement fixed that (`P1_54_18_24_12_O68`: `C=132 s`, `D=[54,18,24,12]`, `U=[58,16,22,12]`, green-wave offset `68 s`):
  - Morning val: `83.93 s` bl (`0/5` collapsed, `98.49%` tput)
  - Evening val: `90.83 s` bl (`0/5` collapsed vs `122.23 s` with `offset=0`)
  - Off-peak val: `42.63 s` bl (`0/5` collapsed, `100.19%` tput)

### 3. Parameter-Shared 6-Junction Stage D Policy (`envs/stage_d_shared_env.py`)
- **Architecture:** ONE single-head MLP (`[128, 128]`) shared across all 6 junctions (`104-D` obs: `48` own movements + `3` road-type id `[is_dakshin_3l, is_udyog_2l, has_cross_nbr]` + `4×11` padded neighbour slots with mask bits + `9` context including per-junction entry backlog; `16-D` cycle-level tuning action). Same simulator-cycle budget per seed (`25,600` cycles = `153,600` per-junction PPO transitions/seed, `~35–46 min`/seed). Single-head was rock-solid, so separate dual-head variant was not needed.
- **Validation (`s2b_val_5`):**
  - `seed_720000`: `50.705 s` bl (`51.314 s` wait, `0/0/0/0`, `45.82 min`)
  - `seed_730000`: `50.321 s` bl (`50.929 s` wait, `0/0/0/0`, `34.85 min`)
  - `seed_740000`: **`48.056 s` bl** (`48.590 s` wait, `0/0/0/0`, `42.22 min` — val-selected best)
  - **3-seed val mean ± SD:** `49.69 ± 1.43 s` (`0/45` collapses).

### 4. Stage 2b Fresh Test Results (`s2b_test_15 = [750113..779657]`, 405 runs, **BURNED after this evaluation**)
**`0` teleports, `0` collisions, `0` safety violations across all `405/405` runs.**

| Group | n Seeds | Avg Wait (s) | Backlog-Incl Delay (s) | Δ bl vs Actuated (95% Bootstrap CI) | % vs Actuated (95% CI) | Wins (paired / raw) | Collapsed (/45) | GATE A |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fair_coordinated_ft` | 1 | `72.31` | `75.13` | `+12.79 [+10.36, +15.40]` | `+20.52% [+16.62, +24.70]` | `3/45` | `7.0` | — |
| `actuated_dual_ring` | 1 | `62.42` | `62.34` | baseline | `0.00%` | — | `0.0` | — |
| `frozen_stage_d_v2_zeroshot` | 1 | `57.27` | `57.13` | `-5.21 [-7.98, -2.55]` | `-8.35% [-12.80, -4.09]` | `33/45` | `1.0` | FAIL (collapse > 0) |
| `retuned_joint_3seed` | 3 | `64.94 ± 7.16` | `65.99 ± 8.61` | `+3.65 [-0.18, +7.76]` | `+5.86% [-0.29, +12.45]` | `22/45` (`81/135`) | `2.0 [3,0,3]` | FAIL |
| **`shared_stage_d_3seed`** | **3** | **`50.00 ± 1.43`** | **`49.44 ± 1.39`** | **`-12.91 [-15.90, -10.02]`** | **`-20.70% [-25.51, -16.07]`** | **`43/45` (`127/135`)** | **`0.0 [0,0,0]`** | **PASS** |

- **Problems fixed during Part 1:** (1) Initial FT sweep starved cross roads -> added balanced peak-split refinement. (2) One-line pandas merge suffix bug at the very end of `stage2b_eval_gate_a.py` after all 405 sims completed -> fixed in both `stage2b_eval_gate_a.py` and `stage4_final_verify.py` and aggregated from saved CSV.
- **Wall-clock time (Part 1):** Diagnostics ~1 min, FT sweeps ~17 min, shared PPO training (3 seeds) ~123 min, Stage 2b eval (405 runs) ~22 min (total ~2h43m).

---

## PART 2: Robustness & Safety Layer (Stage 3) — **PAUSED AT GATE B (Awaiting Owner Decision)**

Tested validation-selected `shared_stage_d` (`seed_740000`, no retraining) vs `actuated_dual_ring` using deterministic SHA-256 vehicle visibility (`DeterministicHashSensorFeed`) on Stage 3 val (`s3_val_5 = [810113..818531]`) and test (`s3_test_10 = [820113..839091]`). **Pedestrians are NOT modelled.**

### 1. Why Actuated Got `150` Teleports with Option A vs `122` Without Recall (`synthetic_3j` Goal 1b Proof)
- **Not a recall logic bug (both fired `0.00/h` recalls).** Proved bit-for-bit in Goal 1b (`notes/experiment_log.md`): `SensorFeed`'s shared RNG + early upstream `is_visible()` calls inside Option A shifted which random 10% of cars became invisible (`teleport` correlation `r = 0.0602`). Using hash-based order-independent visibility + an isolated accounting RNG made `no_recall` and `opt_a` bit-for-bit identical (`IDENTICAL = True` on 5/5 extreme seeds).

### 2. Correlated 10% Failure Safety-Layer Trade-Off (`s3_val_5`, 300 runs, `min_green = 8 s` UNCHANGED)

| Safety Layer | Corr 10% Tel (`Act / AI`) | Clean Delay `bl` (`Act / AI`) | Clean Extra Cost (`Act / AI`) | Backstop Firings/h (`Act / AI`) | Hits `0 tel` AND `< 3%`? |
|---|---:|---:|---:|---:|---|
| `optA_only` *(current default)* | `114 / 100` | `62.27 / 47.47 s` | `0.00% / 0.00%` | `0.00 / 0.00` | **NO** (teleports) |
| `optA_r4_240` | `3 / 2` | `66.45 / 51.18 s` | `+6.71% / +7.82%` | `81.33 / 82.20` | **NO** (both) |
| `optA_r4_180` | `2 / 2` | `66.21 / 52.37 s` | `+6.32% / +10.33%` | `135.07 / 136.93` | **NO** (both) |
| `optA_m6_240` | `2 / 0` | `66.03 / 51.58 s` | `+6.04% / +8.66%` | `84.60 / 83.60` | **NO** (Act tel=2, cost>3%) |
| **`optA_m6_180`** | **`0 / 0`** | **`67.15 / 53.38 s`** | **`+7.83% / +12.45%`** | `141.40 / 143.73` | **NO** (cost `> 3%`) |

- **Lane breakdown (`optA_m6_180`, 4,277 clean firings):** **`95.6%` on right turns** (`NE_R 32.2%`, `SW_R 30.9%`, `SE_R 16.3%`, `NW_R 16.2%`), `4.5%` on cross SL (`NE_SL 2.4%`, `SW_SL 2.1%`).
- **Why Gate B STOPS here:** As instructed, *"If no layer reaches 0 teleports under correlated failure at less than 3% cost, report the trade-off table and STOP at Gate B for my decision."* Hard `min_green = 8 s` forces every sparse right-turn probe to burn `8 s` green + `6 s` clearance = `14 s`. Even WITH `optA_m6_180`, `shared_ai` (`53.38 s`) still beats `optA_m6_180 actuated` (`67.15 s`, **`-20.5%`**) and clean `actuated` (`62.27 s`, **`-14.3%`**).

### 3. All Other Robustness Tests (`s3_test_10`, 390 runs + 24-hour run — ALL PASSED)

| Test Suite | Actuated `bl_delay` (s) | Shared AI `bl_delay` (s) | AI vs Actuated | Tel (`Act / AI`) | Col (`Act / AI`) | Viol (`Act / AI`) | Collapsed (`Act / AI`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean (30 runs/ctrl) | `62.01` | **`47.69`** | **`-23.1%`** | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| Sensor noise (indep. upstream, Option A) | `61.03` | **`50.44`** | **`-17.4%`** | **`0 / 0`** | `0 / 0` | `0 / 0` | `0 / 0` |
| AI outage (10 min -> actuated fallback) | — | **`50.43`** | `-18.7%` vs clean Act | `0` | `0` | `0` | `0` |
| Comm loss: 1 junction (`D2`) | — | **`48.22`** | `-22.2%` vs clean Act | `0` | `0` | `0` | `0` |
| Comm loss: all 6 junctions | — | **`49.24`** | `-20.6%` vs clean Act | `0` | `0` | `0` | `0` |
| Dead detector (`D2`, 15 min fallback) | `63.26` | **`49.22`** | **`-22.2%`** | `0 / 0` | `0 / 0` | `0 / 0` | `1 / 0` |
| Stress `+20%` (morning, 10 seeds) | `172.15` | **`83.18`** | **`-51.7%`** | `0 / 0` | `0 / 0` | `0 / 0` | **`10 / 0`** |
| Stress `+35%` (morning, 10 seeds) | `271.96` | **`118.84`** | **`-56.3%`** | `0 / 0` | `0 / 0` | `0 / 0` | **`10 / 2`** |
| Stress `15-min surge` | `117.19` | **`71.68`** | **`-38.8%`** | `0 / 0` | `0 / 0` | `0 / 0` | `2 / 0` |
| Stress `25% right turns` | `99.73` | **`76.19`** | **`-23.6%`** | `0 / 0` | `0 / 0` | `0 / 0` | `2 / 0` |
| Stress `15-min lane block` (`D2_to_D1_1`) | `90.24` | **`66.86`** | **`-25.9%`** | `17 / 20` *(physical blockage)* | `0 / 0` | `0 / 0` | `1 / 0` |
| 24-hour run (`43,363` veh) | `43.85` (peak `107.90`) | **`37.91`** (peak **`77.43`**) | **`-13.5%` / `-28.2%` peak** | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| EV baseline (`20` EVs, priority OFF) | EV `270.90 s` / oth `85.69 s` | EV **`234.68 s`** / oth **`63.11 s`** | — | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| EV legal priority ON *(yellow/AR/minG intact)* | EV `254.35 s` / oth `152.39 s` | EV **`219.67 s`** (`-15.0 s`) / oth `69.86 s` (`+6.8 s`) | — | **`3 / 0`** | `0 / 0` | `0 / 0` | **`5 / 0`** |

- **Honest EV note:** Our soft cap-trimming priority hook clipped rival `actuated` movements down to `8 s`, collapsing `actuated` (`5/5`, `3` tel), whereas `shared_ai` absorbed it cleanly (`0/5` collapses, `0` tel, EV travel **`-15.01 s`**, other traffic `+6.75 s`).
- **Known limitation:** Pedestrians are NOT modelled. Correlated 10% sensor failure requires either redundant sensors (keeping `Option A` alone at `0%` cost) OR accepting `optA_m6_180`'s `+7.8–12.5%` clean-traffic cost to guarantee `0` teleports under `min_green = 8 s`.
- **Wall-clock time (Part 2):** `41m01s`.
- **Charts & CSVs:** `results/chandigarh_3x2/stage3/` (`stage3_safety_tradeoff.png`, `stage3_24h_hourly.png`, `stage3_backstop_lane_breakdown.csv`, `stage3_safety_layer_val_summary.csv`, `stage3_robust_test_summary.csv`).

---

## PART 3b: Owner Additions (Visual, `-20.70%` Split, `+20%` Cliff, BB-Opt Optimisation-based Baseline) — **DONE**
- **Decision applied:** **Option 1** (`optA_only` default, `optA_m6_180` documented as `"max-safety mode"`, Safety Rule 4 `min_green = 8 s` untouched).
- **Side-by-side `sumo-gui`:** Built `agents/watch_grid_compare.py` (vehicles coloured green→yellow→orange→red by wait time, `delay=120 ms`).
- **Split of Stage 2b `-20.70%` (`results/chandigarh_3x2/stage3b/`):**
  - Scenarios: `morning -21.96% (-17.23 s)`, `evening -24.93% (-20.21 s)`, `offpeak -4.64% (-1.27 s)`.
  - Biggest approaches: `evening U_NW_to_U1 -47.12 s (-42.6%)`, `morning U_SE_to_U3 -38.85 s (-38.6%)`, `evening U_SE_to_U3 -27.23 s`, `morning U_NW_to_U1 -25.19 s`. Small off-peak losses: `S3_NE_to_U3 +2.39 s`, `S3_SW_to_D3 +1.88 s`.
  - Junctions (`seed 750113` queue): `morning U2 -45.3%`, `U3 -36.8%`, `U1 -33.1%`; `evening U1 -44.7%`.
- **`+20%` demand cliff (`plus20_cliff_summary.csv`):** ALL 8 `actuated` configs (`ext ∈ {1.0..2.5}`, `gap ∈ {2.0..3.5}`, `capSL ∈ {35..60}`) collapsed `4/5` or `5/5` seeds, with **`99%` of undeparted cars (`56.8–268.6` vs `0.4` D/S)** piling onto 2-lane Udyog Path entry stubs.
- **Strong optimisation-based baseline (`bb_opt_coord_actuated`):** Evolutionary black-box optimiser on `s2b_val_5` with full tuning freedom (`ext_s`, `gap`, caps, `cycle_s`, offsets, `cs`, ring order) reached `M=58.27 s`, `E=56.18 s`, `O=24.76 s` (`0/5` col each). Wall-clock time (Part 3b): `61m52s`.

---

## PART 3: Final Verification (Stage 4, `s4_final_15 = [910113..939657]`) — **GATE C PASSED (vs Actuated)**
- **`645/645` raw SUMO `tripinfo.xml` independently verified (`max|Δwait| = 0.00005 s`, `max|Δtravel| = 0.00005 s`, `max|ΔmaxW| = 0.00000 s`). `0` collisions, `0` safety violations everywhere.**
- Clean hold-out (`45` runs/ctrl):
  - `fair_coordinated_ft`: **`76.28 s`** bl (`72.88 s` wait, `6` col)
  - `actuated_dual_ring`: **`62.49 s`** bl (`62.51 s` wait, `0` col)
  - **`shared_stage_d_3seed`:** **`49.56 ± 1.63 s`** bl (`50.12 ± 1.68 s` wait, **`-20.70%`**, 95% CI `[-16.32, -9.82] s`, **`42/45` wins**, **`0/135` col** vs `actuated`; **`-35.03%`, `45/45` wins** vs `fair_coordinated_ft`)
  - **`bb_opt_coord_actuated` (optimisation-based):** **`46.72 s`** bl (`47.17 s` wait, **`-25.24%`, `44/45` wins** vs `actuated`, **`0/45` col** — **beats `shared_stage_d_3seed` by `2.84 s` / `6.08%`, `7/45` AI wins, and won all 5 stress tests!**)
- Hack checks (`shared_stage_d_3seed`): `max_internal_fullness = 0.29`, `0` samples `> 80%`, `pend_end = 0.00`, `unfinished = 171.73`, worst `maxW = 463.0 s` (lowest of all 4 groups!).
- Frozen bundle: `results/chandigarh_3x2/stage4/v4_chandigarh_final_bundle.zip` (SHA-256: `671341c917390747f0e68cf3b2bf3000afbe55dc5c6d56021ad3d5a17c7582b1`).
- Wall-clock time (Part 3): `54m04s`. Full report: `results/chandigarh_3x2/FINAL_RESULTS.md`.

---

## PART 4: Local Zero-CDN Three.js 3D Demo — **DONE & VERIFIED**
- Bundled `three.module.js` + `OrbitControls.js` locally in `demo/vendor/` (zero external CDN).
- Exported 25-min replay (`demo/data/replay.json`, `12.87 MB`, off-peak → morning peak → recovery) on **Stage 4 morning seed `937541`** (diff `-18.62 s` vs mean `-17.65 s` — NOT cherry-picked).
- Browser-verified on `http://localhost:8012/` with **0 console errors, 0 failed network requests**: caught and fixed `getAccumulatedWaitingTime` (real `AVG WAIT`: `21.1 s` Act vs `19.5 s` AI at `13:32` Peak Jam, `Waiting: 115 vs 55`, `Through: 325 vs 364`, `Stuck: 0`) and `InstancedMesh.frustumCulled = false` (all 5 vehicle classes clearly visible in `Udyog U3` close-up).
- Saved screenshots: `notes/demo_3d_opening.png`, `notes/demo_3d_peak_jam_tilted.png`, `notes/demo_3d_closeup_u3.png`.
- One-command launcher: `.\demo\start_demo.ps1`.


