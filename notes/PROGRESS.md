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
