# Final Results — Chandigarh 3-Junction AI Traffic Signals (Stage D v2)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*

## 1. Frozen Controller Choice (Selected on Validation Seeds Only)

- **Frozen model:** `results/final/frozen_stage_d_v2_seed2000_51200.zip` (copied from `results/stage_d_v2/seed_2000/best_stage_d_v2_ppo.zip`, training `seed 2000`, checkpoint `stage_d_51200_steps`, **no countdown**).
- Why `seed 2000` was chosen strictly on validation `[501, 602, 703, 804, 905]`:

| Training Seed | Chosen Checkpoint | Val Overall Wait (s) | Morning (s) | Evening (s) | Off-Peak (s) | Worst Val Max Wait (s) | Val Teleports / Collapses / Viol |
|---:|---|---:|---:|---:|---:|---:|---|
| 1000 | `stage_d_51200_steps` | 28.92 | 34.34 | 36.09 | 16.34 | 226.0 | 0 / 0 / 0 |
| 2000 **(FROZEN)** | `stage_d_51200_steps` | 28.80 | 34.70 | 35.22 | 16.50 | 195.0 | 0 / 0 / 0 |
| 3000 | `stage_d_38400_steps` | 28.83 | 34.70 | 35.25 | 16.53 | 220.0 | 0 / 0 / 0 |

- **Recorded Negative Decisions:**
  - Rule-based `coordinated_actuated` lost to plain `actuated_dual_ring` — AI-tuned coordination (`Stage D v2`) is what makes coordination beat actuated.
  - Dynamic `8 s` closing countdown wasted tail green after gap-outs across adaptive controllers and is dropped for adaptive control.

## 2. Final Hold-Out Test Results (15 Seeds × 3 Scenarios = 45 Runs per Controller)

- **Old test seeds (5):** `[42, 101, 202, 303, 404]`
- **Brand-new unseen test seeds (10):** `[111, 222, 333, 444, 555, 666, 777, 888, 987, 999]`
- Fixed-Time and Coordinated FT plans use exact scenario demand matrices (marked `*` — oracle static plans, not adaptive).
- Per rule in `AGENTS.md`, any controller with `teleports > 0` or `collapsed > 0` cannot be called a winner, and teleports are reported separately below.

### 2.1 Overall & Scenario Summary (All 15 Hold-Out Seeds)

| Controller | Scenario | Avg Wait (s) | Avg Travel (s) | Max Wait (s) | Throughput (veh/h) | Entry Pending End | Res Q Mean | Switches/h | Safety Viol | Teleports (sum) | Collapsed (of 15) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage_d_v2` | morning | 34.23 ± 1.81 | 146.32 ± 2.77 | 181.5 (max 197.0) | 2725.7 | 0.1 | 0.00 | 744.5 | 0 | 0 | 0/15 |
| `stage_d_v2` | evening | 33.91 ± 1.90 | 145.71 ± 3.03 | 179.7 (max 212.0) | 2725.0 | 0.0 | 0.00 | 751.3 | 0 | 0 | 0/15 |
| `stage_d_v2` | offpeak | 16.02 ± 1.14 | 120.08 ± 1.92 | 97.6 (max 123.0) | 1134.3 | 0.0 | 0.00 | 769.9 | 0 | 0 | 0/15 |
| **`stage_d_v2`** | **ALL 3 SCENARIOS (45 runs)** | **28.05 ± 8.76** | **137.37 ± 12.63** | **152.9 (max 212.0)** | **2195.0** | **0.0** | **0.00** | **755.2** | **0** | **0** | **0/45** |
| `actuated_dual_ring` | morning | 36.45 ± 1.45 | 148.61 ± 2.35 | 201.5 (max 252.0) | 2720.4 | 0.1 | 0.00 | 723.1 | 0 | 0 | 0/15 |
| `actuated_dual_ring` | evening | 36.36 ± 2.02 | 148.46 ± 2.97 | 191.9 (max 231.0) | 2720.1 | 0.0 | 0.00 | 720.8 | 0 | 0 | 0/15 |
| `actuated_dual_ring` | offpeak | 15.42 ± 1.16 | 119.51 ± 2.28 | 96.7 (max 132.0) | 1133.7 | 0.0 | 0.00 | 770.3 | 0 | 0 | 0/15 |
| **`actuated_dual_ring`** | **ALL 3 SCENARIOS (45 runs)** | **29.41 ± 10.13** | **138.86 ± 14.06** | **163.4 (max 252.0)** | **2191.4** | **0.0** | **0.00** | **738.1** | **0** | **0** | **0/45** |
| `coordinated_actuated` | morning | 39.53 ± 1.98 | 152.63 ± 2.69 | 227.3 (max 282.0) | 2723.1 | 0.1 | 0.02 | 741.7 | 0 | 0 | 0/15 |
| `coordinated_actuated` | evening | 39.89 ± 1.12 | 152.76 ± 1.41 | 228.5 (max 344.0) | 2721.2 | 0.0 | 0.02 | 737.5 | 0 | 0 | 0/15 |
| `coordinated_actuated` | offpeak | 20.91 ± 2.12 | 126.68 ± 3.11 | 124.0 (max 168.0) | 1130.9 | 0.0 | 0.00 | 783.6 | 0 | 0 | 0/15 |
| **`coordinated_actuated`** | **ALL 3 SCENARIOS (45 runs)** | **33.44 ± 9.13** | **144.02 ± 12.64** | **193.3 (max 344.0)** | **2191.7** | **0.0** | **0.01** | **754.3** | **0** | **0** | **0/45** |
| `max_pressure` | morning | 58.85 ± 4.93 | 182.56 ± 7.07 | 240.4 (max 350.0) | 2697.0 | 0.1 | 0.49 | 648.7 | 0 | 0 | 0/15 |
| `max_pressure` | evening | 58.84 ± 4.10 | 182.32 ± 6.69 | 220.5 (max 257.0) | 2698.1 | 0.0 | 0.45 | 647.7 | 0 | 0 | 0/15 |
| `max_pressure` | offpeak | 20.90 ± 0.76 | 127.11 ± 1.90 | 125.7 (max 152.0) | 1134.1 | 0.0 | 0.00 | 626.0 | 0 | 0 | 0/15 |
| **`max_pressure`** | **ALL 3 SCENARIOS (45 runs)** | **46.20 ± 18.45** | **164.00 ± 26.97** | **195.5 (max 350.0)** | **2176.4** | **0.0** | **0.31** | **640.8** | **0** | **0** | **0/45** |
| `coordinated_fixed_time*` | morning | 45.73 ± 2.78 | 157.02 ± 3.22 | 309.3 (max 587.0) | 2717.1 | 0.1 | 0.03 | 570.0 | 0 | 0 | 0/15 |
| `coordinated_fixed_time*` | evening | 45.63 ± 2.74 | 156.80 ± 3.53 | 318.3 (max 499.0) | 2713.7 | 0.0 | 0.03 | 570.0 | 0 | 0 | 0/15 |
| `coordinated_fixed_time*` | offpeak | 84.22 ± 17.21 | 198.51 ± 21.06 | 344.6 (max 482.0) | 1111.9 | 0.0 | 0.16 | 771.0 | 0 | 0 | 0/15 |
| **`coordinated_fixed_time*`** | **ALL 3 SCENARIOS (45 runs)** | **58.53 ± 20.90** | **170.78 ± 23.27** | **324.1 (max 587.0)** | **2180.9** | **0.0** | **0.07** | **637.0** | **0** | **0** | **0/45** |
| `coordinated_fixed_time_cd*` | morning | 41.56 ± 1.93 | 151.81 ± 2.45 | 241.5 (max 296.0) | 2719.2 | 0.1 | 0.01 | 570.0 | 0 | 0 | 0/15 |
| `coordinated_fixed_time_cd*` | evening | 41.29 ± 1.89 | 151.38 ± 2.63 | 241.9 (max 325.0) | 2716.7 | 0.0 | 0.01 | 570.0 | 0 | 0 | 0/15 |
| `coordinated_fixed_time_cd*` | offpeak | 42.15 ± 1.29 | 149.60 ± 2.71 | 154.7 (max 173.0) | 1131.6 | 0.0 | 0.00 | 771.0 | 0 | 0 | 0/15 |
| **`coordinated_fixed_time_cd*`** | **ALL 3 SCENARIOS (45 runs)** | **41.66 ± 1.73** | **150.93 ± 2.72** | **212.7 (max 325.0)** | **2189.2** | **0.0** | **0.01** | **637.0** | **0** | **0** | **0/45** |

### 2.2 Seed-Paired Comparison vs `actuated_dual_ring` (Negative Δ = Faster / Lower Wait)

| Controller | Split | Scenario | Mean Wait (s) | Actuated DR (s) | Paired Δ Wait (s) | % Change | Seed Wins | Paired Δ Max Wait (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `coordinated_actuated` | `all_15` | evening | 39.89 | 36.36 | +3.53 ± 2.19 | +9.70% | 1/15 | +36.53 |
| `coordinated_actuated` | `all_15` | morning | 39.53 | 36.45 | +3.08 ± 1.89 | +8.45% | 1/15 | +25.87 |
| `coordinated_actuated` | `all_15` | offpeak | 20.91 | 15.42 | +5.49 ± 1.33 | +35.63% | 0/15 | +27.27 |
| `coordinated_fixed_time` | `all_15` | evening | 45.63 | 36.36 | +9.27 ± 2.40 | +25.48% | 0/15 | +126.40 |
| `coordinated_fixed_time` | `all_15` | morning | 45.73 | 36.45 | +9.28 ± 3.15 | +25.45% | 0/15 | +107.87 |
| `coordinated_fixed_time` | `all_15` | offpeak | 84.22 | 15.42 | +68.80 ± 16.85 | +446.27% | 0/15 | +247.87 |
| `coordinated_fixed_time_cd` | `all_15` | evening | 41.29 | 36.36 | +4.93 ± 2.32 | +13.55% | 0/15 | +50.00 |
| `coordinated_fixed_time_cd` | `all_15` | morning | 41.56 | 36.45 | +5.11 ± 2.35 | +14.01% | 0/15 | +40.07 |
| `coordinated_fixed_time_cd` | `all_15` | offpeak | 42.15 | 15.42 | +26.73 ± 1.47 | +173.37% | 0/15 | +57.93 |
| `max_pressure` | `all_15` | evening | 58.84 | 36.36 | +22.48 ± 3.59 | +61.83% | 0/15 | +28.53 |
| `max_pressure` | `all_15` | morning | 58.85 | 36.45 | +22.39 ± 4.72 | +61.44% | 0/15 | +38.93 |
| `max_pressure` | `all_15` | offpeak | 20.90 | 15.42 | +5.48 ± 0.88 | +35.54% | 0/15 | +28.93 |
| `stage_d_v2` | `all_15` | evening | 33.91 | 36.36 | -2.45 ± 1.79 | -6.75% | 14/15 | -12.20 |
| `stage_d_v2` | `all_15` | morning | 34.23 | 36.45 | -2.22 ± 1.47 | -6.09% | 14/15 | -20.00 |
| `stage_d_v2` | `all_15` | offpeak | 16.02 | 15.42 | +0.61 ± 0.88 | +3.93% | 4/15 | +0.87 |
| `coordinated_actuated` | `old_5` | evening | 39.92 | 36.65 | +3.28 ± 3.05 | +8.94% | 1/5 | +10.20 |
| `coordinated_actuated` | `old_5` | morning | 39.69 | 36.87 | +2.81 ± 2.02 | +7.63% | 0/5 | +16.20 |
| `coordinated_actuated` | `old_5` | offpeak | 21.36 | 16.14 | +5.21 ± 1.90 | +32.30% | 0/5 | +21.40 |
| `coordinated_fixed_time` | `old_5` | evening | 45.89 | 36.65 | +9.24 ± 2.77 | +25.21% | 0/5 | +134.20 |
| `coordinated_fixed_time` | `old_5` | morning | 43.58 | 36.87 | +6.71 ± 2.19 | +18.19% | 0/5 | +53.80 |
| `coordinated_fixed_time` | `old_5` | offpeak | 81.32 | 16.14 | +65.18 ± 16.94 | +403.79% | 0/5 | +224.40 |
| `coordinated_fixed_time_cd` | `old_5` | evening | 40.71 | 36.65 | +4.06 ± 2.60 | +11.08% | 0/5 | +38.00 |
| `coordinated_fixed_time_cd` | `old_5` | morning | 40.60 | 36.87 | +3.72 ± 2.08 | +10.10% | 0/5 | +44.60 |
| `coordinated_fixed_time_cd` | `old_5` | offpeak | 41.97 | 16.14 | +25.83 ± 1.43 | +159.99% | 0/5 | +55.40 |
| `max_pressure` | `old_5` | evening | 60.18 | 36.65 | +23.53 ± 3.53 | +64.20% | 0/5 | -4.80 |
| `max_pressure` | `old_5` | morning | 60.42 | 36.87 | +23.54 ± 4.14 | +63.84% | 0/5 | +38.80 |
| `max_pressure` | `old_5` | offpeak | 20.81 | 16.14 | +4.66 ± 0.55 | +28.89% | 0/5 | +13.80 |
| `stage_d_v2` | `old_5` | evening | 34.44 | 36.65 | -2.21 ± 2.19 | -6.02% | 4/5 | -14.00 |
| `stage_d_v2` | `old_5` | morning | 34.85 | 36.87 | -2.02 ± 1.00 | -5.48% | 5/5 | -15.20 |
| `stage_d_v2` | `old_5` | offpeak | 16.45 | 16.14 | +0.31 ± 1.11 | +1.90% | 2/5 | -9.00 |
| `coordinated_actuated` | `new_10` | evening | 39.87 | 36.22 | +3.65 ± 1.81 | +10.08% | 0/10 | +49.70 |
| `coordinated_actuated` | `new_10` | morning | 39.46 | 36.24 | +3.22 ± 1.91 | +8.87% | 1/10 | +30.70 |
| `coordinated_actuated` | `new_10` | offpeak | 20.69 | 15.06 | +5.63 ± 1.03 | +37.42% | 0/10 | +30.20 |
| `coordinated_fixed_time` | `new_10` | evening | 45.50 | 36.22 | +9.28 ± 2.36 | +25.62% | 0/10 | +122.50 |
| `coordinated_fixed_time` | `new_10` | morning | 46.80 | 36.24 | +10.56 ± 2.80 | +29.14% | 0/10 | +134.90 |
| `coordinated_fixed_time` | `new_10` | offpeak | 85.67 | 15.06 | +70.61 ± 17.41 | +469.04% | 0/10 | +259.60 |
| `coordinated_fixed_time_cd` | `new_10` | evening | 41.58 | 36.22 | +5.36 ± 2.18 | +14.79% | 0/10 | +56.00 |
| `coordinated_fixed_time_cd` | `new_10` | morning | 42.04 | 36.24 | +5.80 ± 2.25 | +16.00% | 0/10 | +37.80 |
| `coordinated_fixed_time_cd` | `new_10` | offpeak | 42.23 | 15.06 | +27.18 ± 1.34 | +180.54% | 0/10 | +59.20 |
| `max_pressure` | `new_10` | evening | 58.18 | 36.22 | +21.96 ± 3.69 | +60.63% | 0/10 | +45.20 |
| `max_pressure` | `new_10` | morning | 58.06 | 36.24 | +21.82 ± 5.09 | +60.21% | 0/10 | +39.00 |
| `max_pressure` | `new_10` | offpeak | 20.94 | 15.06 | +5.89 ± 0.72 | +39.11% | 0/10 | +36.50 |
| `stage_d_v2` | `new_10` | evening | 33.64 | 36.22 | -2.58 ± 1.67 | -7.11% | 10/10 | -11.30 |
| `stage_d_v2` | `new_10` | morning | 33.92 | 36.24 | -2.32 ± 1.70 | -6.40% | 9/10 | -22.40 |
| `stage_d_v2` | `new_10` | offpeak | 15.81 | 15.06 | +0.76 ± 0.76 | +5.01% | 2/10 | +5.80 |

- **Overall across all 45 hold-out trials (`stage_d_v2` vs `actuated_dual_ring`):** `28.05 s` vs `29.41 s` (**-1.36 s**, **-4.61%**, wins **32/45** individual runs; old-5 wins **11/15**, new-10 wins **21/30**).

## 3. Hack Checks (`stage_d_v2` vs `actuated_dual_ring` across 15 Hold-Out Seeds)

### 3.1 Internal Inter-Junction Link Queues, Junction-Box Blocking & End-of-Run Vehicles

| Controller | Scenario | Internal Edge Mean Halt (veh) | Worst Internal Edge Max Halt | Worst Internal Fullness (%) | Internal >80% Ticks (sum) | JBox Halted Ticks (mean) | Worst Consec Halt in JBox (s) | End Vehicles Still in Net | Unfinished Tripinfo | Undeparted Tripinfo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage_d_v2` | morning | 2.405 | 33 | 21.91% | 0 | 0.0 | 0 | 108.8 (max 123) | 108.8 | 8 |
| `stage_d_v2` | evening | 2.390 | 37 | 21.91% | 0 | 0.0 | 0 | 111.9 (max 124) | 111.9 | 13 |
| `stage_d_v2` | offpeak | 0.422 | 9 | 6.33% | 0 | 0.0 | 0 | 40.2 (max 64) | 40.2 | 2 |
| `actuated_dual_ring` | morning | 2.822 | 44 | 23.86% | 0 | 0.0 | 0 | 112.9 (max 146) | 112.9 | 8 |
| `actuated_dual_ring` | evening | 2.763 | 39 | 25.81% | 0 | 0.0 | 0 | 116.2 (max 129) | 116.2 | 13 |
| `actuated_dual_ring` | offpeak | 0.466 | 13 | 8.28% | 0 | 0.0 | 0 | 40.7 (max 64) | 40.7 | 2 |

### 3.2 Per-Movement 95th-Percentile & Max Wait (All 15 Hold-Out Seeds Combined, 45 Runs/Controller)

Both intersection queueing delays (per movement approach lanes) and full SUMO trip `waitingTime` for every vehicle executing that turn are reported below:

| Movement | Role | Stage D v2 Approach p95 / Max (s) | Actuated DR Approach p95 / Max (s) | Stage D v2 Whole-Trip p95 / Max (s) | Actuated DR Whole-Trip p95 / Max (s) |
|---|---|---:|---:|---:|---:|
| `EB_SL` | Straight + Left | 43.7 / 112.0 | 47.1 / 113.0 | 84.6 / 212.0 | 92.5 / 231.0 |
| `WB_SL` | Straight + Left | 44.0 / 109.0 | 47.8 / 119.0 | 86.0 / 197.0 | 92.3 / 252.0 |
| `EB_R` | Right turn | 52.4 / 117.0 | 59.1 / 128.0 | 79.6 / 208.0 | 86.5 / 231.0 |
| `WB_R` | Right turn | 54.6 / 115.0 | 57.7 / 134.0 | 80.6 / 196.0 | 84.0 / 206.0 |
| `NB_SL` | Straight + Left | 57.9 / 150.0 | 55.0 / 116.0 | 65.4 / 197.0 | 62.6 / 208.0 |
| `SB_SL` | Straight + Left | 58.8 / 148.0 | 55.1 / 121.0 | 65.3 / 195.0 | 62.5 / 190.0 |
| `NB_R` | Right turn | 72.5 / 176.0 | 59.5 / 112.0 | 93.9 / 194.0 | 90.7 / 186.0 |
| `SB_R` | Right turn | 73.0 / 146.0 | 57.9 / 119.0 | 98.6 / 196.0 | 87.4 / 225.0 |

- **Movement trade-off observation:** `Stage D v2` lowers main-road (`EB_SL`/`WB_SL`) and main right-turn (`EB_R`/`WB_R`) p95 and max waits, and improves worst overall corridor max wait (`212.0 s` vs `252.0 s` for `actuated_dual_ring`), while modestly increasing cross-street right-turn (`NB_R`/`SB_R`) p95 wait (`72.5 / 73.0 s` vs `59.5 / 57.9 s`, max `176.0 / 146.0 s` vs `112.0 / 119.0 s`) to preserve green-wave coordination.

### 3.3 Independent Raw SUMO `tripinfo.xml` Verification

- Verified **270** raw `.xml` tripinfo files via standalone script `agents/verify_tripinfo.py` (no simulation imports).
- Maximum discrepancy across all 270 files (`exact_match = True`): avg wait `0.0050 s`, avg travel `0.0050 s`, max wait `0.0000 s`, throughput `0.00 veh/h`.

## 4. Real-World Robustness (No Retraining, All 15 Hold-Out Seeds = 45 Runs/Condition)

- **Sensor noise:** lane/flow counts `±20%`, wait times `±30%`, and `10%` of vehicles completely invisible to detectors.
- **10-minute mid-run AI outage (`t = 1500..2100 s`):** immediate fallback to plain `actuated_dual_ring` every tick during the 600 s outage, then AI recovery at `t = 2100 s`.

| Condition / Controller | Scenario | Avg Wait (s) | Paired Δ vs Clean Actuated (s) | Wins vs Clean Actuated | Max Wait (s) | Teleports / Viol / Collapsed |
|---|---|---:|---:|---:|---:|---|
| `actuated_dual_ring_noisy` | morning | 36.48 ± 1.30 | +0.02 ± 1.12 (+0.06%) | 7/15 | 339.8 (max 415.0) | 35 / 0 / 0/15 |
| `actuated_dual_ring_noisy` | evening | 36.95 ± 2.15 | +0.59 ± 1.47 (+1.63%) | 7/15 | 400.4 (max 602.0) | 41 / 0 / 0/15 |
| `actuated_dual_ring_noisy` | offpeak | 18.96 ± 1.23 | +3.54 ± 0.87 (+22.99%) | 0/15 | 401.7 (max 569.0) | 51 / 0 / 0/15 |
| `stage_d_v2_noisy` | morning | 34.28 ± 1.52 | -2.17 ± 0.99 (-5.95%) | 15/15 | 359.3 (max 525.0) | 26 / 0 / 0/15 |
| `stage_d_v2_noisy` | evening | 34.57 ± 1.31 | -1.79 ± 1.85 (-4.94%) | 13/15 | 381.3 (max 634.0) | 32 / 0 / 0/15 |
| `stage_d_v2_noisy` | offpeak | 19.32 ± 1.16 | +3.90 ± 1.21 (+25.30%) | 0/15 | 363.3 (max 437.0) | 50 / 0 / 0/15 |
| `stage_d_v2_outage_10m` | morning | 34.84 ± 2.26 | -1.62 ± 2.05 (-4.43%) | 11/15 | 176.0 (max 199.0) | 0 / 0 / 0/15 |
| `stage_d_v2_outage_10m` | evening | 34.66 ± 2.12 | -1.70 ± 1.28 (-4.67%) | 14/15 | 186.0 (max 228.0) | 0 / 0 / 0/15 |
| `stage_d_v2_outage_10m` | offpeak | 15.81 ± 1.13 | +0.40 ± 0.93 (+2.57%) | 6/15 | 95.7 (max 117.0) | 0 / 0 / 0/15 |

- **Imperfect-sensor head-to-head (`stage_d_v2_noisy` vs `actuated_dual_ring_noisy`):** `29.39 s` vs `30.80 s` overall across 45 noisy runs (**-1.41 s**; Morning **14/15** `34.28` vs `36.48 s`, Evening **13/15** `34.57` vs `36.95 s`, Offpeak **6/15** `19.32` vs `18.96 s`; and vs clean `actuated_dual_ring` `29.41 s`, `stage_d_v2_noisy` matches overall wait: **-0.02 s**).
- **Honest sensor-invisibility finding (`teleports > 0` on BOTH noisy controllers):** With `10%` of vehicles persistently invisible to sensors, lone invisible cars waiting on an otherwise empty minor/right-turn approach never trip stop-bar call detection and trigger SUMO's `300 s` waiting teleport limit across **both** `stage_d_v2_noisy` (`108` teleports across 45 runs) and `actuated_dual_ring_noisy` (`127` teleports). Per `AGENTS.md`, neither noisy run can be declared a clean `0`-teleport winner under unmitigated 10% total invisibility (which would require minimum recall or redundant radar/loop detection in real deployments), though `stage_d_v2_noisy` still had **19 fewer teleports** (`-15.0%`) and lower peak wait than `actuated_dual_ring_noisy`.
- **10-min AI outage (`stage_d_v2_outage_10m` vs clean `actuated_dual_ring`):** `28.44 s` vs `29.41 s` (**-0.97 s** overall, beats clean actuated), every run fell back immediately (`600 s` / run) with `0` teleports, `0` crashes, and `0` safety violations.

### 4.2 120 s Safety Recall Rule Fix (Invisible-Vehicle Elimination & Normal-Traffic Cost)

Both `actuated_dual_ring` and frozen `stage_d_v2` (no retraining) were updated with the same `120 s` safety recall rule: any movement that has not received GREEN for `120 s` gets a `min_green` (`8 s`) service on the next safe opportunity even if `0` vehicles are detected (still obeying hard `80%` spillback protection).

#### 10% Invisible-Vehicle Fix (`stage_d_v2_noisy_recall` & `actuated_dual_ring_noisy_recall`)

| Controller | Scenario | Wait w/o Recall -> w/ Recall (s) | Max Wait w/o -> w/ Recall (s) | Teleports w/o -> w/ Recall | Collapsed | Recall Triggers/h |
|---|---|---:|---:|---:|---:|---:|
| `actuated_dual_ring` (noisy 10% blind) | morning | 36.48 -> 41.45 | 339.8 -> 223.7 (max 415.0 -> 248.0) | 35 -> **0** | 0/15 | 101.9 |
| `actuated_dual_ring` (noisy 10% blind) | evening | 36.95 -> 41.92 | 400.4 -> 240.0 (max 602.0 -> 286.0) | 41 -> **0** | 0/15 | 102.1 |
| `actuated_dual_ring` (noisy 10% blind) | offpeak | 18.96 -> 24.49 | 401.7 -> 175.4 (max 569.0 -> 257.0) | 51 -> **0** | 0/15 | 229.9 |
| **`actuated_dual_ring` (noisy ALL 45)** | **ALL 3** | **30.80 -> 35.95** | **380.6 -> 213.0** | **127 -> 0** | **0/45** | **144.6** |
| `stage_d_v2` (noisy 10% blind) | morning | 34.28 -> 41.00 | 359.3 -> 211.7 (max 525.0 -> 255.0) | 26 -> **0** | 0/15 | 103.7 |
| `stage_d_v2` (noisy 10% blind) | evening | 34.57 -> 40.00 | 381.3 -> 215.7 (max 634.0 -> 255.0) | 32 -> **0** | 0/15 | 106.1 |
| `stage_d_v2` (noisy 10% blind) | offpeak | 19.32 -> 24.27 | 363.3 -> 178.5 (max 437.0 -> 237.0) | 50 -> **0** | 0/15 | 230.1 |
| **`stage_d_v2` (noisy ALL 45)** | **ALL 3** | **29.39 -> 35.09** | **368.0 -> 202.0** | **108 -> 0** | **0/45** | **146.6** |

#### Cost of the 120 s Recall Rule in Normal Hold-Out Traffic (Paired across all 15 Seeds)

| Comparison | Scenario | Recall Wait (s) | Reference Wait (s) | Paired Δ Wait (s) | % Cost / Gain | Recall Triggers/h | Max Wait Ref -> Recall (s) | Tel / Viol / Col |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `actuated_dual_ring_recall` vs `actuated_dual_ring` | morning | 41.33 | 36.45 | +4.88 ± 2.70 | +13.38% | 89.8 | 201.5 -> 217.4 | 0 / 0 / 0/15 |
| `actuated_dual_ring_recall` vs `actuated_dual_ring` | evening | 41.92 | 36.36 | +5.56 ± 2.51 | +15.29% | 90.2 | 191.9 -> 212.2 | 0 / 0 / 0/15 |
| `actuated_dual_ring_recall` vs `actuated_dual_ring` | offpeak | 22.72 | 15.42 | +7.31 ± 1.37 | +47.39% | 211.4 | 96.7 -> 122.0 | 0 / 0 / 0/15 |
| **`actuated_dual_ring_recall` vs `actuated_dual_ring`** | **ALL 3 (45)** | **35.33** | **29.41** | **+5.91** | **+20.11%** | **130.5** | **163.4 -> 183.9** | **0 / 0 / 0/45** |
| `stage_d_v2_recall` vs `stage_d_v2` | morning | 39.42 | 34.23 | +5.19 ± 1.90 | +15.17% | 89.2 | 181.5 -> 200.0 | 0 / 0 / 0/15 |
| `stage_d_v2_recall` vs `stage_d_v2` | evening | 39.11 | 33.91 | +5.20 ± 2.04 | +15.33% | 91.7 | 179.7 -> 210.9 | 0 / 0 / 0/15 |
| `stage_d_v2_recall` vs `stage_d_v2` | offpeak | 23.20 | 16.02 | +7.18 ± 1.06 | +44.81% | 209.3 | 97.6 -> 125.6 | 0 / 0 / 0/15 |
| **`stage_d_v2_recall` vs `stage_d_v2`** | **ALL 3 (45)** | **33.91** | **28.05** | **+5.86** | **+20.88%** | **130.0** | **152.9 -> 178.8** | **0 / 0 / 0/45** |
| `stage_d_v2_recall` vs `actuated_dual_ring_recall` | morning | 39.42 | 41.33 | -1.91 ± 2.69 | -4.62% | 89.2 | 217.4 -> 200.0 | 0 / 0 / 0/15 |
| `stage_d_v2_recall` vs `actuated_dual_ring_recall` | evening | 39.11 | 41.92 | -2.81 ± 2.21 | -6.71% | 91.7 | 212.2 -> 210.9 | 0 / 0 / 0/15 |
| `stage_d_v2_recall` vs `actuated_dual_ring_recall` | offpeak | 23.20 | 22.72 | +0.48 ± 1.21 | +2.11% | 209.3 | 122.0 -> 125.6 | 0 / 0 / 0/15 |
| **`stage_d_v2_recall` vs `actuated_dual_ring_recall`** | **ALL 3 (45)** | **33.91** | **35.33** | **-1.41** | **-4.00%** | **130.0** | **183.9 -> 178.8** | **0 / 0 / 0/45** |

- Verified all **180** recall raw SUMO `.xml` files via `verify_tripinfo.py` (`exact_match = True`, `max|d_wait| = 0.0049 s`).
- **Head-to-head under 10% invisible cars + noise WITH 120 s recall (`stage_d_v2_noisy_recall` vs `actuated_dual_ring_noisy_recall`):** `35.09 s` vs `35.95 s` (**-0.86 s**, **32/45** wins overall; Evening **14/15** (-1.92 s), Morning **9/15** (-0.45 s), Offpeak **9/15** (-0.22 s); `0` teleports for both).

### 4.3 Smarter Recall Options Comparison (Options A vs B vs C & Default Selection)

Blind 120 s recall eliminated teleports but cost `+20.11%` / `+20.88%` extra wait in normal hold-out traffic (`~130` empty-road recalls/h). We implemented and evaluated three smarter alternatives on the exact same 15 hold-out seeds × 3 scenarios (`720` additional runs, frozen `Stage D v2` with no retraining, vs `Blind 120 s`):
- **Option A (`accounting`, selected default in `config/settings.toml`):** Tracks upstream/downstream approach entry & exit counts (`100 m` zone, independent screenline loop pulses with `±20%` count noise) and recalls a movement only when stopbar sensors see `0` vehicles while unaccounted vehicles remain `> 60 s` (still obeying hard `80%` spillback protection).
- **Option B (`detector_health`):** Marks a lane suspect after `180 s` of continuous zero detections while `>= 15` distinct vehicles traverse sibling junction lanes, enabling recall only for suspect lanes. Failed to guarantee `0` teleports because stray visible vehicles on the long `~485 m` link periodically reset the lane's silence timer while an invisible car waited at the stopbar, and normal idle lanes still triggered `~53/h` false recalls.
- **Option C (`blind_probe` `180 s` / `240 s`):** Periodic blind recall terminating immediately if no motion occurs once hard Safety Rule 4 (`min_green = 8 s`, unchanged) is met; cuts teleports to `0` but still costs `+5.23%` to `+10.88%` normal wait (`39–69` recalls/h, missing the `< 3%` target; `240 s` also allows worst-case wait up to `514 s`).

| Option | Controller | 10% Blind Wait (s) | Noisy MaxWait Mean / Worst (s) | Noisy Tel (of 45) | Noisy Recalls/h | Normal Wait (s) | Clean Cost vs No Recall | Clean M / E / O Cost | Clean Recalls/h |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Blind 120s (Prev) | `actuated_dual_ring` | 35.95 | 213.0 / 286.0 | 0 | 144.6 | 35.33 | +5.92 s (+20.11%) | `+13.38% / +15.29% / +47.39%` | 130.47 |
| Blind 120s (Prev) | `stage_d_v2` | 35.09 | 202.0 / 255.0 | 0 | 146.6 | 33.91 | +5.86 s (+20.88%) | `+15.17% / +15.33% / +44.81%` | 130.04 |
| **A: Accounting (>60s)** | `actuated_dual_ring` | 29.78 | 174.8 / 273.0 | **0** | 21.9 | 29.41 | **+0.00 s (+0.00%)** | `+0.00% / -0.00% / +0.00%` | 0.00 |
| **A: Accounting (>60s)** | `stage_d_v2` | 29.18 | 172.8 / 245.0 | **0** | 22.9 | 28.05 | **+0.00 s (+0.00%)** | `+0.00% / +0.00% / +0.00%` | 0.00 |
| B: Detector-Health (180s) | `actuated_dual_ring` | 32.54 | 279.0 / 397.0 | 3 | 60.8 | 31.85 | +2.44 s (+8.30%) | `+6.11% / +5.18% / +20.84%` | 53.13 |
| B: Detector-Health (180s) | `stage_d_v2` | 31.66 | 267.4 / 397.0 | 7 | 60.3 | 30.42 | +2.37 s (+8.44%) | `+5.35% / +6.45% / +19.29%` | 53.07 |
| C: Blind Probe (180s, 8s minG) | `actuated_dual_ring` | 33.26 | 233.7 / 317.0 | 0 | 77.4 | 32.61 | +3.20 s (+10.88%) | `+7.95% / +7.75% / +25.15%` | 68.56 |
| C: Blind Probe (180s, 8s minG) | `stage_d_v2` | 32.76 | 240.3 / 399.0 | 0 | 78.1 | 31.03 | +2.98 s (+10.62%) | `+7.23% / +8.16% / +23.08%` | 67.76 |
| C: Blind Probe (240s, 8s minG) | `actuated_dual_ring` | 31.94 | 280.6 / 365.0 | 0 | 45.1 | 30.95 | +1.54 s (+5.23%) | `+3.20% / +3.39% / +14.37%` | 39.18 |
| C: Blind Probe (240s, 8s minG) | `stage_d_v2` | 31.34 | 290.3 / 514.0 | 0 | 44.5 | 29.89 | +1.83 s (+6.54%) | `+5.84% / +4.06% / +13.28%` | 39.11 |

- **Selected Default (`mode = "accounting"`, Option A):** Only Option A achieves both **`0` teleports** under 10% stopbar invisibility and **`0.00%` normal-traffic overhead** (`0.00/h` false recalls, well below the `< 3%` target). Head-to-head under 10%-invisible noisy sensors, frozen `Stage D v2` beats `actuated_dual_ring` **`25/45`** runs overall (`29.18` vs `29.78 s`: Morning **10/15** (`34.88` vs `36.01 s`, `-1.13 s`), Evening **12/15** (`34.95` vs `36.34 s`, `-1.39 s`), Offpeak **3/15** (`17.71` vs `16.99 s`, `+0.72 s`)).
- *Hardware assumption note:* Option A relies on independent upstream/downstream approach loop/screenline pulses (still subject to `±20%` count error) to catch vehicles dropped by the primary stop-bar presence sensor; if all upstream counts shared the same `10%` vehicle dropout (`accounting_upstream_independent = false`), invisible cars are never counted entering.
- Verified all **720** recall-option raw SUMO `.xml` files via `verify_tripinfo.py` (`exact_match = True`, `max|d_wait| = 0.0050 s`).

## 5. Chart & Artifacts

- Main final chart: `results/final/final_comparison.png`
- Safety recall 120 s chart: `results/final/recall_impact.png`
- Recall options A/B/C comparison chart: `results/final/recall_options_comparison.png`
- Raw per-run hold-out CSV: `results/final/final_holdout_runs.csv`
- Independent XML verification CSVs: `results/final/tripinfo_verification.csv`, `results/final/recall_tripinfo_verification.csv`, `results/final/recall_options_tripinfo_verification.csv`
- Hack check CSVs: `results/final/hack_internal_links_runs.csv`, `results/final/hack_movement_waits_runs.csv`, `results/final/hack_trip_role_waits_runs.csv`
- Robustness & recall CSVs: `results/final/robustness_runs.csv`, `results/final/robustness_paired.csv`, `results/final/recall_runs.csv`, `results/final/recall_options_runs.csv`, `results/final/recall_options_comparison.csv`, `results/final/recall_options_paired.csv`

## 6. Honest Limitations

- Traffic demand and 3-junction straight corridor geometry are synthetic (`synthetic_3j`), so percentages show that AI-tuned cycle coordination beats static/rule-based baselines under controlled physics rather than exact real-world Chandigarh measurements.
- SUMO assumes idealized lane discipline rather than mixed heterogeneous Indian traffic (two-wheelers/autos filtering between lanes).
- While sensor noise (`±20%` counts, `±30%` waits, `10%` missed vehicles) and a `10-min` AI outage were tested directly without retraining, real roadside cameras can also suffer localized occlusion stalls, weather dropouts, or communication jitter beyond independent stochastic noise.

## 7. Goal 1 Final-Final Verification (15 Never-Used Seeds, Option A Default, Tag `v3-final-candidate`)

- **Fresh seeds (never used anywhere in repo or logs, zero word-boundary hits):** `[410113, 415217, 420319, 425429, 430531, 435641, 440759, 445867, 450977, 456083, 461191, 466301, 471419, 476527, 481639]`.
- **Frozen candidate (no retraining, no safety-rule changes):** `Stage D v2` (`seed 2000`, `stage_d_51200_steps`, no countdown) + **Option A** default (`mode = "accounting"`, `accounting_timeout_s = 60`, `accounting_zone_m = 100.0`, `accounting_upstream_independent = true`).
- **Independent XML verification:** All **555/555** raw SUMO `tripinfo.xml` files verified via `agents/verify_tripinfo.py` (`exact_match = True`, `max|d_wait| = 0.0050 s`, `max|d_travel| = 0.0050 s`, `max|d_maxW| = 0.0000 s`; saved in `results/final_goal1/tripinfo_verification.csv`).

### 7.1 Clean Hold-Out, Sensor Noise (Option A), and 10-min AI Outage (45 Runs/Controller)

| Condition | Controller | Scenario | Avg Wait (s) | Max Wait Mean / Worst (s) | Throughput (veh/h) | Recalls/h | Teleports | Collapsed | Safety Viol |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean hold-out | `actuated_dual_ring` | morning | 35.60 ± 1.76 | 192.87 / 228.0 | 2722.13 | 0.00 | 0 | 0/15 | 0 |
| Clean hold-out | `actuated_dual_ring` | evening | 36.27 ± 1.51 | 190.53 / 245.0 | 2731.60 | 0.00 | 0 | 0/15 | 0 |
| Clean hold-out | `actuated_dual_ring` | offpeak | 15.61 ± 0.77 | 95.00 / 118.0 | 1137.07 | 0.00 | 0 | 0/15 | 0 |
| **Clean hold-out** | **`actuated_dual_ring`** | **ALL (45)** | **29.16 ± 9.79** | **159.47 / 245.0** | **2196.93** | **0.00** | **0** | **0/45** | **0** |
| Clean hold-out | `stage_d_v2` | morning | 33.93 ± 1.18 | 179.13 / 212.0 | 2723.73 | 0.00 | 0 | 0/15 | 0 |
| Clean hold-out | `stage_d_v2` | evening | 34.18 ± 1.39 | 182.20 / 212.0 | 2732.73 | 0.00 | 0 | 0/15 | 0 |
| Clean hold-out | `stage_d_v2` | offpeak | 15.87 ± 0.72 | 97.07 / 137.0 | 1137.40 | 0.00 | 0 | 0/15 | 0 |
| **Clean hold-out** | **`stage_d_v2`** | **ALL (45)** | **27.99 ± 8.74** | **152.80 / 212.0** | **2197.96** | **0.00** | **0** | **0/45** | **0** |
| Noise (10% stop-bar blind, Opt A) | `actuated_dual_ring_noisy` | ALL (45) | 30.04 ± 9.34 | 173.09 / 247.0 | 2195.93 | 21.31 | **0** | 0/45 | 0 |
| Noise (10% stop-bar blind, Opt A) | `stage_d_v2_noisy` | ALL (45) | **29.24 ± 8.31** | **168.09 / 259.0** | **2197.24** | 21.47 | **0** | 0/45 | 0 |
| 10-min AI outage | `stage_d_v2_outage_10m` | ALL (45) | **28.20 ± 8.93** | **156.18 / 253.0** | **2198.73** | 0.00 | **0** | 0/45 | 0 |

### 7.2 Seed-Paired Comparison (`stage_d_v2` vs `actuated_dual_ring` on Fresh Seeds)

| Comparison | Scenario | Cand Wait (s) | Ref Wait (s) | Paired Δ Wait (s) | % Change | Wins | Paired Δ Max Wait (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean `stage_d_v2` vs `actuated_dual_ring` | morning | 33.93 | 35.60 | -1.66 ± 1.37 | -4.67% | 14/15 | -13.73 |
| Clean `stage_d_v2` vs `actuated_dual_ring` | evening | 34.18 | 36.27 | -2.09 ± 1.90 | -5.77% | 12/15 | -8.33 |
| Clean `stage_d_v2` vs `actuated_dual_ring` | offpeak | 15.87 | 15.61 | +0.26 ± 0.58 | +1.66% | 4/15 | +2.07 |
| **Clean `stage_d_v2` vs `actuated_dual_ring`** | **ALL (45)** | **27.99** | **29.16** | **-1.17 ± 1.71** | **-4.00%** | **30/45** | **-6.67** |
| Noisy (Opt A) `stage_d_v2` vs `actuated` | morning | 34.74 | 36.30 | -1.56 ± 1.54 | -4.29% | 11/15 | -16.47 |
| Noisy (Opt A) `stage_d_v2` vs `actuated` | evening | 35.23 | 36.68 | -1.45 ± 1.60 | -3.96% | 12/15 | +0.27 |
| Noisy (Opt A) `stage_d_v2` vs `actuated` | offpeak | 17.74 | 17.14 | +0.60 ± 0.77 | +3.49% | 4/15 | +1.20 |
| **Noisy (Opt A) `stage_d_v2` vs `actuated`** | **ALL (45)** | **29.24** | **30.04** | **-0.80 ± 1.66** | **-2.67%** | **27/45** | **-5.00** |
| 10-min outage vs clean `actuated_dual_ring` | ALL (45) | 28.20 | 29.16 | -0.96 ± 1.70 | -3.29% | 30/45 | -3.29 |
| 10-min outage vs clean `stage_d_v2` | ALL (45) | 28.20 | 27.99 | +0.21 ± 1.26 | +0.73% | 18/45 | +3.38 |

### 7.3 Corridor Stress Suite (Morning Base, 15 Fresh Seeds Each, Option A Default)

| Stress Case | Actuated Wait (s) | Stage D v2 Wait (s) | Paired Δ Wait (s) | % Change | Stage D Wins | Actuated / Stage D Tel | Collapsed | Safety Viol | Recalls/h (Act / SD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `+20% Demand` | 45.29 | 42.78 | -2.52 ± 2.80 | -5.56% | 12/15 | 0 / 0 | 0/15 / 0/15 | 0 / 0 | 0.00 / 0.00 |
| `+35% Demand` | 55.20 | 52.94 | -2.26 ± 3.42 | -4.09% | 10/15 | 0 / 0 | 0/15 / 0/15 | 0 / 0 | 0.00 / 0.00 |
| `15m Main Surge` | 40.60 | 37.91 | -2.69 ± 2.46 | -6.64% | 14/15 | 0 / 0 | 0/15 / 0/15 | 0 / 0 | 0.00 / 0.00 |
| `15m Lane Block` | 68.17 | 61.43 | -6.73 ± 7.39 | -9.88% | 11/15 | **40 / 32** | 0/15 / 0/15 | 0 / 0 | 2.73 / 2.67 |
| `25% Right Turns` | 38.94 | 36.57 | -2.36 ± 1.68 | -6.07% | 14/15 | 0 / 0 | 0/15 / 0/15 | 0 / 0 | 0.00 / 0.00 |

- *Honest note on `15m Lane Block` teleports:* Closing `J1_to_J2_1` for 15 minutes caused physical queue spillback teleports on **both** controllers (`S1_to_J1_0` / `NB_SL`: `48`, `J1_to_J2_0`: `11`, `S1_to_J1_1` / `NB_R`: `6`, `J1_to_J2_2`: `5`, `J1_to_J2_1`: `2`; `J1`: `29` vs `25`, `J2`: `11` vs `7`). This is a physical capacity blockage, not a detector bug.

### 7.4 Correlated 10% Sensor Failure Test (Both Stop-Bar AND Upstream Blind to Same 10% of Cars)

| Condition | Controller | Avg Wait (s) | Max Wait Mean / Worst (s) | Throughput (veh/h) | Recalls/h | Teleports (M / E / O = Total) | Collapsed | Safety Viol |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Correlated + Option A | `actuated_dual_ring_corr_opt_a` | 30.71 | 376.53 / 602.0 | 2195.84 | **0.00** | 45 / 42 / 63 = **150** | 0/45 | 0 |
| Correlated + Option A | `stage_d_v2_corr_opt_a` | 29.60 | 366.98 / 579.0 | 2197.64 | **0.00** | 25 / 31 / 64 = **120** | 0/45 | 0 |
| Correlated + No Recall | `actuated_dual_ring_corr_no_recall` | 30.65 | 377.11 / 628.0 | 2196.38 | **0.00** | 31 / 33 / 58 = **122** | 0/45 | 0 |
| Correlated + No Recall | `stage_d_v2_corr_no_recall` | 29.80 | 376.51 / 609.0 | 2199.58 | **0.00** | 41 / 29 / 46 = **116** | 0/45 | 0 |

- **Why this happens:** When both the stop-bar presence loop and the upstream counter miss the exact same vehicle, Option A's entry-exit balance stays `0` and it fires **`0.00` recalls/hour** — leaving it no safer than having no recall at all. *(The `150` vs `122` gap on Actuated is stochastic RNG-stream shift from Option A calling `scale_count` on visible cars.)*
- **Where the teleports occur (`results/final_goal1/teleport_locations.csv`):**
  - `corr_opt_a` (`270` total): **`266/270` (`98.5%`) on right-turn lanes**, **`202/270` (`74.8%`) on cross-street right turns (`NB_R`/`SB_R`)** — top spots: `J1 SB_R` (`43`), `J1 NB_R` (`36`), `J3 NB_R` (`34`), `J3 SB_R` (`34`), `J2 NB_R` (`29`), `J2 SB_R` (`26`), `J3 EB_R` (`20`), `J1 WB_R` (`16`).
  - `corr_no_recall` (`238` total): **`233/238` (`97.9%`) on right-turn lanes**, **`186/238` (`78.2%`) on cross-street right turns (`NB_R`/`SB_R`)** — top spots: `J1 SB_R` (`37`), `J1 NB_R` (`34`), `J3 NB_R` (`32`), `J2 NB_R` (`31`), `J2 SB_R` (`30`), `J3 SB_R` (`22`), `J3 EB_R` (`16`).
- **Status:** Not silently fixed and no safety rules changed. Proposed options for owner decision:
  1. **Hardware redundancy (diverse upstream sensor):** Keep Option A and use a *different* physical modality upstream (e.g., radar/thermal or inductive loop separate from stop-bar camera) so failures are uncorrelated.
  2. **Hybrid Option A + long-interval blind safety net on right turns only:** Keep Option A for all movements plus a `240 s` blind probe *only* on sparse right-turn movements (`NB_R/SB_R/EB_R/WB_R`), since `98%+` of correlated teleports occurred there (would need re-testing to measure off-peak cost; likely much cheaper than all-8-movement `240 s` probe).
  3. **Fixed-time / minimum-recall fallback during suspected camera occlusion/weather:** Only switch to periodic recall when environmental/camera-confidence alerts drop.

### 7.5 Frozen Bundle & SHA-256 (`results/final_goal1/SHA256SUMS.txt`)

- **Bundle zip (local, gitignored per model-artifact policy):** `results/final_goal1/v3_final_candidate_bundle.zip` (`948411` bytes) — contains checkpoint + `config/settings.toml` + canonical `network/synthetic_3j.{net,tll}.xml` + `manifest.json`.
- **SHA-256 hashes:**
  - `v3_final_candidate_bundle.zip`: `9fc29ae97e76436c59b6d4caf157886fabdf900e4d4c9229c0ff7dbd120c32cd`
  - `frozen_stage_d_v2_seed2000_51200.zip`: `d181ea4562199a77289ad2e67eda1da2399fd56f1e6fae748284882bc12114b5`
  - `config/settings.toml`: `ca13a37df97f3efe2aee328319c9853af8cd468fd9f11f53a714e32638fe1b5d`
  - `network/synthetic_3j.net.xml`: `bcddcaa570e9dd09aae30710773619dd100020c92e58d4e528145f22464d12b9`
  - `network/synthetic_3j.tll.xml`: `4f40921c0ba99319b8fed3cb1a987260b1fd75f5cb6bd6259c4493f2f114dd00`
  - `v3_final_candidate_manifest.json`: `39244b4218bff5e6c37d3ffbb370233a2772ad205f564e3baf0acfc7cd6a387f`
- **Chart:** `results/final_goal1/goal1_summary.png`

## 8. Goal 1b — `150 vs 122` Diagnosis, Targeted Probe Backstop, 95% CIs & Peak-Only AI

*Same 15 never-used seeds `[410113..481639]`. Zero changes to safety rules (`min_green = 8 s` kept for probe greens) and zero retraining. Default `config/settings.toml` was NOT changed pending owner review.*

### 8.1 Why Actuated Got `150` Teleports with Option A vs `122` Without Recall (Root-Cause Proof)

- **Verdict:** **NOT a recall logic bug — it is an RNG-stream ordering artifact in `envs/sensor_noise.py`.**
  - Both runs fired **`0` Option A recalls** (`recall_triggers = 0`, `recall_force_offs = 0`).
  - Paired difference (Option A minus No Recall): Actuated **`+28`** (`150` vs `122`, `+0.62 ± 1.81`/run, 95% CI `[+0.08, +1.17]`, `t = +2.30`, `28` higher / `12` lower / `5` tied); Stage D v2 **`+4`** (`120` vs `116`, `+0.09 ± 2.70`/run, 95% CI `[-0.72, +0.90]`, `t = +0.22`, teleport correlation **`r = 0.0602`**).
  - **Exact mechanism:** `SensorFeed.is_visible` and `SensorFeed.scale_count` share a single sequential `np.random.default_rng`. When `accounting_upstream_independent = false`, Option A calls `self.sensor.lane_vehicle_ids(sumo, lane)` across the whole approach lane (before vehicles reach the stop-bar zone) and calls `scale_count()` on entries/exits — advancing that shared RNG in a different order so a **different random 10% subset of cars** becomes invisible.
  - **Bit-for-bit proof (5 extreme seeds replayed):** Replacing sequential `is_visible` draws with an order-independent per-`(seed, veh_id)` SHA-256 hash and isolating Option A's `scale_count` RNG made `no_recall` and `opt_a` **100% identical** on every metric `(teleports, recalls, empty_skips, gap_outs)`:
    - `evening seed=415217`: `(2, 0, 5773, 952)` vs `(2, 0, 5773, 952)` (`IDENTICAL=True`)
    - `morning seed=445867`: `(4, 0, 5644, 954)` vs `(4, 0, 5644, 954)` (`IDENTICAL=True`)
    - `morning seed=456083`: `(1, 0, 5318, 963)` vs `(1, 0, 5318, 963)` (`IDENTICAL=True`)
    - `offpeak seed=445867`: `(1, 0, 15274, 1061)` vs `(1, 0, 15274, 1061)` (`IDENTICAL=True`)
    - `morning seed=415217`: `(1, 0, 5841, 962)` vs `(1, 0, 5841, 962)` (`IDENTICAL=True`)
  - *Experimental-hygiene note:* While not a signal-controller bug, sharing one RNG stream in `SensorFeed` prevents strict paired equality whenever one controller reads extra lanes. We left `envs/sensor_noise.py` untouched for reproducibility with prior baselines, and recommend switching `is_visible` to hash-based lookup starting in Goal 2.

### 8.2 Targeted Layer-2 Probe Backstop (Combined with Option A, `720` Runs Verified)

*All 4 variants keep Option A as Layer 1 and trigger a short probe green (ending immediately when nothing moves once hard Safety Rule 4 `min_green = 8 s` is met) when a targeted movement has had no green for `> T` seconds. All **720/720** raw SUMO `tripinfo.xml` files verified (`exact_match = True`, `max|d_wait| = 0.0050 s`, `max|d_travel| = 0.0050 s`, `max|d_maxW| = 0.0000 s`; saved in `results/final_goal1b/tripinfo_verification.csv`).*

| Variant | Controller | Correlated Tel (of 45) | Corr Wait (s) | Corr Worst MaxW (s) | Corr Backstop /h | Clean Wait (s) | Clean Cost vs Opt A | Clean M / E / O Cost | Clean Backstop /h | Safety Viol / Col |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| Opt A Only (Goal 1) | `actuated_dual_ring` | 150 | 30.71 | 602.0 | 0.00 | 29.16 | +0.00% | `0.00 / 0.00 / 0.00%` | 0.00 | 0 / 0 |
| Opt A Only (Goal 1) | `stage_d_v2` | 120 | 29.60 | 579.0 | 0.00 | 27.99 | +0.00% | `0.00 / 0.00 / 0.00%` | 0.00 | 0 / 0 |
| Right-Only (`180 s`) | `actuated_dual_ring` | **0** | 33.40 | 318.0 | 73.11 | 32.62 | +11.89% (+3.47 s) | `+9.09 / +8.76 / +25.55%` | 65.38 | 0 / 0 |
| Right-Only (`180 s`) | `stage_d_v2` | 3 | 32.69 | 368.0 | 71.49 | 31.10 | +11.09% (+3.10 s) | `+9.44 / +6.62 / +24.24%` | 64.89 | 0 / 0 |
| Right-Only (`240 s`) | `actuated_dual_ring` | 2 | 32.36 | 423.0 | 44.13 | 31.48 | +7.97% (+2.33 s) | `+7.09 / +5.20 / +16.45%` | 38.18 | 0 / 0 |
| Right-Only (`240 s`) | `stage_d_v2` | 1 | 31.55 | 472.0 | 43.44 | 30.05 | +7.34% (+2.05 s) | `+5.36 / +4.67 / +17.33%` | 38.49 | 0 / 0 |
| **Minor-6 (`180 s`)** | `actuated_dual_ring` | **0** | 33.35 | 328.0 | 74.73 | 32.60 | +11.81% (+3.44 s) | `+9.09 / +8.76 / +25.11%` | 67.91 | 0 / 0 |
| **Minor-6 (`180 s`)** | `stage_d_v2` | **0** | 33.04 | **289.0** | 75.47 | 31.05 | +10.92% (+3.06 s) | `+9.44 / +6.62 / +23.33%` | 66.93 | 0 / 0 |
| Minor-6 (`240 s`) | `actuated_dual_ring` | 1 | 32.22 | 399.0 | 44.13 | 31.44 | +7.82% (+2.28 s) | `+7.09 / +5.20 / +15.60%` | 38.73 | 0 / 0 |
| Minor-6 (`240 s`) | `stage_d_v2` | 1 | 31.61 | 462.0 | 45.22 | 30.02 | +7.25% (+2.03 s) | `+5.36 / +4.67 / +16.84%` | 38.78 | 0 / 0 |

- **Which lanes fire (clean traffic, `minor6_180`, 6,068 total firings across 90 runs):** Right turns account for **97.0%** of all firings (`SB_R`: `36.8%` / `24.6–25.0/h`, `NB_R`: `35.3%` / `23.6–24.0/h`, `EB_R`: `13.0%` / `8.7–8.8/h`, `WB_R`: `11.9%` / `8.0/h`), while `NB_SL` (`1.7%`, `1.1–1.2/h`) and `SB_SL` (`1.4%`, `1.0/h`) account for only **3.1%**. Top junction:movement spots: `J3 SB_R` (`8.40/h`), `J1 SB_R` (`8.29/h`), `J3 NB_R` (`8.19/h`), `J2 SB_R` (`8.13/h`), `J1 NB_R` (`7.90/h`), `J2 NB_R` (`7.68/h`).
- **Remaining teleports:** All **6** teleports under `r_only_180`/`r_only_240` occurred on **`NB_SL`/`SB_SL`** (`S1_to_J1_0`, `S2_to_J2_0`, `N2_to_J2_0`). Under `minor6_240`, `240 s` + barrier wait pushed `2` cars past SUMO's `300 s` limit (`J1 SB_R`, `J3 NB_SL`). Only **`minor6_180`** achieved **`0/90` correlated teleports**, but **NO variant passed `< 3%` normal-traffic cost** (`+7.25%` to `+11.89%`) because sparse right-turn lanes already caused ~97% of all empty-road probes, and each probe still requires hard `min_green = 8 s` (+ `6 s` clearance = `14 s`).
- **Chart:** `results/final_goal1b/goal1b_backstop_comparison.png`.

### 8.3 Paired 95% Confidence Intervals & "AI Only in Peak" Effect (`results/final_goal1b/paired_ci_and_peak_only.csv`)

| Comparison | Scenario (n) | Cand (s) | Ref (s) | Paired Δ (s) [95% CI] | % Change [95% CI] | Wins |
|---|---|---:|---:|---|---|---:|
| Clean `stage_d_v2` vs `actuated` | morning (15) | 33.93 | 35.60 | `-1.66 [-2.42, -0.90]` | `-4.67% [-6.80, -2.54%]` | 14/15 |
| Clean `stage_d_v2` vs `actuated` | evening (15) | 34.18 | 36.27 | `-2.09 [-3.14, -1.04]` | `-5.77% [-8.66, -2.87%]` | 12/15 |
| Clean `stage_d_v2` vs `actuated` | offpeak (15) | 15.87 | 15.61 | `+0.26 [-0.06, +0.58]` | `+1.66% [-0.40, +3.72%]` | 4/15 |
| **Clean `stage_d_v2` vs `actuated`** | **ALL (45)** | **27.99** | **29.16** | **`-1.17 [-1.68, -0.65]`** | **`-4.00% [-5.76, -2.24%]`** | **30/45** |
| Noisy (Opt A) `stage_d_v2` vs `actuated` | morning (15) | 34.74 | 36.30 | `-1.56 [-2.41, -0.71]` | `-4.29% [-6.64, -1.95%]` | 11/15 |
| Noisy (Opt A) `stage_d_v2` vs `actuated` | evening (15) | 35.23 | 36.68 | `-1.45 [-2.34, -0.57]` | `-3.96% [-6.37, -1.54%]` | 12/15 |
| Noisy (Opt A) `stage_d_v2` vs `actuated` | offpeak (15) | 17.74 | 17.14 | `+0.60 [+0.17, +1.03]` | `+3.49% [+0.99, +5.99%]` | 4/15 |
| **Noisy (Opt A) `stage_d_v2` vs `actuated`** | **ALL (45)** | **29.24** | **30.04** | **`-0.80 [-1.30, -0.30]`** | **`-2.67% [-4.34, -1.01%]`** | **27/45** |
| Clean Peak-only AI vs `actuated` | ALL (45) | **27.91** | 29.16 | **`-1.25 [-1.73, -0.77]`** | **`-4.29% [-5.95, -2.64%]`** | 26/45 |
| Clean Peak-only AI vs All-AI | ALL (45) | 27.91 | 27.99 | `-0.09 [-0.19, +0.02]` | `-0.31% [-0.69, +0.07%]` | 11/45 |
| Noisy Peak-only AI vs `actuated` | ALL (45) | **29.04** | 30.04 | **`-1.00 [-1.44, -0.57]`** | **`-3.34% [-4.78, -1.90%]`** | 23/45 |
| Noisy Peak-only AI vs All-AI | ALL (45) | 29.04 | 29.24 | **`-0.20 [-0.36, -0.04]`** | **`-0.68% [-1.22, -0.15%]`** | 11/45 |

- Peaks-only (`M+E`, `n=30`): clean **`-1.88 s [-2.49, -1.26]`** (`-5.22%`, `26/30` wins); noisy Option A **`-1.50 s [-2.08, -0.93]`** (`-4.12%`, `23/30` wins).


