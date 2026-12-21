# Stage 2 Demand Lock — Chandigarh-Style 3×2 Grid (Locked BEFORE Any AI Run)

> **Claim label:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*
> **Rule:** Demand was selected strictly using `fixed_time` (Webster) and `actuated` (ext `2.0 s`, gap `3.0 s`) on sweep seeds `[610003, 610027, 610051]`. **Zero AI runs were performed before locking. Never change demand after seeing AI results.**

## 1. No-AI Demand Sweep Results (`results/chandigarh_3x2/demand_sweep_no_ai.csv`)

| Scale | NW / SE / Cross (vph) | Controller | Cycle (s) | `v/c` Dakshin SL | `v/c` Dakshin R | `v/c` Udyog SL | Avg Wait (s) | Max Wait (s) | Tput % | Pending End | Tel | Col | Collapsed (of 3) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 660 / 240 / 132 | actuated | 73 | 0.69 | 0.69 | 0.71 | 57.35 | 321.0 | 99.07% | 0.0 | 0 | 0 | 0 |
| 0.60 | 660 / 240 / 132 | fixed_time | 73 | 0.69 | 0.69 | 0.71 | 98.14 | 623.0 | 97.61% | 84.7 | 0 | 0 | 3 |
| **0.75** | **825 / 300 / 165** | **actuated** | **83** | **0.79** | **0.82** | **0.77** | **80.12** | **458.0** | **97.97%** | **0.0** | **0** | **0** | **0** |
| **0.75** | **825 / 300 / 165** | **fixed_time** | **83** | **0.79** | **0.82** | **0.77** | **139.35** | **712.0** | **95.53%** | **164.3** | **0** | **0** | **3** |
| 0.85 | 935 / 340 / 187 | actuated | 93 | 0.87 | 0.89 | 0.80 | 107.70 | 725.0 | 97.58% | 74.3 | 0 | 0 | 1 |
| 0.85 | 935 / 340 / 187 | fixed_time | 93 | 0.87 | 0.89 | 0.80 | 205.46 | 1308.0 | 91.26% | 218.7 | 0 | 0 | 3 |
| 0.95 | 1045 / 380 / 209 | actuated | 106 | 0.94 | 0.94 | 0.82 | 128.49 | 824.0 | 96.59% | 187.3 | 0 | 0 | 3 |
| 0.95 | 1045 / 380 / 209 | fixed_time | 106 | 0.94 | 0.94 | 0.82 | 278.20 | 1883.0 | 83.82% | 255.0 | 0 | 0 | 3 |
| 1.05 | 1155 / 420 / 231 | actuated | 125 | 1.07 | 1.09 | 0.86 | 151.96 | 932.0 | 97.42% | 487.0 | 0 | 0 | 3 |
| 1.05 | 1155 / 420 / 231 | fixed_time | 125 | 1.07 | 1.09 | 0.86 | 311.64 | 2229.0 | 80.50% | 309.7 | 0 | 0 | 3 |
| 1.15 | 1265 / 460 / 253 | actuated | 134 | 1.05 | 1.06 | 0.96 | 158.05 | 1252.0 | 95.54% | 638.7 | 0 | 0 | 3 |
| 1.15 | 1265 / 460 / 253 | fixed_time | 134 | 1.05 | 1.06 | 0.96 | 322.60 | 2154.0 | 79.51% | 458.0 | 0 | 0 | 3 |

## 2. Locked Vehicles/Hour per Outer Approach (Final)

| Scenario | Direction `ASSUMPTION` | `D_SE`, `U_SE` (heading NW) | `D_NW`, `U_NW` (heading SE) | Each Cross Stub (`S1/S2/S3 SW & NE`) | Total Network Demand |
|---|---|---:|---:|---:|---:|
| **`morning`** | Heavy NW on Dakshin & Udyog | **825 vph** | 300 vph | 165 vph | **3,240 vph** |
| **`evening`** | Heavy SE on Dakshin & Udyog | 300 vph | **825 vph** | 165 vph | **3,240 vph** |
| **`offpeak`** | Balanced (~40% of peak total) | **225 vph** | **225 vph** | **66 vph** | **1,296 vph** *(40.0%)* |

**Why `scale = 0.75` was locked:**
1. On the busiest Dakshin Marg approach, `v/c = 0.79` (straight+left) and **`v/c = 0.82`** (right turn) — right inside the `~80–90%` near-saturation target (`Udyog SL = 0.77`).
2. `actuated` achieves **`0/3` collapses, `0.0` pending backlog, `97.97%` throughput, `0` teleports, `0` collisions** — while `scale = 0.85` already pushed `actuated` into `1/3` collapses (`74.3` pending cars) because shared rightmost lanes with mixed buses/trucks/30% 2W saturate slightly earlier than nominal Webster capacity.
3. Keeps real headroom for Stage 3 stress tests (`+20%` and `+35%` demand).
4. **Honest note on `fixed_time`:** Even at `0.75`, static Webster had `164.3` pending vehicles at the end (`3/3` collapsed) because unpocketed shared right-turn lanes + buses/trucks reduce effective saturation flow relative to nominal Webster parameters.

## 3. Brand-New Stage 2 Seeds (Grep-Verified `0` Hits Across Repo & Workspace)

- **Demand-sweep seeds (retired after lock):** `[610003, 610027, 610051]`
- **Training seed starts (3 runs):** `[620000, 630000, 640000]`
- **Validation seeds (5, tuning & checkpoint selection only):** `[650113, 652217, 654319, 656429, 658531]`
- **Evaluation seeds (10, Stage 2 comparison):** `[660119, 662231, 664337, 666449, 668557, 670667, 672773, 674887, 676993, 679109]`
- All prior `synthetic_3j` training, val, test, hold-out, and final-final seeds remain untouched.
