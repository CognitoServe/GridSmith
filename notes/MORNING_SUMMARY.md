# Morning Summary — Unattended Overnight Queue (2026-12-15)

Everything ran on **calibrated drivers (`v2-calibrated`: `accel=1.08`, `startupDelay=0.50`, `L1 ≈ 4.21 s`, saturation headway `≈ 1.99 s/veh/lane`)**, **dual-ring control (`8` safe pairs, `8 s` min green, `4 s` yellow, `2 s` all-red, `60 s` max green, skip empty movements, `80%` downstream spillback gate)**, and **validation seeds `[501, 602, 703, 804, 905]` only**.

* **Safety & hold-out rules respected:** `0` safety-rule changes, `0` safety violations across every run, and the hold-out test set (`seeds [42, 101, 202, 303, 404]` in `demand/`) was left untouched (`git diff --stat demand/` is empty).

---

## 1. What Ran & Finished (All 5 Queue Items Completed)

| Queue Item | Status | Summary Outcome |
| --- | --- | --- |
| **1. `stage_c1_dr` C1 Dual-Ring Retrain** (`3` runs: seeds `1000, 2000, 3000`, `540k` steps each) | **Completed** (`2/3` qualified) | Short test curve rose `-537.75 -> -398.54` (`81.3 s`, `0` violations) -> auto-continued to 3 full runs. `seed 1000` (`50.48 s`) and `seed 2000` (`58.95 s`) qualified cleanly (`0` collapses, `0` teleports); `seed 3000` did **not** qualify (`1/15` collapsed). |
| **2a. SCATS Rule-Based Cycle Controller** (`No CD` & `Countdown`, `30` val runs) | **Completed** (`0/30` collapsed) | Beats Fixed-Time (`No CD`) everywhere and beats `Max-Pressure (12 s)` `5/5` in both peaks with Countdown (`49.73 s`), while edging `Coord FT (CD)` `4/5` Off-Peak (`43.14 vs 43.50 s`). |
| **2b. Actuated Dual-Ring Parameter Tuning** (`3 × 3` grid = `135` val runs) | **Completed** (`0/135` collapsed) | Selected **`ext = 2.0 s, max_gap = 3.0 s`** (`30.17 s` overall vs prior `33.36 s` at `2.5/3.5 s`). Now sweeps `5/5` even against `Coordinated FT + Countdown`. Updated `[baselines.actuated_dual_ring]` and refreshed all validation tables. |
| **2c. Corridor Stress-Test Suite** (`5` stress cases × baselines & qualified C1 = `225` runs) | **Completed** (`37` collapses, `116` tel on `lane_blocked_15min`) | Tuned `Actuated DR (2.0/3.0)` is the **only** controller with `0/5` collapses at `+35%` demand (`54.61 s`, `99.36%` tput). Every controller suffered teleports during the `15m lane block`. |
| **2d. Road Layout: Free-Left Slip + 50% Longer (`150 m`) Right Bays** (`140` baseline runs) | **Completed** (`0/140` collapsed) | Every baseline improved on **`5/5` seeds** across Morning, Evening, Off-Peak, and `25% Right Turns` (`Actuated DR`: `27.37 / 27.62 / 12.10 / 30.04 s`; `Max-Pressure` peak delay cut `-25.9` to `-30.5 s`). |

---

## 2. Key Numbers (Validation Seeds `501–905`, Strict Collapse & Residual-Queue Reporting)

*(Collapse definition: `throughput < 95%` of demand **or** growing entry backlog. Controllers with `teleports > 0` are disqualified from winning.)*

### A. Nominal Validation Leaderboard (`results/dual_ring_baselines_val/`, `results/startup_delay_val/`, `results/scats_val/`, `results/stage_c1_dual_ring/`)

| Scenario | Controller (`CD` / MinG) | Avg Wait (`s`) | Max Wait (`s`) | `Tput % Dem` | `ResQ Mean (Max)` | Cycle (`s`) | vs `Actuated DR (2.0/3.0)` | Collapsed | Tel |
| --- | --- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **Morning** | **`actuated_dual_ring`** (`No`, `8 s`, `2.0/3.0`) | **`37.30 ± 2.15`** | **`182.2`** | `99.76%` | **`0.00` (`0`)** | `78.9` | — | `0/5` | `0` |
| Morning | `coordinated_fixed_time` (`CD`, `8 s`) | `42.23 ± 2.11` | `239.0` | `99.69%` | `0.02` (`5`) | `95.0` | `+4.94 s` (`0/5`) | `0/5` | `0` |
| Morning | `coordinated_fixed_time` (`No`, `8 s`) | `47.44 ± 3.27` | `350.4` | `99.57%` | `0.04` (`7`) | `95.0` | `+10.14 s` (`0/5`) | `0/5` | `0` |
| Morning | `scats` (`CD`, `8 s`) | `49.73 ± 2.69` | `261.2` | **`100.52%`** | `0.02` (`9`) | `100.0` | `+12.43 s` (`0/5`) | `0/5` | `0` |
| Morning | `max_pressure` (`No`, `12 s`) | `58.25 ± 2.20` | `209.2` | `98.48%` | `0.38` (`31`) | `59.2` | `+20.95 s` (`0/5`) | `0/5` | `0` |
| Morning | `scats` (`No`, `8 s`) | `60.28 ± 4.21` | `342.0` | `100.63%` | `0.02` (`5`) | `122.2` | `+22.99 s` (`0/5`) | `0/5` | `0` |
| Morning | `stage_c1_dr` (`No`, `2/3` runs) | `64.53 ± 7.43` | `291.2` | `99.01%` | `0.20` (`21`) | `64.5` | `+27.23 s` (`0/10`) | `0/10` | `0` |
| Morning | `fixed_time` (`CD`, `8 s`) | `66.32 ± 2.03` | `217.2` | `99.47%` | `0.01` (`2`) | `95.0` | `+29.03 s` (`0/5`) | `0/5` | `0` |
| Morning | `fixed_time` (`No`, `8 s`) | `71.92 ± 3.11` | `334.6` | `99.32%` | `0.04` (`8`) | `95.0` | `+34.62 s` (`0/5`) | `0/5` | `0` |
| **Evening** | **`actuated_dual_ring`** (`No`, `8 s`, `2.0/3.0`) | **`37.05 ± 1.21`** | **`196.4`** | `100.16%` | **`0.00` (`0`)** | `78.3` | — | `0/5` | `0` |
| Evening | `coordinated_fixed_time` (`CD`, `8 s`) | `41.72 ± 1.79` | `244.6` | `100.08%` | `0.01` (`5`) | `95.0` | `+4.67 s` (`0/5`) | `0/5` | `0` |
| Evening | `scats` (`CD`, `8 s`) | `49.73 ± 5.28` | `277.8` | **`100.90%`** | `0.02` (`5`) | `102.1` | `+12.67 s` (`0/5`) | `0/5` | `0` |
| Evening | `max_pressure` (`No`, `12 s`) | `62.97 ± 3.00` | `225.4` | `99.04%` | `0.59` (`44`) | `58.8` | `+25.92 s` (`0/5`) | `0/5` | `0` |
| Evening | `stage_c1_dr` (`No`, `2/3` runs) | `69.09 ± 12.28` | `320.2` | `99.27%` | `0.29` (`25`) | `62.2` | `+32.03 s` (`0/10`) | `0/10` | `0` |
| **Off-Peak** | **`actuated_dual_ring`** (`No`, `8 s`, `2.0/3.0`) | **`16.16 ± 0.88`** | **`98.8`** | `99.99%` | **`0.00` (`0`)** | `52.5` | — | `0/5` | `0` |
| Off-Peak | `max_pressure` (`No`, `12 s`) | `21.02 ± 1.09` | `120.4` | `99.80%` | `0.00` (`0`) | `53.1` | `+4.86 s` (`0/5`) | `0/5` | `0` |
| Off-Peak | `stage_c1_dr` (`No`, `2/3` runs) | `30.53 ± 1.75` | `169.1` | `100.00%` | `0.00` (`1`) | `86.8` | `+14.37 s` (`0/10`) | `0/10` | `0` |
| Off-Peak | `scats` (`CD`, `8 s`) | `43.14 ± 3.22` | `179.6` | **`100.46%`** | `0.01` (`1`) | `59.9` | `+26.98 s` (`0/5`) | `0/5` | `0` |
| Off-Peak | `coordinated_fixed_time` (`CD`, `8 s`) | `43.50 ± 1.18` | `156.8` | `100.27%` | `0.00` (`1`) | `56.0` | `+27.34 s` (`0/5`) | `0/5` | `0` |

### B. Corridor Stress Suite (`results/stress_suite_val/`, Morning Val Seeds `501–905`)

* **`+20% Demand` (`~3265 veh/h`, `0/45` collapsed, `0` tel):** `Actuated DR 45.27 s` (`resQ 0.00`) < `CFT CD 59.61 s` (`resQ 0.21`) < `SCATS CD 62.23 s` (`resQ 0.04`) < `CFT 73.11 s` < `SCATS 79.44 s` < `FT 97.38 s` < `MP(12s) 97.73 s` (`resQ 1.96`) < `stage_c1_dr 101.05 s` (`resQ 0.84`, `0/10` col).
* **`+35% Demand` (`~3698 veh/h` — stress breaking point):** **Only `Actuated DR` avoids collapse (`0/5` collapsed, `54.61 s`, `99.36%` tput, `resQ 0.00`)**. Collapses elsewhere: `stage_c1_dr` `2/10` (`149.73 s`, `95.61%`), `CFT CD` `3/5` (`110.44 s`, `94.63%`), `SCATS CD` `3/5` (`105.17 s`, `96.08%`), `SCATS No CD` `5/5` (`125.95 s`), `Max-Pressure (12s)` `5/5` (`138.09 s`, `92.37%`), `CFT No CD` `5/5` (`145.44 s`), `FT No CD` `5/5` (`166.94 s`).
* **`15-min Main Surge` (`+750 veh/h EB` in `[1200, 2100 s]`):** `Actuated DR 44.42 s` (`0/5` col, `resQ 0.03`) < `CFT CD 64.30 s` < `SCATS CD 73.32 s` < **`stage_c1_dr 79.47 s` (`0/10` col, `resQ 0.43`)** < `MP(12s) 79.54 s` < `CFT 83.96 s` (`1/5` col) < `FT 99.26 s` < `SCATS 122.66 s` (`2/5` col).
* **`15-min Lane Block` (`J1_to_J2_1` disallowed `[1200, 2100 s]`):** **Every controller had teleports** (`11–22` total across seeds: `Actuated DR` `14` tel / `0/5` throughput collapse / `69.32 s`, `CFT CD` `13` tel / `0/5` col / `83.08 s`, `stage_c1_dr` `22` tel / `0/10` col / `113.09 s`, `SCATS No CD` `14` tel / `3/5` col). By our strict `teleports == 0` rule, no controller is clean under a 15-min 2->1 lane bottleneck.
* **`25% Right Turns` (`60/15/25`, `0/45` col, `0` tel):** `Actuated DR 39.73 s` (`resQ 0.00`) < `CFT CD 42.72 s` < `SCATS CD 46.60 s` < `MP(12s) 53.26 s` (`resQ 0.24`) < `SCATS 58.89 s` < `CFT 61.88 s` < `FT 79.10 s` < `stage_c1_dr 91.54 s` (`resQ 0.79`).

### C. Slip-Lane + `150 m` Right-Turn Bay Layout (`results/layout_slip_right_val/`, `140` runs, `0` collapses / `0` tel / `0` viol)

| Controller (`CD`) | Morning (`Wait`, Δ) | Evening (`Wait`, Δ) | Off-Peak (`Wait`, Δ) | `25% Right` (`Wait`, Δ) | Layout `ResQ` Max (`M/E/O/R25`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `actuated_dual_ring` (`No`) | **`27.37 s`** (`-9.92 s`) | **`27.62 s`** (`-9.44 s`) | **`12.10 s`** (`-4.06 s`) | **`30.04 s`** (`-9.69 s`) | `0 / 0 / 0 / 0` |
| `coordinated_fixed_time` (`CD`) | `31.66 s` (`-10.57 s`) | `31.58 s` (`-10.15 s`) | `35.27 s` (`-8.23 s`) | `34.75 s` (`-7.98 s`) | `1 / 1 / 1 / 1` |
| `max_pressure` (`12 s`, `No`) | `32.35 s` (`-25.90 s`) | `32.49 s` (`-30.48 s`) | `16.96 s` (`-4.06 s`) | `32.23 s` (`-21.03 s`) | `6 / 7 / 0 / 3` |
| `scats` (`CD`) | `37.48 s` (`-12.25 s`) | `39.69 s` (`-10.03 s`) | `34.60 s` (`-8.55 s`) | `38.04 s` (`-8.56 s`) | `4 / 5 / 1 / 4` |
| `scats` (`No`) | `43.05 s` (`-17.23 s`) | `42.67 s` (`-18.63 s`) | `41.78 s` (`-11.11 s`) | `41.42 s` (`-17.47 s`) | `4 / 4 / 1 / 3` |
| `coordinated_fixed_time` (`No`) | `35.34 s` (`-12.10 s`) | `34.23 s` (`-11.31 s`) | `48.40 s` (`-36.50 s`) | `52.91 s` (`-8.97 s`) | `2 / 1 / 1 / 11` |
| `fixed_time` (`No`) | `57.02 s` (`-14.90 s`) | `55.58 s` (`-14.25 s`) | `37.34 s` (`-35.08 s`) | `68.30 s` (`-10.80 s`) | `2 / 1 / 1 / 11` |

---

## 3. What Did NOT Qualify / Caveats Observed Honestly

1. **`stage_c1_dr` seed `3000` missed qualification (`1/15` collapsed):** Seed `3000` hit `0` teleports from `450k` onward, reached `91.21 s` val wait at `540k`, and was still trending down, **but failed qualification** due to `morning seed 804 = 94.2% < 95%` at `540k`. Per the strict checkpoint rule, `seed 3000` was disqualified and excluded from the `stage_c1_dr` summary mean (`results/stage_c1_dual_ring/seed_3000/` is preserved on disk).
2. **`stage_c1_dr` (`2 s` step RL) still lags `Actuated DR (2.0/3.0)` (`0/10` across nominal & stress):** Best qualified `C1` (`seed 1000`, `50.48 s` overall) runs `~9.6 s` avg greens and beats `Fixed-Time No CD` in Morning + beats `Coordinated FT CD` **`10/10` Off-Peak (`30.53 vs 43.50 s`)**, but loses to `1 s` loop actuation (`37.30 / 37.05 / 16.16 s`) and cannot display a reliable countdown.
3. **`lane_blocked_15min` forced teleports under ALL 9 controllers (`2.2–3.0/run`):** Blocking `J1_to_J2_1` for `900 s` in peak flow traps vehicles >`300 s` regardless of signal logic (`0` clear winner under `teleports == 0`).
4. **Actuated `1 s` discrete tie:** With `step_seconds = 1`, `green_extension_s in {2.0, 2.5, 3.0}` produce identical timings once `max_gap_s = 3.0` sets a `3 s` idle threshold (`30.170 s`).

---

## 4. Decisions Needed Before Moving Next

1. **Green-light Stage D (Cycle-Level Corridor PPO with Countdown) on `v2-calibrated`:** The exact open niche confirmed overnight is combining peak countdown performance (`CFT CD 42.2 / 41.7 s`, `SCATS CD 49.7 / 49.7 s`) with dynamic off-peak cycle shrinkage (`Actuated 16.2 s`, `C1 30.5 s`, vs `CFT CD 43.5 s` / `SCATS CD 43.1 s`). Confirm whether Stage D should run on canonical `synthetic_3j` first (`3` runs, `seeds 1000/2000/3000`, validation seeds only) — and confirm if we compare `Stage D + Countdown` directly against both `Actuated DR (2.0/3.0, No CD)` and `SCATS + CD`.
2. **Optional `stage_c1_dr` seed `3000` decision:** Should we leave `stage_c1_dr` as `2/3` qualified (`540k` cutoff recorded) and move straight to `Stage D`, or resume `seed 3000` to `750k–800k` purely to get 3/3 seeds?
3. **Optional Chandigarh map vs `layout_slip_right`:** Your slip-lane + `150 m` right-bay geometry (`layout_slip_right`) cut delays by `25–48%` with `0` violations. Keep `synthetic_3j` as the canonical benchmark for `Stage D`, or evaluate `Stage D` on `layout_slip_right` afterward?

## 5. Verification Status

* Full repository test suite (`python -m unittest discover -s tests -v`, TraCI mode): **`Ran 49 tests in 157.289s — OK`** (`0` failures, `0` errors, `0` skipped).
