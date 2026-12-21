# Experiment Log

## 2026-12-12 — Phase 4 (Demand) & Phase 5 (Baselines)

### What changed
- Added demand generation ([demand/generate_demand.py](file:///d:/Traffic_Management/demand/generate_demand.py)) with 5-minute warm-up (`300 s`, unmeasured) + 1-hour measured window (`3600 s`), cars only, ~70% straight / 15% left / 15% right turns, across 3 scenarios (`morning`, `evening`, `offpeak`) and 5 seeds (`42, 101, 202, 303, 404`) from [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml).
- Enabled SUMO stuck-vehicle teleport detection (`time_to_teleport = 300` in config, overriding `sumo-rl`'s default `-1`) so gridlock/starvation cannot hide.
- Implemented Fixed-Time (`[30, 15, 15, 15]` green, `4 s` yellow, `2 s` all-red) and Max-Pressure (halting-queue pressure on incoming minus internal downstream lanes, plus a `90 s` anti-starvation guard) in `baselines/`.

### Issues caught during tuning
1. **Raw vehicle-count Max-Pressure starved `P4` (`N–S right turns`)**: Using `getLastStepVehicleNumber` across 500 m arterial segments made `P1` look busy even from moving vehicles, starving `P4` until single cars waited >300 s and triggered `14–21` teleports (`600 s` max wait). Switching to `getLastStepHaltingNumber` + a `90 s` red-wait guard eliminated all teleports (`0` across all 30 runs).
2. **Peak volume tuning**: `820 / 320 / 135` veh/h was too light for Fixed-Time to struggle (`63.1 s` avg wait vs `58.1 s` off-peak). `1300 / 400 / 180` pushed `W_to_J1` right to queue growth (`362 s` max wait, `BUF 6`). `1250 / 400 / 180` puts Fixed-Time clearly under strain (`88–95 s` avg wait, `~69–74` stopped cars) with `0` teleports.

---

## 2026-12-12 — Baseline Improvements: Insertion Backlog, Coordinated Green Wave, `30 s` vs `60 s` Max Green, and `max wait` Definition

### What changed
1. **Insertion backlog metrics:** Added `avg_waiting_to_enter`, `max_waiting_to_enter` (via `sumo.simulation.getPendingVehicles()` every 1 s during `[300, 3900]`), and `avg_depart_delay_s` (from SUMO `tripinfo.departDelay`) to every run.
2. **Coordinated Fixed-Time baseline:** Added [baselines/coordinated_fixed_time.py](file:///d:/Traffic_Management/baselines/coordinated_fixed_time.py) using the same 4 phases and timings as `fixed_time`, with peak-direction green-wave offsets (`round(500 m / 13.89 m/s) = 36 s` per junction: `J1=0, J2=36, J3=72` in morning/offpeak; `J1=72, J2=36, J3=0` in evening).
3. **`30 s` vs `60 s` max-green test:** Re-ran all 3 controllers (`fixed_time`, `coordinated_fixed_time`, `max_pressure`) × 3 scenarios × 5 seeds with `max_green = 60 s` (using `[60, 15, 15, 15]` for fixed-time controllers) while keeping `max_green = 30` as the default in [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml). Results saved in [results/baselines/](file:///d:/Traffic_Management/results/baselines/summary.csv) (`runs_30s.csv`, `runs_60s.csv`, `runs.csv`, `summary_30s.csv`, `summary_60s.csv`, `summary.csv`, `comparison.png`).

### Exact definition of `max_waiting_time_s` ("max wait")
Verified directly against SUMO (`--tripinfo-output` + `--tripinfo-output.write-unfinished`, checking vehicles with `waitingCount >= 2` against a per-second `speed < 0.1 m/s` counter):
* **`max_waiting_time_s` is the TOTAL cumulative time a vehicle spends stopped (`speed < 0.1 m/s`) across its entire trip**, summed across all stops and all junctions (`J1`, `J2`, `J3`)—**not** a single continuous stop at one red light.
* It takes the maximum `waitingTime` over both trips that finished during the 1-hour window (`300 <= arrival <= 3900`) and unfinished vehicles still inside the network at `t = 3900` (so a starved vehicle stuck at the end of the hour cannot be missed).

### Results (5-seed mean +/- std, `[300 s, 3900 s]`, `0` violations & `0` teleports across all 90 runs)
| Max Green | Scenario | Controller | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Avg Queue | Wait-to-Enter | Depart Delay (s) | Throughput (/h) | Switches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **30 s** | Morning | Fixed-Time | 206.8 ± 10.9 | 87.9 ± 7.6 | 300.4 ± 47.1 | 68.5 ± 7.0 | 0.03 | 0.53 | 2665.0 ± 18.7 | 435.0 |
| **30 s** | Morning | Coordinated FT | 186.1 ± 12.3 | 69.1 ± 8.8 | 254.4 ± 67.3 | 54.3 ± 8.2 | 0.20 | 0.53 | 2686.0 ± 18.5 | 437.0 |
| **30 s** | Morning | Max-Pressure | 165.3 ± 4.6 | 51.1 ± 3.4 | 199.2 ± 5.4 | 39.0 ± 2.8 | 0.03 | 0.53 | 2727.0 ± 25.2 | 431.6 |
| **60 s** | Morning | Fixed-Time | 180.1 ± 4.4 | 68.6 ± 3.7 | 299.4 ± 26.6 | 52.5 ± 2.9 | 0.03 | 0.53 | 2721.6 ± 23.4 | 336.0 |
| **60 s** | Morning | Coordinated FT | 171.5 ± 4.0 | 61.0 ± 3.4 | 305.0 ± 35.6 | 46.7 ± 2.6 | 0.03 | 0.53 | 2717.4 ± 25.4 | 334.0 |
| **60 s** | Morning | Max-Pressure | 165.5 ± 5.6 | 51.4 ± 4.1 | 208.8 ± 13.9 | 39.2 ± 3.1 | 0.03 | 0.53 | 2725.4 ± 20.4 | 430.8 |
| **30 s** | Evening | Fixed-Time | 216.0 ± 11.4 | 94.7 ± 8.1 | 318.8 ± 26.9 | 73.6 ± 6.6 | 0.03 | 0.53 | 2662.0 ± 26.2 | 435.0 |
| **30 s** | Evening | Coordinated FT | 196.4 ± 10.7 | 77.0 ± 8.1 | 266.4 ± 25.6 | 60.2 ± 6.3 | 0.03 | 0.53 | 2676.4 ± 26.7 | 437.0 |
| **30 s** | Evening | Max-Pressure | 166.8 ± 4.3 | 52.1 ± 3.4 | 214.8 ± 12.1 | 39.6 ± 2.6 | 0.03 | 0.53 | 2727.4 ± 17.9 | 431.0 |
| **60 s** | Evening | Fixed-Time | 180.1 ± 2.4 | 68.6 ± 2.0 | 319.0 ± 68.4 | 52.4 ± 1.8 | 0.03 | 0.53 | 2726.2 ± 25.3 | 336.0 |
| **60 s** | Evening | Coordinated FT | 172.7 ± 2.2 | 62.0 ± 2.0 | 327.0 ± 55.0 | 47.4 ± 1.8 | 0.03 | 0.53 | 2719.4 ± 21.8 | 334.0 |
| **60 s** | Evening | Max-Pressure | 168.9 ± 3.0 | 53.8 ± 1.7 | 213.4 ± 12.1 | 41.1 ± 1.6 | 0.03 | 0.53 | 2715.0 ± 14.8 | 431.2 |
| **30 s** | Off-peak | Fixed-Time | 163.1 ± 2.2 | 58.3 ± 0.9 | 185.0 ± 18.5 | 18.3 ± 0.6 | 0.00 | 0.51 | 1131.2 ± 33.9 | 435.0 |
| **30 s** | Off-peak | Coordinated FT | 145.5 ± 1.6 | 41.3 ± 0.6 | 172.8 ± 10.2 | 13.1 ± 0.3 | 0.00 | 0.51 | 1138.2 ± 35.8 | 437.0 |
| **30 s** | Off-peak | Max-Pressure | 138.7 ± 1.1 | 34.7 ± 1.3 | 190.2 ± 8.9 | 11.0 ± 0.6 | 0.00 | 0.51 | 1133.8 ± 34.7 | 427.8 |
| **60 s** | Off-peak | Fixed-Time | 154.4 ± 2.5 | 51.4 ± 1.4 | 175.2 ± 13.0 | 16.2 ± 0.3 | 0.00 | 0.51 | 1136.4 ± 34.4 | 336.0 |
| **60 s** | Off-peak | Coordinated FT | 155.7 ± 2.8 | 52.3 ± 2.0 | 200.6 ± 13.4 | 16.5 ± 0.4 | 0.00 | 0.51 | 1134.2 ± 35.9 | 334.0 |
| **60 s** | Off-peak | Max-Pressure | 138.6 ± 1.1 | 34.6 ± 1.1 | 183.8 ± 10.5 | 11.0 ± 0.7 | 0.00 | 0.51 | 1135.6 ± 34.4 | 425.6 |

### Observations & What to try next
* **Why Fixed-Time `30 s` peak throughput (`~2665/h`) was slightly lower than `~2727/h`:** Insertion backlog (`avg_waiting_to_enter ≈ 0.03`, `avg_depart_delay_s ≈ 0.53 s`) is essentially zero—cars enter immediately. The `~60` vehicle/h difference is cars sitting inside the larger corridor queues (`68.5–73.6` vs `39.0–39.6`) at `t = 3900`.
* **Coordinated green wave works:** `Coordinated FT 30 s` cuts wait time by `18–29%` vs uncoordinated `Fixed-Time 30 s` across all 3 scenarios, while `Max-Pressure` still leads overall.
* **`30 s` vs `60 s` trade-off:** `60 s` helps fixed-time peak throughput/wait (at the cost of higher peak `maxWait` `305–327 s` and noticeably worse off-peak `Coordinated FT` wait `41.3 -> 52.3 s`), while `Max-Pressure` is almost unchanged (`~51–54 s` peak, `~35 s` off-peak).
* **Next:** Decide whether to keep `max_green = 30 s` or switch to `60 s` in `config/settings.toml`, then begin **Phase 6 (RL Stage A)**.

---

## 2026-12-12 — Coordinated FT Off-Peak Check & Phase 6 (RL Stage A: Independent Shared PPO, Reward Step 1)

### 1. Coordinated Fixed-Time `60 s` Off-Peak Check (`52.3 s` vs Plain FT `51.4 s`)
- **Finding: NOT a bug — asymmetric one-way green wave effect on balanced traffic.**
  - Cycle is `129 s` (`[60, 15, 15, 15]` green + `6 s` clearance per phase). Offsets `[0, 36, 72] s` match `500 m / 13.89 m/s = 36 s`.
  - Measured directly on `offpeak_seed42.rou.xml`: Eastbound wait drops (`35.8 s` vs `52.0 s` plain FT), **but** Westbound cars leaving `J2` during `[36, 96)` arrive at `J1` during `[72, 132) mod 129` right as `J1` turns red for `69 s`, pushing WB wait from `45.9 s` to `68.1 s`. Under balanced 50/50 off-peak demand, the opposing penalty slightly outweighs the one-way wave gain.
- Updated `max_green = 60` in [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml) and [AGENTS.md](file:///d:/Traffic_Management/AGENTS.md) Section 13; re-ran `coordinated_fixed_time` at `60 s` cleanly (`0` violations, `0` teleports).

### 2. Stage A Training & Held-Out Validation Selection
- **Setup:** [envs/rl_vec_env.py](file:///d:/Traffic_Management/envs/rl_vec_env.py) and [agents/train_stage_a.py](file:///d:/Traffic_Management/agents/train_stage_a.py) train **1 shared PPO policy** (`MlpPolicy`, `device="cpu"`, `diff-waiting-time` reward ONLY, local junction observation & reward) across `10` CPU workers (`30` streams, `n_steps = 96`, `rollout_batch = 2880` matching `6 × 3 × 160`, `batch_size = 96`) on `20`-minute (`1200 s`) chunks mixing `morning`, `evening`, and `offpeak`.
- **Disjoint seed splits:** Train `>= 1000` (`1000..91049`), Validation `[501, 602, 703, 804, 905]` (`demand/val/`), Test `[42, 101, 202, 303, 404]` (used ONCE on final chosen model).
- **Short test (`57,600` steps / `80` eps):** Finished in `285.5 s`; rolling reward `-30.57 -> -5.50`, rolling queue `71.07 -> 33.26`.
- **Long run (`360,000` steps / `500` eps):** Finished in `1438.6 s` (~24 min); rolling reward `-30.57 -> -2.85`, rolling queue `71.07 -> 23.00`. Checkpoints saved every `50k` steps (`ckpt_050000`..`ckpt_350000` + final `ckpt_360000`).
- **Validation (`8` checkpoints × `3` scenarios × `5` val seeds = `120` deterministic runs, [results/stage_a/validation_summary.csv](file:///d:/Traffic_Management/results/stage_a/validation_summary.csv)):**
  - `ckpt_050000`: wait `67.72 s`, maxWait `1678.5 s`, `933` tel | `ckpt_100000`: wait `42.64 s`, maxWait `427.7 s`, `118` tel
  - **`ckpt_150000` (SELECTED -> `best_stage_a_ppo.zip`)**: wait **`41.91 s`**, maxWait **`327.2 s`**, `0` viol, **`19` tel**
  - `ckpt_200000`: `40.91 s`, `23` tel | `ckpt_250000`: `41.27 s`, `31` tel | `ckpt_300000`: `40.55 s`, `37` tel | `ckpt_350000`: `40.81 s`, `35` tel | `ckpt_360000`: `40.59 s`, `36` tel
  - *Insight:* No Stage A checkpoint reached `0` teleports because Reward Step 1 (`diff-waiting-time` only) has no fairness penalty (`Step 3`): after `150k`, PPO squeezed average wait down another `~1.3 s` at the cost of nearly doubling minor-movement teleports (`19 -> 37`).

### 3. Final Test Results (`ckpt_150000`, `deterministic=True`, 5 Unseen Test Seeds `[42, 101, 202, 303, 404]`)
All `15` test runs had **`0` safety violations**. Notice in off-peak `Fixed-Time 60s` is the fairer fixed baseline than `Coordinated FT 60s` (one-way green wave).

| Scenario | Controller (60s) | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Avg Queue | Throughput (/h) | Switches | Avg Green (s) | Teleports (/run) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Morning | Fixed-Time 60s | 180.1 ± 4.4 | 68.6 ± 3.7 | 299.4 ± 26.6 | 52.5 ± 2.9 | 2721.6 | 336.0 | — | 0.0 |
| Morning | Coordinated FT 60s | 171.5 ± 4.0 | 61.0 ± 3.4 | 305.0 ± 35.6 | 46.7 ± 2.6 | 2717.4 | 334.0 | — | 0.0 |
| Morning | Max-Pressure 60s | 165.5 ± 5.6 | 51.4 ± 4.1 | **208.8 ± 13.9** | 39.2 ± 3.1 | 2725.4 | 430.8 | — | 0.0 |
| Morning | **Stage A PPO 60s** | **158.1 ± 2.7** | **45.4 ± 1.9** | 353.2 ± 17.9 | **34.6 ± 1.5** | **2726.4** | 431.2 | 19.01 | 2.6 |
| Evening | Fixed-Time 60s | 180.1 ± 2.4 | 68.6 ± 2.0 | 319.0 ± 68.4 | 52.4 ± 1.8 | 2726.2 | 336.0 | — | 0.0 |
| Evening | Coordinated FT 60s | 172.7 ± 2.2 | 62.0 ± 2.0 | 327.0 ± 55.0 | 47.4 ± 1.8 | 2719.4 | 334.0 | — | 0.0 |
| Evening | Max-Pressure 60s | 168.9 ± 3.0 | 53.8 ± 1.7 | **213.4 ± 12.1** | 41.1 ± 1.6 | 2715.0 | 431.2 | — | 0.0 |
| Evening | **Stage A PPO 60s** | **156.0 ± 1.2** | **43.7 ± 1.6** | 355.2 ± 34.5 | **33.3 ± 1.1** | **2729.4** | 431.2 | 19.03 | 2.4 |
| Off-peak | Fixed-Time 60s *(fairer FT)* | 154.4 ± 2.5 | 51.4 ± 1.4 | **175.2 ± 13.0** | 16.2 ± 0.3 | 1136.4 | 336.0 | — | 0.0 |
| Off-peak | Coordinated FT 60s | 155.7 ± 2.8 | 52.3 ± 2.0 | 200.6 ± 13.4 | 16.5 ± 0.4 | 1134.2 | 334.0 | — | 0.0 |
| Off-peak | Max-Pressure 60s | **138.6 ± 1.1** | **34.6 ± 1.1** | 183.8 ± 10.5 | **11.0 ± 0.7** | 1135.6 | 425.6 | — | 0.0 |
| Off-peak | **Stage A PPO 60s** | 139.2 ± 2.5 | 35.2 ± 1.6 | 221.6 ± 53.1 | 11.1 ± 0.7 | **1138.2** | 432.0 | 19.00 | 0.0 |

### 4. Per-Junction Phase Usage & Max Wait (`results/stage_a/test_junction_summary.csv`)
- **Average green length (`P1–P4`):** Nearly fixed at **`19.00–19.14 s`** everywhere (`~431–432` switches/h) — PPO rotates at the fastest interval allowed (`min_green = 15 s` + `5 s` step offset from `6 s` clearance = `19 s`), never staying longer because there is no switching penalty (`Step 4`).
- **Phase picks (`P1 / P2 / P3 / P4`) & Junction Max Wait (`mean / worst` single car stopped at junction):**
  - **Morning:** `J1`: `44.6% / 23.3% / 23.2% / 8.9%` (`maxWait 315.4 / 377.0 s`); `J2`: `41.7% / 21.0% / 26.1% / 11.3%` (`236.0 / 276.0 s`); `J3`: `39.7% / 21.1% / 27.8% / 11.4%` (`265.2 / 300.0 s`).
  - **Evening:** `J1`: `40.1% / 21.9% / 26.4% / 11.5%` (`maxWait 307.4 / 412.0 s`); `J2`: `41.7% / 21.4% / 25.7% / 11.3%` (`283.2 / 300.0 s`); `J3`: `45.3% / 23.5% / 21.4% / 9.9%` (`284.6 / 300.0 s`).
  - **Off-peak:** `J1`: `38.5% / 23.6% / 25.6% / 12.4%` (`167.8 / 216.0 s`); `J2`: `38.2% / 22.8% / 26.2% / 12.8%` (`161.0 / 188.0 s`); `J3`: `38.8% / 22.8% / 25.8% / 12.6%` (`164.8 / 196.0 s`).

### 5. Where AI Wins, Where It Loses, & What To Try Next
- **Wins:** Beats Fixed-Time (`-34%` to `-36%` wait), Coordinated FT (`-26%` to `-30%` wait), AND Max-Pressure (`-12%` to `-19%` wait) in both peak scenarios on average wait, travel time, and queue length; matches Max-Pressure in off-peak (`35.2 s` vs `51.4 s` plain FT) with `0` safety violations.
- **Loses:** Peak `maxWait` (`353–355 s` vs `209–213 s` Max-Pressure) and peak teleports (`2.4–2.6/run` vs `0` for all baselines), caused by starving occasional low-volume right turns (`P4` picked only `8.9–11.5%`) and rapid `19 s` phase cycling.
- **Next (Phase 7 — Reward Steps 2–4, one at a time):** Add **fairness penalty** (`Step 3`, or test pressure `Step 2` then `Step 3` in order) and **switching penalty** (`Step 4`) so Stage A retains its `~44 s` average wait while eliminating minor-lane teleports (`0` teleports) and extending green phases naturally when warranted.

---

## 2026-12-12 — Keep-vs-Switch Check, Reordered Rules, & Phase 7 Experiments A and B

### 1. Why Stage A Always Had `~19 s` Greens (Agent Choice vs Environment Limit)
- Inspected [envs/safe_env.py](file:///d:/Traffic_Management/envs/safe_env.py) and logged every `ready == 1` (`GREEN` and `green_elapsed >= 15 s`) decision of `Stage A PPO` (`ckpt_150000`) on seed `42`:
  - `morning`: **`KEEP = 1`, `SWITCH = 432`** | `evening`: **`KEEP = 3`, `SWITCH = 431`** | `offpeak`: **`KEEP = 0`, `SWITCH = 432`**
- **Conclusion:** **Agent's choice, not an environment limitation.** `SafeTrafficSignal` lets the agent keep its current phase in `5 s` steps up to `60 s` (and Stage A did pick `KEEP` 1 time in morning and 3 times in evening). Without a switching penalty (`Step 3`), Stage A learned to rotate at the shortest green permitted (`19 s`, caused by `4s yellow + 2s all-red = 6s` shifting `5 s` steps onto `4, 9, 14, 19`).

### 2. Rule & Reward-Order Updates (`AGENTS.md`)
- Any controller with `teleports > 0` cannot be called a winner; teleports reported separately in every table.
- Fixed validation selection rule: lowest validation `avg_waiting_time_s` among checkpoints with **`0` validation teleports** and `0` safety violations (if none qualify, report honestly — do not pick a least-bad checkpoint).
- Reordered reward steps in [AGENTS.md](file:///d:/Traffic_Management/AGENTS.md): **Step 2 = Fairness Penalty** (`90 s` threshold), **Step 3 = Switching Penalty**; **Pressure** moved to **Stage B/C** (since it depends on downstream neighbours).

### 3. Experiment A (`exp_a_fairness_reward`: Fairness Penalty in Reward ONLY, weight `4.0`, `>90 s`)
- Trained `360,000` steps (`2472.9 s` wall-clock). Separate reward logs show the `>90 s` fairness penalty fell monotonically from **`-2240.37` → `-58.08`** per episode while mean queue dropped **`75.57` → `32.42`**.
- **Strict Validation ([results/exp_a_fairness_reward/validation_summary.csv](file:///d:/Traffic_Management/results/exp_a_fairness_reward/validation_summary.csv)):** Teleports dropped dramatically across training (`1064` at 50k → `958` → `753` → `24` → `4` → `5` → `3` at 350k → **`2` total teleports** across 15 runs at 360k; `val_avg_wait = 55.60 s`, `maxWait = 273.1 s`), **but `0` checkpoints reached `0` validation teleports**.
- Under the fixed rule (`NO_QUALIFYING_CHECKPOINT`), Exp A was **not** evaluated on test seeds or promoted as a candidate winner. *Why:* PPO's 25-dim local observation sees current lane queue density, not how many seconds each car has been waiting past `90 s`.

### 4. Experiment B (`exp_b_hard_guard`: Unchanged Reward + Same `90 s` Hard Anti-Starvation Guard as Max-Pressure)
- Trained `360,000` steps (`2059.0 s`), rolling reward `-46.14` → `-3.14`, queue `60.24` → `27.12` (`~38` guard overrides per 20-min episode).
- **Strict Validation ([results/exp_b_hard_guard/validation_summary.csv](file:///d:/Traffic_Management/results/exp_b_hard_guard/validation_summary.csv)):** **Every checkpoint (`50k`–`360k`) achieved `0` safety violations and `0` teleports**. Selected **`ckpt_350000`** (`val_avg_wait = 46.72 s`, `val_travel = 156.52 s`, `val_max_wait = 229.6 s`, `0` val teleports).
- **Final Test Evaluation (`ckpt_350000`, deterministic, 5 unseen test seeds `[42..404]`):** `0` safety violations and **`0` teleports on all 15 test runs (`winner_eligible = True`)**.

### 5. Combined Test Comparison ([results/phase7/comparison_all_60s.csv](file:///d:/Traffic_Management/results/phase7/comparison_all_60s.csv))
| Scenario | Controller (`60 s`) | Eligible (`0` tel)? | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Queue | Throughput (/h) | Switches | Avg Green (s) | Teleports (`/run` / `total`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Morning | Fixed-Time 60s | Yes | 180.1 ± 4.4 | 68.6 ± 3.7 | 299.4 ± 26.6 | 52.5 | 2721.6 | 336.0 | — | 0.0 / 0 |
| Morning | Coordinated FT 60s | Yes | 171.5 ± 4.0 | 61.0 ± 3.4 | 305.0 ± 35.6 | 46.7 | 2717.4 | 334.0 | — | 0.0 / 0 |
| Morning | Max-Pressure 60s | Yes | 165.5 ± 5.6 | 51.4 ± 4.1 | **208.8 ± 13.9** | 39.2 | **2725.4** | 430.8 | — | 0.0 / 0 |
| Morning | Stage A PPO 60s *(disqualified)* | **No** | *158.1 ± 2.7* | *45.4 ± 1.9* | *353.2 ± 17.9* | *34.6* | *2726.4* | 431.2 | 19.01 | **2.6 / 13** |
| Morning | **Exp B (PPO + 90s Guard)** | **Yes** | **162.9 ± 1.8** | **50.3 ± 1.2** | 225.6 ± 20.7 | **38.3** | 2724.0 | 397.8 | 21.17 | **0.0 / 0** |
| Evening | Fixed-Time 60s | Yes | 180.1 ± 2.4 | 68.6 ± 2.0 | 319.0 ± 68.4 | 52.4 | **2726.2** | 336.0 | — | 0.0 / 0 |
| Evening | Coordinated FT 60s | Yes | 172.7 ± 2.2 | 62.0 ± 2.0 | 327.0 ± 55.0 | 47.4 | 2719.4 | 334.0 | — | 0.0 / 0 |
| Evening | Max-Pressure 60s | Yes | 168.9 ± 3.0 | 53.8 ± 1.7 | **213.4 ± 12.1** | 41.1 | 2715.0 | 431.2 | — | 0.0 / 0 |
| Evening | Stage A PPO 60s *(disqualified)* | **No** | *156.0 ± 1.2* | *43.7 ± 1.6* | *355.2 ± 34.5* | *33.3* | *2729.4* | 431.2 | 19.03 | **2.4 / 12** |
| Evening | **Exp B (PPO + 90s Guard)** | **Yes** | **162.7 ± 1.1** | **50.2 ± 0.8** | 220.4 ± 17.2 | **38.4** | 2722.0 | 404.4 | 20.74 | **0.0 / 0** |
| Off-peak | Fixed-Time 60s *(fairer FT)* | Yes | 154.4 ± 2.5 | 51.4 ± 1.4 | **175.2 ± 13.0** | 16.2 | 1136.4 | 336.0 | — | 0.0 / 0 |
| Off-peak | Coordinated FT 60s *(1-way wave)* | Yes | 155.7 ± 2.8 | 52.3 ± 2.0 | 200.6 ± 13.4 | 16.5 | 1134.2 | 334.0 | — | 0.0 / 0 |
| Off-peak | **Max-Pressure 60s** | **Yes** | **138.6 ± 1.1** | **34.6 ± 1.1** | 183.8 ± 10.5 | **11.0** | 1135.6 | 425.6 | — | 0.0 / 0 |
| Off-peak | Stage A PPO 60s | Yes | 139.2 ± 2.5 | 35.2 ± 1.6 | 221.6 ± 53.1 | 11.1 | 1138.2 | 432.0 | 19.00 | 0.0 / 0 |
| Off-peak | **Exp B (PPO + 90s Guard)** | **Yes** | 143.2 ± 1.5 | 39.8 ± 1.3 | 208.8 ± 12.3 | 12.6 | **1138.8** | 397.0 | 21.22 | **0.0 / 0** |

*Note: Experiment A (`exp_a_fairness_reward`) did not qualify under the `0`-validation-teleport rule (`2` val teleports min at `ckpt_360000`, `val_avg_wait = 55.60 s`) and therefore has no test-seed row.*

### 6. Exp B Per-Junction Behaviour ([results/phase7/junction_phases_all.csv](file:///d:/Traffic_Management/results/phase7/junction_phases_all.csv))
- Unlike Stage A (`~19.0 s` on everything), `Exp B` extends main-road `P1` greens cleanly (**`22.5–25.8 s`** in peak, `23.7–24.6 s` off-peak) while keeping `P2/P3/P4` at `~19.0 s`, cuts switches (`397–404/h`), lifts peak `P4` share (`13.4–14.4%` vs `8.9–11.5%` in Stage A), relies on `150–152` guard overrides/h in peak (`109.8` off-peak), and slashes single-junction `maxWait` to **`129.2–154.8 s` mean (`130–194 s` worst)**.

---

## 2026-12-12 (continued) — Phase 7 Follow-up: Guard-Instrumented Max-Pressure, Exp C (Wait-Time Obs, No Guard), Exp D (Obs + Guard), and Paired Comparisons

### 1. Changes Made
1. **Honest baseline framing & guard counting ([baselines/max_pressure.py](file:///d:/Traffic_Management/baselines/max_pressure.py), [baselines/run_baselines.py](file:///d:/Traffic_Management/baselines/run_baselines.py)):**
   - Instrumented `MaxPressureController` with the exact same `guard_overrides` rule as `SafeSumoEnvironment` (increments only when starvation guard forces a different phase from pressure while `GREEN` and `green_elapsed >= min_green`).
   - Re-ran all three `60 s` baselines (`fixed_time`, `coordinated_fixed_time`, `max_pressure`) across the 5 test seeds `[42, 101, 202, 303, 404]` to record `guard_overrides` and per-junction `P1–P4` phase picks/green lengths (`results/baselines/junction_summary_60s.csv`). Max-Pressure triggers **`71.2 ± 6.2`** overrides in morning, **`68.4 ± 5.2`** in evening, and **`26.4 ± 4.2`** in off-peak — less than half of `Exp B`'s `152.4 / 149.8 / 109.8`.
   - Treated `Exp B` honestly as **on par** with Max-Pressure overall (ties morning, wins evening by `~6.6%`, loses off-peak by `~15.3%`, with `~2–4x` more guard overrides).
2. **Wait-time observation in `SafeObservationFunction` ([config/settings.toml](file:///d:/Traffic_Management/config/settings.toml), [envs/safe_env.py](file:///d:/Traffic_Management/envs/safe_env.py), [envs/rl_vec_env.py](file:///d:/Traffic_Management/envs/rl_vec_env.py)):**
   - Added `obs_include_max_wait = true`, `obs_max_wait_norm_s = 180.0`: appends 10 normalized values (`longest stopped vehicle wait per incoming lane / 180.0`, clipped to `[0, 1]`), expanding obs from `25` to `35` dims so the `90 s` threshold sits at `0.50` without saturating.
3. **Exp C (`exp_c_fairness_obs`):** Exact `Exp A` (`diff-waiting-time` + `fairness_weight = 4.0` above `90 s`, **`guard_max_red_wait = 0`**) + normalized max-wait obs ONLY.
4. **Exp D (`exp_d_fairness_obs_guard`):** Exact `Exp C` + `90 s` hard anti-starvation guard (`guard_max_red_wait = 90`).
5. **Paired seed-by-seed comparison ([agents/eval_stage_a.py](file:///d:/Traffic_Management/agents/eval_stage_a.py)):** Added `build_paired_comparison` comparing every RL controller vs `Max-Pressure 60s` on identical `(scenario, seed)` pairs, respecting the `0`-teleport disqualification rule per seed (`results/phase7/paired_vs_max_pressure_runs.csv`, `paired_vs_max_pressure_summary.csv`).

### 2. Validation Checkpoint Selection (`val_seeds = [501, 602, 703, 804, 905]`, 120 runs each)
- **Exp C (`360k` training in `2,489.9 s`, rolling fair penalty `-1764.6 -> -4.82`):** **ALL 8 checkpoints (`50k..360k`) achieved `0` validation teleports and `0` safety violations without any hard guard!** Selected **`ckpt_300000`** (`val_avg_wait = 45.63 s`, `val_max_wait = 184.4 s`, `0` teleports).
- **Exp D (`360k` training in `2,236.1 s`):** **ALL 8 checkpoints achieved `0` validation teleports and `0` safety violations.** Selected **`ckpt_200000`** (`val_avg_wait = 45.68 s`, `val_max_wait = 203.2 s`, `57.9` val overrides, `0` teleports).

### 3. Test-Seed Results (`42, 101, 202, 303, 404` — All 60 s Max Green)
See [results/phase7/comparison_all_60s.csv](file:///d:/Traffic_Management/results/phase7/comparison_all_60s.csv), [results/phase7/comparison_all_60s.png](file:///d:/Traffic_Management/results/phase7/comparison_all_60s.png), [results/phase7/guard_overrides_comparison.png](file:///d:/Traffic_Management/results/phase7/guard_overrides_comparison.png):

| Scenario | Controller | Winner Elig.? | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Queue (cars) | Tput (/h) | Avg Green (s) | Guard Overrides | Teleports (avg / total) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Morning | Fixed-Time 60s | Yes | 180.1 ± 4.4 | 68.6 ± 3.7 | 299.4 | 52.5 | 2721.6 | 25.95 | 0.0 | 0.0 / 0 |
| Morning | Coordinated FT 60s | Yes | 171.5 ± 4.0 | 61.0 ± 3.4 | 305.0 | 46.7 | 2717.4 | 26.12 | 0.0 | 0.0 / 0 |
| Morning | Max-Pressure 60s | Yes | 165.5 ± 5.6 | 51.4 ± 4.1 | 208.8 | 39.2 | 2725.4 | 19.05 | 71.2 ± 6.2 | 0.0 / 0 |
| Morning | Stage A PPO *(disq.)* | **No** | *158.1 ± 2.7* | *45.4 ± 1.9* | *353.2* | *34.6* | *2726.4* | 19.01 | 0.0 | **2.6 / 13** |
| Morning | Exp B (90s Guard) | Yes | 162.9 ± 1.8 | 50.3 ± 1.2 | 225.6 | 38.3 | 2724.0 | 21.17 | 152.4 ± 4.4 | 0.0 / 0 |
| Morning | **Exp C (Obs+Fair, No Guard)** | **Yes** | 165.0 ± 4.0 | 51.0 ± 3.0 | 208.0 | 39.0 | 2719.6 | 19.14 | **0.0** | **0.0 / 0** |
| Morning | **Exp D (Obs+Fair+Guard)** | **Yes** | 164.0 ± 4.5 | 50.5 ± 3.3 | **205.0** | 38.6 | 2721.8 | 19.35 | 66.0 ± 7.7 | **0.0 / 0** |
| Evening | Fixed-Time 60s | Yes | 180.1 ± 2.4 | 68.6 ± 2.0 | 319.0 | 52.4 | 2726.2 | 25.95 | 0.0 | 0.0 / 0 |
| Evening | Coordinated FT 60s | Yes | 172.7 ± 2.2 | 62.0 ± 2.0 | 327.0 | 47.4 | 2719.4 | 26.12 | 0.0 | 0.0 / 0 |
| Evening | Max-Pressure 60s | Yes | 168.9 ± 3.0 | 53.8 ± 1.7 | 213.4 | 41.1 | 2715.0 | 19.05 | 68.4 ± 5.2 | 0.0 / 0 |
| Evening | Stage A PPO *(disq.)* | **No** | *156.0 ± 1.2* | *43.7 ± 1.6* | *355.2* | *33.3* | *2729.4* | 19.03 | 0.0 | **2.4 / 12** |
| Evening | Exp B (90s Guard) | Yes | **162.7 ± 1.1** | **50.2 ± 0.8** | 220.4 | **38.4** | 2722.0 | 20.74 | 149.8 ± 5.3 | 0.0 / 0 |
| Evening | **Exp C (Obs+Fair, No Guard)** | **Yes** | 165.2 ± 0.7 | 51.1 ± 1.0 | **190.8** | 39.0 | **2732.8** | 19.10 | **0.0** | **0.0 / 0** |
| Evening | **Exp D (Obs+Fair+Guard)** | **Yes** | 164.9 ± 2.8 | 50.9 ± 1.9 | 207.4 | 38.7 | 2725.8 | 19.25 | 62.0 ± 2.5 | **0.0 / 0** |
| Off-peak | Fixed-Time 60s *(fairer FT)* | Yes | 154.4 ± 2.5 | 51.4 ± 1.4 | 175.2 | 16.2 | 1136.4 | 25.95 | 0.0 | 0.0 / 0 |
| Off-peak | Coordinated FT 60s *(1-way wave)* | Yes | 155.7 ± 2.8 | 52.3 ± 2.0 | 200.6 | 16.5 | 1134.2 | 26.12 | 0.0 | 0.0 / 0 |
| Off-peak | **Max-Pressure 60s** | **Yes** | **138.6 ± 1.1** | **34.6 ± 1.1** | 183.8 | **11.0** | 1135.6 | 19.34 | 26.4 ± 4.2 | **0.0 / 0** |
| Off-peak | Stage A PPO 60s | Yes | 139.2 ± 2.5 | 35.2 ± 1.6 | 221.6 | 11.1 | 1138.2 | 19.00 | 0.0 | 0.0 / 0 |
| Off-peak | Exp B (90s Guard) | Yes | 143.2 ± 1.5 | 39.8 ± 1.3 | 208.8 | 12.6 | 1138.8 | 21.22 | 109.8 ± 6.8 | 0.0 / 0 |
| Off-peak | **Exp C (Obs+Fair, No Guard)** | **Yes** | 140.2 ± 2.2 | 36.4 ± 1.9 | **170.2** | 11.5 | 1138.0 | 20.41 | **0.0** | **0.0 / 0** |
| Off-peak | **Exp D (Obs+Fair+Guard)** | **Yes** | 141.4 ± 1.5 | 37.6 ± 1.7 | 185.4 | 11.9 | **1140.0** | 19.76 | 44.6 ± 5.0 | **0.0 / 0** |

### 4. Paired Seed-by-Seed Comparison vs Max-Pressure 60s ([results/phase7/paired_vs_max_pressure_summary.csv](file:///d:/Traffic_Management/results/phase7/paired_vs_max_pressure_summary.csv))
- **Exp B vs MP:** Morning **2/5 RL wins** (`-1.06 ± 3.77 s`), Evening **5/5 RL wins** (`-3.59 ± 1.71 s`), Off-peak **0/5 RL wins** (`+5.29 ± 0.79 s`). Relied on `+81 to +83` *more* guard overrides than Max-Pressure. Verdict: **on par overall**, noisy in morning, heavy guard reliance.
- **Exp C vs MP (`0` guard overrides):** Morning **3/5 RL wins** (`-0.39 ± 3.33 s`), Evening **4/5 RL wins** (`-2.69 ± 2.48 s`, `maxWait -22.6 s`), Off-peak **1/5 RL wins** (`+1.84 ± 1.46 s`, `maxWait -13.6 s`). Solved starvation & teleports **completely via observation + fairness reward alone**. *(Correction / precision check: Exp C morning `max_waiting_time_s` `208.0 s` ties Max-Pressure `208.8 s`; Exp C only clearly wins `maxWait` in evening and off-peak.)*
- **Exp D vs MP (`90s` safety net):** Morning **4/5 RL wins** (`-0.91 ± 2.13 s`, `overrides -5.2` vs MP), Evening **5/5 RL wins** (`-2.95 ± 2.57 s`, `overrides -6.4` vs MP), Off-peak **0/5 RL wins** (`+3.00 ± 1.23 s`, `overrides +18.2` vs MP). Overrides dropped by **57–59%** vs Exp B (`66 / 62 / 44.6` vs `152.4 / 149.8 / 109.8`), though `45–66` episodes overrides are still frequent rather than rare.
- **Phase Behaviour ([results/phase7/junction_phases_all.csv](file:///d:/Traffic_Management/results/phase7/junction_phases_all.csv)):** `Exp C` balances `P1` (`37.8–42.9%`) and naturally raises peak `P4` share to `14.4–15.4%` (`19.1 s` peaks, `20.4 s` off-peak, keeping single-junction `maxWait` to `100–150 s`) without any hard rule.
- **Next:** Move to **Reward Step 3 (switching penalty)** or **Stage B (neighbour-aware observations)** now that starvation/teleports are solved cleanly by `Exp C` without hand-coded overrides.

## 2026-12-13 — Exp E: Switching Penalty Sweep (Reward Step 3, 3 Weights, No Hard Guard)

- **Change tested:** Exact **`Exp C` (`exp_c_fairness_obs`)** base policy (`diff_waiting_time_plus_fairness` + normalized per-lane max stopped wait in observation + **no hard guard**, `guard_max_red_wait = 0`) plus **one single change**: a per-switch penalty fired once each time an agent initiates a phase transition (`phase_state == "GREEN"`, `new_phase != green_phase`, `green_elapsed >= min_green`).
- **Penalty weights swept (`config/settings.toml`):** `exp_e_small` (`0.2`), `exp_e_medium` (`0.5`), `exp_e_large` (`1.5`). Each trained identically to `Exp C` (`360,000` steps, 10 workers, checkpoints every `50k`, training seeds `[11, 22, 33, 44, 55]`).
- **Infrastructure & lost-time accounting:** Added trace-level clearance lost-time tracking (`yellow_time_total_s`, `all_red_time_total_s`, `lost_time_total_s`, `lost_time_per_junction_s`) across `baselines/run_baselines.py` and `agents/eval_stage_a.py`, backfilled all `60 s` baselines and prior RL checkpoints on the test seeds, and added dual paired comparisons (`vs Max-Pressure 60s` and `vs Exp C`). Dropped `exp_d_fairness_obs_guard` from active reporting per decision.

### Validation Sweep Across Penalty Weights (15 held-out validation runs per checkpoint: 3 scenarios x 5 seeds)
All `8/8` checkpoints across all three Exp E weights achieved **`0` validation teleports** and **`0` safety violations** with `0` guard overrides (`guard_max_red_wait = 0`).

| Controller | Weight `w` | Best Ckpt | Qualifying Ckpts | Val Avg Wait (s) | Val Max Wait (s) | Switches / hr (J1+J2+J3) | Lost Time / hr Total (per Jct) | Val Teleports |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_c` (base) | `0.0` | `ckpt_300000` | `8 / 8` | `45.63` | `184.4` | `422.8` | `2536.8 s` (`845.6 s`) | **`0`** |
| **`exp_e_small`** | **`0.2`** | **`ckpt_300000`** | `8 / 8` | **`46.53`** | **`181.5`** | `416.8` | `2503.8 s` (`834.6 s`) | **`0`** |
| `exp_e_medium` | `0.5` | `ckpt_250000` | `8 / 8` | `47.33` | `189.9` | `393.8` | `2365.1 s` (`788.4 s`) | **`0`** |
| `exp_e_large` | `1.5` | `ckpt_100000` | `8 / 8` | `49.47` | `208.2` | `382.2` | `2293.5 s` (`764.5 s`) | **`0`** |

- **Fixed global selection rule:** Lowest validation average wait with `0` validation teleports across all `(weight, checkpoint)` pairs selected **`exp_e_small` (`w = 0.2`, `ckpt_300000`, val avg wait `46.525 s`)**.
- **Weight trade-off across scenarios (validation):** Increasing `w` from `0.0 -> 0.2 -> 0.5 -> 1.5` monotonically cut phase switches (`422.8 -> 416.8 -> 393.8 -> 382.2 / hr`) and clearance lost time (`2536.8 -> 2503.8 -> 2365.1 -> 2293.5 s / hr`, reaching down to `349–353` switches/hr in later `exp_e_large` checkpoints), while validation average wait climbed (`45.63 -> 46.53 -> 47.33 -> 49.47 s`), especially off-peak (`36.23 -> 37.27 -> 39.95 -> 41.93 s`).

### Test-Seed Evaluation (`exp_e_small` `ckpt_300000`, 3 scenarios x 5 unseen test seeds `[42, 101, 202, 303, 404]`)
All eligible controllers had `0` safety violations and `0` teleports (`Stage A PPO` remains disqualified with `13` morning + `12` evening teleports):

| Scenario | Controller | Avg Wait (s) | Max Wait (s) | Switches / hr | Lost Time (s/hr) | Avg Green (s) | Guard Overrides | Teleports (sum/5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Morning** | Fixed-Time 60s | `68.62 ± 3.70` | `299.4 ± 26.6` | `336.0` | `2016.0` | `25.95` | `0.0` | **`0`** |
| **Morning** | Coordinated FT 60s | `61.04 ± 3.38` | `305.0 ± 35.6` | `334.0` | `2010.0` | `26.12` | `0.0` | **`0`** |
| **Morning** | Max-Pressure 60s | `51.38 ± 4.08` | `208.8 ± 13.9` | `430.8` | `2584.8` | `19.05` | `71.2` | **`0`** |
| **Morning** | `Exp C` (base `w=0.0`) | **`50.99 ± 3.02`** | `208.0 ± 16.3` | `429.2` | `2577.2` | `19.14` | `0.0` | **`0`** |
| **Morning** | **`Exp E` (`w=0.2`)** | `55.23 ± 3.75` | **`199.4 ± 15.0`** | `424.0` | `2546.0` | `19.45` | `0.0` | **`0`** |
| **Evening** | Fixed-Time 60s | `68.64 ± 2.02` | `319.0 ± 68.4` | `336.0` | `2016.0` | `25.95` | `0.0` | **`0`** |
| **Evening** | Coordinated FT 60s | `61.96 ± 2.00` | `327.0 ± 55.0` | `334.0` | `2010.0` | `26.12` | `0.0` | **`0`** |
| **Evening** | Max-Pressure 60s | `53.82 ± 1.68` | `213.4 ± 12.1` | `431.2` | `2586.2` | `19.05` | `68.4` | **`0`** |
| **Evening** | `Exp C` (base `w=0.0`) | **`51.13 ± 0.97`** | **`190.8 ± 11.5`** | `429.6` | `2583.6` | `19.10` | `0.0` | **`0`** |
| **Evening** | **`Exp E` (`w=0.2`)** | `51.65 ± 1.28` | `191.2 ± 13.1` | `427.0` | `2565.0` | `19.27` | `0.0` | **`0`** |
| **Off-peak** | Fixed-Time 60s | `51.42 ± 1.42` | `175.2 ± 13.0` | `336.0` | `2016.0` | `25.95` | `0.0` | **`0`** |
| **Off-peak** | Coordinated FT 60s | `52.25 ± 1.96` | `200.6 ± 13.4` | `334.0` | `2010.0` | `26.12` | `0.0` | **`0`** |
| **Off-peak** | Max-Pressure 60s | **`34.55 ± 1.07`** | `183.8 ± 10.5` | `425.6` | `2556.6` | `19.34` | `26.4` | **`0`** |
| **Off-peak** | `Exp C` (base `w=0.0`) | `36.39 ± 1.86` | `170.2 ± 17.3` | `409.2` | `2453.2` | `20.41` | `0.0` | **`0`** |
| **Off-peak** | **`Exp E` (`w=0.2`)** | `37.32 ± 0.92` | **`156.6 ± 14.1`** | `396.0` | `2375.0` | `21.24` | `0.0` | **`0`** |

- **Paired view (`Exp E` vs Max-Pressure 60s, same 5 test seeds):**
  - Morning: `Exp E` wins `1/5` seeds (`+3.84 ± 2.82 s` / `+7.67%` wait diff), trims switches `-6.8/h` and lost time `-38.8 s/h`, reduces max wait `-9.4 s`.
  - Evening: `Exp E` wins `4/5` seeds (`-2.17 ± 2.15 s` / `-3.96%` wait diff), trims switches `-4.2/h` and lost time `-21.2 s/h`, cuts max wait `-22.2 s`.
  - Off-peak: `Exp E` wins `0/5` seeds (`+2.77 ± 0.91 s` / `+8.06%` wait diff), cuts switches `-29.6/h` and lost time `-181.6 s/h`, cuts max wait `-27.2 s`.
- **Paired view (`Exp E` vs `Exp C` base, same 5 test seeds):**
  - Morning: `0/5` wins (`+4.24 ± 2.42 s` / `+8.35%` wait diff, `-5.2` sw/h, `-31.2 s` lost time, `-8.6 s` max wait).
  - Evening: `2/5` wins (`+0.52 ± 1.15 s` / `+1.02%` wait diff, `-2.6` sw/h, `-18.6 s` lost time, `+0.4 s` max wait).
  - Off-peak: `1/5` wins (`+0.93 ± 0.95 s` / `+2.67%` wait diff, `-13.2` sw/h, `-78.2 s` lost time, `-13.6 s` max wait).
- **Per-junction behavior (`Exp E` `w=0.2`):** Average green length stayed cleanly above `15 s` and far below `60 s` — `P1` main straight/left averaged `19.96–20.45 s` (morning), `19.33–19.91 s` (evening), and `24.81–25.08 s` (off-peak), while `P2`/`P3`/`P4` stayed around `18.96–19.40 s`. Phase share stayed well-balanced (`P1 36–43%`, `P2 21–23%`, `P3 21–29%`, `P4 12–16%`).
- **Conclusion (Negative Result):** Switching penalty cleanly reduced phase changes and yellow+all-red lost time while preserving `0` teleports, **but made average waiting time worse than `Exp C` across the board** (morning `0/5` seeds vs `Exp C`, `+4.24 s`; evening `+0.52 s`; off-peak `+0.93 s`). At single-junction Stage A without neighbour coordination, `Exp C`'s `~19 s` peak greens are responsive demand-following switching rather than wasteful flicker.
- **Decision / Next:** **Keep `Exp C` as the base policy with `switch_penalty_weight = 0.0`**. Proceed to **Stage B (neighbour-aware observations)** on top of `Exp C` with no hard guard and no switching penalty.

## 2026-12-13 — Stage B: Neighbour-Aware Observations (52-dim Obs, Exact Exp C Reward)

- **Change tested (`Stage B` = exact `Exp C` + neighbour observation ONLY):**
  - Expanded observation from `35` floats (`Exp C`) to `52` floats per junction: `35` local `Exp C` features + `3`-dim junction position one-hot (`J1`/`J2`/`J3`, since the PPO policy is shared) + two `7`-dim main-road neighbour slots (`[West neighbour, East neighbour]`; all zeros when missing: West of `J1`, East of `J3`).
  - Each neighbour slot contains: neighbour's current phase (`4`-dim one-hot), normalized time in current green phase (`green_elapsed / max_green` while `GREEN`, `0.0` during yellow/all-red clearance), normalized moving vehicles on the link heading toward this junction, and normalized halting queue on this junction's outgoing link toward that neighbour.
  - **Same reward & rules as `Exp C`:** `diff_waiting_time_plus_fairness` (`90 s` threshold, weight `4.0`), `switch_penalty_weight = 0.0`, no hard guard (`guard_max_red_wait = 0`), yellow `4 s`, all-red `2 s`, min green `15 s`, max green `60 s`.
- **Training & strict validation (`360,000` steps, 10 workers, `2100.6 s`):**
  - All `8/8` checkpoints (`50k–360k`) achieved **`0` validation teleports**, **`0` safety violations**, and `0` guard overrides.
  - Strict `0`-teleport selection picked **`ckpt_300000`** (`300,000` steps): validation avg wait **`45.873 s`** (vs `Exp C`'s `45.626 s`), avg travel `156.939 s`, max wait `187.87 s`, `420.27` sw/h, lost time `2522.27 s/h` (`840.76 s`/junction), `0` teleports.

### Test-Seed Evaluation (`best_stage_b_ppo` `ckpt_300000`, 5 unseen test seeds `[42, 101, 202, 303, 404]`)
All eligible controllers had `0` safety violations and `0` teleports; `Stage A PPO` stays disqualified with `13` morning + `12` evening teleports. Also note for fair interpretation: **Max-Pressure already used downstream outgoing queue info from the start, whereas `Exp C` used only local incoming lanes.**

| Scenario | Controller | Avg Wait (s) | Max Wait (s) | Switches / hr | Lost Time Total (`per Jct`) | Avg Green (s) | Guard Overrides | Teleports (sum/5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Morning** | Fixed-Time 60s | `68.62 ± 3.70` | `299.4 ± 26.6` | `336.0` | `2016.0 s` (`672.0 s`) | `25.95` | `0.0` | **`0`** |
| **Morning** | Coordinated FT 60s | `61.04 ± 3.38` | `305.0 ± 35.6` | `334.0` | `2010.0 s` (`670.0 s`) | `26.12` | `0.0` | **`0`** |
| **Morning** | Max-Pressure 60s *(uses downstream)* | `51.38 ± 4.08` | `208.8 ± 13.9` | `430.8` | `2584.8 s` (`861.6 s`) | `19.05` | `71.2` | **`0`** |
| **Morning** | `Exp C` *(local obs only)* | **`50.99 ± 3.02`** | `208.0 ± 16.3` | `429.2` | `2577.2 s` (`859.1 s`) | `19.14` | `0.0` | **`0`** |
| **Morning** | **`Stage B` *(neighbour obs)* ** | `52.64 ± 3.33` | **`206.0 ± 27.0`** | `427.6` | `2567.6 s` (`855.9 s`) | `19.25` | `0.0` | **`0`** |
| **Evening** | Fixed-Time 60s | `68.64 ± 2.02` | `319.0 ± 68.4` | `336.0` | `2016.0 s` (`672.0 s`) | `25.95` | `0.0` | **`0`** |
| **Evening** | Coordinated FT 60s | `61.96 ± 2.00` | `327.0 ± 55.0` | `334.0` | `2010.0 s` (`670.0 s`) | `26.12` | `0.0` | **`0`** |
| **Evening** | Max-Pressure 60s *(uses downstream)* | `53.82 ± 1.68` | `213.4 ± 12.1` | `431.2` | `2586.2 s` (`862.1 s`) | `19.05` | `68.4` | **`0`** |
| **Evening** | `Exp C` *(local obs only)* | `51.13 ± 0.97` | **`190.8 ± 11.5`** | `429.6` | `2583.6 s` (`861.2 s`) | `19.10` | `0.0` | **`0`** |
| **Evening** | **`Stage B` *(neighbour obs)* ** | **`49.12 ± 1.53`** | `194.6 ± 21.3` | `427.6` | `2564.6 s` (`854.9 s`) | `19.24` | `0.0` | **`0`** |
| **Off-peak** | Fixed-Time 60s | `51.42 ± 1.42` | `175.2 ± 13.0` | `336.0` | `2016.0 s` (`672.0 s`) | `25.95` | `0.0` | **`0`** |
| **Off-peak** | Coordinated FT 60s | `52.25 ± 1.96` | `200.6 ± 13.4` | `334.0` | `2010.0 s` (`670.0 s`) | `26.12` | `0.0` | **`0`** |
| **Off-peak** | Max-Pressure 60s *(uses downstream)* | **`34.55 ± 1.07`** | `183.8 ± 10.5` | `425.6` | `2556.6 s` (`852.2 s`) | `19.34` | `26.4` | **`0`** |
| **Off-peak** | `Exp C` *(local obs only)* | `36.39 ± 1.86` | `170.2 ± 17.3` | `409.2` | `2453.2 s` (`817.7 s`) | `20.41` | `0.0` | **`0`** |
| **Off-peak** | **`Stage B` *(neighbour obs)* ** | `36.07 ± 1.35` | **`164.8 ± 25.7`** | `404.4` | `2428.4 s` (`809.5 s`) | `20.64` | `0.0` | **`0`** |

- **Paired view (`Stage B` vs `Exp C`, same 5 test seeds):**
  - Morning: **`1/5` RL wins** (`+1.65 ± 1.08 s` / `+3.23%`; `-2.0 s` max wait, `-1.6` sw/h, `-9.6 s/h` lost time). Only `seed 404` improved (`-0.09 s`).
  - Evening: **`5/5` RL wins** (**`-2.01 ± 1.85 s` / `-3.90%`**; `+3.8 s` max wait, `-2.0` sw/h, `-19.0 s/h` lost time; seed diffs `-0.59, -3.34, -4.53, -1.31, -0.28 s`).
  - Off-peak: **`3/5` RL wins** (`-0.32 ± 1.32 s` / `-0.78%`; `-5.4 s` max wait, `-4.8` sw/h, `-24.8 s/h` lost time).
- **Paired view (`Stage B` vs Max-Pressure 60s, same 5 test seeds):**
  - Morning: **`1/5` RL wins** (`+1.26 ± 2.80 s` / `+2.66%`; `-2.8 s` max wait, `-3.2` sw/h, `-17.2 s/h` lost time, `0.0` vs `71.2` overrides).
  - Evening: **`5/5` RL wins** (**`-4.70 ± 1.97 s` / `-8.68%`**; `-18.8 s` max wait, `-3.6` sw/h, `-21.6 s/h` lost time, `0.0` vs `68.4` overrides; beats MP on all 5 seeds!).
  - Off-peak: **`0/5` RL wins** (`+1.52 ± 1.04 s` / `+4.41%`; **`-19.0 s` max wait**, `-21.2` sw/h, `-128.2 s/h` lost time, `0.0` vs `26.4` overrides).
- **Per-junction behavior (`Stage B`):** Clean balance across all phases and junctions (`~19.1–19.8 s` green in peaks, `~20.5–22.4 s` off-peak on main/cross straight, `P4` share `12.1–15.9%`), `0` starved lanes, `0` safety violations, `0` teleports.
- **Takeaway & Next (`Stage C`):** Adding neighbour info while keeping `Exp C`'s local-only reward improved **evening (`5/5` wins vs both Exp C & MP)** and **off-peak (`3/5` wins vs Exp C)** with lower switching & lost time everywhere, while morning lagged `Exp C` slightly (`+1.65 s`) because local-only rewards do not yet penalize downstream spillover/flooding. Ready for **Stage C (shared / pressure-aware reward)** when approved.

## 2026-12-13 — Step 1 Audit: Stage B Morning vs Evening Asymmetry Investigation

- **Why checked:** `Stage B` won evening `5/5` (`49.12 s` avg wait) and lost morning `4/5` (`52.64 s`) even though morning and evening demand are 180-degree mirrors (`1250 <-> 400` veh/h).
- **1. Topology & neighbour-slot verification (`envs/safe_env.py`):** Confirmed exact bidirectional link mapping:
  - `J1`: West slot `None` (zeros); East slot = `J2` (`incoming = J2_to_J1_{0,1,2}`, `outgoing = J1_to_J2_{0,1,2}`).
  - `J2`: West slot = `J1` (`incoming = J1_to_J2_{0,1,2}`, `outgoing = J2_to_J1_{0,1,2}`); East slot = `J3` (`incoming = J3_to_J2_{0,1,2}`, `outgoing = J2_to_J3_{0,1,2}`).
  - `J3`: West slot = `J2` (`incoming = J2_to_J3_{0,1,2}`, `outgoing = J3_to_J2_{0,1,2}`); East slot `None` (zeros).
- **2. Mirror test (`tests/test_stage_a_pipeline.py::test_stage_b_east_vs_west_mirror_symmetry`):** Identical 8-car platoons driven `W->J1->J2->J3->E` vs `E->J3->J2->J1->W` produce bit-for-bit identical mirrored `phase[4]`, `time`, `incoming_moving`, and `outgoing_queue` values across all snapshots (`atol = 1e-5`). Zero environment bug exists.
- **3. Training mix (`results/stage_b/long_train_episodes.csv`):** Exact equal split across scenarios — `morning = 167`, `evening = 167`, `offpeak = 166` 20-minute episodes (`500` total).
- **4. Evidence explaining the asymmetry (no bug):**
  1. *Checkpoint-level variance across validation (`results/stage_b/validation_runs.csv`):* Across all `8` saved checkpoints (`50k–360k`), Stage B's overall validation average is virtually symmetric (`morning 53.00 s` vs `evening 52.67 s`, `429.23` vs `429.28` sw/h). At `200k` (`51.18 vs 52.24 s`) and `250k` (`51.15 vs 51.79 s`), **morning actually outperformed evening**. At `ckpt_300000` (selected by overall 3-scenario validation mean), evening dipped by `-2.06 s` (`49.73 s`) while morning ticked up `+0.82 s` (`51.97 s`).
  2. *Non-equivariant MLP feature parameterization + local-only reward:* When `morning_seed42.rou.xml` was rotated 180 degrees (`W<->E`, `J1<->J3`, `N<->S`) into an exact mirrored demand file and evaluated with `best_stage_b_ppo.zip`, `Exp C` stayed steady (`48.89 s` -> `49.51 s`), while `Stage B` dropped from `51.49 s` (`W` origin wait `61.2 s`) down to `49.92 s` (`E` origin wait `56.6 s`). Because our shared `MlpPolicy` receives directional inputs (`[pos_J1, pos_J2, pos_J3]`, `[West_slot, East_slot]`, and fixed `in_lanes` order `[S, East, N, West]`) without East/West weight-tying, late PPO updates slightly specialized the Eastbound vs Westbound weights differently.
- **Decision:** Environment and training mix are clean; no retrain needed for Stage B. Keep Stage B as-is and proceed to Stage C (`C1` queue-balance penalty and `C2` neighbour-reward sharing).

## 2026-12-13 — Step 2: Stage C (`C1` Queue-Balance Penalty & `C2` Shared Reward)

- **Design (one change each from Stage B):**
  - Keep everything from `Stage B` identical: `52`-dim observation (`obs_maxW=True`, `obs_nbr=True`, `[pos_J1, pos_J2, pos_J3]` tag), fairness penalty (`>90 s`, `w=4.0`), `0` hard guard (`guard_max_red_wait=0`), `0` switching penalty (`w=0.0`), `yellow=4 s`, `all-red=2 s`, `min_green=15 s`, `max_green=60 s`.
  - **`Stage C1` (`stage_c1_pressure`):** adds an unsigned internal-corridor **queue-balance penalty** `-pressure_weight * |q_in - q_out_internal| / 100.0` (`pressure_weight = 0.5`), not standard signed PressLight pressure (`q_in - q_out`). It uses each junction's halted incoming queue minus halted vehicles on its internal outgoing corridor links (`J1->J2`, `J2->J1/J3`, `J3->J2`; `0` toward external exits so junctions never hoard queues).
  - **`Stage C2` (`stage_c2_shared`):** keeps each agent's `Exp C` reward scalar `own_reward` and sets `reward_j = own_reward_j + 0.5 * mean(own_reward_nbrs)` across directly connected corridor neighbours (`J1<->J2`, `J2<->{J1,J3}`, `J3<->J2`).
- **Training & Validation (`360k` steps, `10` workers, equal scenario mix, strict `0`-teleport rule):**
  - **`Stage C1`:** All `8/8` validation checkpoints (`50k–360k`) achieved **`0` validation teleports** and **`0` safety violations**. Selected **`ckpt_350000`** (`best_stage_c1_ppo.zip`) with **`45.081 s`** validation avg wait (`156.016 s` travel, `192.467 s` max wait) — beating Stage B's `45.873 s`.
  - **`Stage C2`:** `ckpt_050000` had `16` teleports (disqualified); `7/7` checkpoints from `100k–360k` had **`0` validation teleports** and **`0` violations**. Selected **`ckpt_360000`** (`best_stage_c2_ppo.zip`) with **`46.667 s`** validation avg wait (`157.748 s` travel, `193.867 s` max wait).
- **Test Results (`5` unseen test seeds `[42, 101, 202, 303, 404]`, deterministic policy, `0` teleports, `0` safety violations, `0` overrides):**
  - **Morning Peak:** Fixed-Time `68.62 s` | Coord FT `61.04 s` | Max-Pressure `51.38 ± 4.08 s` (maxW `208.8 s`, `71.2` ov/h) | Exp C `50.99 ± 3.02 s` (maxW `208.0 s`) | Stage B `52.64 ± 3.33 s` (maxW `206.0 s`) | **`Stage C1` `49.88 ± 1.71 s`** (maxW `202.4 s`, travel `163.55 s`, sw `430.2`, lost `2579.2 s`) | **`Stage C2` `48.71 ± 3.84 s`** (maxW `190.4 s`, travel `162.09 s`, sw `428.2`, lost `2563.2 s`).
  - **Evening Peak:** Fixed-Time `68.64 s` | Coord FT `61.96 s` | Max-Pressure `53.82 ± 1.68 s` (maxW `213.4 s`, `68.4` ov/h) | Exp C `51.13 ± 0.97 s` (maxW `190.8 s`) | **`Stage B` `49.12 ± 1.53 s`** (maxW `194.6 s`) | **`Stage C1` `50.76 ± 1.98 s`** (maxW `194.2 s`, travel `164.95 s`, sw `428.6`, lost `2574.6 s`) | **`Stage C2` `53.32 ± 1.81 s`** (maxW `205.4 s`, travel `167.94 s`, sw `428.0`, lost `2566.0 s`).
  - **Off-Peak:** Fixed-Time `51.42 s` | Coord FT `52.25 s` | **`Max-Pressure` `34.55 ± 1.07 s`** (maxW `183.8 s`, `26.4` ov/h) | Exp C `36.39 ± 1.86 s` (maxW `170.2 s`) | Stage B `36.07 ± 1.35 s` (maxW `164.8 s`) | **`Stage C1` `35.54 ± 1.66 s`** (maxW `179.2 s`, travel `139.41 s`, sw `415.2`, lost `2487.2 s`) | **`Stage C2` `36.25 ± 2.48 s`** (maxW **`157.8 s`**, travel `139.95 s`, sw `408.6`, lost `2454.6 s`).
- **Paired Seed-by-Seed Comparisons (`stage_c1` & `stage_c2`, out of `5` seeds per scenario):**
  - **`Stage C1` vs `Stage B`:** Morning **`5/5`** (`-2.76 s`), Evening `0/5` (`+1.64 s`), Off-peak **`3/5`** (`-0.53 s`) -> **`8/15` overall** (mean across scenarios `45.39 s` vs `45.94 s`).
  - **`Stage C1` vs `Exp C`:** Morning **`4/5`** (`-1.11 s`), Evening **`3/5`** (`-0.37 s`), Off-peak **`5/5`** (`-0.85 s`) -> **`12/15` overall** (beats Exp C in all 3 scenarios).
  - **`Stage C1` vs `Max-Pressure`:** Morning **`3/5`** (`-1.50 s`), Evening **`5/5`** (`-3.06 s`), Off-peak `1/5` (`+0.99 s`) -> **`9/15` overall**, using **`0` guard overrides** vs MP's `55.3` avg ov/h.
  - **`Stage C2` vs `Stage B`:** Morning **`5/5`** (`-3.93 s`), Evening `0/5` (`+4.21 s`), Off-peak `2/5` (`+0.18 s`) -> `7/15` overall.
  - **`Stage C2` vs `Exp C`:** Morning **`5/5`** (`-2.28 s`), Evening `0/5` (`+2.20 s`), Off-peak **`3/5`** (`-0.14 s`) -> `8/15` overall.
  - **`Stage C2` vs `Max-Pressure`:** Morning **`5/5`** (`-2.68 s`), Evening **`3/5`** (`-0.50 s`), Off-peak `1/5` (`+1.70 s`) -> `9/15` overall.
- **Why `Stage C1` looked best on single-seed runs (`45.39 s` 3-scenario mean vs Stage B `45.94 s`, C2 `46.09 s`, Exp C `46.17 s`, MP `46.59 s`, FT `62.89 s`):**
  1. Adding a direct local internal-corridor **queue-balance penalty** (`Stage C1`) cured `Stage B`'s morning-vs-evening imbalance (`49.88 s` vs `50.76 s`, only `0.88 s` gap, mirror-symmetric `P1` shares `42.9%->38.0%->35.3%` in morning and `42.2%->38.9%->37.4%` in evening) and beat `Exp C` across **all 3 scenarios** (`12/15` seeds) while closing the off-peak gap to Max-Pressure under `1 s` (`+0.99 s`).
  2. Mixing neighbours' delayed wait/fairness rewards directly (`Stage C2`) gave even stronger morning throughput (`48.71 s`, `5/5` wins vs everyone, and `157.8 s` off-peak max-wait) but made evening noisier (`53.32 s`, `0/5` vs Stage B/Exp C), likely because non-weight-shared directional MLP weights amplified one peak direction when paired with a noisier shared TD target.
- **Artifacts:** `results/stage_c1_pressure/`, `results/stage_c2_shared/`, and `results/stage_c_comparison/` (`comparison_all_60s.csv`, `comparison_all_60s.png`, `lost_time_and_switches.png`, paired CSVs vs `stage_b_ppo`, `exp_c_fairness_obs`, and `max_pressure`).

## 2026-12-14 — Multi-Seed Robustness Check (3 Training Seeds: `1000`, `2000`, `3000`)

- **Setup:** Added `[robustness]` to `config/settings.toml`, `--train-seed` support in `envs/rl_vec_env.py`, `agents/train_stage_a.py`, `agents/eval_stage_a.py`, and aggregation script `agents/robustness_eval.py`. Training seeds `1000`, `2000`, and `3000` use disjoint PPO init seeds and disjoint worker episode traffic seeds (`base + wid*10000 + ep_idx`), never touching val `[501..905]` or test `[42..404]`. Also updated `Stage C1` wording cleanly to **queue-balance penalty** (`|q_in - q_out_internal|`, not standard PressLight pressure `q_in - q_out`).

### Method 1: `Exp C` (`3` runs complete — `0` teleports, `0` violations, `0` guard overrides)

- **Validation checkpoints (`0` val teleports rule):**
  - `s1000` (`results/exp_c_fairness_obs`): `ckpt_300000` (`val_wait = 45.626 s`)
  - `s2000` (`results/robustness/exp_c/seed_2000`): `ckpt_150000` (`val_wait = 45.527 s`)
  - `s3000` (`results/robustness/exp_c/seed_3000`): `ckpt_360000` (`val_wait = 46.213 s`)
- **Test performance across the `3` training runs (`mean ± std`, `5` test seeds each):**
  - **Morning:** `51.54 ± 0.99 s` (range `50.95–52.69 s`) | vs Max-Pressure (`51.38 s`): `+0.16 ± 0.99 s` (`2/3` runs beat MP on mean; `6/15` seed pairs: `s1000:3/5, s2000:2/5, s3000:1/5`)
  - **Evening:** `51.65 ± 1.32 s` (range `50.67–53.15 s`) | vs Max-Pressure (`53.82 s`): **`-2.17 ± 1.32 s`** (`3/3` runs beat MP; `11/15` seed pairs: `s1000:4/5, s2000:3/5, s3000:4/5`)
  - **Off-Peak:** `36.79 ± 0.71 s` (range `36.38–37.62 s`) | vs Max-Pressure (`34.55 s`): `+2.24 ± 0.71 s` (`0/3` runs beat MP; `1/15` seed pairs: `s1000:1/5, s2000:0/5, s3000:0/5`)

### Method 2: `Stage B` (`3` runs complete — `0` teleports, `0` violations, `0` guard overrides)

- **Validation checkpoints (`0` val teleports rule):**
  - `s1000` (`results/stage_b`): `ckpt_300000` (`val_wait = 45.873 s`)
  - `s2000` (`results/robustness/stage_b/seed_2000`): `ckpt_350000` (`val_wait = 45.657 s`)
  - `s3000` (`results/robustness/stage_b/seed_3000`): `ckpt_350000` (`val_wait = 45.463 s`)
- **Test performance across the `3` training runs (`mean ± std`, `5` test seeds each):**
  - **Morning:** `51.85 ± 1.00 s` (range `50.73–52.64 s`) | vs Max-Pressure (`51.38 s`): `+0.46 ± 1.00 s` (`1/3` runs beat MP; `5/15` seed pairs: `s1000:1/5, s2000:3/5, s3000:1/5`)
  - **Evening:** `50.86 ± 1.53 s` (range `49.12–51.96 s`) | vs Max-Pressure (`53.82 s`): **`-2.96 ± 1.53 s`** (`3/3` runs beat MP; `13/15` seed pairs: `s1000:5/5, s2000:4/5, s3000:4/5`)
  - **Off-Peak:** `35.72 ± 0.65 s` (range `34.97–36.11 s`) | vs Max-Pressure (`34.55 s`): `+1.17 ± 0.65 s` (`0/3` runs beat MP; `3/15` seed pairs: `s1000:0/5, s2000:1/5, s3000:2/5`)
- **Preliminary check (`Stage B` vs `Exp C` across `3` seeds):** Peak differences (`-0.30 s` morning, `+0.79 s` evening) sit well inside `~1.0–1.5 s` run-to-run noise; only Off-Peak (`35.72` vs `36.79 s`, non-overlapping `[34.97–36.11]` vs `[36.38–37.62]`) shows a consistent advantage beyond run-to-run spread.

### Method 3: `Stage C1` (`queue-balance penalty`, `3` runs complete — `0` teleports, `0` violations, `0` guard overrides)

- **Validation checkpoints (`0` val teleports rule):**
  - `s1000` (`results/stage_c1_pressure`): `ckpt_350000` (`val_wait = 45.081 s`)
  - `s2000` (`results/robustness/stage_c1/seed_2000`): `ckpt_300000` (`val_wait = 45.045 s`)
  - `s3000` (`results/robustness/stage_c1/seed_3000`): `ckpt_300000` (`val_wait = 45.554 s`)
- **Test performance across the `3` training runs (`mean ± std`, `5` test seeds each):**
  - **Morning:** **`49.66 ± 0.39 s`** (range `49.21–49.88 s`) | vs Max-Pressure (`51.38 s`): **`-1.73 ± 0.39 s`** (`3/3` runs beat MP; `11/15` seed pairs: `s1000:3/5, s2000:4/5, s3000:4/5`)
  - **Evening:** **`51.25 ± 0.53 s`** (range `50.76–51.82 s`) | vs Max-Pressure (`53.82 s`): **`-2.57 ± 0.53 s`** (`3/3` runs beat MP; `13/15` seed pairs: `s1000:5/5, s2000:4/5, s3000:4/5`)
  - **Off-Peak:** **`35.64 ± 0.16 s`** (range `35.54–35.82 s`) | vs Max-Pressure (`34.55 s`): `+1.09 ± 0.16 s` (`0/3` runs beat MP; `1/15` seed pairs: `s1000:1/5, s2000:0/5, s3000:0/5`)
- **Finding so far (`Stage C1` vs `Exp C` & `Stage B`):** Not only does `Stage C1`'s queue-balance penalty cut run-to-run std sharply (`0.16–0.53 s` vs `0.65–1.53 s`), its Morning (`[49.21–49.88 s]`) and Overall 3-scenario (`45.52 ± 0.21 s [45.39–45.75 s]`) gains exceed run-to-run spread cleanly against both `Exp C` (`46.66 s`, `2.81x` spread) and `Stage B` (`46.14 s`, `2.99x` spread), winning `3/3` runs on both! Evening stays within noise (`0.39–0.40 s`) across all three methods.

### Method 4: `Stage C2` (`shared reward`, `3` runs complete — `0` teleports, `0` violations, `0` guard overrides)

- **Validation checkpoints (`0` val teleports rule):**
  - `s1000` (`results/stage_c2_shared`): `ckpt_360000` (`val_wait = 46.667 s`)
  - `s2000` (`results/robustness/stage_c2/seed_2000`): `ckpt_350000` (`val_wait = 45.605 s`)
  - `s3000` (`results/robustness/stage_c2/seed_3000`): `ckpt_250000` (`val_wait = 46.285 s`)
- **Test performance across the `3` training runs (`mean ± std`, `5` test seeds each):**
  - **Morning:** `50.67 ± 1.74 s` (range `48.71–52.04 s`) | vs Max-Pressure (`51.38 s`): `-0.72 ± 1.74 s` (`2/3` runs beat MP; `8/15` seed pairs: `s1000:5/5, s2000:1/5, s3000:2/5`)
  - **Evening:** `52.42 ± 0.95 s` (range `51.43–53.32 s`) | vs Max-Pressure (`53.82 s`): **`-1.40 ± 0.95 s`** (`3/3` runs beat MP; `11/15` seed pairs: `s1000:3/5, s2000:4/5, s3000:4/5`)
  - **Off-Peak:** `35.92 ± 0.78 s` (range `35.03–36.49 s`) | vs Max-Pressure (`34.55 s`): `+1.37 ± 0.78 s` (`0/3` runs beat MP; `3/15` seed pairs: `s1000:1/5, s2000:0/5, s3000:2/5`)

### Cross-Method Robustness Verdict (`3` Training Seeds × `5` Test Seeds)

- **What differences are WITHIN run-to-run noise (do NOT hold across seeds):**
  1. **Morning & Evening comparisons among `Exp C`, `Stage B`, and `Stage C2`:** Every pairwise difference sits at `0.31x–1.22x` pooled run std with overlapping ranges (`Morning`: `51.54 vs 51.85 vs 50.67 s`; `Evening`: `51.65 vs 50.86 vs 52.42 s`). Adding neighbour observations alone (`Stage B`) or neighbour reward mixing (`Stage C2`) did NOT reliably beat `Exp C` in peak traffic. Notice how `Stage B` (`s1000: 49.12 s` evening) and `Stage C2` (`s1000: 48.71 s` morning) both flipped/collapsed on seeds `2000` & `3000`.
  2. **Evening Peak across ALL FOUR RL methods (`Exp C`, `Stage B`, `Stage C1`, `Stage C2`):** All six pairwise gaps in Evening (`0.39–1.56 s`) overlap and fail the spread check (`WITHIN RUN-TO-RUN NOISE`).
  3. **RL vs `Max-Pressure` in Morning for `Exp C`, `Stage B`, and `Stage C2`:** Mean margins (`+0.16 s`, `+0.46 s`, `-0.72 s`) are all smaller than their run-to-run spreads (`±0.99 s`, `±1.00 s`, `±1.74 s`).
- **What differences HOLD ACROSS RUNS (bigger than run-to-run spread):**
  1. **All 4 RL methods vs `Fixed-Time 60s` & `Coordinated FT 60s`:** Clear `9–19 s` improvement in every scenario on every training seed.
  2. **All 4 RL methods vs `Max-Pressure 60s` in Evening Peak:** Every method beat MP on **`3/3` training runs** (`Exp C` `-2.17 s`, `Stage B` `-2.96 s`, `Stage C1` `-2.57 s`, `Stage C2` `-1.40 s`), with `0` overrides vs MP's `68.4/h`.
  3. **`Max-Pressure 60s` vs RL in Off-Peak:** MP (`34.55 s`) beats every RL method (`35.64–36.79 s`, `0/3` RL runs beat MP), though `Stage B` (`35.72 s`) and `Stage C1` (`35.64 s`) both clearly beat `Exp C` (`36.79 s`, `1.58x` and `2.23x` spread, non-overlapping, `3/3` runs).
  4. **`Stage C1` (`queue-balance penalty`) is the ONLY RL method clearly better overall AND clearly ahead of `Max-Pressure` in Morning across all seeds:**
     - Overall 3-scenario wait: **`45.52 ± 0.21 s [45.39–45.75 s]`** — non-overlapping and **`3/3` runs ahead** of `Exp C` (`46.66 ± 0.54 s`, `2.81x` spread), `Stage B` (`46.14 ± 0.21 s`, `2.99x` spread), and `Stage C2` (`46.34 ± 0.29 s`, `3.29x` spread), as well as `Max-Pressure` (`46.59 s`).
     - Morning Peak: **`49.66 ± 0.39 s [49.21–49.88 s]`** — beats `Exp C` (`2.50x` spread, `3/3`), `Stage B` (`2.89x` spread, `3/3`), and **`Max-Pressure` (`-1.73 ± 0.39 s`, `3/3` runs, `11/15` seed pairs)**. (`Stage C1` vs `Stage C2` individually in Morning is `within noise` at `0.80x` spread because `C2`'s `s1000` dipped to `48.71 s` while `C2` hit `52.04 s` on `s2000`, giving `C1` `4.5x` tighter spread!)
     - Zero teleports (`0` across all `12` RL runs' chosen checkpoints and test sets), `0` safety violations, `0` guard overrides.
- **Artifacts:** `results/robustness/` (`per_run_validation.csv`, `per_run_test_summary.csv`, `robustness_summary.csv`, `paired_vs_max_pressure_robustness.csv`, `method_vs_method_robustness.csv`, `robustness_wait_and_spread.png`).

---

## 2026-12-14 — Phase Design Change: Dual-Ring Left-Hand Control + Validation Baselines (`8 s` Min Green)

### Why the 4 Fixed Phases Were Replaced

* **Old design limits:** In the old 4 fixed symmetrical phases (`P1–P4`), opposing approaches (`EB` + `WB` or `NB` + `SB`) always turned green and ended together, and `min_green = 15 s` (`~19 s` under `5 s` RL steps) held empty right-turn or minor approaches open far longer than needed while asymmetric peak traffic (`1250 vs 400 veh/h`) queued.
* **New Dual-Ring Design:** Replaced the fixed 4-phase plan with **two independent left-hand rings behind a Main/Cross barrier** across the **8 approved safe combinations** (`4` Main pairs: `EB_SL+WB_SL`, `EB_R+WB_R`, `EB_SL+EB_R`, `WB_SL+WB_R`; `4` Cross pairs: `NB_SL+SB_SL`, `NB_R+SB_R`, `NB_SL+NB_R`, `SB_SL+SB_R`), plus single-movement continuations/skips:
  * **Main vs Cross barrier:** Main and Cross roads are never green (or yellow together).
  * **Right-vs-oncoming-straight protection:** Right turns never overlap oncoming straight traffic.
  * **Independent side termination:** One side of a pair (e.g. `WB_SL`) can end (`4 s` yellow -> `2 s` intergreen clearance) while the compatible partner (`EB_SL`) stays continuously green and `EB_R` joins immediately after `WB_SL` clears.
  * **Updated hard timing rules (from `config/settings.toml`):** `min_green = 8 s` per movement, `yellow_time = 4 s`, `all_red_time = 2 s`, `max_green = 60 s` continuous per movement, and **`skip_empty_movements = true`** (movements with `0` waiting/calling cars stay red).
* **Safety verification:** Updated [tests/test_safety_and_phases.py](file:///d:/Traffic_Management/tests/test_safety_and_phases.py) to test all `2^8 = 256` movement bitmasks (`17` valid states: all-red + `8` singletons + `8` pairs; `239` rejected), negative timing/overlap checks, `EB_SL` continuous hold across `WB_SL -> EB_R` transitions, and empty-movement skipping, plus [tests/test_actuated_dual_ring.py](file:///d:/Traffic_Management/tests/test_actuated_dual_ring.py) (`29/29` unit tests passing).

### Dual-Ring Baseline Results on Validation Seeds ONLY (`[501, 602, 703, 804, 905]`)

Evaluated `baselines/actuated_dual_ring.py` (`1 s` loop detection, `+2.5 s` green extension per arriving car inside `45 m`, `3.5 s` gap-out, `skip_empty_movements=true`, `min_green=8 s`, `max_green=60 s`) and updated `baselines/max_pressure.py` (`8` dual-ring pairs every `5 s`, per-movement `90 s` guard, `skip_empty_movements=true`):

| Scenario | Controller | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Avg Queue (veh) | Throughput (/h) | Mean Cycle (s) | Avg Mov Green (s) | Split Green (%) | Guard Overrides | Safety Viol. | Teleports |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Morning | `actuated_dual_ring` | `145.87 ± 2.24` | `34.11 ± 1.63` | `177.4 ± 10.9` | `26.00 ± 1.33` | `2726.2 ± 29.7` | `76.82 ± 1.42` | `12.83 ± 0.13` | `50.5%` | `0.0` | `0` | **`0`** |
| Morning | `max_pressure` | `144.47 ± 2.12` | **`29.37 ± 1.30`** | **`160.4 ± 17.5`** | `22.38 ± 1.16` | `2723.6 ± 38.6` | `43.42 ± 0.87` | `8.11 ± 0.01` | `27.3%` | `2.2` | `0` | **`0`** |
| Evening | `actuated_dual_ring` | `146.75 ± 2.70` | `35.11 ± 2.44` | `195.6 ± 18.6` | `26.61 ± 2.02` | `2733.4 ± 22.1` | `77.82 ± 1.58` | `12.97 ± 0.29` | `50.8%` | `0.0` | `0` | **`0`** |
| Evening | `max_pressure` | `146.86 ± 2.46` | **`30.83 ± 1.17`** | **`156.8 ± 11.9`** | `23.44 ± 1.11` | `2726.8 ± 29.6` | `43.13 ± 0.69` | `8.12 ± 0.01` | `28.1%` | `2.8` | `0` | **`0`** |
| Off-Peak | `actuated_dual_ring` | `118.72 ± 1.10` | `16.13 ± 1.07` | **`102.6 ± 14.4`** | `5.20 ± 0.42` | `1151.2 ± 33.1` | `53.19 ± 0.82` | `8.84 ± 0.03` | `63.9%` | `0.0` | `0` | **`0`** |
| Off-Peak | `max_pressure` | `117.05 ± 0.64` | **`13.99 ± 0.21`** | `109.6 ± 5.1` | `4.51 ± 0.16` | `1149.8 ± 31.9` | `44.05 ± 1.18` | `8.06 ± 0.01` | `57.3%` | `0.0` | `0` | **`0`** |

* **Paired Seed Comparison (`Actuated Dual-Ring` vs `Max-Pressure`, 5 validation seeds each):**
  * **Morning (`5/5` Max-Pressure):** `Max-Pressure` leads every seed by **`4.75 ± 1.89 s`** (`range +1.75 to +6.39 s`).
  * **Evening (`5/5` Max-Pressure):** `Max-Pressure` leads every seed by **`4.28 ± 2.35 s`** (`range +1.29 to +7.28 s`).
  * **Off-Peak (`5/5` Max-Pressure):** `Max-Pressure` leads every seed by **`2.14 ± 0.93 s`** (`range +1.02 to +3.44 s`).
* **What drove the huge jump over the old 4-phase setup (which ran `~50–54 s` wait in peak and `~34–36 s` in off-peak on test seeds):**
  1. **Asymmetric green allocation worked immediately:** Under `actuated_dual_ring`, heavy peak `EB_SL` (Morning `J1`: `39.8 s`, `38.0%` green time; `26.4 cars/green`) and `WB_SL` (Evening `J3`: `40.2 s`, `37.9%` green time; `27.0 cars/green`) stayed green while the lighter opposing direction ended around `12–13 s` and right turns ran `8.2–14.5 s` — running split (one-side) states `50.5–63.9%` of active green seconds.
  2. **Skipping empty movements eliminated wasted greens & starvation:** With `8 s` `min_green` + empty skipping (`~4,740–14,100` movement skips per hour in actuated), `Max-Pressure`'s anti-starvation `90 s` guard dropped from `~50–68` overrides/h down to `0.0–2.8` overrides/h, with `0` teleports and `0` safety violations everywhere.
  3. **Why Dual-Ring Max-Pressure beat Actuated Dual-Ring on average wait:** Actuated extended platoons up to `~40 s` (`~77 s` cycle), saving `20%` lost clearance time (`~4,000 s vs ~4,800 s`) and matching peak throughput (`~2,726–2,733/h`) & Evening travel time (`146.75 vs 146.86 s`), whereas Max-Pressure cycled faster (`~43–44 s` cycle, `8.1 s` greens) and used downstream queue pressure (`q_in - q_out`), cutting red queues for minor movements.
* **Artifacts:** `results/dual_ring_baselines_val/` (`val_runs.csv`, `val_summary.csv`, `val_paired_runs.csv`, `val_paired_summary.csv`, `val_movements.csv`, `val_movement_summary.csv`, `dual_ring_baselines_val.png`).

---

## 2026-12-14 — Hard 80% Downstream Spillback Prevention Across All Controllers

### What Changed & Why

* **Hard Rule (`AGENTS.md` Section 5 Rule #7, `config/settings.toml`):** Added `spillback_enabled = true` and `spillback_threshold = 0.80` under `[signal_timings]` in [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml). No controller (`Fixed-Time`, `Coordinated FT`, `Max-Pressure`, `Actuated Dual-Ring`, or future RL agents) can turn a movement green—or keep it green past `min_green = 8 s`—when its downstream road space occupancy exceeds `80%`.
* **Two SUMO Measurement Pitfalls Solved in `envs/safe_env.py`:**
  1. **`length + minGap` occupancy instead of SUMO `getLastStepOccupancy()`:** SUMO's built-in `getLastStepOccupancy()` counts vehicle body length only (`4.5 m`) and excludes `minGap` (`2.5 m`), so a 100% bumper-to-bumper jam plateaus around `0.64` and never crosses `0.80`. `DualRingMovementKernel._lanes_fullness` computes `sum(length + minGap) / sum(lane_length)` so `1.00 = 100%` bumper-to-bumper jam and `0.80 = 80%`.
  2. **Primary downstream lane targeting (`load_network_spillback_lanes`):** Straight+left movements monitor their straight downstream lanes (`dir == "s"`) rather than averaging an empty right-turn pocket (`_2`) or blocking a cross road because `15%` left turns share a jammed corridor; dedicated right turns monitor both their direct receiving lane and full target edge.
* **Unified Kernel + Controller Updates:** Enforced inside `DualRingMovementKernel.apply_target` (`envs/safe_env.py`, always respecting `min_green = 8 s` and `4 s yellow -> 2 s clearing`) with controller awareness in [actuated_dual_ring.py](file:///d:/Traffic_Management/baselines/actuated_dual_ring.py) and [max_pressure.py](file:///d:/Traffic_Management/baselines/max_pressure.py) so blocked movements do not trap barriers or anti-starvation guards. Refactored [fixed_time.py](file:///d:/Traffic_Management/baselines/fixed_time.py), [coordinated_fixed_time.py](file:///d:/Traffic_Management/baselines/coordinated_fixed_time.py), and [watch_checkpoint.py](file:///d:/Traffic_Management/agents/watch_checkpoint.py) onto `SafeSumoEnvironment` via `StaticScheduleController` so static baselines follow the same hard rule.
* **Tests ([tests/test_spillback_prevention.py](file:///d:/Traffic_Management/tests/test_spillback_prevention.py)):** Verifies `78.88% <= 80%` stays green with `0` triggers, `81.80% > 80%` preserves `min_green = 8 s` before forcing red until drain `<= 80%`, cross-road `N1->S1` stays unblocked when `J1_to_J2` jams, and all 4 baseline runners obey spillback while disabling it leaks green.

### Normal Validation Demand (`60` Runs: 4 Controllers × 3 Scenarios × 5 Val Seeds `501..905`)

* Across all `60` validation runs with `spillback_enabled = true`, peak downstream lane fullness remained cleanly below `80%` (`13.7–29.1%` for `actuated_dual_ring`, `12.7–20.2%` for `max_pressure`, `14.7–43.5%` for `fixed_time`/`coordinated_fixed_time`), so the hard spillback gate triggered **`0` times** and caused **`0` safety violations** and **`0` teleports** (`0` regression on normal flow).
* Updated comparison across all 4 controllers (`fixed_time` & `coordinated_fixed_time` running the `8 s` min-green / `60 s` max-green static schedule `[60, 8, 8, 8]`) is saved in `results/dual_ring_baselines_val/` (`val_summary.csv`, `dual_ring_baselines_val.png`): `max_pressure` (`29.4 s / 30.8 s / 14.0 s`) and `actuated_dual_ring` (`34.1 s / 35.1 s / 16.1 s`) cut peak average waits by **83–85%** vs `fixed_time` (`204.4 s / 204.1 s / 47.6 s`) and `coordinated_fixed_time` (`199.7 s / 200.4 s / 49.3 s`).

### Downstream Bottleneck Stress Test (`40` Runs: Morning Val Seeds `501..905`, `J3_to_E = 0.45 m/s` during `t = 300..2400 s`)

Because normal validation demand never exceeds `44%` downstream fullness, `[spillback_stress]` in `config/settings.toml` throttles exit link `J3_to_E` to `0.45 m/s` (`~1.6 km/h`) for `35 min` (`t = 300..2400 s`) and clears it for recovery (`t = 2400..3900 s`), comparing **Spillback OFF** vs **Spillback ON (`0.80`)** on identical seeds (`5` val seeds × `4` controllers × `2` modes):

| Controller | Mode | Peak Down. Fullness (%) | Triggers (`Cut / Den`) | Blocked (s) | Avg Queue (veh) | Avg Wait (s) | Max Wait (s) | Throughput (/h) | Teleports (`mean ± std`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `actuated_dual_ring` | OFF | `99.91 ± 0.33%` | `0.0` | `0.0` | `96.99` | `128.01` | `898.8` | `2724.2` | `1.00 ± 1.22` (`5` total) |
| `actuated_dual_ring` | **ON (`80%`)** | **`84.72 ± 0.73%`** | **`32.8 ± 8.5`** (`14.0 / 264.4`) | `278.4` | **`95.53`** | **`126.02`** | **`844.2`** | **`2725.0`** | **`0.00 ± 0.00` (`0` total)** |
| `coordinated_fixed_time` | OFF | `97.58 ± 0.65%` | `0.0` | `0.0` | `226.04` | `275.10` | `2230.0` | `2347.4` | `5.20 ± 1.30` |
| `coordinated_fixed_time` | **ON (`80%`)** | **`83.99 ± 0.52%`** | **`16.4 ± 3.8`** (`13.0 / 275.8`) | `288.8` | `227.92` | `277.59` | **`2173.8`** | **`2353.2`** | **`4.20 ± 1.64`** |
| `fixed_time` | OFF | `96.41 ± 1.71%` | `0.0` | `0.0` | `228.23` | `280.36` | `2312.6` | `2365.0` | `4.40 ± 1.52` |
| `fixed_time` | **ON (`80%`)** | **`85.60 ± 1.09%`** | **`18.4 ± 4.3`** (`10.6 / 327.2`) | `337.8` | `237.92` | `296.10` | `2303.4` | `2356.4` | `8.00 ± 9.03` |
| `max_pressure` | OFF | `94.51 ± 2.95%` | `0.0` | `0.0` | `141.00` | `190.89` | `1612.4` | `2681.6` | `10.80 ± 8.50` |
| `max_pressure` | **ON (`80%`)** | **`83.84 ± 0.95%`** | **`75.0 ± 34.5`** (`5.4 / 102.0`) | `106.0` | `143.05` | `193.86` | **`1579.8`** | `2675.2` | `11.20 ± 9.23` |

*Note: Peak fullness stops just above `80%` (`~83.8–85.6%`) because vehicles already discharging inside the `min_green = 8 s` floor or clearing during `4 s` yellow enter the link before red seals it.*
* **Effects observed on jams & teleports:**
  1. **Downstream saturation prevented on every controller:** All `4` controllers dropped from `94.5–99.9%` gridlocked downstream links down to `83.8–85.6%` across all `5` seeds with `0` safety violations.
  2. **`Actuated Dual-Ring` eliminated all teleports (`1.00 -> 0.00`, `5 -> 0` total):** Because `Actuated Dual-Ring` skips blocked corridor movements and immediately serves unblocked cross/opposing movements, hard `80%` gating prevented box lock and cut worst-vehicle `max_wait` by `-54.6 s` (`898.8 -> 844.2 s`) while holding `0` teleports across all `5/5` seeds (`3 -> 0` on seed `703`, `1 -> 0` on `804`, `1 -> 0` on `905`).
  3. **Honest limitations on `Fixed-Time` and `Max-Pressure`:** Blocking green into `J3_to_E` cannot increase exit capacity past the `0.45 m/s` physical bottleneck — it moves the queue onto upstream links (`J2_to_J3`, `J1_to_J2`). `Coordinated FT` improved teleports (`5.2 -> 4.2`, winning `3/5` seeds), whereas blind `Fixed-Time` held upstream queues static longer in seed `804` (`6 -> 24` teleports), and `Max-Pressure` still stalled approaches (`10.8 -> 11.2` teleports) due to high switching lost time (`~4,666 s`) and `90 s` guard overrides (`37.6/h`).
* **Artifacts:** `results/spillback_validation/` (`stress_runs.csv`, `stress_summary.csv`, `stress_paired_effect.csv`, `spillback_comparison.png`).

---

## 2026-12-14 — Webster Dual-Ring Fixed-Time Rebuild, Start-Up Delay Sensitivity & Countdown Timers

### 1. Re-Calibrated Webster Dual-Ring Static Baselines (Pre-Calibration `startupDelay = 0.0 s, accel = 2.6`)

* **Why the old `[60, 8, 8, 8]` static schedule failed (`~200–204 s` peak wait):** Giving only `8 s` green per cycle to right turns and cross straight+left movements yielded ~3–4 vehicles per long cycle while 5–6+ vehicles arrived per cycle, leaving `EB_R` / `WB_R` / `NB_SL` / `SB_SL` oversaturated (`v/c > 1.0`).
* **Scenario-specific Webster dual-ring fix ([baselines/fixed_time.py](file:///d:/Traffic_Management/baselines/fixed_time.py), `[baselines.fixed_time]` in [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml)):** Accepted `95 s` peak (`EB_SL=41s, WB_SL=23s, EB_R=26s, WB_R=8s, NB_SL=14s, SB_SL=14s, NB_R=8s, SB_R=8s`, Evening mirrored) and `56 s` off-peak (`8 s` all movements) schedules cut `Coordinated FT` wait at uncalibrated `0.0 s` default from `~200 s` down to `36.56 s` (Morning) / `36.42 s` (Evening) / `36.25 s` (Off-Peak) (`Fixed-Time`: `59.34 / 58.31 / 30.96 s`, `0` teleports, `0` violations).
* *(Note: the earlier naive `startupDelay = 1, 2, 3 s` sweep was discarded after single-lane calibration showed SUMO applies `startupDelay` to every stopped vehicle in sequence, doubling headway to `3.57–4.58 s` and halving capacity to `786–1008 veh/h/lane`.)*

### 2. Calibrated Driver Default & Bangkok Countdown Model (`baselines/calibrate_startup.py`)

* **Calibration setup:** Single-lane 22-car stationary queue on `W_to_J1_1` (`laneChangeMode = 0`, E1 stopbar detector at `pos = 489.55 m` on `489.60 m` lane, `20` seeds `500..519`). Steady saturation headway `h` measured over vehicles `7..20`; total start-up lost time `L1(tot) = t_20 - 20 * h` (excess time lost by the platoon vs steady discharge).

| Configuration | `tau` (s) | `startupDelay` (s) | `accel` (`m/s^2`) | `sigma` | Front `k` (`car_cd`) | `L1 (tot)` (s) | `L1 (1-4)` (s) | Headway `h(7-20)` (s) | Sat. Flow (`vphl`) | `t_20` (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `old_default` | `1.0` | `0.00` | `2.60` | `0.50` | `0` | `0.66 ± 0.48` | `0.51` | `1.897 ± 0.057` | `1899.1` | `38.60` |
| `naive_sd1` | `1.0` | `1.00` | `2.60` | `0.50` | `0` | `1.17 ± 0.57` | `0.92` | `2.580 ± 0.069` | `1396.1` | `52.78` |
| `naive_sd2` | `1.0` | `2.00` | `2.60` | `0.50` | `0` | `1.14 ± 0.50` | `1.00` | `3.573 ± 0.069` | `1007.9` | `72.60` |
| `naive_sd3` | `1.0` | `3.00` | `2.60` | `0.50` | `0` | `1.09 ± 0.59` | `0.90` | `4.580 ± 0.073` | `786.2` | `92.69` |
| `sweep_tau1.1_sd0.5_acc1.8` | `1.1` | `0.50` | `1.80` | `0.50` | `0` | `2.45 ± 0.52` | `1.79` | `2.000 ± 0.058` | `1801.2` | `42.46` |
| `sweep_tau1.0_sd0.5_acc1.3` | `1.0` | `0.50` | `1.30` | `0.50` | `0` | `3.71 ± 0.53` | `2.82` | `1.973 ± 0.053` | `1825.5` | `43.17` |
| **`calibrated_default`** | **`1.0`** | **`0.50`** | **`1.08`** | **`0.45`** | `0` | **`4.21 ± 0.35`** | `3.24` | **`1.991 ± 0.031`** | **`1808.6`** | `44.03` |
| **`calibrated_countdown`** | **`1.0`** | **`0.50`** | **`1.08`** | **`0.45`** | **`5`** (`sd=0.0, acc=1.30`) | **`2.91 ± 0.56`** | `1.67` | **`1.995 ± 0.041`** | **`1805.4`** | `42.81` |

* **What the old default gave (`0.66 s` lost time, `1.897 s` / `1899 vphl`):** Vehicles started up nearly instantaneously (`~3.5 s` faster start than real intersections).
* **New realistic default saved to `[demand.vehicle_type]` ([config/settings.toml](file:///d:/Traffic_Management/config/settings.toml)):** `accel = 1.08, startupDelay = 0.50, tau = 1.0, sigma = 0.45, minGap = 2.5` gives **`L1 = 4.21 s`** and **`h = 1.991 s` (`1808.6 veh/h/lane`)**, regenerated into all `demand/` and `demand/val/` routes without altering arrival times or turns.
* **Bangkok Countdown model (`SafeSumoEnvironment(..., countdown_enabled=True)`):** On movements transitioning `RED -> GREEN`, ONLY the front `k <= 5` stopped cars (`speed < 1.5 m/s` within `45 m`) switch temporarily to `car_cd` (`startupDelay = 0.0, accel = 1.30`) and revert back to `car` immediately upon exiting the approach edge. Total lost time drops cleanly from **`4.21 s` to `2.91 s`** (`-1.30 s`), while saturation headway stays invariant (`1.995 s` vs `1.991 s`, `1805.4 vs 1808.6 vphl`). Dynamic controllers (`Max-Pressure`, `Actuated Dual-Ring`) raise `ValueError` if `countdown_enabled=True`.

### 3. Calibrated Validation Re-Run (All 4 Controllers, With & Without Countdown + Collapse Checks)

* **Collapse rule:** Run marked **`COLLAPSED`** if `throughput < 95%` of scheduled window demand OR entry backlog (`waiting_to_enter`) keeps growing (`end_5m - start_5m >= 5` & `end > 5` & `slope > 5/h`, or `end - start >= 10` & `slope > 5/h`). All `90` runs had `0` safety violations, `0` teleports, and `0` growing entry backlogs (`waiting_to_enter start=0 -> end=0`), but **`Max-Pressure` collapsed in peak traffic via `<95%` throughput + heavy internal corridor queueing (`avgQueue = 101.7–103.9`)**.

| Scenario | Controller (Countdown?) | Avg Wait (s) | Max Wait (s) | Demand / Tput (/h) | Tput % | Entry `start->end` | ResQ Mean (`Max`) | `% ResQ>0` | Teleports | `COLLAPSED` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Morning | `actuated_dual_ring` (`No`) | **`41.98 ± 1.65`** | **`199.2 ± 30.2`** | `2733.0 / 2722.8` | `99.63%` | `0 -> 0` | `0.00` (`0.0`) | `0.0%` | `0` | **`0/5`** |
| Morning | `coordinated_fixed_time` (`CD`) | `42.23 ± 2.11` | `239.0 ± 34.5` | `2733.0 / 2724.6` | `99.69%` | `0 -> 0` | `0.02` (`3.2`) | `0.8%` | `0` | `0/5` |
| Morning | `coordinated_fixed_time` (`No`) | `47.44 ± 3.27` | `350.4 ± 102.8` | `2733.0 / 2721.2` | `99.57%` | `0 -> 0` | `0.04` (`5.0`) | `1.7%` | `0` | `0/5` |
| Morning | `fixed_time` (`CD`) | `66.32 ± 2.03` | `217.2 ± 20.7` | `2733.0 / 2718.4` | `99.47%` | `0 -> 0` | `0.01` (`2.2`) | `0.5%` | `0` | `0/5` |
| Morning | `fixed_time` (`No`) | `71.92 ± 3.11` | `334.6 ± 90.6` | `2733.0 / 2714.4` | `99.32%` | `0 -> 0` | `0.04` (`3.6`) | `1.4%` | `0` | `0/5` |
| Morning | **`max_pressure` (`No`)** | **`132.12 ± 10.96`** | `493.6 ± 26.8` | `2733.0 / 2609.0` | `95.47%` | `0 -> 0` | **`2.55` (`47.2`)** | **`29.1%`** | `0` | **`1/5` (`seed 905`: `94.34%`)** |
| Evening | `actuated_dual_ring` (`No`) | **`40.70 ± 1.35`** | **`206.4 ± 19.3`** | `2726.0 / 2734.0` | `100.29%` | `0 -> 0` | `0.00` (`0.0`) | `0.0%` | `0` | **`0/5`** |
| Evening | `coordinated_fixed_time` (`CD`) | `41.72 ± 1.79` | `244.6 ± 37.9` | `2726.0 / 2728.2` | `100.08%` | `0 -> 0` | `0.01` (`2.8`) | `0.6%` | `0` | `0/5` |
| Evening | `coordinated_fixed_time` (`No`) | `45.55 ± 2.07` | `309.6 ± 69.2` | `2726.0 / 2725.8` | `99.99%` | `0 -> 0` | `0.02` (`4.0`) | `1.1%` | `0` | `0/5` |
| Evening | `fixed_time` (`CD`) | `65.69 ± 1.09` | `216.0 ± 21.9` | `2726.0 / 2728.4` | `100.09%` | `0 -> 0` | `0.01` (`2.2`) | `0.7%` | `0` | `0/5` |
| Evening | `fixed_time` (`No`) | `69.83 ± 1.26` | `282.2 ± 43.9` | `2726.0 / 2724.2` | `99.93%` | `0 -> 0` | `0.03` (`3.6`) | `1.0%` | `0` | `0/5` |
| Evening | **`max_pressure` (`No`)** | **`134.24 ± 15.56`** | `520.6 ± 104.9` | `2726.0 / 2611.2` | `95.79%` | `0 -> 0` | **`2.74` (`52.8`)** | **`29.1%`** | `0` | **`2/5` (`501`: `94.49%`, `804`: `94.87%`)** |
| Off-Peak | `max_pressure` (`No`) | **`16.42 ± 0.79`** | `106.8 ± 10.3` | `1152.4 / 1152.4` | `100.00%` | `0 -> 0` | `0.00` (`0.8`) | `0.2%` | `0` | `0/5` |
| Off-Peak | `actuated_dual_ring` (`No`) | `17.39 ± 1.72` | **`106.2 ± 17.1`** | `1152.4 / 1153.2` | `100.06%` | `0 -> 0` | `0.00` (`0.0`) | `0.0%` | `0` | `0/5` |
| Off-Peak | `fixed_time` (`CD`) | `32.25 ± 1.82` | `122.2 ± 22.9` | `1152.4 / 1151.4` | `99.90%` | `0 -> 0` | `0.00` (`1.0`) | `0.4%` | `0` | `0/5` |
| Off-Peak | `coordinated_fixed_time` (`CD`) | `43.50 ± 1.18` | `156.8 ± 10.2` | `1152.4 / 1155.6` | `100.27%` | `0 -> 0` | `0.00` (`1.0`) | `0.4%` | `0` | `0/5` |
| Off-Peak | `fixed_time` (`No`) | `72.42 ± 11.48` | `307.0 ± 80.1` | `1152.4 / 1130.4` | `98.10%` | `0 -> 0` | `0.14` (`10.8`) | `3.0%` | `0` | `0/5` |
| Off-Peak | `coordinated_fixed_time` (`No`) | `84.90 ± 10.48` | `334.4 ± 76.6` | `1152.4 / 1131.8` | `98.22%` | `0 -> 0` | `0.13` (`11.2`) | `2.8%` | `0` | `0/5` |

* **Key conclusions (stopping before any fix, for owner review):**
  1. **Real collapse exposed (`Max-Pressure`, `3/10` peak runs `COLLAPSED`):** Under calibrated `4.21 s` start-up lost time + `1.99 s` headway, `Max-Pressure` still holds `~8.7 s` short peak greens (`3.48 cars/green`), spending half of its effective green starting up/clearing (`29.1%` greens leave residual queues up to `41–69` cars, building `102–104` stopped cars inside the corridor and failing `<95%` demand throughput on Morning `seed 905` [`94.34%`] and Evening `seeds 501, 804` [`94.49%`, `94.87%`]).
  2. **`Actuated Dual-Ring` is completely stable (`0/15` collapsed, `0.00` residual queue):** Extends peak greens to `~14.85 s` (`~86 s` cycle), maintaining `0.00` leftover queue across all 15 runs (`41.98 / 40.70 / 17.39 s` wait).
  3. **Bangkok Countdown turns `Coordinated FT` into a co-leader in peaks and rescues Off-Peak `8 s` greens:** Reducing `L1` from `4.21 s -> 2.91 s` cuts `Coordinated FT` peak wait to `42.23 / 41.72 s` (`3/5` Morning and `2/5` Evening wins vs `Actuated`, virtually tied with `41.98 / 40.70 s` and `-66–111 s` lower `maxWait` than without countdown), and slashes Off-Peak `8 s`-green wait by **55% / 49%** (`72.4 -> 32.3 s` FT, `84.9 -> 43.5 s` CFT) by clearing those `8 s` minimum greens reliably (`residual max 11.2 -> 1.0`).
* **Artifacts:** `results/calibration/` (`calibration_summary.csv`, `calibration_per_car.csv`, `calibration_chart.png`), `results/dual_ring_baselines_val/` (`val_runs.csv`, `val_summary.csv`, `dual_ring_baselines_val.png`), `results/startup_delay_val/` (`countdown_runs.csv`, `countdown_summary.csv`, `countdown_paired_vs_actuated.csv`, `countdown_comparison.png`).
* **Next (stopped for owner review):** Decide whether to address `Max-Pressure` peak collapse (e.g., short-green start-up penalty / switching hysteresis) or `Off-Peak` `8 s` fixed-time splits before proceeding to Step 4 (`Stage C1` retrain).

---

## 2026-12-14 — Git Tag `v2-calibrated` & Step 1: Fair Max-Pressure (`min_green` Calibration Sweep)

* **Tag & History Record:** Tagged commit `42b9bcd` as `v2-calibrated` (pushed to `origin`) and recorded in `AGENTS.md` Section 13 that all earlier RL runs (`C1`, `Exp C`, `Stage B`, `C2`, and `v1` baselines) used unrealistic `L1 ≈ 0.66 s` (`accel = 2.6`, `startupDelay = 0.0`) drivers and are kept strictly as `v1` history. Calibrated drivers (`accel = 1.08`, `startupDelay = 0.50`, `L1 ≈ 4.21 s`, `h ≈ 1.99 s`) are now the permanent default.
* **What changed (`baselines/max_pressure.py`, `baselines/run_baselines.py`, `config/settings.toml`):**
  * Added `[baselines.max_pressure].min_green` (and `[10, 12, 15]` sweep candidates via `--mp-min-green-sweep`) while keeping `signal_timings.min_green = 8 s` untouched for `actuated_dual_ring`, fixed-time plans, and upcoming Step 2 `C1`.
  * Ran `max_pressure` on calibrated validation demand (`demand/val/`, seeds `[501, 602, 703, 804, 905]`) with `min_green = 10, 12, 15 s` (`45` runs), keeping `8 s` (`15` runs) as reference.
  * Updated official validation tables/charts (`results/dual_ring_baselines_val/` and `results/startup_delay_val/`).

### Max-Pressure `min_green` Sweep (Validation Seeds `501–905`)

| `min_green` | Role | Morning Wait (`s`) | Evening Wait (`s`) | Off-Peak Wait (`s`) | Overall Mean (`s`) | Worst Max Wait (`s`) | Avg Green (`s`) | Cars / Green | Guard Overrides | Min Tput (% Dem) | Tel | Collapsed Runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `8 s` | Reference (dropped) | `132.12 ± 10.96` | `134.24 ± 15.56` | **`16.42 ± 0.79`** | `94.26` | `632.0` | `8.49` | `2.91` | `22.33` | `94.34%` | `0` | **`3/15`** (`1/5` M, `2/5` E) |
| `10 s` | Candidate | `73.01 ± 2.86` | `74.43 ± 6.42` | `17.95 ± 0.76` | `55.13` | `349.0` | `10.33` | `3.36` | `7.67` | `97.57%` | `0` | `0/15` |
| **`12 s`** | **SELECTED (Best)** | **`58.25 ± 2.20`** | **`62.97 ± 3.00`** | `21.02 ± 1.09` | **`47.41`** | **`252.0`** | `12.23` | `3.77` | `4.47` | `97.50%` | `0` | **`0/15`** |
| `15 s` | Candidate | `62.71 ± 2.68` | `65.54 ± 6.39` | `25.74 ± 1.14` | `51.33` | `282.0` | `15.20` | `4.36` | `3.07` | **`97.65%`** | `0` | `0/15` |

* **Why `12 s` wins:** Raising `min_green` from `8 s -> 10 s` immediately eliminates all `3` peak collapses because each discharge actually clears the `~4.21 s` start-up hesitation before switching. **`12 s`** hits the clean U-curve optimum (`47.41 s` overall, `-14.8 s` below `10 s` in Morning and `-11.5 s` in Evening), whereas `15 s` begins over-holding sparse movements (`+4.7 s` in Off-Peak and `+4.5 / +2.6 s` in peaks). Stored `min_green = 12` under `[baselines.max_pressure]` in `config/settings.toml`.

### Official Calibrated Validation Comparison (`max_pressure minG=12 s` vs All Controllers, Seeds `501–905`)

| Scenario | Controller (`Countdown`) | Avg Wait (`s`) | Max Wait (`s`) | Dem / Tput (`veh/h`) | Tput % Dem | Wait-Enter (`Start->End`) | ResQ Mean (`Max`) | Tel | Collapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Morning | `actuated_dual_ring` (`No`, `8 s`) | **`41.98 ± 1.65`** | **`199.2 ± 30.2`** | `2733.0 / 2722.8` | `99.63%` | `0 -> 0` | `0.00` (`0.0`) | `0` | `0/5` |
| Morning | `coordinated_fixed_time` (`CD`, `8 s`) | `42.23 ± 2.11` | `239.0 ± 34.5` | `2733.0 / 2724.6` | **`99.69%`** | `0 -> 0` | `0.02` (`3.2`) | `0` | `0/5` |
| Morning | `coordinated_fixed_time` (`No`, `8 s`) | `47.44 ± 3.27` | `350.4 ± 102.8` | `2733.0 / 2721.2` | `99.57%` | `0 -> 0` | `0.04` (`5.0`) | `0` | `0/5` |
| Morning | `max_pressure` (`No`, **`12 s`**) | **`58.25 ± 2.20`** | `209.2 ± 10.5` | `2733.0 / 2691.6` | `98.48%` | `0 -> 0` | `0.38` (`23.0`) | `0` | **`0/5`** |
| Morning | `fixed_time` (`CD`, `8 s`) | `66.32 ± 2.03` | `217.2 ± 20.7` | `2733.0 / 2718.4` | `99.47%` | `0 -> 0` | `0.01` (`2.2`) | `0` | `0/5` |
| Morning | `fixed_time` (`No`, `8 s`) | `71.92 ± 3.11` | `334.6 ± 90.6` | `2733.0 / 2714.4` | `99.32%` | `0 -> 0` | `0.04` (`3.6`) | `0` | `0/5` |
| Evening | `actuated_dual_ring` (`No`, `8 s`) | **`40.70 ± 1.35`** | **`206.4 ± 19.3`** | `2726.0 / 2734.0` | **`100.29%`** | `0 -> 0` | `0.00` (`0.0`) | `0` | `0/5` |
| Evening | `coordinated_fixed_time` (`CD`, `8 s`) | `41.72 ± 1.79` | `244.6 ± 37.9` | `2726.0 / 2728.2` | `100.08%` | `0 -> 0` | `0.01` (`2.8`) | `0` | `0/5` |
| Evening | `coordinated_fixed_time` (`No`, `8 s`) | `45.55 ± 2.07` | `309.6 ± 69.2` | `2726.0 / 2725.8` | `99.99%` | `0 -> 0` | `0.02` (`4.0`) | `0` | `0/5` |
| Evening | `max_pressure` (`No`, **`12 s`**) | **`62.97 ± 3.00`** | `225.4 ± 24.3` | `2726.0 / 2699.8` | `99.04%` | `0 -> 0` | `0.59` (`34.2`) | `0` | **`0/5`** |
| Evening | `fixed_time` (`CD`, `8 s`) | `65.69 ± 1.09` | `216.0 ± 21.9` | `2726.0 / 2728.4` | `100.09%` | `0 -> 0` | `0.01` (`2.2`) | `0` | `0/5` |
| Evening | `fixed_time` (`No`, `8 s`) | `69.83 ± 1.26` | `282.2 ± 43.9` | `2726.0 / 2724.2` | `99.93%` | `0 -> 0` | `0.03` (`3.6`) | `0` | `0/5` |
| Off-Peak | `actuated_dual_ring` (`No`, `8 s`) | **`17.39 ± 1.72`** | **`106.2 ± 17.1`** | `1152.4 / 1153.2` | `100.06%` | `0 -> 0` | `0.00` (`0.0`) | `0` | `0/5` |
| Off-Peak | `max_pressure` (`No`, **`12 s`**) | `21.02 ± 1.09` | `120.4 ± 8.0` | `1152.4 / 1150.2` | `99.80%` | `0 -> 0` | `0.00` (`0.0`) | `0` | `0/5` |
| Off-Peak | `fixed_time` (`CD`, `8 s`) | `32.25 ± 1.82` | `122.2 ± 22.9` | `1152.4 / 1151.4` | `99.90%` | `0 -> 0` | `0.00` (`1.0`) | `0` | `0/5` |
| Off-Peak | `coordinated_fixed_time` (`CD`, `8 s`) | `43.50 ± 1.18` | `156.8 ± 10.2` | `1152.4 / 1155.6` | **`100.27%`** | `0 -> 0` | `0.00` (`1.0`) | `0` | `0/5` |
| Off-Peak | `fixed_time` (`No`, `8 s`) | `72.42 ± 11.48` | `307.0 ± 80.1` | `1152.4 / 1130.4` | `98.10%` | `0 -> 0` | `0.14` (`10.8`) | `0` | `0/5` |
| Off-Peak | `coordinated_fixed_time` (`No`, `8 s`) | `84.90 ± 10.48` | `334.4 ± 76.6` | `1152.4 / 1131.8` | `98.22%` | `0 -> 0` | `0.13` (`11.2`) | `0` | `0/5` |

* **Key conclusions:**
  1. `0/90` collapsed runs and `0` teleports/violations across every baseline controller on calibrated drivers (`L1 ~ 4.2 s`).
  2. Official `max_pressure (12 s)` beats uncoordinated `fixed_time` in every scenario (`-13.7 s` morning, `-6.9 s` evening, `-51.4 s` off-peak), and trails `actuated_dual_ring` by `16.26 s` (`0/5`), `22.27 s` (`0/5`), and `3.63 s` (`0/5`) because `actuated_dual_ring` extends heavy peak waves to `~14.9 s` (`0.00` residual queue) while dropping off-peak greens back to `~9.1 s` via 1s gap-out.
* **Artifacts:** `results/max_pressure_min_green_val/` (`mp_min_green_runs.csv`, `mp_min_green_summary.csv`, `mp_min_green_selection.csv`, `mp_min_green_comparison.png`), updated `results/dual_ring_baselines_val/` & `results/startup_delay_val/`.
* **Stopped for owner review:** Ready for Step 2 (`Stage C1` retrain on realistic calibrated dual-ring) once approved.

---

## 2026-12-15 — Step 2 / Item 1: `stage_c1_dr` (C1 Dual-Ring Retrain on Calibrated Drivers, 3 Seeds)

* **Setup (`[training.stage_c1_dr]`, C1 design preserved unchanged):**
  * **Decision interval:** `delta_time = 2 s` (`gcd(min_green=8, clearance=6, max_green=60) = 2 s`, matching `h ≈ 1.99 s` headway).
  * **Scaled C1 parameters:** `gamma = 0.98` (`2 / (1 - 0.98) = 100 s` physical horizon matching `v1` `5 s / 0.95`), `fairness_weight = 1.6` (`4.0 × 2/5` above `90 s`), `pressure_weight = 0.2` (`0.5 × 2/5`), `switch_penalty_weight = 0.0`, `guard_max_red_wait = 0`, `obs_include_max_wait = true`, `obs_include_neighbours = true`.
  * **Action & hard rules:** `Discrete(8)` pairs (`P1_EW_SL .. P8_SB_ALL`), `min_green = 8 s`, `yellow = 4 s`, `all_red = 2 s`, `max_green = 60 s`, `skip_empty_movements = true`, `80%` spillback gate, calibrated drivers (`accel = 1.08`, `startupDelay = 0.50`, `L1 ≈ 4.21 s`). Cannot display a reliable countdown (`countdown_active = False`).
  * **Training & strict checkpoint rule:** `3` runs (`train_seeds = 1000, 2000, 3000`, `540,000` steps each = `300` 20-min episodes); checkpoints selected on held-out validation seeds `[501..905]` requiring **`0` teleports AND `0` collapsed runs AND `0` safety violations**.

### Checkpoint Qualification (`0` Teleports + `0` Collapses + `0` Violations Required)

| `train_seed` | Status | Best Checkpoint | Val Avg Wait (`s`) | Val Mean `ResQ` (`Max`) | Collapsed Runs | Teleports | Violations |
| --- | --- | --- | ---: | --- | :---: | :---: | :---: |
| `1000` | **`QUALIFIED`** | `ckpt_540000` | `50.48` | `0.10` (`25`) | `0/15` | `0` | `0` |
| `2000` | **`QUALIFIED`** | `ckpt_540000` | `58.95` | `0.23` (`24`) | `0/15` | `0` | `0` |
| `3000` | `NO_QUALIFYING_CHECKPOINT` | `None` (`ckpt_540000`: `91.21 s`, `1/15` col) | — | (`ckpt_540000`: `1.11` / `61`) | (`1/15` at `540k`) | (`0` at `350k–540k`) | (`0`) |

*(All 3 runs were still steadily improving at `540k`; `seed 3000` hit `0` teleports cleanly from `450k` onward but missed qualification by 1 run: `morning seed 804 = 94.2% < 95%` at `ckpt_540000`.)*

### Validation Results: Qualified `C1 Dual-Ring` (`2/3` runs) vs Official Calibrated Baselines (Seeds `501–905`)

| Scenario | Controller (`Countdown`) | Avg Wait (`s`) | Max Wait (`s`) | Tput % Dem (`Min %`) | Mean `ResQ` (`Worst Max`) | `% Greens w/ ResQ` | Avg Green (`s`) / Cycle (`s`) | Collapsed | Tel |
| --- | --- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| Morning | `actuated_dual_ring` (`No`, official bar) | **`41.98 ± 1.65`** | **`199.2 ± 30.2`** | `99.63%` | **`0.00` (`0`)** | `0.0%` | `14.87 / 86.4` | `0/5` | `0` |
| Morning | `coordinated_fixed_time` (`CD`) | `42.23 ± 2.11` | `239.0 ± 34.5` | **`99.69%`** | `0.02` (`5`) | `0.8%` | `17.75 / 95.0` | `0/5` | `0` |
| Morning | `coordinated_fixed_time` (`No`) | `47.44 ± 3.27` | `350.4 ± 102.8` | `99.57%` | `0.04` (`7`) | `1.7%` | `17.75 / 95.0` | `0/5` | `0` |
| Morning | `max_pressure` (`No`, `12 s`) | `58.25 ± 2.20` | `209.2 ± 10.5` | `98.48%` | `0.38` (`31`) | `5.8%` | `12.31 / 59.2` | `0/5` | `0` |
| Morning | **`stage_c1_dr` (`No`, `2/3` runs)** | `64.53 ± 7.43` | `291.2 ± 18.1` | `99.01%` (`98.77%`) | `0.20` (`21`) | `6.8%` | `9.57 / 64.5` | **`0/10`** | **`0`** |
| Morning | `fixed_time` (`No`) | `71.92 ± 3.11` | `334.6 ± 90.6` | `99.32%` | `0.04` (`8`) | `1.4%` | `17.75 / 95.0` | `0/5` | `0` |
| Evening | `actuated_dual_ring` (`No`, official bar) | **`40.70 ± 1.35`** | **`206.4 ± 19.3`** | **`100.29%`** | **`0.00` (`0`)** | `0.0%` | `14.84 / 86.1` | `0/5` | `0` |
| Evening | `coordinated_fixed_time` (`CD`) | `41.72 ± 1.79` | `244.6 ± 37.9` | `100.08%` | `0.01` (`5`) | `0.6%` | `17.75 / 95.0` | `0/5` | `0` |
| Evening | `coordinated_fixed_time` (`No`) | `45.55 ± 2.07` | `309.6 ± 69.2` | `99.99%` | `0.02` (`6`) | `1.1%` | `17.75 / 95.0` | `0/5` | `0` |
| Evening | `max_pressure` (`No`, `12 s`) | `62.97 ± 3.00` | `225.4 ± 24.3` | `99.04%` | `0.59` (`44`) | `7.4%` | `12.34 / 58.8` | `0/5` | `0` |
| Evening | **`stage_c1_dr` (`No`, `2/3` runs)** | `69.09 ± 12.28` | `320.2 ± 56.9` | `99.27%` (`99.08%`) | `0.29` (`25`) | `8.6%` | `9.56 / 62.2` | **`0/10`** | **`0`** |
| Evening | `fixed_time` (`No`) | `69.83 ± 1.26` | `282.2 ± 43.9` | `99.93%` | `0.03` (`6`) | `1.0%` | `17.75 / 95.0` | `0/5` | `0` |
| Off-Peak | `actuated_dual_ring` (`No`, official bar) | **`17.39 ± 1.72`** | **`106.2 ± 17.1`** | `100.06%` | **`0.00` (`0`)** | `0.0%` | `9.10 / 54.2` | `0/5` | `0` |
| Off-Peak | `max_pressure` (`No`, `12 s`) | `21.02 ± 1.09` | `120.4 ± 8.0` | `99.80%` | `0.00` (`0`) | `0.0%` | `12.03 / 53.1` | `0/5` | `0` |
| Off-Peak | **`stage_c1_dr` (`No`, `2/3` runs)** | `30.53 ± 1.75` | `169.1 ± 14.6` | `100.00%` (`99.89%`) | `0.00` (`1`) | `0.2%` | `8.28 / 86.8` | **`0/10`** | **`0`** |
| Off-Peak | `coordinated_fixed_time` (`CD`) | `43.50 ± 1.18` | `156.8 ± 10.2` | **`100.27%`** | `0.00` (`1`) | `0.4%` | `8.00 / 56.0` | `0/5` | `0` |
| Off-Peak | `fixed_time` (`No`) | `72.42 ± 11.48` | `307.0 ± 80.1` | `98.10%` | `0.14` (`19`) | `3.0%` | `8.00 / 56.0` | `0/5` | `0` |
| Off-Peak | `coordinated_fixed_time` (`No`) | `84.90 ± 10.48` | `334.4 ± 76.6` | `98.22%` | `0.13` (`20`) | `2.8%` | `8.00 / 56.0` | `0/5` | `0` |

* **Paired views (`C1` minus baseline, 10 paired runs = 2 qualified runs × 5 val seeds):**
  * **Main bar — `C1` vs `actuated_dual_ring`:** Morning **`0/10`** (`+22.54 ± 8.18 s`, `maxWait +92.0 s`), Evening **`0/10`** (`+28.39 ± 10.02 s`, `maxWait +113.8 s`), Off-Peak **`0/10`** (`+13.14 ± 1.71 s`).
  * **`C1` vs `coordinated_fixed_time` (`CD`):** Morning `0/10` (`+22.29 s`), Evening `0/10` (`+27.36 s`), **Off-Peak `10/10` (`-12.98 ± 2.42 s`: `30.53` vs `43.50 s`)**.
  * **`C1` vs `max_pressure (12 s)`:** Morning `1/10` (`+6.28 ± 8.00 s`), Evening `4/10` (`+6.12 ± 9.71 s`), Off-Peak `0/10` (`+9.51 ± 2.05 s`). Single best seed (`seed 1000`, `59.27 / 60.40 s`) matches `MP 12 s` in peaks (`58.25 / 62.97 s`) with lower worst-case peak residual queue (`21 / 25` vs MP's `23 / 34`).
* **Countdown & Stage D gap note:** Only pre-planned cycle controllers (`fixed_time`, `coordinated_fixed_time`, future `Stage D`) can display a reliable countdown (`CD`); dynamic per-step controllers (`actuated_dual_ring`, `max_pressure`, `stage_c1_dr`) cannot. Notice `coordinated_fixed_time + CD` ties `actuated_dual_ring` in peaks (`42.23 / 41.72 s`) but loses badly off-peak (`43.50` vs `17.39 s`) — the exact gap **`Stage D` (cycle-level AI with countdown)** targets.
* **Artifacts:** `results/stage_c1_dual_ring/` (`c1_seed_selection_summary.csv`, `c1_val_across_runs_summary.csv`, `c1_val_per_run_scenario.csv`, `c1_paired_vs_*`, `c1_val_pair_usage_summary.csv`, `c1_val_movement_summary.csv`, `c1_val_comparison.png`, plus `seed_1000/`, `seed_2000/`, `seed_3000/`).


---

## 2026-12-15 — Item 2a: SCATS-Style Rule-Based Corridor Cycle Controller (`No Countdown` & `Countdown`, Val Seeds `501–905`)

* **Design (`baselines/scats.py`, `[baselines.scats]` in `config/settings.toml`):**
  * Online round-based common cycle controller (`cycle_s in [56, 150] s`, starting at `80 s`) updating once per completed round:
    1. **Cycle step (`step_scats_cycle`):** raises or lowers common `C` by up to `12 s` per round to hold the busiest movement's smoothed stop-bar Degree of Saturation inside `0.85–0.95` (ignoring truncated `< 8 s` offset-boundary greens and measuring stop-bar occupancy within `14 m` + end-of-green residual queues).
    2. **Equisaturated dual-ring splits (`compute_scats_splits`):** splits corridor green budget proportionally to EMA movement flow ratios `(q / s)` across all 8 dual-ring movements (`min_green = 8 s`, `max_green = 60 s`) while equisaturating bottleneck DS so capped main movements never starve the cross road.
    3. **Travel-time offsets (`compute_scats_offsets`):** engages directional green-wave lag `round(500 / 13.89) = 36 s` (`J1/J2/J3 = 0/36/72` when EB > `1.15x` WB, reversed `72/36/0` when WB > `1.15x` EB, `0/0/0` when balanced).
    4. **Countdown eligibility:** round timings are fixed before each round starts, so SCATS is evaluated both **without countdown (`No CD`)** and **with Bangkok countdown (`CD`)**.

### Validation Results (`results/scats_val/`, Calibrated Drivers `L1 ≈ 4.21 s`, Seeds `501–905`)

| Scenario | Variant | Avg Wait (`s`) | Max Wait (`s`) | Tput % Dem | Wait-Enter (`Start->End`) | ResQ Mean (`Max`) | Avg Green / Cycle (`s`) | vs `Actuated DR` (`Wins`, Diff) | vs `Coord FT CD` (`Wins`, Diff) | vs `MP 12 s` (`Wins`, Diff) | Collapsed | Tel |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morning | `scats` (`No CD`) | `60.28 ± 4.21` | `342.0 ± 38.7` | `100.63%` | `0 -> 0` | `0.02` (`4.8`) | `24.32 / 122.2` | `0/5` (`+18.30 s`) | `0/5` (`+18.05 s`) | `2/5` (`+2.04 s`) | `0/5` | `0` |
| Morning | `scats` (**`CD`**) | **`49.73 ± 2.69`** | `261.2 ± 31.7` | `100.52%` | `0 -> 0` | `0.02` (`8.6`) | `18.75 / 100.0` | `0/5` (`+7.74 s`) | `0/5` (`+7.49 s`) | **`5/5` (`-8.52 s`)** | `0/5` | `0` |
| Evening | `scats` (`No CD`) | `61.30 ± 3.08` | `335.2 ± 45.1` | `100.71%` | `0 -> 0` | `0.03` (`7.2`) | `24.25 / 121.8` | `0/5` (`+20.60 s`) | `0/5` (`+19.57 s`) | **`4/5` (`-1.67 s`)** | `0/5` | `0` |
| Evening | `scats` (**`CD`**) | **`49.73 ± 5.28`** | `277.8 ± 33.3` | `100.90%` | `0 -> 0` | `0.02` (`5.4`) | `19.37 / 102.1` | `0/5` (`+9.03 s`) | `0/5` (`+8.00 s`) | **`5/5` (`-13.24 s`)** | `0/5` | `0` |
| Off-Peak | `scats` (`No CD`) | `52.89 ± 3.87` | `256.6 ± 50.5` | `100.25%` | `0 -> 0` | `0.01` (`1.8`) | `9.15 / 63.0` | `0/5` (`+35.50 s`) | `0/5` (`+9.39 s`) | `0/5` (`+31.87 s`) | `0/5` | `0` |
| Off-Peak | `scats` (**`CD`**) | **`43.14 ± 3.22`** | `179.6 ± 32.4` | `100.46%` | `0 -> 0` | `0.01` (`1.2`) | `8.22 / 59.9` | `0/5` (`+25.75 s`) | **`4/5` (`-0.36 s`)** | `0/5` (`+22.12 s`) | `0/5` | `0` |

* **Takeaways:** `0/30` collapsed runs, `0` teleports, `0` safety violations. `SCATS (No CD)` clearly beats static `Fixed-Time No CD` in every scenario (`-11.6 s` M, `-8.5 s` E, `-19.5 s` O) and beats `Coordinated FT No CD` off-peak (`52.89 vs 84.90 s`). With countdown (`SCATS CD`), peak cycle lengths drop from `~122 s -> ~100–102 s`, beating `Max-Pressure (12s)` **`5/5`** in Morning & Evening (`-8.5 / -13.2 s`) and edging out `Coordinated FT CD` **`4/5`** Off-Peak (`43.14 vs 43.50 s`). It trails `Actuated DR` because SCATS serves a full pre-locked round rather than skipping empty minor right-turn movements on demand.
* **Artifacts:** `results/scats_val/` (`scats_runs.csv`, `scats_summary.csv`, `scats_paired_vs_baselines.csv`, `scats_vs_all_summary.csv`, `scats_movement_summary.csv`, `scats_comparison.png`).


---

## 2026-12-15 — Item 2b: Actuated Dual-Ring Parameter Tuning (`extension × max_gap`, Val Seeds `501–905`)

* **Grid (`[baselines.actuated_dual_ring]`, `135` validation runs = `3 × 3 × 3 scenarios × 5 seeds`):**
  * `green_extension_s in [2.0, 2.5, 3.0]` × `max_gap_s in [3.0, 3.5, 4.0]`, keeping calibrated drivers, `8 s` safety min green, `60 s` max green, `80%` spillback gate, skip empty movements, no countdown.

| `ext (s)` | `max_gap (s)` | Status | Overall Mean (`s`) | Morning (`s`) | Evening (`s`) | Off-Peak (`s`) | Mean `MaxWait` (`s`) | Avg Green (`s`) | `ResQ Mean (Max)` | `Tput % Dem` | Collapsed | Tel |
| :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`2.0`** | **`3.0`** | **SELECTED (Official)** | **`30.170`** | **`37.30`** | **`37.05`** | **`16.16`** | **`159.1`** | `11.78` | **`0.00` (`0`)** | `99.97%` | **`0/15`** | **`0`** |
| `2.5` / `3.0` | `3.0` | Tied on 1s ticks | `30.170` | `37.30` | `37.05` | `16.16` | `159.1` | `11.78` | `0.00` (`0`) | `99.97%` | `0/15` | `0` |
| `2.0` / `2.5` / `3.0` | `3.5` / `4.0` | Prior default `(2.5, 3.5)` | `33.357` | `41.98` | `40.70` | `17.39` | `170.6` | `12.94` | `0.00` (`0`) | `99.99%` | `0/15` | `0` |

* **Why `(2.0 s, 3.0 s)` wins and collapses discrete tiers cleanly:** Because the loop controller polls at integer `step_seconds = 1 s`, `max_gap_s = 3.0` cuts idle trailing green `1 s` earlier than `3.5 / 4.0` (both firing at `4 s` integer gap), raising gap-outs/h (`993.7 vs 935.5`) and trimming excess green (`11.78 s vs 12.94 s`) with zero residual queue (`0.00`) and zero collapses (`0/15`). All three `ext` values coincide once `elapsed` reaches a `3 s` idle gap after the `45 m` detector entry; we adopt `(2.0 s, 3.0 s)` as the official `[baselines.actuated_dual_ring]` baseline.
* **Impact on official validation rankings (Seeds `501–905`):**
  * **Actuated DR `(2.0 / 3.0)`** drops wait in every scenario (`37.30 ± 2.15 s` Morning, `37.05 ± 1.21 s` Evening, `16.16 ± 0.88 s` Off-Peak) and now sweeps **`5/5` seeds** even against `Coordinated FT + Countdown` (`-4.94 s` M, `-4.67 s` E, `-27.34 s` O), `SCATS + CD` (`-12.43 s` M, `-12.67 s` E, `-26.98 s` O), `Max-Pressure 12 s` (`-20.95 s` M, `-25.92 s` E, `-4.86 s` O), and `stage_c1_dr` (`10/10` in all 3 scenarios: `-27.23 s` M, `-32.03 s` E, `-14.37 s` O).
* **Artifacts:** `results/actuated_tuning_val/` (`tuning_runs.csv`, `tuning_summary.csv`, `tuning_selection.csv`, `tuning_heatmap.png`), updated `config/settings.toml`, `results/dual_ring_baselines_val/`, `results/startup_delay_val/`, `results/scats_val/`, `results/stage_c1_dual_ring/`.


---

## 2026-12-15 — Item 2c: Corridor Stress-Test Suite (All Baselines + Qualified `stage_c1_dr`, Val Seeds `501–905`)

* **Scope (`[stress_suite]`, `baselines/run_stress_suite.py`, `225` runs = `5` stress regimes × `9` controller runs × `5` val Morning seeds `501–905`):**
  * Stress conditions applied to calibrated `morning` validation demand (`8/4/2/60 s`, `80%` spillback gate, static baselines keeping nominal Morning plan):
    1. **`plus_20pct`**: `+20%` demand across all movements (`~3265 veh/h`).
    2. **`plus_35pct`**: `+35%` demand across all movements (`~3698 veh/h`).
    3. **`surge_15min`**: `+750 veh/h` Eastbound burst injected in `t in [1200, 2100 s)` (`~2923 veh/h` full-hour mean).
    4. **`lane_blocked_15min`**: `J1_to_J2_1` (center EB straight lane) disallowed for `t in [1200, 2100 s)` (`2733 veh/h`).
    5. **`right_25pct`**: right-turn share raised from `15% -> 25%` (`60% S / 15% L / 25% R`, `~2758 veh/h`).

### Summary by Stress Case (`results/stress_suite_val/`)

| Stress Case | Controller (`Runs`) | Avg Wait (`s`) | Max Wait (`s`) | `Tput % Dem` | `Wait-Enter (End)` | `ResQ Mean (Worst)` | Collapsed (`N/Tot`) | `Tel (Sum)` | vs `Act DR` Diff (`s`) |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `+20% Demand` | `actuated_dual_ring` (`5`) | **`45.27 ± 1.66`** | **`230.2`** | `99.74%` | `0.0` | **`0.00` (`0`)** | `0/5` | `0` | — |
| `+20% Demand` | `coordinated_fixed_time` (`CD`, `5`) | `59.61 ± 7.52` | `354.0` | `98.92%` | `0.0` | `0.21` (`12`) | `0/5` | `0` | `+14.33` (`0/5`) |
| `+20% Demand` | `scats` (`CD`, `5`) | `62.23 ± 11.17` | `313.4` | **`100.26%`** | `0.0` | `0.04` (`9`) | `0/5` | `0` | `+16.95` (`0/5`) |
| `+20% Demand` | `coordinated_fixed_time` (`No CD`, `5`) | `73.11 ± 10.33` | `519.8` | `98.23%` | `0.0` | `0.48` (`18`) | `0/5` | `0` | `+27.84` (`0/5`) |
| `+20% Demand` | `scats` (`No CD`, `5`) | `79.44 ± 6.54` | `384.8` | `99.34%` | `0.0` | `0.09` (`11`) | `0/5` | `0` | `+34.17` (`0/5`) |
| `+20% Demand` | `fixed_time` (`No CD`, `5`) | `97.38 ± 10.10` | `530.6` | `97.94%` | `0.0` | `0.52` (`17`) | `0/5` | `0` | `+52.11` (`0/5`) |
| `+20% Demand` | `max_pressure` (`12 s`, `5`) | `97.73 ± 9.05` | `334.2` | `96.65%` | `1.8` | `1.96` (`56`) | `0/5` | `0` | `+52.46` (`0/5`) |
| `+20% Demand` | `stage_c1_dr` (`2×5=10`) | `101.05 ± 13.00` | `427.6` | `97.55%` | `0.0` | `0.84` (`26`) | `0/10` | `0` | `+55.78` (`0/10`) |
| **`+35% Demand`** | **`actuated_dual_ring`** (`5`) | **`54.61 ± 3.48`** | **`251.0`** | **`99.36%`** | **`0.0`** | **`0.00` (`0`)** | **`0/5`** | `0` | — |
| `+35% Demand` | `scats` (`CD`, `5`) | `105.17 ± 13.98` | `468.2` | `96.08%` | `55.0` | `0.64` (`47`) | **`3/5`** | `0` | `+50.56` (`0/5`) |
| `+35% Demand` | `coordinated_fixed_time` (`CD`, `5`) | `110.44 ± 27.61` | `708.0` | `94.63%` | `40.8` | `2.08` (`52`) | **`3/5`** | `0` | `+55.84` (`0/5`) |
| `+35% Demand` | `scats` (`No CD`, `5`) | `125.95 ± 14.07` | `543.8` | `94.59%` | `116.4` | `1.13` (`65`) | **`5/5`** | `0` | `+71.34` (`0/5`) |
| `+35% Demand` | `max_pressure` (`12 s`, `5`) | `138.09 ± 12.69` | `609.2` | `92.37%` | `132.2` | `3.98` (`77`) | **`5/5`** | `0` | `+83.48` (`0/5`) |
| `+35% Demand` | `coordinated_fixed_time` (`No CD`, `5`) | `145.44 ± 34.82` | `860.6` | `91.30%` | `109.2` | `3.57` (`76`) | **`5/5`** | `0` | `+90.83` (`0/5`) |
| `+35% Demand` | `stage_c1_dr` (`2×5=10`) | `149.73 ± 19.24` | `741.8` | `95.61%` | `2.8` | `2.27` (`43`) | **`2/10`** | `0` | `+95.12` (`0/10`) |
| `+35% Demand` | `fixed_time` (`No CD`, `5`) | `166.94 ± 30.14` | `875.4` | `91.67%` | `95.0` | `3.49` (`74`) | **`5/5`** | `0` | `+112.33` (`0/5`) |
| `15m Main Surge` | `actuated_dual_ring` (`5`) | **`44.42 ± 6.93`** | **`211.2`** | `99.63%` | `0.0` | **`0.03` (`6`)** | `0/5` | `0` | — |
| `15m Main Surge` | `coordinated_fixed_time` (`CD`, `5`) | `64.30 ± 5.55` | `273.4` | `99.73%` | `0.0` | `0.56` (`65`) | `0/5` | `0` | `+19.88` (`0/5`) |
| `15m Main Surge` | `scats` (`CD`, `5`) | `73.32 ± 16.04` | `389.6` | **`100.23%`** | `0.0` | `0.15` (`21`) | `0/5` | `0` | `+28.89` (`0/5`) |
| `15m Main Surge` | `stage_c1_dr` (`2×5=10`) | `79.47 ± 9.23` | `445.1` | `99.16%` | `0.0` | `0.43` (`28`) | `0/10` | `0` | `+35.04` (`0/10`) |
| `15m Main Surge` | `max_pressure` (`12 s`, `5`) | `79.54 ± 5.84` | `310.0` | `98.65%` | `0.0` | `1.13` (`61`) | `0/5` | `0` | `+35.11` (`0/5`) |
| `15m Main Surge` | `coordinated_fixed_time` (`No CD`, `5`) | `83.96 ± 7.20` | `399.0` | `98.11%` | `3.6` | `1.25` (`82`) | **`1/5`** | `0` | `+39.54` (`0/5`) |
| `15m Main Surge` | `fixed_time` (`No CD`, `5`) | `99.26 ± 4.19` | `372.0` | `99.11%` | `0.0` | `0.71` (`69`) | `0/5` | `0` | `+54.83` (`0/5`) |
| `15m Main Surge` | `scats` (`No CD`, `5`) | `122.66 ± 8.64` | `535.8` | `97.18%` | `7.8` | `1.02` (`62`) | **`2/5`** | `0` | `+78.23` (`0/5`) |
| `15m Lane Block` | `actuated_dual_ring` (`5`) | `69.32 ± 5.95` | `699.8` | `99.97%` | `0.0` | `0.36` (`45`) | `0/5` | **`14` (`DISQ`)** | — |
| `15m Lane Block` | `coordinated_fixed_time` (`CD`, `5`) | `83.08 ± 4.62` | `806.6` | `99.04%` | `0.0` | `1.02` (`53`) | `0/5` | **`13` (`DISQ`)** | `+13.76` |
| `15m Lane Block` | `coordinated_fixed_time` (`No CD`, `5`) | `94.35 ± 8.37` | `758.4` | `98.06%` | `3.0` | `1.32` (`61`) | **`1/5`** | **`11` (`DISQ`)** | `+25.03` |
| `15m Lane Block` | `scats` (`CD`, `5`) | `111.24 ± 12.46` | `790.4` | `98.11%` | `5.8` | `0.80` (`52`) | **`1/5`** | **`15` (`DISQ`)** | `+41.93` |
| `15m Lane Block` | `max_pressure` (`12 s`, `5`) | `112.20 ± 10.77` | `768.6` | `96.95%` | `1.4` | `2.37` (`69`) | **`1/5`** | **`15` (`DISQ`)** | `+42.89` |
| `15m Lane Block` | `stage_c1_dr` (`2×5=10`) | `113.09 ± 18.20` | `846.7` | `98.72%` | `0.0` | `1.14` (`60`) | `0/10` | **`22` (`DISQ`)** | `+43.77` |
| `15m Lane Block` | `fixed_time` (`No CD`, `5`) | `116.85 ± 5.29` | `801.4` | `98.20%` | `0.8` | `1.25` (`60`) | `0/5` | **`12` (`DISQ`)** | `+47.53` |
| `15m Lane Block` | `scats` (`No CD`, `5`) | `126.84 ± 5.38` | `777.0` | `96.37%` | `19.4` | `1.14` (`65`) | **`3/5`** | **`14` (`DISQ`)** | `+57.52` |
| `25% Right Turns` | `actuated_dual_ring` (`5`) | **`39.73 ± 1.60`** | **`191.2`** | `99.66%` | `0.0` | **`0.00` (`0`)** | `0/5` | `0` | — |
| `25% Right Turns` | `coordinated_fixed_time` (`CD`, `5`) | `42.72 ± 1.91` | `267.0` | `99.86%` | `0.0` | `0.01` (`2`) | `0/5` | `0` | `+3.00` (`0/5`) |
| `25% Right Turns` | `scats` (`CD`, `5`) | `46.60 ± 2.50` | `261.6` | **`100.65%`** | `0.0` | `0.01` (`3`) | `0/5` | `0` | `+6.87` (`0/5`) |
| `25% Right Turns` | `max_pressure` (`12 s`, `5`) | `53.26 ± 4.01` | `242.6` | `99.18%` | `0.0` | `0.24` (`25`) | `0/5` | `0` | `+13.53` (`0/5`) |
| `25% Right Turns` | `scats` (`No CD`, `5`) | `58.89 ± 4.30` | `373.6` | **`100.67%`** | `0.0` | `0.02` (`5`) | `0/5` | `0` | `+19.16` (`0/5`) |
| `25% Right Turns` | `coordinated_fixed_time` (`No CD`, `5`) | `61.88 ± 8.30` | `804.8` | `98.93%` | `0.0` | `0.40` (`17`) | `0/5` | `0` | `+22.16` (`0/5`) |
| `25% Right Turns` | `fixed_time` (`No CD`, `5`) | `79.10 ± 6.72` | `792.2` | `98.72%` | `0.0` | `0.39` (`17`) | `0/5` | `0` | `+39.38` (`0/5`) |
| `25% Right Turns` | `stage_c1_dr` (`2×5=10`) | `91.54 ± 14.86` | `401.2` | `98.70%` | `0.0` | `0.79` (`17`) | `0/10` | `0` | `+51.82` (`0/10`) |

* **Key findings:**
  1. **Headroom champion:** `actuated_dual_ring (2.0/3.0)` is the **only controller with `0/5` collapses at `+35%` demand** (`54.61 s`, `99.36%` tput, `0.00` residual queue), whereas `Fixed-Time`, `Coordinated FT (No CD)`, `SCATS (No CD)`, and `Max-Pressure (12s)` collapse **`5/5`** (`91.3–94.6%` tput), `CFT CD` / `SCATS CD` collapse **`3/5`**, and `stage_c1_dr` collapses **`2/10`** (`95.61%` mean tput).
  2. **15-minute lane blockage (`J1_to_J2_1`):** ALL 9 controller configurations suffer `~2.2–3.0` teleports per run during the 15-min bottleneck (`116` total teleports across the 45 lane-block runs, `0` teleports elsewhere), so per our strict teleport rule **all controllers are disqualified on `lane_blocked_15min`**. `Actuated DR` still achieves `0/5` throughput collapse and the lowest delay (`69.32 s`, `99.97%` tput).
  3. **25% right turns & 15-min surge:** Every controller survives `25% R` cleanly (`0` collapses, `0` teleports), with `SCATS CD` adapting its cycle/splits cleanly (`46.60 s`) while static nominal plans double `resQ` (`0.40`). In `surge_15min`, `stage_c1_dr` (`79.47 s`, `0/10` col) ties `Max-Pressure (12 s)` (`79.54 s`) and outperforms uncoordinated `FT`, `CFT No CD` (`1/5` col), and `SCATS No CD` (`2/5` col).
* **Artifacts:** `results/stress_suite_val/` (`stress_runs.csv`, `stress_summary.csv`, `stress_paired_vs_actuated.csv`, `stress_comparison.png`).


---

## 2026-12-15 — Item 2d: Road Layout Variant (`Free Left Slip Lanes` + `50%` Longer Right-Turn Bays, Baselines Only, Val Seeds `501–905`)

* **Network geometry (`network/build_slip_right_layout.py`, `network/layout_slip_right/synthetic_3j_slip_right.net.xml`, `baselines/run_layout_study.py`):**
  * Leaves canonical `network/synthetic_3j.net.xml` untouched. Preserves exact `500 m` junction spacing (`J1–J2–J3`) and `300 m` cross-road lengths so straight/right trip distances and green-wave offsets stay identical.
  * **Free left-turn slip lanes:** Adds `12` uncontrolled (`8.33 m/s` yield/merge) corner bypass lanes (`SLIP_{J}_{WN,NE,ES,SW}`) diverging `150 m` before each junction and merging `150 m` downstream onto destination left curbs. All left turns (~`15%` of total traffic) bypass traffic signals completely and no longer share `lane 0` with straight traffic, leaving **`10` controlled links/junction** across the same 8 dual-ring movements (`8/4/2/60 s`, skip empty, `80%` spillback).
  * **50% longer right-turn bays:** Approaches flare `150 m` ahead of stop bars (`50%` longer than a `100 m` standard pocket; `128.34 m` net usable bay length after polygon trim) with dedicated right-turn lanes on main & cross arms (`3` main / `2` cross). Also tested under heavy `25%` right-turn stress (`right_25pct`).

### Validation Comparison vs Canonical `synthetic_3j` (`results/layout_slip_right_val/`, `140` Runs)

| Scenario | Controller (`CD`) | Layout Avg Wait (`s`) | Canon Avg Wait (`s`) | Wait Delta (`s`) | Max Wait (`s`) | `Tput % Dem` | `ResQ Mean (Max)` | Collapsed | Tel | Viol | Layout Wins (`N/5`) |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morning | `actuated_dual_ring` (`No`) | **`27.37 ± 0.64`** | `37.30` | **`-9.92`** | **`160.6`** | `99.62%` | **`0.00` (`0`)** | `0/5` | `0` | `0` | **`5/5`** |
| Morning | `coordinated_fixed_time` (`CD`) | `31.66 ± 1.00` | `42.23` | `-10.57` | `218.6` | `99.81%` | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Morning | `max_pressure` (`12 s`, `No`) | `32.35 ± 0.50` | `58.25` | **`-25.90`** | `187.2` | `99.58%` | `0.01` (`6`) | `0/5` | `0` | `0` | `5/5` |
| Morning | `coordinated_fixed_time` (`No`) | `35.34 ± 2.29` | `47.44` | `-12.10` | `353.0` | `99.70%` | `0.01` (`2`) | `0/5` | `0` | `0` | `5/5` |
| Morning | `scats` (`CD`) | `37.48 ± 2.14` | `49.73` | `-12.25` | `219.4` | **`100.25%`** | `0.01` (`4`) | `0/5` | `0` | `0` | `5/5` |
| Morning | `scats` (`No`) | `43.05 ± 2.82` | `60.28` | `-17.23` | `286.4` | `100.17%` | `0.02` (`4`) | `0/5` | `0` | `0` | `5/5` |
| Morning | `fixed_time` (`No`) | `57.02 ± 1.64` | `71.92` | `-14.90` | `334.0` | `99.43%` | `0.01` (`2`) | `0/5` | `0` | `0` | `5/5` |
| Evening | `actuated_dual_ring` (`No`) | **`27.62 ± 0.62`** | `37.05` | **`-9.44`** | **`145.6`** | `100.00%` | **`0.00` (`0`)** | `0/5` | `0` | `0` | **`5/5`** |
| Evening | `coordinated_fixed_time` (`CD`) | `31.58 ± 0.80` | `41.72` | `-10.15` | `193.0` | `100.14%` | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Evening | `max_pressure` (`12 s`, `No`) | `32.49 ± 1.01` | `62.97` | **`-30.48`** | `195.6` | `99.95%` | `0.02` (`7`) | `0/5` | `0` | `0` | `5/5` |
| Evening | `coordinated_fixed_time` (`No`) | `34.23 ± 1.10` | `45.55` | `-11.31` | `283.8` | `100.05%` | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Evening | `scats` (`CD`) | `39.69 ± 1.82` | `49.73` | `-10.03` | `227.0` | **`100.89%`** | `0.02` (`5`) | `0/5` | `0` | `0` | `5/5` |
| Evening | `scats` (`No`) | `42.67 ± 1.85` | `61.30` | `-18.63` | `251.0` | `100.85%` | `0.01` (`4`) | `0/5` | `0` | `0` | `5/5` |
| Evening | `fixed_time` (`No`) | `55.58 ± 0.91` | `69.83` | `-14.25` | `268.8` | `99.89%` | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Off-Peak | `actuated_dual_ring` (`No`) | **`12.10 ± 0.66`** | `16.16` | `-4.06` | **`85.4`** | `99.85%` | **`0.00` (`0`)** | `0/5` | `0` | `0` | **`5/5`** |
| Off-Peak | `max_pressure` (`12 s`, `No`) | `16.96 ± 0.79` | `21.02` | `-4.06` | `115.6` | `99.99%` | `0.00` (`0`) | `0/5` | `0` | `0` | `5/5` |
| Off-Peak | `scats` (`CD`) | `34.60 ± 2.49` | `43.14` | `-8.55` | `189.6` | **`100.36%`** | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Off-Peak | `coordinated_fixed_time` (`CD`) | `35.27 ± 0.47` | `43.50` | `-8.23` | `144.4` | `100.17%` | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Off-Peak | `fixed_time` (`No`) | `37.34 ± 3.29` | `72.42` | **`-35.08`** | `192.6` | `99.76%` | `0.01` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Off-Peak | `scats` (`No`) | `41.78 ± 1.95` | `52.89` | `-11.11` | `232.4` | `100.29%` | `0.01` (`1`) | `0/5` | `0` | `0` | `5/5` |
| Off-Peak | `coordinated_fixed_time` (`No`) | `48.40 ± 1.84` | `84.90` | **`-36.50`** | `229.8` | `100.01%` | `0.00` (`1`) | `0/5` | `0` | `0` | `5/5` |
| `25% Right` | `actuated_dual_ring` (`No`) | **`30.04 ± 0.91`** | `39.73` | **`-9.69`** | **`176.6`** | `99.71%` | **`0.00` (`0`)** | `0/5` | `0` | `0` | **`5/5`** |
| `25% Right` | `max_pressure` (`12 s`, `No`) | `32.23 ± 1.82` | `53.26` | `-21.03` | `182.8` | `99.83%` | `0.01` (`3`) | `0/5` | `0` | `0` | `5/5` |
| `25% Right` | `coordinated_fixed_time` (`CD`) | `34.75 ± 1.69` | `42.72` | `-7.98` | `248.6` | `99.78%` | `0.01` (`1`) | `0/5` | `0` | `0` | `5/5` |
| `25% Right` | `scats` (`CD`) | `38.04 ± 1.26` | `46.60` | `-8.56` | `212.6` | **`100.23%`** | `0.01` (`4`) | `0/5` | `0` | `0` | `5/5` |
| `25% Right` | `scats` (`No`) | `41.42 ± 1.64` | `58.89` | `-17.47` | `277.0` | **`100.31%`** | `0.01` (`3`) | `0/5` | `0` | `0` | `5/5` |
| `25% Right` | `coordinated_fixed_time` (`No`) | `52.91 ± 7.11` | `61.88` | `-8.97` | `806.8` | `98.89%` | `0.33` (`11`) | `0/5` | `0` | `0` | `5/5` |
| `25% Right` | `fixed_time` (`No`) | `68.30 ± 5.87` | `79.10` | `-10.80` | `798.6` | `98.62%` | `0.34` (`11`) | `0/5` | `0` | `0` | `5/5` |

* **Takeaways:** Every controller improves on **`5/5` seeds** (`140/140` layout runs clean: `0` collapsed, `0` teleports, `0` safety violations, `0` entry-backlog growth). Removing `15%` left turns from the signals drops `Actuated DR` wait by `~25%` across every scenario (`27.37 s` Morning, `27.62 s` Evening, `12.10 s` Off-Peak, `30.04 s` at `25% R`) and nearly eliminates `Max-Pressure (12s)`'s peak residual queues (`0.38/0.59 -> 0.01/0.02`, cutting MP peak delay by **`-25.9` to `-30.5 s`**). The `150 m` dedicated right-turn bays hold all `25%`-right-turn queues with zero straight-lane spillover (`Actuated ResQ = 0.00`, `SCATS CD ResQ = 0.01`).
* **Artifacts:** `network/layout_slip_right/` (`.net.xml`, `.tll.xml`, `settings.toml`, XMLs), `network/build_slip_right_layout.py`, `baselines/run_layout_study.py`, `tests/test_layout_slip_right.py`, `results/layout_slip_right_val/`.


---

## 2026-12-15 — Policy Decisions & Item 1: Quick Diagnosis of Why `stage_c1_dr` Lost to `actuated_dual_ring`

* **Decisions recorded in `AGENTS.md` (Section 13):**
  1. **Official champion:** `actuated_dual_ring` (`green_extension_s = 2.0 s`, `max_gap_s = 3.0 s`) — beats every other baseline and RL controller across all scenarios on calibrated drivers and is the only controller that survives `+35%` demand without collapsing (`0/5` collapsed).
  2. **Negative result recorded (`stage_c1_dr`):** Only `2/3` runs qualified (`64.53 s` M, `69.09 s` E, `30.53 s` O vs Actuated `37.30 / 37.05 / 16.16 s`, `~9.6 s` avg green); `seed 3000` failed qualification (`1/15` collapsed at `540k`) and is **not** resumed.
  3. **Best-case oracle note:** `fixed_time` and `coordinated_fixed_time` plans use exact per-scenario demand.
  4. **Benchmark scope:** `synthetic_3j` remains canonical; final candidates are also run on `layout_slip_right` and reported separately.

* **Diagnostic evidence (no new training — from `results/dual_ring_baselines_val/`, `results/stage_c1_dual_ring/`, plus 1-episode `morning seed 501` trace of `seed_1000/best_stage_c1_dr_ppo.zip` vs `actuated_dual_ring`):**
  1. **Short micro-chopped greens vs Actuated (`~9.6 s` vs `~13.3 s` peak average -> `+673–824 s/h` extra lost time):**
     * In peaks, `stage_c1_dr` averages `9.57 s` (Morning) / `9.56 s` (Evening) green across `1,189–1,244` picks/h vs `actuated_dual_ring`'s `13.33 s` / `13.28 s` across `881–884` picks/h.
     * Each extra start costs both intergreen lost time (`4,642–4,793 s` vs `3,969 s` corridor yellow+all-red in Morning — **`+11.2 to +13.7 min/h` wasted**) and calibrated start-up delay (`L1 ≈ 4.21 s` burned twice as often on short `8–9 s` greens). Off-Peak lost time jumps `+751 s/h` (`5,582 s` vs `4,831 s`).
  2. **Coarse `2 s` step + Pair-based action vs `1 s` independent Ring gap-out:**
     * At `delta_time = 2 s`, `C1` quantizes minor movements (`WB_R`, `NB_R`, `SB_R` `100.0%` even `8.00 s`; `WB_SL` `93.3%` even; `EB_R` `89.3%` even on `seed 501`) and cannot time a `3 s` gap-out (`2 s` jumps miss optimal `1 s` cutoffs — recall `3.0 vs 4.0 s` gap tuning alone was worth `3.19 s` overall wait!).
     * Picking discrete `P1..P8` pairs every `2 s` (`551` pair switches in `1,800` steps at `J1`, or 1 switch every `6.5 s`) entangles Ring 1 and Ring 2: chasing minor cross/right waits interrupts an ongoing heavy ring rather than letting the light ring gap out while the heavy side stays green.
  3. **What `C1` actually does at `J1` in the Morning (`seed 501` trace & `seed_1000/2000` 5-seed means):**
     * `J1` mean halted queue rises **`+51%`** (`17.64` cars vs Actuated's `11.68` cars; `J1 EB_SL` `7.09` vs `4.64`, `J1 SB_SL` `3.02` vs `1.21`).
     * Instead of letting `J1 EB_SL` drain the heavy eastbound platoon in `~41` long greens/h averaging **`39.05 s`** (`26.3` cars/green, `0` residual queue), `C1` chops `J1 EB_SL` into **`76.6–85` starts/h** averaging **`17.8–19.3 s`** (`seed 501`: `33/85` = **`38.8%` cut at `8–10 s`**, only `8/85` reaching `36–60 s` vs Actuated `23/41`).
     * Out of `85` `EB_SL` green endings on `J1 seed 501`, **`60` (`70.6%`) occurred while `EB_SL` still had halted cars or active calls inside `45 m`**: `C1` jumped prematurely to cross-road pairs **`35` times** (`22 × P5_NS_SL`, `8 × P6_NS_R`, `3 × P7_NB_ALL`, `2 × P8_SB_ALL`) and to opposing/right main pairs **`15` times** (`10 × P4_WB_ALL`, `5 × P2_EW_R`) — including cutting `EB_SL` at `t = 434 s` after just `8 s` with **`11` halted cars still queued** (`P6_NS_R`). Meanwhile `EB_R` (`82–85 × 8.5–9.0 s` vs Actuated `40.8 × 15.6 s`) and `WB_SL` (`72–73 × 8.1–8.4 s` vs `41 × 13.1 s`) are repeatedly started for `1.7–3.7` cars/green.
* **Implication for Items 2 & 3:** Fixed committed greens and greedy `2 s` step switching lose to `1 s` loop actuation because they either lose responsiveness or break platoons into `8–10 s` fragments under `L1 ≈ 4.21 s`. This motivates tuning Actuated Dual-Ring from a **cycle-level** corridor agent (`Stage D`) while keeping `1 s` loop actuation underneath.


---

## 2026-12-15 — Item 2: Committed-Green Countdown Test (`rule-based`, Validation Seeds `501..905`)

* **Design (`baselines/committed_green.py`, `config/settings.toml` `[baselines.committed_green]`):**
  * At each movement's `GREEN` start, counts currently queued/waiting cars in that movement (`sum(halted)` inside `committed_green`, with `4 s + 2 s * queued_cars`, clamped to `[8, 60]` s safety limits).
  * Holds green for the committed length (no mid-green extension; spillback gate after `8 s` `min_green` still active) so drivers can be shown an exact per-green countdown timer from second `0`.
  * Evaluated across `3 scenarios × 5 validation seeds × {No CD, CD}` (`30` runs) on `synthetic_3j` with `v2-calibrated` drivers and verified via `tests/test_committed_green.py` + `tests/test_actuated_dual_ring.py` (`7/7` tests OK).

* **Summary Results (`0/30` collapsed, `0` teleports, `0` safety violations):**

| Scenario | Controller (`CD?`) | Avg Wait (s) | Max Wait (s) | Throughput | ResQ mean (`max`) | Avg Green (s) | Cycle (s) | Lost Time (s/h) | Collapses |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Morning` | `committed_green` (`No`) | `49.28 ± 1.63` | `190.4` | `99.53%` | `0.004` (`1`) | `12.22` | `73.20` | `4156.8` | `0/5` |
| `Morning` | `committed_green` (`CD`) | `43.72 ± 2.21` | `182.4` | `99.66%` | `0.006` (`1`) | `11.88` | `70.76` | `4200.4` | `0/5` |
| `Evening` | `committed_green` (`No`) | `50.24 ± 1.63` | `204.4` | `99.98%` | `0.000` (`1`) | `12.33` | `74.28` | `4141.2` | `0/5` |
| `Evening` | `committed_green` (`CD`) | `45.31 ± 0.61` | `191.6` | `100.08%` | `0.002` (`1`) | `11.94` | `72.71` | `4199.6` | `0/5` |
| `Off-Peak` | `committed_green` (`No`) | `19.48 ± 0.95` | `111.6` | `99.96%` | `0.000` (`1`) | `8.27` | `49.55` | `4904.4` | `0/5` |
| `Off-Peak` | `committed_green` (`CD`) | `18.52 ± 0.40` | `100.2` | `99.82%` | `0.000` (`1`) | `8.26` | `49.92` | `4910.2` | `0/5` |

* **Paired Validation Comparisons (`results/committed_green_val/committed_green_paired_vs_baselines.csv`, 5 seeds each):**
  * **Countdown start-up benefit (`CD` minus `No CD`):** Morning **`-5.56 s` (`5/5` seeds)**, Evening **`-4.93 s` (`5/5` seeds)**, Off-Peak **`-0.96 s` (`4/5` seeds)**.
  * **vs `actuated_dual_ring` (`2.0/3.0`, `No CD`: `37.30 / 37.05 / 16.16 s`):**
    * `Committed-Green (No CD)` loses **`0/5`** everywhere (`+11.98 s` M, `+13.18 s` E, `+3.32 s` O).
    * Even WITH Bangkok countdown, `Committed-Green (CD)` still loses **`0/5`** in every scenario (`+6.42 s` M, `+8.26 s` E, `+2.36 s` O).
  * **vs `coordinated_fixed_time (CD)`:** Morning `+1.48 s` (`1/5`), Evening `+3.59 s` (`0/5`), Off-Peak **`-24.98 s` (`5/5`: `18.52 vs 43.50 s`)**.
  * **vs `scats (CD)`:** beats `SCATS (CD)` **`5/5` M (`-6.01 s`)**, `3/5` E (`-4.42 s`), **`5/5` O (`-24.62 s`)**.
  * **vs `max_pressure (12 s, No CD)`:** wins **`5/5` everywhere** (`-14.53 s` M, `-17.66 s` E, `-2.50 s` O).

* **Takeaways:** Pre-committing `4 + 2*q` works far better than fixed-time off-peak and clears initial queues completely (`ResQ ≈ 0.000–0.006`), and adding a countdown cuts peak wait by `~5.0–5.6 s`. Yet locking the green duration at second `0` misses vehicles arriving onto the back of the queue while the platoon is discharging (`avg green ~11.9 s` vs `Actuated` extending longer on live platoons), so live loop actuation (`No CD`) still beats `Committed-Green (CD)` on `5/5` seeds in every scenario. Next: **Item 3 (`Stage D`)** keeps `1 s` loop actuation underneath and learns cycle-level `max_green`, `gap`, pair order, and corridor offsets.
* **Artifacts:** `baselines/committed_green.py`, `baselines/actuated_dual_ring.py` (extracted hooks), `baselines/run_baselines.py` (`--committed-green-val`), `agents/watch_checkpoint.py`, `config/settings.toml`, `tests/test_committed_green.py`, `results/committed_green_val/`.


---

## 2026-12-15 — Item 3: Stage D Cycle-Level Corridor PPO Tuner Over `1 s` Actuated Dual-Ring (Validation Seeds `501..905`)

* **Architecture (`envs/stage_d_env.py`, `baselines/actuated_dual_ring.py` tuner hooks, `agents/train_stage_d.py`, `agents/eval_stage_d.py`, `config/settings.toml` `[training.stage_d]`):**
  * **One central corridor PPO agent** (`No CD`) decides once per cycle (`cycle_s in [50, 106] s`): per-movement `max_green` caps (`[12, 60]` SL, `[8, 60]` R — hard safety limits `8..60 s`, `4 s` Y, `2 s` AR, empty skipping, and `80%` spillback gate untouched in `1 s` `DualRingMovementKernel`), per-junction `max_gap_s in {2, 3, 4} s`, per-`(junction, barrier, ring)` pair ordering (`SL->R` vs `R->SL`), relative corridor offsets `rel_12, rel_23 in [-42, 42] s` (wrapped modulo phase-continuous `cycle_s`), and `coord_strength in [0, 1]`.
  * **Observation (`166-D`):** last-cycle served flows (`veh/h`), current halted queue, cycle-mean halted queue, green-end residual queue mean/max, and longest stopped wait per movement (`3 × 8 × 6 = 144`), plus `4` internal corridor link neighbor vectors (`density, moving, halted, downstream fullness = 16`), plus cycle/offset/pending/flow context (`6`).
  * **Reward (`cycle_wait_plus_fairness_plus_collapse`):** cycle time-averaged corridor wait + excess stopped wait `> 90 s` + collapse proxy (`entry backlog growth/pending`, `mean residual queue > 1.5`, `teleports`), with `TimeLimit.truncated = True` infinite-horizon bootstrapping (`gamma = 0.90`, `VecNormalize` reward normalization).
  * **Short test (`12,800` cycle steps, `5.38 min`):** `explained_variance = 0.905`, `macro_delta = +0.003` (`E = +0.053`, `O = -0.002`, `M = -0.040`), `0` teleports, `0` violations; Morning deterministic validation improved `38.26 -> 36.87 s`.
  * **Full training (`3` independent seeds × `51,200` cycle steps, `~22.3 min/run`, `10` `libsumo` workers):**
    * `seed 1000` (`21.52 min`, `3,096` eps, `EV = 0.946`, `macro_delta = +0.024`): selected **`stage_d_38400_steps`** (`29.21 s` val mean: `M = 35.85`, `E = 35.23`, `O = 16.57 s`, `0` tel/col/viol).
    * `seed 2000` (`22.12 min`, `3,156` eps, `EV = 0.955`, `macro_delta = +0.015`): selected **`stage_d_38400_steps`** (`29.84 s` val mean: `M = 35.91`, `E = 36.89`, `O = 16.73 s`, `0` tel/col/viol).
    * `seed 3000` (`23.33 min`, `3,252` eps, `EV = 0.948`, `macro_delta = +0.026`): selected **`stage_d_44800_steps`** (`29.30 s` val mean: `M = 35.75`, `E = 36.03`, `O = 16.12 s`, `0` tel/col/viol).

* **Nominal `synthetic_3j` Validation Results (`results/stage_d/`, `3/3` qualified runs, `45/45` episodes `0` collapsed, `0` teleports, `0` safety violations):**

| Scenario | Stage D (`mean ± std` runs) | Max Wait mean | ResQ (`max`) | Mean Gap (s) | vs `Actuated DR` (`No CD`, wins) | vs `Coord FT (CD)` (wins) | vs `SCATS (CD)` (wins) | vs `Max-Pressure 12s` (wins) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Morning` | **`35.84 ± 0.08 s`** | `180.6 s` | `0.000` (`3`) | `2.389` | **`-1.46 s` (`11/15`)** | **`-6.40 s` (`15/15`)** | **`-13.89 s` (`15/15`)** | **`-22.41 s` (`15/15`)** |
| `Evening` | **`36.05 ± 0.83 s`** | `189.0 s` | `0.000` (`3`) | `2.515` | **`-1.01 s` (`11/15`)** | **`-5.68 s` (`14/15`)** | **`-13.68 s` (`15/15`)** | **`-26.92 s` (`15/15`)** |
| `Off-Peak` | `16.47 ± 0.32 s` | `105.3 s` | `0.000` (`1`) | `2.890` | `+0.31 s` (`4/15`) | **`-27.03 s` (`15/15`)** | **`-26.67 s` (`15/15`)** | **`-4.54 s` (`15/15`)** |

  * Overall 3-scenario validation wait: **`29.22 / 29.84 / 29.30 s`** across the `3` runs vs `actuated_dual_ring` **`30.17 s`** (`3/3` trained runs beat champion overall).
  * **Honest parameter insight:** Stage D learned genuine regime adaptation (`mean_gap_s` tightens to **`2.39–2.52 s`** in peaks and **`2.26–2.30 s`** under `+20%/+35%` stress while relaxing to **`2.89 s`** off-peak, with `~21–23` coordinated cross force-offs/h in peaks vs `8.3` off-peak and `~52–53 s` max-green caps). Relative offsets stayed small (`-7.3` to `+6.7 s`) rather than converging onto full `±36 s` waves, and `~37.8` off-peak cross defers/h under `coord_strength ≈ 0.41` left slight `+0.31 s` off-peak drag vs pure uncoordinated Actuated DR.

* **Morning Corridor Stress Suite (`results/stage_d/stage_d_stress_paired_vs_refs.csv`, `75` runs, `0/75` collapsed, `0` violations):**

| Stress Case | Stage D Wait (s) | Col (`D`) | Tel (`D`) | vs `Actuated DR` (wins) | vs `Coord FT (CD)` (wins) | vs `SCATS (CD)` (wins) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `plus_20pct` | **`42.93 ± 1.23`** | `0/15` | `0` | **`-2.34 s` (`14/15`)** | **`-16.67 s` (`15/15`)** | **`-19.29 s` (`15/15`)** |
| `plus_35pct` | **`54.32 ± 6.14`** | `0/15` | `0` | **`-0.29 s` (`9/15`)** | **`-56.12 s` (`15/15`, ref `3` col)** | **`-50.85 s` (`15/15`, ref `3` col)** |
| `surge_15min` | **`43.04 ± 4.07`** | `0/15` | `0` | **`-1.39 s` (`9/15`)** | **`-21.26 s` (`15/15`)** | **`-30.28 s` (`15/15`)** |
| `right_25pct` | **`38.68 ± 1.86`** | `0/15` | `0` | **`-1.05 s` (`11/15`)** | **`-4.05 s` (`15/15`)** | **`-7.92 s` (`15/15`)** |
| `lane_blocked_15min` | **`68.48 ± 5.56`** | `0/15` | `40` (`2.67/run`) | **`-0.83 s` (`10/15`, ref `14`=`2.80/run`)** | **`-14.60 s` (`15/15`, ref `13`)** | **`-42.76 s` (`15/15`, ref `1` col `15` tel)** |

  * Only `Stage D` (`0/15`) and `actuated_dual_ring` (`0/5`) survived `+35%` demand without collapsing (`Max-Pressure` `5/5`, `Coord FT (CD)` `3/5`, `SCATS (CD)` `3/5` collapsed). On `lane_blocked_15min`, every controller incurred physical lane-closure teleports (`Stage D` `2.67/run` vs `Actuated` `2.80/run`).

* **Zero-Shot Slip-Lane + `150 m` Right-Bay Layout (reported separately, `results/stage_d/stage_d_layout_paired_vs_refs.csv`, `60/60` clean: `0` collapsed, `0` teleports, `0` violations):**
  * `Morning`: **`27.20 ± 1.08 s`** (`-0.17 s` vs `Actuated` `8/15`, `-4.46 s` vs `CFT CD` `15/15`, `-10.27 s` vs `SCATS CD` `15/15`).
  * `Evening`: **`27.31 ± 1.15 s`** (`-0.31 s` vs `Actuated` `10/15`, `-4.27 s` vs `CFT CD` `15/15`, `-12.38 s` vs `SCATS CD` `15/15`).
  * `Off-Peak`: `12.49 ± 0.58 s` (`+0.39 s` vs `Actuated` `6/15`, `-22.78 s` vs `CFT CD` `15/15`, `-22.11 s` vs `SCATS CD` `15/15`).
  * `25% Right`: **`29.89 ± 1.10 s`** (`-0.15 s` vs `Actuated` `8/15`, `-4.86 s` vs `CFT CD` `15/15`, `-8.15 s` vs `SCATS CD` `15/15`).

* **Test Verification & Artifacts:**
  * Full test suite: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> **`58/58` OK in `13.051 s`** (`0` skipped, `0` failures).
  * Headless watch verification: `watch_checkpoint.py --controller stage_d --train-seed 1000 --scenario morning --seed 501 --seconds 260 --no-gui` -> OK (`0` teleports).
  * **Artifacts:** `baselines/actuated_dual_ring.py` (tuner hooks), `envs/stage_d_env.py`, `agents/train_stage_d.py`, `agents/eval_stage_d.py`, `agents/watch_checkpoint.py`, `config/settings.toml`, `tests/test_stage_d.py`, `results/stage_d/` (`*.csv`, `*.png`, models excluded via `.gitignore`).

* **Owner Acceptance & Evaluation Caveats (recorded 2026-12-16):**
  * Stage D v1 is accepted as current best (`29.45 s` overall across `3/3` runs vs `actuated_dual_ring`'s `30.17 s`).
  * **Honest mechanism note:** Those gains came from per-junction parameter tuning (tighter peak `gap`, `max_green` bounds, and local cross force-offs); learned corridor offsets stayed near zero (`-7.3` to `+6.7 s`), so **no real green wave was learned** by Stage D v1.
  * **Selection vs Hold-Out caveat:** Validation seeds `[501, 602, 703, 804, 905]` were used for both checkpoint selection and reporting; the final hold-out test set (`[42, 101, 202, 303, 404]`) remains untouched and pending.

---

## 2026-12-16 — Item 1: Rule-Based Coordinated-Actuated Dual-Ring Baseline

* **What was built (`[baselines.coordinated_actuated]`):**
  * Added `baselines/coordinated_actuated.py` (`CoordinatedActuatedController(ActuatedDualRingController)`), registered in `baselines/run_baselines.py`, `baselines/run_stress_suite.py`, `agents/watch_checkpoint.py`, and `config/settings.toml`.
  * At the end of each corridor cycle, `CoordinatedActuatedController` recalculates:
    1. Common cycle length (`50–150 s`, bounded `step_scats_cycle` targeting `85–95%` busiest-movement DS).
    2. Explicit green-wave offsets `500 m / measured_speed_mps` (`compute_scats_offsets` with EMA speed measured on internal `EB_SL`/`WB_SL` corridor lanes, clamped `[8.0, 13.89] m/s`, favoring dominant direction when EB vs WB demand asymmetry `>= 1.25`, `coord_strength = 0.65`).
    3. SCATS proportional per-movement green limits (`compute_scats_splits`) applied as upper `mov_max_greens` caps inside `1 s` `ActuatedDualRingController`, so every movement can still gap out early or extend up to its coordinated split limit (with hard `80%` spillback gate and all Section 5 rules unchanged).

* **Validation Results (`results/coordinated_actuated_val/`, `15` runs, No-CD, `0` collapsed, `0` teleports, `0` violations):**

| Scenario | CA Wait (s) | MaxW (s) | ResQ | AvgG (s) | Cycle (s) | vs `Actuated DR` (wins) | vs `Stage D v1` (wins) | vs `Coord FT (CD)` (wins) | vs `SCATS (CD)` (wins) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Morning` | `41.44 ± 2.60` | `235.6` | `0.014` | `12.29` | `76.58` | `+4.14 s` (`1/5`) | `+5.60 s` (`0/15`) | **`-0.79 s` (`3/5`)** | **`-8.29 s` (`5/5`)** |
| `Evening` | `40.36 ± 1.82` | `228.6` | `0.008` | `12.50` | `77.63` | `+3.30 s` (`0/5`) | `+4.31 s` (`0/15`) | **`-1.37 s` (`3/5`)** | **`-9.37 s` (`5/5`)** |
| `Off-Peak` | `21.90 ± 2.03` | `115.4` | `0.006` | `8.12` | `50.69` | `+5.74 s` (`0/5`) | `+5.43 s` (`0/15`) | **`-21.60 s` (`5/5`)** | **`-21.24 s` (`5/5`)** |

* **Morning Stress Suite (`results/coordinated_actuated_val/coordinated_actuated_stress_paired.csv`, `25` runs, `0` violations):**

| Stress Case | CA Wait (s) | Col (`CA`) | Tel (`CA`) | vs `Actuated DR` (wins) | vs `Stage D v1` (wins) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `plus_20pct` | `49.72 ± 1.43` | `0/5` | `0` | `+4.44 s` (`0/5`) | `+6.78 s` (`0/5`) |
| `plus_35pct` | `59.56 ± 3.69` | `0/5` | `0` | `+4.95 s` (`1/5`) | `+5.24 s` (`0/5`) |
| `surge_15min` | `46.05 ± 2.41` | `0/5` | `0` | `+1.63 s` (`2/5`) | `+3.01 s` (`2/5`) |
| `right_25pct` | `44.37 ± 2.47` | `0/5` | `0` | `+4.64 s` (`0/5`) | `+5.69 s` (`0/5`) |
| `lane_blocked_15min` | `67.16 ± 8.29` | `0/5` | `13` (`2.6/run`) | `-2.15 s` (`0/5`, ref `14`) | `-1.32 s` (`0/5`, ref `40/15`) |

* **Diagnosis & Engineering Takeaway (why `Coordinated-Actuated` beats `SCATS (CD)`/`CFT (CD)` yet loses to free `Actuated DR`):**
  * **Beats all cycle-plan baselines (`15/15` vs `SCATS CD`, `11/15` vs `Coord FT CD`, and ONLY baseline besides free `Actuated DR` and `Stage D` to pass `+35%` demand with `0/5` collapses)** because empty skips and `1 s` gap-outs prevent wasted green on empty approaches.
  * **Why it loses `+3.3–5.7 s` to `Actuated DR`:** `compute_scats_splits` subtracts `4 × 6 s = 24 s` clearance across `4` phase groups and clamps minor/off-peak limits down near `8–9 s`. On `seed=501` (`morning/evening/offpeak`), that forced **`370 / 386 / 1099` premature `tuned_max_outs`** before natural gap-out (plus `18 / 11 / 0` coordination force-offs and `1 / 0 / 21` cross-street defers, with final cycle/speed `(88s, 11.27 m/s) / (106s, 11.39 m/s) / (56s, 11.99 m/s)`). This leaves clear headroom for **Stage D v2** (Item 3) to tune splits, gaps, cycle, and wave offset trims around this coordinated frame.
* **Verification:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> **`60/60` OK in `13.782 s`** (includes `tests/test_coordinated_actuated.py`).

---

## 2026-12-16 — Item 2: Dynamic 8 s Closing Countdown (Actuated, Coordinated-Actuated, Stage D v1)

* **What was built (`[startup_delay_study].dynamic_countdown_lock_s = 8`, `results/dynamic_countdown_val/`):**
  * Extended `ActuatedDualRingController` (`baselines/actuated_dual_ring.py`) and `SafeSumoEnvironment` (`envs/safe_env.py`) cleanly across `actuated_dual_ring`, `coordinated_actuated`, and `StageDCorridorEnv` (`baselines/run_dynamic_countdown.py`).
  * **Lock rule (`dynamic_countdown_s = 8`):** Actuated green runs completely freely until either (a) reaching `(cap_s - 8)` (locks the final `8 s` ending cleanly at `cap_s`, never past `60 s`) or (b) `gap-out` / `coord_force_off` (locks `end_at = min(cap_s, elapsed + 8)` and stops further extensions).
  * **Waiting-queue witness filter (`dynamic_countdown_only = True`):** Stopped front vehicles (`dist <= 45 m`, `speed < 1.5 m/s`, front `<= 5/lane`) only get the Bangkok `car_cd` launch effect if their waiting `RED` movement actually displayed an active closing countdown (all conflicting foes locked in `GREEN(locked) -> YELLOW -> ALL_RED`, next in barrier/ring order). Greens starting straight from `IDLE` (`41–404/h` depending on controller/scenario) or without stopped red witnesses get **`0` countdown boost**.

* **Validation Results (`[501..905]`, `150` new runs = `75` `dyn8_cd` + `75` `dyn8_nocd` ablation vs Stock; `0` collapsed, `0` teleports, `0` violations):**

| Controller | Variant | Morning Wait (s) | Evening Wait (s) | Off-Peak Wait (s) | Extra Lock Green (M/O s/h) | Limit Locks / Gap Locks (M) | Pure CD Effect (`dyn8_cd - dyn8_nocd` M/E/O) | vs Own Stock (`M/E/O`) | vs Stock `Actuated DR` (`M/E/O`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Actuated DR` | `Stock` | **`37.30 ± 2.15`** | **`37.05 ± 1.21`** | **`16.16 ± 0.88`** | `0 / 0` | `0 / 0` | `—` | `—` | `—` |
| `Actuated DR` | `Dyn 8s (No CD)` | `67.61 ± 6.27` | `65.75 ± 3.26` | `37.37 ± 1.77` | `4986 / 6205` | `21 / 623` | `—` | `+30.32 / +28.70 / +21.21 s` (`0/5`) | `+30.32 / +28.70 / +21.21 s` |
| `Actuated DR` | `Dyn 8s + Queue CD` | `66.04 ± 1.89` | `64.11 ± 5.71` | `36.99 ± 1.22` | `5171 / 6234` | `18 / 646` | `-1.57 / -1.65 / -0.38 s` | `+28.74 / +27.05 / +20.83 s` (`0/5`) | `+28.74 / +27.05 / +20.83 s` |
| `Coord-Actuated` | `Stock` | **`41.44 ± 2.60`** | **`40.36 ± 1.82`** | `21.90 ± 2.03` | `0 / 0` | `0 / 0` | `—` | `—` | `+4.14 / +3.30 / +5.74 s` |
| `Coord-Actuated` | `Dyn 8s (No CD)` | `54.09 ± 1.97` | `52.86 ± 2.47` | `24.01 ± 2.78` | `2264 / 350` | `584 / 283` | `—` | `+12.65 / +12.50 / +2.11 s` | `+16.80 / +15.80 / +7.85 s` |
| `Coord-Actuated` | `Dyn 8s + Queue CD` | `46.97 ± 1.82` | `47.59 ± 2.84` | **`19.64 ± 1.15`** | `1848 / 358` | `706 / 231` | **`-7.13 / -5.27 / -4.37 s`** (`15/15`) | `+5.53 / +7.23 /` **`-2.26 s`** (`0/5, 0/5,` **`4/5`**) | `+9.67 / +10.53 / +3.48 s` |
| `Stage D v1` | `Stock` | **`35.84 ± 1.87`** | **`36.05 ± 1.59`** | **`16.47 ± 0.96`** | `0 / 0` | `0 / 0` | `—` | `—` | **`-1.46 / -1.01 / +0.31 s`** |
| `Stage D v1` | `Dyn 8s (No CD)` | `65.61 ± 4.09` | `65.63 ± 2.81` | `36.53 ± 1.17` | `5174 / 6232` | `29 / 647` | `—` | `+29.77 / +29.58 / +20.06 s` (`0/15`) | `+28.31 / +28.58 / +20.37 s` |
| `Stage D v1` | `Dyn 8s + Queue CD` | `62.30 ± 3.17` | `63.94 ± 2.89` | `36.89 ± 1.69` | `5340 / 6265` | `27 / 668` | **`-3.31 / -1.69`** `/ +0.36 s` | `+26.46 / +27.89 / +20.42 s` (`0/15`) | `+25.00 / +26.88 / +20.73 s` |

* **Key Engineering Finding:**
  * **Gap-out tail cost dominates when caps are loose (`Actuated DR` & `Stage D`):** Almost every green ends via `gap-out` (`~646–783/h` vs `0–29` limit hits), so locking an extra `+8 s` after gap-out inflates average green (`13.3 -> 23.6 s`) and cycle (`~78 -> ~122 s`), costing **`+27–30 s`** while the waiting-queue `car_cd` launch saves only **`1.6–3.3 s`** in peaks (`+25–29 s` net worse than Stock).
  * **Tight split limits unlock strong net driver gains (`Coord-Actuated`):** Under tighter split limits (`706–1102` greens locking cleanly at `cap_s - 8` with zero extra tail), only `45–231` gap-out tails occurred, and the waiting-queue countdown improved waiting time by **`-4.37 to -7.13 s` (`15/15` seeds vs No-CD)** — even beating Stock `Coord-Actuated` in Off-Peak (**`19.64 vs 21.90 s`**, `4/5` seeds). Still, Stock No-Countdown `Actuated DR` and `Stage D` remain faster overall across all three scenarios.
* **Artifacts:** `envs/safe_env.py`, `baselines/actuated_dual_ring.py`, `baselines/coordinated_actuated.py`, `envs/stage_d_env.py`, `baselines/run_dynamic_countdown.py`, `config/settings.toml`, `network/layout_slip_right/settings.toml`, `tests/test_dynamic_countdown.py`, `results/dynamic_countdown_val/` (`dynamic_countdown_*.csv`, `dynamic_countdown_comparison.png`).
* **Verification:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> **`63/63` OK in `14.982 s`** (includes `tests/test_dynamic_countdown.py`).

---

## 2026-12-16 — Item 3: Stage D v2 (Cycle-Level Corridor AI Tuning Coordinated-Actuated)

* **Architecture (`[training.stage_d_v2]`, `envs/stage_d_env.py`, `baselines/coordinated_actuated.py`):**
  * Same central cycle-level corridor PPO algorithm (`51,200` cycle steps per run, `gamma = 0.90`, `TimeLimit.truncated = True`, `obs_dim = 171`, `act_dim = 43`), now tuning **Item 1's `CoordinatedActuatedController`** underneath (`1 s` loop resolution, all Section 5 safety rules unchanged).
  * At each cycle boundary, `CoordinatedActuatedController` supplies the online base plan `(C_base, splits_base, wave_lags_base = ±500 m / measured_speed_mps, coord_strength_base)` and `+5` base-plan summary features. PPO outputs normalized adjustments `[lo, splits_base, 60 s]` on movement caps, `{2, 3, 4} s` gaps, SL/R ring order, `C_base ± 24 s` (`[50, 150] s`), **`±20 s` trims around the speed-based wave lags**, and `[0, cs_base, 1]` coordination strength.
  * **Short test gate (`12,800` steps, `6.40 min`, `0` teleports, `0` violations):** Curve climbed (`macro_early = -1.060 -> macro_late = -1.040`, `macro_delta = +0.020`, `explained_variance = 0.928`), and quick deterministic validation (`6400`: `M=35.50 / E=36.61 / O=17.05 s`; `12800`: `M=35.43 / E=38.09 / O=16.01 s`) immediately preserved `±42–43 s` directional green waves -> proceeded cleanly to `3` full runs.

* **Training & Strict Checkpoint Selection (`results/stage_d_v2/stage_d_v2_seed_selection.csv`, `0` teleports, `0` collapsed, `0` violations on ALL 24 checkpoints):**
  * **Seed `1000` (`51,200` steps, `26.79 min`, `macro_delta = +0.038`):** selected **`stage_d_51200_steps`** — **`mean = 28.92 s`** (`M=34.34`, `E=36.09`, `O=16.34 s`).
  * **Seed `2000` (`51,200` steps, `27.00 min`, `macro_delta = +0.049`):** selected **`stage_d_51200_steps`** — **`mean = 28.80 s`** (`M=34.70`, `E=35.22`, `O=16.50 s`).
  * **Seed `3000` (`51,200` steps, `28.26 min`, `macro_delta = +0.065`):** selected **`stage_d_38400_steps`** — **`mean = 28.83 s`** (`M=34.70`, `E=35.25`, `O=16.53 s`).
  * **Overall 3-scenario validation wait (`3/3` qualified runs):** **`28.85 ± 0.06 s`** (`28.92 / 28.80 / 28.83 s`) vs Stage D v1 **`29.45 s`**, `Actuated DR` **`30.17 s`**, and rule-based `Coord-Actuated` **`34.57 s`**.

* **Nominal Validation (`[501..905]`, `stage_d_v2_val_across_runs_summary.csv` & `stage_d_v2_nominal_paired_vs_refs.csv`, `45` runs, `0` collapsed, `0` teleports, `0` violations):**

| Scenario | Stage D v2 Wait (s) | MaxW (s) | Rel Offsets (`12 / 23 s`) | Learned Params (`C / gap / SL / R / cs`) | vs `Actuated DR` (`wins`) | vs `Coord-Actuated` (`wins`) | vs `Stage D v1` (`wins`) | vs `Coord FT (CD)` (`wins`) | vs `SCATS (CD)` (`wins`) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `Morning` | **`34.58 ± 0.21`** | `184.2` | **`+43.05 / +44.00`** (`d=+0.04/+0.99`) | `121.7s / 2.48s / 41.0s / 30.9s / 0.56` | **`-2.72 s` (`13/15`)** | **`-6.86 s` (`15/15`)** | **`-1.26 s` (`11/15`)** | **`-7.65 s` (`15/15`)** | **`-15.15 s` (`15/15`)** |
| `Evening` | **`35.52 ± 0.50`** | `191.1` | **`-41.46 / -42.59`** (`d=+1.59/+0.45`) | `135.3s / 2.34s / 44.1s / 32.8s / 0.58` | **`-1.54 s` (`13/15`)** | **`-4.84 s` (`15/15`)** | **`-0.53 s` (`11/15`)** | **`-6.21 s` (`15/15`)** | **`-14.21 s` (`15/15`)** |
| `Off-Peak` | `16.45 ± 0.10` | `113.1` | **`+0.21 / +0.70`** (`d=+0.71/+1.20`) | `55.6s / 2.96s / 28.3s / 26.5s / 0.42` | `+0.29 s` (`4/15`) | **`-5.45 s` (`15/15`)** | `-0.02 s` (`8/15/1`) | **`-27.05 s` (`15/15`)** | **`-26.69 s` (`15/15`)** |

  * **Why Stage D v2 improved BOTH over Item 1 (`-4.8 to -6.9 s`) and over Stage D v1 (`-1.26 s` M / `-0.53 s` E):**
    1. **Eliminated split starvation:** Expanded `SL` caps from Item 1's tight splits to `41–44 s` in peaks (`28 s` off-peak), cutting premature `tuned_max_outs` from **`370 / 386 / 1099` down to `17.7 / 11.9 / 2.2`** per hour while preserving natural gap-outs (`964–1085/h`, `resq = 0.000`).
    2. **Real learned green wave + tight gap:** Kept the `500 m / ~11.6 m/s` directional offsets (`+43.1/+44.0 s` M, `-41.5/-42.6 s` E, with small `+0.0–1.6 s` advance trims) and tightened peak `gap` to `2.34–2.48 s` (vs `2.96 s` off-peak). Wait-time selection & evaluation both used `[501..905]`; final hold-out test `[42, 101, 202, 303, 404]` remains untouched.

* **Morning Stress Suite (`stage_d_v2_stress_paired_vs_refs.csv`, `75` runs, `0` violations, `0/75` collapsed):**

| Stress Case | Stage D v2 Wait (s) | Col (`D2`) | Tel (`D2`) | vs `Actuated DR` (`wins`) | vs `Coord-Actuated` (`wins`) | vs `Stage D v1` (`wins`) | vs `Coord FT (CD)` (`wins`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `plus_20pct` | `43.89 ± 1.41` | `0/15` | `0` | **`-1.38 s` (`12/15`)** | **`-5.83 s` (`15/15`)** | `+0.96 s` (`4/15`) | **`-15.72 s` (`15/15`)** |
| `plus_35pct` | **`52.54 ± 3.78`** | `0/15` | `0` | **`-2.07 s` (`12/15`)** | **`-7.02 s` (`15/15`)** | **`-1.78 s` (`9/15`)** | **`-57.90 s` (`15/15`, ref `3` col)** |
| `surge_15min` | **`40.98 ± 2.75`** | `0/15` | `0` | **`-3.45 s` (`13/15`)** | **`-5.07 s` (`14/15`)** | **`-2.06 s` (`12/15`)** | **`-23.32 s` (`15/15`)** |
| `right_25pct` | **`37.42 ± 1.88`** | `0/15` | `0` | **`-2.31 s` (`13/15`)** | **`-6.95 s` (`15/15`)** | **`-1.26 s` (`12/15`)** | **`-5.31 s` (`15/15`)** |
| `lane_blocked_15min` | **`63.46 ± 6.20`** | `0/15` | `38` (`2.53/run`) | **`-5.85 s` (`15/15`, ref `14`=`2.80`)** | **`-3.70 s` (`12/15`, ref `13`=`2.60`)** | **`-5.02 s` (`14/15`, ref `40`=`2.67`)** | **`-19.62 s` (`15/15`, ref `13`=`2.60`)** |

* **Separate Zero-Shot Slip-Lane + `150 m` Right-Bay Layout (`stage_d_v2_layout_paired_vs_refs.csv`, `60/60` clean: `0` collapsed, `0` teleports, `0` violations):**
  * `Morning`: **`26.65 ± 0.91 s`** (`-0.73 s` vs `Actuated` `12/15`, **`-0.56 s` vs `Stage D v1` `10/15`**, `-5.01 s` vs `CFT CD` `15/15`).
  * `Evening`: **`26.63 ± 1.02 s`** (`-0.99 s` vs `Actuated` `11/15`, **`-0.68 s` vs `Stage D v1` `10/15`**, `-4.94 s` vs `CFT CD` `15/15`).
  * `Off-Peak`: **`12.37 ± 0.48 s`** (`+0.28 s` vs `Actuated` `5/15`, **`-0.11 s` vs `Stage D v1` `10/15`**, `-22.90 s` vs `CFT CD` `15/15`).
  * `25% Right`: **`28.84 ± 1.06 s`** (`-1.20 s` vs `Actuated` `13/15`, **`-1.04 s` vs `Stage D v1` `13/15`**, `-5.90 s` vs `CFT CD` `15/15`).

* **Verification & Artifacts:**
  * Full test suite: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> **`65/65` OK in `15.791 s`** (`0` skipped, `0` failures).
  * Headless watch smoke: `agents/watch_checkpoint.py --controller stage_d_v2 --train-seed 2000 --scenario morning --seed 501 --seconds 260 --no-gui` -> **`sim_steps=260 | max_current_wait=66.0s | teleports=0`**.
  * **Artifacts:** `baselines/coordinated_actuated.py`, `envs/stage_d_env.py`, `agents/train_stage_d.py`, `agents/eval_stage_d.py`, `agents/watch_checkpoint.py`, `config/settings.toml`, `network/layout_slip_right/settings.toml`, `tests/test_stage_d.py`, `results/stage_d_v2/` (`*.csv`, `*.png`, models excluded via `.gitignore`).

---

## 2026-12-16 — Frozen Stage D v2 Final Hold-Out, Hack Checks & Robustness Audit

* **Frozen Controller (`results/final/frozen_stage_d_v2_seed2000_51200.zip`):** Selected strictly on validation seeds `[501..905]` from the 3 `Stage D v2` runs (no countdown). `seed 2000` (`stage_d_51200_steps`) achieved the lowest overall val wait (`28.80 s`, `M=34.70 / E=35.22 / O=16.50 s`, worst val `maxW=195.0 s`, `0/0/0`). Recorded negative results in `AGENTS.md`: rule-based `coordinated_actuated` lost to `actuated_dual_ring` while AI-tuned coordination won, and dynamic `8 s` closing countdown wasted tail green and is dropped for adaptive controllers.
* **Final Hold-Out Evaluation (`270` runs = `6` controllers × `3` scenarios × `15` seeds = `[42..404]` old-5 + `[111..999]` new-10, NO retraining):**
  * **Zero failures:** `0` teleports, `0` collapsed runs, and `0` safety violations across ALL `270/270` hold-out runs.
  * **`stage_d_v2` (Frozen `seed 2000`) vs `actuated_dual_ring` (15 seeds paired):**
    * `Morning`: **`34.23 ± 1.81 s`** vs `36.45 ± 1.45 s` (**`-2.22 ± 1.47 s`, `-6.09%`**, wins **`14/15`**: `5/5` old + `9/10` new), `maxW` `181.5 s` (`max 197.0 s`) vs `201.5 s` (`max 252.0 s`).
    * `Evening`: **`33.91 ± 1.90 s`** vs `36.36 ± 2.02 s` (**`-2.45 ± 1.79 s`, `-6.75%`**, wins **`14/15`**: `4/5` old + `10/10` new), `maxW` `179.7 s` (`max 212.0 s`) vs `191.9 s` (`max 231.0 s`).
    * `Off-Peak`: `16.02 ± 1.14 s` vs **`15.42 ± 1.16 s`** (`+0.61 ± 0.88 s`, `+3.93%`, wins `4/15`), `maxW` `97.6 s` vs `96.7 s`.
    * **Combined (45 runs):** **`28.05 s`** vs `29.41 s` (**`-1.36 s`, `-4.61%`**, wins `32/45` individual trials). Beats `coordinated_actuated` (`33.44 s`), `max_pressure` 12 s (`46.20 s`), oracle `coordinated_fixed_time` (`58.53 s`), and oracle `coordinated_fixed_time_cd` (`41.66 s`).
* **Hack Checks & Independent XML Verification (`stage_d_v2` vs `actuated_dual_ring`):**
  * **Internal links (`J1_to_J2..J3_to_J2`):** Lower internal queue means in every scenario (`2.405 / 2.390 / 0.422` vs `2.822 / 2.763 / 0.466` veh), worst internal fullness `21.91%` vs `25.81%`, **`0` ticks >80%**, and **`0` junction-box halted ticks (`0 s` stuck)** for both.
  * **End-of-horizon residual state (`t = 3900 s`):** `108.8 / 111.9 / 40.2` vehicles still in net (`stage_d_v2`) vs `112.9 / 116.2 / 40.7` (`actuated_dual_ring`), matching `tripinfo_unfinished_count`.
  * **Movement p95 / max waits:** Lower main (`EB_SL/WB_SL` p95 `43.7/44.0` vs `47.1/47.8 s`) and main right turns (`EB_R/WB_R` p95 `52.4/54.6` vs `59.1/57.7 s`), and lower corridor worst max wait (`212.0 s` vs `252.0 s`), trading modest increases on cross right turns (`NB_R/SB_R` p95 `72.5/73.0 s` vs `59.5/57.9 s`, max `176.0/146.0 s` vs `112.0/119.0 s`).
  * **Raw XML check (`agents/verify_tripinfo.py`):** Independently verified **270/270** raw SUMO `.xml` files against `results/final/final_holdout_runs.csv` (`max|d_wait| = 0.0050 s`, `max|d_travel| = 0.0050 s`, `max|d_maxW| = 0.0000 s`).
* **Real-World Robustness (45 runs/condition, no retraining):**
  * **Sensor noise (`±20%` counts, `±30%` waits, `10%` invisible cars):** `stage_d_v2_noisy` still beat `actuated_dual_ring_noisy` overall (`29.39 s` vs `30.80 s`, `-1.41 s`; Morning `14/15`, Evening `13/15`, Off-Peak `6/15`) and matched clean `actuated_dual_ring` (`29.41 s`, `-0.02 s`). Crucially, persistent `10%` vehicle invisibility caused lone invisible minor-lane vehicles to miss call detection > 300 s and teleport in **both** noisy controllers (`108` vs `127` teleports), showing real deployments need recall/redundant detection when individual cars can drop out completely.
  * **10-min AI outage (`t = 1500..2100 s`):** Immediate fallback to plain `actuated_dual_ring` ran cleanly for `600 s` per episode (`0` crashes, `0` violations, `0` teleports) and **still beat clean `actuated_dual_ring`** (`34.84 / 34.66 / 15.81 s`, overall `28.44 s` vs `29.41 s`).
* **Artifacts:** `envs/sensor_noise.py`, `agents/verify_tripinfo.py`, `agents/run_final_eval.py`, `tests/test_final_robustness.py`, `results/final/FINAL_RESULTS.md`, `results/final/final_comparison.png`, `results/final/*.csv`, `demand/final_test/*.rou.xml`.

---

## 2026-12-16 (Follow-Up) — 120 s Safety Recall Fix for Invisible Vehicles

* **Rule Added (`safety_recall_interval_s = 120` in `config/settings.toml` and `AGENTS.md` Rule 8):** Applied identically in `ActuatedDualRingController` (`actuated_dual_ring` and frozen `stage_d_v2`, no retraining). Every movement receives at least `min_green` (`8 s`) once it goes `120 s` without GREEN, even with zero detected vehicles (still subject to hard `80%` spillback protection).
* **10% Invisible Cars + Sensor Noise (`90` runs + `90` prior comparison, `recall_paired.csv`):**
  * **Teleports reduced to `0`:** `stage_d_v2` dropped from **`108 -> 0`** teleports across all `45` noisy runs (max wait mean `368.0 -> 202.0 s`, worst `634.0 -> 255.0 s`), and `actuated_dual_ring` dropped from **`127 -> 0`** teleports (`380.6 -> 213.0 s`, worst `602.0 -> 286.0 s`), with `0` collapses and `0` safety violations.
  * **Noisy head-to-head with recall (`stage_d_v2_noisy_recall` vs `actuated_dual_ring_noisy_recall`):** **`35.09 s` vs `35.95 s`** (`-0.86 s`, **`32/45`** wins — Morning `9/15` `-0.45 s`, Evening `14/15` `-1.92 s`, Off-Peak `9/15` `-0.22 s`).
* **Cost in Normal Hold-Out Traffic (`90` clean runs, paired on all 15 hold-out seeds):**
  * `actuated_dual_ring`: `29.41 -> 35.33 s` (**`+5.91 s`, `+20.11%`** overall; Morning `+4.88 s` / `+13.38%`, Evening `+5.56 s` / `+15.29%`, Off-Peak `+7.31 s` / `+47.39%`; `130.5` recall triggers/h).
  * `stage_d_v2`: `28.05 -> 33.91 s` (**`+5.86 s`, `+20.88%`** overall; Morning `+5.19 s` / `+15.17%`, Evening `+5.20 s` / `+15.33%`, Off-Peak `+7.18 s` / `+44.81%`; `130.0` recall triggers/h).
  * **Head-to-head in normal traffic with 120 s recall (`stage_d_v2_recall` vs `actuated_dual_ring_recall`):** Frozen **`Stage D v2` STILL wins** **`33.91 s` vs `35.33 s` (`-1.41 s`, `-4.00%`**, **`32/45`** wins — Morning `12/15` `-1.91 s`, Evening `14/15` `-2.81 s`, Off-Peak `6/15` `+0.48 s`, `0` teleports/violations/collapses).
* **Raw XML Audit & Unit Tests:** Verified all `180/180` recall `.xml` tripinfo files (`max|d_wait| = 0.0049 s`), and verified all unit tests including 100%-invisible-car recall tests (`tests/test_final_robustness.py`).

---

## 2026-12-17 — Smarter Safety Recall Options Comparison (A vs B vs C) & Default Update

* **Goal:** Replace expensive blind `120 s` recall (`+20.1% / +20.9%` wait cost, `~130` empty recalls/h) with an option hitting **`0` teleports** under `10%` stopbar invisibility and **`< 3%` normal-traffic cost** across both `actuated_dual_ring` and frozen `stage_d_v2` (no retraining). Evaluated all options across the full **15 hold-out seeds × 3 scenarios** (`720` additional runs, all raw XMLs verified cleanly via `verify_tripinfo.py`, `max|d_wait| = 0.0049 s`):
  * **Option A (`accounting`, selected default in `config/settings.toml`):** Tracks upstream/downstream approach vehicle counts (`100 m` zone via independent loop pulses with `±20%` count error) and recalls a movement only when stopbar presence sensors show `0` cars while unaccounted vehicles remain `> 60 s` (guarded by `not _raw_call` and monotonic tick clock).
    * **Result:** **`0` teleports** on both `actuated_dual_ring` (`45/45` noisy) and `stage_d_v2` (`45/45` noisy), worst noisy `maxW = 273.0 / 245.0 s`, only `21.9 / 22.9` noisy recalls/h, and **`+0.00%` (`0.00 s`) normal hold-out cost (`0.00` triggers/h)** on both controllers. Under 10% stopbar invisibility + noise, frozen `stage_d_v2` beat `actuated_dual_ring` **`25/45` runs overall (`29.18` vs `29.78 s`, Morning `10/15` `-1.13 s`, Evening `12/15` `-1.39 s`, Off-Peak `3/15` `+0.72 s`)**.
  * **Option B (`detector_health`, `180 s` zero-detection + `>= 15` busy sibling vehicles):** Failed teleport check (**`3` teleports** on `actuated_dual_ring`, **`7` teleports** on `stage_d_v2`) because stray visible vehicles travelling along a `~485 m` approach reset the silence timer while an invisible car waited at the stopbar, and cost **`+8.30% / +8.44%`** in clean traffic (`~53` triggers/h on normal quiet minor lanes).
  * **Option C (`blind_probe` `180 s` / `240 s`, terminating immediately when no motion occurs once hard Safety Rule 4 `min_green = 8 s` is met):** Eliminated teleports (**`0 / 0`**), but missed the `< 3%` normal-cost target on both intervals (`180 s`: **`+10.88% / +10.62%`**, `~68/h`; `240 s`: **`+5.23% / +6.54%`**, `~39/h`, worst noisy wait reaching `514 s` on `Stage D v2`).
* **Default Switched (`mode = "accounting"` in `config/settings.toml` & `network/layout_slip_right/settings.toml`, documented in `AGENTS.md` Rule 8):** Empty minor arms stay 100% skipped in clean traffic (`0.00/h` overhead) while unseen vehicles caught between upstream/downstream loop counts are rescued after `60 s` with `0` teleports. *Honest note:* Option A requires upstream/downstream loop counts independent of stopbar presence failure (`accounting_upstream_independent = true`); if both sensors drop the exact same 10% of cars, invisible cars cannot be counted entering.

---

## 2026-12-20 — Goal 1 Fresh Seed Set ("final-final seeds")

* **15 brand-new never-used seeds (generated strictly for final-final Goal 1 locking, NEVER used for tuning):**
  `[410113, 415217, 420319, 425429, 430531, 435641, 440759, 445867, 450977, 456083, 461191, 466301, 471419, 476527, 481639]`
* **Disjointness proof:** Word-boundary `git grep -E` and full workspace scan across `.log/.txt/.md/.toml/.py/.csv/.json` and all filenames returned **0 hits** for all 15 seeds, their `seed + 10000` sensor-noise seeds (`420113..491639`), and their `seed + 99001` surge seeds (`509114..580640`). They are also strictly disjoint from prior eval/val/test seeds (`42..999`), `rl_vec_env.py` training seeds (`1,000..~94,000`), and `stage_d_env.py` training seeds (`1,000,000..~3,010,000`).

### Goal 1 Final-Final Results (15 Never-Used Seeds, Option A Default, Tag `v3-final-candidate`)

* **Clean hold-out (`45` runs/ctrl, `0` tel/col/viol, `0.00/h` recalls):** `stage_d_v2` **`27.99 s`** vs `actuated_dual_ring` `29.16 s` (**`-1.17 s`**, **`-4.00%`**, wins **`30/45`** — M `14/15` `-1.66 s`, E `12/15` `-2.09 s`, O `4/15` `+0.26 s`).
* **Independent-upstream sensor noise (`10%` stop-bar blind, Option A):** **`29.24 s`** vs `30.04 s` (**`-0.80 s`**, **`-2.67%`**, wins **`27/45`**, **`0` teleports**, `21.47 / 21.31` recalls/h).
* **10-min AI outage (`t = 1500..2100 s`):** **`28.20 s`** vs clean actuated `29.16 s` (**`-0.96 s`**, **`30/45`** wins, **`0` teleports**); vs clean `stage_d_v2` `+0.21 s` (`+0.73%`).
* **Stress suite (morning, 15 fresh seeds):** Stage D v2 wins all 5 (`+20%`: `-5.56%`, `12/15`, `0` tel; `+35%`: `-4.09%`, `10/15`, `0` tel; `15m surge`: `-6.64%`, `14/15`, `0` tel; `25% right`: `-6.07%`, `14/15`, `0` tel; `15m lane block`: `-9.88%`, `11/15`, **`32` vs `40` physical-blockage teleports**, mostly `S1_to_J1_0` / `NB_SL`: `48`).
* **Correlated 10% failure (both stop-bar AND upstream blind to same cars):** Option A fires **`0.00/h`** and **fails completely** (`stage_d_v2`: **`120`** vs `116` no-recall; `actuated`: **`150`** vs `122` no-recall; `98.5%` on right turns, `74.8%` on `NB_R/SB_R`). NOT fixed silently; 3 options proposed in `results/final/FINAL_RESULTS.md` Section 7.4.
* **Independent XML check:** `555/555` raw SUMO `tripinfo.xml` files verified (`exact_match = True`, `max|d_wait| = 0.0050 s`, `max|d_travel| = 0.0050 s`, `max|d_maxW| = 0.0000 s`).
* **Frozen bundle & SHA-256:** `results/final_goal1/v3_final_candidate_bundle.zip` (`9fc29ae97e76436c59b6d4caf157886fabdf900e4d4c9229c0ff7dbd120c32cd`); hashes recorded in `results/final_goal1/SHA256SUMS.txt`.

---

## 2026-12-20 — Goal 1b (150 vs 122 Diagnosis, Targeted Backstop, 95% CIs & Peak-Only AI)

* **`150 vs 122` diagnosis:** NOT a recall logic bug (both fired `0` recalls). Proved bit-for-bit on 5 extreme seeds that `SensorFeed`'s shared RNG + early upstream `is_visible()` calls in Option A flipped which random 10% of cars became invisible (teleport correlation on `stage_d_v2` `r = 0.0602`). With hash-based order-independent visibility + isolated accounting RNG, `no_recall` and `opt_a` matched identically on all 5 seeds (`IDENTICAL=True`).
* **Targeted Layer-2 probe backstop (`720` runs, all raw XMLs verified `max|d_wait| = 0.0050 s`, `min_green = 8 s` kept unchanged):**
  * `r_only_180`: `0` (Act) / `3` (SD) correlated tel, **`+11.89% / +11.09%`** clean cost (`65.4 / 64.9/h`); all 3 remaining tel on `NB_SL`.
  * `r_only_240`: `2` (Act) / `1` (SD) correlated tel, **`+7.97% / +7.34%`** clean cost (`38.2 / 38.5/h`); all 3 remaining tel on `NB_SL`/`SB_SL`.
  * **`minor6_180`**: **`0 / 0` correlated tel** (worst max wait `328 / 289 s`), **`+11.81% / +10.92%`** clean cost (`67.9 / 66.9/h`; `97.0%` of firings on right turns, `3.1%` on `NB_SL`/`SB_SL`).
  * `minor6_240`: `1 / 1` correlated tel (`J1 SB_R`, `J3 NB_SL`), **`+7.82% / +7.25%`** clean cost (`38.7 / 38.8/h`).
  * **Conclusion:** Default left unchanged (`mode = "accounting"`, no Layer-2 backstop enabled). Periodic backstops cannot hit `< 3%` normal cost while keeping hard `min_green = 8 s`, because sparse right turns drive `97%` of all firings.
* **Paired 95% CIs & Peak-Only AI (same 15 fresh seeds):**
  * Clean ALL (45): **`-1.17 s [-1.68, -0.65]`** (`-4.00% [-5.76, -2.24%]`); Peaks-only (30): `-1.88 s [-2.49, -1.26]` (`-5.22%`).
  * Noisy Opt A ALL (45): **`-0.80 s [-1.30, -0.30]`** (`-2.67% [-4.34, -1.01%]`); off-peak significantly slower (`+0.60 s [+0.17, +1.03]`).
  * **Peak-only AI (plain actuated off-peak):** Clean **`-1.25 s [-1.73, -0.77]`** (`-4.29%`, `-0.09 s` vs all-AI); Noisy Opt A **`-1.00 s [-1.44, -0.57]`** (`-3.34%`, `-0.20 s [-0.36, -0.04]` vs all-AI).

---

## 2026-12-21 — Full Run Seed Hygiene (Chandigarh 3×2 Grid: Stages 2b, 3, 4)

Verified via `git grep -E` and full workspace filename scan (`0` hits in repo, logs, CSVs, and demand dirs):
- **Stage 2b val (5 seeds, used ONLY for FT sweep & checkpoint selection):** `[710113, 712217, 714319, 716429, 718531]`
- **Stage 2b shared-policy train starts (3 seeds):** `[720000, 730000, 740000]`
- **Stage 2b test (15 seeds, used ONCE then burned for Gate A):** `[750113, 752217, 754319, 756429, 758531, 760643, 762757, 764863, 766979, 769091, 771203, 773317, 775429, 777541, 779657]`
- **Stage 3 robustness val (5 seeds, used ONLY for safety-layer tuning):** `[810113, 812217, 814319, 816429, 818531]`
- **Stage 3 robustness test (10 seeds, used for Stage 3 report / Gate B):** `[820113, 822217, 824319, 826429, 828531, 830643, 832757, 834863, 836979, 839091]`
- **Stage 4 final hold-out (15 seeds, untouched until Stage 4, used ONCE then burned):** `[910113, 912217, 914319, 916429, 918531, 920643, 922757, 924863, 926979, 929091, 931203, 933317, 935429, 937541, 939657]`
- **Burned Stage 2 eval seeds (never reused for tuning/claims):** `[660119..679109]`
- **Untouched canonical `synthetic_3j` test/hold-out seeds:** `[42..404]`, `[111..999]`, `[410113..481639]`.

