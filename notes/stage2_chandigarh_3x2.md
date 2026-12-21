# Stage 2 — Baselines, Frozen Zero-Shot & Retuned Stage D (Chandigarh-Style 3×2 Grid)

> **Claim label:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*
> **Safety rules unchanged:** `yellow 4 s`, `all-red 2 s`, `min_green 8 s`, `max_green 60 s`, `skip_empty`, `spillback 0.80`, Option A vehicle-accounting recall. Any `collision > 0`, `teleport > 0`, `safety_violation > 0`, or `collapsed` disqualifies a run.

---

## 1. Why the Stage 1 Uniform Test Wait Was `58.92 s`

- **Signal plan used:** Static `safe_4p` embedded in `network/chandigarh_3x2/chandigarh_3x2.tll.xml` (all 6 junctions `offset = 0`, cycle **`87 s`**):
  - `P1` (Arterial straight+left): `25 s` green + `4 s` Y + `2 s` AR = `31 s`
  - `P2` (Arterial right): `10 s` green + `4 s` Y + `2 s` AR = `16 s`
  - `P3` (Cross straight+left): `18 s` green + `4 s` Y + `2 s` AR = `24 s`
  - `P4` (Cross right): `10 s` green + `4 s` Y + `2 s` AR = `16 s`
- **Why wait averaged `58.92 s`:**
  1. `58.92 s` is **whole-trip wait across ~2–4 junctions** (`avg RouteLength = 1,546.4 m`), not one signal (~`20–25 s` per junction).
  2. **`24 / 87 s` (`27.6%`)** is pure yellow+all-red clearance, with **`offset = 0`** (no green wave).
  3. Right turns only got `10 s / 87 s`, so right-turners waited up to `77 s` per signal (and briefly blocked shared lanes behind them).
  4. Heavy vehicles (`5%` buses, `5%` trucks) have slow start-up (`accel = 0.60–0.65 m/s²`, `startupDelay = 0.80 s`).

---

## 2. Locked Demand (Selected BEFORE Any AI Run)

See full sweep & justification in [stage2_demand_lock.md](stage2_demand_lock.md):
- **`morning` (`ASSUMPTION`: heavy NW):** `825 / 300 / 165 vph` (`3,240 vph` total; `v/c = 0.79` Dakshin SL, `0.82` Dakshin R, `0.77` Udyog SL)
- **`evening` (`ASSUMPTION`: heavy SE):** `300 / 825 / 165 vph` (`3,240 vph` total)
- **`offpeak` (`40.0%` of total peak):** `225 / 225 / 66 vph` (`1,296 vph` total)

---

## 3. Code Changes for 6 Junctions & Up to 4 Neighbours

*Existing canonical `synthetic_3j` files (`envs/safe_env.py`, `baselines/actuated_dual_ring.py`, etc.) were left **untouched** so all 71 prior tests remain intact.*

- **[envs/grid_3x2_env.py](../envs/grid_3x2_env.py)** *(new)*:
  - Parses exact per-junction `linkIndex` groups, SUMO `<request foes="...">` bitstrings, lane lengths, and downstream edges for all 6 junctions (`D1–D3`, `U1–U3`).
  - Explicit 4-neighbour grid adjacency `GRID_NEIGHBOURS` (`NW, SE, SW, NE`; missing neighbours `None`).
  - `GridDualRingKernel` (all 8 hard safety rules + intent-aware detection on shared straight+right lanes).
  - `GridSafetyAuditor` checking every tick on all 6 junctions (pairwise foes, right-vs-oncoming-straight, yellow/all-red/min/max green).
  - **Collision tracking added** (`traci.simulation.getCollidingVehiclesNumber()`): `disqualified = (teleports > 0 or collisions > 0 or safety_violations > 0 or collapsed)`.
  - Controllers: `FixedTimeGridController` (Webster per scenario), `ActuatedGridController`, `CoordinatedActuatedGridController`.
- **[envs/stage_d_grid_env.py](../envs/stage_d_grid_env.py)** *(new)*:
  - `StageDGridEnv` & `StageDGridVecEnv`: central 6-junction cycle-level PPO (`357-D` obs covering all 6 junctions × 8 movements + all `14` directed grid links across `NW/SE/SW/NE` + cycle/plan stats; `85-D` action including `5` offset trims relative to `D1`). Reward adds explicit **collision penalty** (`w_col = 50`).
  - `evaluate_grid_ppo_episode(..., mode="zeroshot_frozen_v2")`: maps `Dakshin (D1,D2,D3)` and `Udyog (U1,U2,U3)` as two parallel 3-junction corridors into the **unchanged** frozen `Stage D v2` checkpoint (`171-D` obs → `43-D` action).
- **[agents/train_stage_d_grid.py](../agents/train_stage_d_grid.py)** *(new)*: Trains 3 independent PPO seeds (`[620000, 630000, 640000]`, `25,600` cycle steps each) with strict validation checkpoint selection (`0` tel, `0` col, `0` viol, `0` collapses).
- **[agents/run_grid_stage2.py](../agents/run_grid_stage2.py)** *(new)*: Runs no-AI demand sweep, actuated tuning, baseline + frozen zero-shot + retuned Stage D evaluation, paired tables, and chart.
- **[tests/test_chandigarh_3x2.py](../tests/test_chandigarh_3x2.py)** *(new, 4 tests)*: Verifies all 6 junctions have zero conflicting green links in all 8 dual-ring pairs, verifies right-turn vs oncoming-straight conflicts on rotated left-hand OSM geometry, verifies 4-neighbour symmetry, and runs live SUMO checks on `Fixed-Time`, `Actuated`, and `Coordinated-Actuated`.

---

## 4. Actuated Retuning (5 Validation Seeds `[650113..658531]`)

`12` `(ext, gap)` combos × `15` val episodes = `180` runs (`0` teleports, `0` collisions, `0` violations, `0` collapses everywhere).
- All `gap ∈ {2.5, 3.0} s` tied identically at **`65.44 s`** (`M = 86.42 s`) because the `1 s` integer tick clock rounds both to `3` idle ticks.
- All `gap = 3.5 s` scored slower at **`67.46 s`** (`M = 89.69 s`). Selected `ext = 1.5 s, gap = 2.5 s` (equivalent to `ext = 2.0 s, gap = 3.0 s` on `1 s` ticks).

---

## 5. Stage 2 Training & Validation Selection (3 Seeds)

| Train Seed | Best Qualified Checkpoint | Val Overall (s) | Val M / E / O (s) | Worst MaxW (s) | Tel / Col / Viol / Collapsed | Train Time |
|---:|---|---:|---|---:|---|---:|
| `620000` | `stage_d_grid_12800_steps` *(25.6k rejected: 3 collapses)* | 62.96 | `79.78 / 83.14 / 25.95` | 650.0 | `0 / 0 / 0 / 0` | 34.6 min |
| **`630000`** | **`stage_d_grid_25600_steps`** *(12.8k rejected: 5 collapses)* | **57.72** | **`75.35 / 72.14 / 25.66`** | **442.0** | `0 / 0 / 0 / 0` | 35.1 min |
| `640000` | `stage_d_grid_25600_steps` *(12.8k rejected: 1 collapse)* | 61.00 | `87.39 / 69.79 / 25.84` | 805.0 | `0 / 0 / 0 / 0` | 33.8 min |

*All `3/3` runs qualified and beat retuned `actuated_dual_ring` (`65.44 s`) on validation.*

---

## 6. Stage 2 Evaluation Results (`10` Brand-New Eval Seeds `[660119..679109]` × `3` Scenarios = `210` Runs)

**Zero teleports, zero collisions, and zero safety violations across all `210` runs.**

| Controller | Morning (s) | Evening (s) | Off-Peak (s) | Overall (s) | Paired vs Actuated (`Δ`, `%`, Wins) | Collapsed (of 30) | Tel / Col / Viol |
|---|---:|---:|---:|---:|---|---:|---|
| `fixed_time_webster` | 149.00 | 147.73 | 62.61 | 119.78 | +56.31 s (+88.72%, 0/30) | **20/30** (10M, 10E) | 0 / 0 / 0 |
| `coordinated_actuated` | 120.47 | 111.25 | 28.28 | 86.67 | +23.20 s (+36.55%, 2/30) | **10/30** (5M, 5E) | 0 / 0 / 0 |
| `actuated_dual_ring` *(retuned)* | 84.45 | 79.40 | 26.56 | 63.47 | baseline | **2/30** (1M, 1E) | 0 / 0 / 0 |
| **`frozen_stage_d_v2_zeroshot`** *(unchanged)* | 79.00 | **72.32** | **25.65** | **58.99** | **-4.48 s (-7.06%, 22/30)** | **4/30** (3M, 1E) | 0 / 0 / 0 |
| `retuned_stage_d_s620000` *(12.8k)* | 94.88 | 83.82 | 26.30 | 68.33 | +4.86 s (+7.66%, 15/30) | **5/30** (3M, 2E) | 0 / 0 / 0 |
| **`retuned_stage_d_s630000`** *(25.6k)* | **72.56** | 82.41 | 26.10 | **60.35** | **-3.11 s (-4.91%, 21/30)** | **2/30** (0M, 2E) | 0 / 0 / 0 |
| `retuned_stage_d_s640000` *(25.6k)* | 95.73 | 81.11 | 26.50 | 67.78 | +4.31 s (+6.79%, 17/30) | **3/30** (2M, 1E) | 0 / 0 / 0 |

### Honest Takeaways (No Sugarcoating)
1. **Frozen `Stage D v2` zero-shot surprised us on wait:** Applied in parallel across `Dakshin (D1–D3)` and `Udyog (U1–U3)` with zero retraining, it hit **`58.99 s`** (`-7.06%`, `22/30` wins) — **beating all 3 retuned 6-junction PPO seeds on average wait!** However, it had **`4/30` collapses** (`pending_end = 30–45`), worse than `actuated`'s `2/30`.
2. **Retuned joint 6-junction PPO showed high run-to-run variance:** Mean across all 3 seeds is **`65.49 ± 4.46 s`** (slightly *worse* than `actuated` `63.47 s`), because a joint **`357-D → 85-D`** policy over only `25,600` cycle steps (~`1,700` episodes) is very sample-hungry. The val-selected winner **`s630000`** reached **`60.35 s`** (`-4.91%`, `21/30` wins, `0/10` morning collapses, `2/30` total matching actuated), while `s620000` (`68.33 s`) and `s640000` (`67.78 s`) lagged in morning peak.
3. **Rule-based `coordinated_actuated` lost badly again** (`+36.55%`, `10/30` collapses) — confirming fixed green-wave rules hurt mixed/skewed demand on this grid too.
4. **Collapse root cause:** Every collapse on `actuated`, `frozen_v2_zeroshot`, and `retuned_stage_d` was `pending_end > 25` entry backlog growth on the tough `10` eval seeds (throughput remained `96–98%`), NOT teleports or collisions (`0 / 0`).
5. **Chart:** [stage2_comparison.png](../results/chandigarh_3x2/stage2_comparison.png).
