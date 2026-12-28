# GridSmith-RL Explainer (Interview & Technical Reader Guide)

> **CLAIM LABEL:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

This document explains every part of the RL system in plain English, with exact **file and line pointers** so the project owner can walk through and defend every design choice honestly.

---

## 1. Why Cycle-Level RL (and Not Direct Green/Red Switching)?

Earlier experiments trained PPO to switch phases directly every `2–5 s` (`Stage C1 dual-ring`, recorded as a negative result: `~27–32 s` worse than actuated dual-ring in peaks, chopping greens down to `~9.6 s` average because calibrated drivers take `L1 ≈ 4.21 s` to start moving).

In the **Chandigarh 3×2 grid (`v4`)** and **6 roundabouts (`v5`)**, PPO sits **outside** the 1-second loop detector controller and acts **once per corridor cycle** (~`56–150 s`). It tunes targets (max-green caps, gap time, phase order, cycle length, offsets, coordination strength), while a deterministic 1 Hz controller and safety shield handle every tick.

- **Crossings env:** [envs/stage_d_shared_env.py](file:///d:/Traffic_Management/envs/stage_d_shared_env.py#L1-L24)
- **Roundabouts env:** [envs/rb6_shared_env.py](file:///d:/Traffic_Management/envs/rb6_shared_env.py#L1-L22)

---

## 2. State Space (What the Agent Sees)

### Crossings — Parameter-Shared (`104-D` per junction, clipped to `[-2.5, 2.5]`)
Defined at [envs/stage_d_shared_env.py](file:///d:/Traffic_Management/envs/stage_d_shared_env.py#L78) and built in `build_shared_obs()` at [envs/stage_d_shared_env.py](file:///d:/Traffic_Management/envs/stage_d_shared_env.py#L270-L375):
- **48 floats — Own junction (`8 movements × 6 stats`):** throughput flow (`/1800 vph`), mean halted queue (`/25`), max halted queue (`/25`), mean residual queue left after green (`/10`), max residual queue (`/10`), longest stopped vehicle wait (`/120 s`).
- **3 floats — Junction-type ID:** `[is_dakshin_3l, is_udyog_2l, has_cross_neighbour]` so ONE shared network can tell a 3-lane arterial apart from a 2-lane road.
- **44 floats — 4 padded neighbour slots (`NW, SE, SW, NE × 11 stats`):** mask bit (`1` if neighbour exists and comms are live, `0` if edge junction or comm-dropped), neighbour type, incoming link density, moving & halted counts, outgoing spillback fullness, neighbour main flow/queue, neighbour cross queue, neighbour max wait, and relative offset (`/60 s`).
- **9 floats — Cycle & plan context:** last cycle length, last coord strength, pending entry backlog (`/25`), total served flow (`/5000 vph`), base plan cycle, measured speed, busiest saturation ratio, base coord strength, and relative base offset.

### Joint (Unshared) Baseline (`357-D`, [envs/stage_d_grid_env.py](file:///d:/Traffic_Management/envs/stage_d_grid_env.py#L56))
Concatenates all 6 junctions (`6×48 = 288`), 14 directed links (`56`), and 13 global stats into one monolithic vector. **5.4× more parameters** (`337,067` vs `62,113`) and far harder to sample-efficiently learn!

### Roundabouts (`62-D` per roundabout, [envs/rb6_shared_env.py](file:///d:/Traffic_Management/envs/rb6_shared_env.py#L70))
`16` own entry stats + `2` road-type ID + `32` padded neighbour slots (`4×8`) + `12` context floats (including `base_hold`, `base_cthr`, `base_mincyc`).

---

## 3. Action Space (Residuals Around a Base Plan)

### Crossings (`16-D` in `[-1, 1]` per junction)
Decoded in `decode_shared_actions()` at [envs/stage_d_shared_env.py](file:///d:/Traffic_Management/envs/stage_d_shared_env.py#L110-L179):
- `a[0..7]`: adjustments to each of the 8 movement `max_green` caps between `[lo, 60]` (`lo = 12 s` for straight+left, `8 s` for right turns), anchored on the rule-based `base_plan` (or `bb_opt` in v7 E3's `residual_bbopt` ablation!).
- `a[8]`: gap time mapped to `2.0 / 3.0 / 4.0 s`.
- `a[9..12]`: lead/lag pair order flips across the 4 ring slots (`MAIN R1/R2`, `CROSS R1/R2`).
- `a[13]`: corridor cycle-length delta suggestion (averaged across all 6 junctions, clipped to `[56, 150] s`).
- `a[14]`: offset trim (`±20 s`, anchored so `D1 = 0`).
- `a[15]`: coordination strength delta (averaged across all 6 junctions, clipped to `[0, 1]`).

### Roundabouts (`12-D` in `[-1, 1]` per roundabout)
Decoded in `decode_rb6_residual()` at [envs/rb6_shared_env.py](file:///d:/Traffic_Management/envs/rb6_shared_env.py#L96-L130): residual offsets around `bb_opt_widened_params.json` (`±16 s` entry caps, `±1.0 s` green extension, `±1.2 s` gap, `±16 s` cycle, `±15 s` offset trim, `±0.35` coord strength, `±16 s` main hold, `±3` cross call threshold, `±24 s` min cycle).

---

## 4. Reward Function (and Cooperative Mixing)

Defined in `compute_rewards()` at [envs/stage_d_shared_env.py](file:///d:/Traffic_Management/envs/stage_d_shared_env.py#L377-L402):
- **Own junction cost (`own_costs[j]`):**
  `1.0 × mean_halted + 0.08 × mean_excess_wait(>90 s) + 0.35 × (backlog_growth × scale_t + 0.20 × pending_end) + 5.0 × max(0, mean_residual_queue - 1.5) + 50.0 × (teleports + collisions) × scale_t / 6`
- **Cooperative team mixing:** `r_j = -0.05 × (0.70 × own_cost_j + 0.30 × mean(neighbour_costs))`
  So each junction cares mostly about its own queues and entry backlog, plus `30%` about not flooding adjacent junctions.

In **v7 E3**, we also test a **delay-based reward variant** (`_DelayCycleTracker`, [envs/v7_rl_env.py](file:///d:/Traffic_Management/envs/v7_rl_env.py#L140-L180)) that drops the residual-queue penalty and uses stopped vehicle-delay rate + normalized excess delay per vehicle-second.

---

## 5. Hard Safety Shield (Never Learned, Always Enforced at 1 Hz)

All safety rules live **outside** the policy, inside `GridDualRingKernel` and audited every second by `GridSafetyAuditor` (configs: [config/chandigarh_3x2.toml](file:///d:/Traffic_Management/config/chandigarh_3x2.toml#L24-L41)):
1. **Left-hand dual-ring safe pairs:** no conflicting greens; right turns never green with oncoming straight.
2. **Yellow `4 s`**, **all-red clearance `2 s`** before conflicting movements turn green.
3. **Min green `8 s`**, **max green `60 s`**.
4. **Skip empty movements** unless safety recall triggers.
5. **Downstream spillback / ring-full gate `80%`:** never release into a jammed downstream road or roundabout ring.
6. **Option A vehicle-accounting recall (`60 s` timeout, `100 m` zone):** catches single-detector misses at `~0%` clean cost.
7. **Safe mode (`optA_m6_180`):** adds a `180 s` probe green (at least `8 s`) on minor-6/right-turn lanes so **correlated 10% failure** (both stop-bar and upstream blind) drops from `42 / 97` teleports to **`0 / 0`**.
8. **Roundabout Rule 12 fairness guard (`60 s`):** stops coordination from starving cross-road entries.

PPO can output `[-1, 1]` actions arbitrarily — it **cannot** shorten yellow, skip clearance, force conflicting greens, or disable the spillback gate.

---

## 6. Parameter Sharing (Why It Made a Massive Difference)

Compare [agents/train_stage_d_shared.py](file:///d:/Traffic_Management/agents/train_stage_d_shared.py#L187-L238) (`stage_d_shared`, **1 network × 6 junctions**) against [agents/train_stage_d_grid.py](file:///d:/Traffic_Management/agents/train_stage_d_grid.py#L116-L140) (`stage_d_grid`, **monolithic joint head**):
- **Shared PPO (`104→16`, `62,113` params):** gets **6× more gradient transitions per simulator cycle**, learns local queue-management symmetry across all 6 junctions, and scored **`49.44 ± 1.39 s`** with **`0/135` collapses** on the fresh Gate A test (`-20.70%` vs untuned actuated dual-ring `62.34 s`, `43/45` wins).
- **Joint PPO (`357→85`, `337,067` params):** had to learn 6 coupled junctions from 1× the transitions, suffered **`±8.61 s` seed spread** and **`6` collapses**, scoring **`65.99 s`** (`+5.86%` worse than actuated).

---

## 7. PPO Hyperparameters (Read Directly from Source)

- **Crossings Shared PPO** ([agents/train_stage_d_shared.py](file:///d:/Traffic_Management/agents/train_stage_d_shared.py#L205-L221)): `MlpPolicy`, `net_arch=[128, 128]`, `log_std_init=-1.1`, `n_steps=64`, `batch_size=256`, `n_epochs=6`, `lr=3e-4`, `gamma=0.90`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.0`, `vf_coef=1.0`, CPU, `10` parallel libsumo workers.
- **Roundabouts Widened Residual PPO** ([agents/v5_part2b_train_widened_ppo.py](file:///d:/Traffic_Management/agents/v5_part2b_train_widened_ppo.py#L76-L82)): `net_arch=[96, 96]`, `log_std_init=-1.4`, `lr=2e-4`, otherwise identical.
- **Why `gamma=0.90`?** Each step is one **entire corridor cycle (~1 minute)**, not 1 second — so `0.90` already looks ~10 minutes ahead!
- **Why `ent_coef=0.0` with `log_std_init=-1.1/-1.4`?** Keeps initial exploration tight around sensible base-plan timings so early rollouts don't trigger gridlock collapses.

---

## 8. Checkpoint Selection & Seed Variance

Every training run evaluates saved checkpoints **strictly on held-out validation seeds** (`s2b_val_5` on crossings, `v5_val_5` on roundabouts, `v7_val_mix_6` in v7 E4). Fixed rule:
1. Must have **`0` teleports, `0` collisions, `0` safety violations, `0` collapses**.
2. Among qualifying checkpoints, pick **lowest backlog-inclusive delay**.
3. Report **every training seed** and `mean ± sd` — never cherry-pick the best seed.

---

## 9. Why the Optimiser Beat RL on Fixed Scenarios (and What v7 Tests)

- **Key insight:** On stationary morning/evening/off-peak traffic, **both `bb_opt` (GridSmith OAC) and `stage_d_shared` PPO search the exact same cycle-level parameter space** (`caps`, `gap`, `ext`, `orders`, `cycle`, `offsets`, `coord_strength`).
- With a stationary pattern, a single tuned parameter vector per scenario (`bb_opt`) has **zero policy variance** and **direct episodic objective feedback** (exact backlog-inclusive delay), so it reliably beats a noisy stochastic-gradient PPO policy (`43.06 s` vs `52.69 s` optA_only; `49.25 s` vs `60.85 s` Safe mode over 24 h).
- **Where RL *could* legitimately beat a static parameter optimiser:** when traffic is **non-stationary or unseen** — shifting directional skews, school-run bursts, event surges — where a **state-conditioned policy** can adapt parameters cycle-by-cycle using live queues and neighbour state, whereas `bb_opt_mix` is stuck with one compromise vector. That exact hypothesis is tested cleanly in **v7 E4** (with full honesty about whichever side actually wins!).

---

## 10. Honest Interview Answers (Fast Cheat Sheet)

- *"Did AI beat traditional traffic engineering?"* — **On 4-way crossings:** **optimised adaptive control (optimisation-based black-box search, not a learned policy)** beat a strong equal-budget dual-ring fixed-time plan by **`23.16%`** over 24 h in Safe mode (`-33.55%` default). **On signalised roundabouts:** OAC cut 24 h delay by **`9.9%`** (`26.55 s` vs `29.45 s` in `v8.1`, `3 of 3 days`), mostly off-peak; morning peak is a tie (`+1.3%` round 1, `+3.3%` round 2) and evening is **unconfirmed** after a post-test `80 s` fixed-time scan. **RL vs optimiser:** see v7 E4 results — on fixed nominal demand, the optimiser won `3/3` over 3-seed PPO.
- *"Is this validated in real Chandigarh?"* — **No.** Real OSM road geometry is used, but traffic counts, vehicle mix, lane-based discipline, pedestrians, and the assumed fixed-time baseline are **not validated against real data**.
- *"How do you guarantee the AI can't cause crashes?"* — It can't touch individual lamp colors. Every 1-second tick passes through a deterministic safety shield (4 s yellow, 2 s all-red, 8–60 s green, 80% spillback gate, Option A recall, Safe mode probe green) verified by automated tests and raw-log audits.

---

## 11. Empirical v7 Results Summary (Exact Numbers)

- **E3 Equal-Budget Ablations (`12,800` cycles = `76,800` SB3 steps, 3 seeds each, `s2b_val_5`):**
  - `direct_queue_rew` (reused `stage_d_shared`): **`51.94 ± 0.92 s`** (`3/3` qualified)
  - `residual_bbopt` (`bb_opt`-centered residuals): **`46.46 ± 0.11 s`** (`3/3` qualified) — cuts seed spread `~8×`, yet does not beat static `bb_opt` (`46.40 s`).
  - `direct_delay_rew` (vehicle-delay reward, no residual-queue penalty): **`52.85 ± 2.78 s`** (`3/3` qualified) — slightly worse and `3×` higher variance.
- **E4 Generalisation Under Unseen Demand (Safe mode `optA_m6_180`, 4 held-out patterns × 15 seeds + 3 × 24 h runs):**
  - Across **60 × 1 h unseen runs**: `rl_randmix` (3-seed mean) beat both fixed-time baselines (`77.47 s` vs `dr_ft_mix 93.16 s`, **`−16.84%`**, `58/60`; vs `dr_ft_nom 94.68 s`, **`−18.18%`**, `53/60`), **yet lost to both optimisers** (`bb_opt_mix 64.81 s`, **`+19.52%`**, `4/60`; `bb_opt_nom 66.13 s`, **`+17.14%`**, `15/60`).
  - On the **24 h unseen day (`n=3`)**: **`bb_opt_mix` (`64.26 s`)** beat every controller; `rl_randmix` hit `123.00 ± 48.90 s` because `seed 3620000` (trained on 23-min episodes) accumulated entry backlog (`departDelay`) over continuous 24 h transitions (`avg_wait ≈ 92.31 s`, `bl_delay ≈ 179.47 s`).
  - **Raw 1 Hz safety audit:** **`0 / 4,516,404`** lamp-state change violations, **`0`** collisions, **`0`** teleports, **`0`** collapses across all `504` runs.
  - **Root cause why `bb_opt_mix` beat `rl_randmix`:** (1) the underlying 1 Hz actuated loop already absorbs non-stationary surges, and (2) `bb_opt_mix` tuned `green_extension_s = 1.5 s`, `gap = 2.0 s`, and `coord_strength = 0.041`, while `stage_d_shared` PPO cannot adjust `green_extension_s`.
