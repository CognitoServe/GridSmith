# Project: Chandigarh AI Traffic Signals (Multi-Agent RL)

Owner: Rehaan. This is a learning and portfolio project. The goal is to prove the method works, not to claim real-world savings.

## 1\. Main goal

Build a traffic simulation of a small part of Chandigarh where **each traffic signal is its own AI agent**. The agents **work together** so that people get through the area faster than they do with normal fixed-timer signals.

Success means: in the same simulated traffic, our AI signals beat fixed-timer signals on average travel time and waiting time, and no road is starved of green.

## 2\. Scope

* **Phase 1 scope: 3 signalised junctions next to each other on one road** (they must affect each other, or teamwork has no meaning).
* Junctions chosen: `TBD — fill in names and OSM node IDs`
* Some of Chandigarh's signalised junctions are roundabouts with lights. Model them as signalised junctions.
* Out of scope for now: the whole city, Mohali/Panchkula, real camera feeds, mobile apps, rerouting, emergency vehicles. Do NOT add these unless the owner asks.

## Roadmap

See [notes/ROADMAP.md](notes/ROADMAP.md) for the approved multi-step roadmap (Goal 1: lock Stage D v2 + Option A on fresh seeds; Goal 2: 6-junction Chandigarh OSM map; Goal 3: real traffic counts & calibration; Goal 4: retune & test on Chandigarh; Goal 5: Three.js 3D demo) and known risks.

## 3\. Tech stack

* **SUMO**: traffic simulator
* **OpenStreetMap**: road map source, converted into a SUMO network
* **SUMO-RL**: RL environment wrapper for SUMO (Gymnasium + PettingZoo multi-agent APIs). Build on top of this; do not rewrite what it already does.
* **Python 3.10+**
* **RL library**: Stable-Baselines3 (PPO or DQN) to start; RLlib only if multi-agent needs it later
* **pandas + matplotlib** for results and charts

Prefer well-known, maintained libraries. Ask before adding anything new and heavy.

## 4\. How the system works

### 4.1 The road copy

* Export the chosen area from OpenStreetMap and convert it to a SUMO network.
* Check that lanes, turn rules and signal positions roughly match reality. Fix by hand where OSM is wrong.

### 4.2 Traffic demand (synthetic)

We have no real Chandigarh traffic counts, so demand is made up but realistic:

* Morning peak: heavy flow towards the city centre and offices
* Evening peak: the reverse
* Off-peak: light, random
* Each scenario is saved as its own route file, generated from fixed random seeds so runs can be repeated.
* Mixed traffic (two-wheelers, autos, cars, buses) is optional for later. SUMO's sublane model can handle it.

### 4.3 Agents

* **One agent per traffic signal** (3 agents in Phase 1).
* **Observation** (what each agent sees every decision step):

  * current green phase
  * time since the last phase change
  * queue length per incoming lane
  * lane density per incoming lane
  * (Phase B onward) a summary of its neighbours' queues and phases
* **Action**: choose the next allowed movement pair (from the dual-ring safe pair list) or extend/gap out active non-conflicting movements within the barrier. Empty movements (0 waiting cars) are skipped. Nothing else.
* **Decision step**: every \~5 seconds of sim time for step-based controllers (setting in config); 1 second for actuated loop detection.

### 4.4 Teamwork between agents (build in this order)

* **Stage A, independent:** each agent learns alone using only its own junction. This is the baseline for RL.
* **Stage B, neighbour-aware:** each agent also sees its neighbours' queues and current phase.
* **Stage C, shared goal:** the reward includes downstream effects (`queue-balance penalty` on Stage C1, or shared rewards on Stage C2), so an agent is rewarded for not flooding the next junction.
* **Stage D, cycle-level corridor control:** one central agent for the whole road picks, once per cycle, the active movement pairs, their order, green lengths per junction, and corridor offsets for J2 and J3.
* Compare A vs B vs C vs D against the baselines. Only move to the next stage once the current one works.

## 5\. Safety rules (HARD, never in the reward, never changeable by the AI)

Safety comes from rules, not from the score. These are enforced by the environment at every 1-second simulation tick, never learned:

1. **Dual-ring safe combinations (left-hand traffic):** Main and Cross roads are never green together, and a right turn is never green with oncoming straight traffic. Allowed pairs:
   * Main road (4 pairs): `EB straight+left + WB straight+left`, `EB right + WB right`, `EB straight+left + EB right`, `WB straight+left + WB right`.
   * Cross road (4 pairs): `NB straight+left + SB straight+left`, `NB right + SB right`, `NB straight+left + NB right`, `SB straight+left + SB right`.
   * Each side of a pair can end on its own (e.g., `WB straight+left` ends with `4 s yellow -> 2 s clearance` while `EB straight+left` continues green seamlessly and `EB right` joins after clearance).
2. **Yellow** is always shown before red (`4 s`, set in config) whenever any movement turns off.
3. **All-red / intergreen clearance** (`2 s`, set in config): a turning-off movement waits `2 s` after yellow before any conflicting movement may turn green (non-conflicting partner movements may stay green).
4. **Safety minimum green** (`8 s`, set in config — updated from `15 s` with owner approval for dual-ring responsiveness). Every movement that turns green stays green at least `8 s`.
5. **Maximum green** (`60 s`, set in config). Every movement is forced to turn yellow after `60 s` of continuous green.
6. **Skip empty movements (unless safety recall is due):** Do not turn green any movement with no waiting cars unless a safety recall condition triggers.
7. **Spillback prevention (hard rule for all controllers):** Do not give (or keep past `min_green`) green to a movement whose downstream road is more than `80%` full (`spillback_threshold = 0.80` in config).
8. **Safety recall (Default: Option A Vehicle-Accounting Recall, `mode = "accounting"`, `accounting_timeout_s = 60 s` in config):** Apply to Actuated Dual-Ring and Stage D v2 — track upstream/downstream approach vehicle counts (`accounting_zone_m = 100 m`) and force a minimum-green (`8 s`) service whenever any movement holds unaccounted vehicles for `> 60 s` despite `0` stopbar presence detection (still obeying hard spillback rule 7). Selected over blind periodic recall (`120 / 180 / 240 s`, which added `+5–21%` normal wait cost) and detector-health (`3–7` teleports) because Option A achieves **`0` teleports** under `10%` stopbar invisibility with **`0.00%` normal-traffic wait cost** (`0.00` false triggers/h).

Any code change that weakens these rules must be flagged loudly and needs the owner's approval. Automated tests fail if any conflicting green, right-vs-oncoming-straight overlap, missing clearance, `< 8 s` / `> 60 s` green, or green into a `> 80%` full downstream road (after `min_green`) ever happens.

## 6\. Reward (the score), built step by step

Add **one part at a time**, and measure each change against the previous version. Never jump straight to the full formula.

* **Step 1 (Stage A baseline):** change in total waiting time since the last step (less waiting = positive reward)
* **Step 2 (Fairness penalty — moved before switching/pressure):** penalty grows when any single vehicle waits longer than a limit (default `90 s`, matching Max-Pressure's guard). *Reason for reordering:* Stage A already showed `diff-waiting-time` lowers average wait at the cost of starving minor right-turn lanes; fairness must be solved before adding coordination or anti-flicker terms.
* **Step 3 (Switching penalty — was Step 4):** add a small **switching penalty**, to stop flickering between phases
* **Moved to Stage B/C — Pressure (was Step 2):** cars coming in minus cars going out. *Reason for moving:* pressure depends directly on downstream neighbours' queues, so it is a multi-agent neighbour-coordination signal rather than a single-junction Stage A reward.

All weights and limits live in a config file, not hard-coded. Log each reward part separately so we can see what is driving behaviour.

## 7\. Baselines (must exist before any RL training)

1. **Fixed-time signals**: realistic fixed cycle plan (this is the main thing to beat)
2. **Max-pressure rule**: simple non-learning controller (a strong classic benchmark)
3. (Optional) **Longest-queue-first**

RL results are only meaningful compared to these, run on the **same demand files and seeds**.

## 8\. How we measure success

Report for every controller, per scenario (morning / evening / off-peak):

* average travel time through the area
* average waiting time per vehicle
* **max** waiting time of any single vehicle (fairness check)
* average queue length
* throughput (vehicles that got through per hour)
* number of phase switches
* safety violations (must always be 0)
* **teleports** (reported separately in every table)

Evaluation & checkpoint selection rules:

* **Disqualification for teleports:** Any controller with `teleports > 0` cannot be called a winner. Report teleported cars separately in every table.
* **Checkpoint selection (fixed in advance):** Pick the checkpoint with the lowest validation average waiting time among those with **`0` validation teleports** (and `0` safety violations). If none qualify, say so directly — do not pick the least bad one.

Run each test with at least 5 different seeds. Report the average and the spread, not one lucky run. Save results as CSV and produce comparison charts.

## 9\. Build phases (do them in order)

1. **Setup:** install SUMO + SUMO-RL, run a SUMO-RL example to prove the setup works
2. **Map:** build the 3-junction network from OSM, check it visually in sumo-gui
3. **Safe phases:** define and document the safe phase list for each junction
4. **Demand:** create the morning / evening / off-peak route files
5. **Baselines:** run fixed-time and max-pressure, save results
6. **RL Stage A:** independent agents, reward Step 1
7. **Fairness & switching penalties (Reward Steps 2–3),** one at a time, comparing each
8. **RL Stages B and C:** neighbour-aware, then shared goal (with pressure)
9. **Final report:** charts, tables, what worked, what didn't, honest limitations

## 10\. Suggested folder layout

```
project-root/
  AGENTS.md            # this file
  README.md            # how to install and run
  config/              # all settings: timings, reward weights, seeds
  network/             # OSM export + SUMO network files
  demand/              # route files per scenario
  envs/                # environment setup, safe phase lists, reward functions
  baselines/           # fixed-time, max-pressure controllers
  agents/              # RL training and evaluation scripts
  results/             # CSVs, charts, trained models (models not committed)
  tests/               # safety and sanity tests
  notes/               # experiment log: what was tried and what happened
```

## 11\. Rules for the AI coding assistant

* The owner is learning. **Explain what each new file does and why** in plain, simple English. Keep explanations short.
* Build in small steps. Finish and test one phase before starting the next.
* **Never change the safety rules (Section 5)** without asking.
* Never claim RL "works" without comparing it to the baselines in Section 7.
* Keep all numbers (timings, weights, seeds, paths) in config, not buried in code.
* Every training run must be repeatable: fixed seeds, saved config, saved results.
* After each experiment, add a short entry to `notes/` with the date, what changed, the results, and what to try next.
* If something is unclear or a choice is big (new library, change in approach), stop and ask the owner instead of guessing.
* Don't add features outside the scope in Section 2.

## 12\. Honest limitations (keep these visible in the final report)

* Traffic demand is synthetic, so results show the method works, not exact real-world gains for Chandigarh.
* SUMO assumes lane discipline by default; real Chandigarh traffic is more mixed.
* Simulated sensors are perfect; real cameras miss and miscount vehicles.

## 13\. Open decisions

* Junctions: placeholder names J1, J2, J3, on a synthetic 3-junction straight road first, real Chandigarh map later
* Timings: yellow 4s, all-red 2s, safety min green 8s, max green 60s, skip empty movements (all set in config)
* Stage A algorithm: PPO
* **Calibrated Driver Default (`v2-calibrated` onward):** Realistic vehicle dynamics (`accel = 1.08 m/s^2`, `startupDelay = 0.50 s`, `tau = 1.0 s`, `sigma = 0.45`, `minGap = 2.5 m`) calibrated to single-lane `L1 ≈ 4.21 s` start-up lost time and `h ≈ 1.99 s` saturation headway (`~1809 veh/h/lane`) are now the default for everything. **All earlier C1 (and prior Exp C / Stage B / C2 / v1 baseline) results used unrealistic instant-start drivers (`L1 ≈ 0.66 s`, `accel = 2.6`, `startupDelay = 0.0`) and are kept strictly as `v1` history.**
* **Phase design change (Dual-Ring Control replacing 4 fixed phases):**
  * **Old setup (dropped):** Fixed 4 symmetrical phases (`P1..P4`) forced opposing directions (`EB` + `WB`, or `NB` + `SB`) to start and end together and held minimum greens at `15 s` (19 s in 5 s RL steps). In directional peaks (`1250 vs 400 veh/h`) and sparse cross/right turns, opposing empty sides wasted green while busy directions waited.
  * **New design:** Dual-ring left-hand control over the `8` approved pairs (4 main + 4 cross) where Ring 1 and Ring 2 sides can end independently (e.g., `WB` gaps out while `EB` keeps green and `EB` right joins), empty movements with `0` waiting cars are skipped, safety `min_green = 8 s`, `yellow = 4 s`, `all_red = 2 s`, `max_green = 60 s`.
* **Official Champion Baseline (`Actuated Dual-Ring`, `ext = 2.0 s`, `gap = 3.0 s`):** On calibrated drivers (`v2-calibrated`), tuned Actuated Dual-Ring beats every other baseline and RL controller across Morning, Evening, and Off-Peak, and is the **only** controller that survives `+35%` demand without collapsing (`0/5` collapsed).
  * *Fixed-Time / Coordinated FT caveat:* Fixed-Time and Coordinated FT plans use exact per-scenario demand (best-case oracle demand plans, not adaptive).
* **Base policy & Negative Results:** Keep **Exp C** foundation (`obs_include_max_wait = true`, fairness penalty above `90 s`, `switch_penalty_weight = 0.0`, **no hard guard**) as historical per-step base.
  * *Why `Exp D` was dropped:* re-adding the `90 s` guard still triggered `45–66` overrides/episode without improving over Exp C.
  * *Why `Exp E` was a negative result:* adding a switching penalty (`w = 0.2 / 0.5 / 1.5`) made average waiting time worse than `Exp C` (morning `0/5` seeds, `+4.24 s`), showing that `~19 s` peak greens in `Exp C` were responsive demand-following switching rather than waste. Keep `switch_penalty_weight = 0.0`.
  * *Why `Stage C1 Dual-Ring` (`stage_c1_dr`) is recorded as a negative result:* Only `2/3` runs qualified (`seed 3000` failed qualification with `1/15` collapsed at `540k` and was **NOT** resumed per owner decision); the qualified runs scored `~27–32 s` worse than tuned Actuated Dual-Ring in peaks (`0/10` seed wins) while chopping greens to `~9.6 s` average.
* **New Stage D Architecture (Cycle-Level Corridor Actuated Tuner — Accepted v1 Best `29.45 s` vs Actuated `30.17 s`; Frozen Final Controller: Stage D v2 `seed 2000`, `stage_d_51200_steps`, No Countdown):** Instead of replacing 1 s loop actuation with coarse discrete pair switching, Stage D runs **one central corridor PPO agent deciding once per cycle** to tune the `1 s` Actuated Dual-Ring controller underneath (`max_green` per movement, `gap` time `2–4 s`, pair order, and coordination offsets between J1, J2, J3), keeping all hard safety rules unchanged.
  * *Honest Stage D v1 note:* All `3/3` runs beat `actuated_dual_ring` (`29.22 / 29.84 / 29.30 s`), but gains came from per-junction tuning (`gap`, `max_green`, cross force-offs); learned offsets stayed near zero, so no green wave was learned.
  * *Coordinated-actuated fixed-rule result:* Rule-based `coordinated_actuated` (live DS-cycle + `500 m / measured_speed_mps` offsets) **lost to `actuated_dual_ring`** (`41.44 / 40.36 / 21.90 s` vs `34.96 / 36.13 / 19.43 s`); AI-tuned coordination (**Stage D v2**) won.
  * *Dynamic `8 s` countdown (dropped negative result):* Locking the final `8 s` of green after gap-out or cap wasted tail green across all adaptive controllers (`actuated_dual_ring`, `coordinated_actuated`, `Stage D`); dynamic countdown is a negative result and dropped for adaptive controllers.
  * *Frozen Final Controller (`Stage D v2`, `seed 2000`, `stage_d_51200_steps`, no countdown):* Across `3/3` qualified validation runs (`28.92 / 28.80 / 28.83 s`, overall `28.85 ± 0.06 s`), `seed 2000` (`stage_d_51200_steps`) achieved the lowest validation overall average wait (`28.804 s`, `M=34.70 / E=35.22 / O=16.50 s`, worst `max_wait_s = 195.0 s`, `0` teleports, `0` collapses, `0` safety violations) and is frozen as the **final controller** (`results/final/frozen_stage_d_v2_seed2000_51200.zip`).
  * *Goal 1 Final-Final Lock (`v3-final-candidate`, Option A Default, 15 Never-Used Seeds `[410113..481639]`):* Re-verified without retraining or safety changes (`555/555` raw SUMO `tripinfo.xml` verified, `max|d_wait| = 0.0050 s`). Clean hold-out: `stage_d_v2` **`27.99 s`** vs `actuated_dual_ring` `29.16 s` (`-1.17 s`, **`-4.00%`**, `30/45` wins, `0` tel/col/viol, `0.00/h` recalls). Independent-upstream sensor noise (`10%` stop-bar blind): **`29.24 s`** vs `30.04 s` (`-0.80 s`, **`-2.67%`**, `27/45` wins, `0` tel). `10-min` AI outage: **`28.20 s`** vs clean actuated `29.16 s` (`0` tel). Stress suite: wins all 5 cases (`0` tel on `+20%`, `+35%`, `15m surge`, `25% right`; `15m lane block` had `32` vs `40` physical-blockage teleports). **Correlated 10% failure (both stop-bar AND upstream blind):** Option A fires `0.00/h` and **does not prevent teleports** (`stage_d_v2`: `120` vs `116` no-recall; `actuated`: `150` vs `122` no-recall; `98.5%` on right turns, `74.8%` on `NB_R/SB_R`). Bundle SHA-256 recorded in `results/final_goal1/SHA256SUMS.txt`.
  * *Chandigarh-Style 3×2 Grid (`v4-chandigarh-final`, Option 1 Approved — `"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."`):* Parameter-shared 6-junction Stage D PPO (`104-D → 16-D`, single head, 3 seeds `[720000, 730000, 740000]`) verified on **15 never-used seeds `[910113..939657]`** (`645/645` raw XMLs verified, `max|d_wait| = 0.00005 s`, `0` col/viol). Clean hold-out: `shared_stage_d_3seed` **`49.56 ± 1.63 s`** bl (`50.12 ± 1.68 s` wait, **`0/135` collapses**) vs `actuated_dual_ring` `62.49 s` (**`-20.70%`**, `42/45`, **Gate C PASS**), vs `fair_coordinated_ft` `76.28 s` (**`-35.03%`**, `45/45`, `6` col). **Honest catch:** static per-scenario non-AI black-box-optimised **`bb_opt_coord_actuated`** hit **`46.72 s`** (`-25.24%` vs actuated, beating AI by `2.84 s` / `6.08%`, `7/45` AI wins, and all 5 stress tests) by discovering `ext = 1.0 s`, `gap = 2.0 s`, and tighter right-turn caps. Safety: `optA_only` default (`0%` cost; `114/100` corr-10% tel), `optA_m6_180` documented as max-safety mode (`0/0` corr-10% tel, `+7.83% / +12.45%` clean cost, `min_green = 8 s` unchanged). Pedestrians NOT modelled. Local zero-CDN Three.js 3D demo in `demo/` (seed `937541`). Bundle SHA-256 recorded in `results/chandigarh_3x2/stage4/SHA256SUMS.txt`; report in `results/chandigarh_3x2/FINAL_RESULTS.md`.
* **Benchmark Scope:** The canonical benchmark remains `synthetic_3j`. Final candidate controllers are also run on the slip-lane + `150 m` right-turn bay layout (`layout_slip_right`), reported separately.

