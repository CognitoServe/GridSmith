# Roadmap (updated 2026-12-21 — merged 3×2 Chandigarh-style grid definition)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; demand level is a simulation setting, not measured in Chandigarh; traffic and the current-style signal plan NOT validated against real data."*

## Prior Milestone (Locked)
- **Canonical 3-junction synthetic corridor (`synthetic_3j`):** Stage D v2 (`seed 2000`, `51200` steps) + Option A recall locked and tagged `v3-final-candidate` (`4653e07`); Goal 1b diagnosis & targeted backstop analysis pushed (`80ed5cf`). Safety rules unchanged (`yellow 4 s`, `all-red 2 s`, `min_green 8 s`, `max_green 60 s`, `skip_empty`, `spillback 0.80`, Option A recall).

## Active Project: 6-Junction Chandigarh-Style 3×2 Grid
Junctions: `D1` (Dakshin × Sarovar), `D2` (Dakshin × Sukhna), `D3` (Dakshin × Chandi), `U1` (Udyog × Sarovar), `U2` (Udyog × Sukhna), `U3` (Udyog × Chandi) — snapped to exact OSM coordinates, modeled as signalised 4-arm left-hand junctions with `~200 m` outer stubs.

1. **Stage 1 — Network** (`STATUS: done — awaiting owner review`):
   - Left-hand SUMO 3×2 network built from saved OSM geometry (`network/chandigarh_3x2/`).
   - Dakshin Marg `3` lanes/dir, Udyog Path `2` lanes/dir (per OSM `12/12` ways), cross paths `2` lanes/dir.
   - Mixed traffic (lane-based, no sublane): `car 55%`, `two_wheeler 30%`, `auto 5%`, `bus 5%`, `truck 5%`.
   - Demand direction assumption logged in `notes/manual_edits.md` (`morning` heavy NW, `evening` heavy SE, `offpeak` balanced, `70/15/15`).
   - Uniform sanity test: **`0` teleports, `0` warnings, `0` impossible routes, `0` backlog**; `sumo-gui` screenshots saved in `notes/`.
2. **Stage 2 — Baselines & AI** (`STATUS: done — GATE A PASSED (Stage 2b)`):
   - Demand locked BEFORE any AI (`morning 825/300/165`, `evening 300/825/165`, `offpeak 225/225/66 vph`; `notes/stage2_demand_lock.md`).
   - Added `collisions` disqualification metric + 6-junction 4-neighbour dual-ring env (`envs/grid_3x2_env.py`, `envs/stage_d_grid_env.py`, `envs/stage_d_shared_env.py`).
   - Parameter-shared 6-junction Stage D (`104-D → 16-D`, 3 seeds) **PASSED Gate A** on 15 fresh seeds (`s2b_test_15`, burned): **`49.44 ± 1.39 s`** backlog-inclusive delay vs `actuated_dual_ring` **`62.34 s`** (**`-20.70%`**, 95% CI `[-25.51%, -16.07%]`, **`43/45` wins**, **`0/135` collapses**, `0` tel/col/viol). Beat `fair_coordinated_ft` (`75.13 s`, `7` collapses), `frozen_stage_d_v2_zeroshot` (`57.13 s`, `1` collapse), and `retuned_joint_3seed` (`65.99 ± 8.61 s`, `2.0` collapses/45). See `notes/PROGRESS.md`.
3. **Stage 3 — Robustness** (`STATUS: done — Option 1 approved (optA_only default, optA_m6_180 max-safety mode)`):
   - **All non-correlated tests PASSED** (`shared_ai` vs `actuated`, `s3_test_10`, `390` runs + 24h `43,363` veh): clean `-23.1%`, noise `-17.4%` (`0` tel), 10m AI outage `50.43 s`, comm loss (`D2` `48.22 s`, all-6 `49.24 s`), 15m dead detector `49.22 s`, 24h peak-hour wait `77.43 s` vs `107.90 s` (`0` tel/col/viol).
   - **Correlated 10% failure (`min_green = 8 s` unchanged):** `optA_only` stays default (`0.00%` clean cost; `114/100` tel under correlated failure — requires redundant sensors). `optA_m6_180` documented as **max-safety mode** (`0/0` tel, `+7.83% / +12.45%` clean cost, `95.6%` right-turn firings).
4. **Stage 4 — Final Freeze & Review** (`STATUS: done — tag v4-chandigarh-final`):
   - **15 never-used seeds (`645/645` raw XMLs verified, `max|Δwait| = 0.00005 s`, `0` col/viol):** `shared_stage_d_3seed` **`49.56 ± 1.63 s`** vs `actuated_dual_ring` `62.49 s` (**`-20.70%`**, `42/45`, **`0/135` col**, **Gate C PASS**), vs `fair_coordinated_ft` `76.28 s` (**`-35.03%`**, `45/45`).
   - **Honest catch:** Optimisation-based black-box-optimised **`bb_opt_coord_actuated`** hit **`46.72 s`** (`-25.24%` vs actuated, beating AI by `2.84 s` / `6.08%` clean and on all 5 stress tests). See `results/chandigarh_3x2/FINAL_RESULTS.md`.
5. **3D Demo, RL Study & Open Dataset (`v8.1` / `v9` / `data-v1.10`)** (`STATUS: published in docs/`):
   - Zero-CDN roundabout-first Three.js site (`docs/`, under `60 MB`, `docs/data/SHA256SUMS.txt`): Hero = **v8.1 signalised roundabouts** (`26.55 s` vs `29.45 s`, `−9.9%`, 3 days, mostly off-peak, morning peak a tie, evening unconfirmed); secondary = **v4 4-way crossings** (`48.58 s` vs `63.23 s`, `−23.2%`, Safe mode, `v1-capsemantics`). Full offline benchmark in `dataset_release/gridsmith-bench-v1/` (`data-v1.10`, `42.60 MiB` / `44.67 MB`).

## Known Risks & Simplifications
- Roundabouts are flattened into signalised 4-arm junctions without circulatory weaving or free-left slip lanes.
- Lane-based mode (no sublane model) does not represent two-wheeler/auto filtering.
- Traffic counts and morning/evening NW/SE flow directions are **synthetic assumptions**, NOT real Chandigarh counts.
- Option A assumes independent upstream/downstream counters; correlated failure leaves it blind (`0` recalls/h).
