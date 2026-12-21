# Roadmap (updated 2026-12-21 — merged 3×2 Chandigarh-style grid definition)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*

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
3. **Stage 3 — Robustness** (`STATUS: paused at Gate B — awaiting owner decision`):
   - **All robustness tests PASSED** (`shared_ai` vs `actuated`, `s3_test_10`, `390` runs + 24h `43,363` veh): clean `-23.1%`, noise `-17.4%` (`0` tel), 10m AI outage `50.43 s`, comm loss (`D2` `48.22 s`, all-6 `49.24 s`), 15m dead detector `49.22 s`, stress `+20%` `-51.7%` (`0/10` vs `10/10` collapsed), `+35%` `-56.3%` (`2/10` vs `10/10`), surge `-38.8%`, `25%` right `-23.6%`, 24h peak-hour wait `77.43 s` vs `107.90 s` (`0` tel/col/viol).
   - **Gate B stop condition triggered:** Under correlated 10% failure, **no layer achieves `0` teleports at `< 3%` clean wait cost** with `min_green = 8 s` (`optA_only`: `114/100` tel, `0.00%` cost; `optA_m6_180`: `0/0` tel, **`+7.83% / +12.45%`** cost, `95.6%` right-turn firings). Awaiting owner decision to proceed to Stage 4 & 3D demo.
4. **Stage 4 — Final Freeze & Review** (`STATUS: pending`):
   - Freeze, SHA-256 hash, tag. Hold-out on never-used seeds, paired 95% CIs, hack checks, raw XML verification, tests, commit, push, honest report.
5. **3D Demo** (`STATUS: separate later prompt`):
   - Three.js replay side-by-side with live counters.

## Known Risks & Simplifications
- Roundabouts are flattened into signalised 4-arm junctions without circulatory weaving or free-left slip lanes.
- Lane-based mode (no sublane model) does not represent two-wheeler/auto filtering.
- Traffic counts and morning/evening NW/SE flow directions are **synthetic assumptions**, NOT real Chandigarh counts.
- Option A assumes independent upstream/downstream counters; correlated failure leaves it blind (`0` recalls/h).
