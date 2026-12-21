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
2. **Stage 2 — Baselines & AI** (`STATUS: done — awaiting owner review`):
   - Demand locked BEFORE any AI (`morning 825/300/165`, `evening 300/825/165`, `offpeak 225/225/66 vph`; `notes/stage2_demand_lock.md`).
   - Added `collisions` disqualification metric + 6-junction 4-neighbour dual-ring env (`envs/grid_3x2_env.py`, `envs/stage_d_grid_env.py`) + 4 rotated left-hand geometry safety tests.
   - `210/210` eval runs on 10 fresh seeds: **`0` teleports, `0` collisions, `0` safety violations**. `frozen_stage_d_v2_zeroshot`: **`58.99 s`** (`-7.06%`, `22/30` wins, `4/30` collapses); val-best `retuned_stage_d_s630000`: **`60.35 s`** (`-4.91%`, `21/30` wins, `2/30` collapses); `actuated_dual_ring`: `63.47 s` (`2/30` collapses); `coordinated_actuated`: `86.67 s` (`10/30`); `fixed_time_webster`: `119.78 s` (`20/30`). Retuned 3-seed mean: `65.49 ± 4.46 s` (joint 85-D policy undertrained / high variance). See `notes/stage2_chandigarh_3x2.md`.
3. **Stage 3 — Robustness** (`STATUS: pending`):
   - Sensor noise, correlated 10% failure, Option A + targeted backstop (`T = 180, 240 s`), AI outage fallback, `+20%` and `+35%` demand, lane block, 24-hour time-varying run. Target: `0` teleports, `< 3%` normal wait cost.
   - Includes `150 vs 122` diagnosis summary (already proved in Goal 1b: shared-RNG ordering artifact in `SensorFeed`).
4. **Stage 4 — Final Freeze & Review** (`STATUS: pending`):
   - Freeze, SHA-256 hash, tag. Hold-out on never-used seeds, paired 95% CIs, hack checks, raw XML verification, tests, commit, push, honest report.
5. **3D Demo** (`STATUS: separate later prompt`):
   - Three.js replay side-by-side with live counters.

## Known Risks & Simplifications
- Roundabouts are flattened into signalised 4-arm junctions without circulatory weaving or free-left slip lanes.
- Lane-based mode (no sublane model) does not represent two-wheeler/auto filtering.
- Traffic counts and morning/evening NW/SE flow directions are **synthetic assumptions**, NOT real Chandigarh counts.
- Option A assumes independent upstream/downstream counters; correlated failure leaves it blind (`0` recalls/h).
