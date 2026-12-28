# Dataset Card — GridSmith-Bench v1

> **Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.**

Author: **Rehaan Khan**.

## Purpose & Motivation
Provide a transparent, reproducible, hard-safety traffic signal benchmark comparing tuned fixed-time plans, black-box-optimised adaptive control (**GridSmith OAC**), and parameter-shared PPO (**GridSmith-RL**) across realistic left-hand urban geometry.

## Collection Process
All data are generated synthetically using Eclipse SUMO `1.29.0` (`--step-length 1.0 --lateral-resolution 0 --time-to-teleport 300`). Road coordinates and roundabout radii derive from OpenStreetMap (Sector 33 / Dakshin Marg / Udyog Path, Chandigarh, India). No real traffic sensor feeds or city signal logs were collected.

## Splits & Seed Hygiene
- **`runs.csv` scope:** `runs.csv` is the **evaluation set** (`3,506` validation and test rows). It **excludes tuning and exploration runs** logged across the repository history.
- Disjoint seed sets (`validation`, `burned-test`, `reserved-unused`) recorded in `results/seed_registry.csv` matching `notes/seed_registry.md` in `https://github.com/CognitoServe/GridSmith`.
- Never tune on or reuse `burned-test` seeds. Register new fresh seeds when benchmarking new controllers.

## Metrics (with Units)
- `backlog_inclusive_delay_s` (`s/veh`): mean delay counting vehicles waiting outside map boundaries (prevents hiding gridlock in entry queues).
- `avg_wait_s` (`s/veh`): mean stopped time (`speed < 0.1 m/s`) of completed vehicles in the measurement window.
- `throughput` (`veh/h` or `veh` for `24 h` rows): completed vehicles in the measured window.
- `stuck` (`count`): unfinished/undeparted vehicle count where logged by the source script (blank when omitted).
- `teleports`, `collisions`, `bad_events` (`count`): safety/reliability disqualifiers.
- `collapsed` (`bool`): `True` if throughput `< 95%` of demand or pending entry backlog grew `> 25`.

## Key Results Summary
- **4-way crossings (`24 h`, Safe mode, `v1-capsemantics`):** `48.58 s` vs `63.23 s` (`-23.2%`, `3 of 3 days`).
- **Roundabouts (`24 h`, Round 1 `v8.1`):** `26.55 s` vs `29.45 s` (`-9.9%`, `3 of 3 days`).
- **Roundabouts (`24 h`, Round 2 check, `5 fresh days`, not pooled):** frozen `v8.1` `26.95 s` vs `30.93 s` (`-12.9%`, `5 of 5 days`).
- **Roundabouts (`24 h`, Round 2 `v9`, not promoted):** `27.02 s` vs `30.93 s` (`-12.6%`, `5 of 5 days`; `0.07 s` slower than `v8.1`).
- **RL study (E4 unseen `60 × 1 h`):** `rl_randmix` 3-seed mean `77.47 s` vs `bb_opt_mix` `64.81 s` (`+19.52%`, `4/60` RL wins).

## Intended Uses
- Testing adaptive, MPC, or RL traffic-signal controllers under identical hard safety rules.
- Reproducing GridSmith's published comparisons offline with `pandas`.
- Studying saturation limits and cases where tuned fixed-time matches or beats adaptive control.

## Out-of-Scope Uses
- Estimating real-world Chandigarh congestion, emissions, or travel-time savings.
- Deploying controller timings directly onto physical traffic lights.
- Evaluating pedestrian safety or lane-less two-wheeler filtering (not simulated).

## Limitations & Known Issues
See `KNOWN_ISSUES.md` (notably: synthetic demand, lane-based driving, no pedestrians, `v1-capsemantics` `+1 s` green-cap behaviour in crossings adaptive controller, historical `v5` roundabout bugs).

## Optional Raw Archive (`gridsmith-bench-raw`)
Raw tripinfo XML files (`5,686` in `results/`, `5,843` total `.xml`) are **not** bundled in this core release to keep downloads fast. See `dataset_release/gridsmith-bench-raw/` in `https://github.com/CognitoServe/GridSmith` for metadata and regeneration instructions.

## Versioning & Citation
- Version: `v1.10.0` (git tag `data-v1.10`).
- Repo: https://github.com/CognitoServe/GridSmith
- Live visual replay: https://cognitoserve.github.io/GridSmith/
- Cite using `CITATION.cff`.
