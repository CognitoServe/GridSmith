# Kaggle Dataset Form Text (`GridSmith-Bench v1`, tag `data-v1.10`)

Paste these exact fields when creating/uploading the dataset (private first). Zero credentials or CLI needed.

## Title (`15` chars — limit `6–50`)
```text
GridSmith-Bench
```

## Subtitle (`66` chars — limit `20–80`)
```text
Simulated Chandigarh-style traffic signal control benchmark (SUMO)
```

## Licence
- **`ODbL-1.0`** (Open Database License — required because the road geometry is derived from © OpenStreetMap contributors; repo source code is MIT and Eclipse SUMO is EPL-2.0).

## Tags
```text
traffic, transportation, simulation, reinforcement-learning, smart-cities, sumo
```

## Description (Markdown — paste verbatim)
```markdown
**Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.**

GridSmith-Bench v1 packages an offline, reproducible traffic-signal-control benchmark built on 6 connected junctions in Chandigarh, India (Dakshin Marg and Udyog Path) modelled both as 4-way crossings and as signalised roundabouts.

### Important note on `results/runs.csv`
`results/runs.csv` is the **evaluation set** (**3,506** validation and test runs); it **excludes tuning and exploration runs**.

### What is inside (`data-v1.10`)
- `networks/`: sanitized SUMO `.net.xml` files + configs (`chandigarh_3x2`, `chandigarh_rb6`) and OpenStreetMap `ODbL-1.0` attribution.
- `demand/`: reproducible mixed-traffic demand generators (cars, two-wheelers, autos, buses, trucks; lane-based only).
- `controllers/`: 10 versioned controller JSONs (tuned fixed-time baselines, GridSmith OAC v8.1 and v9, crossings OAC, default actuated, final RL policy, plus explicitly flagged defective `v5` roundabout controller).
- `results/`: `runs.csv` (3,506 rows), `paired_comparisons.csv`, `safety_audit.csv`, `seed_registry.csv`, `claims.json`, `rl_study_summary.json`, and 24 compressed per-vehicle `trips/*.csv.gz` tables (Kaggle shows the trips files decompressed as `.csv`; the release itself contains `.csv.gz`. Note: the 6 roundabout trip files are from pre-fix `v5`; `runs.csv` and `paired_comparisons.csv` include `v8.1` and `v9`).
- `replays/`: 10 gzipped binary `10 Hz` `.rbz` replays (roundabout replays exported with frozen **`v8.1`**, seed `1160113`).
- `loader/`: pandas-only helper module + offline `quickstart.ipynb` (reproduces 15/15 headline checks with no SUMO install).

### Headline findings (simulation only)
- **4-way crossings (24 h, Safe mode, 3 simulated days):** `63.23 s → 48.58 s` (`-23.2%`) vs tuned dual-ring fixed-time.
- **Signalised roundabouts (24 h, v8.1, 3 simulated days):** `29.45 s → 26.55 s` (`-9.9%`), mostly off-peak (`-12.9%`, 15/15). Morning peak is a tie (`+1.3%` round 1, `+3.3%` round 2). Evening is **unconfirmed** because a post-test validation scan found an `80 s` fixed-time cycle ~4% better than the `90 s` plan tested.
- **Safety audit:** `0` safety violations across `9,568,379` checked signal changes across the 4 repo raw-SUMO audit sets.
- **RL study (crossings):** On 60 unseen 1 h runs, parameter-shared PPO beat tuned fixed-time plans (`-16.8%` and `-18.2%`) but lost to GridSmith OAC (`+19.5%`, black-box search).

### What this dataset is NOT good for
- Predicting real Chandigarh travel times, congestion, or recommending live traffic-signal timings.
- Modelling pedestrians or lane-less Indian two-wheeler/auto filtering (lane-based driving only).

Author: Rehaan Khan. Source code (MIT), 3D replay viewer, and documentation: https://github.com/CognitoServe/GridSmith
Live 3D replay: https://cognitoserve.github.io/GridSmith/
```

## Notes
- Core release tag: **`data-v1.10`** (`dataset_release/gridsmith-bench-v1/`).
- No secrets, tokens, private paths, or raw multi-GB XML archives are included.
