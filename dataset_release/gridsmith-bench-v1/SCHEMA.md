# Data Dictionary (`SCHEMA.md`)

## `results/runs.csv` (one row per simulation run)
| Column | Type | Unit / Values | Description |
|---|---|---|---|
| `run_id` | string | unique | Synthetic row ID (`gsb_00001`…) |
| `network` | string | `chandigarh_3x2` / `chandigarh_rb6` | Network topology |
| `scenario` | string | e.g. `normal_morning`, `24h_day`, `stress_1.1x_morning` | Traffic scenario or stress test |
| `controller` | string | identifier | Controller (and safety mode suffix where applicable) |
| `controller_version` | string | e.g. `v8.1`, `v9`, `v1-capsemantics`, `v5-pre-fix` | Version tag |
| `seed` | int | seed ID | Random simulation seed |
| `seed_split` | string | `validation` / `burned-test` / `reserved-unused` | Split from `seed_registry.csv` |
| `test_round` | string | e.g. `round1_v81`, `round2_v9_24h`, `v6_parity_24h` | Evaluation batch |
| `demand_multiplier` | float/blank | multiplier | Relative demand multiplier (`1.0` nominal; blank where pattern varies) |
| `duration_s` | int | seconds | Measured duration (`3600` or `86400`) |
| `backlog_inclusive_delay_s` | float | seconds/vehicle | Mean delay including off-map pending entry queues |
| `avg_wait_s` | float/blank | seconds/vehicle | Mean stopped time (`speed < 0.1 m/s`) of completed vehicles |
| `throughput` | float/blank | veh/h (1 h) or veh (24 h) | Completed vehicles (blank if omitted in source CSV) |
| `stuck` | int/blank | vehicles | Unfinished/undeparted count (blank if omitted in source CSV) |
| `teleports` | int | count | SUMO teleport events |
| `collisions` | int | count | SUMO collision events |
| `collapsed` | bool | `True` / `False` | Throughput `<95%` or entry backlog growth `>25` |
| `bad_events` | int | count | `teleports + collisions + violations + int(collapsed)` |
| `known_issue` | string/blank | text | Known defect/caveat affecting this controller version |

## `results/paired_comparisons.csv`
| Column | Type | Description |
|---|---|---|
| `comparison_id` | string | Unique comparison identifier |
| `network` | string | `chandigarh_3x2` or `chandigarh_rb6` |
| `label` | string | Scenario/condition description |
| `baseline` | string | Reference baseline identifier |
| `candidate` | string | Compared controller identifier |
| `n` | int | Number of paired seeds/days |
| `baseline_mean_s` | float | Baseline mean `backlog_inclusive_delay_s` (s) |
| `candidate_mean_s` | float | Candidate mean `backlog_inclusive_delay_s` (s) |
| `mean_delta_s` | float | `candidate_mean_s - baseline_mean_s` (negative = faster) |
| `pct_change` | float | Percent change vs baseline |
| `ci95_lo_s` | float/blank | Lower 95% paired bootstrap CI (blank when `n < 10`) |
| `ci95_hi_s` | float/blank | Upper 95% paired bootstrap CI (blank when `n < 10`) |
| `wins` | string | Seed/day wins (`X/Y`) |
| `bad_events` | int | Disqualifying bad events on candidate |
| `verdict` | string | Strict badge verdict label |

## `results/safety_audit.csv`
`batch, network, audit_type, runs_audited, phase_changes_audited, safety_violations, teleports, collisions, note`.

## `results/seed_registry.csv`
`seed, seed_set, seed_split, purpose`.

## `results/trips/*.csv.gz`
Standard SUMO tripinfo columns: `id, vType, depart, departDelay, arrival, duration, routeLength, waitingTime, waitingCount, timeLoss, departLane, arrivalLane`.
