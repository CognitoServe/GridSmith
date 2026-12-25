# GridSmith `v9` Report — Roundabout Improvement Round (Round 2)

> **Claim label:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

**Verdict (Protocol G):** **Round 2 (`v9`) did not beat Round 1 (`v8.1`).** On the exact same 5 fresh 24 h days, `v9` scored **`27.02 s`** vs `v8.1` **`26.95 s`** (`+0.07 s` slower), and on the exact same 15 fresh morning seeds `v9` scored **`41.74 s`** vs `v8.1` **`39.38 s`** (`+2.36 s` slower, `1/15` collapsed on seed `6216429`). Therefore **`v8.1` remains the headline roundabout result** and `v9` is recorded honestly as Round 2.

## 1. Safety & Equivalence

- **No safety rule changed:** yellow `4 s`, all-red `2 s`, min green `8 s`, max green `60 s`, ring-full gate `80%`, no conflicting greens.
- **Crossings untouched:** `envs/grid_3x2_env.py` (`v1-capsemantics`) and all crossing results were not modified.
- **Equivalence check after adding all `v9` optional modes (default `False`):** **`ALL_PASS=True`** (`+0.000 s` across `30/30` validation runs, exact matching switches/h).
- **Frozen config hash (`frozen_v9_configs.json`):** `d1e9f2b0f9a8f3d1...` (full SHA-256 in `results/v9_roundabouts/frozen_v9_configs.sha256`).

## 2. Step A — Morning Diagnosis Summary (`10` val seeds)

See [V9_MORNING_DIAGNOSIS.md](file:///d:/Traffic_Management/notes/V9_MORNING_DIAGNOSIS.md) and plots ([v9_morning_arm_breakdown.png](file:///d:/Traffic_Management/notes/v9_morning_arm_breakdown.png), [v9_morning_queue_timeseries.png](file:///d:/Traffic_Management/notes/v9_morning_queue_timeseries.png)).

- `CROSS` arms carry `~2.2×` more total waiting time than `MAIN` (`~99,500` vs `~45,500` veh-s/h).
- Boundary `D3_SE` (`956` veh/h, `6.04` avg queue) and `U3_SE` (`977` veh/h, `2.07` avg queue) are `~2×` busier than interior `SE` entries (`0.47–0.75` avg queue).
- Uncoordinated `v8.1` (`coord_strength = 0.0`) increased interior `SE` delay (`U1_SE +114%`, `D1_SE +65%`, `U2_SE +52%`, `D2_SE +35%`).
- Ring-full gate (`80%`) fired **`0.0` times** (`ring_occ_mean = 0.084`).

## 3. Steps B & C — Hypotheses & Validation Results (`VAL_15`, equal `63`-eval budget)

All 3 ideas implemented as optional default-`False` flags in [roundabout_env.py](file:///d:/Traffic_Management/envs/roundabout_env.py):

| Scenario | Candidate | `VAL_15` delay | Δ % vs best FT | Wins | What happened |
|---|---|---:|---:|---:|---|
| **Morning** | `ft_old` = `ft_per_j` | **`35.78 s`** | — | — | Equal-budget per-junction FT search did not beat `ft_old`. |
| Morning | `ad_v81` (Round 1) | `37.03 s` | `+3.49%` | `5/15` | Baseline adaptive. |
| Morning | Idea 1: `per_j_params` | `37.59 s` | `+5.06%` | `6/15` | **Did not help** — 6× larger search space diluted `63`-eval budget. |
| Morning | Idea 2: `queue_adaptive_hold` | `37.03 s` | `+3.50%` | `5/15` | **Did not help** — early releases (`6,266/h`) cut `MAIN` green without beating FT. |
| Morning | **Idea 3: `upstream_platoon_hold`** | **`36.71 s`** | `+2.60%` | `5/15` | **Best morning val adaptive** (`−0.32 s` vs `v8.1`, CI `[−0.25, +2.09]`, `plat=4/h`). |
| Morning | Combined (1+2+3) | `38.02 s` | `+6.28%` | `3/15` | **Worst** — combined knobs diluted search further. |
| **Evening** | `ft_old` = `ft_per_j` | `31.95 s` | — | — | — |
| Evening | **`ad_v81` (Round 1)** | **`31.04 s`** | **`−2.85%`** | **`10/15`** | **Kept** — beat `ad_v9` (`33.01 s`). |
| **Off-Peak** | `ft_old` = `ft_per_j` | `14.60 s` | — | — | — |
| Off-Peak | **`ad_v81` (Round 1)** | **`12.56 s`** | **`−13.95%`** | **`15/15`** | **Kept** — beat `ad_v9` (`12.76 s`). |

## 4. Step D — Demand Sweep (`1.1×–1.4×`, **assumed** multipliers, `VAL_10`)

| Multiplier (assumed) | `FT` bl (occ, col/10, tel) | `AD v9` bl (occ, col/10, tel) | Δ % |
|---|---:|---:|---:|
| **`1.1×`** | `61.47 s` (`0.093`, `8/10`, `0`) | `63.72 s` (`0.094`, `6/10`, `0`) | `+3.66%` |
| **`1.2×`** | `106.29 s` (`0.101`, `10/10`, `0`) | `107.15 s` (`0.101`, `10/10`, `0`) | `+0.81%` |
| **`1.3×`** | `167.11 s` (`0.108`, `10/10`, `0`) | `168.30 s` (`0.108`, `10/10`, `0`) | `+0.71%` |
| **`1.4×`** | `229.19 s` (`0.112`, `10/10`, `0`) | `222.64 s` (`0.114`, `10/10`, `0`) | `−2.86%` |

- **Collapse starts at `1.1×` for BOTH `FT` and `AD`.** Adaptive control **does NOT raise the collapse point** (entry approaches saturate while the ring itself is only `9.3–11.4%` full).
- Because all 4 levels collapsed in validation, `v9_stress_test_15` was **not** run and stays reserved/unused.

## 5. Steps E & F — Fresh-Seed Test (Used ONCE, now burned in [seed_registry.md](file:///d:/Traffic_Management/notes/seed_registry.md))

| Condition | `ft_best_val_v9` | `bb_opt_v9` (R2) | `bb_opt_v81` (R1 ref) | Δ % vs FT (`v9`) | 95% CI / Days | Wins | Verdict |
|---|---:|---:|---:|---:|---|---:|---|
| **24 h (`n=5`, `0..86400 s`)** | `30.93 s` | `27.02 s` | **`26.95 s`** | `−12.6%` | **`5 of 5 days`** *(no CI for `n<10`)* | `5/5` (`3/5` vs `v8.1`) | R2 `0.07 s` slower than `v8.1` |
| Morning (`n=15`) | **`38.12 s`** | `41.74 s` | `39.38 s` | `+9.50%` | `[+1.54, +5.91]` | `2/15` | `disqualified (bad events)` (`1/15` col on `6216429`; `v8.1` also `1/15` col) |
| Evening (`n=15`) | `33.35 s` | **`32.06 s`** | **`32.06 s`** | **`−3.86%`** | `[−2.69, −0.23]` | **`11/15`** | **`OAC wins (<10%)`** |
| Off-Peak (`n=15`) | `14.66 s` | **`12.60 s`** | **`12.60 s`** | **`−14.05%`** | `[−2.25, −1.87]` | **`15/15`** | **`way better`** |

- **Metric bugfix disclosed:** the initial `v9` 24 h run omitted `warmup_s=0.0, total_s=86400.0` in `compute_bl_delay`, accidentally measuring `[00:05, 01:05]` (`13.70 s` vs `7.83 s`). Recomputed cleanly with `agents/v9_fix_24h_metric.py` over the exact same 5 deterministic days and frozen configs; `1 h` runs were untouched.
- **Independent raw-SUMO audit:** **`150` runs · `3,073,684` phase changes checked · `0` safety violations · `0` teleports · `0` collisions.**

## 6. Honest Weaknesses & Key Takeaway

- **Why morning peak still resists improvement:** At `1.0×` locked demand, boundary `D3_SE` / `U3_SE` approaches already sit at ~90–95% of entry capacity (`1.1×` collapses both controllers!). With **no physical spare green** inside the 60 s cap and `8 s` min-green / `6 s` clearance safety rules, expanding the parameter space (`per_j_params`) hurts generalisation from validation (`36.71 s`) to fresh test seeds (`41.74 s`, `1/15` collapse).
- **Roundabout test rounds tracked transparently:** **Round 1 (`v8.1`) remains current headline** (`26.55 s` vs `29.46 s`, `−9.9%`, `3 of 3 days`); **Round 2 (`v9`)** is published alongside it on `methodology.html` and in `claims.json`.
