# Progress Log — FULL RUN v5 (Real Signalised Roundabouts)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."*
> Never write "validated in Chandigarh". Never call the winner "AI" unless it is the learned policy.

---

## PART 1: D2 Real Signalised Roundabout Pilot — **GATE P PASSED**

- **Rules documented:** `envs/roundabout_rules.md` (yellow `4 s`, all-red `2 s`, min green `8 s`, max green `60 s`, skip empty, ring-full gate `> 80%`, signals on ENTRIES ONLY — ring never red, give-way to circulating clockwise traffic, allowed sets `{single}` or `{NW, SE}` / `{NE, SW}`, removed right-vs-oncoming-straight).
- **Network built:** `network/roundabout_pilot/d2_pilot.net.xml` (real OSM radius `r = 33.3 m`, `0` `netconvert` warnings, `4` priority merge nodes `state='M'` ring / `'m'` entry, `4` entry TLS nodes `16 m` upstream).
- **Unit tests (`tests/test_roundabout_rules.py`):** **`10/10 OK`** (`0.53 s`, one dedicated test per rule).
- **Attempt 1 caught 2 real issues:** (1) `ActuatedRoundaboutController` lacked `served_in_visit`, allowing busy `MAIN` entries to starve `CROSS` (`tel=8`, `maxW=802 s`); (2) `tau = 1.0 s` caused a `-0.36 m` Krauss curved-ring merge overlap (`col=2`).
- **Attempt 2 fixed both cleanly** (`served_in_visit` + `car/2W tau=1.1 s`, `auto tau=1.2 s`) — **`GATE P: PASS`** (`8/8` runs, `0` tel, `0` col, `0` viol, `0` collapsed, `0` ring stuck):
  - `low` (`250/250/100/100`): `fixed_time` **`6.32 s`** (`maxW=44 s`, `ring_occ=0.027`) · `actuated` **`11.96 s`** (`maxW=92 s`, `ring_occ=0.028`)
  - `peak` (`850/350/220/220`): `fixed_time` **`9.86 s`** (`maxW=65 s`, `ring_occ=0.077`, `max=0.218`) · `actuated` **`15.95 s`** (`maxW=101 s`, `ring_occ=0.078`, `max=0.249`)
- **Full 6-roundabout network built:** `network/chandigarh_rb6/chandigarh_rb6.net.xml` (`0` `netconvert` warnings; real OSM radii `D1=43.5 m`, `D2–U3=33.2–33.3 m`; circulating ring speed set to IRC-65 `7.50 m/s` = `27 km/h` and `car/2W/auto tau=1.2 s` after catching a `-0.70 m` discrete-step overlap on `D3_ring_SW_NW_2`; guesses flagged in `notes/manual_edits_v5_roundabouts.md`).

---

## PART 2: 6-Roundabout Baselines, Residual PPO & Gate A2 — **STOPPED AT GATE A2**

- **Locked demand (before any AI/algorithm run, `scale = 0.90` in `config/chandigarh_rb6.toml`):**
  - `morning`: `990 / 360 / 198 vph` (`3,888 vph` total) | `evening`: `360 / 990 / 198 vph` | `offpeak`: `270 / 270 / 79 vph` (`1,554 vph`, `40.0%`).
- **Actuated fixes applied before final tuning (0 safety rule changes):**
  1. Concurrent partner green (`envs/roundabout_env.py`): opposite non-conflicting partner no longer locks itself out while partner stays green (recall probes still end after `min_green`).
  2. Realistic detection zone (`detector_zone_m: 50 m -> 25 m`) so moving vehicles don't mask `gap < 3.6 s`.
  3. All `10/10` roundabout safety rule tests pass (`0.302 s`).
- **Validation tuning (`v5_val_5`, `30/30` confirmed runs `0` collapsed / `0` tel / `0` col / `0` viol):**
  - `current_style_ft` (ASSUMPTION, cycle `90 s`): `M=36.78 s` (`C90_D58_U56_O0`), `E=32.22 s` (`C90_D53_U56_O0`), `O=26.05 s` (`C90_D45_U45_O0`), overall **`31.69 s`**.
  - `bb_opt_coord_actuated` (optimisation-based): `M=46.49 s`, `E=41.19 s`, `O=22.76 s`, overall **`36.81 s`**.
- **Residual PPO 3-seed training (`55.0 min`, `--sim-cycles 9600`, `57.6k` SB3 steps/seed, residual around `bb_opt` incl. `ext`, `gap`, `caps`):**
  - `seed=1130000`: `rb6_res_57600_steps`, `val_bl_s = 37.131 s`, `0` tel/col/viol/col, **qualified**.
  - `seed=1140000`: `rb6_res_19200_steps`, `val_bl_s = 37.623 s`, `0` tel/col/viol, `1` collapsed, **not qualified**.
  - `seed=1150000`: `rb6_res_57600_steps`, `val_bl_s = 36.572 s`, `0` tel/col/viol/col, **qualified** (beats `bb_opt` on val).
- **Gate A2 Evaluation on NEVER-USED `v5_test_15` (`270/270` raw XMLs verified, `max|d_wait| = 0.00005 s`, `max|d_bl| = 0.0 s`):**

| Controller | Overall `bl_delay_s` | Morning | Evening | Off-Peak | `max_wait_s` | `tel` | `col` | `viol` | `collapsed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`current_style_ft`** (ASSUMPTION) | **`30.93 s`** | **`34.98 s`** | **`31.79 s`** | `26.01 s` | **`179.9 s`** | **`0`** | **`0`** | **`0`** | **`0/45`** |
| `default_actuated` | `125.55 s` | `177.36 s` | `150.96 s` | `48.33 s` | `362.4 s` | `0` | `0` | `0` | `30/45` |
| `bb_opt_coord_actuated` (optimisation-based) | `36.40 s` | `44.64 s` | `41.94 s` | **`22.63 s`** | `236.5 s` | **`2`** | `0` | `0` | `0/45` |
| `residual_ppo_s1130000` | `35.77 s` | `43.36 s` | `41.13 s` | `22.82 s` | `228.0 s` | **`2`** | `0` | `0` | `0/45` |
| `residual_ppo_s1140000` | `36.44 s` | `44.07 s` | `41.70 s` | `23.55 s` | `238.3 s` | **`2`** | `0` | `0` | `0/45` |
| `residual_ppo_s1150000` | `36.23 s` | `43.65 s` | `41.54 s` | `23.51 s` | `239.5 s` | **`2`** | `0` | `0` | `0/45` |
| `residual_ppo_3seed` (mean ± sd) | `36.15 ± 0.34 s` | `43.69 s` | `41.46 s` | `23.30 s` | — | **`6`** | `0` | `0` | `0/135` |

- **Paired 95% bootstrap CIs (`bl_delay_s`, negative = A better):**
  - `bb_opt_coord_actuated` vs `current_style_ft`: **`+5.48 s (+17.70%)`**, `CI=[+3.52, +7.40] s`, wins **`15/45`** (15/15 off-peak, 0/30 peak).
  - `residual_ppo_3seed` vs `current_style_ft`: **`+5.22 s (+16.87%)`**, `CI=[+3.45, +6.96] s`, wins **`15/45`** (15/15 off-peak, 0/30 peak).
  - `residual_ppo_3seed` vs `default_actuated`: **`-89.40 s (-71.21%)`**, `CI=[-103.63, -74.84] s`, wins **`45/45`**.
  - `residual_ppo_3seed` vs `bb_opt_coord_actuated`: `-0.26 s (-0.70%)`, `CI=[-0.69, +0.16] s`, wins `26/45` (within noise).
- **GATE A2 RESULT: STOPPED (FAIL on 2 things — reported honestly):**
  1. **`tel = 2` on `morning` seed `1172757`** for `bb_opt` AND all 3 `residual_ppo` seeds (both vehicles at `D1` `CROSS`: `r_2850` on `S1_SW_to_D1_1` at `t=511 s` and `r_3467` on `U1_to_D1_1` at `t=513 s`, `waited too long (yield)` > `300 s`, inherited from `D1` `coord_yield_cross` window + `16 s` cap). `0` collisions, `0` violations, `0` collapses on all 4 tuned candidates.
  2. **Algorithm vs `current_style_ft`:** On **2-phase signalised roundabouts**, there are NO right-turn phases to skip. A genuinely strong `90 s` fixed-time plan holds arterial green solidly (`53–58 s`) and **beats** both `bb_opt` and `residual_ppo` by **`~9–10 s` in morning/evening peaks**, while `bb_opt` (`22.63 s`) and `residual_ppo` (`23.30 s`) beat `current_style_ft` (`26.01 s`) by **`-10.4%` to `-13.0%` off-peak**.
- **Pre-built for Parts 3 & 4 (not yet run, waiting for owner decision):** `agents/v5_part3_robustness.py`, `agents/v5_export_docs_replay.py`, `docs/index.html`, `docs/vendor/`, `docs/data/network_geom.json`.

---

## PART 2b — PART A: Fairness Guard (Rule 12) — **DONE & VERIFIED**

- Added `cross_fairness_wait_s` (Rule 12 in `envs/roundabout_rules.md`, enforced in `envs/roundabout_env.py`, unit test `test_cross_fairness_guard_stops_coord_yield`, **`11/11` tests pass in `0.770 s`**).
- Swept `{0, 60, 90, 120} s` strictly on `v5_val_5` (`60` runs): **`60.0 s`** won (`bl_delay = 36.405 s`, `mean_max_wait = 217.0 s`, `0` tel/col/viol/collapsed) vs `0 s` (`36.815 s`), `90 s` (`36.905 s`), `120 s` (`36.815 s`). Locked `cross_fairness_wait_s = 60.0` in `config/chandigarh_rb6.toml` and `envs/roundabout_env.py`.
- Read-only explanatory check on burned `morning` seed `1172757`: `thr=0 s` had `tel=2, maxW=320 s, bl=45.06 s` → **`thr=60 s` achieved `tel=0, maxW=226 s, bl=40.44 s`** (`-94 s` max wait, `-4.62 s` delay, starvation gone).
- **25 brand-new never-used seeds grep-verified (`git grep -wE` = 0 hits):** `v5_p2b_test_15` (`1310113..1339657`) and `v5_p2b_surprise_10` (`1410113..1429091`).

---

## PART 2b — PART B: Widened Adaptive Controller & 3-Seed Residual PPO — **DONE (VAL)**

- Fixed 2 real transition inefficiencies in `envs/roundabout_env.py` (0 safety rule changes, `11/11` tests pass): off-by-1 `pair_clear`/`foes_clear` dead tick + synchronized cap-exit when partner started later.
- Added 3 widened knobs inside safety rules + Rule 12 (`main_min_hold_s` `[0,55]`, `cross_call_threshold` `[1,10]`, `min_cycle_s` `[0,120]`); NO `hybrid_tod`. `current_style_ft` kept strictly untouched.
- **Widened `bb_opt` (`v5_val_5`, `30/30` clean, `0` tel/col/viol/collapsed):**
  - `morning`: **`38.31 s`** (`hold=(36,38)`, `thr=(6,2)`, `mincyc=56`) — down from `46.49 s`
  - `evening`: **`32.60 s`** (`hold=(40,36)`, `thr=(1,1)`, `mincyc=55`) — down from `41.19 s`
  - `offpeak`: **`19.16 s`** (`hold=(9,0)`, `thr=(2,1)`, `mincyc=15`) — **`-26.4%`** vs `current_style_ft` `26.05 s`
  - Overall: **`30.02 s`** vs `current_style_ft` `31.69 s` (**`-1.67 s`, `-5.3%`**).
- **Widened residual PPO (`62-D -> 12-D`, `42.7 min`, `9,600` cycles / `57.6k` SB3 steps/seed, `v5_val_5`):**
  - `seed=1130000`: `rb6w_res_19200_steps`, `val_bl_s = 31.146 s`, `wait = 30.862 s`, `0` tel/col/viol, `1` collapsed (not qualified).
  - `seed=1140000`: `rb6w_res_38400_steps`, `val_bl_s = 31.592 s`, `wait = 30.525 s`, `0` tel/col/viol, `1` collapsed (not qualified).
  - `seed=1150000`: `rb6w_res_57600_steps`, `val_bl_s = 30.079 s`, `wait = 29.840 s`, `0` tel/col/viol/col (**qualified**).
  - 3-seed val mean ± sd: **`30.94 ± 0.78 s`** `bl_delay` (`30.41 ± 0.52 s` wait).

---

## PART 2b — PART C: Fresh-Seed & Surprise Suite — **GATE C2 REPORT (STOPPED HERE, `docs/` UNTOUCHED)**

- **Fresh never-used seeds (`git grep -wE` = 0 hits):** `v5_p2b_test_15` (`1310113..1339657`, normal `15 × 3`), `v5_p2b_surprise_10` (`1410113..1429091`, mismatch/stress/robustness `10` each). Total: **`915` episodes + `3 × 24 h` runs** (`56.0 min`).
- **Normal Overall (`v5_p2b_test_15`, 45 runs/ctrl — ALL tuned controllers `0` tel / `0` col / `0` viol / `0` collapsed):**
  - **`residual_ppo_3seed`:** **`29.485 ± 0.299 s`** (`s1130000: 29.822 s`, `s1140000: 29.383 s`, `s1150000: 29.251 s`; `0/135` col, `0` tel/col/viol).
  - **`bb_opt_widened` *(optimised adaptive control)*:** `29.835 s` (`0/45` col, `0` tel/col/viol).
  - **`current_style_ft` *(untouched, ASSUMPTION)*:** `30.887 s` (`0/45` col, `0` tel/col/viol).
  - **`default_actuated` *(ext=2, gap=3)*:** `112.791 s` (`30/45` col, `1` tel, `2` col).
- **Normal Paired 95% Bootstrap CIs (`n=45`, `bl_delay_s`, negative = A better):**
  - `residual_ppo_3seed` vs `current_style_ft`: **`-1.402 s (-4.54%)`**, `CI=[-2.647, -0.181] s`, wins `19/45`.
  - `residual_ppo_3seed` vs `bb_opt_widened`: **`-0.350 s (-1.17%)`**, `CI=[-0.696, -0.037] s`, wins `23/45` *(tiny but statistically real; all 3 PPO seeds individually beat `bb_opt_widened`!)*.
  - `residual_ppo_3seed` vs `default_actuated`: **`-83.306 s (-73.86%)`**, `CI=[-95.613, -70.790] s`, wins `45/45`.
  - `bb_opt_widened` vs `current_style_ft`: `-1.053 s (-3.41%)`, `CI=[-2.437, +0.319] s`, wins `18/45` *(crosses 0)*.
- **24-hour run (`s=1410113`):** `bb_opt_widened` **`29.53 s`** (`46,071` veh, `0/0/0`) vs `current_style_ft` `30.31 s` (`46,067`, `0/0/0`) vs `default_actuated` `74.77 s` (`46,058`, `0/0/0`).
- **Key honest findings:**
  - **`"way better"` (`≥10%` & CI excludes `0` vs `current_style_ft`) applies ONLY to `normal_offpeak`:** `bb_opt_widened` **`-27.46%`** (`19.11 s` vs `26.35 s`, `15/15`), `residual_ppo_3seed` **`-26.10%`** (`19.47 s`, `15/15`).
  - **In peaks (`morning`/`evening`)**, `current_style_ft` still beats both (`+5.28% / +2.65%` vs `ppo3`, `+8.07% / +4.03%` vs `bb_opt`), even under `mm_rand25_morning` (`37.72 vs 41.04/42.42 s`) and `mm_evening_on_morning_plan` (`34.01 vs 34.41/37.12 s`).
  - **`outage_10m` exposed a weak fallback:** falling back to `default_actuated` caused `+40.4% / +45.0%` delay jumps (`2/10` collapses on `bb_opt`). A real deployment fallback should switch to `current_style_ft`, not uncalibrated `default_actuated`.
  - **Correlated `10%` failure (`optA_only` & `optA_180`):** **`0` tel / `0` col / `0` viol** on all `10` seeds (unlike v4's 4-phase crossings, 2-phase roundabouts have no isolated low-volume right-turn phases).
  - **Non-zero bad events in extreme stress:** `current_style_ft`: `1` tel (`stress_lane_block_15m` `s=1414319`); `residual_ppo_s1150000`: `1` tel + `2` col (`stress_plus35` `s=1416429`) and `1` tel (`stress_lane_block_15m` `s=1426979`); **`bb_opt_widened`: `0` bad events across ALL `165` runs (`45` normal + `120` surprise/robustness)!**
- Full CSVs/JSONs saved in `results/v5_roundabouts/partC_gate_c2/`. **STOPPED at Gate C2 as requested; `docs/` untouched.**

---

## ROUND 3 — FINAL FAIRNESS CHECK — **STOPPED AT GATE C3 (`docs/` UNTOUCHED)**

- **Part 1 (Independent RAW-SUMO audit, `60eb9e3`):** **`0` violations across `32,085` phase changes** (`9` full 1 h runs across `current_style_ft`, `bb_opt_widened`, `residual_ppo_s1150000`). `12/12` tests pass (shared `RoundaboutKernel` proof). `current_style_ft` before vs after fix identical (`|Δ| ≤ 0.0005 s`).
- **Part 2 (Fair FT `30–120 s`, `128` evals/scenario on `v5_val_5`, `b5c578e`):** **`offpeak` discovered `cyc = 34 s`, `D=(12,10), U=(12,10)` → `14.59 s`**, completely erasing `bb_opt_widened`'s off-peak advantage (`19.16 s`)! `morning`: `cyc=93 s D=(60,21) U=(60,21)` (`42.88 s`, `1/5` col); `evening`: `cyc=101 s D=(60,29) U=(60,29)` (`40.86 s`, `0/5` col).
- **Part 3 (Outage fallback fix):** Switched outage fallback to `ft_retuned_30_120`: **`41.40 s` (`0/10` col, `0` bad)** vs old `default_actuated` fallback **`111.45 s` (`10/10` col)** — `-70.05 s` improvement!
- **Part 4 (Fresh seeds `v5_r3_test_15`, `v5_r3_out_10`, `v5_r3_24h_3` — `525` episodes + `21` 24 h runs, `73.3 min`):**
  - **ZERO teleports, ZERO collisions, ZERO safety violations across ALL `525` episodes AND ALL `21` 24-hour runs!**
  - **HEADLINE 24-HOUR (`bl_delay_s`, 3 seeds):**
    - `ft_retuned_30_120`: **`31.041 ± 0.983 s`**
    - `bb_opt_widened` *(frozen `"optimised adaptive control"`)*: **`31.056 ± 0.840 s`** (`+0.05%`, `CI=[-0.298, +0.498] s`, `2/3` wins — **dead tie!**)
    - `residual_ppo_3seed`: `31.793 ± 1.167 s` (`+2.42%` vs FT, `+2.37%` vs `bb_opt`, `0/3` wins)
    - `ft_best_val` *(ref: best `v5_val_5` FT per scenario)*: **`28.524 ± 2.034 s`** (beats `bb_opt` by `-2.53 s / -8.9%`, `3/3` wins, and beats `bb_opt` in EVERY tested scenario!)
    - `default_actuated` *(ref)*: `321.134 ± 4.953 s`.
- **Part 5 (Freeze):** `bb_opt_widened` frozen as `"optimised adaptive control"`; SHA-256 recorded in `results/v5_roundabouts/round3/SHA256SUMS.txt`. **STOPPED at Gate C3; `docs/` untouched.**
