# Chandigarh-Style Traffic Signal Control — Simulation & 3D Comparison (`v6`)

**Live demo:** https://cognitoserve.github.io/Traffic_Management/

> **CLAIM LABEL:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

## TL;DR (5 Lines)
1. Side-by-side **zero-CDN Three.js 3D replay** (`docs/`) on two real-geometry 6-junction Chandigarh road networks built from OpenStreetMap (`ODbL`).
2. **4-phase flat crossings (`v4`):** after fixing dual-ring lead-lag phase parity, **optimised adaptive control** (`optA_m6_180`) beats dual-ring fixed-time by **`−23.16%`** over 24 h (`3/3` wins, `0` bad events).
3. **Signalised roundabouts (`v5`):** honest counter-example — **well-tuned fixed-time wins or ties** over 24 h (`28.52 s` vs `31.06 s`) because there are no right-turn phases to skip.
4. Winner is named **optimised adaptive control** (NOT "AI"), because a non-AI black-box optimiser outperformed 3-seed PPO by `~22–24%` over 24 h.
5. Every claim number below is generated programmatically from `docs/data/claims.json` (`agents/v6_build_claims.py`) so prose can never outrun data.

![20-second side-by-side preview (Morning Peak, Seed 2231203)](docs/preview.gif)

*Interactive 2D minimaps (`v6.1`, toggle with **`N`**) show live approach signals, real SUMO queue rings (`0–5` / `6–14` / `15+`), hover metrics, and click-to-fly across both tabs — [Minimap screenshot](notes/v61_minimap_crossings.png).*

*[MP4 version](docs/preview.mp4) · [Social preview card](docs/social_preview.png) · [Demand sweep chart](docs/data/demand_sweep.svg)*

## Run the 3D Page Locally (One Command)

```powershell
python -m http.server 8090 --directory docs --bind 127.0.0.1
```

Then open `http://127.0.0.1:8090/` in a modern browser. Everything in `docs/` (`~43 MB`, zero external CDN) runs completely offline with bundled `Three.js` (`MIT`) and checksum-verified `10 Hz` replays (`docs/data/SHA256SUMS.txt`).

### Enable GitHub Pages
- **Note on visibility:** On GitHub's free plan, **the repository must be Public** to enable GitHub Pages (private repos require GitHub Pro/Team).
- In GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main`, Folder: `/docs` → Save.**
- Live URL pattern once enabled: `https://cognitoserve.github.io/Traffic_Management/`
- All asset paths are strictly relative (`./data/...`, `./vendor/...`) and verified from a fresh `git clone` served under `/Traffic_Management/` (`17/17` OK, `0` console errors, `0` failed requests).

### Real Hardware GPU Performance (Hero Crossing Tab, Both Panels, `1280×800`)
Measured in **Headless Chrome `159.0.0.0` (Direct3D 11 ANGLE hardware WebGL — NOT SwiftShader)**. Windows Optimus routed Chrome to the laptop's integrated **`Intel(R) UHD Graphics`** GPU (the discrete RTX 3050 is faster still):

| Quality Preset | Avg FPS (`v6.1` w/ minimaps) | p95 FPS | JS Heap Memory |
|---|---:|---:|---:|
| **Low** | **32.4 FPS** | 24.0 FPS | 41.3 MB |
| **Medium** *(default)* | **33.3 FPS** | 28.7 FPS | 42.2 MB |
| **High** | **39.1 FPS** | 28.6 FPS | 35.6 MB |

## Verified Results Summary (`backlog-inclusive delay`, `0` bad events)

> Strict wording rule: **`way better`** is used **ONLY** where the paired 95% CI excludes `0`, delay reduction on backlog-inclusive delay (`bl_delay_s`) is **`>= 10%`**, and `teleports = collisions = safety_violations = 0`.

<!-- CLAIMS:START -->
**Decision B (Path 1)** — generated directly from `docs/data/claims.json` (`agents/v6_build_claims.py`).
Every badge compares strictly against the **best fixed-time plan on validation** (`crossings: dr_ft`, `roundabouts: ft_best_val`). Non-best baselines appear below with **no badge**.

### 4-Phase Crossings (`v4` vs `dr_ft` Best Validation FT, `GATE X2`, `0` Bad Events)

| Condition | `dr_ft` (best FT) | Adaptive (`bb_opt`) | Δ % vs `dr_ft` | 95% CI (s) | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h headline (optA_only default, n=3) | 63.23 s | **42.02 s** | **-33.55%** | [-22.18, -19.95] | 3/3 | `way better` |
| 24 h headline (optA_m6_180 max-safety, n=3) | 63.23 s | **48.58 s** | **-23.16%** | [-15.82, -12.42] | 3/3 | `way better` |
| Normal Morning (m6_180, n=15) | 72.89 s | **64.86 s** | **-11.02%** | [-9.64, -6.37] | 15/15 | `way better` |
| Normal Evening (m6_180, n=15) | 81.55 s | **60.55 s** | **-25.75%** | [-23.13, -18.91] | 15/15 | `way better` |
| Normal Off-Peak (m6_180, n=15) | 39.59 s | **33.47 s** | **-15.47%** | [-6.75, -5.51] | 15/15 | `way better` |
| Random ±25% Morning (m6_180, n=10) | 71.91 s | **61.04 s** | **-15.11%** | [-13.27, -8.10] | 10/10 | `way better` |
| Random ±25% Evening (m6_180, n=10) | 91.35 s | **62.21 s** | **-31.90%** | [-39.84, -20.45] | 10/10 | `way better` |

- **Max-safety cost (`optA_m6_180` vs `optA_only`, 24 h):** `42.02 s` → `48.58 s` (`+6.56 s`, `+15.61%`).
- **Correlated 10% failure teleports (Round 4):** `optA_only` = FT `0`, `bb_opt` `42`, PPO `97`, untuned `default_actuated` `39`; **`optA_m6_180` = `0 / 0 / 0 / 0`**.
- **One-junction Webster hand check:** sim **`29.89 s`** vs Webster **`26.39 s`** (ratio **`1.13`**, `1076` trips).
- **Phase parity note:** adding lead-lag pairs cut FT 24 h delay from `91.99 s` → `63.23 s` (`81.2%` of the legacy gap came from collapse hours `[8, 9, 17, 18, 19, 20]`).

### Demand Sweep — Crossings Morning (`10` fresh seeds/scale, vs `dr_ft` re-tuned per scale)

| Scale | `dr_ft` Cycle | `dr_ft` Delay | Adaptive (`m6_180`) | Δ % | 95% CI (s) | Wins | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.50 | 68 s | 65.04 s | **46.33 s** | **-28.76%** | [-26.04, -12.57] | 10/10 | `way better` |
| 0.65 | 130 s | 67.15 s | **55.58 s** | **-17.23%** | [-12.91, -10.28] | 10/10 | `way better` |
| 0.75 | 140 s | 74.06 s | **62.19 s** | **-16.02%** | [-13.48, -10.08] | 10/10 | `way better` |
| 0.90 | 140 s | 87.62 s | **79.33 s** | **-9.46%** | [-11.06, -5.78] | 10/10 | `under 10%` |

### 6 Signalised Roundabouts (`v5` Round 3 vs `ft_best_val` Best Validation FT)

> Roundabouts (v5, vs ft_best_val): FT wins 4/6 scenarios (24 h: 28.5 s vs 31.1 s, +8.9%, 0/3 wins) and ties 2/6 (±25% mismatch) — 0 'way better' rows.

| Condition | `ft_best_val` (best FT) | Adaptive (`bb_opt_widened`) | Δ % vs `ft_best_val` | 95% CI (s) | Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 24 h headline (n=3) | **28.52 s** | 31.06 s | +8.88% | [+1.00, +3.86] | 0/3 | `FT wins` |
| Normal Morning (n=15) | **35.16 s** | 38.54 s | +9.61% | [+2.11, +4.66] | 1/15 | `FT wins` |
| Normal Evening (n=15) | **32.52 s** | 33.66 s | +3.50% | [+0.22, +2.09] | 4/15 | `FT wins` |
| Normal Off-Peak (n=15) | **14.68 s** | 19.45 s | +32.50% | [+4.52, +5.02] | 0/15 | `FT wins` |
| Random ±25% Morning (n=10) | **49.13 s** | 52.95 s | +7.78% | [-1.15, +7.56] | 1/10 | `within noise / tie` |
| Random ±25% Evening (n=10) | **39.19 s** | 39.96 s | +1.96% | [-2.17, +3.29] | 2/10 | `within noise / tie` |

### Reference Baselines (Labelled Only — NO Verdict Badge)

| Network | Baseline | 24 h Delay | Note |
|---|---|---:|---|
| Crossings (v4, 24 h) | `Legacy 4-phase FT (no lead-lag)` | 91.99 s | pre-parity ref; NO badge |
| Crossings (v4, 24 h) | `default_actuated (untuned)` | 57.32 s | untuned ref (Round 4); NO badge |
| Crossings (v4, 24 h) | `PPO 3-seed (optA_only)` | 52.69 s | 0/3 vs bb_opt (Round 4); NO badge |
| Crossings (v4, 24 h) | `PPO 3-seed (optA_m6_180)` | 60.85 s | 0/3 vs bb_opt (Round 4); NO badge |
| Roundabouts (v5, 24 h) | `ft_retuned_30_120 (not best FT)` | 31.04 s | non-best FT ref; NO badge |
| Roundabouts (v5, 24 h) | `default_actuated (untuned)` | 321.13 s | untuned ref; NO badge |
| Roundabouts (v5, 24 h) | `PPO 3-seed (residual)` | 31.79 s | 0/3 vs bb_opt; NO badge |

*Independent raw-SUMO timing audit (Roundabouts): **`0 / 32,079`** violations.*
<!-- CLAIMS:END -->

## Method & Safety Rules (Never Learned, Enforced Every 1 s Tick)

- **Crossings (`v4`, `envs/grid_3x2_env.py`):** `8` dual-ring safe pairs (left-hand traffic; right turn never green with oncoming straight), `yellow = 4 s`, `all-red = 2 s`, `min_green = 8 s`, `max_green = 60 s`, skip empty movements, `80%` downstream spillback gate, Option A vehicle-accounting recall (`optA_only` default; `optA_m6_180` max-safety mode adds a `180 s` probe green for minor/right-turn lanes).
- **Roundabouts (`v5`, `envs/roundabout_rules.md`):** signals on entries only (one entry or opposite pair), circulating lanes never red, give-way to circulating traffic, `80%` ring-full gate, Rule 12 cross-road fairness guard (`60 s`), identical `4 s` yellow / `2 s` all-red / `8–60 s` green rules.
- **Baselines evaluated:** `dr_ft` (dual-ring fixed-time with full lead-lag parity, equal `324`-eval budget, `ASSUMPTION`), legacy `4-pair` fixed-time, **`default_actuated` (untuned reference)**, `bb_opt` (**optimised adaptive control**), and 3-seed parameter-shared PPO.

## Honest Limitations

1. **No pedestrians:** zebra crossings are painted only; pedestrian crossing times are not simulated.
2. **Not validated against real counts:** demand levels, vehicle mix, and directional peaks are simulation settings/assumptions, not measured Chandigarh traffic counts.
3. **Lane-based traffic:** SUMO lane discipline is used (no sublane filtering for two-wheelers or autos).
4. **Sensor failure / correlated failure:** Option A vehicle accounting cannot detect cars missed by *both* stop-bar and upstream detectors; max-safety mode (`optA_m6_180`) eliminates teleports at a clean-traffic wait cost.
5. **Adaptive depends on working detectors:** if detectors fail completely, adaptive control must fall back to fixed-time plans.

## What I Would NOT Claim

- Real-world Chandigarh travel-time savings or field readiness.
- That AI/RL beat simple parameter optimisation (the black-box optimiser won).
- That adaptive beats fixed-time everywhere (it loses/ties on 2-phase signalised roundabouts over 24 h, and drops under 10% at `scale = 0.90` on crossings).
- Safe operation without sensor redundancy or fallback timing plans.

## FAQ: Is this better than real Chandigarh?

**No — we cannot claim that.** This project proves the method inside a Chandigarh-style simulation using real OpenStreetMap road geometry, synthetic demand assumptions, lane-based driving, and no pedestrians. Evaluating real Chandigarh requires measured traffic counts, mixed lane-less calibration, pedestrian timing, and real signal timing logs.

## Credits & License

- **License:** [MIT License](LICENSE)
- **Map Geometry:** `© OpenStreetMap contributors` ([ODbL](https://opendatabasecommons.org/licenses/odbl/))
- **3D Rendering:** `Three.js` (MIT License, bundled locally in `docs/vendor/`)
- **Traffic Simulator:** Eclipse `SUMO` (EPL-2.0)

---

# Project Setup & History (Phase 1–5 Developer Guide)

A learning and portfolio project using **SUMO**, **SUMO-RL**, and **Stable-Baselines3** to train and evaluate traffic signal controllers that coordinate across nearby junctions.

## Phase 1: Windows Install & Setup

### 1. Install SUMO and verify `SUMO_HOME`

Open PowerShell and install Eclipse SUMO using `winget`:

```powershell
winget install --id EclipseFoundation.SUMO -e
```

Close and reopen your terminal (so Windows loads the new environment variables), then verify SUMO and `SUMO_HOME`:

```powershell
echo $env:SUMO_HOME
sumo --version
```

The installer sets `SUMO_HOME` to `C:\Program Files\SUMO\` and adds `C:\Program Files\SUMO\bin` to `PATH`. If `echo $env:SUMO_HOME` is empty in a new terminal, set it for your user account:

```powershell
[Environment]::SetEnvironmentVariable("SUMO_HOME", "C:\Program Files\SUMO\", "User")
```

Then open a new terminal window.

### 2. Create the Python virtual environment and install packages

This project uses Python 3.10+ (tested on Python 3.11.9). From the project folder (`d:\Traffic_Management`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Note: `requirements.txt` pins `pettingzoo==1.24.3` because `sumo-rl==1.4.5` is incompatible with newer `pettingzoo` releases (`1.28+`) where `pettingzoo.utils.agent_selector` changed.

## How to Run (Phase 1 Verification)

Make sure your virtual environment is active (`.\.venv\Scripts\Activate.ps1`).

### Run the built-in SUMO-RL + PPO sanity check

```powershell
python tests/check_setup.py
```

This runs:
1. SUMO-RL's built-in 3-junction `cologne3` example for 20 steps.
2. A short Stable-Baselines3 `PPO` smoke test on SUMO-RL's `2way-single-intersection` example.

### Watch the simulation live in `sumo-gui`

```powershell
python tests/check_setup.py --gui
```

This opens `sumo-gui` with the built-in `cologne3` simulation running automatically at a watchable speed (`--start --delay 150`). You can also launch `sumo-gui` directly:

```powershell
sumo-gui -c .\.venv\Lib\site-packages\sumo_rl\nets\RESCO\cologne3\cologne3.sumocfg --start --delay 150
```

## Phase 2 & 3: Synthetic Left-Hand Road & Safe Phases

### Open the 3-junction visual demo in `sumo-gui`

To watch 10 minutes of light traffic (all 4 directions, straight/left/right turns) under the 4 safe phases:

```powershell
sumo-gui -c demo.sumocfg --start --delay 150
```

You can also run `sumo-gui` and open `demo.sumocfg` via **File -> Open Simulation...**. If you only want to inspect the empty road geometry without vehicles, run `sumo-gui -n network/synthetic_3j.net.xml`.

If you need to rebuild the network from [config/settings.toml](config/settings.toml):

```powershell
python network/build_network.py
```

### Run the safety and max-green tests

```powershell
python -m unittest tests/test_safety_and_phases.py -v
```

This verifies:
- Left-hand geometry (`J1`, `J2`, `J3`, 500 m apart, 3 E–W lanes, 2 N–S lanes)
- Zero conflicting green movements (no right turn green alongside oncoming straight traffic)
- Base `sumo-rl` ignores `max_green`, while `SafeSumoEnvironment` in `envs/safe_env.py` strictly enforces `yellow` (4 s), `all-red` (2 s), `min_green` (15 s), and `max_green` (30 s)

## Phase 4 & 5: Traffic Demand & Baselines

### Generate the 15 scenario route files (3 scenarios x 5 seeds)

```powershell
python demand/generate_demand.py
```

Creates 1 hour (`3600 s`) + 5-minute warm-up (`300 s`) files in `demand/` (`morning`, `evening`, `offpeak`) with ~70% straight, 15% left, and 15% right turns.

### Run Validation Baselines & Spillback Stress Test (with Hard 80% Spillback Prevention)

```powershell
# Single-lane 22-car queue calibration check (L1 ~ 4.2 s -> ~2.9 s countdown, headway ~ 2.0 s)
python baselines/calibrate_startup.py

# Fast headless calibrated validation runs + collapse checks (all 4 controllers on demand/val seeds 501..905)
$env:LIBSUMO_AS_TRACI = "1"
python baselines/run_baselines.py --dual-ring-val --workers 8

# Fair Max-Pressure min_green calibration sweep (10, 12, 15 s vs 8 s reference on val seeds)
python baselines/run_baselines.py --mp-min-green-sweep --workers 8

# Downstream bottleneck OFF vs ON stress test (J3_to_E throttled to 0.45 m/s in config)
python baselines/run_baselines.py --spillback-stress --workers 8

# Calibrated baseline comparison with vs without Bangkok countdown + collapse checks (val seeds)
python baselines/run_baselines.py --calibrated-countdown --workers 8

# Legacy test-seed sweep (do NOT mix with validation model selection)
python baselines/run_baselines.py
```

Writes single-lane calibration results to `results/calibration/`, calibrated non-countdown validation results to `results/dual_ring_baselines_val/` (`val_summary.csv`, `dual_ring_baselines_val.png`), Max-Pressure min-green selection to `results/max_pressure_min_green_val/`, spillback OFF-vs-ON impact results to `results/spillback_validation/`, calibrated with-vs-without countdown comparisons to `results/startup_delay_val/` (`countdown_summary.csv`, `countdown_comparison.png`), or legacy `results/baselines/`. Use `$env:LIBSUMO_AS_TRACI = "1"` only for headless batch runs (leave unset when launching `sumo-gui`).

## Multi-Seed RL Training, Evaluation & Robustness Check

Each RL method uses `Exp C` (standstill wait observations + fairness penalty above `90 s`, no hard guard, no switching penalty) as its base:
- `exp_c` — local lane queues & max-wait observations + local waiting-time/fairness reward
- `stage_b` — `exp_c` + corridor neighbour phases/timers/flows/queues + junction position tag
- `stage_c1` — `stage_b` + **queue-balance penalty** (`-0.5 * |q_in - q_out_internal| / 100`, an unsigned imbalance penalty rather than standard PressLight signed pressure `q_in - q_out`)
- `stage_c2` — `stage_b` + neighbour reward sharing (`own + 0.5 * mean(neighbour own rewards)`)

```powershell
# Train an extra seed (e.g., 2000 or 3000) and run strict 0-teleport validation + test eval
python agents/train_stage_a.py --exp exp_c --mode long --train-seed 2000
python agents/eval_stage_a.py --exp exp_c --mode all --workers 10 --train-seed 2000

# Aggregate 3-seed robustness results (mean ± std across training seeds + spread check)
python agents/robustness_eval.py
```

## Watch Any Checkpoint or Baseline in `sumo-gui`

Use [agents/watch_checkpoint.py](agents/watch_checkpoint.py) to watch any baseline (`fixed_time`, `coordinated_fixed_time`, `max_pressure`) or trained PPO model/checkpoint on any scenario and seed, with every car coloured live by its wait time (**Green** `0 s` moving -> **Yellow** `30 s` -> **Orange** `60 s` -> **Crimson Red** `>= 90 s`):

```powershell
# Watch the best Stage C1 (queue-balance penalty) or Stage C2 (shared reward) model
python agents/watch_checkpoint.py --controller stage_c1 --scenario morning --seed 42
python agents/watch_checkpoint.py --controller stage_c2 --scenario evening --seed 42

# Watch the best Exp C model on morning peak (test seed 42)
python agents/watch_checkpoint.py --controller exp_c --scenario morning --seed 42

# Watch a specific saved checkpoint (by step or file path)
python agents/watch_checkpoint.py --controller exp_c --checkpoint ckpt_250000 --scenario evening --seed 101
python agents/watch_checkpoint.py --model results/stage_a/best_stage_a_ppo.zip --scenario morning --seed 42

# Watch any baseline on the same traffic (validation seed 501 or test seed 42)
python agents/watch_checkpoint.py --controller actuated_dual_ring --scenario morning --seed 501
python agents/watch_checkpoint.py --controller max_pressure --scenario morning --seed 501
python agents/watch_checkpoint.py --controller coordinated_fixed_time --scenario evening --seed 42

# Optional: color by total trip wait instead of current red-light wait, or change GUI speed (--delay in ms)
python agents/watch_checkpoint.py --controller exp_c --scenario morning --seed 42 --wait-metric accumulated --delay 60
```

## Current Files

- `AGENTS.md` — project plan, safety rules, build phases, and design decisions
- `README.md` — Windows installation and run guide
- `requirements.txt` — pinned Python dependencies
- `config/settings.toml` — network geometry, signal timings, demand profiles, seeds, and baseline settings
- `network/build_network.py` — builds `network/synthetic_3j.net.xml` (`--lefthand true`) from config
- `network/synthetic_3j.*` — SUMO node, edge, connection, signal logic, and compiled `.net.xml` files
- `demand/demo.rou.xml` — 10-minute light traffic route file for visual checking only
- `demand/generate_demand.py` — generates the 15 seeded scenario route files (`morning`, `evening`, `offpeak`)
- `demo.sumocfg` — SUMO config linking the network, demo routes, and safe 8-pair traffic signals
- `envs/phases.md` — plain-English explanation of dual-ring movements, 8 allowed pairs (`P1`–`P8`), and timings
- `envs/safe_env.py` — `SafeSumoEnvironment`, `DualRingMovementKernel`, and `SafeTrafficSignal` enforcing safety rules
- `agents/watch_checkpoint.py` — launch `sumo-gui` on any checkpoint or baseline with vehicles coloured by wait time
- `baselines/actuated_dual_ring.py` — Actuated Dual-Ring baseline (`+2.5 s` arrival extension, gap-out, skip empty, spillback-aware)
- `baselines/fixed_time.py` — Scenario-specific Webster dual-ring Fixed-Time baseline enforcing hard safety and `80%` spillback
- `baselines/coordinated_fixed_time.py` — Scenario-specific Coordinated Fixed-Time green-wave baseline (`36 s` lag, reversible for evening) with hard safety and spillback
- `baselines/max_pressure.py` — Dual-Ring Max-Pressure baseline (per-movement pressure, `12 s` calibrated min green, empty skipping, spillback-aware `90 s` guard)
- `baselines/calibrate_startup.py` — single-lane 22-car queue calibration benchmark for start-up lost time and saturation headway
- `baselines/run_baselines.py` — runs calibrated validation baselines, Max-Pressure `min_green` sweep, bottleneck spillback tests, Bangkok countdown comparisons, and collapse diagnostics
- `results/calibration/` — single-lane start-up & saturation calibration CSVs and chart
- `results/dual_ring_baselines_val/` — dual-ring validation CSVs, movement breakdowns, collapse flags, and 4-controller chart
- `results/max_pressure_min_green_val/` — Max-Pressure `8 / 10 / 12 / 15 s` validation sweep CSVs, selection table, and chart
- `results/spillback_validation/` — downstream bottleneck spillback OFF vs ON CSVs and comparison chart
- `results/startup_delay_val/` — calibrated no-countdown vs Bangkok countdown comparison CSVs (`countdown_summary.csv`) and chart
- `notes/experiment_log.md` — experiment notes, calibration findings, collapse checks, and tuning log
- `tests/check_setup.py` — Phase 1 setup test and `sumo-gui` launcher
- `tests/test_safety_and_phases.py` — exhaustive 256-combination dual-ring safety, clearance, and min/max green tests
- `tests/test_actuated_dual_ring.py` — green extension, gap-out, asymmetric join, and empty-skipping tests
- `tests/test_spillback_prevention.py` — `80%` spillback threshold, `min_green` preservation, cross-freedom, and 4-controller tests
- `tests/test_fixed_time_and_startup.py` — Webster dual-ring plan checks, driver calibration, countdown rules, and collapse detection tests
