# Chandigarh AI Traffic Signals (Multi-Agent RL)

A learning and portfolio project using **SUMO**, **SUMO-RL**, and **Stable-Baselines3** to train AI traffic signal controllers that coordinate across nearby junctions.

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
