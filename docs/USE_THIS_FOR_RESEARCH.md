# Using GridSmith as a Traffic-Signal Benchmark

> *Chandigarh-style simulation using real road geometry; traffic, demand level and the tuned fixed-time plan NOT validated against real data.*

GridSmith provides two 6-junction SUMO networks built from Chandigarh OpenStreetMap geometry (`chandigarh_rb6` signalised roundabouts and `chandigarh_3x2` 4-way crossings), locked synthetic demand scenarios, deterministic 1-second safety enforcement, and offline benchmark tables (`dataset_release/gridsmith-bench-v1/`).

## What the Benchmark Is (and Is Not)
- **Good for:** testing adaptive, MPC, or RL controllers against well-tuned fixed-time baselines under identical safety rules; studying where fixed-time is hard to beat (roundabout morning peak, near saturation); reproducing published paired comparisons offline.
- **Not for:** predicting real Chandigarh congestion, claiming real-world travel-time savings, evaluating pedestrians, or modelling lane-less two-wheeler filtering.

## Safety Rules (Enforced Outside Your Controller)
Every controller runs inside the same 1-second safety kernel (`envs/roundabout_env.py` or `envs/grid_3x2_env.py`):
- Yellow: `4 s` before red whenever a movement turns off.
- All-red clearance: `2 s` after yellow before conflicting movements turn green.
- Minimum green: `8 s`; maximum green: `60 s` (hard cap in kernel and auditor).
- Spillback / ring-full gate: block release or end green past `min_green` when the exit/ring ahead exceeds `80%` occupancy.
- No conflicting greens (dual-ring safe pairs on crossings; single or opposite entries only on roundabouts).
- *(Known crossing caveat: `v1-capsemantics` — tuned caps `< 60 s` in `ActuatedGridController.step_all()` line `800` run effectively `+1 s`; hard `60 s` max green is unaffected.)*

## How to Add a Controller
1. **Roundabouts (`chandigarh_rb6`):** subclass or mirror the interface of `FixedTimeRoundaboutController` / `ActuatedRoundaboutController` in `envs/roundabout_env.py`:
   - `reset(sumo)` (optional)
   - `step_all(sumo, veh_space_cache)` returning `{j_id: frozenset_of_entry_indices}` (or managing `self.kernels[j_id]`) every 1 s tick.
   - Plug it into `run_roundabout_episode(net, route_file, seed, controller, specs, tripinfo_file=...)`.
2. **4-way crossings (`chandigarh_3x2`):** implement `step_all(sumo, veh_space_cache)` in `envs/grid_3x2_env.py` using the 8 approved dual-ring movement pairs and plug it into the environment loop with `RoundaboutSafetyAuditor` / `GridSafetyAuditor` enabled.

## Run Against Tuned Fixed-Time on Validation Seeds
Use **`agents/eval_custom_controller.py`** (validation seeds only — never tune on burned test seeds!):

```bash
python agents/eval_custom_controller.py --network roundabouts --scenario offpeak --controller bb_opt_v81 --seeds 1120113,1122217,1124319,1126429,1128531
```

Or evaluate an existing Python controller callable (`--spec module:factory_fn`) against `ft_best_val` on the exact same route files. The script reports:
- Backlog-inclusive delay (`bl_delay_s`, counting vehicles waiting outside map boundaries)
- Completed-trip mean wait (`avg_wait_s`), throughput, collapses, teleports, collisions, safety violations
- Paired delta (`candidate - fixed-time`), percent change, win count, and **paired bootstrap 95% CI only when `n >= 10`** (for `n < 10`, prints per-seed values instead).

## How to Report Results
1. **Seed hygiene:** register brand-new test seeds in `notes/seed_registry.md` after proving they are unused via `git grep -wE`. Never reuse any burned test seed from `dataset_release/gridsmith-bench-v1/results/seed_registry.csv`.
2. **Tuning fairness:** tune fixed-time baselines on the same validation seeds with comparable search budget and cycle range.
3. **Statistics:** use paired comparisons (`n >= 10` for 95% bootstrap CIs; per-seed values when `n < 10`). Report every training seed and `mean ± sd` for learned policies.
4. **Disqualification rule:** any run with `teleports > 0`, `collisions > 0`, or `safety_violations > 0` cannot be called a win. Report negative results and ties plainly.
5. **What NOT to claim:** do not claim real-world city savings, do not call black-box search "AI", do not cherry-pick a single seed or excerpt as an average, and disclose total test rounds run.
