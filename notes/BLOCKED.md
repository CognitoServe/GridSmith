# Blocked / Deferred Findings (`v8.1`)

## Crossings Off-by-One Finding — Known Issue (`v1-capsemantics`, Deferred by Owner)

**Status (owner decision, 2026-12-25):** Leave `envs/grid_3x2_env.py` as is. Do **not** fix or re-run crossings now. Tracked as a known limitation and versioned as **`v1-capsemantics`** in the docs so a future dataset can version it.

During `v8.1` Item 2 audit (`git grep -n "elapsed\[" envs/ baselines/ agents/`), we checked every controller in the repo for the same pre-step `elapsed >= cap` defect found in `ActuatedRoundaboutController`:

| File | Function / Line | Status | Why |
|---|---|---|---|
| `envs/safe_env.py` | `advance_sim_tick()` line 694 | **Clean (no bug)** | Increments `self.elapsed[m] += 1` *before* controllers read `kernel.elapsed[mov_idx] >= cap_s` (`baselines/actuated_dual_ring.py:396`). |
| `envs/roundabout_env.py` | `ActuatedRoundaboutController` lines 721–736 | **Fixed in `v8.1`** | Checked `k.elapsed[i] >= cap` *before* `k.step_second()` advanced `elapsed`. |
| **`envs/grid_3x2_env.py`** | **`ActuatedGridController.step_all()` line 800** | **Defect exists (NOT touched)** | Checks `k.elapsed[m] >= cap` *before* `k.step_second()` advances `elapsed` (`el_new = el + 1` at line 375). Hard safety cap `max_green = 60 s` is checked via `el_new >= self.max_green` (line 377), so **zero safety violations occurred** (raw audit: `0 / 4,516,404`). |

### Estimated effect on 4-way crossings (`chandigarh_3x2`)

- `FixedTime` on `grid_3x2_env.py` requests phases from a clock (`pos = (t - off) % cyc`), giving exact `N` s greens (for `N >= 9`; see also `min_green = 8` note in `RoundaboutKernel` check).
- `ActuatedGridController` (used by `bb_opt_coord_actuated` and `GridSmith-RL`) stretches any movement that hits its `cap` (notably tight right-turn caps around `8–16 s`) by **`+1 s`**.
- **Estimated delay impact:** roughly **`0.3–1.0 s/veh` (`~0.5–1.5%`)** on `bb_opt_coord_actuated` — far smaller than the **`−23.2%` (`−14.65 s`)** 24 h crossing gain over `dr_ft`, and in the conservative direction (fixing it lets adaptive terminate tight caps `1 s` earlier as intended).
- **No crossing code, results, or `claims.json` crossing rows were modified.** Documented on `docs/methodology.html` and tagged `v1-capsemantics` so any future fixed crossing dataset can be versioned separately.
