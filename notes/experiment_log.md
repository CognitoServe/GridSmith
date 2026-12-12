# Experiment Log

## 2026-12-12 — Phase 4 (Demand) & Phase 5 (Baselines)

### What changed
- Added demand generation ([demand/generate_demand.py](file:///d:/Traffic_Management/demand/generate_demand.py)) with 5-minute warm-up (`300 s`, unmeasured) + 1-hour measured window (`3600 s`), cars only, ~70% straight / 15% left / 15% right turns, across 3 scenarios (`morning`, `evening`, `offpeak`) and 5 seeds (`42, 101, 202, 303, 404`) from [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml).
- Enabled SUMO stuck-vehicle teleport detection (`time_to_teleport = 300` in config, overriding `sumo-rl`'s default `-1`) so gridlock/starvation cannot hide.
- Implemented Fixed-Time (`[30, 15, 15, 15]` green, `4 s` yellow, `2 s` all-red) and Max-Pressure (halting-queue pressure on incoming minus internal downstream lanes, plus a `90 s` anti-starvation guard) in `baselines/`.

### Issues caught during tuning
1. **Raw vehicle-count Max-Pressure starved `P4` (`N–S right turns`)**: Using `getLastStepVehicleNumber` across 500 m arterial segments made `P1` look busy even from moving vehicles, starving `P4` until single cars waited >300 s and triggered `14–21` teleports (`600 s` max wait). Switching to `getLastStepHaltingNumber` + a `90 s` red-wait guard eliminated all teleports (`0` across all 30 runs).
2. **Peak volume tuning**: `820 / 320 / 135` veh/h was too light for Fixed-Time to struggle (`63.1 s` avg wait vs `58.1 s` off-peak). `1300 / 400 / 180` pushed `W_to_J1` right to queue growth (`362 s` max wait, `BUF 6`). `1250 / 400 / 180` puts Fixed-Time clearly under strain (`88–95 s` avg wait, `~69–74` stopped cars) with `0` teleports.

### Results (5-seed mean +/- std, `[300 s, 3900 s]`)
| Scenario | Controller | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Avg Queue | Throughput (/h) | Violations | Teleports |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Morning | Fixed-Time | 206.8 +/- 10.9 | 87.9 +/- 7.6 | 300.4 +/- 47.1 | 68.5 +/- 7.0 | 2665.0 +/- 18.7 | 0 | 0 |
| Morning | Max-Pressure | 165.3 +/- 4.6 | 51.1 +/- 3.4 | 199.2 +/- 5.4 | 39.0 +/- 2.8 | 2727.0 +/- 25.2 | 0 | 0 |
| Evening | Fixed-Time | 216.0 +/- 11.4 | 94.7 +/- 8.1 | 318.8 +/- 26.9 | 73.6 +/- 6.6 | 2662.0 +/- 26.2 | 0 | 0 |
| Evening | Max-Pressure | 166.8 +/- 4.3 | 52.1 +/- 3.4 | 214.8 +/- 12.1 | 39.6 +/- 2.6 | 2727.4 +/- 17.9 | 0 | 0 |
| Off-peak | Fixed-Time | 163.1 +/- 2.2 | 58.3 +/- 0.9 | 185.0 +/- 18.5 | 18.3 +/- 0.6 | 1131.2 +/- 33.9 | 0 | 0 |
| Off-peak | Max-Pressure | 138.7 +/- 1.1 | 34.7 +/- 1.3 | 190.2 +/- 8.9 | 11.0 +/- 0.6 | 1133.8 +/- 34.7 | 0 | 0 |

### What to try next
- **Phase 6 (RL Stage A):** Train independent PPO agents per junction using Reward Step 1 (`diff-waiting-time`) on these exact demand files and seeds, and compare against both Fixed-Time and Max-Pressure.
