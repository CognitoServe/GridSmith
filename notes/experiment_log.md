# Experiment Log

## 2026-12-12 — Phase 4 (Demand) & Phase 5 (Baselines)

### What changed
- Added demand generation ([demand/generate_demand.py](file:///d:/Traffic_Management/demand/generate_demand.py)) with 5-minute warm-up (`300 s`, unmeasured) + 1-hour measured window (`3600 s`), cars only, ~70% straight / 15% left / 15% right turns, across 3 scenarios (`morning`, `evening`, `offpeak`) and 5 seeds (`42, 101, 202, 303, 404`) from [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml).
- Enabled SUMO stuck-vehicle teleport detection (`time_to_teleport = 300` in config, overriding `sumo-rl`'s default `-1`) so gridlock/starvation cannot hide.
- Implemented Fixed-Time (`[30, 15, 15, 15]` green, `4 s` yellow, `2 s` all-red) and Max-Pressure (halting-queue pressure on incoming minus internal downstream lanes, plus a `90 s` anti-starvation guard) in `baselines/`.

### Issues caught during tuning
1. **Raw vehicle-count Max-Pressure starved `P4` (`N–S right turns`)**: Using `getLastStepVehicleNumber` across 500 m arterial segments made `P1` look busy even from moving vehicles, starving `P4` until single cars waited >300 s and triggered `14–21` teleports (`600 s` max wait). Switching to `getLastStepHaltingNumber` + a `90 s` red-wait guard eliminated all teleports (`0` across all 30 runs).
2. **Peak volume tuning**: `820 / 320 / 135` veh/h was too light for Fixed-Time to struggle (`63.1 s` avg wait vs `58.1 s` off-peak). `1300 / 400 / 180` pushed `W_to_J1` right to queue growth (`362 s` max wait, `BUF 6`). `1250 / 400 / 180` puts Fixed-Time clearly under strain (`88–95 s` avg wait, `~69–74` stopped cars) with `0` teleports.

---

## 2026-12-12 — Baseline Improvements: Insertion Backlog, Coordinated Green Wave, `30 s` vs `60 s` Max Green, and `max wait` Definition

### What changed
1. **Insertion backlog metrics:** Added `avg_waiting_to_enter`, `max_waiting_to_enter` (via `sumo.simulation.getPendingVehicles()` every 1 s during `[300, 3900]`), and `avg_depart_delay_s` (from SUMO `tripinfo.departDelay`) to every run.
2. **Coordinated Fixed-Time baseline:** Added [baselines/coordinated_fixed_time.py](file:///d:/Traffic_Management/baselines/coordinated_fixed_time.py) using the same 4 phases and timings as `fixed_time`, with peak-direction green-wave offsets (`round(500 m / 13.89 m/s) = 36 s` per junction: `J1=0, J2=36, J3=72` in morning/offpeak; `J1=72, J2=36, J3=0` in evening).
3. **`30 s` vs `60 s` max-green test:** Re-ran all 3 controllers (`fixed_time`, `coordinated_fixed_time`, `max_pressure`) × 3 scenarios × 5 seeds with `max_green = 60 s` (using `[60, 15, 15, 15]` for fixed-time controllers) while keeping `max_green = 30` as the default in [config/settings.toml](file:///d:/Traffic_Management/config/settings.toml). Results saved in [results/baselines/](file:///d:/Traffic_Management/results/baselines/summary.csv) (`runs_30s.csv`, `runs_60s.csv`, `runs.csv`, `summary_30s.csv`, `summary_60s.csv`, `summary.csv`, `comparison.png`).

### Exact definition of `max_waiting_time_s` ("max wait")
Verified directly against SUMO (`--tripinfo-output` + `--tripinfo-output.write-unfinished`, checking vehicles with `waitingCount >= 2` against a per-second `speed < 0.1 m/s` counter):
* **`max_waiting_time_s` is the TOTAL cumulative time a vehicle spends stopped (`speed < 0.1 m/s`) across its entire trip**, summed across all stops and all junctions (`J1`, `J2`, `J3`)—**not** a single continuous stop at one red light.
* It takes the maximum `waitingTime` over both trips that finished during the 1-hour window (`300 <= arrival <= 3900`) and unfinished vehicles still inside the network at `t = 3900` (so a starved vehicle stuck at the end of the hour cannot be missed).

### Results (5-seed mean +/- std, `[300 s, 3900 s]`, `0` violations & `0` teleports across all 90 runs)
| Max Green | Scenario | Controller | Avg Travel (s) | Avg Wait (s) | Max Wait (s) | Avg Queue | Wait-to-Enter | Depart Delay (s) | Throughput (/h) | Switches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **30 s** | Morning | Fixed-Time | 206.8 ± 10.9 | 87.9 ± 7.6 | 300.4 ± 47.1 | 68.5 ± 7.0 | 0.03 | 0.53 | 2665.0 ± 18.7 | 435.0 |
| **30 s** | Morning | Coordinated FT | 186.1 ± 12.3 | 69.1 ± 8.8 | 254.4 ± 67.3 | 54.3 ± 8.2 | 0.20 | 0.53 | 2686.0 ± 18.5 | 437.0 |
| **30 s** | Morning | Max-Pressure | 165.3 ± 4.6 | 51.1 ± 3.4 | 199.2 ± 5.4 | 39.0 ± 2.8 | 0.03 | 0.53 | 2727.0 ± 25.2 | 431.6 |
| **60 s** | Morning | Fixed-Time | 180.1 ± 4.4 | 68.6 ± 3.7 | 299.4 ± 26.6 | 52.5 ± 2.9 | 0.03 | 0.53 | 2721.6 ± 23.4 | 336.0 |
| **60 s** | Morning | Coordinated FT | 171.5 ± 4.0 | 61.0 ± 3.4 | 305.0 ± 35.6 | 46.7 ± 2.6 | 0.03 | 0.53 | 2717.4 ± 25.4 | 334.0 |
| **60 s** | Morning | Max-Pressure | 165.5 ± 5.6 | 51.4 ± 4.1 | 208.8 ± 13.9 | 39.2 ± 3.1 | 0.03 | 0.53 | 2725.4 ± 20.4 | 430.8 |
| **30 s** | Evening | Fixed-Time | 216.0 ± 11.4 | 94.7 ± 8.1 | 318.8 ± 26.9 | 73.6 ± 6.6 | 0.03 | 0.53 | 2662.0 ± 26.2 | 435.0 |
| **30 s** | Evening | Coordinated FT | 196.4 ± 10.7 | 77.0 ± 8.1 | 266.4 ± 25.6 | 60.2 ± 6.3 | 0.03 | 0.53 | 2676.4 ± 26.7 | 437.0 |
| **30 s** | Evening | Max-Pressure | 166.8 ± 4.3 | 52.1 ± 3.4 | 214.8 ± 12.1 | 39.6 ± 2.6 | 0.03 | 0.53 | 2727.4 ± 17.9 | 431.0 |
| **60 s** | Evening | Fixed-Time | 180.1 ± 2.4 | 68.6 ± 2.0 | 319.0 ± 68.4 | 52.4 ± 1.8 | 0.03 | 0.53 | 2726.2 ± 25.3 | 336.0 |
| **60 s** | Evening | Coordinated FT | 172.7 ± 2.2 | 62.0 ± 2.0 | 327.0 ± 55.0 | 47.4 ± 1.8 | 0.03 | 0.53 | 2719.4 ± 21.8 | 334.0 |
| **60 s** | Evening | Max-Pressure | 168.9 ± 3.0 | 53.8 ± 1.7 | 213.4 ± 12.1 | 41.1 ± 1.6 | 0.03 | 0.53 | 2715.0 ± 14.8 | 431.2 |
| **30 s** | Off-peak | Fixed-Time | 163.1 ± 2.2 | 58.3 ± 0.9 | 185.0 ± 18.5 | 18.3 ± 0.6 | 0.00 | 0.51 | 1131.2 ± 33.9 | 435.0 |
| **30 s** | Off-peak | Coordinated FT | 145.5 ± 1.6 | 41.3 ± 0.6 | 172.8 ± 10.2 | 13.1 ± 0.3 | 0.00 | 0.51 | 1138.2 ± 35.8 | 437.0 |
| **30 s** | Off-peak | Max-Pressure | 138.7 ± 1.1 | 34.7 ± 1.3 | 190.2 ± 8.9 | 11.0 ± 0.6 | 0.00 | 0.51 | 1133.8 ± 34.7 | 427.8 |
| **60 s** | Off-peak | Fixed-Time | 154.4 ± 2.5 | 51.4 ± 1.4 | 175.2 ± 13.0 | 16.2 ± 0.3 | 0.00 | 0.51 | 1136.4 ± 34.4 | 336.0 |
| **60 s** | Off-peak | Coordinated FT | 155.7 ± 2.8 | 52.3 ± 2.0 | 200.6 ± 13.4 | 16.5 ± 0.4 | 0.00 | 0.51 | 1134.2 ± 35.9 | 334.0 |
| **60 s** | Off-peak | Max-Pressure | 138.6 ± 1.1 | 34.6 ± 1.1 | 183.8 ± 10.5 | 11.0 ± 0.7 | 0.00 | 0.51 | 1135.6 ± 34.4 | 425.6 |

### Observations & What to try next
* **Why Fixed-Time `30 s` peak throughput (`~2665/h`) was slightly lower than `~2727/h`:** Insertion backlog (`avg_waiting_to_enter ≈ 0.03`, `avg_depart_delay_s ≈ 0.53 s`) is essentially zero—cars enter immediately. The `~60` vehicle/h difference is cars sitting inside the larger corridor queues (`68.5–73.6` vs `39.0–39.6`) at `t = 3900`.
* **Coordinated green wave works:** `Coordinated FT 30 s` cuts wait time by `18–29%` vs uncoordinated `Fixed-Time 30 s` across all 3 scenarios, while `Max-Pressure` still leads overall.
* **`30 s` vs `60 s` trade-off:** `60 s` helps fixed-time peak throughput/wait (at the cost of higher peak `maxWait` `305–327 s` and noticeably worse off-peak `Coordinated FT` wait `41.3 -> 52.3 s`), while `Max-Pressure` is almost unchanged (`~51–54 s` peak, `~35 s` off-peak).
* **Next:** Decide whether to keep `max_green = 30 s` or switch to `60 s` in `config/settings.toml`, then begin **Phase 6 (RL Stage A)**.
