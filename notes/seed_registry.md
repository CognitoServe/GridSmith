# Seed Registry (`v1`–`v6`)

All evaluation/test sets are separated strictly from training and validation sets.

| Set | Purpose | Seeds | Status |
|---|---|---|---|
| `v1/v2 val` | `synthetic_3j` validation | `501, 602, 703, 804, 905` (per scenario) | Validation only |
| `v1 test` | Original `synthetic_3j` test | `42, 101, 202, 303, 404` | Burned |
| `v3 final-final` | Goal 1 hold-out (`synthetic_3j`) | `410113..481639` (15 seeds) | Burned |
| `s2b_val_5` | `chandigarh_3x2` crossing validation | `710113, 712217, 714319, 716429, 718531` | Validation only |
| `v4x_r4_test_15` | Round 4 crossing fresh test (15×3) | `1810113..1839657` | Burned |
| `v4x_r4_out_10` | Round 4 outage/mismatch/corr-fail (10) | `1910113..1929091` | Burned |
| `v4x_r4_24h_3` | Round 4 24 h runs (3) | `2010113, 2012217, 2014319` | Burned |
| `v5_val_5` | Roundabout validation (5) | `1120113, 1122217, 1124319, 1126429, 1128531` | Validation only |
| `v5_r3_test_15` | Round 3 roundabout fresh test | `v5_r3_*` | Burned |
| `v6_sweep_40` | Round 5 demand sweep (`0.50, 0.65, 0.75, 0.90` × 10) | `2110113..2192491` | **Verified unused via `git grep -wE` (exit=1) before run; now burned** |
| `v6_parity_15` | Round 5 dual-ring FT parity fresh test (15×3) | `2210113, 2212217, 2214319, 2216429, 2218531, 2220643, 2222757, 2224863, 2226979, 2229091, 2231203, 2233317, 2235429, 2237541, 2239657` | **Verified unused via `git grep -wE` (exit=1) before run; now burned** |
| `v6_parity_10` | Round 5 mismatch + outage (10) | `2241769, 2243883, 2245997, 2248111, 2250223, 2252337, 2254449, 2256563, 2258677, 2260791` | **Verified unused via `git grep -wE` (exit=1) before run; now burned** |
| `v6_parity_24h_3` | Round 5 parity 24 h runs (3) | `2270113, 2272217, 2274319` | **Verified unused via `git grep -wE` (exit=1) before run; now burned** |

## Replay Seeds Shown in `docs/` (Closest to Mean Gain, NOT Cherry-Picked)
- **Crossings Morning:** `2231203` (`Δ = −7.83 s` vs 15-seed mean `−8.03 s`)
- **Crossings Evening:** `2237541` (`Δ = −19.99 s` vs 15-seed mean `−21.00 s`)
- **Crossings Off-Peak:** `2233317` (`Δ = −6.19 s` vs 15-seed mean `−6.13 s`)
- **Roundabouts (`v5`):** `1160113` (`FT 25.61 s` vs `adaptive 28.38 s` over 18 min clip; 24 h `FT 28.52 s` vs `adaptive 31.06 s`)
