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
- **Roundabouts (`v5` historical; replay later re-exported with `v8.1`):** `1160113` (pre-fix `v5`: `FT 25.61 s` vs `adaptive 28.38 s`; `v8.1` re-export: `25.61 s` vs `24.50 s` over 18 min mixed clip)

## `v7` RL Study Seeds (Verified unused via `git grep -wE`, `GREP_EXIT=1`)

| Set | Purpose | Seeds | Status |
|---|---|---|---|
| `v7_val_mix_6` | E4 randomised-demand validation (`dr_ft_mix`, `bb_opt_mix`, `rl_randmix` selection) | `3110113, 3112217, 3114319, 3116429, 3118531, 3120643` | Validation only |
| `v7_heldout_15` | E4 unseen held-out demand patterns (`4 patterns × 15 seeds`) | `3210113, 3212217, 3214319, 3216429, 3218531, 3220643, 3222757, 3224863, 3226979, 3229091, 3231203, 3233317, 3235429, 3237541, 3239657` | **Burned (`v7_e4_unseen`)** |
| `v7_heldout_24h_3` | E4 unseen 24 h day (3 seeds) | `3310113, 3312217, 3314319` | **Burned (`v7_e4_unseen_24h`)** |
| `v7_e3_residual_train` | E3 `residual_bbopt` training (3 seeds) | `3410000, 3420000, 3430000` | Training only |
| `v7_e3_delay_train` | E3 `direct_delay_rew` training (3 seeds) | `3510000, 3520000, 3530000` | Training only |
| `v7_e4_rl_train` | E4 `rl_randmix` training (3 seeds) | `3610000, 3620000, 3630000` | Training only |
| `v7_e5_stretch_train` | E5 stretch (only if time remains) | `3710000, 3720000, 3730000` | Reserved |
| `v7_e4_tuner_rng` | RNG seeds for `dr_ft_mix` / `bb_opt_mix` | `3810000, 3820000` | Tuner RNG only |

## `v8` Phase R Roundabout Diagnosis Seeds (Verified unused via `git grep -wE`, `EXIT=1`)

| Set | Purpose | Seeds | Status |
|---|---|---|---|
| `v8_rb_val_extra_5` | Phase R extra validation seeds (combined with `v5_val_5` → 10 val seeds) | `4110113, 4112217, 4114319, 4116429, 4118531` | Validation only |
| `v8_rb_test_15` | v8.1 roundabout fresh test (`15 × 3` scenarios, used ONCE) | `4210113..4239657` (15 seeds) | **Burned (`v8.1`)** |
| `v8_rb_24h_3` | v8.1 roundabout fresh 24 h test (`3` seeds, used ONCE) | `4310113, 4312217, 4314319` | **Burned (`v8.1`)** |
| `v81_stress_test_10` | v8.1 roundabout stress fresh test (`1.0x, 1.5x` × 10 seeds, verified unused `EXIT=1`) | `5110113..5129091` (10 seeds) | **Burned (`v8.1`)** |

## `v9` Roundabout Improvement Round Seeds (Verified unused via `git grep -wE`, `GREP_EXIT=1` before use)

| Set | Purpose | Seeds | Status |
|---|---|---|---|
| `v9_rb_val_5` | v9 extra validation seeds (for diagnosis / tuning / stress sweep; never test) | `6110113, 6112217, 6114319, 6116429, 6118531` | Validation only |
| `v9_rb_test_15` | v9 roundabout fresh 1 h test (`15 × 3` scenarios, used ONCE at Step F) | `6210113, 6212217, 6214319, 6216429, 6218531, 6220643, 6222757, 6224863, 6226979, 6229091, 6231203, 6233317, 6235429, 6237541, 6239657` | **Burned (`v9`)** |
| `v9_rb_24h_5` | v9 roundabout fresh 24 h test (`5` days, used ONCE at Step F) | `6310113, 6312217, 6314319, 6316429, 6318531` | **Burned (`v9`)** |
| `v9_stress_test_15` | v9 roundabout stress fresh test (`15` seeds per non-collapsing Step D level) | `6410113, 6412217, 6414319, 6416429, 6418531, 6420643, 6422757, 6424863, 6426979, 6429091, 6431203, 6433317, 6435429, 6437541, 6439657` | Reserved — unused (`1.1x–1.4x` all collapsed in validation) |

## `v10` Dataset Packaging Clarifications (Exact Executed Seed IDs)
- **`v4x_r4_24h_3` (line 13 typo note):** Line 13 above wrote `2010113, 2012217, 2014319`; the actual executed Round 4 script (`agents/v4x_r4_part2_fresh_test.py:74`) and CSV (`results/v4_crossing_r4/part2_24h_runs.csv`) used **`2010113, 2020227, 2030341`** (burned).
- **`v5_r3_*` expanded (`agents/v5_r3_part4_fresh_test.py:74-83`, burned):**
  - `v5_r3_test_15`: `1510113, 1512217, 1514319, 1516429, 1518531, 1520643, 1522757, 1524863, 1526979, 1529091, 1531203, 1533317, 1535429, 1537541, 1539657`
  - `v5_r3_out_10`: `1610113, 1612217, 1614319, 1616429, 1618531, 1620643, 1622757, 1624863, 1626979, 1629091`
  - `v5_r3_24h_3`: `1710113, 1720227, 1730341`
