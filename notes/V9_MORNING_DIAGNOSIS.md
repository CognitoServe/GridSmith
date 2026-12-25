# `v9` Step A — Morning Peak Diagnosis (`v8.1` Adaptive vs `ft_best_val`)

> **Claim label:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

Evaluated across **10 validation seeds** (`v5_val_5` + `v8_rb_val_extra_5`, morning peak, **no test seeds touched**).

## 1. Headline Numbers (Morning Peak, 10 Validation Seeds)

| Metric | `ft_best_val` (grey) | `bb_opt_v81` (orange) | Δ (`AD − FT`) |
|---|---:|---:|---:|
| Backlog-inclusive delay | `36.413 s` | `37.665 s` | **`+1.252 s`** |
| Max wait (mean across seeds) | `248.8 s` | `254.1 s` | `+5.3 s` |
| `MAIN` (NW+SE) mean wait | `26.78 s` | `29.36 s` | `+2.58 s` |
| `CROSS` (NE+SW) mean / p95 wait | `58.49 / 118.63 s` | `56.92 / 124.78 s` | `−1.57 / +6.15 s` |
| Switches / hour | `960.0` | `985.8` | `+25.8` |
| Wasted green (0 discharge, 24 arms) | `29,120 s/h` | `28,958 s/h` | `−162 s/h` |
| Wasted EMPTY green (0 veh on approach) | `1,630 s/h` | `1,595 s/h` | `−35 s/h` |
| Rule 12 coordinator overrides | — | `0.0 / h` (`coord_strength=0`) | — |
| Ring occupancy (mean) | `0.0837` | `0.0844` | `+0.0007` |
| Spillback skips / cuts (`>80%` gate) | `0.0 / 0.0` | `0.0 / 0.0` | `0` |

## 2. Per-Arm Breakdown & Queue Time Series

![Morning peak per-arm delay and wasted green](v9_morning_arm_breakdown.png)

![Morning peak queue time series](v9_morning_queue_timeseries.png)

### Key Evidence

1. **Cross arms dominate total delay (`2.2×` main arms), yet get `< 22 s` green:**
   - Total `CROSS (NE+SW)` stopped time (FT): **`~99,500 veh-s/h`** (`mean 58.5 s`, `p95 118.6–124.8 s`), vs `MAIN (NW+SE)` **`~45,500 veh-s/h`**.
   - Every `MAIN` arm runs **`~53–57 s` green** with **`1,354–2,126 s/h` of zero-discharge green** per arm (`29,120 s/h` total).
2. **Huge heterogeneity between boundary and interior roundabouts:**
   - Boundary `SE` entries carry the heavy morning arterial inflow: **`D3_SE`** (`956` veh/h, `6.04` avg queue, **`21,743` veh-s/h** on FT) and **`U3_SE`** (`977` veh/h, `2.07` avg queue, **`7,458` veh-s/h**).
   - Interior `SE` entries carry far smaller queues: **`D1_SE`** (`0.50` q), **`D2_SE`** (`0.75` q), **`U1_SE`** (`0.47` q), **`U2_SE`** (`0.72` q).
   - Yet `v8.1` forced one shared `D` timing across `D1–D3` (`d_caps=[57,58,18,18]`, `d_main_hold=60 s`) and one shared `U` timing across `U1–U3` (`u_caps=[57,54,22,22]`, `u_main_hold=55 s`).
3. **Downstream `SE` delay spiked under uncoordinated `v8.1` (`coord_strength = 0.0`):**
   - Top worst losses vs `FT`: **`U1_SE` (`+1,911` veh-s/h, `+114%`), `D3_NE` (`+1,865`), `U2_SE` (`+1,348`, `+52%`), `D2_NE` (`+1,335`), `U3_SW` (`+1,309`), `D1_SE` (`+1,180`, `+65%`), `D2_SE` (`+951`, `+35%`)**.
   - `v8.1` gained **`−4,986` veh-s/h** on `D3_SE`, but lost it all back on `D3_NE`, `D2_NE`, `U3_SW`, and out-of-phase interior `SE` platoons.
4. **Rule 12 & spillback:**
   - Cross vehicles exceed `60 s` wait **`26.5–40.2` times/hour per junction** (`251–1,286` ticks/h).
   - Coordinator override fired **`0.0` times** because `coord_strength = 0.0` disabled `_coord_yield_cross`.
   - Ring-full gate (`80%`) fired **`0.0` times** (`ring_occ_mean = 0.084`).

## 3. Step B — Ranked Hypotheses (All Optional, Default `False`)

1. **Idea 1 (Rank 1): Per-junction cycle length & split adaptation (`per_j_params`)**
   - *Hypothesis:* Allowing each roundabout `j ∈ {D1..U3}` its own `MAIN/CROSS` green caps, holds, gap, extension, and cycle length (and giving `ft_best_val` the exact same per-junction freedom and evaluation budget!) lets interior roundabouts (`D1, D2, U1, U2`) run shorter cycles with more `CROSS` share while boundary junctions (`D3, U3`) keep longer `SE` green.
   - *Target metrics:* `CROSS` mean/p95 wait, wasted green s/h, overall `bl_delay_s`.
2. **Idea 2 (Rank 2): Queue-responsive green hold & early release (`queue_adaptive_hold`)**
   - *Hypothesis:* Replacing blind `main_min_hold_s = 55–60 s` with an early release when the active group's approach zones are clear (`0` queued/approaching cars within `25 m`) while the waiting opposing group already has a queue cuts wasted `MAIN` green (`~1,800–2,100 s/h` per arm) and lowers `CROSS` p95 wait without hurting `D3_SE` peak discharge.
   - *Target metrics:* wasted green s/h on `NW/SE`, `CROSS` mean/p95 wait, switches/h, `bl_delay_s`.
3. **Idea 3 (Rank 3): Upstream platoon lookahead hold (`upstream_platoon_hold`)**
   - *Hypothesis:* Detecting approaching platoons `50–200 m` upstream on the `MAIN` arms (`SE/NW`) and briefly holding `MAIN` green (capped by `entry_max_greens` / `60 s` and overridden by Rule 12 cross fairness `60 s`) keeps platoons discharging smoothly through `D3 → D2 → D1` and `U3 → U2 → U1`.
   - *Target metrics:* `D1_SE`, `D2_SE`, `U1_SE`, `U2_SE` stopped veh-s/h, `MAIN` mean wait, `bl_delay_s`.
