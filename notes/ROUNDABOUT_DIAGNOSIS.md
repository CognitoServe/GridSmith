# Phase R — Roundabout Diagnosis (`v8`)

> **Claim label:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

## Bottom-line answer

**No — the current adaptive roundabout controller (`ActuatedRoundaboutController`) cannot match `ft_best_val` even when explicitly seeded with its exact parameters.**

However, diagnosis uncovered **four concrete mechanisms** behind the `28.52 s` vs `31.06 s` (`+8.88%`) 24 h loss:
1. **Off-peak search space miss (biggest driver of the `+32.1%` off-peak gap):** `v5_part2b_tune_widened.py` restricted off-peak search to `cycle_s ∈ [55, 110)` and `d_caps ∈ [14, 48)`, completely missing `ft_best_val`'s `34 s` cycle (`[12, 10] s`).
2. **Real `+1 s` per-phase off-by-one (`+2 s`/cycle):** `ActuatedRoundaboutController` checks `k.elapsed[i] >= self.entry_max_greens[j][i]` *before* `k.step_second()` advances `elapsed`, turning a `12 s` cap into `13 s` of green. Off-peak switches drop from **`2,544.0/h`** (`34 s` cycle) to **`2,400.0/h`** (`36 s` cycle exact!).
3. **Empty-entry skipping staggers opposite pairs:** Disabling `skip_empty` (holding full pairs together inside the emulation test) cut morning delay by **`2.89 s`** (`40.36 s` w/ 1 collapse → `37.47 s` w/ 0 collapses), evening by **`1.59 s`**, and off-peak by **`0.64 s`**.
4. **Structural hold limits & Rule 12 preemption:** `main_min_hold_by_j` was clamped to `55 s` (morning Dakshin FT holds `58 s`), `cross_min_hold_by_j` did not exist, and `bb_opt_widened` fired **`372.9` Rule 12 overrides/h** in morning peak due to `d_cross_thr = 6`.

Meanwhile, the **80% ring-full safety gate caused zero loss:** `0` skips and `0` cuts across all 180 diagnostic episodes (mean ring occupancy `0.08` peak, `0.03` off-peak).

---

## 1. Emulation & ablation results (10 validation seeds)

Seeds: `v5_val_5` (`1120113..1128531`) + `v8_rb_val_extra_5` (`4110113..4118531`, verified unused via `git grep -wE`). All safety rules (`yellow 4 s`, `all-red 2 s`, `min_green 8 s`, `max_green 60 s`, `ring-full 80%`) remained enforced (`0` violations, `0` teleports, `0` collisions on every run).

| Scenario | Variant | Avg delay (bl, s) | Switches/h | Lost time (s/h) | Ring-full skips/cuts | Rule 12 ov/h | Collapses |
|---|---|---:|---:|---:|---:|---:|---:|
| Morning | `ft_best_val` | **36.41** | 960.0 | 5,760.0 | 0 / 0 | 0.0 | 0 |
| Morning | `bb_opt_widened` (orig v5) | 38.81 | 1,037.2 | 6,221.4 | 0 / 0 | 372.9 | 0 |
| Morning | `emu_unmodified` | 41.42 | 935.9 | 5,617.2 | 0 / 0 | 0.0 | 1 |
| Morning | `emu_no_r12` | 41.63 | 936.2 | 5,619.0 | 0 / 0 | 0.0 | 1 |
| Morning | `emu_full_hold_no_r12` | 40.36 | 935.6 | 5,611.8 | 0 / 0 | 0.0 | 1 |
| Morning | `emu_noskip_full_hold_no_r12` | **37.47** | 948.0 | 5,664.0 | 0 / 0 | 0.0 | 0 |
| Evening | `ft_best_val` | **32.15** | 960.0 | 5,760.0 | 0 / 0 | 0.0 | 0 |
| Evening | `bb_opt_widened` (orig v5) | 33.77 | 1,048.9 | 6,294.0 | 0 / 0 | 0.0 | 0 |
| Evening | `emu_unmodified` | 35.61 | 935.7 | 5,616.8 | 0 / 0 | 0.0 | 0 |
| Evening | `emu_no_r12` | 35.96 | 934.9 | 5,611.6 | 0 / 0 | 0.0 | 0 |
| Evening | `emu_full_hold_no_r12` | 35.62 | 935.2 | 5,609.2 | 0 / 0 | 0.0 | 0 |
| Evening | `emu_noskip_full_hold_no_r12` | **34.03** | 948.0 | 5,682.0 | 0 / 0 | 0.0 | 0 |
| Off-peak | `ft_best_val` | **14.57** | 2,544.0 | 15,258.0 | 0 / 0 | 0.0 | 0 |
| Off-peak | `bb_opt_widened` (orig v5) | 19.25 | 1,497.1 | 8,986.9 | 0 / 0 | 14.6 | 0 |
| Off-peak | `emu_unmodified` | 16.16 | 1,825.7 | 10,958.7 | 0 / 0 | 0.0 | 0 |
| Off-peak | `emu_no_r12` | 16.16 | 1,825.7 | 10,958.7 | 0 / 0 | 0.0 | 0 |
| Off-peak | `emu_full_hold_no_r12` | 16.04 | 1,821.6 | 10,928.8 | 0 / 0 | 0.0 | 0 |
| Off-peak | `emu_noskip_full_hold_no_r12` | **15.40** | 2,400.0 | 14,400.0 | 0 / 0 | 0.0 | 0 |

---

## 2. Where the delay sits (per arm, halted veh-s mean)

| Scenario | Arm | `bb_opt_widened` | `ft_best_val` | Difference |
|---|---|---:|---:|---:|
| Off-peak | **NE (cross)** | 1,461 | 683 | **+114%** |
| Off-peak | **SW (cross)** | 1,483 | 682 | **+117%** |
| Off-peak | NW (main) | 947 | 1,136 | −17% |
| Off-peak | SE (main) | 1,106 | 1,230 | −10% |
| Evening | **NE (cross)** | 8,012 | 6,766 | **+18%** |
| Evening | NW (main) | 5,554 | 5,638 | −1% |
| Evening | SE (main) | 1,681 | 1,695 | −1% |
| Morning | **SW (cross)** | 9,191 | 8,137 | **+13%** |
| Morning | **NE (cross)** | 7,793 | 7,367 | **+6%** |

---

## 3. Warm-start widened optimiser (`128` evals on `v5_val_5`, evaluated on all 10 val seeds)

Widening the bounds (`cycle_s ∈ [28, 125]`, `caps ∈ [8, 60]`, `main_min_hold ≤ 60`, adding `cross_min_hold ≤ 60`) and seeding `ft_best_val` cut the **off-peak loss by `−3.79 s` (`−19.71%`, `10/10` wins vs original adaptive)** and cut the trip-weighted 24 h proxy gap **more than in half** (`28.72 s` → `26.87 s` vs FT `25.52 s`).

**Yet `bb_opt_v8_warm` STILL lost to `ft_best_val` on every scenario:**

| Scenario | `ft_best_val` | Orig adaptive (`v5`) | Warm-start (`v8`) | `warm` vs `FT` (95% CI, wins) |
|---|---:|---:|---:|---|
| Morning | **36.41 s** | 38.81 s | 38.23 s | `+1.82 s` (`+4.99%`, `[+0.08, +3.76]`, `2/10`) |
| Evening | **32.15 s** | 33.77 s | 33.77 s | `+1.62 s` (`+5.03%`, `[+0.58, +2.77]`, `1/10`) |
| Off-peak | **14.57 s** | 19.25 s | 15.45 s | `+0.88 s` (`+6.06%`, `[+0.50, +1.22]`, `1/10`) |
| **Trip-weighted 24 h proxy** | **25.52 s** | 28.72 s | 26.87 s | `+1.35 s` (`+5.27%`) |

*(Chart: `results/v8_roundabouts/phase_r_diagnosis.svg`)*

---

## 4. Decision

Because the warm-started widened adaptive controller **still loses to `ft_best_val` across all 3 scenarios on validation (`95%` CIs all strictly > 0)**, we **did not burn fresh test seeds and did not alter `docs/data/claims.json`**.

- The headline finding **stands unchanged:** *"On roundabouts, the tuned fixed-time plan wins (`28.52 s` vs `31.06 s`, `+8.88%`, `0/3` wins)."*
- If future work revisits roundabouts, the clean next engineering step is fixing the `+1 s` pre-step `elapsed` off-by-one in `ActuatedRoundaboutController` AND adding an optional synchronized-pair release mode alongside the widened `[28, 125] s` search bounds, then testing once on reserved fresh seeds.
