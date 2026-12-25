# GridSmith `v8.1` Report — Roundabout Controller Fix & Honest Re-Test

> **Claim label:** *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

## 1. What was fixed in `ActuatedRoundaboutController` ([roundabout_env.py](file:///d:/Traffic_Management/envs/roundabout_env.py))

1. **Off-by-one green duration fix (`+1 s` → exact `0 s`):** Both `ActuatedRoundaboutController` (pre-step `k.elapsed[i] + 1`) and `RoundaboutKernel.step_second()` (`el_new >= self.min_green`) now terminate capped greens at **exactly `N` seconds** for all `N ∈ [8, 60]`. Covered by [test_roundabout_v81.py](file:///d:/Traffic_Management/tests/test_roundabout_v81.py) (`3/3` tests passing across `8..60 s`).
2. **Optional `synchronized_pairs=False` (default off):** When enabled, opposite entries `{NW, SE}` / `{NE, SW}` start and retire on the exact same tick without staggering when one entry is empty.
3. **Optional `rest_in_main=False` & `force_serve_cross_in_sync=False` (default off):** Prevents random warmup drift from putting junctions out of corridor phase alignment. `force_serve_cross_in_sync` was used **strictly** for the equivalence check and kept **`False`** during honest adaptive optimisation and testing.
4. **Crossings audit ([BLOCKED.md](file:///d:/Traffic_Management/notes/BLOCKED.md)):** `envs/safe_env.py` (`synthetic_3j`) is **clean**. `envs/grid_3x2_env.py` (`ActuatedGridController`, line `800`) **does** share the same pre-step `elapsed >= cap` defect (`0` safety violations because hard `max_green = 60 s` checks `el_new >= 60`). Estimated effect: `~0.3–1.0 s/veh` (`~0.5–1.5%`, conservative vs the `−23.2%` crossing win). **Untouched** awaiting owner decision.
5. **No safety rule changed:** yellow `4 s`, all-red `2 s`, min green `8 s`, max green `60 s`, ring-full gate `80%`, and no conflicting greens all remain intact.

## 2. Equivalence Test (10 validation seeds, Item 4) — `ALL_PASS=True`

| Scenario | `ft_best_val` | `emu_v81` | Switches/h (FT / EMU) | Δ (95% CI) | Result |
|---|---:|---:|---:|---|---|
| Morning | `36.41 s` | `36.41 s` | `960.0 / 960.0` | `+0.000 s` `[+0.000, +0.000]` | **PASS** |
| Evening | `32.15 s` | `32.15 s` | `960.0 / 960.0` | `+0.000 s` `[+0.000, +0.000]` | **PASS** |
| Off-peak | `14.57 s` | `14.57 s` | `2,544.0 / 2,544.0` | `+0.000 s` `[+0.000, +0.000]` | **PASS** |

## 3. Demand Stress Sweep (Morning, assumed multipliers, Item 6)

Stopped at the first collapsing level (`1.5×`):

| Multiplier | FT val delay (occ, col) | AD v8.1 val delay (occ, col) | Fresh test (`v81_stress_test_10`, `n=10`) |
|---|---:|---:|---|
| `1.0×` (assumed) | `36.78 s` (`0.084`, `0/5`) | `38.60 s` (`0.085`, `0/5`) | FT `34.86 s` vs V8.1 `35.69 s` (`+2.39%`, `within noise / tie`, `0` col, `0` tel) |
| `1.5×` (assumed) | `342.47 s` (`0.112`, `5/5`) | `350.60 s` (`0.111`, `5/5`) | FT `329.03 s` vs V8.1 `332.29 s` (`+0.99%`, `10/10` col both, `0` tel, `disqualified`) |

**Insight:** Roundabout entry approaches saturate and collapse at `1.5×` demand while the **ring itself is only `11%` full** — explaining why the `80%` ring-full gate never triggered.

## 4. Final Fresh-Seed Test (ONCE, Items 7 & 8)

Reserved, grep-verified unused seeds (`v8_rb_test_15`, `v8_rb_24h_3`, `v81_stress_test_10` — now burned in `notes/seed_registry.md`):

| Condition | `ft_best_val` | `bb_opt_v81` | Δ % vs FT | 95% CI (s) | Wins | Verdict |
|---|---:|---:|---:|---|---:|---|
| **24 h headline (`n=3`)** | `29.46 s` | **`26.55 s`** | **`−9.86%`** | `[−4.46, −1.90]` | **`3/3`** | **`OAC wins (<10%)`** |
| Normal Morning (`n=15`) | `37.27 s` | `37.74 s` | `+1.25%` | `[−1.15, +2.06]` | `7/15` | `within noise / tie` |
| Normal Evening (`n=15`) | `32.48 s` | **`31.68 s`** | **`−2.46%`** | `[−1.36, −0.21]` | **`11/15`** | **`OAC wins (<10%)`** |
| Normal Off-Peak (`n=15`) | `14.62 s` | **`12.74 s`** | **`−12.90%`** | `[−2.08, −1.67]` | **`15/15`** | **`way better`** |
| Stress `1.0×` Morning (`n=10`) | `34.86 s` | `35.69 s` | `+2.39%` | `[−0.04, +1.81]` | `3/10` | `within noise / tie` |
| Stress `1.5×` Morning (`n=10`) | `329.03 s` | `332.29 s` | `+0.99%` | `[−4.83, +12.19]` | `5/10` | `disqualified (bad events)` |

- Pre-fix `v5` defective controller (`bb_opt_widened`) on the exact same `v8_rb_24h_3` seeds: **`33.79 s`** (unbadged reference row).
- **Raw-SUMO audit (Item 8):** **`184` runs audited · `1,946,212` phase changes checked · `0` safety violations · `0` teleports · `0` collisions.**

## 5. Missing `v8` QA Numbers (Backfilled per Item 10)

- **`v8` commit / tag:** merged `v8-design` (`cc06a8d`) → `main` (`1127ee0`), annotated tag `v8`, pushed to `origin`.
- **`v8` unit tests:** `100 / 100` passed (`978.6 s`).
- **`v8` docs verifier:** `0` failures (`24/24` SHA-256, `8/8` raw XML exact match, `42.80 MB < 60 MB`, `0` CDN/hygiene hits).
- **`v8` live GitHub Pages (`https://cognitoserve.github.io/GridSmith/`):** `25 / 25` URLs HTTP `200`.
- **`v8` live Lighthouse:** Accessibility **`100 / 100`**, Performance **`71 / 100`** (`FCP 1.2 s`, `LCP 1.2 s`).

## 6. `v8.1` Browser & GPU QA (`agents/v81_cdp_bench.mjs`, `/GridSmith/` sub-path)

- **Renderer:** `ANGLE (Intel, Intel(R) UHD Graphics (0x00009A60) Direct3D11 vs_5_0 ps_5_0, D3D11)` (Chrome headless CDP, hardware WebGL, `1440×900`, Node 24 WebSocket).
- **Home hero FPS:** **`131 FPS`**.
- **Simulation FPS:** **`Low: 42`** · **`Medium: 34`** (`>= 30` PASS) · **`High: 23`**.
- **Minimap signal parity:** **`48 / 48`**.
- **Console / failed / external requests:** **`0 / 0 / 0`**.

## 7. What is still weak

- **Morning peak (`+1.25%`, `7/15` wins) is still a tie** against `ft_best_val` — most of the `−9.86%` 24 h win comes from the `16` off-peak hours (`−12.90%`, `15/15` wins) where adaptive skips empty groups cleanly.
- **`1.5×` stress collapses both controllers `10/10`** because entry capacity bottlenecks before the roundabout ring fills.
- **3D replay clip on `simulation.html`** still replays the existing pre-`v8.1` seed `1160113` roundabout `.rbz` (explicitly labelled in the banner) so we keep `docs/` compact (`42.8 MB < 60 MB`).
- **Crossings `ActuatedGridController` off-by-one** remains untouched in `envs/grid_3x2_env.py` pending Rehaan's decision ([BLOCKED.md](file:///d:/Traffic_Management/notes/BLOCKED.md)).
