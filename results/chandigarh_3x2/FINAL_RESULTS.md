# Final Results — Chandigarh-Style 3×2 Grid (`v4-chandigarh-final`)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*
> Never write `"validated in Chandigarh"`.
> **Pedestrians:** **NOT modelled** (documented limitation).
> **Safety rules unchanged:** `yellow 4 s`, `all-red 2 s`, `min_green 8 s`, `max_green 60 s`, `skip_empty`, `spillback 0.80`, right turn NEVER green with oncoming straight, default `Option A` (`mode = "accounting"`, `60 s` timeout).

---

## 1. Executive Summary (Honest Headline — No Sugarcoating)

On **15 brand-new never-used final test seeds** (`[910113..939657]`, `645` full-hour simulations, **`645/645` raw SUMO `tripinfo.xml` independently verified**, `max|Δwait| = 0.00005 s`, **`0` collisions, `0` safety violations everywhere**):

| Controller Group | Train Seeds | Avg Wait (s) | Backlog-Incl Delay (s) | vs `actuated_dual_ring` (95% CI, Wins) | vs `fair_coordinated_ft` (95% CI, Wins) | vs `bb_opt_coord_actuated` (95% CI, Wins) | Collapsed (/45) | Tel / Col / Viol | Gate C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fair_coordinated_ft` *(best swept FT)* | 1 | `72.88` | `76.28` | `+13.79 s [+10.57, +16.96]` (`+22.07%`, `4/45`) | — | `+29.56 s [+25.90, +33.56]` (`+63.28%`, `0/45`) | `6.0` | `0 / 0 / 0` | — |
| `actuated_dual_ring` *(default baseline)* | 1 | `62.51` | `62.49` | baseline | `-13.79 s [-16.96, -10.57]` (`-18.08%`, `41/45`) | `+15.77 s [+12.11, +19.59]` (`+33.77%`, `1/45`) | `0.0` | `0 / 0 / 0` | — |
| **`shared_stage_d_3seed` (AI, 3-seed mean ± SD)** | **3** | **`50.12 ± 1.68`** | **`49.56 ± 1.63`** | **`-12.93 s [-16.32, -9.82]` (`-20.70%`, `42/45`)** | **`-26.72 s [-30.32, -23.53]` (`-35.03%`, `45/45`)** | **`+2.84 s [+2.07, +3.62]` (`+6.08%`, `7/45`)** | **`0.0 [0,0,0]`** | **`0 / 0 / 0`** | **PASS** *(vs actuated)* |
| **`bb_opt_coord_actuated` (non-AI black-box opt.)** | 1 | **`47.17`** | **`46.72`** | **`-15.77 s [-19.59, -12.11]` (`-25.24%`, `44/45`)** | **`-29.56 s [-33.56, -25.90]` (`-38.76%`, `45/45`)** | baseline | **`0.0`** | **`0 / 0 / 0`** | **PASS** *(non-AI)* |

**What this honestly proves — and what it does NOT:**
- **✅ Proven:** One parameter-shared 6-junction Stage D PPO policy (`104-D → 16-D`, single head, `0/135` collapses across 3 seeds) **beats default `actuated_dual_ring` by `-20.70%` (`-12.93 s`, reproduced identically to two decimals from Stage 2b `-20.70%` to Stage 4 `-20.70%`)**, beats `fair_coordinated_ft` by **`-35.03%` (`45/45` wins)**, slashes worst max wait (`706 → 463 s`), and runs a full 24-hour day (`43,363` veh) with **`-28.2%` lower peak-hour wait** and **`0` teleports/collisions/violations**.
- **❌ Crucial honest catch (`bb_opt_coord_actuated`):** Giving a **non-AI black-box optimiser** full static tuning freedom per scenario (`ext_s`, `gap`, `mov_max_greens`, `cycle_s`, `offsets`, `coord_strength`, `ring_order`) achieved **`46.72 s` (`-25.24%` vs actuated)** and **BEAT `shared_stage_d_3seed` by `2.84 s` (`6.08%`, `7/45` AI wins)** on clean traffic AND across **all 5 stress tests**.
  - *Why?* `bb_opt` discovered **`ext_s = 1.0 s`** (morning) and tight **`gap = 2.0 s`** + tighter non-dominant right-turn caps (`8–10 s`) — **`ext_s` wasn't even exposed in the AI's action space!** Also `bb_opt` picks one static oracle profile per known scenario, whereas one shared RL policy adapts online without knowing which scenario it is in.
  - **Bottom line:** Most of the `-20.70%` improvement over default `actuated_dual_ring` comes from **better parameter tuning (gaps, caps, extensions, coordination) for the 2-lane Udyog / 3-lane Dakshin mixed-traffic grid**, NOT from deep neural magic alone.

---

## 2. Per-Scenario Clean Hold-Out (`s4_final_15`, 15 seeds each)

| Group | Morning `bl_delay` (s) | Evening `bl_delay` (s) | Off-Peak `bl_delay` (s) | Worst `maxWait` (s) | `pend_end` | `unfinished` |
|---|---:|---:|---:|---:|---:|---:|
| `fair_coordinated_ft` | `93.33` (`3` col) | `93.51` (`3` col) | `42.00` | `814.0` | `9.91` | `192.11` |
| `actuated_dual_ring` | `79.21` | `81.70` | `26.55` | `706.0` | `0.42` | `188.07` |
| `shared_stage_d_3seed` | `61.56` | `61.31` | `25.80` | **`463.0`** | **`0.00`** | `171.73` |
| `bb_opt_coord_actuated` | **`59.47`** | **`55.44`** | **`25.24`** | `475.0` | **`0.00`** | **`169.60`** |

---

## 3. Morning Stress Suite (`s4_final_15`, 15 seeds each)

| Stress Case | `actuated_dual_ring` `bl` (col / tel) | `shared_stage_d_3seed` `bl` (col / tel) | `bb_opt_coord_actuated` `bl` (col / tel) |
|---|---:|---:|---:|
| `+20%` demand | `159.97 s` (`14/15`, `0`) | `86.96 s` (`5/45`, `0`) | **`73.83 s`** (`0/15`, `0`) |
| `+35%` demand | `244.73 s` (`15/15`, `0`) | `131.93 s` (`16/45`, `0`) | **`101.56 s`** (`3/15`, `0`) |
| `15-min surge` | `116.26 s` (`5/15`, `0`) | `74.41 s` (`0/45`, `0`) | **`66.59 s`** (`0/15`, `0`) |
| `25% right turns` | `95.83 s` (`0/15`, `0`) | `75.55 s` (`0/45`, `0`) | **`69.37 s`** (`0/15`, `0`) |
| `15-min lane block` (`D2_to_D1_1`) | `86.73 s` (`1/15`, `25`) | `65.18 s` (`0/45`, `67` = `22.3/seed`) | **`64.18 s`** (`0/15`, `25`) |

*All stress runs had **`0` collisions** and **`0` safety violations**. Teleports in `lane_blocked_15min` are physical blockage stops behind the disallowed lane.*

---

## 4. Where `-20.70%` Comes From & Why `+20%` Collapses `actuated`

- **Split of Stage 2b `-20.70%` (`results/chandigarh_3x2/stage3b/`):**
  - By scenario: `morning -21.96% (-17.23 s)`, `evening -24.93% (-20.21 s)`, `offpeak -4.64% (-1.27 s)`.
  - Biggest approach gains are on **2-lane Udyog Path**: `evening U_NW_to_U1` **`-47.12 s (-42.6%)`**, `morning U_SE_to_U3` **`-38.85 s (-38.6%)`**, `evening U_SE_to_U3` **`-27.23 s`**, `morning U_NW_to_U1` **`-25.19 s`**. Dakshin Marg saved `-9.1 to -13.0 s`. Small off-peak losses occurred on outer cross stubs (`S3_NE_to_U3 +2.39 s`, `S3_SW_to_D3 +1.88 s`).
  - By junction (`seed 750113` queue): `morning U2 -45.3%`, `U3 -36.8%`, `U1 -33.1%`; `evening U1 -44.7%`.
- **Why `+20%` collapses `actuated` (`14/15` Stage 4, `10/10` Stage 3):** NOT a bad single `(ext, gap)` setting — sweeping 8 configs (`ext ∈ {1.0..2.5}`, `gap ∈ {2.0..3.5}`, `capSL ∈ {35..60}`) collapsed **`4/5` or `5/5` seeds on every single config**, with **99% of undeparted cars (`56.8–268.6` vs `0.4` on Dakshin/cross)** piling onto the **2-lane Udyog Path entry stubs**. Tighter `ext/gap/cap` reduces backlog (`154 → 56.6`), but plain uncoordinated actuated still saturates Udyog at `990 vph` (`+20%`).

---

## 5. Safety Layer & Correlated-Failure Limitation (Option 1 — Owner Decision)

- **Default:** **`optA_only`** (`mode = "accounting"`, `60 s` timeout, `0.00%` normal wait cost, `0.00/h` recalls in clean traffic, **`0` teleports** under `10%` stop-bar invisibility when upstream counters are independent).
- **Correlated 10% failure limitation (plain statement):** If **both** the stop-bar detector AND the upstream counter miss the exact same `10%` of vehicles simultaneously, `optA_only` fires almost no recalls (`1.6–2.8/h`) and produces **`114` (actuated) / `100` (AI) teleports** over 15 validation runs. Real-world deployment requires redundant independent sensors or enabling max-safety mode.
- **Documented "Max-Safety Mode" (`optA_m6_180` — `min_green = 8 s` NOT relaxed):** Combining Option A with a `180 s` probe backstop on the 6 minor movements (`4` right turns + `NE_SL`, `SW_SL`) hits **`0 / 0` teleports** even under correlated 10% failure, at a clean-traffic cost of **`+7.83%` (actuated) / `+12.45%` (AI)** (`141–144` firings/h, **`95.6%` on right turns**). Even with `optA_m6_180`, `shared_ai` (`53.38 s`) still beats `optA_m6_180 actuated` (`67.15 s`, `-20.5%`) and clean `actuated` (`62.27 s`, `-14.3%`).

---

## 6. Robustness Summary (`s3_test_10`, `shared_ai` `seed_740000` vs `actuated`)

- **Sensor noise (`±20%` counts, `±30%` waits, `10%` stop-bar blind, Option A):** `50.44 s` vs `61.03 s` (**`-17.4%`**, **`0` tel**)
- **10-min AI outage -> plain actuated fallback:** `50.43 s` (`0` tel/col/viol/col)
- **Comm loss:** `1` junction (`D2`) **`48.22 s`** · all `6` junctions **`49.24 s`** (`0` tel/col/viol/col)
- **Dead detector (`D2`, 15 min fallback):** `49.22 s` vs `63.26 s` (`0` vs `1` collapse)
- **24-hour run (`43,363` veh):** `37.91 s` mean / **`77.43 s` peak-hr** vs `43.85 s` / `107.90 s` (**`-28.2%` peak-hr**, `0` tel/col/viol/col)
- **Emergency vehicles (20 EVs, legal yellow/AR/minG intact):** On `shared_ai`, EV travel **`234.68 → 219.67 s` (`-15.0 s`)**, other traffic `+6.8 s`, `0` tel/collapses. *(On `actuated`, our soft cap-trim hook broke its default caps, causing `5/5` collapses / `3` tel.)*

---

## 7. Hack Checks, Independent XML Audit & Frozen Bundle

- **Internal links (`shared_stage_d_3seed`):** `max_internal_fullness = 0.29` (`29%`), **`0` samples `> 80%`**, `pending_end = 0.00`, `unfinished = 171.73` (below `actuated` `188.07` & `FT` `192.11`).
- **Independent raw XML audit (`stage4_xml_audit.json`):** **`645 / 645` exact match** (`max|Δwait| = 0.00005 s`, `max|Δtravel| = 0.00005 s`, `max|ΔmaxW| = 0.00000 s`).
- **Frozen bundle:** `results/chandigarh_3x2/stage4/v4_chandigarh_final_bundle.zip`
  - SHA-256: `671341c917390747f0e68cf3b2bf3000afbe55dc5c6d56021ad3d5a17c7582b1`
  - Full manifest: `results/chandigarh_3x2/stage4/SHA256SUMS.txt`

---

## 8. What We Would NOT Claim

1. **NOT validated against real Chandigarh traffic counts or field timings** (demand volumes, NW/SE peak directions, and mixed-traffic parameters are synthetic assumptions).
2. **NOT better than a black-box-tuned non-AI coordinated-actuated controller** (`bb_opt_coord_actuated` beat `shared_stage_d_3seed` by `2.84 s` / `6.08%` clean and won all 5 stress tests).
3. **Does NOT model pedestrians, cyclists' sublane filtering, roundabout weaving, free-left slip lanes, or red-light jumping.**
4. **Does NOT prevent teleports under correlated 10% sensor failure** with default `optA_only` (`114 / 100` tel).
