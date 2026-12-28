# Facts for Launch Posts (GridSmith)

Every number below comes directly from `docs/data/claims.json` (audited against raw SUMO outputs). Never round differently, never drop the caveats, and never quote a single-run replay as an average.

## Quotable Numbers & Allowed Wording

| Fact | Value | `claims.json` key | Allowed wording |
| --- | --- | --- | --- |
| Crossings 24 h (Safe mode vs tuned FT) | `63.23 s → 48.58 s` (`-23.2%`, `3 of 3 days`) | `crossings_table[label="24 h headline (optA_m6_180 max-safety, n=3)"]` | "In a simulated 24 h day on 4-way crossings (3 simulated days), GridSmith OAC in Safe mode reduced average backlog-inclusive delay by 23.2% (63.23 s → 48.58 s) vs a tuned fixed-time plan." |
| Crossings Safe mode cost | `42.02 s → 48.58 s` (`+15.6%`) | `max_safety_cost` | "Safe mode adds a 180 s probe green so approaches are still served if detectors fail; it costs about 16% more delay." |
| Crossings evening (15 fresh seeds) | `81.55 s → 60.55 s` (`-25.8%`, `15/15`) | `crossings_table[label="Normal Evening (m6_180, n=15)"]` | "On 4-way crossings evening peak (15 fresh seeds, Safe mode), delay fell 25.8% (81.55 s → 60.55 s)." |
| Crossings demand sweep (`90%` morning) | `87.62 s → 79.33 s` (`-9.5%`, `10/10`) | `demand_sweep[scale=0.9]` | "As morning demand approaches saturation (90% scale), the crossing gain drops under 10% (-9.5%)." |
| Crossings parity fix | `91.99 s → 63.23 s` | `phase_parity` + `results/v4_crossing_r4/part2_24h_headline_stats.json:10` | "In Round 4, default recall vs legacy 106.06 s FT was −59.4%. After adding lead-lag parity (FT 91.99 s → 63.23 s), Safe mode (48.58 s vs 63.23 s) is −23.2%." |
| Crossings tuning budgets | `324` vs `308` evals | `phase_parity.equal_budget_evals_*` | "Crossings fixed-time and OAC were tuned with comparable budgets (324 vs 308 evaluations)." |
| Roundabouts 24 h (`v8.1`, round 1) | `29.45 s → 26.55 s` (`-9.9%`, `3 of 3 days`) | `roundabouts_table[label="24 h headline (v8.1 fixed, n=3)"]` | "On signalised roundabouts (3 simulated days), GridSmith OAC cut 24 h delay by 9.9% (29.45 s → 26.55 s), mostly off-peak." |
| Roundabouts off-peak (15 fresh seeds) | `14.62 s → 12.74 s` (`-12.9%`, `15/15`) | `roundabouts_table[label="Normal Off-Peak (v8.1, n=15)"]` | "Off-peak roundabouts (15 fresh seeds): 14.62 s → 12.74 s (-12.9%, 15/15)." |
| Roundabouts morning peak (round 1 & 2) | `+1.3%` (`7/15`, round 1), `+3.3%` (`7/15`, round 2) | `roundabouts_table[Normal Morning]` & `roundabout_test_rounds.round2_v81_morning` | "Fixed-time is level or slightly ahead at the roundabout morning peak (+1.3% round 1, +3.3% round 2)." |
| Roundabouts evening (unconfirmed) | `32.48 s → 31.68 s` (`-2.5%`, `11/15`) | `roundabouts_table[label="Normal Evening (v8.1, n=15)"]` | "After the test, a validation scan found an evening fixed-time cycle (80 s) about 4% better than the 90 s plan tested; I did not re-test, so I do not claim an evening win." |
| Roundabouts round 2 check (`5` days) | `30.93 s → 26.95 s` (`-12.9%`, `5 of 5 days`) | `roundabout_test_rounds.round2_v81_check` | "Separate round-2 check on 5 fresh days (not pooled with round 1): 26.95 s vs 30.93 s (-12.9%)." |
| Raw SUMO safety audit | `0` violations in `9,568,379` signal changes (`847` runs) | `roundabout_raw_audit` + `rl_study.by_the_numbers` | "An independent raw-SUMO audit found 0 safety violations across 9,568,379 checked signal changes (4 audit sets: crossings E4, roundabouts v5 round 3, v8.1, v9)." |
| Shared vs joint PPO (crossings) | `49.44 s` (`[0,0,0]`) vs `65.99 s` (`[3,0,3]`) vs `62.34 s` untuned actuated | `rl_study.e2_training_evidence.shared_vs_joint_comparison` | "On crossings, parameter-shared PPO beat one joint policy (49.44 s, 0 collapses vs 65.99 s, 6 collapses) and beat untuned actuated dual-ring (62.34 s, 43/45)." |
| Residual RL vs optimiser (val) | `46.46 s` vs `46.40 s` | `rl_study.e3_ablations` | "Residual RL matched the black-box optimiser on validation (46.46 s vs 46.40 s) but did not beat it." |
| Unseen 1 h demand (60 crossing runs) | RL `77.47 s` vs OAC `64.81 s` (`+19.5%`), vs FT mix `93.16 s` (`-16.8%`), vs FT nom `94.68 s` (`-18.2%`) | `rl_study.e4_generalisation.overall_60_1h_rl_vs` | "On 60 unseen 1 h crossing runs, PPO beat tuned fixed-time plans (-16.8% and -18.2%) but lost to the tuned optimiser (+19.5%)." |
| Unseen 24 h day (3 days, crossings) | RL `123.0 s` vs OAC `64.3 s` | `rl_study.e4_generalisation.patterns[heldout_24h_unseen]` | "RL failed a full unseen 24 h day (123.0 s vs 64.3 s), likely because training episodes were short (a hypothesis, not tested)." |

## Forbidden Claims (Do NOT Write)

- Never write **"validated in Chandigarh"**, **"real Chandigarh traffic data"**, or **"cuts real-world congestion by X%"**.
- Never call **GridSmith OAC** "AI" or "reinforcement learning" — it is a rule-based adaptive controller tuned by black-box search.
- Never claim a **roundabout evening win** (post-test validation scan found an 80 s FT cycle ~4% better).
- Never claim **RL beats a tuned adaptive optimiser**.
- Never say **shared PPO beat fixed-time** on the `43/45` / `-20.7%` result — that baseline was **untuned actuated dual-ring (`62.34 s`)**.
- Never present a **single-run replay** (such as `seed 1160113`) as the average result.
- Never print a **95% confidence interval for `n < 10`** (always write `"3 simulated days"` or `"5 of 5 days"`).
- Never claim the entry approaches were directly isolated as the `1.1×` bottleneck — write *"the evidence points to the entry approaches, not the ring, as the limit (not directly measured)"*.

## 5 Mandatory Honesty Facts (Include in Every Launch Post)

1. **Simulation only:** Chandigarh OSM road geometry, synthetic SUMO traffic, assumed demand levels, and assumed fixed-time plans — **not** validated against real Chandigarh data.
2. **Roundabout caveats:** The `-9.9%` 24 h roundabout gain is mostly off-peak; morning peak is a tie (`+1.3%` round 1, `+3.3%` round 2); evening is unconfirmed after a post-test validation scan found an `80 s` fixed-time cycle ~`4%` better.
3. **Why OAC is not called AI:** GridSmith OAC is a rule-based adaptive controller tuned by black-box search on validation seeds. In this setup, black-box search beat PPO (`64.81 s` vs `77.47 s` on 60 unseen 1 h runs).
4. **Known limitations:** No pedestrians, lane-based driving only (no lane-less two-wheeler/auto filtering), `v1-capsemantics` note on crossings (`+1 s` effective tuned cap, estimated `0.5–1.5%`, not re-measured), and Safe mode costs `+15.6%` delay to protect against correlated detector failure.
5. **Saturation limit:** Both roundabout plans collapse at `1.1×` assumed demand with the ring `9.4%` full (`step_d_sweep_summary.json`), and crossing gains shrink under `10%` (`-9.5%`) at `90%` morning scale.
