# Controllers

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

| File | Display Name | Network | Version | Known Issue |
|---|---|---|---|---|
| `crossings_dr_ft.json` | Tuned fixed-time plan (crossings) | `chandigarh_3x2` | `v6-parity` | None |
| `crossings_oac.json` | GridSmith OAC (crossings) | `chandigarh_3x2` | `v1-capsemantics` | v1-capsemantics: pre-step elapsed>=cap check makes configured green caps effectively 1 s longer than stated (0 safety violations; est. 0.5-1.5% delay effect, not re-measured). |
| `crossings_default_actuated.json` | Default actuated (crossings, untuned reference) | `chandigarh_3x2` | `v1-capsemantics` | v1-capsemantics: pre-step elapsed>=cap check makes configured green caps effectively 1 s longer than stated. |
| `crossings_rl_ppo_settings.json` | GridSmith-RL (crossings, experimental) | `chandigarh_3x2` | `v1-capsemantics` | v1-capsemantics: runs atop ActuatedGridController whose configured green caps are effectively 1 s longer than stated. |
| `roundabouts_ft_best_val.json` | Tuned fixed-time plan (roundabouts) | `chandigarh_rb6` | `v5-best-val` | None |
| `roundabouts_oac_v5_defective.json` | GridSmith OAC (roundabouts, pre-fix v5 reference) | `chandigarh_rb6` | `v5-pre-fix` | DEFECTIVE: pre-step elapsed>=cap added +1 s per phase (+2 s/cycle), empty-entry skipping staggered opposite pairs, off-peak search skipped cycles <55 s, and warmup drifted phase alignment. |
| `roundabouts_oac_v81.json` | GridSmith OAC (roundabouts, v8.1 headline) | `chandigarh_rb6` | `v8.1` | None |
| `roundabouts_oac_v9.json` | GridSmith OAC (roundabouts, v9 Round 2 — not promoted) | `chandigarh_rb6` | `v9` | Did not beat v8.1 on fresh seeds (24 h: 27.02 s vs 26.95 s; morning: 41.74 s vs 39.38 s, 1/15 collapsed on seed 6216429; v8.1 also 1/15 collapsed). |
| `roundabouts_default_actuated.json` | Default actuated (roundabouts, untuned reference) | `chandigarh_rb6` | `v5-untuned` | Untuned reference only; collapsed severely without tuning (321.13 s over 24 h in v5). |
| `roundabouts_rl_residual_settings.json` | GridSmith-RL (roundabouts, experimental residual PPO) | `chandigarh_rb6` | `v5-pre-fix-base` | Trained as residual policy around pre-fix v5 bb_opt_widened_params.json (before v8.1 cap/stagger fixes). |
