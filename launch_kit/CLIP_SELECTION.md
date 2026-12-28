# Launch Clip Selection (`launch_kit/CLIP_SELECTION.md`)

## Rule for Roundabout Morning-Peak Tie Scene (`rb_morning_med`)
- **Rule:** Sort all 15 paired fresh test seeds (`v8_rb_test_15`, `results/v81_roundabouts/fresh_test_all_runs.csv`) by `(bb_opt_v81 - ft_best_val)` backlog-inclusive delay, pick the **exact median seed (8th of 15)**, verify `collapsed == False`, and export a `30 s` `D2` slice (`600–630 s` @ `10 Hz`) without reusing `hero_rb_*` (`seed 1160113`).
- **Selected median seed:** **`4216429`** (`39.02 s` FT vs `40.55 s` v8.1 OAC, `+1.54 s` = **`+3.9%`**, `0` collapses — matches the honest morning-peak cohort tie where FT is level or slightly ahead).

| Rank | Seed | Tuned FT (s) | GridSmith OAC v8.1 (s) | Paired Diff (s) | % Diff | Collapsed | Selected |
|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | `4235429` | 47.24 | 42.00 | -5.24 | -11.1% | no |  |
| 2 | `4220643` | 39.80 | 35.55 | -4.25 | -10.7% | no |  |
| 3 | `4224863` | 45.06 | 40.93 | -4.14 | -9.2% | no |  |
| 4 | `4226979` | 35.21 | 33.47 | -1.74 | -4.9% | no |  |
| 5 | `4210113` | 39.30 | 38.25 | -1.05 | -2.7% | no |  |
| 6 | `4212217` | 33.84 | 33.52 | -0.31 | -0.9% | no |  |
| 7 | `4233317` | 35.19 | 35.02 | -0.18 | -0.5% | no |  |
| 8 | `4216429` | 39.02 | 40.55 | +1.54 | +3.9% | no | **MEDIAN** |
| 9 | `4237541` | 36.86 | 38.61 | +1.76 | +4.8% | no |  |
| 10 | `4239657` | 31.90 | 33.71 | +1.81 | +5.7% | no |  |
| 11 | `4218531` | 35.38 | 37.95 | +2.57 | +7.3% | no |  |
| 12 | `4231203` | 32.13 | 34.78 | +2.65 | +8.3% | no |  |
| 13 | `4222757` | 37.86 | 41.53 | +3.67 | +9.7% | no |  |
| 14 | `4229091` | 34.69 | 39.29 | +4.60 | +13.3% | no |  |
| 15 | `4214319` | 35.60 | 40.89 | +5.28 | +14.8% | no |  |
