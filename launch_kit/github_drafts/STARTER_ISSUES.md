# Starter GitHub Issues Draft (4 Issues — Not Created)

## Issue 1: Model pedestrian crossings and signal phases
- **Labels:** `enhancement`, `simulation`, `help wanted`
- **Body:** Zebra crossings are currently rendered visually in the 3D replay, but pedestrian demand and pedestrian signal phases are not modelled. Adding pedestrian crossing phases and measuring their delay impact on both fixed-time and adaptive controllers would significantly improve realism. Note: keep all existing hard safety clearances (`yellow 4 s`, `all-red 2 s`, `min green 8 s`, `max green 60 s`) intact and verify `0` violations via raw-SUMO audit.

## Issue 2: Collect and calibrate real Chandigarh traffic counts
- **Labels:** `data`, `calibration`, `help wanted`
- **Body:** All current demand scenarios are synthetic assumptions. To move beyond a "Chandigarh-style simulation" toward a validated local model, we need 15-minute classified vehicle counts (two-wheelers, autos, cars, buses, trucks) across morning, evening, and off-peak windows, plus observed queue lengths / typical travel times and sublane driving calibration in SUMO.

## Issue 3: Add a second city corridor using the same benchmark harness
- **Labels:** `enhancement`, `benchmark`, `good first issue`
- **Body:** The benchmark currently uses Sector 33 / Dakshin Marg / Udyog Path geometry from OpenStreetMap (Chandigarh). Adding another real-geometry corridor (e.g., an asymmetric European or North American grid, or another Indian arterial) with the exact same `docs/USE_THIS_FOR_RESEARCH.md` safety wrapper and paired-CI protocol would test whether black-box search still dominates RL across different topologies.

## Issue 4: Fresh-seed test of the 80 s roundabout evening fixed-time plan
- **Labels:** `benchmark`, `reproducibility`, `good first issue`
- **Body:** A post-test validation scan (`results/v10_ft_fairness_val/ft_cycle_scan_val_summary.json`) found an `80 s` proportional fixed-time cycle (`D=(46,22), U=(49,19)`) about `1.23 s` (`~3.8%`) lower than the `90 s` plan used in `v8.1` evening tests (`4/5` validation seeds). Because we did not re-test on fresh seeds, the roundabout evening verdict is marked `"unconfirmed: stronger baseline found after test"`. A clean PR would register fresh unused seeds (`git grep -wE` proof), run `80 s` FT vs frozen `bb_opt_v81` once (plus `3–5` fresh `24 h` days), and report the outcome honestly.
