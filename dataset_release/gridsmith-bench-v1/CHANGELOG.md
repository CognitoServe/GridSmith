# Changelog — GridSmith-Bench

## v1.2.0 (`data-v1.2`)
- Synced `results/claims.json` and `results/paired_comparisons.csv` with the updated roundabout evening verdict (`"unconfirmed: stronger baseline found after test"` — post-test validation scan found an `80 s` FT cycle ~4% better than the `90 s` plan tested).
- Switched tripinfo `.csv.gz` compression to deterministic `mtime=0` headers so identical rebuilds produce byte-identical archives.
- Updated `DATASET_CARD.md`, `README.md`, cover image, `CITATION.cff`, and `dataset-metadata.json` to `data-v1.2`.

## v1.1.0 (`data-v1.1`)
- Re-exported roundabout replays (`replay_left/right.rbz`, `hero_rb_left/right.rbz`) with frozen **`v8.1`** controller (`seed 1160113`, `24.50 s` vs `25.61 s` FT).
- Clarified on cover image and `KNOWN_ISSUES.md` that roundabout `trips/*.csv.gz` files are from pre-fix `v5` (`v5_gate_a2`).
- Documented `runs.csv` as the `3,506`-row evaluation set (excludes `28,203` tuning/exploration runs) and logged the `9` filled `pattern` + `45` retagged `v5-pre-fix` rows.

## v1.0.0 (`data-v1`)
- Initial public benchmark release packaging verified data across repository milestones `v4`–`v9`:
  - `chandigarh_3x2` 4-way crossings (`stage4`, `r4`, `v6_parity`, `v7_e4_unseen`).
  - `chandigarh_rb6` signalised roundabouts (`v5_gate_a2`, `v5_round3`, `round1_v81`, `round2_v9`, `v9_step_d_val`).
- Included sanitized SUMO networks, demand generators, 10 versioned controller JSONs, unified `runs.csv`, `paired_comparisons.csv`, `safety_audit.csv`, `seed_registry.csv`, `24` representative `trips/*.csv.gz` files, `10` binary `.rbz` replays, pandas-only loader + offline `quickstart.ipynb`, cover image, and Kaggle metadata.
