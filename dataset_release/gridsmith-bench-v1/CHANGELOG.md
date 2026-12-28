# Changelog — GridSmith-Bench

## v1.10.0 (`data-v1.10`)
- Aligned release metadata, `CITATION.cff`, `DATASET_CARD.md`, `cover_1200x630.png`, carousel slide 8, and docs to `data-v1.10` (includes the `112 tests` `snapshot_note` update from `data-v1.9`; zero measured numbers changed).

## v1.9.0 (`data-v1.9`)
- Updated `snapshot_note` in `results/claims.json` and `results/rl_study_summary.json` from `106 tests` to `112 tests` (zero measured numbers changed).

## v1.8.0 (`data-v1.8`)
- Added explicit note that Kaggle shows the trips files decompressed as `.csv`, while the release itself contains `.csv.gz` (`README.md`, `KNOWN_ISSUES.md`).
- Set `dataset-metadata.json` `"isPrivate": true` and replaced the placeholder `"id"` with `"furyxskull/gridsmith-bench-v1-sumo"`.

## v1.7.0 (`data-v1.7`)
- Set `Rehaan Khan` as author across `CITATION.cff`, `DATASET_CARD.md`, `README.md`, and `cover_1200x630.png` (and root `LICENSE`, `CITATION.cff`, `README.md`, site pages, and carousel closing slide).
- Enforced strict URL-only rules for the GitHub org and Kaggle handle in `agents/v10_consistency_audit.py`.

## v1.6.0 (`data-v1.6`)
- Hedged item 6 in `KNOWN_ISSUES.md` to match the repo `1.1×` capacity wording rule (*"the evidence points to the entry approaches, not the ring, as the limit — not directly measured"*).

## v1.5.0 (`data-v1.5`)
- Hedged the `1.1×` roundabout capacity note in `README.md` to match the repo wording rule (*"evidence points to the entry approaches, not the ring, as the limit — not directly measured"*).
- Updated `KNOWN_ISSUES.md` item 7 test count (`106` -> `112` tests across `21` test files after `tests/test_claims_recompute.py` was added in `data-v1.4`) and synced `docs/RESULTS.md` (`5,843` XMLs, `21` test files / `112` tests).

## v1.4.0 (`data-v1.4`)
- Removed the 7 raw `ci95_s` arrays on `n=3` rows from public `results/claims.json` (archived in repo under `results/archived_n3_cis.json`).
- Added permanent recompute test `tests/test_claims_recompute.py` verifying every `claims.json` row against raw CSVs and `runs.csv`.

## v1.3.0 (`data-v1.3`)
- Synced `README.md`, `DATASET_CARD.md`, `CHANGELOG.md`, `CITATION.cff`, cover image, and `dataset-metadata.json` to `data-v1.3` and aligned `9.4%` roundabout ring fullness across all docs (`step_d_sweep_summary.json`).
- Clarified controller labels as optimisation-based across metadata/docs and aligned dataset scope notes to exclude tuning and exploration runs.
- Preserved neutral `unconfirmed` verdict on `paired_comparisons.csv` (`rb_r1_3`) and updated charts/docs accordingly.

## v1.2.0 (`data-v1.2`)
- Synced `results/claims.json` and `results/paired_comparisons.csv` with the updated roundabout evening verdict (`"unconfirmed: stronger baseline found after test"` — post-test validation scan found an `80 s` FT cycle ~4% better than the `90 s` plan tested).
- Switched tripinfo `.csv.gz` compression to deterministic `mtime=0` headers so identical rebuilds produce byte-identical archives.
- Updated `DATASET_CARD.md`, cover image, `CITATION.cff`, and `dataset-metadata.json` to `data-v1.2` (`README.md` tag line updated in `data-v1.3`).

## v1.1.0 (`data-v1.1`)
- Re-exported roundabout replays (`replay_left/right.rbz`, `hero_rb_left/right.rbz`) with frozen **`v8.1`** controller (`seed 1160113`, `24.50 s` vs `25.61 s` FT).
- Clarified on cover image and `KNOWN_ISSUES.md` that roundabout `trips/*.csv.gz` files are from pre-fix `v5` (`v5_gate_a2`).
- Documented `runs.csv` as the `3,506`-row evaluation set (excludes tuning and exploration runs) and logged the `9` filled `pattern` + `45` retagged `v5-pre-fix` rows.

## v1.0.0 (`data-v1`)
- Initial public benchmark release packaging verified data across repository milestones `v4`–`v9`:
  - `chandigarh_3x2` 4-way crossings (`stage4`, `r4`, `v6_parity`, `v7_e4_unseen`).
  - `chandigarh_rb6` signalised roundabouts (`v5_gate_a2`, `v5_round3`, `round1_v81`, `round2_v9`, `v9_step_d_val`).
- Included sanitized SUMO networks, demand generators, 10 versioned controller JSONs, unified `runs.csv`, `paired_comparisons.csv`, `safety_audit.csv`, `seed_registry.csv`, `24` representative `trips/*.csv.gz` files, `10` binary `.rbz` replays, pandas-only loader + offline `quickstart.ipynb`, cover image, and Kaggle metadata.
