# v10 Report — GridSmith-Bench v1 Dataset Release

> **Disclaimer:** Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

**Branch:** `v10-dataset-release` (branched from `main` at `cfe7c9a`, merged `--no-ff` to `main`; pre-existing `v10-dataset` commit `e135c32` left untouched) · **Tag:** `data-v1` · **Release path:** `dataset_release/gridsmith-bench-v1/`

## 1. What Is Included
- **Total core size:** **`42.48 MB`** (`88` files including `CHECKSUMS.sha256`, `16` top-level items — well within Kaggle limits `100 GB` / `50` top-level entries / max single file **`9.55 MB`**).
  - `replays/`: **`39.61 MB`** (`10` `.rbz` binary replays + `FORMAT.md` + `meta.json`, `x_meta.json`, `hero_rb_meta.json`)
  - `results/`: **`2.37 MB`** (`runs.csv` `3,506` rows × `19` cols; `paired_comparisons.csv` `24` rows × `15` cols; `safety_audit.csv` `5` rows × `9` cols; `seed_registry.csv` `231` rows × `4` cols; `claims.json`; `rl_study_summary.json`; `trips/` **`24` `.csv.gz` files**, **`70,882` vehicle trips**)
  - `networks/`: **`0.33 MB`** (`chandigarh_3x2`, `chandigarh_rb6`, configs, `ATTRIBUTION.md`)
  - `controllers/`: **`0.04 MB`** (`10` versioned JSONs with `known_issue` field + `INDEX.md`)
  - `demand/`: **`0.04 MB`** (scenario defs, vehicle mix, multipliers, `generate_*.py`)
  - `loader/`: **`0.02 MB`** (`gridsmith_bench.py` pandas-only, offline `quickstart.ipynb`, `RUN_YOUR_OWN_CONTROLLER.md`)
  - Top-level files: **`0.08 MB`** (`README.md`, `DATASET_CARD.md`, `SCHEMA.md`, `KNOWN_ISSUES.md`, `CHANGELOG.md`, `CITATION.cff`, `LICENSE_NOTES.md`, `CHECKSUMS.sha256`, `cover_1200x630.png`, `dataset-metadata.json`)
- **Optional companion stub:** `dataset_release/gridsmith-bench-raw/` (`dataset-metadata.json` + `README.md` only; `5,684` raw tripinfo XMLs excluded from core bundle).
- **Single-config website/README `dataset_url` slot:** added `"dataset_url": ""` in `docs/data/branding.json`, `docs/assets/dataset_slot.js` across all 4 HTML pages, hidden `#dataset-section` in `docs/index.html`, comment slot in `README.md`, and `agents/v10_sync_dataset_url.py`. While empty (`""`), **nothing visible is rendered** (no broken link, no `"coming soon"`).
- **Upload guide:** `notes/KAGGLE_UPLOAD_STEPS.md`.

## 2. What Is NOT Included (and Why)
- Full `5,684` raw `tripinfo.xml` files (`5,841` total `.xml` under `results/`) — kept out so downloads stay fast; regeneration steps provided in `gridsmith-bench-raw/README.md` and `loader/RUN_YOUR_OWN_CONTROLLER.md`.
- Three.js binaries/assets and trained `.zip` RL checkpoints (live in GitHub repo only).
- Real Chandigarh traffic counts, pedestrian phases, or sublane Indian driving (not simulated).
- `v8.1`/`v9` roundabout per-vehicle `trips/` files (raw tripinfo XMLs were not retained for those batches; the `6` roundabout `trips/` files ship from `v5_gate_a2` seed `1160113` with adaptive explicitly named `v5prefix_bb_opt_coord_actuated`).

## 3. Known Issues & Forensic Fixes Found During Packaging
1. **Caught & fixed `.pyc` path leak in Check 5:** first build ran `exec()` in `loader/` before `write_checksums()`, producing `loader/__pycache__/gridsmith_bench.cpython-311.pyc` containing `D:\Traffic_Management`. Fixed with `sys.dont_write_bytecode = True` + cleanup before checksumming; re-verified **`0` privacy findings and `0` `__pycache__`/`.pyc` files**.
2. **Caught & fixed `check_headlines()` crossings 24 h source:** initially pointed at `r4_crossings_24h` (`49.25 s`) instead of the paired `v6_parity_24h` batch (`48.58 s` Safe mode, `42.02 s` default, `63.23 s` FT). Now **`15/15` checks pass**.
3. **Caught & fixed `v7_e4_unseen_24h` blank `pattern` (`9` rows) and `v5_gate_a2` missing `controller_version` (`45` rows):** filled `heldout_24h_unseen` (matching the other 15 rows in the same file) and tagged `v5-pre-fix`.
4. **Historical seed-registry typo disclosed (not hidden):** `notes/seed_registry.md:13` wrote `2010113, 2012217, 2014319` for `v4x_r4_24h_3`, while `agents/v4x_r4_part2_fresh_test.py:74` actually executed `2010113, 2020227, 2030341`; and `v5_r3_*` shorthand expanded to `1510113..1539657`, `1610113..1629091`, `1710113/1720227/1730341`. Added factual footnote to `notes/seed_registry.md` and `KNOWN_ISSUES.md` #7.
5. **Blank optional columns preserved honestly:** `throughput`, `stuck`, `avg_wait_s` (`v9` Step D val), and `collapsed` (`10` `outage_10m` rows in `dr_ft_parity_runs.csv`) remain blank where omitted by source CSVs.
6. **Controller defects flagged in `controllers/` and `runs.csv`:** `v1-capsemantics` (crossings `+1 s` green-cap behaviour, NOT modified) and `v5-pre-fix` (roundabout `+1 s` cap + stagger bugs, fixed in `v8.1`).
7. **Cover accuracy:** updated cover subtitle to **`9.57M audited changes`** (`32,079 + 4,516,404 + 1,946,212 + 3,073,684 = 9,568,379`), matching `safety_audit.csv`.
8. **Historical XML count note:** `results/` holds **`5,684` `tripinfo` XMLs** (`5,841` total `.xml`); used exact verified counts throughout `dataset_release/`. (Existing `README.md` `V7_AT_A_GLANCE` block was left untouched.)

## 4. Automated Verification Evidence (`agents/v10_verify_dataset.py`)
- **Check 1 (Numbers match `claims.json`):** PASS — `16` numeric/text assertions matched across `DATASET_CARD.md`, `README.md`, `quickstart.ipynb`; `results/claims.json` byte-equal to `docs/data/claims.json`; mandatory disclaimer verified in first 6 lines of every README and `DATASET_CARD.md`.
- **Check 2 (Offline temp-copy notebook):** PASS — copied bundle to fresh `TemporaryDirectory()`, monkeypatched `socket.socket` to raise, executed all code cells; **`15/15`** headline checks matched; printed **`"all comparisons reproduced"`**.
- **Check 3 (Schema):** PASS — `runs.csv` (`3,506` rows, `19` cols), `paired_comparisons.csv` (`24` rows, `15` cols), `safety_audit.csv` (`5` rows, `9` cols), `seed_registry.csv` (`231` rows, `4` cols); all columns documented in `SCHEMA.md`; required columns non-empty; **`0` duplicate `run_id`**; **`5/5` `n < 10` rows have blank CI**; `10` controller JSONs checked; `24` `.csv.gz` trip files (`70,882` trips); `10` valid gzip `.rbz` replays.
- **Check 4 (`seed_split` vs `notes/seed_registry.md`):** PASS — `231` seeds and `3,506` runs agree (`burned-test: 3,346`, `validation: 160`).
- **Check 5 (Checksums, privacy, Kaggle limits, sizes):** PASS — **`87/87`** SHA-256 checksums verified; **`0` privacy findings across `90` files** (`0` `__pycache__`/`.pyc`); `title=15` (`6–50`), `subtitle=66` (`20–80`), `top_level=16/50`, `max_file=9.55 MB` (`<100 MB`); total **`42.48 MB`**.

## 5. Repo Safety & Upload Reminder
- No simulations re-run, no controllers/results/seeds/claims altered, no `kaggle` CLI executed, no credentials created or touched.
- Next manual action for owner: follow `notes/KAGGLE_UPLOAD_STEPS.md` to upload `dataset_release/gridsmith-bench-v1/` on Kaggle, then paste the published URL into `docs/data/branding.json` (`dataset_url`) and run `agents/v10_sync_dataset_url.py`.
