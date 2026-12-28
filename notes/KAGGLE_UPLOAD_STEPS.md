# Kaggle Web Upload Steps — GridSmith-Bench v1

> **Do NOT use the `kaggle` CLI or upload any API tokens.** Upload manually through the Kaggle website using this guide.

## 1. Before You Upload
- Folder to upload: **`dataset_release/gridsmith-bench-v1/`** (`42.60 MiB` / `44.67 MB`, `88` files including `CHECKSUMS.sha256`, `16` top-level items — well under Kaggle's `100 GB` total / `50` top-level file limits).
- Cover image ready to upload: **`dataset_release/gridsmith-bench-v1/cover_1200x630.png`** (`1200×630` PNG, dark board, grey vs orange).
- Note: Do **not** upload `dataset_release/gridsmith-bench-raw/` (metadata stub only; full `5,686` raw tripinfo XMLs stay outside the core bundle).
- Optional: zip `gridsmith-bench-v1/` contents into a single `.zip` file before dragging in, so Kaggle preserves the nested folder layout cleanly.

## 2. Click-by-Click Upload
1. Sign in to `https://www.kaggle.com/datasets`.
2. Click **+ Create** → **New Dataset**.
3. Drag and drop `dataset_release/gridsmith-bench-v1/` (or a zip of its contents) into the upload box.
4. Confirm the file preview shows `README.md`, `DATASET_CARD.md`, `SCHEMA.md`, `results/runs.csv`, `controllers/`, `demand/`, `loader/`, `networks/`, `replays/`.
5. **Title** (`15` chars; Kaggle limit `6–50`):
   ```text
   GridSmith-Bench
   ```
6. **Subtitle** (`66` chars; Kaggle limit `20–80`):
   ```text
   Simulated Chandigarh-style traffic signal control benchmark (SUMO)
   ```
7. **Slug / URL:** `gridsmith-bench-v1-sumo` (matching `dataset-metadata.json` `"id": "furyxskull/gridsmith-bench-v1-sumo"` and `"isPrivate": true`).
8. **Visibility:** **Public** (after previewing the files and checking nothing looks unexpected).
9. Click **Create**.

## 3. Ready-to-Paste Description (First Line Must Keep Disclaimer)
```markdown
**Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.**

GridSmith-Bench v1 packages two real-geometry 6-junction Chandigarh-style corridors built for Eclipse SUMO 1.29.0 (signalised roundabouts `chandigarh_rb6` and 4-way crossings `chandigarh_3x2`), alongside versioned fixed-time, black-box-optimised adaptive (GridSmith OAC), and RL (GridSmith-RL) controller configs, unified benchmark tables (`runs.csv`, `paired_comparisons.csv`, `safety_audit.csv`, `seed_registry.csv`), a representative per-vehicle trips subset (`.csv.gz`), binary replays (`.rbz`), and a pandas-only offline quickstart notebook.

**What `runs.csv` contains:** `runs.csv` is the **evaluation set** (**`3,506`** validation and test runs). It does **not** include the tuning and exploration runs logged across the repository history.

### Good For
- Testing new signal controllers against fair tuned fixed-time and adaptive baselines under identical hard safety rules (`yellow 4 s`, `all-red 2 s`, `min green 8 s`, `max green 60 s`, `80%` spillback/ring-full gate).
- Reproducing every published comparison offline (`loader/quickstart.ipynb`).
- Studying why tuned fixed-time plans are hard to beat near saturation and on roundabouts.

### Not Good For
- Predicting real Chandigarh traffic, claiming real-world travel-time savings, or providing live signal timing advice.

### Headline Results (Simulated Only)
- **Roundabouts (`24 h`, Round 1 `v8.1`):** tuned fixed-time `29.45 s` vs GridSmith OAC `26.55 s` (`−9.9%`, `3 of 3 days`). Gain comes mostly from off-peak; fixed-time is level or slightly ahead at the morning peak; evening is **unconfirmed** after a post-test `80 s` fixed-time scan.
- **Roundabouts (`24 h`, Round 2 check, `5 fresh days`, not pooled):** frozen `v8.1` `26.95 s` vs `30.93 s` (`−12.9%`, `5 of 5 days`). Round 2 (`v9`) scored `27.02 s` and was not promoted.
- **4-way crossings (`24 h`, Safe mode, `v1-capsemantics`):** tuned fixed-time `63.23 s` vs GridSmith OAC `48.58 s` (`−23.2%`, `3 of 3 days`).
- **Capacity limit:** both roundabout controllers collapse at `1.1×` assumed demand with the ring only `9.4%` full — the evidence points to the entry approaches, not the ring, as the limit (not directly measured).
- **RL study (E4 unseen `60 × 1 h`):** PPO 3-seed mean `77.47 s` vs optimised adaptive `64.81 s` (`+19.52%`, `4/60` RL wins).
- **Safety audit:** `0` safety violations across `9,568,379` raw-SUMO checked phase changes (`results/safety_audit.csv`).

### Known Issues (Honest Disclosures)
- Crossings adaptive controller carries `v1-capsemantics`: configured green caps are effectively `1 s` longer than stated (`envs/grid_3x2_env.py:800`, est. `0.5–1.5%`, not re-measured).
- Pre-fix `v5` roundabout adaptive configs are kept only for reproducibility and explicitly flagged in `controllers/roundabouts_oac_v5_defective.json` and `runs.csv.known_issue`.
- Lane-based driving only; no pedestrians; synthetic demand assumptions.

### Attribution & Licensing
- **Dataset licence:** Open Data Commons Open Database License (**ODbL-1.0**), because `networks/` derives from **© OpenStreetMap contributors** (ShareAlike + attribution).
- **Code** (`loader/`, `demand/generate_*.py`, GitHub repo): **MIT License** — https://github.com/CognitoServe/GridSmith
- **Simulator:** Eclipse SUMO 1.29.0 (**EPL-2.0**). Live 3D replay: https://cognitoserve.github.io/GridSmith/
```

## 4. Tags, Licence & Cover Image
- **Tags:** `traffic`, `transportation`, `simulation`, `reinforcement-learning`, `smart-cities`, `sumo`
- **Licence dropdown:** Choose **Open Data Commons Open Database License (ODbL)** if listed. If Kaggle's dropdown does not offer ODbL directly, select **Other (specified in description)** and keep the ODbL-1.0 notice at the top of the description (**do not** pick `CC0` or `CC-BY` without confirming ODbL ShareAlike compatibility).
- **Cover image:** On the dataset page, click **Settings** / **Edit banner/thumbnail** and upload `cover_1200x630.png`.

## 5. Usability Score Checklist (Aim for 10/10)
1. **Description & Subtitle:** filled using Sections 2–3 above.
2. **Tags:** add all 6 tags from Section 4.
3. **Licence:** set ODbL-1.0 (or Other citing ODbL-1.0).
4. **Provenance / Sources:** paste `https://github.com/CognitoServe/GridSmith` and `© OpenStreetMap contributors (ODbL 1.0)` + `Eclipse SUMO 1.29.0`.
5. **Expected Update Frequency:** `Never` (or `Annually` if future real-count versions ship).
6. **File & Column Descriptions:** on Kaggle's **Data** tab, fill the short description for `results/runs.csv`, `paired_comparisons.csv`, `safety_audit.csv`, `seed_registry.csv` using `SCHEMA.md` (and copy the column descriptions straight from `SCHEMA.md`).
7. **Upload cover image** (`cover_1200x630.png`).

## 6. After Publishing
1. Copy the live Kaggle dataset URL (e.g. `https://www.kaggle.com/datasets/furyxskull/gridsmith-bench-v1-sumo`).
2. Paste that URL into **`docs/data/branding.json`** under `"dataset_url"`.
3. Update `agents/v6_verify_docs.py` line 138 (`bad_pat` allowlist) to also allow `www\.kaggle\.com/datasets/` (so the zero-CDN verifier keeps passing when `branding.json` contains your Kaggle link).
4. Run:
   ```powershell
   .\.venv\Scripts\python.exe agents\v10_sync_dataset_url.py
   ```
   That single script refreshes `docs/data/SHA256SUMS.txt` and enables the **README badge + link**; `docs/assets/dataset_slot.js` automatically turns on the **nav item**, **footer link**, and **Home Dataset section** across all 4 pages.
5. Commit and push to `main`.
