# GridSmith-Bench v1

> **Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.**

Author: **Rehaan Khan**.

**GridSmith-Bench** is a reproducible, offline traffic-signal-control benchmark built on real OpenStreetMap road geometry for two 6-junction Chandigarh-style corridors (`chandigarh_rb6` signalised roundabouts and `chandigarh_3x2` 4-way crossings) in Eclipse SUMO.

- **Good for:** testing new signal controllers against fair tuned fixed-time and adaptive baselines, reproducing every published comparison offline, and studying why tuned fixed-time plans are hard to beat near saturation and on roundabouts.
- **Not good for:** predicting real Chandigarh traffic, claiming real-world travel-time savings, or providing live signal timing advice.

## Headline Numbers (Simulated, Not Real Traffic)
- **4-way crossings (`24 h`, Safe mode, `v1-capsemantics`):** tuned fixed-time `63.23 s` vs GridSmith OAC `48.58 s` (**`-23.2%`**, `3 of 3 days`).
- **Signalised roundabouts (`24 h`, `v8.1` Round 1):** tuned fixed-time `29.45 s` vs GridSmith OAC `26.55 s` (**`-9.9%`**, `3 of 3 days`). Gain comes mostly from off-peak; fixed-time is level or slightly ahead at the morning peak, and evening is unconfirmed (post-test validation scan found an `80 s` fixed-time cycle ~4% better than the `90 s` plan tested).
- **Round 2 check (`5 fresh v9 days`, not pooled):** frozen `v8.1` `26.95 s` vs `30.93 s` (`-12.9%`, `5 of 5 days`). Round 2 (`v9`) scored `27.02 s` and did not beat `v8.1`.
- **Capacity limit:** both roundabout controllers collapse at **`1.1×` assumed demand** with the ring only `9.4%` full — the evidence points to the entry approaches, not the ring, as the limit (not directly measured).
- **Safety audit:** `0` safety violations across millions of raw-SUMO checked transitions (`safety_audit.csv`).

## Quick Start (pandas only, offline)
```python
import sys
sys.path.insert(0, "loader")
import gridsmith_bench as gsb

runs = gsb.load_runs(".")
print(gsb.check_headlines(".").to_string(index=False))
```
Or open `loader/quickstart.ipynb`.

## Folder Map
- `networks/` — SUMO networks, configs, and OSM attribution (`ATTRIBUTION.md`)
- `demand/` — scenario definitions, vehicle mix, and route generators
- `controllers/` — exact JSON parameter sets (including known-defective `v5` and `v1-capsemantics` flags)
- `results/` — `runs.csv` (`3506` rows — **evaluation set only**: validation and test runs; **excludes tuning and exploration runs**), `paired_comparisons.csv` (`24` rows), `safety_audit.csv`, `seed_registry.csv`, `claims.json`, `trips/*.csv.gz` (`24` representative files; Kaggle shows the trips files decompressed as `.csv`, while the release itself contains `.csv.gz`)
- `replays/` — `.rbz` binary replays (`FORMAT.md`)
- `loader/` — pandas-only loader, `quickstart.ipynb`, and `RUN_YOUR_OWN_CONTROLLER.md`

See `DATASET_CARD.md`, `SCHEMA.md`, `KNOWN_ISSUES.md`, `LICENSE_NOTES.md`, and `CHECKSUMS.sha256`.
