<p align="center">
  <img src="docs/banner.svg" alt="GridSmith — Chandigarh-style 3D traffic signal simulation" width="100%" />
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg" />
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" />
  <img alt="SUMO" src="https://img.shields.io/badge/simulator-SUMO-1f2937.svg" />
  <img alt="Three.js" src="https://img.shields.io/badge/3D-Three.js-000000.svg" />
  <img alt="Simulation only" src="https://img.shields.io/badge/status-simulation%20only-d97706.svg" />
</p>

**Side-by-side 3D traffic signal simulation on real Chandigarh road geometry.**

**Live demo:** https://cognitoserve.github.io/GridSmith/

<!-- DATASET_SLOT:START -->
<!-- DATASET_SLOT:END -->

> *Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data.*

<p align="center">
  <img src="docs/preview.gif" alt="Roundabout D2 — one 18-minute excerpt, seed 1160113, not the average; morning-peak average is a tie" width="100%" />
  <br />
  <sub><em>Roundabout D2: one 18-minute excerpt, seed 1160113, not the average; morning-peak average is a tie.</em></sub>
</p>

---

## Headline Result
- **4-way crossings (24 h, Safe mode):** tuned fixed-time **`63.23 s`** vs GridSmith OAC **`48.58 s`** (**`-23.2%`**, `3 of 3 days`).
- **Signalised roundabouts (24 h, v8.1):** tuned fixed-time **`29.45 s`** vs GridSmith OAC **`26.55 s`** (**`-9.9%`**, `3 of 3 days`) — gains come mostly off-peak; morning-peak average is a tie.
- **Safety audit:** **`0` violations** across **`9,568,379`** raw-SUMO checked signal changes (`847` runs). Full tables, charts, and historical runs live in [docs/RESULTS.md](docs/RESULTS.md).
- **Validation-only FT fairness check:** a wider `[28, 125] s` random search did not beat the `90 s` roundabout baseline; a proportional cycle scan (`50–88 s`, `v5_val_5`) tied morning at `88 s` (`36.76 s` vs `36.78 s`) and found `80 s` slightly lower in evening (`31.00 s` vs `32.23 s`, `4/5` val seeds; `ft_best_val` kept unchanged). Details in [docs/RESULTS.md](docs/RESULTS.md).
- **Round-2 morning edge case:** Collapse = throughput under 95% of demand or entry backlog growth over 25 vehicles. On seed `6216429`, fixed-time was `51.46 s` (not flagged, longest wait `509 s`), `v8.1` was `53.18 s` (flagged, longest wait `315 s`), and `v9` was `60.36 s` (flagged); both plans were near the threshold.

---

## What I Learned About RL
- **Shared PPO beat joint PPO:** one policy shared across 6 junctions beat a single monolithic policy by `16.6 s` with zero collapses.
- **Residual RL equalled the optimiser:** learning small tweaks around the tuned adaptive controller matched it, without improving on it.
- **Unseen demand:** RL beat both tuned fixed-time plans on held-out demand patterns, but still lost to the optimisation-based controller.
- **Full 24 h day:** RL failed to keep up with the optimiser over a simulated 24-hour day.

---

## FAQ
**How close was RL to GridSmith OAC over a full day?** On the same-seed 24 h crossings runs, GridSmith OAC beat RL **`43.06 s` vs `52.69 s`** (default recall) and **`49.25 s` vs `60.85 s`** (Safe mode).

**Why isn't GridSmith OAC called "AI"?** It tunes signal timings with black-box optimisation rather than a learned neural network. Only the experimental PPO controller is learned.

---

## What This Does Not Show
- Real-world Chandigarh congestion, travel-time savings, or live deployment readiness.
- Pedestrian crossings or lane-less two-wheeler/auto filtering (lane-based driving only).
- Consistent morning-peak gains on roundabouts (both plans collapse at `1.1×` assumed demand while the ring is `~10%` full).
- That RL beats a well-tuned adaptive optimiser.

---

## Dataset (`GridSmith-Bench v1`)
- Packaged offline release in [dataset_release/gridsmith-bench-v1/](dataset_release/gridsmith-bench-v1/) (`42.59 MB`, `ODbL-1.0` for OSM-derived geometry; `data-v1.1`).
- Includes `3,506` evaluation runs (tuning/exploration runs excluded), paired comparisons, raw safety audits, replays, and an offline pandas-only notebook: [loader/quickstart.ipynb](dataset_release/gridsmith-bench-v1/loader/quickstart.ipynb).
- Note: the `6` roundabout per-vehicle `trips/*.csv.gz` files come from pre-fix `v5` (results tables include `v8.1`).

---

## Reproduce Locally
Tested on **Python 3.11** (supports **Python 3.10+**).

**Open the 3D site (Windows PowerShell):**
```powershell
git clone https://github.com/CognitoServe/GridSmith.git
cd GridSmith
python -m http.server 8000 --directory docs
```

**Open the 3D site (macOS / Linux):**
```bash
git clone https://github.com/CognitoServe/GridSmith.git
cd GridSmith
python3 -m http.server 8000 --directory docs
```

**Inspect one current `v8.1` roundabout seed (`4210113`, morning) in `runs.csv`:**
```bash
python -c "import pandas as pd; r = pd.read_csv('dataset_release/gridsmith-bench-v1/results/runs.csv'); print(r[(r.seed==4210113) & (r.test_round=='round1_v81') & (r.scenario=='normal_morning') & (r.controller.isin(['bb_opt_v81','ft_best_val']))][['controller','controller_version','backlog_inclusive_delay_s','avg_wait_s']].to_string(index=False))"
```

**Re-export the `18-minute` `v8.1` replay excerpt (`seed 1160113`, `24.50 s` vs `25.61 s` FT):**
```bash
python agents/v5_export_docs_replay.py --demo-ctrl bb_opt_v81 --seed 1160113 --total-s 1080 --hz 10
```

**Offline notebook (no SUMO needed):** open `dataset_release/gridsmith-bench-v1/loader/quickstart.ipynb` and run all cells (pandas only).

---

## Licence & Citation
- **Code:** [MIT License](LICENSE) · **Map geometry:** © OpenStreetMap contributors ([ODbL](https://opendatabasecommons.org/licenses/odbl/)) · **Simulator:** Eclipse SUMO (EPL-2.0) · **3D / Fonts:** Three.js (MIT), Geist (OFL 1.1).
- Cite via [CITATION.cff](CITATION.cff).
