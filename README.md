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

# GridSmith

Built by Rehaan Khan.

Does adaptive traffic-signal control beat a well-tuned fixed-time plan? A SUMO study on real Chandigarh road geometry, with a side-by-side 3D replay, an RL experiment and an open dataset.

**Live demo:** https://cognitoserve.github.io/GridSmith/

<!-- DATASET_SLOT:START -->
[![GridSmith-Bench Dataset](https://img.shields.io/badge/dataset-GridSmith--Bench-ff6a1a.svg)](https://www.kaggle.com/datasets/furyxskull/gridsmith-bench-v1-sumo)

**Benchmark dataset (GridSmith-Bench v1, simulated):** https://www.kaggle.com/datasets/furyxskull/gridsmith-bench-v1-sumo
**Offline notebook (3 charts, zero SUMO needed):** https://www.kaggle.com/code/furyxskull/gridsmith-bench-v1-offline-results-charts
<!-- DATASET_SLOT:END -->

> *Chandigarh-style simulation using real road geometry; traffic, demand level and the tuned fixed-time plan NOT validated against real data.*

<p align="center">
  <img src="docs/preview.gif" alt="Roundabout D2 — one 18-minute excerpt, seed 1160113, not the average; morning-peak average is a tie" width="100%" />
  <br />
  <sub><em>Roundabout D2: one 18-minute excerpt, seed 1160113, not the average; morning-peak average is a tie.</em></sub>
</p>

---

## What I Built
- **Simulator setup:** a 6-junction 3×2 grid using Dakshin Marg and Udyog Path geometry from OpenStreetMap, modelled both as 4-way crossings and as signalised roundabouts.
- **Safety layer (enforced every second):** yellow `4 s`, all-red `2 s`, minimum green `8 s`, maximum green `60 s`, and no conflicting greens.
- **GridSmith OAC (Optimised Adaptive Control):** an adaptive, rule-based controller whose settings are tuned by black-box search on validation seeds (not a learned policy). OAC extends green while queues are waiting and skips empty movements, within the safety rules.
- **GridSmith-RL:** one PPO policy shared across the 6 junctions (experimental).
- **3D replay site & open dataset:** a zero-CDN Three.js comparison viewer and an offline reproducible dataset package.

## How I Kept the Test Fair
- Fixed-time baselines were tuned by search on validation seeds: crossings used `324` vs `308` evaluations; roundabouts off-peak used `128` vs `128`; roundabout morning and evening fixed-time came from a smaller 3-value grid (`90, 102, 114 s`), which is why evening is marked unconfirmed.
- Final numbers use fresh seeds run once.
- Delay counts vehicles stuck waiting outside the map boundary, not just completed trips.
- Paired bootstrap 95% confidence intervals are used for comparisons (`n ≥ 10`); no CIs are shown when `n < 10`.
- An independent raw-SUMO audit found `0` violations across **`9,568,379`** signal changes (`847` runs) across `4` audit sets (crossings E4, roundabouts `v5` round 3, `v8.1`, `v9`).

## Results
- **4-way crossings (24 h, Safe mode):** **`63.23 s`** → **`48.58 s`** (**`-23.2%`**, `3 simulated days`, vs tuned fixed-time). Safe mode adds a `180 s` probe green so the controller still serves approaches if detectors fail; it costs about `16%` more delay.
- **Signalised roundabouts (24 h):** **`29.45 s`** → **`26.55 s`** (**`-9.9%`**, `3 simulated days`), with the gain mostly off-peak and the morning peak a tie.
- **Post-test evening caveat:** After the test, a validation scan found an evening fixed-time cycle (`80 s`) about `4%` better than the plan I used, and I did not re-test, so I do not claim an evening win and the 24 h roundabout gain is probably a bit smaller.

Full tables, validation scan details, and Round 2 edge cases live in [docs/RESULTS.md](docs/RESULTS.md).

## What I Learned

**Engineering**
- My first crossings result looked like about -59% against a fixed-time plan without proper lead-lag phases. After I added those phases, fixed-time got much stronger and the honest number became about -23%.
- My first roundabout controller lost (`+8.9%`) until I found a one-second off-by-one in controller timing, a missed short-cycle range off-peak, and opposite entries being staggered, then verified equality with fixed-time (`0.000 s` on `30/30` validation runs) before re-testing.
- A second improvement round (`v9`) did not beat `v8.1`, so I kept `v8.1` and disclosed `2` test rounds.

**Reinforcement learning**
- On crossings, shared PPO beat one joint policy (`49.44 s` vs `65.99 s`, `0` collapses vs `6`).
- Residual RL matched the optimiser but did not improve on it (`46.46 s` vs `46.40 s`).
- On unseen demand, RL beat both tuned fixed-time plans (`-16.8%` and `-18.2%`) but lost to the optimiser (`+19.5%`).
- RL failed a full 24 h day (`123.0 s` vs `64.3 s`), probably because training episodes were short *(a hypothesis, not tested)*.
- RL could not tune the green-extension setting.

**Takeaway:** in this setup, black-box search was a very strong baseline.

## What This Does Not Show
- Real-world Chandigarh congestion, travel-time savings, or live deployment readiness.
- Pedestrian crossings or lane-less two-wheeler/auto filtering (lane-based driving only).
- Consistent morning-peak gains on roundabouts (both plans collapse at `1.1×` demand with the ring `9.4%` full; the evidence points to the entry approaches, not the ring, as the limit — not directly measured).
- That RL beats a well-tuned adaptive optimiser.

## Dataset (`GridSmith-Bench v1`)
- Packaged offline release in [dataset_release/gridsmith-bench-v1/](dataset_release/gridsmith-bench-v1/) (`42.60 MiB` / `44.67 MB`, `ODbL-1.0` for OSM-derived geometry; tag `data-v1.10`).
- Contains `3,506` evaluation runs (tuning/exploration runs excluded), paired comparisons, raw safety audits, replays, and an offline notebook.
- Note: the `6` roundabout per-vehicle `trips/*.csv.gz` files are from pre-fix `v5` (results tables include `v8.1`).
- Building your own controller? See [docs/USE_THIS_FOR_RESEARCH.md](docs/USE_THIS_FOR_RESEARCH.md).

## Reproduce Locally
Tested on **Python 3.11** (`3.10+` supported).

**1. Offline notebook (reproduces `15/15` headline checks, no SUMO needed):**
Open `dataset_release/gridsmith-bench-v1/loader/quickstart.ipynb` and run all cells (pandas only).

**2. View the 3D site locally (no install needed):**
```bash
git clone --depth 1 https://github.com/CognitoServe/GridSmith.git   # full history is about 200 MB
cd GridSmith
python3 -m http.server 8000 --directory docs   # Windows: python -m http.server 8000 --directory docs
```

**3. Inspect one seed (`4210113`, morning — one seed, not the average):**
```bash
python -c "import pandas as pd; r = pd.read_csv('dataset_release/gridsmith-bench-v1/results/runs.csv'); print(r[(r.seed==4210113) & (r.test_round=='round1_v81') & (r.scenario=='normal_morning') & (r.controller.isin(['bb_opt_v81','ft_best_val']))][['controller','backlog_inclusive_delay_s','avg_wait_s']].to_string(index=False))"
```

**4. Re-export the `18-minute` replay excerpt (requires SUMO):**
```bash
python agents/v5_export_docs_replay.py --demo-ctrl bb_opt_v81 --seed 1160113 --total-s 1080 --hz 10
```

## Licence & Citation
- **Code:** [MIT License](LICENSE) · **Map geometry:** © OpenStreetMap contributors ([ODbL](https://opendatacommons.org/licenses/odbl/)) · **Simulator:** Eclipse SUMO (EPL-2.0) · **3D / Fonts:** Three.js (MIT), Geist (OFL 1.1).
- Cite via [CITATION.cff](CITATION.cff).
