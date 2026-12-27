# Per-Vehicle Trip Data (`trips/`)

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

This folder ships **`24` compressed `csv.gz` trip tables** converted from raw SUMO `tripinfo.xml` outputs (all readable directly with `pandas.read_csv(path)`):
- **4-way crossings (`18` files):** seeds `910113, 912217, 914319` × `morning, evening, offpeak` × `fair_coordinated_ft` & `bb_opt_coord_actuated` (from Stage 4; adaptive carries `v1-capsemantics`).
- **Signalised roundabouts (`6` files):** seed `1160113` (same seed as `replays/replay_left.rbz` and `replay_right.rbz`) × `morning, evening, offpeak` × `current_style_ft` & `v5prefix_bb_opt_coord_actuated` (from `v5_gate_a2`; adaptive carries the documented pre-fix `v5` defect — `v8.1`/`v9` did not retain raw tripinfo XMLs).

We intentionally do **not** bundle the full `5,684` raw tripinfo XML files (`5,841` total `.xml` under `results/`) in the core download. See `dataset_release/gridsmith-bench-raw/` in the GitHub repo (https://github.com/CognitoServe/GridSmith) for the optional raw-archive stub and regeneration instructions using `demand/generate_*.py` + SUMO `1.29.0`.
