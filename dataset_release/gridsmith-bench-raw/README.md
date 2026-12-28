# GridSmith-Bench Raw (Optional Companion Stub)

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

The full project history contains **`5,686` raw SUMO `tripinfo.xml` files** (`5,843` total `.xml` under `results/`, several gigabytes uncompressed). They are **not** bundled inside the core `gridsmith-bench-v1` dataset.

To regenerate any run's raw XML locally:
1. Clone `https://github.com/CognitoServe/GridSmith` and install Eclipse SUMO `1.29.0`.
2. Use the networks in `gridsmith-bench-v1/networks/`, demand generators in `gridsmith-bench-v1/demand/`, and exact controller JSONs in `gridsmith-bench-v1/controllers/` with the matching `seed` from `results/runs.csv`.
