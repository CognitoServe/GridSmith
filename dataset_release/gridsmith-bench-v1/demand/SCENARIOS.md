# Traffic Demand & Scenarios

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

All scenarios use **lane-based SUMO** (`--lateral-resolution 0`, no sublane filtering). Vehicle-type mix: **cars 55%, two-wheelers 30%, autos 5%, buses 5%, trucks 5%** (exact kinematics in `demand_spec.json`). Turn probabilities: **70% straight, 15% left, 15% right**.

| Network | Scenario | Arterial NW (veh/h/entry) | Arterial SE (veh/h/entry) | Cross Arm (veh/h/entry) | Assumption |
|---|---|---:|---:|---:|---|
| 4-way crossings (`3×2`) | Morning | 825 | 300 | 165 | Heavy NW (`scale = 0.75`, locked pre-AI) |
| 4-way crossings (`3×2`) | Evening | 300 | 825 | 165 | Mirror of morning |
| 4-way crossings (`3×2`) | Off-peak | 225 | 225 | 66 | 40% of peak total |
| Roundabouts (`6`) | Morning | 990 | 360 | 198 | Heavy NW (`scale = 0.90`, locked pre-tuning) |
| Roundabouts (`6`) | Evening | 360 | 990 | 198 | Mirror of morning |
| Roundabouts (`6`) | Off-peak | 270 | 270 | 79 | 40% of peak total |

- **1 h runs:** `300 s` warm-up + `3,600 s` measured (`total_s = 3,900 s`).
- **24 h runs:** `0..86,400 s` continuous simulated day (`warmup_s = 0.0`, `total_s = 86,400.0`).
- **Generators included:** `generate_chandigarh_3x2.py`, `generate_rb6.py`, `generate_v7_demand.py`.
