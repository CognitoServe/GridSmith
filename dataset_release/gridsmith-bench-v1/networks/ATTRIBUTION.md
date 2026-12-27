# Network Attribution

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

## OpenStreetMap Source Data
- **Source:** © OpenStreetMap contributors, licensed under the **Open Database License (ODbL 1.0)** (https://opendatacommons.org/licenses/odbl/).
- **Region:** 6 connected junctions in Chandigarh, India along **Dakshin Marg** (`D1–D3`) and **Udyog Path** (`U1–U3`), crossing Sarovar Path, Sukhna Path, and Chandi Path (Sector 33 area).
- **What was derived:**
  1. `chandigarh_3x2/`: simplified 4-arm left-hand signalised crossings placed at real OSM coordinates with `200 m` outer stub approaches, `3` lanes/direction on Dakshin Marg, `2` lanes/direction on Udyog Path and cross paths, built via Eclipse SUMO `netconvert 1.29.0`.
  2. `chandigarh_rb6/`: 6 left-hand signalised roundabouts placed at the same real OSM junction coordinates using real OSM ring radii (`~33.2–43.5 m`), `3` circulating lanes, entry-only signals, and give-way priority merges (`roundabouts.guess=false`).
- **Simplifications / assumptions:** speed limits (`50 km/h` arterials, `40 km/h` cross paths), missing lane tags filled where OSM omitted them, pedestrian crossings not modelled. No real signal timing logs were extracted from OSM.
