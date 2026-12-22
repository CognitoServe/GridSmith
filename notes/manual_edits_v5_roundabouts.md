# Manual Edits & Geometric Assumptions — `v5` Signalised Roundabouts (`chandigarh_rb6`)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."*

| Junction | Real OSM Radius (D) | OSM Ring `lanes` | Sim Ring `lanes` | Approach `lanes` (Arterial / Cross) | Status / Reason |
|---|---:|---:|---:|---|---|
| **D1** (Dakshin × Sarovar) | `43.5 m` (`86.9 m`) | `3` | `3` | `3 / 2` | Exact OSM ring radius & lane count (`"Junciton 35"` typo in OSM). |
| **D2** (Dakshin × Sukhna) | `33.3 m` (`66.6 m`) | `2` | `3` | `3 / 2` | **GUESS (medium confidence):** widened circulating ring from `2` to `3` lanes to match the 3-lane Dakshin Marg approach cleanly without forced lane-drops on entry. |
| **D3** (Dakshin × Chandi) | `33.3 m` (`66.6 m`) | `<missing>` | `3` | `3 / 2` | **GUESS (medium confidence):** OSM missing `lanes`; set to `3` to match `D1`, `U1–U3`, and 3-lane Dakshin Marg. |
| **U1** (Udyog × Sarovar) | `33.3 m` (`66.7 m`) | `3` | `3` | `2 / 2` | Exact OSM ring radius & lane count (`"Junciton 28"` typo in OSM). |
| **U2** (Udyog × Sukhna) | `33.2 m` (`66.5 m`) | `3` | `3` | `2 / 2` | Exact OSM ring radius & lane count. |
| **U3** (Udyog × Chandi) | `33.3 m` (`66.6 m`) | `3` | `3` | `2 / 2` | Exact OSM ring radius & lane count. |

## Additional Simplifications / Assumptions
- **Stop-line setback:** Entry traffic-light stop lines sit `16 m` upstream of the ring merge node (`priority` give-way merge). Circulating ring lanes have **no** traffic light and never show red.
- **Circulating speed:** `7.50 m/s` (`27 km/h`, IRC-65 urban roundabout design speed — lowered from `9.72 m/s` after `morning` `D3_ring_SW_NW_2` showed a `-0.70 m` discrete-`1 s`-step braking overlap at `35 km/h`; cleared `10/10` peak val runs to `0` collisions, `0` teleports). Arterial approach `13.89 m/s` (`50 km/h` GUESS), cross paths `11.11 m/s` (`40 km/h` GUESS).
- **Slip lanes:** Free-left slip lanes (`*_link`) are omitted so all vehicles pass through the entry signal stop lines cleanly for fair controller comparison.
- **Vehicle mix & dynamics:** `car 55%`, `two_wheeler 30%`, `auto 5%`, `bus 5%`, `truck 5%`; lane-based mode (no sublane filtering). `car`/`two_wheeler`/`auto` `tau = 1.2 s` (raised from `1.0 → 1.1 → 1.2 s` strictly above the `1.0 s` step size for smooth curved-ring car-following).
- **Pedestrians:** NOT modelled (zebra crossings painted visually in the 3D demo only).
- **Current-style fixed-time signal plan:** **ASSUMPTION** — alternating `{NW, SE}` / `{NE, SW}` entry pairs with Webster-style splits tuned per time-of-day on validation seeds (`cycle 90–120 s` in peak). NOT obtained from Chandigarh Traffic Police.
