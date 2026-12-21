# Manual Edits, Simplifications & Guesses — Chandigarh-Style 3×2 Grid

> **Claim label:** *"Chandigarh-style simulation using real road geometry; traffic NOT validated against real counts."*

Built reproducibly from saved OSM snapshot [osm_sector33_raw.json](osm_sector33_raw.json) by [build_chandigarh_3x2.py](../network/chandigarh_3x2/build_chandigarh_3x2.py).

---

## 1. Key Structural Simplification (State Explicitly)

- **All 6 junctions (including roundabouts) are modeled as signalised 4-arm junctions with realistic stop lines** (`--lefthand=true`, `--no-turnarounds=true`, `3.5 m` lanes, `200 m` outer stubs).
- Real Chandigarh roundabouts (`D1..U3`) have curved circulatory rings, yield markings, and corner free-left slip lanes (`*_link`). Flattening each roundabout into a 4-arm signalised intersection simplifies signal phase control (`P1–P4` / dual-ring) at the cost of omitting circulatory weaving and free-left bypasses.
- **Traffic model:** **Lane-based mode only (NO sublane model)** — real two-wheelers/autos filter between lanes in Chandigarh, which this simulation does NOT represent.

---

## 2. Exact Snapped OSM Coordinates & Real Link Lengths

| ID | Junction (Roads) | Snapped OSM Coords (lat, lon) | OSM Roundabout Name | OSM `traffic_signals` Nodes |
|---|---|---|---|---:|
| **D1** | Dakshin Marg × Sarovar Path | `30.720546, 76.773423` | `"Junciton 35"` *(OSM typo)* | `4` |
| **D2** | Dakshin Marg × Sukhna Path | `30.714753, 76.778468` | *(none)* | `4` |
| **D3** | Dakshin Marg × Chandi Path | `30.709098, 76.783740` | *(none)* | `1` |
| **U1** | Udyog Path × Sarovar Path | `30.727659, 76.784812` | `"Junciton 28"` *(OSM typo)* | `0` |
| **U2** | Udyog Path × Sukhna Path | `30.721973, 76.790084` | *(none)* | `2` |
| **U3** | Udyog Path × Chandi Path | `30.716400, 76.795460` | *(none)* | `0` |

**Measured link lengths (center-to-center OSM / SUMO stop-line-to-stop-line):**
- `D1 <-> D2` (Dakshin Marg): **`804.6 m`** c-c / **`779.7 m`** drivable
- `D2 <-> D3` (Dakshin Marg): **`805.9 m`** c-c / **`780.3 m`** drivable
- `U1 <-> U2` (Udyog Path): **`808.5 m`** c-c / **`783.4 m`** drivable
- `U2 <-> U3` (Udyog Path): **`805.1 m`** c-c / **`779.7 m`** drivable
- `D1 <-> U1` (Sarovar Path): **`1345.7 m`** c-c / **`1318.1 m`** drivable
- `D2 <-> U2` (Sukhna Path): **`1370.2 m`** c-c / **`1342.3 m`** drivable
- `D3 <-> U3` (Chandi Path): **`1383.7 m`** c-c / **`1355.6 m`** drivable
- Outer approach stubs (`10` approaches): **`200.0 m`** c-boundary / **`185.1–188.8 m`** drivable

---

## 3. Every `GUESS` & `ASSUMPTION` (with Reason & Confidence)

| Tag | Item | Value Used | Reason / Evidence | Confidence |
|---|---|---|---|---|
| **GUESS** | **Udyog Path lane count** | **`2` lanes/dir** | Prompt said *"3 per direction unless OSM says otherwise."* All **12/12** OSM ways touching `U1/U2/U3` say **`lanes=2`**! *(However, the roundabout rings at U1/U2/U3 say `lanes=3` — check Street View to confirm whether Udyog widens to 3 lanes near junctions.)* | **Medium** |
| **GUESS** | **Untagged Dakshin Marg carriageways** | **`3` lanes/dir** | All tagged halves at `D1/D2/D3` say `lanes=3`; applied `3` symmetrically to untagged halves. | **High** |
| **GUESS** | **Untagged cross-path carriageways** (`Sarovar`, `Sukhna`, `Chandi`) | **`2` lanes/dir** | All tagged halves at `D3/U1/U2/U3` say `lanes=2`; applied `2` symmetrically to untagged halves (`D1/D2` lacked tags). | **High** |
| **GUESS** | **Signal presence at `U1` and `U3`** | **Signalised** (`4`-arm traffic light) | OSM had `0` `traffic_signals` nodes on `U1` and `U3`, while `D1, D2, D3, U2` are tagged signalised. Modeled all 6 as signalised per project scope. | **Medium** |
| **GUESS** | **Turn-lane pockets (`turn:lanes`)** | **None / default `netconvert` left-hand lane assignment** | OSM has **0** `turn:lanes` tags across all 6 junctions; check Street View for dedicated right-turn bays / free-left slip lanes. | **Low** |
| **GUESS** | **Arterial speed limit** (`Dakshin Marg`, `Udyog Path`) | **`13.89 m/s` (`50 km/h`)** | OSM is missing `maxspeed` on almost every way; one `D3` Dakshin way says `30` (likely outdated/intersection zone). Used typical urban arterial `50 km/h`. | **Medium** |
| **GUESS** | **Cross-path speed limit** (`Sarovar`, `Sukhna`, `Chandi`) | **`11.11 m/s` (`40 km/h`)** | OSM is missing `maxspeed` on almost every way; one `D2` Sukhna way says `30`. Used typical Chandigarh V3 sector road `40 km/h`. | **Medium** |
| **GUESS** | **Free-left slip lanes omitted** | **0 slip lanes** | Flattened 4-arm intersection simplification; real `D1/D2/D3` have slip-lane connectors. | **Medium** |
| **GUESS** | **Lane width** | **`3.5 m`** | Standard Indian urban multi-lane width; OSM has no `width` tags. | **High** |
| **GUESS** | **No turnarounds (`--no-turnarounds=true`)** | **Disabled** | Prevents unrealistic U-turns inside intersection boxes; median U-turn openings not modeled. | **High** |
| **GUESS** | **Vehicle mix physics** (`car 55%`, `two_wheeler 30%`, `auto 5%`, `bus 5%`, `truck 5%`) | See `config/chandigarh_3x2.toml` | Standard representative Indian lengths/accels/minGaps scaled from calibrated car default (`accel=1.08`, `startupDelay=0.50`). Lane-based mode only (no filtering). | **Medium** |
| **ASSUMPTION** | **Morning / evening peak flow direction** | **Morning: heavy NW** on Dakshin & Udyog; **Evening: heavy SE**; **Off-peak: balanced**; cross paths lighter; **`70/15/15` straight/left/right** | Synthetic demand rule set by owner — **NOT validated against real Chandigarh traffic counts.** | **Low (synthetic)** |
| **GUESS** | **Uniform sanity-test flow** | `350 vph` arterial/dir, `200 vph` cross/arm (`15 min`) | Balanced moderate flow to touch all `10` origins, all `6` junctions, all `3` turn types without gridlocking. | **High (test only)** |
| **FIX** | **`two_wheeler` headway `tau`** | **`1.0 s`** *(raised from `0.9 s`)* | Uniform test with `tau = 0.9 s` (< `1.0 s` SUMO step length) triggered `134` rear-end collisions (`tau < step` warning). Raising `tau` to `1.0 s` eliminated **all** collisions & warnings (`0` teleports). | **High (physics)** |

---

## 4. Stage 1 Uniform Mixed-Traffic Test Results (`900 s`, seed `600017`, lane-based)

- **Route file:** `demand/chandigarh_3x2/uniform_test.rou.xml` (`636` vehicles: `car 53.1%`, `two_wheeler 31.3%`, `auto 5.2%`, `bus 5.0%`, `truck 5.3%`; turns: `straight 72.7%`, `left 15.1%`, `right 12.2%`).
- **Config:** `network/chandigarh_3x2/chandigarh_3x2_uniform.sumocfg` (static `safe_4p` plan, `4 s` yellow, `2 s` all-red, `lateral-resolution=0`, `time-to-teleport=300`).
- **Results:**
  - **SUMO warnings / errors:** **`<NONE>`**
  - **Teleports:** **`0`** *(down from `134` collisions before `two_wheeler tau = 1.0` fix)*
  - **Impossible routes / connection errors:** **`0`**
  - **Entry backlog (`Waiting` at `t = 900 s`):** **`0`**
  - **Completed / Still in net / Undeparted:** `478` / `156` / `2`
  - **Stuck / wait `>= 180 s`:** `3` (max completed wait `292.0 s` under unoptimised static `25/10/18/10` test plan)
  - **Avg Wait / Avg Travel / Avg Depart Delay:** `58.92 s` / `227.89 s` / `0.49 s`
- **Screenshots:**
  - Overview (`D1–D3`, `U1–U3`): [chandigarh_3x2_overview.png](chandigarh_3x2_overview.png)
  - Close-up (`D2`: Dakshin Marg 3-lane × Sukhna Path 2-lane, left-hand traffic & mixed vehicles): [chandigarh_3x2_closeup_d2.png](chandigarh_3x2_closeup_d2.png)
