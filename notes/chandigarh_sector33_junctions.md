# Goal 2, Step 1 — Proposed 6 Connected Junctions (Sector 33, Chandigarh)

*Data source: Live OpenStreetMap Overpass API + Nominatim query around Sector 33 (`30.7141312, 76.7701435`), radius `2.6 km` (saved in [osm_sector33_raw.json](osm_sector33_raw.json) and [osm_sector33_junctions_detail.json](osm_sector33_junctions_detail.json)). **No SUMO network has been built yet.** Awaiting owner approval.*

![Sector 33 Proposed 6 Connected Junctions](chandigarh_sector33_6j_map.png)

---

## 1. Survey Summary (within ~2.5 km of Sector 33)

- **Raw OSM elements fetched:** `3,492` nodes, `761` ways, **`28` `highway=traffic_signals` nodes** (grouped into `10` signal clusters), **`132` roundabout ways** (grouped into **`22` distinct roundabouts**).
- **Roundabouts with `traffic_signals` nodes within `95 m`:**
  - `RB#11` — Sector 20/21/33/34 (`Dakshin Marg × Sarovar Path`, `4` signal nodes)
  - `RB#10` — Sector 20/30/32/33 (`Dakshin Marg × Sukhna Path`, `4` signal nodes)
  - `RB#07` — Sector 30/31/32 (`Dakshin Marg × Chandi Path`, `1` signal node)
  - `RB#18` — Sector 19/20/27/30 (`Sukhna Path × Udyog Path`, `2` signal nodes)
  - `RB#13` — Sector 22/23/35/36 (`Dakshin Marg × Jan Marg`, `1` signal node)
  - `RB#08` — `Tribune Chowk` (`Dakshin Marg × Parv Marg × Purv Marg`, `4` signal nodes)
- **Non-roundabout signalised intersections (`highway=traffic_signals`):**
  - `SIG#03` — Sector 21/22/34/35 (`Dakshin Marg × Himalaya Marg`, `4` signal nodes)
  - `SIG#05` — Sector 29/30 (`Chandi Path`, `4` signal nodes)
  - `SIG#09` — Sector 22 internal (`4` signal nodes)

---

## 2. Proposed 6 Connected Junctions (Tight Sector 33 Cluster)

Every adjacent link is **`435 m – 807 m`** (all well under `1 km`), covering all three owner-known signals (**`32/33`**, **`33/34`**, **`33/45` Shanti Path**) plus the three nearest arterial intersections forming a closed loop around Sector 33:

| ID | Name (Sectors & Roads) | Coordinates (lat, lon) | Type | Arms | Slip-Link Ways (<105 m) | OSM `lanes` per Arm (Forward Carriageway) | OSM `traffic_signals` Tag |
|---|---|---|---|---:|---:|---|---|
| **J1** | **20/21/33/34** (`Dakshin Marg × Sarovar Path`, OSM typo: `"Junciton 35"`) | `30.72055, 76.77339` | Roundabout (`lanes=3`) | 4 | 4 | NW Dakshin: `3` / `<missing>`; SE Dakshin: `3` / `<missing>`; NE & SW Sarovar: `<missing>` | **PRESENT** (`4` nodes) |
| **J2** | **20/30/32/33** (`Dakshin Marg × Sukhna Path`) | `30.71475, 76.77847` | Roundabout (`lanes=2`) | 4 | 4 | NW Dakshin: `3` / `3`; SE Dakshin: `3` / `3`; NE & SW Sukhna: `<missing>` | **PRESENT** (`4` nodes) |
| **J3** | **32/33** (`Sukhna Path` × inner S32/S33 road) *(known signal)* | `30.71126, 76.77287` | Roundabout (`<missing lanes>`) | 4 | 0 | SW Sukhna: `2` / `<missing>`; NE Sukhna: `<missing>`; NW & SE inner `tertiary`: `<missing>` | **MISSING** (`0` nodes) |
| **J4** | **33/34** (`Sarovar Path` × inner S33/S34 / Sector 34 Market Rd) *(known signal)* | `30.71700, 76.76787` | Normal junction | 4 | 1 | NE & SW Sarovar: `<missing>`; NW & SE inner `tertiary`: `<missing>` | **MISSING** (`0` nodes) |
| **J5** | **33/34/44/45** (`Shanti Path × Sarovar Path`) | `30.71349, 76.76213` | Roundabout (`lane_markings=no`, `<missing lanes>`) | 4 | 0 | NW Shanti: `2` / `2`; SE unnamed: `2` / `<missing>`; SW Sarovar: `2` / `2`; NE Sarovar: `<missing>` | **MISSING** (`0` nodes) |
| **J6** | **33/45** (`Shanti Path` × inner S33/S45 road) *(known signal)* | `30.71041, 76.76493` | Normal junction | 4 | 0 | NW unnamed (`secondary`): `2` / `<missing>`; SE unnamed (`secondary`): `2` (only 1 way within 35 m); NE `tertiary` & SW `residential`: `<missing>` | **MISSING** (`0` nodes) |

### Straight-Line Distances Between Connected Junctions

| Link | Road | Distance |
|---|---|---:|
| `J1 <-> J2` | Dakshin Marg | **807 m** |
| `J2 <-> J3` | Sukhna Path | **661 m** |
| `J1 <-> J4` | Sarovar Path | **659 m** |
| `J4 <-> J5` | Sarovar Path | **673 m** |
| `J5 <-> J6` | Shanti Path | **435 m** |
| `J3 <-> J4` | Sector 33 inner dividing road | **797 m** |
| `J6 <-> J3` | Sector 33 inner dividing road | **765 m** |

### Two Nearby Alternatives (Shown in Grey Diamonds on Map)

- **Alt A — 32/33/45/46** (`Shanti Path × Sukhna Path`, `30.70773, 76.76723`): Roundabout, 4 arms, **OSM signal: MISSING**, `0` slip links; `370 m` SE of `J6`, `666 m` SW of `J3`. *(Good swap if you want the full outer Sector 33 rectangle instead of mid-block `J6`.)*
- **Alt B — 21/22/34/35** (`Dakshin Marg × Himalaya Marg`, `30.72635, 76.76839`): Normal 4-way signalised junction (not a roundabout), **`4` signal nodes PRESENT**, `4` slip links; `802 m` NW of `J1`. *(Good swap if you want a 3rd already-tagged arterial signal on Dakshin Marg.)*

---

## 3. Street View / Manual Checklist (What OSM Is Missing or Likely Wrong)

Check these items by hand before we build the SUMO network in Goal 2 Step 2:

1. **Missing `traffic_signals` tags (4 of 6 junctions):**
   - `J3 (32/33)`, `J4 (33/34)`, `J5 (33/34/44/45)`, and `J6 (33/45)` all have **`0` `highway=traffic_signals` nodes** in OSM — confirm on Street View which are full traffic lights vs blinkers/unsignalised roundabouts. *(Also verify `Alt A: 32/33/45/46` if swapped in.)*
2. **Zero `turn:lanes` tags anywhere:**
   - **0 out of 6** junctions have `turn:lanes` or `turn:lanes:forward` mapped. Check right-turn pocket bays, dedicated left-turn lanes, and lane-drop arrows on every approach of `J1..J6`.
3. **Missing or inconsistent `lanes` tags:**
   - Missing on all approaches of `J4 (33/34)`, all inner `tertiary` / `residential` arms of `J3` and `J6`, both `Sarovar Path` arms at `J1`, both `Sukhna Path` arms at `J2`, and one carriageway each of `Dakshin Marg` at `J1`, `Sukhna Path` at `J3`, `Shanti Path` SE at `J5`, and `Shanti Path` NW at `J6`.
   - Roundabout ring lane counts: `J1` is tagged `lanes=3`, `J2` is tagged `lanes=2`, while `J3` and `J5` have **no `lanes` tag** (and `J5` says `lane_markings=no`). Verify actual circulatory widths on satellite/Street View.
4. **One-way & road-class anomalies at `J6 (33/45)`:**
   - Arm NE (`way 129460559`, `tertiary`) and Arm SW (`way 129436622`, downgraded to **`residential`**) are both **missing `oneway` tags** — verify whether they are two-way single-carriageway roads or divided one-ways.
   - Only **1** `secondary` carriageway (`way 1061786934`) connected within `35 m` on the SE side of `J6` (the return carriageway split appears offset). Check median openings/U-turn slots visually before `netconvert`.
5. **Missing / wrong road names & speed limits:**
   - `"Shanti Path"` name tag disappears on the `secondary` segments SE of `J5` through `J6` to `Alt A`.
   - `"Junciton 35"` on `J1` is misspelled in OSM (likely meant Junction 35 / Sector 20-21-33-34 chowk).
   - Almost every way lacks `maxspeed`. The **only** tagged speed inside the core is **`maxspeed=30` on one carriageway of `Sukhna Path` (`way 129453710`)** — verify real posted speed limits (`50 km/h` V3 vs `30–40 km/h` inner road).
6. **Free-left slip lanes (`*_link`):**
   - OSM maps `4` slip-link ways around `J1` and `4` around `J2`, `1` at `J4`, and **`0` at `J3`, `J5`, `J6`**. Confirm on satellite imagery whether `J3`/`J5`/`J6` have physical left-turn slip lanes that OSM omitted (and whether slip lanes are free-flow or signalised).
7. **Median U-turns & pedestrian crossings:**
   - OSM does not capture Chandigarh signalised pedestrian crossings or informal median gaps cleanly along inner dividing roads (`S32/S33`, `S33/S34`, `S33/S45`). Note any you want modeled later in Goal 4.
