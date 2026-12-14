# Dual-Ring Left-Hand Signal Phases (`J1`, `J2`, `J3`)

All three junctions (`J1`, `J2`, `J3`) use **left-hand (India) driving rules** and share the same 8 individual lane movements, grouped into two independent rings behind a Main vs. Cross road barrier.

## Lane Layout and the 8 Movements at Every Junction

Each approach has dedicated turn separation so right-turning vehicles never block straight cars and every movement maps cleanly to its own incoming lanes:

| Movement | Barrier | Ring | Approach & Allowed Turns | Incoming Lane(s) | SUMO Link Indices |
| --- | --- | --- | --- | --- | --- |
| `EB_SL` | `MAIN` | `1` | Eastbound Left + Straight (`W->N`, `W->E`) | `west_to_j_0`, `west_to_j_1` | `10, 11, 12` |
| `EB_R` | `MAIN` | `2` | Eastbound Right (`W->S`) | `west_to_j_2` | `13` |
| `WB_SL` | `MAIN` | `2` | Westbound Left + Straight (`E->S`, `E->W`) | `east_to_j_0`, `east_to_j_1` | `3, 4, 5` |
| `WB_R` | `MAIN` | `1` | Westbound Right (`E->N`) | `east_to_j_2` | `6` |
| `NB_SL` | `CROSS` | `1` | Northbound Left + Straight (`S->W`, `S->N`) | `S_to_J_0` | `0, 1` |
| `NB_R` | `CROSS` | `2` | Northbound Right (`S->E`) | `S_to_J_1` | `2` |
| `SB_SL` | `CROSS` | `2` | Southbound Left + Straight (`N->E`, `N->S`) | `N_to_J_0` | `7, 8` |
| `SB_R` | `CROSS` | `1` | Southbound Right (`N->W`) | `N_to_J_1` | `9` |

Notice why the two rings never conflict within a road:
* On Main Road, Ring 1 (`EB_SL` or `WB_R`) is always conflict-free with Ring 2 (`WB_SL` or `EB_R`).
* On Cross Road, Ring 1 (`NB_SL` or `SB_R`) is always conflict-free with Ring 2 (`SB_SL` or `NB_R`).

## The 8 Allowed Safe Pairs (and Independent Side Termination)

Crossing Ring 1 x Ring 2 gives all 8 conflict-free pairs (4 Main + 4 Cross):

| Pair ID | Name | Movements Allowed | SUMO Signal State (14 links) |
| --- | --- | --- | --- |
| `0` | `P1_EW_SL` | `EB_SL + WB_SL` (East–West straight + left) | `rrrGGGrrrrGGGr` |
| `1` | `P2_EW_R` | `EB_R + WB_R` (East–West right turns) | `rrrrrrGrrrrrrG` |
| `2` | `P3_EB_ALL` | `EB_SL + EB_R` (All Eastbound) | `rrrrrrrrrrGGGG` |
| `3` | `P4_WB_ALL` | `WB_SL + WB_R` (All Westbound) | `rrrGGGGrrrrrrr` |
| `4` | `P5_NS_SL` | `NB_SL + SB_SL` (North–South straight + left) | `GGrrrrrGGrrrrr` |
| `5` | `P6_NS_R` | `NB_R + SB_R` (North–South right turns) | `rrGrrrrrrGrrrr` |
| `6` | `P7_NB_ALL` | `NB_SL + NB_R` (All Northbound) | `GGGrrrrrrrrrrr` |
| `7` | `P8_SB_ALL` | `SB_SL + SB_R` (All Southbound) | `rrrrrrrGGGrrrr` |

When one side of a pair has no waiting cars (skipped) or finishes early (gaps out), **only that side ends**: it shows `4 s` yellow then `2 s` clearance while the non-conflicting side stays green continuously, and a compatible movement (such as `EB_R` after `WB_SL` clears) can join smoothly without interrupting ongoing green traffic.

### Link Index Order (0 to 13)

SUMO orders the 14 controlled links clockwise starting from South:
* `0`: South -> West (left), `1`: South -> North (straight), `2`: South -> East (right)
* `3`: East -> South (left), `4, 5`: East -> West (straight), `6`: East -> North (right)
* `7`: North -> East (left), `8`: North -> South (straight), `9`: North -> West (right)
* `10`: West -> North (left), `11, 12`: West -> East (straight), `13`: West -> South (right)

## Hard Timing Rules (from `config/settings.toml`)

Enforced on every 1-second simulation tick per movement:
* **Safety minimum green:** `8 s` — no movement can end sooner than `8 s` after turning green.
* **Maximum green:** `60 s` — any movement reaching `60 s` of continuous green is forced into yellow.
* **Yellow:** `4 s` whenever any active green movement turns off.
* **All-red / intergreen clearance:** `2 s` after yellow before any conflicting movement may turn green.
* **Skip empty movements:** Any movement with `0` waiting/calling cars is kept red instead of wasting minimum green.
* **Spillback prevention:** No movement may turn green (or stay green past `min_green = 8 s`) when its downstream road exceeds `80%` space fullness (`spillback_threshold = 0.80` in `config/settings.toml`).
