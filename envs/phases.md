# Safe Traffic Signal Phases (`J1`, `J2`, `J3`)

All three junctions (`J1`, `J2`, `J3`) share the exact same 4-way geometry, **left-hand (India) driving rules**, and safe signal phase list.

## Lane Layout at Every Junction

* **East–West main road (3 lanes each way):**
  * **Lane 0 (outermost left):** Left turn + Straight (`P1`)
  * **Lane 1 (middle):** Straight (`P1`)
  * **Lane 2 (innermost right, by center median):** Dedicated Right turn (`P2`)
* **North–South cross road (2 lanes each way):**
  * **Lane 0 (outermost left):** Left turn + Straight (`P3`)
  * **Lane 1 (innermost right, by center median):** Dedicated Right turn (`P4`)

Keeping right turns in dedicated rightmost lanes prevents waiting right-turn vehicles from blocking straight traffic.

## The 4 Approved Safe Phases

Because traffic drives on the **left**, turning **left** hugs the left curb and does not cross opposing traffic, whereas turning **right** crosses the oncoming straight lanes. Therefore, right turns have their own dedicated phases (`P2` and `P4`) and are **never** green at the same time as oncoming straight traffic.

| Phase | Action ID | Movements Allowed | SUMO Signal State (14 links) |
| --- | --- | --- | --- |
| **P1** | `0` | **East–West straight + left**, both directions (`W->E`, `W->N`, `E->W`, `E->S`) | `rrrGGGrrrrGGGr` |
| **P2** | `1` | **East–West right turns only**, both directions (`W->S`, `E->N`) | `rrrrrrGrrrrrrG` |
| **P3** | `2` | **North–South straight + left**, both directions (`S->N`, `S->W`, `N->S`, `N->E`) | `GGrrrrrGGrrrrr` |
| **P4** | `3` | **North–South right turns only**, both directions (`S->E`, `N->W`) | `rrGrrrrrrGrrrr` |

### Link Index Order (0 to 13)

SUMO orders the 14 controlled links clockwise starting from South:

* `0`: South -> West (left)
* `1`: South -> North (straight)
* `2`: South -> East (right)
* `3`: East -> South (left)
* `4, 5`: East -> West (straight, 2 lanes)
* `6`: East -> North (right)
* `7`: North -> East (left)
* `8`: North -> South (straight)
* `9`: North -> West (right)
* `10`: West -> North (left)
* `11, 12`: West -> East (straight, 2 lanes)
* `13`: West -> South (right)

## Hard Timing Rules (from `config/settings.toml`)

These rules are enforced in code on every 1-second simulation tick and cannot be skipped by any RL agent:

* **Yellow:** `4 s` before every phase switch (turning active `G` links to `y`)
* **All-Red clearance:** `2 s` after yellow (`rrrrrrrrrrrrrr`) before the next green starts
* **Minimum green:** `15 s` — an agent cannot switch out of a phase earlier
* **Maximum green:** `30 s` — if an agent stays in one phase for `30 s`, the wrapper automatically forces a transition (`4 s` yellow -> `2 s` all-red -> next phase)
* **Decision step (`delta_time`):** `5 s` between agent decisions
