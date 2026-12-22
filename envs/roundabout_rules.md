# Signalised Roundabout Safety Rules (`v5` — Chandigarh-Style Left-Hand Network)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."*

These are the **only authorised changes** from the prior 4-way crossing rules. Every rule is enforced as a **hard environment rule at every 1-second simulation tick** (never placed in the reward, never bypassed by any controller or AI).

---

## 1. Kept Rules (Unchanged)
1. **Yellow time:** `4 s` whenever any active entry turns off.
2. **All-red / intergreen clearance:** `2 s` after yellow before any conflicting entry may turn green (a non-conflicting opposite entry may remain green seamlessly).
3. **Minimum green:** `8 s`. Every entry that turns green stays green at least `8 s`.
4. **Maximum green:** `60 s`. Every entry is forced to turn yellow after `60 s` of continuous green.
5. **Skip empty movements:** Do not give green to an entry with `0` detected waiting/approaching vehicles (unless a safety recall rule triggers).

## 2. Generalised Rule (Replaces Spillback Gate)
6. **Ring-full gate (`ring_full_threshold = 0.80`):** Never release an entry (and cut any green entry once `elapsed >= min_green = 8 s`) if **either**:
   - the **circulating ring segment immediately ahead** of that entry is **`> 80%` occupied**, OR
   - any **downstream exit lane** reached by waiting vehicles on that entry (or the next ring quadrant receiving them) is **`> 80%` occupied**.

## 3. Removed Rule
7. ~~*"Right turn never green with oncoming straight."*~~ — **Removed**, because dedicated right-turn phases do not exist on roundabouts; all movements circulate one-way clockwise around the central island.

## 4. Replacement Roundabout Phase & Priority Rules
8. **Signals on entries only:** Traffic-light nodes sit on the **4 incoming entry stop lines** (`14 m` upstream of the ring merge). **Circulating ring edges have NO traffic light and NEVER receive a red light.**
9. **Give-way to circulating traffic:** Each ring merge node is a SUMO `priority` junction where **circulating traffic always has right-of-way** and entering vehicles always give way to circulating vehicles.
10. **Allowed green entry sets (left-hand clockwise circulation: `NW → NE → SE → SW → NW`):**
    - **One entry alone:** `{NW}`, `{SE}`, `{NE}`, `{SW}`
    - **Two opposite entries together:** `{NW, SE}` (both arterial entries) or `{NE, SW}` (both cross entries)
    - **Forbidden:** Two adjacent entries green simultaneously (`{NW, NE}`, `{NW, SW}`, `{SE, NE}`, `{SE, SW}`) to prevent merge-weaving lockups.
    - Each entry of an opposite pair may gap out independently (`4 s yellow -> 2 s all-red -> RED`) while its opposite partner stays green.

## 5. Safety Recall (Unchanged Default Policy)
11. **Option A vehicle-accounting recall** (`mode = "accounting"`, `accounting_timeout_s = 60 s`, `accounting_zone_m = 100 m`, `0.00%` normal-traffic cost; assumes independent upstream counters).
    - **Max-safety mode** (`optA_m6_180` / roundabout equivalent: `180 s` probe backstop on entries, `min_green = 8 s` intact) is evaluated and reported separately in `FINAL_RESULTS.md`.
    - **Correlated 10% failure limitation** is stated plainly everywhere.

## 5b. Fairness Guard (Added in `v5` Part 2b — Does Not Weaken Any Safety Rule)
12. **Side-road (`CROSS`) coordination fairness guard (`cross_fairness_wait_s = 60.0 s`):** If **any** detected `CROSS` (`NE` or `SW`) vehicle has accumulated waiting time **`> 60.0 s`** (chosen strictly on `v5_val_5`: `bl_delay = 36.405 s`, `mean_max_wait = 217.0 s` vs `36.905 / 233.2 s` at `90 s` and `36.815 / 223.9 s` at `0 / 120 s`), the coordination rule (`_coord_yield_cross`) is **suppressed** — it stops cutting `CROSS` green early and stops blocking `CROSS` from opening until waits fall below the threshold. All hard safety rules (`yellow 4 s`, `all-red 2 s`, `min_green 8 s`, `max_green 60 s`, `skip_empty`, `ring_full 0.80`, entry-only TLS, give-way to circulating) remain strictly unchanged.

## 6. Test Mapping (`tests/test_roundabout_rules.py`)
| Rule | Automated Test |
|---|---|
| Yellow `4 s` & All-red `2 s` | `test_yellow_4s_and_all_red_2s_enforced` |
| Min green `8 s` | `test_min_green_8s_enforced` |
| Max green `60 s` | `test_max_green_60s_enforced` |
| Skip empty entries | `test_skip_empty_entry` |
| Ring-full gate `> 80%` | `test_ring_full_gate_blocks_and_cuts_after_min_green` |
| Signals on entries only (ring never red) | `test_circulating_lanes_have_no_traffic_light` |
| Give-way to circulating traffic | `test_entering_vehicles_give_way_to_circulating` |
| Allowed sets (no adjacent entries green) | `test_no_adjacent_entries_ever_green_together` |
| Clockwise left-hand geometry | `test_clockwise_lefthand_ring_topology` |
| Side-road coordination fairness guard | `test_cross_fairness_guard_stops_coord_yield` |
| Live SUMO pilot safety audit | `test_d2_pilot_live_zero_violations_collisions_teleports` |
