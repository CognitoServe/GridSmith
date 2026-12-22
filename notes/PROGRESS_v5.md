# Progress Log — FULL RUN v5 (Real Signalised Roundabouts)

> **CLAIM LABEL:** *"Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data."*
> Never write "validated in Chandigarh". Never call the winner "AI" unless it is the learned policy.

---

## PART 1: D2 Real Signalised Roundabout Pilot — **GATE P PASSED**

- **Rules documented:** `envs/roundabout_rules.md` (yellow `4 s`, all-red `2 s`, min green `8 s`, max green `60 s`, skip empty, ring-full gate `> 80%`, signals on ENTRIES ONLY — ring never red, give-way to circulating clockwise traffic, allowed sets `{single}` or `{NW, SE}` / `{NE, SW}`, removed right-vs-oncoming-straight).
- **Network built:** `network/roundabout_pilot/d2_pilot.net.xml` (real OSM radius `r = 33.3 m`, `0` `netconvert` warnings, `4` priority merge nodes `state='M'` ring / `'m'` entry, `4` entry TLS nodes `16 m` upstream).
- **Unit tests (`tests/test_roundabout_rules.py`):** **`10/10 OK`** (`0.53 s`, one dedicated test per rule).
- **Attempt 1 caught 2 real issues:** (1) `ActuatedRoundaboutController` lacked `served_in_visit`, allowing busy `MAIN` entries to starve `CROSS` (`tel=8`, `maxW=802 s`); (2) `tau = 1.0 s` caused a `-0.36 m` Krauss curved-ring merge overlap (`col=2`).
- **Attempt 2 fixed both cleanly** (`served_in_visit` + `car/2W tau=1.1 s`, `auto tau=1.2 s`) — **`GATE P: PASS`** (`8/8` runs, `0` tel, `0` col, `0` viol, `0` collapsed, `0` ring stuck):
  - `low` (`250/250/100/100`): `fixed_time` **`6.32 s`** (`maxW=44 s`, `ring_occ=0.027`) · `actuated` **`11.96 s`** (`maxW=92 s`, `ring_occ=0.028`)
  - `peak` (`850/350/220/220`): `fixed_time` **`9.86 s`** (`maxW=65 s`, `ring_occ=0.077`, `max=0.218`) · `actuated` **`15.95 s`** (`maxW=101 s`, `ring_occ=0.078`, `max=0.249`)
- **Full 6-roundabout network built:** `network/chandigarh_rb6/chandigarh_rb6.net.xml` (`0` `netconvert` warnings; real OSM radii `D1=43.5 m`, `D2–U3=33.2–33.3 m`; guesses flagged in `notes/manual_edits_v5_roundabouts.md`).
