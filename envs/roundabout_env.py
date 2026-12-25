"""Hard-safety signalised roundabout environment & controllers (v5 — Chandigarh-style left-hand).

Enforces EVERY authorised roundabout rule in envs/roundabout_rules.md at every 1-second tick:
  - Yellow = 4 s, All-red = 2 s, Min green = 8 s, Max green = 60 s, Skip empty entries
  - Ring-full gate (>80% occupancy on circulating ring segment ahead OR downstream exit lane)
  - Signals on ENTRIES ONLY (circulating ring lanes have NO traffic light, NEVER red)
  - Give-way to circulating vehicles (enforced by SUMO priority merge nodes)
  - Allowed green sets per 4-arm roundabout (NW, NE, SE, SW):
      * One entry alone: {NW}, {SE}, {NE}, {SW}
      * Two opposite entries: {NW, SE} or {NE, SW}
      * NEVER two adjacent entries simultaneously
      * Opposite entries may end independently (4s yellow -> 2s all-red -> RED)
  - Option A vehicle-accounting recall default (timeout=60 s, zone=100 m) + optional backstop
"""

from __future__ import annotations

import json
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import traci

from envs.sensor_noise import SensorFeed, SensorNoiseConfig

ROOT = Path(__file__).resolve().parent.parent

ENTRY_ORDER: tuple[str, ...] = ("NW", "SE", "NE", "SW")  # 0=NW, 1=SE, 2=NE, 3=SW
ENTRY_INDEX: dict[str, int] = {a: i for i, a in enumerate(ENTRY_ORDER)}
CLOCKWISE_ARMS: tuple[str, ...] = ("NW", "NE", "SE", "SW")
# Opposite pairs (ONLY pairs allowed green simultaneously!)
PAIR_MAIN = (0, 1)   # NW, SE
PAIR_CROSS = (2, 3)  # NE, SW
ADJACENT_FOES: dict[int, frozenset[int]] = {
    0: frozenset((2, 3)),  # NW conflicts with NE, SW
    1: frozenset((2, 3)),  # SE conflicts with NE, SW
    2: frozenset((0, 1)),  # NE conflicts with NW, SE
    3: frozenset((0, 1)),  # SW conflicts with NW, SE
}


@dataclass(frozen=True)
class RoundaboutSpec:
    j_id: str
    radius_m: float
    ring_lanes: int
    tls_ids: dict[str, str]             # arm -> SUMO tlLogic id
    tls_n_links: dict[str, int]         # arm -> lane link count
    approach_edges: dict[str, str]      # arm -> incoming edge leading INTO entry TLS
    approach_lanes: dict[str, tuple[str, ...]]
    entry_throat_edges: dict[str, str]  # arm -> 16m edge between TLS and ring merge
    ring_edge_ahead: dict[str, str]     # arm -> circulating ring edge immediately ahead of entry
    ring_edge_behind: dict[str, str]    # arm -> circulating ring edge feeding merge from upstream
    exit_edges: dict[str, str]          # arm -> outgoing edge leaving ring at that arm
    edge_lanes: dict[str, tuple[str, ...]]
    edge_total_len: dict[str, float]
    lane_lengths: dict[str, float]
    all_ring_edges: tuple[str, ...]


def parse_roundabout_specs(net_file: Path, meta_file: Path) -> dict[str, RoundaboutSpec]:
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    root = ET.parse(net_file).getroot()

    edge_lanes: dict[str, tuple[str, ...]] = {}
    lane_lengths: dict[str, float] = {}
    edge_total_len: dict[str, float] = {}
    edge_from: dict[str, str] = {}
    edge_to: dict[str, str] = {}
    for e_el in root.findall("edge"):
        eid = e_el.attrib["id"]
        if eid.startswith(":"):
            continue
        edge_from[eid] = e_el.attrib.get("from", "")
        edge_to[eid] = e_el.attrib.get("to", "")
        lids = tuple(ln.attrib["id"] for ln in e_el.findall("lane"))
        edge_lanes[eid] = lids
        tot = 0.0
        for ln in e_el.findall("lane"):
            ll = float(ln.attrib["length"])
            lane_lengths[ln.attrib["id"]] = ll
            tot += ll
        edge_total_len[eid] = tot

    tls_links: dict[str, int] = {}
    for c in root.findall("./connection[@tl]"):
        tl = c.attrib["tl"]
        tls_links[tl] = max(tls_links.get(tl, 0), int(c.attrib["linkIndex"]) + 1)

    specs: dict[str, RoundaboutSpec] = {}
    for j_id, rb in meta["roundabouts"].items():
        tls_ids = dict(rb["tls_nodes"])
        in_edges = dict(rb["in_edges"])
        ring_edges = list(rb["ring_edges"])
        r_nodes = dict(rb["r_nodes"])
        app_edges: dict[str, str] = {}
        app_lanes: dict[str, tuple[str, ...]] = {}
        exit_edges: dict[str, str] = {}
        ahead: dict[str, str] = {}
        behind: dict[str, str] = {}

        for arm in ENTRY_ORDER:
            tn = tls_ids[arm]
            rn = r_nodes[arm]
            # Incoming approach edge ending at entry TLS node
            inc = [eid for eid, to in edge_to.items() if to == tn]
            if not inc:
                raise ValueError(f"No approach edge into {tn}")
            app_edges[arm] = inc[0]
            app_lanes[arm] = edge_lanes[inc[0]]
            # Outgoing non-ring edge starting at ring node rn
            ext = [eid for eid, fr in edge_from.items() if fr == rn and eid not in ring_edges]
            exit_edges[arm] = ext[0] if ext else ""
            # Ring segment immediately ahead of arm (clockwise) and immediately behind arm
            ai = CLOCKWISE_ARMS.index(arm)
            a_next = CLOCKWISE_ARMS[(ai + 1) % 4]
            a_prev = CLOCKWISE_ARMS[(ai - 1) % 4]
            ahead[arm] = f"{j_id}_ring_{arm}_{a_next}"
            behind[arm] = f"{j_id}_ring_{a_prev}_{arm}"

        specs[j_id] = RoundaboutSpec(
            j_id=j_id,
            radius_m=float(rb["radius_m"]),
            ring_lanes=int(rb["ring_lanes"]),
            tls_ids=tls_ids,
            tls_n_links={a: tls_links[tls_ids[a]] for a in ENTRY_ORDER},
            approach_edges=app_edges,
            approach_lanes=app_lanes,
            entry_throat_edges=in_edges,
            ring_edge_ahead=ahead,
            ring_edge_behind=behind,
            exit_edges=exit_edges,
            edge_lanes=edge_lanes,
            edge_total_len=edge_total_len,
            lane_lengths=lane_lengths,
            all_ring_edges=tuple(ring_edges),
        )
    return specs


def _edge_occupancy(sumo, spec: RoundaboutSpec, edge_id: str, vsc: dict[str, float]) -> float:
    if not edge_id:
        return 0.0
    tot_len = spec.edge_total_len.get(edge_id, 0.0)
    if tot_len <= 0.0:
        return 0.0
    occ = 0.0
    for lid in spec.edge_lanes.get(edge_id, ()):
        for vid in sumo.lane.getLastStepVehicleIDs(lid):
            sp = vsc.get(vid)
            if sp is None:
                sp = float(sumo.vehicle.getLength(vid)) + float(sumo.vehicle.getMinGap(vid))
                vsc[vid] = sp
            occ += sp
    return occ / tot_len


class RoundaboutKernel:
    """Hard per-second safety kernel for ONE 4-arm left-hand signalised roundabout."""

    def __init__(
        self,
        spec: RoundaboutSpec,
        yellow_time: int = 4,
        all_red_time: int = 2,
        min_green: int = 8,
        max_green: int = 60,
        ring_full_enabled: bool = True,
        ring_full_threshold: float = 0.80,
        call_zone_m: float = 50.0,
    ) -> None:
        self.spec = spec
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self.ring_full_enabled = bool(ring_full_enabled)
        self.ring_full_threshold = float(ring_full_threshold)
        self.call_zone_m = float(call_zone_m)

        self.states: list[str] = ["RED"] * 4   # NW, SE, NE, SW
        self.elapsed: list[int] = [0] * 4
        self.cooldown_s: list[int] = [0] * 4
        self._tick_cut: list[bool] = [False] * 4
        self.ring_full_skips = 0
        self.ring_full_cuts = 0

    def ring_and_exit_occupancy(self, sumo, entry_idx: int, vsc: dict[str, float]) -> float:
        arm = ENTRY_ORDER[entry_idx]
        # Ring edge immediately ahead + throat (16 m) + downstream exit at next clockwise arm
        ai = CLOCKWISE_ARMS.index(arm)
        next_arm = CLOCKWISE_ARMS[(ai + 1) % 4]
        occ_ring = _edge_occupancy(sumo, self.spec, self.spec.ring_edge_ahead[arm], vsc)
        occ_exit_next = _edge_occupancy(sumo, self.spec, self.spec.exit_edges[next_arm], vsc)
        return max(occ_ring, occ_exit_next)

    def mean_ring_occupancy(self, sumo, vsc: dict[str, float]) -> float:
        return float(np.mean([_edge_occupancy(sumo, self.spec, re, vsc) for re in self.spec.all_ring_edges]))

    def is_ring_full_blocked(self, sumo, entry_idx: int, vsc: dict[str, float]) -> bool:
        if not self.ring_full_enabled:
            return False
        # Check ONLY the circulating segment ahead + downstream exit lane ahead
        arm = ENTRY_ORDER[entry_idx]
        occ_ring = _edge_occupancy(sumo, self.spec, self.spec.ring_edge_ahead[arm], vsc)
        if occ_ring > self.ring_full_threshold:
            return True
        # Also block if the exit lane of the next arm is completely backed up (>80%) AND waiting cars target it
        ai = CLOCKWISE_ARMS.index(arm)
        next_arm = CLOCKWISE_ARMS[(ai + 1) % 4]
        ex_edge = self.spec.exit_edges[next_arm]
        if ex_edge and _edge_occupancy(sumo, self.spec, ex_edge, vsc) > self.ring_full_threshold:
            # Only block if at least one vehicle at this entry is actually heading to ex_edge
            for lid in self.spec.approach_lanes[arm]:
                for vid in sumo.lane.getLastStepVehicleIDs(lid):
                    try:
                        if ex_edge in sumo.vehicle.getRoute(vid):
                            return True
                    except Exception:
                        pass
        return False

    def entry_has_call(self, sumo, entry_idx: int, sensor: SensorFeed, zone_m: Optional[float] = None) -> bool:
        arm = ENTRY_ORDER[entry_idx]
        thresh = self.call_zone_m if zone_m is None else float(zone_m)
        for lid in self.spec.approach_lanes[arm]:
            llen = self.spec.lane_lengths[lid]
            vids = sensor.lane_vehicle_ids(sumo, lid) if sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
            for vid in vids:
                if float(sumo.vehicle.getSpeed(vid)) < 1.0:
                    return True
                if (llen - float(sumo.vehicle.getLanePosition(vid))) <= thresh:
                    return True
        return False

    def render_tls_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for i, arm in enumerate(ENTRY_ORDER):
            st = self.states[i]
            ch = "G" if st == "GREEN" else ("y" if st == "YELLOW" else "r")
            out[self.spec.tls_ids[arm]] = ch * self.spec.tls_n_links[arm]
        return out

    def step_second(self, sumo, requested_entries: frozenset[int], vsc: dict[str, float]) -> dict[str, str]:
        next_st = list(self.states)
        next_el = list(self.elapsed)
        next_cd = [max(0, c - 1) for c in self.cooldown_s]

        # 1. Advance YELLOW / ALL_RED / GREEN
        for i in range(4):
            st, el = self.states[i], self.elapsed[i]
            if st == "YELLOW":
                if el + 1 >= self.yellow_time:
                    next_st[i] = "ALL_RED"; next_el[i] = 0
                else:
                    next_el[i] = el + 1
            elif st == "ALL_RED":
                if el + 1 >= self.all_red_time:
                    next_st[i] = "RED"; next_el[i] = 0; next_cd[i] = 0
                else:
                    next_el[i] = el + 1
            elif st == "GREEN":
                el_new = el + 1
                blocked = (el_new >= self.min_green and self.is_ring_full_blocked(sumo, i, vsc))
                must_cut = (
                    el_new >= self.max_green
                    or (el_new >= self.min_green and i not in requested_entries)
                    or (el_new >= self.min_green and self._tick_cut[i])
                    or blocked
                )
                if must_cut:
                    if blocked:
                        self.ring_full_cuts += 1
                    next_st[i] = "YELLOW"; next_el[i] = 0
                    next_cd[i] = self.yellow_time + self.all_red_time
                else:
                    next_el[i] = el_new

        # 2. Activate requested RED entries if no adjacent foe is non-RED and ring is not full
        for i in sorted(requested_entries):
            if next_st[i] != "RED" or next_cd[i] > 0:
                continue
            if self.is_ring_full_blocked(sumo, i, vsc):
                self.ring_full_skips += 1
                continue
            if all(next_st[f] == "RED" for f in ADJACENT_FOES[i]):
                next_st[i] = "GREEN"; next_el[i] = 0

        self.states = next_st
        self.elapsed = next_el
        self.cooldown_s = next_cd
        self._tick_cut = [False] * 4
        return self.render_tls_map()


class RoundaboutSafetyAuditor:
    """Independent per-tick auditor checking ZERO roundabout rule violations."""

    def __init__(self, specs: dict[str, RoundaboutSpec], yellow_s: int = 4, all_red_s: int = 2,
                 min_g: int = 8, max_g: int = 60) -> None:
        self.specs = specs
        self.yellow_s = int(yellow_s)
        self.all_red_s = int(all_red_s)
        self.min_g = int(min_g)
        self.max_g = int(max_g)
        self.violations: list[str] = []
        self.prev_ch: dict[str, dict[int, str]] = {j: {} for j in specs}
        self.green_run: dict[str, list[int]] = {j: [0] * 4 for j in specs}
        self.yellow_run: dict[str, list[int]] = {j: [0] * 4 for j in specs}
        self.red_after_y: dict[str, list[int]] = {j: [999] * 4 for j in specs}

    def check_tick(self, sim_t: int, tls_states_by_j: dict[str, dict[str, str]]) -> None:
        for j, sp in self.specs.items():
            tm = tls_states_by_j[j]
            cur: list[str] = []
            for i, arm in enumerate(ENTRY_ORDER):
                s = tm[sp.tls_ids[arm]]
                if "G" in s or "g" in s:
                    cur.append("G")
                elif "y" in s:
                    cur.append("y")
                else:
                    cur.append("r")
            # 1. No adjacent entries green/yellow together (only {single} or {NW,SE} or {NE,SW})
            active = [i for i, ch in enumerate(cur) if ch in ("G", "y")]
            for a_i in range(len(active)):
                for b_i in range(a_i + 1, len(active)):
                    if active[b_i] in ADJACENT_FOES[active[a_i]]:
                        self.violations.append(f"t={sim_t} {j}: adjacent entries {ENTRY_ORDER[active[a_i]]}&{ENTRY_ORDER[active[b_i]]} active together")
            # 2. Timing rules per entry
            for i, ch in enumerate(cur):
                p_ch = self.prev_ch[j].get(i, "r")
                if ch == "G":
                    if p_ch == "r" and self.red_after_y[j][i] < self.all_red_s:
                        self.violations.append(f"t={sim_t} {j} {ENTRY_ORDER[i]}: short all-red {self.red_after_y[j][i]}s")
                    if p_ch == "y":
                        self.violations.append(f"t={sim_t} {j} {ENTRY_ORDER[i]}: yellow->green without all-red")
                    self.green_run[j][i] += 1
                    if self.green_run[j][i] > self.max_g:
                        self.violations.append(f"t={sim_t} {j} {ENTRY_ORDER[i]}: green {self.green_run[j][i]}s > {self.max_g}s")
                    self.yellow_run[j][i] = 0
                    self.red_after_y[j][i] = 0
                elif ch == "y":
                    if p_ch == "G" and self.green_run[j][i] < self.min_g:
                        self.violations.append(f"t={sim_t} {j} {ENTRY_ORDER[i]}: short green {self.green_run[j][i]}s < {self.min_g}s")
                    self.yellow_run[j][i] += 1
                    self.green_run[j][i] = 0
                    self.red_after_y[j][i] = 0
                else:
                    if p_ch == "G":
                        self.violations.append(f"t={sim_t} {j} {ENTRY_ORDER[i]}: green->red without yellow")
                    if p_ch == "y" and self.yellow_run[j][i] < self.yellow_s:
                        self.violations.append(f"t={sim_t} {j} {ENTRY_ORDER[i]}: short yellow {self.yellow_run[j][i]}s")
                    self.red_after_y[j][i] += 1
                    self.green_run[j][i] = 0
                    self.yellow_run[j][i] = 0
                self.prev_ch[j][i] = ch


class FixedTimeRoundaboutController:
    """CURRENT-STYLE fixed-time roundabout signal plan: alternating {NW,SE} and {NE,SW}."""

    def __init__(
        self,
        specs: dict[str, RoundaboutSpec],
        greens_by_j: dict[str, tuple[int, int]],  # (g_main, g_cross) per roundabout
        offsets_by_j: Optional[dict[str, int]] = None,
        yellow_time: int = 4,
        all_red_time: int = 2,
        min_green: int = 8,
        max_green: int = 60,
        ring_full_enabled: bool = True,
        ring_full_threshold: float = 0.80,
    ) -> None:
        self.specs = specs
        self.j_ids = list(specs.keys())
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.kernels = {
            j: RoundaboutKernel(specs[j], yellow_time, all_red_time, min_green, max_green,
                                ring_full_enabled, ring_full_threshold)
            for j in self.j_ids
        }
        self.greens = {j: (max(min_green, min(max_green, int(gm))), max(min_green, min(max_green, int(gc))))
                       for j, (gm, gc) in greens_by_j.items()}
        self.offsets = {j: int((offsets_by_j or {}).get(j, 0)) for j in self.j_ids}
        self.t = 0
        self.recall_triggers = 0
        self.backstop_triggers = 0

    def step_all(self, sumo, vsc: dict[str, float]) -> dict[str, dict[str, str]]:
        clr = self.yellow_time + self.all_red_time
        out: dict[str, dict[str, str]] = {}
        for j in self.j_ids:
            gm, gc = self.greens[j]
            cyc = gm + clr + gc + clr
            pos = (self.t - self.offsets[j]) % cyc
            if pos < gm:
                req = frozenset(PAIR_MAIN)
            elif pos < gm + clr:
                req = frozenset()
            elif pos < gm + clr + gc:
                req = frozenset(PAIR_CROSS)
            else:
                req = frozenset()
            out[j] = self.kernels[j].step_second(sumo, req, vsc)
        self.t += 1
        return out


class ActuatedRoundaboutController:
    """1-second entry-actuated roundabout controller with Option A recall + optional backstop."""

    def __init__(
        self,
        specs: dict[str, RoundaboutSpec],
        green_extension_s: float = 2.0,
        max_gap_s: float = 3.0,
        yellow_time: int = 4,
        all_red_time: int = 2,
        min_green: int = 8,
        max_green: int = 60,
        ring_full_enabled: bool = True,
        ring_full_threshold: float = 0.80,
        sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
        sensor_feed_override: Optional[SensorFeed] = None,
        recall_mode: str = "accounting",
        accounting_timeout_s: float = 60.0,
        accounting_zone_m: float = 100.0,
        accounting_upstream_independent: bool = True,
        backstop_interval_s: float = 0.0,
        cross_fairness_wait_s: float = 60.0,
        synchronized_pairs: bool = False,
        hold_clamp_max_s: float = 55.0,
        rest_in_main: bool = False,
        force_serve_cross_in_sync: bool = False,
        # v9 optional improvement modes (ALL default off -> old runs 100% reproducible!)
        queue_adaptive_hold: bool = False,
        qah_wait_thr_veh: int = 2,
        upstream_platoon_hold: bool = False,
        platoon_zone_m: float = 140.0,
        platoon_min_veh: int = 2,
        platoon_max_extra_s: float = 8.0,
    ) -> None:
        self.specs = specs
        self.j_ids = list(specs.keys())
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self.green_extension_s = float(green_extension_s)
        self.max_gap_s = float(max_gap_s)
        self.sensor = sensor_feed_override if sensor_feed_override is not None else SensorFeed(sensor_noise_cfg)
        self.recall_mode = str(recall_mode).lower()
        self.accounting_timeout_s = float(accounting_timeout_s)
        self.accounting_zone_m = float(accounting_zone_m)
        self.accounting_upstream_independent = bool(accounting_upstream_independent)
        self.backstop_interval_s = max(0.0, float(backstop_interval_s))
        self.cross_fairness_wait_s = max(0.0, float(cross_fairness_wait_s))
        self.synchronized_pairs = bool(synchronized_pairs)
        self.hold_clamp_max_s = max(0.0, min(float(max_green), float(hold_clamp_max_s)))
        self.rest_in_main = bool(rest_in_main)
        self.force_serve_cross_in_sync = bool(force_serve_cross_in_sync)
        # v9 optional modes (all default off)
        self.queue_adaptive_hold = bool(queue_adaptive_hold)
        self.qah_wait_thr_veh = max(1, int(qah_wait_thr_veh))
        self.upstream_platoon_hold = bool(upstream_platoon_hold)
        self.platoon_zone_m = float(platoon_zone_m)
        self.platoon_min_veh = max(1, int(platoon_min_veh))
        self.platoon_max_extra_s = max(0.0, float(platoon_max_extra_s))
        self.qah_releases = 0
        self.platoon_holds = 0
        self.fairness_overrides = 0
        self.detector_zone_m = 25.0
        self.stopbar_hold_m = 14.0

        self.kernels = {
            j: RoundaboutKernel(specs[j], yellow_time, all_red_time, min_green, max_green,
                                ring_full_enabled, ring_full_threshold)
            for j in self.j_ids
        }
        # Dynamic tuning hooks (used by BB-opt & shared residual RL policy)
        self.ext_by_j: dict[str, float] = {j: self.green_extension_s for j in self.j_ids}
        self.gap_by_j: dict[str, float] = {j: self.max_gap_s for j in self.j_ids}
        self.entry_max_greens: dict[str, list[int]] = {j: [self.max_green] * 4 for j in self.j_ids}
        self.main_min_hold_by_j: dict[str, float] = {j: 0.0 for j in self.j_ids}
        self.cross_min_hold_by_j: dict[str, float] = {j: 0.0 for j in self.j_ids}
        self.cross_call_threshold_by_j: dict[str, int] = {j: 1 for j in self.j_ids}
        self.min_cycle_by_j: dict[str, float] = {j: 0.0 for j in self.j_ids}
        self.cycle_start_t: dict[str, int] = {j: 0 for j in self.j_ids}
        self.coord_cycle_s: float = 0.0
        self.coord_ref_time: float = 0.0
        self.offsets_by_j: dict[str, float] = {j: 0.0 for j in self.j_ids}
        self.coord_strength: float = 0.0

        self.active_group: dict[str, str] = {j: "IDLE" for j in self.j_ids}  # IDLE, MAIN, CROSS
        self.active_req: dict[str, set[int]] = {j: set() for j in self.j_ids}
        self.served_in_visit: dict[str, set[int]] = {j: set() for j in self.j_ids}
        self.seen_arrivals: dict[str, list[set[str]]] = {j: [set() for _ in range(4)] for j in self.j_ids}
        self.hold_until: dict[str, list[float]] = {j: [float(self.min_green)] * 4 for j in self.j_ids}
        self.last_active: dict[str, list[float]] = {j: [0.0] * 4 for j in self.j_ids}

        # Recall / backstop tracking
        self._tick_i = 0
        self._tick_started = False
        self.time_since_green: dict[str, list[int]] = {j: [0] * 4 for j in self.j_ids}
        self._acct_prev: dict[str, list[set[str]]] = {j: [set() for _ in range(4)] for j in self.j_ids}
        self._acct_bal: dict[str, list[float]] = {j: [0.0] * 4 for j in self.j_ids}
        self._acct_due_since: dict[str, list[Optional[int]]] = {j: [None] * 4 for j in self.j_ids}
        self._active_is_recall: dict[str, list[bool]] = {j: [False] * 4 for j in self.j_ids}
        self._probe_saw_motion: dict[str, list[bool]] = {j: [False] * 4 for j in self.j_ids}
        self.recall_triggers = 0
        self.backstop_triggers = 0

    def apply_tuner_params(
        self,
        entry_caps_by_j: Optional[dict[str, list[int]]] = None,
        ext_by_j: Optional[dict[str, float]] = None,
        gap_by_j: Optional[dict[str, float]] = None,
        offsets_by_j: Optional[dict[str, float]] = None,
        cycle_s: Optional[float] = None,
        coord_strength: Optional[float] = None,
        main_min_hold_by_j: Optional[dict[str, float]] = None,
        cross_min_hold_by_j: Optional[dict[str, float]] = None,
        cross_call_threshold_by_j: Optional[dict[str, int]] = None,
        min_cycle_by_j: Optional[dict[str, float]] = None,
    ) -> None:
        if entry_caps_by_j:
            for j, caps in entry_caps_by_j.items():
                self.entry_max_greens[j] = [max(self.min_green, min(self.max_green, int(c))) for c in caps]
        if ext_by_j:
            for j, e in ext_by_j.items():
                self.ext_by_j[j] = max(0.5, min(5.0, float(e)))
        if gap_by_j:
            for j, g in gap_by_j.items():
                self.gap_by_j[j] = max(1.0, min(8.0, float(g)))
        if cycle_s is not None:
            self.coord_cycle_s = max(0.0, float(cycle_s))
        if offsets_by_j:
            for j, off in offsets_by_j.items():
                self.offsets_by_j[j] = float(off)
        if coord_strength is not None:
            self.coord_strength = max(0.0, min(1.0, float(coord_strength)))
        if main_min_hold_by_j:
            for j, h in main_min_hold_by_j.items():
                self.main_min_hold_by_j[j] = max(0.0, min(self.hold_clamp_max_s, float(h)))
        if cross_min_hold_by_j:
            for j, h in cross_min_hold_by_j.items():
                self.cross_min_hold_by_j[j] = max(0.0, min(self.hold_clamp_max_s, float(h)))
        if cross_call_threshold_by_j:
            for j, ct in cross_call_threshold_by_j.items():
                self.cross_call_threshold_by_j[j] = max(1, min(10, int(round(ct))))
        if min_cycle_by_j:
            for j, mc in min_cycle_by_j.items():
                self.min_cycle_by_j[j] = max(0.0, min(120.0, float(mc)))

    def apply_plain_defaults(self) -> None:
        for j in self.j_ids:
            self.entry_max_greens[j] = [self.max_green] * 4
            self.ext_by_j[j] = self.green_extension_s
            self.gap_by_j[j] = self.max_gap_s
            self.offsets_by_j[j] = 0.0
            self.main_min_hold_by_j[j] = 0.0
            self.cross_min_hold_by_j[j] = 0.0
            self.cross_call_threshold_by_j[j] = 1
            self.min_cycle_by_j[j] = 0.0
        self.coord_strength = 0.0
        self.coord_cycle_s = 0.0

    def _update_recall(self, sumo, j: str) -> None:
        k = self.kernels[j]
        if self._tick_started:
            for i in range(4):
                self.time_since_green[j][i] = 0 if k.states[i] == "GREEN" else self.time_since_green[j][i] + 1
        if self.recall_mode != "accounting":
            return
        for i, arm in enumerate(ENTRY_ORDER):
            cm: set[str] = set()
            for lid in k.spec.approach_lanes[arm]:
                llen = k.spec.lane_lengths[lid]
                vids = (
                    sumo.lane.getLastStepVehicleIDs(lid)
                    if (self.accounting_upstream_independent or not self.sensor.enabled)
                    else self.sensor.lane_vehicle_ids(sumo, lid)
                )
                for vid in vids:
                    if (llen - float(sumo.vehicle.getLanePosition(vid))) <= self.accounting_zone_m:
                        cm.add(vid)
            pm = self._acct_prev[j][i]
            if self._tick_started:
                st = k.states[i]
                raw_in = len(cm - pm)
                raw_out = len(pm - cm) if st in ("GREEN", "YELLOW") else 0
                ent_c = float(self.sensor.scale_count(raw_in, as_int=True)) if raw_in else 0.0
                ext_c = float(self.sensor.scale_count(raw_out, as_int=True)) if raw_out else 0.0
                bal = max(0.0, self._acct_bal[j][i] + ent_c - ext_c)
                self._acct_bal[j][i] = bal
                if st == "GREEN" or bal < 0.5:
                    self._acct_due_since[j][i] = None
                elif self._acct_due_since[j][i] is None:
                    self._acct_due_since[j][i] = self._tick_i
            self._acct_prev[j][i] = cm

    def _l1_due(self, sumo, j: str, i: int, vsc: dict[str, float]) -> bool:
        k = self.kernels[j]
        if self.recall_mode != "accounting" or k.is_ring_full_blocked(sumo, i, vsc):
            return False
        if k.entry_has_call(sumo, i, self.sensor):
            return False
        s = self._acct_due_since[j][i]
        return s is not None and (self._tick_i - s) >= self.accounting_timeout_s

    def _l2_due(self, sumo, j: str, i: int, vsc: dict[str, float]) -> bool:
        if self.backstop_interval_s <= 0.0:
            return False
        k = self.kernels[j]
        if k.is_ring_full_blocked(sumo, i, vsc) or k.entry_has_call(sumo, i, self.sensor):
            return False
        return float(self.time_since_green[j][i]) > self.backstop_interval_s

    def _has_call(self, sumo, j: str, i: int, vsc: dict[str, float]) -> bool:
        k = self.kernels[j]
        if k.is_ring_full_blocked(sumo, i, vsc):
            return False
        return k.entry_has_call(sumo, i, self.sensor) or self._l1_due(sumo, j, i, vsc) or self._l2_due(sumo, j, i, vsc)

    def _should_gap_out(self, sumo, j: str, i: int) -> bool:
        k = self.kernels[j]
        if k.states[i] != "GREEN":
            self.seen_arrivals[j][i].clear()
            self.hold_until[j][i] = float(self.min_green)
            self.last_active[j][i] = 0.0
            return False
        el = float(k.elapsed[i])
        arm = ENTRY_ORDER[i]
        in_zone: set[str] = set()
        halting = 0
        hold = False
        for lid in k.spec.approach_lanes[arm]:
            llen = k.spec.lane_lengths[lid]
            vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
            for vid in vids:
                spd = float(sumo.vehicle.getSpeed(vid))
                dist = llen - float(sumo.vehicle.getLanePosition(vid))
                if spd < 0.1:
                    halting += 1
                if dist <= self.detector_zone_m:
                    in_zone.add(vid)
                if spd < 1.0 or dist <= self.stopbar_hold_m:
                    hold = True
        new_arr = in_zone - self.seen_arrivals[j][i]
        if new_arr:
            self.seen_arrivals[j][i].update(new_arr)
            self.hold_until[j][i] = max(self.hold_until[j][i], el + self.ext_by_j[j])
        if halting > 0 or hold or in_zone:
            self.last_active[j][i] = el
            self._probe_saw_motion[j][i] = True
            if halting > 0:
                self.hold_until[j][i] = max(self.hold_until[j][i], el + 1.2)
        if self._active_is_recall[j][i] and el >= self.min_green and not self._probe_saw_motion[j][i]:
            return True
        return el >= self.min_green and el >= self.hold_until[j][i] and (el - self.last_active[j][i]) >= self.gap_by_j[j]

    def _cross_fairness_active(self, sumo, j: str) -> bool:
        """NEW Rule 12 (Fairness Guard): True if any detected CROSS vehicle waited > threshold."""
        if self.cross_fairness_wait_s <= 0.0:
            return False
        k = self.kernels[j]
        for i in PAIR_CROSS:
            arm = ENTRY_ORDER[i]
            for lid in k.spec.approach_lanes[arm]:
                vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
                for vid in vids:
                    w = float(sumo.vehicle.getAccumulatedWaitingTime(vid))
                    if self.sensor.enabled:
                        w = self.sensor.scale_wait(w)
                    if w > self.cross_fairness_wait_s:
                        return True
        return False

    def _cross_call_count(self, sumo, j: str) -> int:
        k = self.kernels[j]
        cnt = 0
        for i in PAIR_CROSS:
            arm = ENTRY_ORDER[i]
            for lid in k.spec.approach_lanes[arm]:
                llen = k.spec.lane_lengths[lid]
                vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
                for vid in vids:
                    if float(sumo.vehicle.getSpeed(vid)) < 1.0 or (llen - float(sumo.vehicle.getLanePosition(vid))) <= self.detector_zone_m:
                        cnt += 1
        return cnt

    def _cross_switch_allowed(self, sumo, j: str, vsc: dict[str, float]) -> bool:
        if not any(self._has_call(sumo, j, i, vsc) for i in PAIR_CROSS):
            return False
        # Fairness guard (Rule 12) or safety recall ALWAYS overrides call threshold / min cycle
        if self._cross_fairness_active(sumo, j):
            return True
        if any(self._l1_due(sumo, j, i, vsc) or self._l2_due(sumo, j, i, vsc) for i in PAIR_CROSS):
            return True
        if self._cross_call_count(sumo, j) < self.cross_call_threshold_by_j[j]:
            return False
        return True

    def _group_has_stopbar_demand(self, sumo, j: str, group_pair: tuple[int, int]) -> bool:
        """True if any entry in group_pair has a stopped vehicle or car inside detector_zone_m."""
        k = self.kernels[j]
        for i in group_pair:
            arm = ENTRY_ORDER[i]
            for lid in k.spec.approach_lanes[arm]:
                llen = k.spec.lane_lengths[lid]
                vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
                for vid in vids:
                    if float(sumo.vehicle.getSpeed(vid)) < 1.0 or (llen - float(sumo.vehicle.getLanePosition(vid))) <= self.detector_zone_m:
                        return True
        return False

    def _group_waiting_count(self, sumo, j: str, group_pair: tuple[int, int]) -> int:
        k = self.kernels[j]
        cnt = 0
        for i in group_pair:
            arm = ENTRY_ORDER[i]
            for lid in k.spec.approach_lanes[arm]:
                vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
                for vid in vids:
                    if float(sumo.vehicle.getSpeed(vid)) < 1.0:
                        cnt += 1
        return cnt

    def _platoon_approaching_main(self, sumo, j: str, i: int) -> bool:
        """Idea 3: True if >= platoon_min_veh moving cars are in (detector_zone_m, platoon_zone_m]."""
        if not self.upstream_platoon_hold:
            return False
        k = self.kernels[j]
        arm = ENTRY_ORDER[i]
        cnt = 0
        for lid in k.spec.approach_lanes[arm]:
            llen = k.spec.lane_lengths[lid]
            vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
            for vid in vids:
                dist = llen - float(sumo.vehicle.getLanePosition(vid))
                if self.detector_zone_m < dist <= self.platoon_zone_m and float(sumo.vehicle.getSpeed(vid)) >= 1.5:
                    cnt += 1
                    if cnt >= self.platoon_min_veh:
                        return True
        return False

    def _coord_yield_cross(self, sumo, j: str, vsc: dict[str, float]) -> bool:
        if self.coord_strength <= 0.05 or self.coord_cycle_s <= 1.0:
            return False
        cyc = self.coord_cycle_s
        to_wave = (self.offsets_by_j[j] - self.coord_ref_time) % cyc
        if to_wave > (6.0 + self.coord_strength * 5.0):
            return False
        if not any(self._has_call(sumo, j, i, vsc) for i in PAIR_MAIN):
            return False
        if self._cross_fairness_active(sumo, j):
            self.fairness_overrides += 1
            return False
        return True

    def step_all(self, sumo, vsc: dict[str, float]) -> dict[str, dict[str, str]]:
        self.coord_ref_time += 1.0
        out: dict[str, dict[str, str]] = {}
        for j in self.j_ids:
            k = self.kernels[j]
            self._update_recall(sumo, j)
            should_yield = self._coord_yield_cross(sumo, j, vsc)
            cross_fair = self._cross_fairness_active(sumo, j)
            cyc_el = self._tick_i - self.cycle_start_t[j]
            main_hold_target = min(float(self.main_min_hold_by_j[j]), float(self.max_green))
            cross_hold_target = min(float(self.cross_min_hold_by_j[j]), float(self.max_green))

            # Check retirements for currently active entries.
            # NOTE (v8.1 fix): k.elapsed[i] is incremented at the END of step_second(),
            # so on the check tick the elapsed green duration entering this tick is
            # el_eff = k.elapsed[i] + 1. Using el_eff guarantees a cap of N s emits
            # EXACTLY N seconds of green (instead of N + 1 s).
            for i in list(self.active_req[j]):
                if k.states[i] != "GREEN":
                    if k.states[i] in ("YELLOW", "ALL_RED"):
                        self.active_req[j].discard(i)
                    continue
                el_eff = k.elapsed[i] + 1
                gapped = self._should_gap_out(sumo, j, i)
                # Hold MAIN up to main_min_hold_s (or min_cycle_s) when not blocked/fairness-overridden
                hold_main = (
                    self.active_group[j] == "MAIN"
                    and (not self._active_is_recall[j][i])
                    and (not cross_fair)
                    and (
                        el_eff < main_hold_target
                        or (self.min_cycle_by_j[j] > 0.0 and cyc_el < self.min_cycle_by_j[j] and el_eff < min(self.hold_clamp_max_s, float(self.entry_max_greens[j][i])))
                    )
                )
                hold_cross = (
                    self.active_group[j] == "CROSS"
                    and (not self._active_is_recall[j][i])
                    and (el_eff < cross_hold_target)
                )
                # Idea 2 (v9 optional, default off): release blind hold early when active group is clear
                # AND opposing waiting group holds >= qah_wait_thr_veh stopped cars.
                if self.queue_adaptive_hold and el_eff >= self.min_green and not self._active_is_recall[j][i]:
                    if hold_main and (not self._group_has_stopbar_demand(sumo, j, PAIR_MAIN)) and self._group_waiting_count(sumo, j, PAIR_CROSS) >= self.qah_wait_thr_veh:
                        hold_main = False
                        self.qah_releases += 1
                    if hold_cross and (not self._group_has_stopbar_demand(sumo, j, PAIR_CROSS)) and self._group_waiting_count(sumo, j, PAIR_MAIN) >= self.qah_wait_thr_veh:
                        hold_cross = False
                        self.qah_releases += 1
                # Idea 3 (v9 optional, default off): extend gapped MAIN green briefly for approaching upstream platoon
                # (always capped by entry_max_greens / 60 s and overridden by Rule 12 cross fairness).
                if (
                    self.upstream_platoon_hold
                    and self.active_group[j] == "MAIN"
                    and gapped
                    and (not hold_main)
                    and (not cross_fair)
                    and el_eff >= self.min_green
                    and el_eff < min(self.entry_max_greens[j][i], self.max_green)
                    and el_eff < (main_hold_target + self.platoon_max_extra_s)
                    and self._platoon_approaching_main(sumo, j, i)
                ):
                    gapped = False
                    self.platoon_holds += 1
                if self.force_serve_cross_in_sync and self.coord_cycle_s > 0.0:
                    # Exact cycle-position cap when emulating non-zero offsets from tick 0
                    clr = self.yellow_time + self.all_red_time
                    gm_i = int(self.entry_max_greens[j][0])
                    gc_i = int(self.entry_max_greens[j][2])
                    cyc_i = max(1, int(round(self.coord_cycle_s)))
                    pos = int(round(self._tick_i - self.offsets_by_j[j])) % cyc_i
                    if self.active_group[j] == "MAIN":
                        hold_main = pos < gm_i
                        if pos >= gm_i and el_eff >= self.min_green:
                            self.active_req[j].discard(i)
                            partner = (1 - i) if i < 2 else (5 - i)
                            self.active_req[j].discard(partner)
                            continue
                    else:
                        hold_cross = (gm_i + clr <= pos < gm_i + clr + gc_i)
                        if pos >= gm_i + clr + gc_i or pos < gm_i + clr:
                            if el_eff >= self.min_green:
                                self.active_req[j].discard(i)
                                partner = (1 - i) if i < 2 else (5 - i)
                                self.active_req[j].discard(partner)
                                continue
                # Do not throw away free concurrent green while the non-conflicting opposite partner is still running
                partner = (1 - i) if i < 2 else (5 - i)
                partner_active = (not self._active_is_recall[j][i]) and (k.states[partner] == "GREEN" and partner in self.active_req[j])
                partner_el_eff = k.elapsed[partner] + 1
                capped = (el_eff >= self.entry_max_greens[j][i] and el_eff >= self.min_green)
                ring_blk = (el_eff >= self.min_green and k.is_ring_full_blocked(sumo, i, vsc))
                c_cut = (self.active_group[j] == "CROSS" and should_yield and el_eff >= self.min_green)
                if (gapped and not partner_active and not hold_main and not hold_cross) or capped or ring_blk or c_cut:
                    if ring_blk:
                        k._tick_cut[i] = True
                    self.active_req[j].discard(i)
                    # Avoid staggered 4s yellow transition when an entry hits its cap while its partner started later
                    if capped and partner_active and partner_el_eff >= self.min_green:
                        self.active_req[j].discard(partner)
                    if self.synchronized_pairs and (gapped or capped or c_cut) and partner_active and partner_el_eff >= self.min_green:
                        self.active_req[j].discard(partner)

            # Choose or switch group {MAIN=(NW,SE), CROSS=(NE,SW)}
            grp = self.active_group[j]
            just_from_idle = False
            if grp == "IDLE":
                if self.force_serve_cross_in_sync and self.coord_cycle_s > 0.0:
                    clr = self.yellow_time + self.all_red_time
                    gm = int(self.entry_max_greens[j][0])
                    gc = int(self.entry_max_greens[j][2])
                    cyc_i = max(1, int(round(self.coord_cycle_s)))
                    pos = int(round(self._tick_i - self.offsets_by_j[j])) % cyc_i
                    if pos < gm:
                        self.active_group[j] = "MAIN"; grp = "MAIN"; self.served_in_visit[j].clear()
                        self.cycle_start_t[j] = self._tick_i
                        just_from_idle = True
                    elif gm + clr <= pos < gm + clr + gc:
                        self.active_group[j] = "CROSS"; grp = "CROSS"; self.served_in_visit[j].clear()
                        just_from_idle = True
                elif self.rest_in_main and self.coord_cycle_s > 0.0:
                    pos = int(round(self._tick_i - self.offsets_by_j[j])) % max(1, int(round(self.coord_cycle_s)))
                    if pos == 0:
                        self.active_group[j] = "MAIN"; grp = "MAIN"; self.served_in_visit[j].clear()
                        self.cycle_start_t[j] = self._tick_i
                        just_from_idle = True
                if grp == "IDLE" and not self.force_serve_cross_in_sync:
                    mc = any(self._has_call(sumo, j, i, vsc) for i in PAIR_MAIN)
                    cc = any(self._has_call(sumo, j, i, vsc) for i in PAIR_CROSS)
                    if mc:
                        self.active_group[j] = "MAIN"; grp = "MAIN"; self.served_in_visit[j].clear()
                        self.cycle_start_t[j] = self._tick_i
                        just_from_idle = True
                    elif cc:
                        self.active_group[j] = "CROSS"; grp = "CROSS"; self.served_in_visit[j].clear()
                        just_from_idle = True

            if grp in ("MAIN", "CROSS"):
                pair = PAIR_MAIN if grp == "MAIN" else PAIR_CROSS
                other_grp = "CROSS" if grp == "MAIN" else "MAIN"
                other_pair = PAIR_CROSS if grp == "MAIN" else PAIR_MAIN
                pair_clear = all(
                    k.states[i] == "RED" or (k.states[i] == "ALL_RED" and k.elapsed[i] + 1 >= k.all_red_time)
                    for i in pair
                )
                if (not just_from_idle) and (not self.active_req[j]) and pair_clear:
                    if self.force_serve_cross_in_sync and self.coord_cycle_s > 0.0:
                        other_ok = True
                    else:
                        other_ok = (
                            self._cross_switch_allowed(sumo, j, vsc) and not should_yield
                            if other_grp == "CROSS"
                            else any(self._has_call(sumo, j, i, vsc) for i in other_pair)
                        )
                    if other_ok:
                        self.active_group[j] = other_grp
                        grp = other_grp
                        pair = other_pair
                        self.served_in_visit[j].clear()
                        if grp == "MAIN":
                            self.cycle_start_t[j] = self._tick_i
                    elif any(self._has_call(sumo, j, i, vsc) for i in pair):
                        self.served_in_visit[j].clear()
                    else:
                        self.active_group[j] = "IDLE"
                        grp = "IDLE"
                        self.served_in_visit[j].clear()
                if grp in ("MAIN", "CROSS"):
                    if self.synchronized_pairs:
                        # Synchronised-pair mode: release BOTH opposite entries together on the exact same tick
                        # when the group has any active call (or recall) and is not already served in this visit.
                        # Never stagger them when one entry is empty. Hard safety rules remain enforced in kernel.
                        unserved_pair = [i for i in pair if i not in self.served_in_visit[j]]
                        pair_ready = (
                            len(unserved_pair) == len(pair)
                            and all(i not in self.active_req[j] and k.states[i] == "RED" and k.cooldown_s[i] == 0 for i in pair)
                            and all(
                                k.states[f] == "RED" or (k.states[f] == "ALL_RED" and k.elapsed[f] + 1 >= k.all_red_time)
                                for i in pair
                                for f in ADJACENT_FOES[i]
                            )
                        )
                        if pair_ready:
                            any_grp_call = self.force_serve_cross_in_sync or (self.rest_in_main and grp == "MAIN") or any(self._has_call(sumo, j, i, vsc) for i in pair)
                            if any_grp_call:
                                for i in pair:
                                    l1 = self._l1_due(sumo, j, i, vsc)
                                    l2 = (not l1) and self._l2_due(sumo, j, i, vsc)
                                    raw = k.entry_has_call(sumo, i, self.sensor)
                                    is_l1 = (not raw) and l1
                                    is_l2 = (not raw) and l2
                                    self._active_is_recall[j][i] = is_l1 or is_l2
                                    self._probe_saw_motion[j][i] = False
                                    if is_l2:
                                        self.backstop_triggers += 1
                                    elif is_l1:
                                        self.recall_triggers += 1
                                    self.active_req[j].add(i)
                                    self.served_in_visit[j].add(i)
                    else:
                        # Default per-entry mode (backward compatible with v5 runs)
                        for i in pair:
                            l1 = self._l1_due(sumo, j, i, vsc)
                            l2 = (not l1) and self._l2_due(sumo, j, i, vsc)
                            if i in self.served_in_visit[j] and not (l1 or l2):
                                continue
                            if i not in self.active_req[j] and k.states[i] == "RED" and k.cooldown_s[i] == 0:
                                foes_clear = all(
                                    k.states[f] == "RED" or (k.states[f] == "ALL_RED" and k.elapsed[f] + 1 >= k.all_red_time)
                                    for f in ADJACENT_FOES[i]
                                )
                                if self._has_call(sumo, j, i, vsc) and foes_clear:
                                    raw = k.entry_has_call(sumo, i, self.sensor)
                                    is_l1 = (not raw) and l1
                                    is_l2 = (not raw) and l2
                                    self._active_is_recall[j][i] = is_l1 or is_l2
                                    self._probe_saw_motion[j][i] = False
                                    if is_l2:
                                        self.backstop_triggers += 1
                                    elif is_l1:
                                        self.recall_triggers += 1
                                    self.active_req[j].add(i)
                                    self.served_in_visit[j].add(i)

            out[j] = k.step_second(sumo, frozenset(self.active_req[j]), vsc)
        self._tick_started = True
        self._tick_i += 1
        return out


def run_roundabout_episode(
    net_file: Path,
    route_file: Path,
    seed: int,
    controller: Any,
    specs: dict[str, RoundaboutSpec],
    warmup_s: int = 300,
    total_s: int = 3900,
    tripinfo_file: Optional[Path] = None,
    blocked_lane_cfg: Optional[dict[str, Any]] = None,
    step_hook: Optional[Callable[[int, Any, dict[str, dict[str, str]]], None]] = None,
) -> dict[str, Any]:
    """Run one complete signalised roundabout episode with full auditing & metrics."""
    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if tripinfo_file is None else None
    ti_path = Path(tripinfo_file) if tripinfo_file is not None else (Path(tmp_ctx.name) / "ti.xml")
    ti_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "sumo",
        "-n", str(net_file),
        "-r", str(route_file),
        "--seed", str(int(seed)),
        "--step-length", "1.0",
        "--lateral-resolution", "0",
        "--time-to-teleport", "300",
        "--no-warnings", "true",
        "--no-step-log", "true",
        "--tripinfo-output", str(ti_path),
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
    ]
    auditor = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    teleports = collisions = pending_start = pending_end = switches = 0
    ring_occ_sum = 0.0
    ring_occ_max = 0.0
    ring_stuck_ticks = 0
    halted_sum = 0.0
    meas_ticks = 0
    prev_g: dict[tuple[str, int], bool] = {}
    bn_active = False

    traci.start(cmd)
    try:
        for t in range(int(total_s)):
            if blocked_lane_cfg is not None:
                bs, be, bl = int(blocked_lane_cfg["start_s"]), int(blocked_lane_cfg["end_s"]), str(blocked_lane_cfg["lane_id"])
                if t == bs and not bn_active:
                    traci.lane.setDisallowed(bl, ["all"]); bn_active = True
                elif t == be and bn_active:
                    traci.lane.setDisallowed(bl, []); bn_active = False

            tm_by_j = controller.step_all(traci, vsc)
            for j, tm in tm_by_j.items():
                for tl_id, st in tm.items():
                    traci.trafficlight.setRedYellowGreenState(tl_id, st)
            auditor.check_tick(t, tm_by_j)
            if step_hook is not None:
                step_hook(t, traci, tm_by_j)

            traci.simulationStep()
            teleports += int(traci.simulation.getStartingTeleportNumber())
            collisions += int(traci.simulation.getCollidingVehiclesNumber())

            if t == warmup_s:
                pending_start = int(len(traci.simulation.getPendingVehicles()))
            if t >= warmup_s:
                meas_ticks += 1
                if t % 5 == 0:
                    occs = [controller.kernels[j].mean_ring_occupancy(traci, vsc) for j in specs]
                    mx = max(occs) if occs else 0.0
                    ring_occ_sum += float(np.mean(occs)) if occs else 0.0
                    ring_occ_max = max(ring_occ_max, mx)
                    if mx > 0.85:
                        ring_stuck_ticks += 1
                for j, sp in specs.items():
                    for i, arm in enumerate(ENTRY_ORDER):
                        for lid in sp.approach_lanes[arm]:
                            halted_sum += int(traci.lane.getLastStepHaltingNumber(lid))
                        hg = ("G" in tm_by_j[j][sp.tls_ids[arm]])
                        if (j, i) in prev_g and not prev_g[(j, i)] and hg:
                            switches += 1
                        prev_g[(j, i)] = hg
            if t == total_s - 1:
                pending_end = int(len(traci.simulation.getPendingVehicles()))
    finally:
        traci.close()

    # Compute raw XML metrics + backlog-inclusive delay
    waits, durs, dds = [], [], []
    max_w = 0.0
    unfin = undep = total_dem = 0
    for trip in ET.parse(ti_path).getroot().findall("tripinfo"):
        dep = float(trip.attrib["depart"])
        arr = float(trip.attrib["arrival"])
        wt = float(trip.attrib["waitingTime"])
        dur = float(trip.attrib["duration"])
        dd = float(trip.attrib["departDelay"])
        if dep < 0.0:
            undep += 1
        elif arr < 0.0:
            unfin += 1
            max_w = max(max_w, wt)
        elif warmup_s <= arr <= total_s:
            waits.append(wt); durs.append(dur); dds.append(dd)
            max_w = max(max_w, wt)
        if warmup_s <= max(0.0, dep) <= total_s:
            total_dem += 1

    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_h = len(waits) / meas_h
    dem_h = total_dem / meas_h
    tput_pct = 100.0 * tput_h / dem_h if dem_h > 0 else 100.0
    collapsed = bool(tput_pct < 95.0 or (pending_end - pending_start) > 25)
    disq = bool(teleports > 0 or collisions > 0 or len(auditor.violations) > 0 or collapsed)

    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    occ_n = max(1, meas_ticks // 5)
    return {
        "seed": int(seed),
        "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(max_w), 4),
        "avg_depart_delay_s": round(float(np.mean(dds)) if dds else 0.0, 4),
        "avg_queue_total": round(halted_sum / max(1, meas_ticks), 2),
        "throughput_per_hour": round(tput_h, 2),
        "demand_per_hour": round(dem_h, 2),
        "throughput_pct_of_demand": round(tput_pct, 2),
        "pending_start": int(pending_start),
        "pending_end": int(pending_end),
        "unfinished_count": int(unfin),
        "undeparted_count": int(undep),
        "switches_per_hour": round(switches / meas_h, 1),
        "ring_occ_mean": round(ring_occ_sum / occ_n, 4),
        "ring_occ_max": round(ring_occ_max, 4),
        "ring_stuck_samples": int(ring_stuck_ticks),
        "safety_violations": int(len(auditor.violations)),
        "teleports": int(teleports),
        "collisions": int(collisions),
        "collapsed": collapsed,
        "disqualified": disq,
        "recall_triggers": int(getattr(controller, "recall_triggers", 0)),
        "backstop_triggers": int(getattr(controller, "backstop_triggers", 0)),
        "violations_sample": "; ".join(auditor.violations[:3]),
    }
