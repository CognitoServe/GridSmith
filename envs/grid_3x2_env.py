"""Left-hand dual-ring SUMO environment & controllers for the 6-junction Chandigarh 3x2 grid.

Leaves canonical synthetic_3j envs/safe_env.py untouched so all 71 existing tests stay intact.
Enforces ALL 8 hard safety rules at every 1-second tick on D1, D2, D3, U1, U2, U3:
  1. 8 dual-ring safe pairs (Dakshin/Udyog arterial vs Sarovar/Sukhna/Chandi cross;
     right turn NEVER green with oncoming straight; each ring ends independently)
  2. Yellow = 4 s
  3. All-red / intergreen clearance = 2 s
  4. Minimum green = 8 s
  5. Maximum green = 60 s
  6. Skip empty movements (unless safety recall due)
  7. Spillback gate (downstream fullness > 80% blocks new green or cuts after min_green)
  8. Option A vehicle-accounting recall (mode="accounting", timeout=60 s, zone=100 m)

Tracks collisions (getCollidingVehiclesNumber) alongside teleports: ANY collision,
teleport, safety violation, or collapse disqualifies a run.
"""

from __future__ import annotations

import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import traci

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

from envs.sensor_noise import SensorFeed, SensorNoiseConfig

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CFG_PATH = ROOT / "config" / "chandigarh_3x2.toml"

# Canonical 8 movement slots (same ordering & ring/barrier mapping as synthetic_3j!)
# NW/SE = Main arterial (Dakshin Marg / Udyog Path); NE/SW = Cross paths (Sarovar/Sukhna/Chandi)
MOVEMENT_NAMES: tuple[str, ...] = (
    "NW_SL", "SE_SL", "NW_R", "SE_R",
    "NE_SL", "SW_SL", "NE_R", "SW_R",
)
MOVEMENT_INDEX: dict[str, int] = {m: i for i, m in enumerate(MOVEMENT_NAMES)}
MOVEMENT_BARRIERS: tuple[str, ...] = (
    "MAIN", "MAIN", "MAIN", "MAIN",
    "CROSS", "CROSS", "CROSS", "CROSS",
)
BARRIER_MOVEMENTS: dict[str, tuple[int, ...]] = {
    "MAIN": (0, 1, 2, 3),
    "CROSS": (4, 5, 6, 7),
}
RING_MOVEMENTS: dict[tuple[str, int], tuple[int, ...]] = {
    ("MAIN", 1): (0, 3),   # NW_SL, SE_R
    ("MAIN", 2): (1, 2),   # SE_SL, NW_R
    ("CROSS", 1): (4, 7),  # NE_SL, SW_R
    ("CROSS", 2): (5, 6),  # SW_SL, NE_R
}
PAIR_MOVEMENTS: tuple[tuple[str, str], ...] = (
    ("NW_SL", "SE_SL"),
    ("NW_R", "SE_R"),
    ("NW_SL", "NW_R"),
    ("SE_SL", "SE_R"),
    ("NE_SL", "SW_SL"),
    ("NE_R", "SW_R"),
    ("NE_SL", "NE_R"),
    ("SW_SL", "SW_R"),
)
BAR_RING_KEYS: tuple[tuple[str, int], ...] = (
    ("MAIN", 1), ("MAIN", 2), ("CROSS", 1), ("CROSS", 2),
)

# Explicit 4-neighbour grid adjacency: slots are (NW, SE, SW, NE)
# Missing neighbours are None (zero-padded in observations).
GRID_NEIGHBOURS: dict[str, dict[str, Optional[str]]] = {
    "D1": {"NW": None, "SE": "D2", "SW": None, "NE": "U1"},
    "D2": {"NW": "D1", "SE": "D3", "SW": None, "NE": "U2"},
    "D3": {"NW": "D2", "SE": None, "SW": None, "NE": "U3"},
    "U1": {"NW": None, "SE": "U2", "SW": "D1", "NE": None},
    "U2": {"NW": "U1", "SE": "U3", "SW": "D2", "NE": None},
    "U3": {"NW": "U2", "SE": None, "SW": "D3", "NE": None},
}

# Direction each incoming edge heads INTO its junction (derived from real OSM topology)
# Heading NW: from SE neighbour (e.g., D2->D1, D3->D2, D_SE->D3)
# Heading SE: from NW neighbour (e.g., D_NW->D1, D1->D2, D2->D3)
# Heading NE: from SW neighbour (e.g., S1_SW->D1, D1->U1)
# Heading SW: from NE neighbour (e.g., U1->D1, S1_NE->U1)
IN_APPROACH_DIR: dict[str, dict[str, str]] = {
    "D1": {"D2_to_D1": "NW", "D_NW_to_D1": "SE", "S1_SW_to_D1": "NE", "U1_to_D1": "SW"},
    "D2": {"D3_to_D2": "NW", "D1_to_D2": "SE", "S2_SW_to_D2": "NE", "U2_to_D2": "SW"},
    "D3": {"D_SE_to_D3": "NW", "D2_to_D3": "SE", "S3_SW_to_D3": "NE", "U3_to_D3": "SW"},
    "U1": {"U2_to_U1": "NW", "U_NW_to_U1": "SE", "D1_to_U1": "NE", "S1_NE_to_U1": "SW"},
    "U2": {"U3_to_U2": "NW", "U1_to_U2": "SE", "D2_to_U2": "NE", "S2_NE_to_U2": "SW"},
    "U3": {"U_SE_to_U3": "NW", "U2_to_U3": "SE", "D3_to_U3": "NE", "S3_NE_to_U3": "SW"},
}


def load_grid_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    p = Path(config_path) if config_path is not None else DEFAULT_CFG_PATH
    with open(p, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)
class JunctionNetSpec:
    j_id: str
    n_links: int
    foes_bits: dict[int, str]
    mov_links: tuple[tuple[int, ...], ...]
    mov_in_lanes: tuple[tuple[str, ...], ...]
    mov_in_edges: tuple[tuple[str, ...], ...]
    mov_out_edges: tuple[tuple[str, ...], ...]
    mov_out_lanes: tuple[tuple[str, ...], ...]
    lane_lengths: dict[str, float]
    edge_lanes: dict[str, tuple[str, ...]]
    edge_total_len: dict[str, float]
    mov_foes: tuple[frozenset[int], ...]
    conn_dirs: dict[int, str]
    conn_from: dict[int, str]
    conn_to: dict[int, str]


def parse_grid_network_specs(net_file: Path, junction_ids: list[str]) -> dict[str, JunctionNetSpec]:
    """Parse exact SUMO linkIndices, foes, lanes, lengths, and downstream edges for all 6 junctions."""
    root = ET.parse(net_file).getroot()
    edge_lanes: dict[str, tuple[str, ...]] = {}
    lane_lengths: dict[str, float] = {}
    edge_total_len: dict[str, float] = {}
    for e_el in root.findall("edge"):
        eid = e_el.attrib["id"]
        if eid.startswith(":"):
            continue
        lanes = e_el.findall("lane")
        lids = tuple(ln.attrib["id"] for ln in lanes)
        edge_lanes[eid] = lids
        tot = 0.0
        for ln in lanes:
            ll = float(ln.attrib["length"])
            lane_lengths[ln.attrib["id"]] = ll
            tot += ll
        edge_total_len[eid] = tot

    specs: dict[str, JunctionNetSpec] = {}
    for j_id in junction_ids:
        conns = sorted(root.findall(f'./connection[@tl="{j_id}"]'), key=lambda c: int(c.attrib["linkIndex"]))
        n_links = len(conns)
        j_el = root.find(f'./junction[@id="{j_id}"]')
        if j_el is None:
            raise ValueError(f"Junction {j_id} not found in {net_file}")
        foes_bits = {int(r.attrib["index"]): r.attrib["foes"] for r in j_el.findall("request")}

        mov_links_l: list[list[int]] = [[] for _ in range(8)]
        mov_in_lanes_l: list[list[str]] = [[] for _ in range(8)]
        mov_in_edges_l: list[list[str]] = [[] for _ in range(8)]
        mov_out_edges_l: list[list[str]] = [[] for _ in range(8)]
        mov_out_lanes_l: list[list[str]] = [[] for _ in range(8)]
        conn_dirs: dict[int, str] = {}
        conn_from: dict[int, str] = {}
        conn_to: dict[int, str] = {}

        dir_map = IN_APPROACH_DIR[j_id]
        for c in conns:
            idx = int(c.attrib["linkIndex"])
            fe = c.attrib["from"]
            fl = f"{fe}_{c.attrib['fromLane']}"
            te = c.attrib["to"]
            d = c.attrib["dir"].lower()
            conn_dirs[idx] = d
            conn_from[idx] = fe
            conn_to[idx] = te
            app_dir = dir_map[fe]
            m_name = f"{app_dir}_R" if d == "r" else f"{app_dir}_SL"
            m_idx = MOVEMENT_INDEX[m_name]
            mov_links_l[m_idx].append(idx)
            if fl not in mov_in_lanes_l[m_idx]:
                mov_in_lanes_l[m_idx].append(fl)
            if fe not in mov_in_edges_l[m_idx]:
                mov_in_edges_l[m_idx].append(fe)
            if te not in mov_out_edges_l[m_idx]:
                mov_out_edges_l[m_idx].append(te)
            for tl_id in edge_lanes.get(te, ()):
                if tl_id not in mov_out_lanes_l[m_idx]:
                    mov_out_lanes_l[m_idx].append(tl_id)

        # Compute movement-level conflict sets directly from SUMO foes bitstrings
        mov_foes_l: list[frozenset[int]] = []
        for m in range(8):
            fset: set[int] = set()
            for o in range(8):
                if m == o:
                    continue
                conflict = False
                for li in mov_links_l[m]:
                    bits = foes_bits[li]
                    for lj in mov_links_l[o]:
                        if bits[len(bits) - 1 - lj] == "1":
                            conflict = True
                            break
                    if conflict:
                        break
                if conflict:
                    fset.add(o)
            mov_foes_l.append(frozenset(fset))

        specs[j_id] = JunctionNetSpec(
            j_id=j_id,
            n_links=n_links,
            foes_bits=foes_bits,
            mov_links=tuple(tuple(sorted(x)) for x in mov_links_l),
            mov_in_lanes=tuple(tuple(x) for x in mov_in_lanes_l),
            mov_in_edges=tuple(tuple(x) for x in mov_in_edges_l),
            mov_out_edges=tuple(tuple(x) for x in mov_out_edges_l),
            mov_out_lanes=tuple(tuple(x) for x in mov_out_lanes_l),
            lane_lengths=lane_lengths,
            edge_lanes=edge_lanes,
            edge_total_len=edge_total_len,
            mov_foes=tuple(mov_foes_l),
            conn_dirs=conn_dirs,
            conn_from=conn_from,
            conn_to=conn_to,
        )
    return specs


def is_link_pair_conflicting(spec: JunctionNetSpec, i: int, j: int) -> bool:
    if i == j:
        return False
    bits = spec.foes_bits[i]
    return bits[len(bits) - 1 - j] == "1"


def render_state(spec: JunctionNetSpec, mov_states: list[str]) -> str:
    """Build exact SUMO traffic light state string from per-movement states (GREEN/YELLOW/ALL_RED/RED)."""
    chars = ["r"] * spec.n_links
    for m_idx, st in enumerate(mov_states):
        ch = "G" if st == "GREEN" else ("y" if st == "YELLOW" else "r")
        for li in spec.mov_links[m_idx]:
            chars[li] = ch
    return "".join(chars)


class GridDualRingKernel:
    """Hard per-second safety kernel for one 4-arm left-hand junction on the 3x2 grid."""

    def __init__(
        self,
        spec: JunctionNetSpec,
        yellow_time: int = 4,
        all_red_time: int = 2,
        min_green: int = 8,
        max_green: int = 60,
        spillback_enabled: bool = True,
        spillback_threshold: float = 0.80,
        call_zone_m: float = 45.0,
    ) -> None:
        self.spec = spec
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self.spillback_enabled = bool(spillback_enabled)
        self.spillback_threshold = float(spillback_threshold)
        self.call_zone_m = float(call_zone_m)

        self.states: list[str] = ["RED"] * 8
        self.elapsed: list[int] = [0] * 8
        self.cooldown_s: list[int] = [0] * 8
        self._tick_cut: list[bool] = [False] * 8
        self.spillback_skips = 0
        self.spillback_cuts = 0

        # Precompute shared lanes where straight+right share the same rightmost lane
        lane_movs: dict[str, set[int]] = {}
        for m in range(8):
            for l_id in spec.mov_in_lanes[m]:
                lane_movs.setdefault(l_id, set()).add(m)
        self.shared_lanes: frozenset[str] = frozenset(l for l, ms in lane_movs.items() if len(ms) > 1)
        self.mov_out_edge_sets: tuple[frozenset[str], ...] = tuple(frozenset(x) for x in spec.mov_out_edges)

    def _edge_fullness(self, sumo, edge_id: str, veh_space_cache: dict[str, float]) -> float:
        tot_len = self.spec.edge_total_len.get(edge_id, 0.0)
        if tot_len <= 0.0:
            return 0.0
        occ = 0.0
        for lid in self.spec.edge_lanes.get(edge_id, ()):
            for vid in sumo.lane.getLastStepVehicleIDs(lid):
                sp = veh_space_cache.get(vid)
                if sp is None:
                    sp = float(sumo.vehicle.getLength(vid)) + float(sumo.vehicle.getMinGap(vid))
                    veh_space_cache[vid] = sp
                occ += sp
        return occ / tot_len

    def movement_downstream_fullness(self, sumo, mov_idx: int, veh_space_cache: dict[str, float]) -> float:
        mx = 0.0
        for oe in self.spec.mov_out_edges[mov_idx]:
            f = self._edge_fullness(sumo, oe, veh_space_cache)
            if f > mx:
                mx = f
        return mx

    def is_spillback_blocked(self, sumo, mov_idx: int, veh_space_cache: dict[str, float]) -> bool:
        if not self.spillback_enabled:
            return False
        return self.movement_downstream_fullness(sumo, mov_idx, veh_space_cache) > self.spillback_threshold

    def _veh_wants_movement(self, sumo, vid: str, mov_idx: int) -> bool:
        out_set = self.mov_out_edge_sets[mov_idx]
        try:
            rt = sumo.vehicle.getRoute(vid)
            r_idx = int(sumo.vehicle.getRouteIndex(vid))
            if 0 <= r_idx + 1 < len(rt):
                return rt[r_idx + 1] in out_set
        except Exception:
            pass
        return True

    def movement_has_call(
        self,
        sumo,
        mov_idx: int,
        sensor: SensorFeed,
        zone_m: Optional[float] = None,
    ) -> bool:
        """Check whether mov_idx has a detected vehicle waiting/approaching (intent-aware on shared lanes)."""
        thresh = self.call_zone_m if zone_m is None else float(zone_m)
        for lane in self.spec.mov_in_lanes[mov_idx]:
            lane_len = self.spec.lane_lengths[lane]
            is_shared = lane in self.shared_lanes
            vids = sensor.lane_vehicle_ids(sumo, lane) if sensor.enabled else sumo.lane.getLastStepVehicleIDs(lane)
            for vid in vids:
                spd = float(sumo.vehicle.getSpeed(vid))
                dist = lane_len - float(sumo.vehicle.getLanePosition(vid))
                if spd < 1.0 or dist <= thresh:
                    if not is_shared or self._veh_wants_movement(sumo, vid, mov_idx):
                        return True
        return False

    def step_second(
        self,
        sumo,
        requested_green: frozenset[int],
        veh_space_cache: dict[str, float],
    ) -> str:
        """Advance signal state machine by 1 s enforcing ALL hard safety rules."""
        next_states = list(self.states)
        next_elapsed = list(self.elapsed)
        next_cool = [max(0, c - 1) for c in self.cooldown_s]

        # 1. Advance active YELLOW / ALL_RED / GREEN timers
        for m in range(8):
            st = self.states[m]
            el = self.elapsed[m]
            if st == "YELLOW":
                if el + 1 >= self.yellow_time:
                    next_states[m] = "ALL_RED"
                    next_elapsed[m] = 0
                else:
                    next_elapsed[m] = el + 1
            elif st == "ALL_RED":
                if el + 1 >= self.all_red_time:
                    next_states[m] = "RED"
                    next_elapsed[m] = 0
                    next_cool[m] = 0
                else:
                    next_elapsed[m] = el + 1
            elif st == "GREEN":
                el_new = el + 1
                must_cut = (
                    el_new >= self.max_green
                    or (el >= self.min_green and m not in requested_green)
                    or (el >= self.min_green and self._tick_cut[m])
                    or (el >= self.min_green and self.is_spillback_blocked(sumo, m, veh_space_cache))
                )
                if must_cut:
                    if el >= self.min_green and self.is_spillback_blocked(sumo, m, veh_space_cache):
                        self.spillback_cuts += 1
                    next_states[m] = "YELLOW"
                    next_elapsed[m] = 0
                    next_cool[m] = self.yellow_time + self.all_red_time
                else:
                    next_elapsed[m] = el_new

        # 2. Try activating requested RED movements if ALL foes are RED and not spillback-blocked
        for m in sorted(requested_green):
            if next_states[m] != "RED" or next_cool[m] > 0:
                continue
            if self.is_spillback_blocked(sumo, m, veh_space_cache):
                self.spillback_skips += 1
                continue
            if all(next_states[f] == "RED" for f in self.spec.mov_foes[m]):
                next_states[m] = "GREEN"
                next_elapsed[m] = 0

        self.states = next_states
        self.elapsed = next_elapsed
        self.cooldown_s = next_cool
        self._tick_cut = [False] * 8
        return render_state(self.spec, self.states)


class GridSafetyAuditor:
    """Independent per-tick safety auditor verifying ZERO rule violations on all 6 junctions."""

    def __init__(self, specs: dict[str, JunctionNetSpec], yellow_s: int, all_red_s: int, min_g: int, max_g: int) -> None:
        self.specs = specs
        self.yellow_s = int(yellow_s)
        self.all_red_s = int(all_red_s)
        self.min_g = int(min_g)
        self.max_g = int(max_g)
        self.violations: list[str] = []
        self.prev_link_state: dict[str, str] = {}
        self.green_run: dict[str, list[int]] = {j: [0] * s.n_links for j, s in specs.items()}
        self.red_after_y: dict[str, list[int]] = {j: [999] * s.n_links for j, s in specs.items()}
        self.yellow_run: dict[str, list[int]] = {j: [0] * s.n_links for j, s in specs.items()}

    def check_tick(self, sim_t: int, states_by_j: dict[str, str]) -> None:
        for j_id, st in states_by_j.items():
            spec = self.specs[j_id]
            green_idxs = [i for i, ch in enumerate(st) if ch in ("G", "g")]
            # 1. Pairwise conflict (includes right turn vs oncoming straight!)
            for a_i in range(len(green_idxs)):
                li = green_idxs[a_i]
                for b_i in range(a_i + 1, len(green_idxs)):
                    lj = green_idxs[b_i]
                    if is_link_pair_conflicting(spec, li, lj):
                        self.violations.append(f"t={sim_t} {j_id}: conflicting green links {li} & {lj}")

            # 2. Timing transitions per link
            prev = self.prev_link_state.get(j_id)
            gr = self.green_run[j_id]
            yr = self.yellow_run[j_id]
            ry = self.red_after_y[j_id]
            for i, ch in enumerate(st):
                p_ch = prev[i] if prev is not None else "r"
                if ch in ("G", "g"):
                    if p_ch == "r" and ry[i] < self.all_red_s:
                        self.violations.append(f"t={sim_t} {j_id} link {i}: short all-red {ry[i]}s < {self.all_red_s}s")
                    if p_ch == "y":
                        self.violations.append(f"t={sim_t} {j_id} link {i}: yellow->green without all-red")
                    gr[i] += 1
                    if gr[i] > self.max_g:
                        self.violations.append(f"t={sim_t} {j_id} link {i}: green {gr[i]}s > max_green {self.max_g}s")
                    yr[i] = 0
                    ry[i] = 0
                elif ch == "y":
                    if p_ch in ("G", "g") and gr[i] < self.min_g:
                        self.violations.append(f"t={sim_t} {j_id} link {i}: short green {gr[i]}s < min_green {self.min_g}s")
                    yr[i] += 1
                    gr[i] = 0
                    ry[i] = 0
                else:  # 'r'
                    if p_ch in ("G", "g"):
                        self.violations.append(f"t={sim_t} {j_id} link {i}: green->red without yellow")
                    if p_ch == "y" and yr[i] < self.yellow_s:
                        self.violations.append(f"t={sim_t} {j_id} link {i}: short yellow {yr[i]}s < {self.yellow_s}s")
                    ry[i] += 1
                    gr[i] = 0
                    yr[i] = 0
            self.prev_link_state[j_id] = st


class ActuatedGridController:
    """1-second dual-ring actuated controller for all 6 grid junctions with Option A recall."""

    def __init__(
        self,
        specs: dict[str, JunctionNetSpec],
        cfg: dict[str, Any],
        green_extension_s: Optional[float] = None,
        max_gap_s: Optional[float] = None,
        sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
        recall_mode_override: Optional[str] = None,
        backstop_interval_s: float = 0.0,
        backstop_movements: Optional[set[str]] = None,
    ) -> None:
        self.specs = specs
        self.j_ids = list(specs.keys())
        self.cfg = cfg
        st_cfg = cfg["signal_timings"]
        rec_cfg = st_cfg.get("recall", {})
        self.sensor = SensorFeed(sensor_noise_cfg)

        self.yellow_time = int(st_cfg["yellow_time"])
        self.all_red_time = int(st_cfg["all_red_time"])
        self.min_green = int(st_cfg["min_green"])
        self.max_green = int(st_cfg["max_green"])
        self.spillback_enabled = bool(st_cfg.get("spillback_enabled", True))
        self.spillback_threshold = float(st_cfg.get("spillback_threshold", 0.80))

        self.recall_mode = str(recall_mode_override if recall_mode_override is not None else rec_cfg.get("mode", "accounting")).lower()
        self.accounting_timeout_s = float(rec_cfg.get("accounting_timeout_s", 60.0))
        self.accounting_zone_m = float(rec_cfg.get("accounting_zone_m", 100.0))
        self.accounting_upstream_independent = bool(rec_cfg.get("accounting_upstream_independent", True))
        self.backstop_interval_s = max(0.0, float(backstop_interval_s))
        self.backstop_movements = frozenset(backstop_movements) if backstop_movements else frozenset()

        self.green_extension_s = float(green_extension_s) if green_extension_s is not None else 2.0
        self.max_gap_s = float(max_gap_s) if max_gap_s is not None else 3.0
        self.detector_zone_m = 45.0
        self.stopbar_hold_m = 12.0

        self.kernels = {
            j_id: GridDualRingKernel(
                spec=specs[j_id],
                yellow_time=self.yellow_time,
                all_red_time=self.all_red_time,
                min_green=self.min_green,
                max_green=self.max_green,
                spillback_enabled=self.spillback_enabled,
                spillback_threshold=self.spillback_threshold,
            )
            for j_id in self.j_ids
        }
        self.barrier: dict[str, str] = {j: "IDLE" for j in self.j_ids}
        self.ring_choice: dict[str, dict[int, Optional[int]]] = {j: {1: None, 2: None} for j in self.j_ids}
        self.served_in_visit: dict[str, set[int]] = {j: set() for j in self.j_ids}
        self.seen_arrivals: dict[str, list[set[str]]] = {j: [set() for _ in range(8)] for j in self.j_ids}
        self.hold_until: dict[str, list[float]] = {j: [float(self.min_green)] * 8 for j in self.j_ids}
        self.last_active: dict[str, list[float]] = {j: [0.0] * 8 for j in self.j_ids}

        # Dynamic tuning hooks (used by coordinated-actuated & Stage D PPO)
        self.gap_by_j: dict[str, float] = {j: self.max_gap_s for j in self.j_ids}
        self.mov_max_greens: dict[str, list[int]] = {j: [self.max_green] * 8 for j in self.j_ids}
        self.ring_order_by_j: dict[str, dict[tuple[str, int], tuple[int, ...]]] = {j: dict(RING_MOVEMENTS) for j in self.j_ids}
        self.coord_cycle_s: float = 0.0
        self.coord_ref_time: float = 0.0
        self.offsets_by_j: dict[str, float] = {j: 0.0 for j in self.j_ids}
        self.coord_strength: float = 0.0
        self.coord_yield_extra_s = 4.0
        self.coord_inhibit_extra_s = 7.0
        self.coord_post_wave_s = 4.0
        self.coord_approach_m = 200.0
        self.coord_cross_wait_cap_s = 55.0

        # Recall + backstop state
        self._tick_i = 0
        self._tick_started = False
        self.time_since_green: dict[str, list[int]] = {j: [0] * 8 for j in self.j_ids}
        self._acct_prev: dict[str, list[set[str]]] = {j: [set() for _ in range(8)] for j in self.j_ids}
        self._acct_bal: dict[str, list[float]] = {j: [0.0] * 8 for j in self.j_ids}
        self._acct_due_since: dict[str, list[Optional[int]]] = {j: [None] * 8 for j in self.j_ids}
        self._active_is_recall: dict[str, list[bool]] = {j: [False] * 8 for j in self.j_ids}
        self._probe_saw_motion: dict[str, list[bool]] = {j: [False] * 8 for j in self.j_ids}
        self.recall_triggers = 0
        self.backstop_triggers = 0
        self.backstop_by_jm: dict[str, int] = {}
        self.gap_outs = 0
        self.tuned_max_outs = 0
        self.coord_force_offs = 0
        self.empty_skips = 0

    def apply_tuner_params(
        self,
        mov_max_greens_by_j: Optional[dict[str, list[int]]] = None,
        max_gap_by_j: Optional[dict[str, float]] = None,
        ring_order_by_j: Optional[dict[str, dict[tuple[str, int], tuple[int, ...]]]] = None,
        offsets_by_j: Optional[dict[str, float]] = None,
        cycle_s: Optional[float] = None,
        coord_strength: Optional[float] = None,
    ) -> None:
        if mov_max_greens_by_j is not None:
            for j, caps in mov_max_greens_by_j.items():
                self.mov_max_greens[j] = [max(self.min_green, min(self.max_green, int(c))) for c in caps]
        if max_gap_by_j is not None:
            for j, g in max_gap_by_j.items():
                self.gap_by_j[j] = max(1.0, min(10.0, float(g)))
        if ring_order_by_j is not None:
            for j, omap in ring_order_by_j.items():
                self.ring_order_by_j[j] = dict(omap)
        if cycle_s is not None:
            nc = max(0.0, float(cycle_s))
            if self.coord_cycle_s > 1.0 and nc > 1.0:
                frac = (self.coord_ref_time % self.coord_cycle_s) / self.coord_cycle_s
                self.coord_ref_time = frac * nc
            self.coord_cycle_s = nc
        if offsets_by_j is not None:
            for j, off in offsets_by_j.items():
                self.offsets_by_j[j] = float(off)
        if coord_strength is not None:
            self.coord_strength = max(0.0, min(1.0, float(coord_strength)))

    def apply_plain_actuated_defaults(self) -> None:
        for j in self.j_ids:
            self.mov_max_greens[j] = [self.max_green] * 8
            self.gap_by_j[j] = self.max_gap_s
            self.ring_order_by_j[j] = dict(RING_MOVEMENTS)
            self.offsets_by_j[j] = 0.0
        self.coord_strength = 0.0
        self.coord_cycle_s = 0.0

    def _update_recall(self, sumo, j_id: str) -> None:
        k = self.kernels[j_id]
        tsg = self.time_since_green[j_id]
        if self._tick_started:
            for m in range(8):
                tsg[m] = 0 if k.states[m] == "GREEN" else tsg[m] + 1
        if self.recall_mode != "accounting":
            return
        prev_list = self._acct_prev[j_id]
        prev_all = set().union(*prev_list)
        curr_list: list[set[str]] = []
        curr_all: set[str] = set()
        for m in range(8):
            cs: set[str] = set()
            for lane in k.spec.mov_in_lanes[m]:
                llen = k.spec.lane_lengths[lane]
                is_shared = lane in k.shared_lanes
                vids = (
                    sumo.lane.getLastStepVehicleIDs(lane)
                    if (self.accounting_upstream_independent or not self.sensor.enabled)
                    else self.sensor.lane_vehicle_ids(sumo, lane)
                )
                for vid in vids:
                    if (llen - float(sumo.vehicle.getLanePosition(vid))) <= self.accounting_zone_m:
                        if not is_shared or k._veh_wants_movement(sumo, vid, m):
                            cs.add(vid)
            curr_list.append(cs)
            curr_all.update(cs)

        for m in range(8):
            pm, cm, st = prev_list[m], curr_list[m], k.states[m]
            if not self._tick_started:
                self._acct_prev[j_id][m] = set(cm)
                continue
            raw_in = len(cm - prev_all) + len((cm - pm) & prev_all)
            raw_out = len((pm - cm) & curr_all) + (len(pm - curr_all) if st in ("GREEN", "YELLOW") else 0)
            ent_c = float(self.sensor.scale_count(raw_in, as_int=True)) if raw_in else 0.0
            ext_c = float(self.sensor.scale_count(raw_out, as_int=True)) if raw_out else 0.0
            bal = max(0.0, self._acct_bal[j_id][m] + ent_c - ext_c)
            self._acct_bal[j_id][m] = bal
            if st == "GREEN" or bal < 0.5:
                self._acct_due_since[j_id][m] = None
            elif self._acct_due_since[j_id][m] is None:
                self._acct_due_since[j_id][m] = self._tick_i
            self._acct_prev[j_id][m] = set(cm)

    def _l1_recall_due(self, sumo, j_id: str, m: int, vsc: dict[str, float]) -> bool:
        k = self.kernels[j_id]
        if self.recall_mode != "accounting" or k.is_spillback_blocked(sumo, m, vsc):
            return False
        if k.movement_has_call(sumo, m, self.sensor):
            return False
        since = self._acct_due_since[j_id][m]
        return since is not None and (self._tick_i - since) >= self.accounting_timeout_s

    def _l2_backstop_due(self, sumo, j_id: str, m: int, vsc: dict[str, float]) -> bool:
        if self.backstop_interval_s <= 0.0 or not self.backstop_movements:
            return False
        k = self.kernels[j_id]
        if MOVEMENT_NAMES[m] not in self.backstop_movements or k.is_spillback_blocked(sumo, m, vsc):
            return False
        if k.movement_has_call(sumo, m, self.sensor):
            return False
        return float(self.time_since_green[j_id][m]) > self.backstop_interval_s

    def _has_call(self, sumo, j_id: str, m: int, vsc: dict[str, float]) -> bool:
        k = self.kernels[j_id]
        raw = k.movement_has_call(sumo, m, self.sensor)
        rec = self._l1_recall_due(sumo, j_id, m, vsc) or self._l2_backstop_due(sumo, j_id, m, vsc)
        if not raw and not rec:
            return False
        if k.is_spillback_blocked(sumo, m, vsc):
            return False
        return True

    def _update_detectors_and_gap(self, sumo, j_id: str, m: int) -> bool:
        k = self.kernels[j_id]
        if k.states[m] != "GREEN":
            self.seen_arrivals[j_id][m].clear()
            self.hold_until[j_id][m] = float(self.min_green)
            self.last_active[j_id][m] = 0.0
            return False
        el = float(k.elapsed[m])
        in_zone: set[str] = set()
        halting = 0
        disch = False
        for lane in k.spec.mov_in_lanes[m]:
            llen = k.spec.lane_lengths[lane]
            is_shared = lane in k.shared_lanes
            vids = self.sensor.lane_vehicle_ids(sumo, lane) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lane)
            for vid in vids:
                if is_shared and not k._veh_wants_movement(sumo, vid, m):
                    continue
                spd = float(sumo.vehicle.getSpeed(vid))
                dist = llen - float(sumo.vehicle.getLanePosition(vid))
                if spd < 0.1:
                    halting += 1
                if dist <= self.detector_zone_m:
                    in_zone.add(vid)
                if spd < 1.0 or dist <= self.stopbar_hold_m:
                    disch = True
        new_arr = in_zone - self.seen_arrivals[j_id][m]
        if new_arr:
            self.seen_arrivals[j_id][m].update(new_arr)
            self.hold_until[j_id][m] = max(self.hold_until[j_id][m], el + self.green_extension_s)
        if halting > 0 or disch or in_zone:
            self.last_active[j_id][m] = el
            self._probe_saw_motion[j_id][m] = True
            if halting > 0:
                self.hold_until[j_id][m] = max(self.hold_until[j_id][m], el + 1.5)
        if self._active_is_recall[j_id][m] and el >= 5.0 and not self._probe_saw_motion[j_id][m] and el >= self.min_green:
            return True
        return el >= self.min_green and el >= self.hold_until[j_id][m] and (el - self.last_active[j_id][m]) >= self.gap_by_j[j_id]

    def _coord_wants_main(self, sumo, j_id: str, vsc: dict[str, float]) -> tuple[bool, bool]:
        if self.coord_strength <= 0.05 or self.coord_cycle_s <= 1.0:
            return False, False
        cyc = self.coord_cycle_s
        t = self.coord_ref_time
        off = self.offsets_by_j[j_id]
        to_wave = (off - t) % cyc
        since_wave = (t - off) % cyc
        clr = float(self.yellow_time + self.all_red_time)
        yield_th = clr + self.coord_strength * self.coord_yield_extra_s
        inhib_pre = clr + self.coord_strength * self.coord_inhibit_extra_s
        in_win = (to_wave <= inhib_pre) or (since_wave <= self.coord_strength * self.coord_post_wave_s)
        if not in_win:
            return False, False
        k = self.kernels[j_id]
        main_wait = any(self._has_call(sumo, j_id, m, vsc) for m in BARRIER_MOVEMENTS["MAIN"])
        if not main_wait:
            for m in BARRIER_MOVEMENTS["MAIN"]:
                for lane in k.spec.mov_in_lanes[m]:
                    ll = k.spec.lane_lengths[lane]
                    for vid in (self.sensor.lane_vehicle_ids(sumo, lane) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lane)):
                        if (ll - float(sumo.vehicle.getLanePosition(vid))) <= self.coord_approach_m:
                            main_wait = True
                            break
        if not main_wait:
            return False, False
        max_cw = 0.0
        for m in BARRIER_MOVEMENTS["CROSS"]:
            for lane in k.spec.mov_in_lanes[m]:
                for vid in (self.sensor.lane_vehicle_ids(sumo, lane) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lane)):
                    w = self.sensor.vehicle_wait_s(sumo, vid)
                    if w > max_cw:
                        max_cw = w
        if max_cw >= self.coord_cross_wait_cap_s:
            return False, False
        return (to_wave <= yield_th), True

    def _assign_rings(self, sumo, j_id: str, bar: str, check_served: bool, vsc: dict[str, float]) -> None:
        k = self.kernels[j_id]
        rc = self.ring_choice[j_id]
        served = self.served_in_visit[j_id]
        omap = self.ring_order_by_j[j_id]
        for r in (1, 2):
            if rc[r] is not None:
                continue
            ordered = sorted(
                omap[(bar, r)],
                key=lambda m: 0 if (self._l1_recall_due(sumo, j_id, m, vsc) or self._l2_backstop_due(sumo, j_id, m, vsc)) else 1,
            )
            for cand in ordered:
                l1 = self._l1_recall_due(sumo, j_id, cand, vsc)
                l2 = self._l2_backstop_due(sumo, j_id, cand, vsc)
                if check_served and cand in served and not (l1 or l2):
                    continue
                if k.cooldown_s[cand] > 0:
                    continue
                if not self._has_call(sumo, j_id, cand, vsc):
                    self.empty_skips += 1
                    continue
                if all(k.states[f] == "RED" for f in k.spec.mov_foes[cand]):
                    raw = k.movement_has_call(sumo, cand, self.sensor)
                    is_l1 = (not raw) and l1
                    is_l2 = (not raw) and l2 and (not l1)
                    self._active_is_recall[j_id][cand] = is_l1 or is_l2
                    self._probe_saw_motion[j_id][cand] = False
                    if is_l2:
                        self.backstop_triggers += 1
                        key = f"{j_id}:{MOVEMENT_NAMES[cand]}"
                        self.backstop_by_jm[key] = self.backstop_by_jm.get(key, 0) + 1
                    elif is_l1:
                        self.recall_triggers += 1
                    rc[r] = cand
                    served.add(cand)
                    break

    def step_all(self, sumo, veh_space_cache: dict[str, float]) -> dict[str, str]:
        self.coord_ref_time += 1.0
        states_out: dict[str, str] = {}
        for j_id in self.j_ids:
            k = self.kernels[j_id]
            self._update_recall(sumo, j_id)
            rc = self.ring_choice[j_id]
            retire = []
            should_yield, defer_cross = self._coord_wants_main(sumo, j_id, veh_space_cache)
            for m in range(8):
                gapped = self._update_detectors_and_gap(sumo, j_id, m)
                cap = self.mov_max_greens[j_id][m]
                if k.states[m] == "GREEN" and k.elapsed[m] >= cap and k.elapsed[m] >= self.min_green:
                    self.tuned_max_outs += 1
                    retire.append(True)
                elif k.states[m] == "GREEN" and gapped:
                    self.gap_outs += 1
                    retire.append(True)
                elif k.states[m] == "GREEN" and MOVEMENT_BARRIERS[m] == "CROSS" and k.elapsed[m] >= self.min_green and should_yield:
                    self.coord_force_offs += 1
                    retire.append(True)
                else:
                    retire.append(False)

            for r in (1, 2):
                curr = rc[r]
                if curr is None:
                    continue
                if k.states[curr] != "GREEN":
                    rc[r] = None
                elif k.elapsed[curr] >= self.min_green and k.is_spillback_blocked(sumo, curr, veh_space_cache):
                    rc[r] = None
                    k._tick_cut[curr] = True
                elif retire[curr]:
                    rc[r] = None

            bar = self.barrier[j_id]
            if bar == "IDLE":
                main_call = any(self._has_call(sumo, j_id, m, veh_space_cache) for m in BARRIER_MOVEMENTS["MAIN"])
                cross_call = any(self._has_call(sumo, j_id, m, veh_space_cache) for m in BARRIER_MOVEMENTS["CROSS"])
                cross_due = any(self._l1_recall_due(sumo, j_id, m, veh_space_cache) or self._l2_backstop_due(sumo, j_id, m, veh_space_cache) for m in BARRIER_MOVEMENTS["CROSS"])
                main_due = any(self._l1_recall_due(sumo, j_id, m, veh_space_cache) or self._l2_backstop_due(sumo, j_id, m, veh_space_cache) for m in BARRIER_MOVEMENTS["MAIN"])
                if cross_due and not main_due and cross_call:
                    self.barrier[j_id] = "CROSS"; self.served_in_visit[j_id].clear()
                elif main_call:
                    self.barrier[j_id] = "MAIN"; self.served_in_visit[j_id].clear()
                elif cross_call and not defer_cross:
                    self.barrier[j_id] = "CROSS"; self.served_in_visit[j_id].clear()
                bar = self.barrier[j_id]

            if bar in ("MAIN", "CROSS"):
                other = "CROSS" if bar == "MAIN" else "MAIN"
                if not (bar == "CROSS" and defer_cross):
                    self._assign_rings(sumo, j_id, bar, True, veh_space_cache)
                bar_clear = all(k.states[m] == "RED" for m in BARRIER_MOVEMENTS[bar])
                unserved_call = any(
                    m not in self.served_in_visit[j_id] and self._has_call(sumo, j_id, m, veh_space_cache)
                    for m in BARRIER_MOVEMENTS[bar]
                )
                if rc[1] is None and rc[2] is None and bar_clear and ((bar == "CROSS" and defer_cross) or not unserved_call):
                    other_call = any(self._has_call(sumo, j_id, m, veh_space_cache) for m in BARRIER_MOVEMENTS[other])
                    same_call = any(self._has_call(sumo, j_id, m, veh_space_cache) for m in BARRIER_MOVEMENTS[bar])
                    if other_call and not (other == "CROSS" and defer_cross):
                        self.barrier[j_id] = other; self.served_in_visit[j_id].clear()
                    elif same_call and not (bar == "CROSS" and defer_cross):
                        self.served_in_visit[j_id].clear()
                    else:
                        self.barrier[j_id] = "IDLE"; self.served_in_visit[j_id].clear()
                    nb = self.barrier[j_id]
                    if nb in ("MAIN", "CROSS"):
                        self._assign_rings(sumo, j_id, nb, False, veh_space_cache)

            req = frozenset(m for m in (rc[1], rc[2]) if m is not None)
            states_out[j_id] = k.step_second(sumo, req, veh_space_cache)
        self._tick_started = True
        self._tick_i += 1
        return states_out


class FixedTimeGridController:
    """Webster-style 4-pair dual-ring fixed-time plan (per-scenario) for the 6-junction grid."""

    def __init__(
        self,
        specs: dict[str, JunctionNetSpec],
        cfg: dict[str, Any],
        greens_by_j: dict[str, list[int]],
        offsets_by_j: Optional[dict[str, int]] = None,
    ) -> None:
        self.specs = specs
        self.j_ids = list(specs.keys())
        st_cfg = cfg["signal_timings"]
        self.yellow_time = int(st_cfg["yellow_time"])
        self.all_red_time = int(st_cfg["all_red_time"])
        self.min_green = int(st_cfg["min_green"])
        self.max_green = int(st_cfg["max_green"])
        self.kernels = {
            j: GridDualRingKernel(
                specs[j], self.yellow_time, self.all_red_time, self.min_green, self.max_green,
                spillback_enabled=bool(st_cfg.get("spillback_enabled", True)),
                spillback_threshold=float(st_cfg.get("spillback_threshold", 0.80)),
            )
            for j in self.j_ids
        }
        # 4 fixed pairs: (NW_SL,SE_SL), (NW_R,SE_R), (NE_SL,SW_SL), (NE_R,SW_R)
        self.pair_seqs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        self.greens_by_j = {
            j: [max(self.min_green, min(self.max_green, int(g))) for g in greens_by_j[j]]
            for j in self.j_ids
        }
        self.offsets_by_j = {j: int((offsets_by_j or {}).get(j, 0)) for j in self.j_ids}
        self.t = 0
        self.recall_triggers = 0
        self.backstop_triggers = 0
        self.backstop_by_jm: dict[str, int] = {}

    def step_all(self, sumo, veh_space_cache: dict[str, float]) -> dict[str, str]:
        clr = self.yellow_time + self.all_red_time
        states_out: dict[str, str] = {}
        for j in self.j_ids:
            gs = self.greens_by_j[j]
            cyc = sum(g + clr for g in gs)
            pos = (self.t - self.offsets_by_j[j]) % cyc
            acc = 0
            req: frozenset[int] = frozenset()
            for p_idx, g in enumerate(gs):
                if pos < acc + g:
                    req = frozenset(self.pair_seqs[p_idx])
                    break
                if pos < acc + g + clr:
                    req = frozenset()
                    break
                acc += g + clr
            states_out[j] = self.kernels[j].step_second(sumo, req, veh_space_cache)
        self.t += 1
        return states_out


def compute_webster_grid_plan(cfg: dict[str, Any], scenario: str) -> tuple[dict[str, list[int]], dict[str, int], int]:
    """Compute a sensible Webster 4-pair fixed-time plan for the 3x2 grid from scenario demand."""
    sc = cfg["demand"]["scenarios"][scenario]
    nw = float(sc["arterial_nw_vph"])
    se = float(sc["arterial_se_vph"])
    cr = float(sc["cross_arm_vph"])
    # Rough mixed-traffic saturation flow (veh/h/lane ~1450 for 30% 2W + 10% heavy bus/truck)
    sat_1l = 1450.0
    sat_2l = 2850.0
    sat_3l = 4200.0
    sl_share = 0.85
    r_share = 0.15
    clr_per_p = int(cfg["signal_timings"]["yellow_time"]) + int(cfg["signal_timings"]["all_red_time"])
    min_g = int(cfg["signal_timings"]["min_green"])
    max_g = int(cfg["signal_timings"]["max_green"])
    lost_total = 4 * clr_per_p  # 24 s

    art_peak = max(nw, se)
    greens: dict[str, list[int]] = {}
    for j in ("D1", "D2", "D3", "U1", "U2", "U3"):
        is_d = j.startswith("D")
        sat_art_sl = sat_3l * 0.88 if is_d else sat_2l * 0.88
        y1 = (art_peak * sl_share) / sat_art_sl
        y2 = (art_peak * r_share) / (sat_1l * 0.72)
        y3 = (cr * sl_share) / (sat_2l * 0.85)
        y4 = (cr * r_share) / (sat_1l * 0.72)
        Y = min(0.86, y1 + y2 + y3 + y4)
        C_opt = (1.5 * lost_total + 5.0) / max(0.14, 1.0 - Y)
        C = int(round(max(56.0, min(140.0, C_opt))))
        eff_g = max(4 * min_g, C - lost_total)
        ys = [max(0.05, v) for v in (y1, y2, y3, y4)]
        ysum = sum(ys)
        gs = [max(min_g, min(max_g, int(round(eff_g * y / ysum)))) for y in ys]
        greens[j] = gs

    # Align to one common corridor cycle using max(cycle_D, cycle_U)
    cyc_d = sum(greens["D1"]) + lost_total
    cyc_u = sum(greens["U1"]) + lost_total
    common_c = max(cyc_d, cyc_u)
    for j in ("U1", "U2", "U3"):
        diff = common_c - (sum(greens[j]) + lost_total)
        greens[j][0] = min(max_g, greens[j][0] + max(0, diff))

    # Green-wave offsets along Dakshin & Udyog (805 m / ~12.5 m/s ≈ 64 s, direction matches peak!)
    step_off = int(round(805.0 / 12.5)) % common_c
    if nw > se:
        offsets = {"D3": 0, "D2": step_off, "D1": (2 * step_off) % common_c,
                   "U3": 0, "U2": step_off, "U1": (2 * step_off) % common_c}
    else:
        offsets = {"D1": 0, "D2": step_off, "D3": (2 * step_off) % common_c,
                   "U1": 0, "U2": step_off, "U3": (2 * step_off) % common_c}
    return greens, offsets, common_c


class CoordinatedActuatedGridController(ActuatedGridController):
    """Rule-based live-DS cycle & travel-time offset coordinator framing the 6-junction grid."""

    def __init__(self, specs: dict[str, JunctionNetSpec], cfg: dict[str, Any], auto_update: bool = True, **kwargs) -> None:
        super().__init__(specs, cfg, **kwargs)
        self.auto_update = bool(auto_update)
        self.min_cycle_s = 56.0
        self.max_cycle_s = 150.0
        self.current_cycle_s = 82.0
        self.coord_cycle_s = 82.0
        self.measured_speed_mps = 12.0
        self._round_ticks = 0
        self._prev_occ_ids: dict[str, list[set[str]]] = {j: [set() for _ in range(8)] for j in self.j_ids}
        self._served_cnt: dict[str, list[int]] = {j: [0] * 8 for j in self.j_ids}
        self._speed_samples: list[float] = []
        self.last_base_plan: dict[str, Any] = self._compute_plan()

    def _compute_plan(self) -> dict[str, Any]:
        # Compute live busiest-movement degree of saturation across all 6 junctions
        dt = max(30.0, float(self._round_ticks))
        clr_tot = 4 * (self.yellow_time + self.all_red_time)
        max_y = 0.0
        j_demands: dict[str, list[float]] = {}
        for j in self.j_ids:
            is_d = j.startswith("D")
            sats = [4000.0 if is_d else 2700.0, 4000.0 if is_d else 2700.0, 1200.0, 1200.0,
                    2500.0, 2500.0, 1200.0, 1200.0]
            dem = [self._served_cnt[j][m] * (3600.0 / dt) for m in range(8)]
            j_demands[j] = dem
            y_main_sl = max(dem[0], dem[1]) / sats[0]
            y_main_r = max(dem[2], dem[3]) / sats[2]
            y_cross_sl = max(dem[4], dem[5]) / sats[4]
            y_cross_r = max(dem[6], dem[7]) / sats[6]
            max_y = max(max_y, y_main_sl + y_main_r + y_cross_sl + y_cross_r)

        if self._round_ticks > 0:
            ds_target = 0.90
            raw_c = clr_tot / max(0.15, 1.0 - min(0.84, max_y / ds_target))
            cand_c = float(np.clip(raw_c, self.min_cycle_s, self.max_cycle_s))
            delta = float(np.clip(cand_c - self.current_cycle_s, -12.0, 12.0))
            self.current_cycle_s = float(np.clip(self.current_cycle_s + delta, self.min_cycle_s, self.max_cycle_s))

        if self._speed_samples:
            self.measured_speed_mps = float(np.clip(
                0.6 * self.measured_speed_mps + 0.4 * float(np.mean(self._speed_samples)),
                8.0, 14.0,
            ))

        # Proportional splits per junction
        splits_by_j: dict[str, dict[str, int]] = {}
        eff_g = max(32.0, self.current_cycle_s - clr_tot)
        for j in self.j_ids:
            dem = j_demands[j]
            ys = [
                max(0.05, max(dem[0], dem[1]) / (4000.0 if j.startswith("D") else 2700.0)),
                max(0.05, max(dem[2], dem[3]) / 1200.0),
                max(0.05, max(dem[4], dem[5]) / 2500.0),
                max(0.05, max(dem[6], dem[7]) / 1200.0),
            ]
            ysum = sum(ys)
            pg = [max(self.min_green, min(self.max_green, int(round(eff_g * y / ysum)))) for y in ys]
            splits_by_j[j] = {
                "NW_SL": pg[0], "SE_SL": pg[0], "NW_R": pg[1], "SE_R": pg[1],
                "NE_SL": pg[2], "SW_SL": pg[2], "NE_R": pg[3], "SW_R": pg[3],
            }

        # Directional green-wave along both Dakshin Marg & Udyog Path
        nw_tot = sum(j_demands[j][0] for j in self.j_ids)
        se_tot = sum(j_demands[j][1] for j in self.j_ids)
        ratio = max(nw_tot, se_tot) / max(1.0, min(nw_tot, se_tot))
        cs = 0.65 if ratio >= 1.15 else 0.0
        travel_s = 805.0 / max(8.0, self.measured_speed_mps)
        if nw_tot >= se_tot:
            r12 = -travel_s
            r23 = -travel_s
        else:
            r12 = travel_s
            r23 = travel_s
        offsets_by_j = {
            "D1": 0.0, "D2": r12 % self.current_cycle_s, "D3": (r12 + r23) % self.current_cycle_s,
            "U1": 0.0, "U2": r12 % self.current_cycle_s, "U3": (r12 + r23) % self.current_cycle_s,
        }
        return {
            "cycle_s": self.current_cycle_s,
            "measured_speed_mps": self.measured_speed_mps,
            "busiest_ds": min(1.5, max_y / 0.85),
            "base_rel_12_s": r12,
            "base_rel_23_s": r23,
            "coord_strength": cs,
            "offsets_by_j": offsets_by_j,
            "splits_by_j": splits_by_j,
        }

    def step_all(self, sumo, veh_space_cache: dict[str, float]) -> dict[str, str]:
        # Sample corridor speed + served exits for live DS cycle adjustment
        for j in self.j_ids:
            k = self.kernels[j]
            for m in range(8):
                curr: set[str] = set()
                for lane in k.spec.mov_in_lanes[m]:
                    for vid in (self.sensor.lane_vehicle_ids(sumo, lane) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lane)):
                        curr.add(vid)
                        if m in (0, 1):
                            sp = float(sumo.vehicle.getSpeed(vid))
                            if sp >= 2.0:
                                self._speed_samples.append(sp)
                if k.states[m] in ("GREEN", "YELLOW"):
                    self._served_cnt[j][m] += len(self._prev_occ_ids[j][m] - curr)
                self._prev_occ_ids[j][m] = curr

        self._round_ticks += 1
        if self.auto_update and self._round_ticks >= int(round(self.current_cycle_s)):
            plan = self._compute_plan()
            self.last_base_plan = plan
            self.apply_tuner_params(
                mov_max_greens_by_j={
                    j: [plan["splits_by_j"][j][mn] for mn in MOVEMENT_NAMES] for j in self.j_ids
                },
                offsets_by_j=plan["offsets_by_j"],
                cycle_s=plan["cycle_s"],
                coord_strength=plan["coord_strength"],
            )
            self._round_ticks = 0
            self._served_cnt = {j: [0] * 8 for j in self.j_ids}
            self._speed_samples.clear()

        return super().step_all(sumo, veh_space_cache)


def run_grid_episode(
    route_file: str,
    seed: int,
    controller: Any,
    cfg: dict[str, Any],
    specs: dict[str, JunctionNetSpec],
    warmup_s: int = 300,
    total_s: int = 3900,
    tripinfo_file: Optional[str] = None,
    step_hook: Optional[Callable[[int, Any, dict[str, str]], None]] = None,
    blocked_lane_cfg: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run one complete 3x2 grid simulation with hard safety auditing and collision tracking."""
    st_cfg = cfg["signal_timings"]
    net_file = str(ROOT / cfg["network"]["net_file"])
    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if tripinfo_file is None else None
    ti_path = Path(tripinfo_file) if tripinfo_file is not None else (Path(tmp_ctx.name) / "tripinfo.xml")
    ti_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "sumo",
        "-n", net_file,
        "-r", str(route_file),
        "--seed", str(int(seed)),
        "--step-length", "1.0",
        "--lateral-resolution", "0",
        "--time-to-teleport", str(int(st_cfg.get("time_to_teleport", 300))),
        "--no-warnings", "true",
        "--no-step-log", "true",
        "--tripinfo-output", str(ti_path),
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
    ]

    auditor = GridSafetyAuditor(
        specs,
        yellow_s=int(st_cfg["yellow_time"]),
        all_red_s=int(st_cfg["all_red_time"]),
        min_g=int(st_cfg["min_green"]),
        max_g=int(st_cfg["max_green"]),
    )
    veh_space_cache: dict[str, float] = {}
    teleports = 0
    collisions = 0
    pending_start = 0
    pending_end = 0
    halted_sum = 0.0
    measured_ticks = 0
    switches = 0
    prev_green_mask: dict[str, bool] = {}
    bn_active = False

    traci.start(cmd)
    try:
        j_ids = list(specs.keys())
        for t in range(int(total_s)):
            if blocked_lane_cfg is not None:
                b_start = int(blocked_lane_cfg["start_s"])
                b_end = int(blocked_lane_cfg["end_s"])
                b_lane = str(blocked_lane_cfg["lane_id"])
                if t == b_start and not bn_active:
                    traci.lane.setDisallowed(b_lane, ["all"])
                    bn_active = True
                elif t == b_end and bn_active:
                    traci.lane.setDisallowed(b_lane, [])
                    bn_active = False

            states_by_j = controller.step_all(traci, veh_space_cache)
            for j_id, st in states_by_j.items():
                traci.trafficlight.setRedYellowGreenState(j_id, st)
            auditor.check_tick(t, states_by_j)
            if step_hook is not None:
                step_hook(t, traci, states_by_j)

            traci.simulationStep()

            tp_now = int(traci.simulation.getStartingTeleportNumber())
            col_now = int(traci.simulation.getCollidingVehiclesNumber())
            teleports += tp_now
            collisions += col_now

            if t == warmup_s:
                pending_start = int(len(traci.simulation.getPendingVehicles()))
            if t >= warmup_s:
                measured_ticks += 1
                # Count halted vehicles on all non-internal lanes
                for j_id in j_ids:
                    for m in range(8):
                        for l_id in specs[j_id].mov_in_lanes[m]:
                            if l_id.endswith("_0") or m in (0, 1, 4, 5):
                                pass
                seen_l: set[str] = set()
                h_tick = 0
                for j_id in j_ids:
                    for m in range(8):
                        for l_id in specs[j_id].mov_in_lanes[m]:
                            if l_id not in seen_l:
                                seen_l.add(l_id)
                                h_tick += int(traci.lane.getLastStepHaltingNumber(l_id))
                halted_sum += h_tick
                for j_id, st in states_by_j.items():
                    has_g = ("G" in st) or ("g" in st)
                    if j_id in prev_green_mask and not prev_green_mask[j_id] and has_g:
                        switches += 1
                    prev_green_mask[j_id] = has_g
            if t == total_s - 1:
                pending_end = int(len(traci.simulation.getPendingVehicles()))
    finally:
        traci.close()

    # Parse raw tripinfo XML metrics
    root = ET.parse(ti_path).getroot()
    waits: list[float] = []
    durs: list[float] = []
    dep_delays: list[float] = []
    max_w = 0.0
    unfin = 0
    undep = 0
    total_demand_meas = 0
    for trip in root.findall("tripinfo"):
        dep = float(trip.attrib["depart"])
        arr = float(trip.attrib["arrival"])
        wt = float(trip.attrib["waitingTime"])
        dur = float(trip.attrib["duration"])
        dd = float(trip.attrib["departDelay"])
        if dep < 0.0:
            undep += 1
        elif arr < 0.0:
            unfin += 1
            if wt > max_w:
                max_w = wt
        elif warmup_s <= arr <= total_s:
            waits.append(wt)
            durs.append(dur)
            dep_delays.append(dd)
            if wt > max_w:
                max_w = wt
        if warmup_s <= max(0.0, dep) <= total_s:
            total_demand_meas += 1

    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_h = len(waits) / meas_h
    demand_h = total_demand_meas / meas_h
    tput_pct = 100.0 * tput_h / demand_h if demand_h > 0 else 100.0
    collapsed = bool(tput_pct < 95.0 or (pending_end - pending_start) > 25)
    disqualified = bool(teleports > 0 or collisions > 0 or len(auditor.violations) > 0 or collapsed)

    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    return {
        "seed": int(seed),
        "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(max_w), 4),
        "avg_depart_delay_s": round(float(np.mean(dep_delays)) if dep_delays else 0.0, 4),
        "avg_queue_total": round(halted_sum / max(1, measured_ticks), 2),
        "throughput_per_hour": round(tput_h, 2),
        "demand_per_hour": round(demand_h, 2),
        "throughput_pct_of_demand": round(tput_pct, 2),
        "pending_start": int(pending_start),
        "pending_end": int(pending_end),
        "unfinished_count": int(unfin),
        "undeparted_count": int(undep),
        "switches_per_hour": round(switches / meas_h, 1),
        "safety_violations": int(len(auditor.violations)),
        "teleports": int(teleports),
        "collisions": int(collisions),
        "collapsed": collapsed,
        "disqualified": disqualified,
        "recall_triggers": int(getattr(controller, "recall_triggers", 0)),
        "backstop_triggers": int(getattr(controller, "backstop_triggers", 0)),
        "backstop_by_jm": dict(getattr(controller, "backstop_by_jm", {})),
        "violations_sample": "; ".join(auditor.violations[:3]),
    }
