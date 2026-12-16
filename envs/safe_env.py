"""SUMO-RL wrapper enforcing left-hand dual-ring safety, clearance, min/max green, and config timing."""

import tempfile
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
from gymnasium import spaces
from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import ObservationFunction
from sumo_rl.environment.traffic_signal import TrafficSignal


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "settings.toml"

_DEFAULT_MOVEMENTS = (
    {"name": "EB_SL", "barrier": "MAIN", "ring": 1, "links": (10, 11, 12)},
    {"name": "WB_SL", "barrier": "MAIN", "ring": 2, "links": (3, 4, 5)},
    {"name": "EB_R", "barrier": "MAIN", "ring": 2, "links": (13,)},
    {"name": "WB_R", "barrier": "MAIN", "ring": 1, "links": (6,)},
    {"name": "NB_SL", "barrier": "CROSS", "ring": 1, "links": (0, 1)},
    {"name": "SB_SL", "barrier": "CROSS", "ring": 2, "links": (7, 8)},
    {"name": "NB_R", "barrier": "CROSS", "ring": 2, "links": (2,)},
    {"name": "SB_R", "barrier": "CROSS", "ring": 1, "links": (9,)},
)
_DEFAULT_PAIR_NAMES = (
    "P1_EW_SL", "P2_EW_R", "P3_EB_ALL", "P4_WB_ALL",
    "P5_NS_SL", "P6_NS_R", "P7_NB_ALL", "P8_SB_ALL",
)
_DEFAULT_PAIR_STATES = (
    "rrrGGGrrrrGGGr",
    "rrrrrrGrrrrrrG",
    "rrrrrrrrrrGGGG",
    "rrrGGGGrrrrrrr",
    "GGrrrrrGGrrrrr",
    "rrGrrrrrrGrrrr",
    "GGGrrrrrrrrrrr",
    "rrrrrrrGGGrrrr",
)
_DEFAULT_PAIR_MOVEMENTS = (
    ("EB_SL", "WB_SL"),
    ("EB_R", "WB_R"),
    ("EB_SL", "EB_R"),
    ("WB_SL", "WB_R"),
    ("NB_SL", "SB_SL"),
    ("NB_R", "SB_R"),
    ("NB_SL", "NB_R"),
    ("SB_SL", "SB_R"),
)


@dataclass(frozen=True)
class DualRingSpec:
    """Immutable specification of movements, barriers, rings, and allowed combinations."""

    num_links: int
    movement_names: tuple[str, ...]
    movement_index: dict[str, int]
    barriers: tuple[str, ...]
    rings: tuple[int, ...]
    link_groups: tuple[tuple[int, ...], ...]
    pair_names: tuple[str, ...]
    pair_states: tuple[str, ...]
    pair_movements: tuple[tuple[int, int], ...]
    ring_movements: dict[tuple[str, int], tuple[int, ...]]
    barrier_movements: dict[str, tuple[int, ...]]
    legal_masks: frozenset[tuple[bool, ...]]


def load_dual_ring_spec(cfg: Optional[dict] = None) -> DualRingSpec:
    """Build DualRingSpec from config/settings.toml (with safe fallback defaults)."""
    cfg = cfg or load_config()
    dr_cfg = cfg.get("dual_ring", {})
    ph_cfg = cfg.get("phases", {})

    raw_movs = dr_cfg.get("movements", _DEFAULT_MOVEMENTS)
    num_links = int(dr_cfg.get("num_links", 14))
    names = tuple(str(m["name"]) for m in raw_movs)
    mov_idx = {name: i for i, name in enumerate(names)}
    barriers = tuple(str(m["barrier"]) for m in raw_movs)
    rings = tuple(int(m["ring"]) for m in raw_movs)
    link_groups = tuple(tuple(int(k) for k in m["links"]) for m in raw_movs)

    pair_names = tuple(ph_cfg.get("names", _DEFAULT_PAIR_NAMES))
    pair_states = tuple(ph_cfg.get("states", _DEFAULT_PAIR_STATES))
    raw_pairs = dr_cfg.get("pair_movements", _DEFAULT_PAIR_MOVEMENTS)
    pair_movements = tuple((mov_idx[p[0]], mov_idx[p[1]]) for p in raw_pairs)

    ring_map: dict[tuple[str, int], list[int]] = {}
    barrier_map: dict[str, list[int]] = {}
    for idx, (bar, rng) in enumerate(zip(barriers, rings)):
        ring_map.setdefault((bar, rng), []).append(idx)
        barrier_map.setdefault(bar, []).append(idx)

    legal: set[tuple[bool, ...]] = {tuple([False] * len(names))}
    for idx in range(len(names)):
        single = [False] * len(names)
        single[idx] = True
        legal.add(tuple(single))
    for m1, m2 in pair_movements:
        pair = [False] * len(names)
        pair[m1] = True
        pair[m2] = True
        legal.add(tuple(pair))

    return DualRingSpec(
        num_links=num_links,
        movement_names=names,
        movement_index=mov_idx,
        barriers=barriers,
        rings=rings,
        link_groups=link_groups,
        pair_names=pair_names,
        pair_states=pair_states,
        pair_movements=pair_movements,
        ring_movements={k: tuple(v) for k, v in ring_map.items()},
        barrier_movements={k: tuple(v) for k, v in barrier_map.items()},
        legal_masks=frozenset(legal),
    )


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """Load simulation and signal timing settings from config/settings.toml."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "rb") as f:
        return tomllib.load(f)


def resolve_exp_run_dir(
    cfg: dict,
    exp_name: str,
    train_seed: Optional[int] = None,
    results_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve artifact directory for an experiment run (default seed keeps legacy folder)."""
    if results_dir is not None:
        out_path = Path(results_dir)
        return out_path if out_path.is_absolute() else (ROOT / out_path)
    exp_cfg = cfg["training"][exp_name]
    default_seed = int(exp_cfg["train_seed_start"])
    effective_seed = default_seed if train_seed is None else int(train_seed)
    if exp_cfg.get("seed_subdirs", False):
        return ROOT / exp_cfg["results_dir"] / f"seed_{effective_seed}"
    if effective_seed == default_seed:
        return ROOT / exp_cfg["results_dir"]
    rob_root = ROOT / cfg.get("robustness", {}).get("results_dir", "results/robustness")
    return rob_root / exp_name / f"seed_{effective_seed}"


def load_network_foes(net_file: Union[str, Path]) -> dict[str, list[set[int]]]:
    """Read SUMO's per-junction foe matrix from the .net.xml file."""
    tree = ET.parse(net_file)
    root = tree.getroot()
    foes_by_tl: dict[str, list[set[int]]] = {}

    for junction in root.findall("junction"):
        if junction.attrib.get("type") != "traffic_light":
            continue
        reqs = sorted(junction.findall("request"), key=lambda r: int(r.attrib["index"]))
        n_links = len(reqs)
        tl_foes: list[set[int]] = []
        for req in reqs:
            foe_bits = req.attrib["foes"]
            # SUMO stores foe bitstrings from highest link index (left) down to 0 (right).
            conflicts = {j for j in range(n_links) if foe_bits[n_links - 1 - j] == "1"}
            tl_foes.append(conflicts)
        foes_by_tl[junction.attrib["id"]] = tl_foes

    return foes_by_tl


def load_network_spillback_lanes(
    net_file: Union[str, Path], spec: DualRingSpec
) -> dict[str, tuple[tuple[tuple[str, ...], ...], ...]]:
    """Build per-junction downstream lane-group tuples for each dual-ring movement.

    For straight+left movements, only downstream straight (``dir=='s'``) lanes are monitored so
    unused right-turn pockets do not dilute straight jams and minority left turns do not falsely
    block unjammed cross-road straight traffic. For right-turn-only movements, both their direct
    receiving lane(s) and full receiving edge lanes are monitored.
    """
    root = ET.parse(net_file).getroot()
    edge_lanes: dict[str, tuple[str, ...]] = {}
    edge_to_node: dict[str, str] = {}
    tl_nodes: set[str] = set()
    for junc in root.findall("junction"):
        if junc.attrib.get("type") == "traffic_light":
            tl_nodes.add(junc.attrib["id"])
    for edge in root.findall("edge"):
        eid = edge.attrib["id"]
        if eid.startswith(":"):
            continue
        edge_lanes[eid] = tuple(l.attrib["id"] for l in edge.findall("lane"))
        if "to" in edge.attrib:
            edge_to_node[eid] = edge.attrib["to"]

    uncontrolled_s_next: dict[str, list[str]] = {}
    conns_by_tl: dict[str, dict[int, tuple[str, str, str]]] = {}
    for conn in root.findall("connection"):
        tl = conn.attrib.get("tl")
        to_edge = conn.attrib["to"]
        to_lane = f"{to_edge}_{conn.attrib['toLane']}"
        if tl is not None:
            k = int(conn.attrib["linkIndex"])
            conns_by_tl.setdefault(tl, {})[k] = (conn.attrib.get("dir", ""), to_edge, to_lane)
        elif conn.attrib.get("dir", "") == "s" and not conn.attrib["from"].startswith(":"):
            if conn.attrib.get("fromLane") != conn.attrib.get("toLane"):
                continue
            from_lane = f"{conn.attrib['from']}_{conn.attrib['fromLane']}"
            if to_edge in edge_lanes:
                uncontrolled_s_next.setdefault(from_lane, []).append(to_lane)

    def _expand_straight_chain(start_lane: str) -> tuple[str, ...]:
        chain = [start_lane]
        frontier = [start_lane]
        seen = {start_lane}
        hops = 0
        while frontier and hops < 4:
            nxt_frontier: list[str] = []
            for lid in frontier:
                e_id = lid.rsplit("_", 1)[0]
                if edge_to_node.get(e_id) in tl_nodes:
                    continue
                for nxt_lane in uncontrolled_s_next.get(lid, []):
                    if nxt_lane not in seen:
                        seen.add(nxt_lane)
                        chain.append(nxt_lane)
                        nxt_frontier.append(nxt_lane)
            frontier = nxt_frontier
            hops += 1
        return tuple(chain)

    def _expand_edge_chain(start_edge: str) -> tuple[str, ...]:
        lanes = list(edge_lanes.get(start_edge, ()))
        if not lanes or edge_to_node.get(start_edge) in tl_nodes:
            return tuple(lanes)
        collected: list[str] = []
        seen: set[str] = set()
        for lid in lanes:
            for exp_l in _expand_straight_chain(lid):
                e_exp = exp_l.rsplit("_", 1)[0]
                for el in edge_lanes.get(e_exp, (exp_l,)):
                    if el not in seen:
                        seen.add(el)
                        collected.append(el)
        return tuple(collected)

    out: dict[str, tuple[tuple[tuple[str, ...], ...], ...]] = {}
    for tl, conn_map in conns_by_tl.items():
        mov_groups: list[tuple[tuple[str, ...], ...]] = []
        for link_group in spec.link_groups:
            targets = [conn_map[k] for k in link_group if k in conn_map]
            s_lanes = tuple(
                dict.fromkeys(
                    cl
                    for c_dir, _te, tl_id in targets
                    if c_dir == "s"
                    for cl in _expand_straight_chain(tl_id)
                )
            )
            all_lanes = tuple(dict.fromkeys(tl_id for _c_dir, _te, tl_id in targets))
            if s_lanes:
                mov_groups.append((s_lanes,))
            else:
                direct = all_lanes
                to_edges = tuple(dict.fromkeys(te for _c_dir, te, _tl in targets if te in edge_lanes))
                edge_all = tuple(dict.fromkeys(lid for te in to_edges for lid in _expand_edge_chain(te)))
                groups = [g for g in (direct, edge_all) if g]
                deduped = tuple(dict.fromkeys(groups))
                mov_groups.append(deduped)
        out[tl] = tuple(mov_groups)
    return out


def find_state_conflicts(state: str, foes_by_link: list[set[int]]) -> list[tuple[int, int]]:
    """Return any pairs of link indices (i, j) that are both green and marked as foes."""
    green_indices = [idx for idx, ch in enumerate(state) if ch in ("G", "g")]
    conflicts: list[tuple[int, int]] = []
    for pos, i in enumerate(green_indices):
        for j in green_indices[pos + 1 :]:
            if j in foes_by_link[i]:
                conflicts.append((i, j))
    return conflicts


def check_right_vs_oncoming_straight(state: str, spec: Optional[DualRingSpec] = None) -> list[str]:
    """Return violations if any right-turn link is green alongside oncoming straight traffic."""
    if spec is not None and len(state) == spec.num_links:
        name_to_links = dict(zip(spec.movement_names, spec.link_groups))
        pairs = (("EB_R", "WB_SL"), ("WB_R", "EB_SL"), ("NB_R", "SB_SL"), ("SB_R", "NB_SL"))
        if all(r in name_to_links and s in name_to_links for r, s in pairs):
            opposite_straight = {
                r_idx: tuple(name_to_links[s_name])
                for r_name, s_name in pairs
                for r_idx in name_to_links[r_name]
            }
        else:
            opposite_straight = {}
    else:
        # Links from network/synthetic_3j.net.xml:
        opposite_straight = {
            6: (11, 12),
            13: (4, 5),
            2: (8,),
            9: (1,),
        }
    violations: list[str] = []
    for right_idx, oncoming_indices in opposite_straight.items():
        if right_idx < len(state) and state[right_idx] in ("G", "g"):
            for straight_idx in oncoming_indices:
                if straight_idx < len(state) and state[straight_idx] in ("G", "g"):
                    violations.append(
                        f"right link {right_idx} green alongside oncoming straight link {straight_idx}"
                    )
    return violations


def movement_foe_matrix(
    spec: DualRingSpec, foes_by_link: Optional[list[set[int]]] = None
) -> tuple[frozenset[int], ...]:
    """Build per-movement conflict sets combining barrier separation and SUMO link foes."""
    n_mov = len(spec.movement_names)
    foes: list[set[int]] = [set() for _ in range(n_mov)]
    for i in range(n_mov):
        for j in range(i + 1, n_mov):
            conflict = spec.barriers[i] != spec.barriers[j]
            if not conflict and foes_by_link is not None:
                for l1 in spec.link_groups[i]:
                    for l2 in spec.link_groups[j]:
                        if l2 in foes_by_link[l1]:
                            conflict = True
                            break
                    if conflict:
                        break
            else:
                # Without a net foe matrix, forbid pairs not present in any legal dual-ring mask.
                pair_mask = tuple((k == i or k == j) for k in range(n_mov))
                if pair_mask not in spec.legal_masks:
                    conflict = True
            if conflict:
                foes[i].add(j)
                foes[j].add(i)
    return tuple(frozenset(s) for s in foes)


def check_dual_ring_trace_safety(
    trace: dict[str, list[str]],
    foes: dict[str, list[set[int]]],
    timings: dict,
    max_green_s: Optional[int] = None,
    spec: Optional[DualRingSpec] = None,
    allow_initial_mid_cycle: bool = False,
) -> int:
    """Verify dual-ring safety: 0 conflicts, valid combos, per-movement min/max green, yellow, and clearance."""
    spec = spec or load_dual_ring_spec()
    yellow_s = int(timings["yellow_time"])
    all_red_s = int(timings["all_red_time"])
    min_green_s = int(timings["min_green"])
    max_g = int(max_green_s if max_green_s is not None else timings["max_green"])
    n_mov = len(spec.movement_names)
    violations = 0

    for j_id, states in trace.items():
        if not states:
            continue
        mov_foes = movement_foe_matrix(spec, foes.get(j_id))
        mov_chars: list[list[str]] = [[] for _ in range(n_mov)]

        for t_idx, state in enumerate(states):
            if len(state) != spec.num_links:
                violations += 1
                continue
            if j_id in foes and find_state_conflicts(state, foes[j_id]):
                violations += 1
            if check_right_vs_oncoming_straight(state, spec=spec):
                violations += 1

            # Each movement's links must move atomically and match a legal subset / barrier.
            active_green_mask = [False] * n_mov
            active_barriers: set[str] = set()
            for m_idx, links in enumerate(spec.link_groups):
                chars = {state[k].upper() if state[k] == "g" else state[k] for k in links}
                if len(chars) != 1:
                    violations += 1
                    ch = "r"
                else:
                    ch = next(iter(chars))
                mov_chars[m_idx].append(ch)
                if ch == "G":
                    active_green_mask[m_idx] = True
                if ch in ("G", "y"):
                    active_barriers.add(spec.barriers[m_idx])

            if len(active_barriers) > 1:
                violations += 1
            if tuple(active_green_mask) not in spec.legal_masks:
                violations += 1

        # Per-movement timing & foe-clearance verification.
        total_len = len(states)
        yellow_ends_at: list[list[int]] = [[] for _ in range(n_mov)]
        for m_idx, chars in enumerate(mov_chars):
            runs: list[tuple[str, int, int]] = []
            for t_idx, ch in enumerate(chars):
                if runs and runs[-1][0] == ch:
                    prev_ch, start, dur = runs[-1]
                    runs[-1] = (prev_ch, start, dur + 1)
                else:
                    runs.append((ch, t_idx, 1))

            for idx, (ch, start, dur) in enumerate(runs):
                is_first = idx == 0
                is_last = idx == len(runs) - 1
                if ch == "G":
                    if dur > max_g:
                        violations += 1
                    if not is_last:
                        min_ok = (dur >= min_green_s) or (allow_initial_mid_cycle and is_first)
                        if not min_ok or runs[idx + 1][0] != "y":
                            violations += 1
                elif ch == "y":
                    yellow_ends_at[m_idx].append(start + dur)
                    if not is_last:
                        if dur != yellow_s or runs[idx + 1][0] != "r":
                            violations += 1
                elif ch == "r" and idx > 0 and runs[idx - 1][0] == "y" and not is_last:
                    if dur < all_red_s:
                        violations += 1

        for m_idx in range(n_mov):
            for y_end in yellow_ends_at[m_idx]:
                clr_end = min(total_len, y_end + all_red_s)
                for tau in range(y_end, clr_end):
                    for foe_m in mov_foes[m_idx]:
                        if mov_chars[foe_m][tau] == "G":
                            violations += 1

    return violations


class DualRingMovementKernel:
    """Enforces independent per-movement green/yellow/clearance timers and conflict-free states."""

    def __init__(
        self,
        sumo,
        ts_id: str,
        spec: DualRingSpec,
        yellow_time: int,
        all_red_time: int,
        min_green: int,
        max_green: int,
        call_zone_m: float = 45.0,
        foes_by_link: Optional[list[set[int]]] = None,
        spillback_enabled: bool = True,
        spillback_threshold: float = 0.80,
        mov_spillback_groups: Optional[tuple[tuple[tuple[str, ...], ...], ...]] = None,
        track_spillback_exposure: bool = False,
        managed_by_env: bool = False,
        step_lane_occ_cache: Optional[dict[str, float]] = None,
        veh_space_cache: Optional[dict[str, float]] = None,
    ) -> None:
        self.sumo = sumo
        self.ts_id = ts_id
        self.spec = spec
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self.call_zone_m = float(call_zone_m)
        self.n_mov = len(spec.movement_names)
        self.mov_foes = movement_foe_matrix(spec, foes_by_link)
        self.spillback_enabled = bool(spillback_enabled)
        self.spillback_threshold = float(spillback_threshold)
        self.track_spillback_exposure = bool(track_spillback_exposure)
        self._managed_by_env = bool(managed_by_env)

        links = sumo.trafficlight.getControlledLinks(ts_id)
        in_lanes: list[tuple[str, ...]] = []
        out_lanes: list[tuple[str, ...]] = []
        lane_lens: dict[str, float] = {}
        for link_group in spec.link_groups:
            m_in: list[str] = []
            m_out: list[str] = []
            for k in link_group:
                for l_in, l_out, _via in links[k]:
                    if l_in not in m_in:
                        m_in.append(l_in)
                        if l_in not in lane_lens:
                            lane_lens[l_in] = float(sumo.lane.getLength(l_in))
                    if l_out not in m_out:
                        m_out.append(l_out)
                        if l_out not in lane_lens:
                            lane_lens[l_out] = float(sumo.lane.getLength(l_out))
            in_lanes.append(tuple(m_in))
            out_lanes.append(tuple(m_out))
        self.mov_in_lanes = tuple(in_lanes)
        self.mov_out_lanes = tuple(out_lanes)
        if mov_spillback_groups is not None:
            self.mov_spillback_groups = mov_spillback_groups
        else:
            self.mov_spillback_groups = tuple(((ol,),) if ol else () for ol in self.mov_out_lanes)
        for groups in self.mov_spillback_groups:
            for grp in groups:
                for lane_id in grp:
                    if lane_id not in lane_lens:
                        lane_lens[lane_id] = float(sumo.lane.getLength(lane_id))
        self.lane_lengths = lane_lens

        self.states: list[str] = ["RED"] * self.n_mov
        self.elapsed: list[int] = [0] * self.n_mov
        self.cooldown_s: list[int] = [0] * self.n_mov
        self.veh_space_cache: dict[str, float] = veh_space_cache if veh_space_cache is not None else {}
        self.step_lane_occ_cache: dict[str, float] = (
            step_lane_occ_cache if step_lane_occ_cache is not None else {}
        )
        self._step_has_call_cache: dict[int, bool] = {}
        self._step_fullness_cache: dict[int, float] = {}
        self.spillback_triggers = 0
        self.spillback_cutoffs = 0
        self.spillback_denials = 0
        self.spillback_blocked_s = 0
        self.spillback_demand_blocked_s = 0
        self.spillback_over_thresh_s = 0
        self.max_downstream_fullness = 0.0
        self._active_spillback_ep: list[bool] = [False] * self.n_mov
        self._tick_cut: list[bool] = [False] * self.n_mov
        self._tick_denied: list[bool] = [False] * self.n_mov
        self._tick_skipped: list[bool] = [False] * self.n_mov

    def clear_step_caches(self) -> None:
        """Clear per-second memoized movement call and downstream occupancy lookups."""
        self._step_has_call_cache.clear()
        self._step_fullness_cache.clear()
        if not self._managed_by_env:
            self.step_lane_occ_cache.clear()

    def reset_state(self, start_movements: Optional[set[int]] = None, initial_elapsed: int = 0) -> None:
        """Reset all movement state machines to RED or an approved initial movement set."""
        self.states = ["RED"] * self.n_mov
        self.elapsed = [0] * self.n_mov
        self.cooldown_s = [0] * self.n_mov
        self.veh_space_cache = {}
        self.step_lane_occ_cache.clear()
        self._step_has_call_cache.clear()
        self._step_fullness_cache.clear()
        self.spillback_triggers = 0
        self.spillback_cutoffs = 0
        self.spillback_denials = 0
        self.spillback_blocked_s = 0
        self.spillback_demand_blocked_s = 0
        self.spillback_over_thresh_s = 0
        self.max_downstream_fullness = 0.0
        self._active_spillback_ep = [False] * self.n_mov
        self._tick_cut = [False] * self.n_mov
        self._tick_denied = [False] * self.n_mov
        self._tick_skipped = [False] * self.n_mov
        if start_movements:
            self.apply_target(start_movements)
            if initial_elapsed > 0:
                init_e = int(initial_elapsed)
                for m in range(self.n_mov):
                    if self.states[m] == "GREEN":
                        self.elapsed[m] = min(init_e, max(0, self.max_green - 1))

    def movement_halting_count(self, mov_idx: int) -> int:
        """Return total stopped vehicles (speed < 0.1 m/s) across a movement's incoming lanes."""
        return sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in self.mov_in_lanes[mov_idx])

    def movement_has_call(self, mov_idx: int, zone_m: Optional[float] = None) -> bool:
        """Return True if a movement has waiting cars or vehicles within call_zone_m of the stopbar."""
        if zone_m is None:
            cached = self._step_has_call_cache.get(mov_idx)
            if cached is not None:
                return cached
        thresh = self.call_zone_m if zone_m is None else float(zone_m)
        res = False
        for lane in self.mov_in_lanes[mov_idx]:
            if int(self.sumo.lane.getLastStepHaltingNumber(lane)) > 0:
                res = True
                break
            lane_len = self.lane_lengths[lane]
            for veh_id in self.sumo.lane.getLastStepVehicleIDs(lane):
                if float(self.sumo.vehicle.getSpeed(veh_id)) < 1.0:
                    res = True
                    break
                if (lane_len - float(self.sumo.vehicle.getLanePosition(veh_id))) <= thresh:
                    res = True
                    break
            if res:
                break
        if zone_m is None:
            self._step_has_call_cache[mov_idx] = res
        return res

    def _lanes_fullness(self, lanes: tuple[str, ...]) -> float:
        """Return space occupancy ``sum(length + minGap) / sum(lane_length)`` for a lane tuple."""
        total_len = sum(self.lane_lengths[l] for l in lanes)
        if total_len <= 0.0:
            return 0.0
        occ_m = 0.0
        for lane in lanes:
            cached = self.step_lane_occ_cache.get(lane)
            if cached is None:
                if int(self.sumo.lane.getLastStepVehicleNumber(lane)) <= 0:
                    cached = 0.0
                else:
                    cached = 0.0
                    for veh_id in self.sumo.lane.getLastStepVehicleIDs(lane):
                        space = self.veh_space_cache.get(veh_id)
                        if space is None:
                            space = float(self.sumo.vehicle.getLength(veh_id)) + float(self.sumo.vehicle.getMinGap(veh_id))
                            self.veh_space_cache[veh_id] = space
                        cached += space
                self.step_lane_occ_cache[lane] = cached
            occ_m += cached
        return occ_m / total_len

    def movement_downstream_fullness(self, mov_idx: int) -> float:
        """Return max downstream fullness across monitored lane groups for movement mov_idx."""
        cached = self._step_fullness_cache.get(mov_idx)
        if cached is not None:
            return cached
        groups = self.mov_spillback_groups[mov_idx]
        val = max(self._lanes_fullness(grp) for grp in groups) if groups else 0.0
        self._step_fullness_cache[mov_idx] = val
        return val

    def is_spillback_blocked(self, mov_idx: int) -> bool:
        """Return True if hard spillback prevention blocks movement mov_idx (> threshold)."""
        if not self.spillback_enabled:
            return False
        fullness = self.movement_downstream_fullness(mov_idx)
        if fullness > self.max_downstream_fullness:
            self.max_downstream_fullness = fullness
        return fullness > self.spillback_threshold

    def note_controller_spillback_skip(self, mov_idx: int) -> None:
        """Record that a controller avoided selecting mov_idx due to downstream spillback."""
        if self.spillback_enabled:
            self._tick_skipped[int(mov_idx)] = True

    def finalize_sim_tick(self) -> None:
        """Commit one simulation second of spillback telemetry and reset scratch flags."""
        track_full = self.spillback_enabled or self.track_spillback_exposure
        for m in range(self.n_mov):
            gate_hit = self._tick_cut[m] or self._tick_denied[m] or self._tick_skipped[m]
            if self._tick_cut[m]:
                self.spillback_cutoffs += 1
            if self._tick_denied[m] or self._tick_skipped[m]:
                self.spillback_denials += 1
            if gate_hit:
                self.spillback_blocked_s += 1
                if self.movement_has_call(m):
                    self.spillback_demand_blocked_s += 1
                if not self._active_spillback_ep[m]:
                    self.spillback_triggers += 1
                    self._active_spillback_ep[m] = True
            elif self.states[m] not in ("YELLOW", "CLEARING"):
                self._active_spillback_ep[m] = False

            if track_full:
                fullness = self.movement_downstream_fullness(m)
                if fullness > self.max_downstream_fullness:
                    self.max_downstream_fullness = fullness
                if fullness > self.spillback_threshold and self.movement_has_call(m):
                    self.spillback_over_thresh_s += 1

            self._tick_cut[m] = False
            self._tick_denied[m] = False
            self._tick_skipped[m] = False

    def active_green_movements(self) -> tuple[int, ...]:
        """Return indices of currently GREEN movements."""
        return tuple(i for i, st in enumerate(self.states) if st == "GREEN")

    def any_clearing_or_yellow(self) -> bool:
        """Return True if any movement is in YELLOW or CLEARING."""
        return any(st in ("YELLOW", "CLEARING") for st in self.states)

    def advance_timers(self) -> list[int]:
        """Advance per-movement clocks by 1s, enforce max_green, and complete yellow/clearance."""
        maxed_out: list[int] = []
        for m in range(self.n_mov):
            if self.cooldown_s[m] > 0:
                self.cooldown_s[m] -= 1
            st = self.states[m]
            if st == "RED":
                continue
            self.elapsed[m] += 1
            if st == "YELLOW":
                if self.elapsed[m] >= self.yellow_time:
                    if self.all_red_time > 0:
                        self.states[m] = "CLEARING"
                        self.elapsed[m] = 0
                    else:
                        self.states[m] = "RED"
                        self.elapsed[m] = 0
            elif st == "CLEARING":
                if self.elapsed[m] >= self.all_red_time:
                    self.states[m] = "RED"
                    self.elapsed[m] = 0
            elif st == "GREEN":
                if self.elapsed[m] >= self.max_green:
                    self.states[m] = "YELLOW"
                    self.elapsed[m] = 0
                    maxed_out.append(m)
        return maxed_out

    def apply_target(self, requested_movements: set[int]) -> str:
        """Transition movements safely toward requested_movements, enforcing spillback and min_green."""
        req_mask = tuple(m in requested_movements for m in range(self.n_mov))
        if req_mask not in self.spec.legal_masks:
            raise ValueError(f"{self.ts_id}: illegal requested movement set {sorted(requested_movements)}")

        self._tick_denied = [False] * self.n_mov
        effective_requested: set[int] = set()
        for m in requested_movements:
            if self.states[m] == "GREEN" and self.elapsed[m] < self.min_green:
                effective_requested.add(m)
            elif self.spillback_enabled and self.is_spillback_blocked(m):
                if self.states[m] == "GREEN":
                    self._tick_cut[m] = True
                elif self.states[m] == "RED" and all(self.states[f] == "RED" for f in self.mov_foes[m]):
                    self._tick_denied[m] = True
            else:
                effective_requested.add(m)

        for m in range(self.n_mov):
            if self.states[m] == "GREEN" and m not in effective_requested:
                if self.elapsed[m] >= self.min_green:
                    self.states[m] = "YELLOW"
                    self.elapsed[m] = 0

        for m in sorted(effective_requested):
            if self.states[m] == "RED":
                if all(self.states[f] == "RED" for f in self.mov_foes[m]):
                    self.states[m] = "GREEN"
                    self.elapsed[m] = 0
                    for f in self.mov_foes[m]:
                        self.cooldown_s[f] = 0

        if not self._managed_by_env:
            self.finalize_sim_tick()

        return self.render_state()

    def render_state(self) -> str:
        """Render the 14-link SUMO state string from the 8 movement states."""
        chars = ["r"] * self.spec.num_links
        for m, st in enumerate(self.states):
            ch = "G" if st == "GREEN" else ("y" if st == "YELLOW" else "r")
            for k in self.spec.link_groups[m]:
                chars[k] = ch
        return "".join(chars)


class NullObservationFunction(ObservationFunction):
    """Lightweight no-op observation function for non-learning baselines."""

    def __call__(self) -> np.ndarray:
        return np.zeros(1, dtype=np.float32)

    def observation_space(self) -> spaces.Box:
        return spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)


class SafeObservationFunction(ObservationFunction):
    """Observation with accurate min_green readiness, optional max wait, and optional neighbour state."""

    def _neighbour_topology(self) -> tuple[list[str], list[tuple[Optional[str], list[str], list[str]]]]:
        """Resolve ordered junction IDs and (neighbour_id, incoming_from_nbr, outgoing_to_nbr) slots."""
        cached = getattr(self, "_cached_topology", None)
        if cached is not None:
            return cached

        env = self.ts.env
        corridor_ids = list(getattr(env, "corridor_junction_ids", env.ts_ids))
        if self.ts.id not in corridor_ids:
            corridor_ids = list(env.ts_ids)

        idx = corridor_ids.index(self.ts.id)
        nbr_candidates: list[Optional[str]] = [
            corridor_ids[idx - 1] if idx > 0 else None,
            corridor_ids[idx + 1] if idx + 1 < len(corridor_ids) else None,
        ]

        my_in_set = set(self.ts.lanes)
        my_out_set = set(self.ts.out_lanes)
        slots: list[tuple[Optional[str], list[str], list[str]]] = []
        for nbr_id in nbr_candidates:
            if nbr_id is None or nbr_id not in env.traffic_signals:
                slots.append((None, [], []))
                continue
            nbr_ts = env.traffic_signals[nbr_id]
            nbr_in_set = set(nbr_ts.lanes)
            nbr_out_set = set(nbr_ts.out_lanes)
            in_from_nbr = [lane for lane in self.ts.lanes if lane in nbr_out_set]
            out_to_nbr = [lane for lane in self.ts.out_lanes if lane in nbr_in_set]
            slots.append((nbr_id, in_from_nbr, out_to_nbr))

        cached = (corridor_ids, slots)
        self._cached_topology = cached
        return cached

    def _link_capacity(self, lanes: list[str]) -> float:
        """Compute vehicle capacity across all lanes of a directional link using SUMO-RL spacing."""
        sumo = self.ts.sumo
        cap = 0.0
        for lane in lanes:
            length = self.ts.lanes_length.get(lane)
            if length is None:
                length = float(sumo.lane.getLength(lane))
            mean_veh_len = float(sumo.lane.getLastStepLength(lane))
            cap += float(length) / (self.ts.MIN_GAP + max(1.0, mean_veh_len))
        return max(1.0, cap)

    def _neighbour_features(self) -> list[float]:
        """Build [position_one_hot, west_slot(7), east_slot(7)] with 0s for missing neighbours."""
        env = self.ts.env
        sumo = self.ts.sumo
        corridor_ids, slots = self._neighbour_topology()
        pos_one_hot = [1.0 if j_id == self.ts.id else 0.0 for j_id in corridor_ids]
        slot_width = self.ts.num_green_phases + 3

        feats: list[float] = list(pos_one_hot)
        for nbr_id, in_from_nbr, out_to_nbr in slots:
            if nbr_id is None:
                feats.extend([0.0] * slot_width)
                continue

            nbr_ts = env.traffic_signals[nbr_id]
            nbr_phase = [1.0 if nbr_ts.green_phase == i else 0.0 for i in range(self.ts.num_green_phases)]
            if getattr(nbr_ts, "phase_state", "GREEN") == "GREEN":
                nbr_elapsed = float(getattr(nbr_ts, "green_elapsed", 0))
                nbr_time = min(1.0, nbr_elapsed / max(1.0, float(nbr_ts.max_green)))
            else:
                nbr_time = 0.0

            if in_from_nbr:
                moving = sum(
                    max(0, int(sumo.lane.getLastStepVehicleNumber(l)) - int(sumo.lane.getLastStepHaltingNumber(l)))
                    for l in in_from_nbr
                )
                in_moving_norm = min(1.0, moving / self._link_capacity(in_from_nbr))
            else:
                in_moving_norm = 0.0

            if out_to_nbr:
                out_halting = sum(int(sumo.lane.getLastStepHaltingNumber(l)) for l in out_to_nbr)
                out_queue_norm = min(1.0, out_halting / self._link_capacity(out_to_nbr))
            else:
                out_queue_norm = 0.0

            feats.extend(nbr_phase + [nbr_time, in_moving_norm, out_queue_norm])
        return feats

    def __call__(self) -> np.ndarray:
        """Return local obs plus optional per-lane max wait and Stage B neighbour features."""
        phase_id = [1 if self.ts.green_phase == i else 0 for i in range(self.ts.num_green_phases)]
        phase_state = getattr(self.ts, "phase_state", "GREEN")
        green_elapsed = getattr(self.ts, "green_elapsed", self.ts.time_since_last_phase_change)
        ready = 1 if (phase_state == "GREEN" and green_elapsed >= self.ts.min_green) else 0
        density = self.ts.get_lanes_density()
        queue = self.ts.get_lanes_queue()
        obs = phase_id + [ready] + density + queue
        if getattr(self.ts.env, "obs_include_max_wait", False):
            norm_s = float(getattr(self.ts.env, "obs_max_wait_norm_s", 180.0))
            obs = obs + self.ts.get_lanes_max_wait(norm_s)
        if getattr(self.ts.env, "obs_include_neighbours", False):
            obs = obs + self._neighbour_features()
        return np.array(obs, dtype=np.float32)

    def observation_space(self) -> spaces.Box:
        """Return observation space bounds matching enabled features."""
        mult = 3 if getattr(self.ts.env, "obs_include_max_wait", False) else 2
        size = self.ts.num_green_phases + 1 + mult * len(self.ts.lanes)
        if getattr(self.ts.env, "obs_include_neighbours", False):
            n_corridor = len(getattr(self.ts.env, "corridor_junction_ids", self.ts.env.ts_ids))
            size += n_corridor + 2 * (self.ts.num_green_phases + 3)
        return spaces.Box(
            low=np.zeros(size, dtype=np.float32),
            high=np.ones(size, dtype=np.float32),
        )


class SafeTrafficSignal(TrafficSignal):
    """TrafficSignal that enforces yellow -> all-red clearance, min_green, and max_green."""

    def __init__(
        self,
        env,
        ts_id: str,
        delta_time: int,
        yellow_time: int,
        all_red_time: int,
        min_green: int,
        max_green: int,
        begin_time: int,
        reward_fn: Union[str, Callable],
        sumo,
        fairness_threshold_s: float = 90.0,
        fairness_weight: float = 0.0,
        switch_penalty_weight: float = 0.0,
        pressure_weight: float = 0.0,
    ) -> None:
        """Initialize signal with hard safety transition state and reward tracking."""
        self.all_red_time = all_red_time
        self.fairness_threshold_s = float(fairness_threshold_s)
        self.fairness_weight = float(fairness_weight)
        self.switch_penalty_weight = float(switch_penalty_weight)
        self.pressure_weight = float(pressure_weight)
        self.skip_empty_movements = bool(getattr(env, "skip_empty_movements", True))
        self.call_zone_m = float(getattr(env, "call_zone_m", 45.0))
        self.spillback_enabled = bool(getattr(env, "spillback_enabled", True))
        self.spillback_threshold = float(getattr(env, "spillback_threshold", 0.80))
        self.track_spillback_exposure = bool(getattr(env, "track_spillback_exposure", False))
        self.dual_ring_spec = getattr(env, "dual_ring_spec", load_dual_ring_spec())
        self.foes_by_link = getattr(env, "foes_by_link", {})
        self.spillback_lanes_by_tl = getattr(env, "spillback_lanes_by_tl", {})
        self.kernel: Optional[DualRingMovementKernel] = None
        self.desired_pair = 0
        self._manual_mode = False
        self._manual_requested: frozenset[int] = frozenset()
        self.max_active_green_elapsed = 0
        self._switched_last_step = False
        self.last_reward_parts = {
            "wait_reward": 0.0,
            "fairness_penalty": 0.0,
            "switch_penalty": 0.0,
            "pressure_penalty": 0.0,
            "neighbour_reward": 0.0,
            "total_reward": 0.0,
        }
        self.phase_state = "ALL_RED" if self.skip_empty_movements else "GREEN"
        self.green_elapsed = 0
        self.clearance_elapsed = 0
        self.target_green_phase = 0
        self.all_red_state = ""
        if reward_fn in (
            "diff_waiting_time_plus_fairness",
            "diff_waiting_time_plus_fairness_plus_switch",
            "diff_waiting_time_plus_fairness_plus_pressure",
        ):
            resolved_reward = self._diff_waiting_time_plus_fairness_reward
        elif reward_fn == "diff-waiting-time":
            resolved_reward = self._diff_waiting_time_reward
        else:
            resolved_reward = reward_fn
        super().__init__(
            env=env,
            ts_id=ts_id,
            delta_time=delta_time,
            yellow_time=yellow_time,
            min_green=min_green,
            max_green=max_green,
            begin_time=begin_time,
            reward_fn=resolved_reward,
            sumo=sumo,
        )

    def get_lanes_max_wait(self, norm_s: float) -> list[float]:
        """Return normalized [0, 1] longest stopped wait (speed < 0.1 m/s) per incoming lane."""
        denom = max(1.0, float(norm_s))
        out: list[float] = []
        for lane in self.lanes:
            if self.sumo.lane.getLastStepHaltingNumber(lane) <= 0:
                out.append(0.0)
                continue
            max_w = 0.0
            for veh_id in self.sumo.lane.getLastStepVehicleIDs(lane):
                if self.sumo.vehicle.getSpeed(veh_id) < 0.1:
                    w = float(self.sumo.vehicle.getWaitingTime(veh_id))
                    if w > max_w:
                        max_w = w
            out.append(min(1.0, max_w / denom))
        return out

    def _consume_switch_penalty(self) -> float:
        """Return Step 3 switching penalty if the agent initiated a switch this step, then reset."""
        penalty = -self.switch_penalty_weight if self._switched_last_step else 0.0
        self._switched_last_step = False
        return penalty

    def _internal_out_lanes(self) -> list[str]:
        """Return outgoing lanes connected to downstream controlled junctions (cached)."""
        cached = getattr(self, "_cached_internal_out_lanes", None)
        if cached is not None:
            return cached
        all_in = {lane for ts in self.env.traffic_signals.values() for lane in ts.lanes}
        cached = [lane for lane in self.out_lanes if lane in all_in]
        self._cached_internal_out_lanes = cached
        return cached

    def _compute_pressure_penalty(self) -> float:
        """Stage C1 pressure penalty: -w * |Q_in - Q_out_internal| / 100.0."""
        if self.pressure_weight <= 0.0:
            return 0.0
        q_in = sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in self.lanes)
        q_out = sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in self._internal_out_lanes())
        return -self.pressure_weight * abs(q_in - q_out) / 100.0

    def _diff_waiting_time_reward(self, _ts=None):
        """Step 1 waiting-time reduction reward (+ optional Step 3 switch penalty / pressure)."""
        wait_r = float(super()._diff_waiting_time_reward())
        switch_p = self._consume_switch_penalty()
        pressure_p = self._compute_pressure_penalty()
        total_r = wait_r + switch_p + pressure_p
        self.last_reward_parts = {
            "wait_reward": wait_r,
            "fairness_penalty": 0.0,
            "switch_penalty": switch_p,
            "pressure_penalty": pressure_p,
            "neighbour_reward": 0.0,
            "total_reward": total_r,
        }
        return total_r

    def _diff_waiting_time_plus_fairness_reward(self, _ts=None) -> float:
        """Reward Steps 2-3 + C1: diff-wait minus >90s fairness, optional switch, optional pressure."""
        wait_r = float(super()._diff_waiting_time_reward())
        excess_100s = 0.0
        for lane in self.lanes:
            if self.sumo.lane.getLastStepHaltingNumber(lane) <= 0:
                continue
            for veh_id in self.sumo.lane.getLastStepVehicleIDs(lane):
                veh_wait = float(self.sumo.vehicle.getWaitingTime(veh_id))
                if veh_wait > self.fairness_threshold_s:
                    excess_100s += (veh_wait - self.fairness_threshold_s) / 100.0
        fairness_p = -self.fairness_weight * excess_100s
        switch_p = self._consume_switch_penalty()
        pressure_p = self._compute_pressure_penalty()
        total_r = wait_r + fairness_p + switch_p + pressure_p
        self.last_reward_parts = {
            "wait_reward": wait_r,
            "fairness_penalty": fairness_p,
            "switch_penalty": switch_p,
            "pressure_penalty": pressure_p,
            "neighbour_reward": 0.0,
            "total_reward": total_r,
        }
        return total_r

    def _build_phases(self) -> None:
        """Load 8 dual-ring allowed pairs and attach the per-movement safety kernel."""
        green_states = list(self.dual_ring_spec.pair_states)
        if self.env.fixed_ts:
            self.num_green_phases = len(green_states)
            return

        self.green_phases = [self.sumo.trafficlight.Phase(self.max_green, s) for s in green_states]
        self.num_green_phases = len(self.green_phases)
        self.all_red_state = "r" * len(green_states[0])
        self.all_phases = self.green_phases.copy()

        self.kernel = DualRingMovementKernel(
            sumo=self.sumo,
            ts_id=self.id,
            spec=self.dual_ring_spec,
            yellow_time=self.yellow_time,
            all_red_time=self.all_red_time,
            min_green=self.min_green,
            max_green=self.max_green,
            call_zone_m=self.call_zone_m,
            foes_by_link=self.foes_by_link.get(self.id),
            spillback_enabled=self.spillback_enabled,
            spillback_threshold=self.spillback_threshold,
            mov_spillback_groups=self.spillback_lanes_by_tl.get(self.id),
            track_spillback_exposure=self.track_spillback_exposure,
            managed_by_env=True,
            step_lane_occ_cache=getattr(self.env, "_step_lane_occ_cache", None),
            veh_space_cache=getattr(self.env, "_veh_space_cache", None),
        )
        start_movs = None if self.skip_empty_movements else set(self.dual_ring_spec.pair_movements[0])
        self.kernel.reset_state(start_movs)
        self.desired_pair = 0
        self.green_phase = 0
        self.target_green_phase = 0
        self._refresh_summary_state(self.kernel.render_state())
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.kernel.render_state())

    def _refresh_summary_state(self, state_str: str) -> None:
        """Synchronize scalar status fields with the underlying movement kernel."""
        assert self.kernel is not None
        active = self.kernel.active_green_movements()
        if active:
            self.phase_state = "GREEN"
            self.is_yellow = False
            self.green_elapsed = min(self.kernel.elapsed[m] for m in active)
            self.max_active_green_elapsed = max(self.kernel.elapsed[m] for m in active)
        elif "YELLOW" in self.kernel.states:
            self.phase_state = "YELLOW"
            self.is_yellow = True
            self.green_elapsed = 0
            self.max_active_green_elapsed = 0
        else:
            self.phase_state = "ALL_RED"
            self.is_yellow = False
            self.green_elapsed = 0
            self.max_active_green_elapsed = 0

    def _sync_kernel_target(self) -> None:
        """Translate manual requests or desired_pair + empty-skipping into safe movement targets."""
        assert self.kernel is not None
        requested: set[int] = set()
        for m in range(self.kernel.n_mov):
            if self.kernel.states[m] == "GREEN" and self.kernel.elapsed[m] < self.min_green:
                requested.add(m)

        if self._manual_mode:
            for m in sorted(self._manual_requested):
                if any(f in requested for f in self.kernel.mov_foes[m]):
                    continue
                if self.kernel.cooldown_s[m] > 0:
                    continue
                requested.add(m)
        else:
            pair_movs = self.dual_ring_spec.pair_movements[self.desired_pair]
            for m in pair_movs:
                if any(f in requested for f in self.kernel.mov_foes[m]):
                    continue
                if self.kernel.cooldown_s[m] > 0:
                    continue
                if self.skip_empty_movements and not self.kernel.movement_has_call(m):
                    continue
                requested.add(m)

        state_str = self.kernel.apply_target(requested)
        self.green_phase = self.desired_pair
        self._refresh_summary_state(state_str)
        self.sumo.trafficlight.setRedYellowGreenState(self.id, state_str)

    def update(self) -> None:
        """Advance movement timers by 1s, enforce max_green, and activate ready movements."""
        assert self.kernel is not None
        self.time_since_last_phase_change += 1
        maxed_out = self.kernel.advance_timers()
        if maxed_out:
            has_other_call = any(
                m not in maxed_out and self.kernel.movement_has_call(m)
                for m in range(self.kernel.n_mov)
            )
            if has_other_call or not self.skip_empty_movements:
                for m in maxed_out:
                    self.kernel.cooldown_s[m] = self.min_green
            if not self._manual_mode and not self.skip_empty_movements:
                self.desired_pair = (self.desired_pair + 1) % self.num_green_phases
                self.target_green_phase = self.desired_pair
        self._sync_kernel_target()

    def set_next_phase(self, new_phase) -> None:
        """Select the desired dual-ring pair or manual movement set; kernel enforces safety."""
        self.next_action_time = self.env.sim_step + self.delta_time
        self._switched_last_step = False
        assert self.kernel is not None

        prev_active = set(self.kernel.active_green_movements())
        prev_pair = self.desired_pair
        if isinstance(new_phase, (set, frozenset, tuple, list)):
            self._manual_mode = True
            self._manual_requested = frozenset(int(m) for m in new_phase)
        else:
            self._manual_mode = False
            self.desired_pair = int(new_phase) % self.num_green_phases
            self.target_green_phase = self.desired_pair
        self._sync_kernel_target()
        curr_active = set(self.kernel.active_green_movements())
        if prev_active - curr_active:
            self._switched_last_step = True
        if self._switched_last_step:
            self.time_since_last_phase_change = 0


class SafeSumoEnvironment(SumoEnvironment):
    """SumoEnvironment wrapper loading timings from config and enforcing SafeTrafficSignal."""

    def __init__(
        self,
        route_file: str,
        config_path: Optional[Union[str, Path]] = None,
        net_file: Optional[str] = None,
        step_callback: Optional[Callable[[float, dict[str, str]], None]] = None,
        **kwargs,
    ) -> None:
        """Create a SafeSumoEnvironment using timings from config/settings.toml."""
        cfg = load_config(config_path)
        timings = cfg["signal_timings"]

        self.all_red_time = int(kwargs.pop("all_red_time", timings["all_red_time"]))
        self.fairness_threshold_s = float(kwargs.pop("fairness_threshold_s", 90.0))
        self.fairness_weight = float(kwargs.pop("fairness_weight", 0.0))
        self.switch_penalty_weight = float(kwargs.pop("switch_penalty_weight", 0.0))
        self.pressure_weight = float(kwargs.pop("pressure_weight", 0.0))
        self.neighbour_reward_weight = float(kwargs.pop("neighbour_reward_weight", 0.0))
        self.guard_max_red_wait = int(kwargs.pop("guard_max_red_wait", 0))
        self.obs_include_max_wait = bool(kwargs.pop("obs_include_max_wait", False))
        self.obs_max_wait_norm_s = float(kwargs.pop("obs_max_wait_norm_s", 180.0))
        self.obs_include_neighbours = bool(kwargs.pop("obs_include_neighbours", False))
        self.corridor_junction_ids = list(cfg["network"]["junction_ids"])
        self.step_callback = step_callback
        self.guard_phase_in_lanes: dict[str, list[list[str]]] = {}
        self.guard_red_wait: dict[str, list[int]] = {}
        self.guard_override_count = 0

        resolved_net = net_file or str(ROOT / cfg["network"]["net_file"])
        dr_cfg = cfg.get("dual_ring", {})
        self.dual_ring_spec = load_dual_ring_spec(cfg)
        self.foes_by_link = load_network_foes(resolved_net)
        self.spillback_lanes_by_tl = load_network_spillback_lanes(resolved_net, self.dual_ring_spec)
        self.skip_empty_movements = bool(kwargs.pop("skip_empty_movements", dr_cfg.get("skip_empty_movements", True)))
        self.call_zone_m = float(kwargs.pop("call_zone_m", dr_cfg.get("call_zone_m", 45.0)))
        self.spillback_enabled = bool(kwargs.pop("spillback_enabled", timings.get("spillback_enabled", True)))
        self.spillback_threshold = float(kwargs.pop("spillback_threshold", timings.get("spillback_threshold", 0.80)))
        self.track_spillback_exposure = bool(kwargs.pop("track_spillback_exposure", False))
        sd_cfg = cfg.get("startup_delay_study", {})
        self.countdown_enabled = bool(kwargs.pop("countdown_enabled", False))
        self.dynamic_countdown_only = bool(kwargs.pop("dynamic_countdown_only", False))
        self.countdown_front_vehicles = int(kwargs.pop("countdown_front_vehicles", sd_cfg.get("countdown_front_vehicles", 5)))
        self.countdown_zone_m = float(kwargs.pop("countdown_zone_m", sd_cfg.get("countdown_zone_m", 45.0)))
        self.countdown_front_accel = float(kwargs.pop("countdown_front_accel", sd_cfg.get("countdown_front_accel", 1.30)))
        self.countdown_front_startup_delay = float(
            kwargs.pop("countdown_front_startup_delay", sd_cfg.get("countdown_front_startup_delay", 0.0))
        )
        self._step_lane_occ_cache: dict[str, float] = {}
        self._veh_space_cache: dict[str, float] = {}
        self._cd_lanes_by_ts_mov: dict[str, list[list[str]]] = {}
        self._cd_lane_lengths: dict[str, float] = {}
        self._prev_mov_green: dict[str, list[bool]] = {}
        self._cd_tracked: dict[str, tuple[str, str]] = {}
        self._cd_eligible_by_ts_mov: dict[str, list[set[str]]] = {}
        self.countdown_boosted_greens: int = 0
        self.countdown_boosted_vehicles_total: int = 0
        self._cd_base_vtype: str = "car"

        kwargs.setdefault("delta_time", int(timings["delta_time"]))
        kwargs.setdefault("yellow_time", int(timings["yellow_time"]))
        kwargs.setdefault("min_green", int(timings["min_green"]))
        kwargs.setdefault("max_green", int(timings["max_green"]))
        kwargs.setdefault("time_to_teleport", int(timings.get("time_to_teleport", 300)))
        kwargs.setdefault("observation_class", SafeObservationFunction)

        requested_dt = int(kwargs["delta_time"])
        kwargs["delta_time"] = max(requested_dt, int(kwargs["yellow_time"]) + 1)

        raw_reward_fn = kwargs.get("reward_fn", "diff-waiting-time")
        if raw_reward_fn in (
            "diff_waiting_time_plus_fairness",
            "diff_waiting_time_plus_fairness_plus_switch",
            "diff_waiting_time_plus_fairness_plus_pressure",
        ):
            kwargs["reward_fn"] = "diff-waiting-time"

        resolved_route = route_file
        self._cd_tmpdir = None
        if self.countdown_enabled:
            resolved_route = self._ensure_countdown_vtype(route_file)

        super().__init__(net_file=resolved_net, route_file=resolved_route, **kwargs)
        self.delta_time = requested_dt
        self.reward_fn = raw_reward_fn

    def _ensure_countdown_vtype(self, route_file: str) -> str:
        """Ensure a car_cd vType (reduced start-up lag) exists in XML when countdown is enabled."""
        tree = ET.parse(route_file)
        root = tree.getroot()
        if root.find('./vType[@id="car_cd"]') is not None:
            return route_file
        base = root.find('./vType[@id="car"]') or root.find("vType")
        cd_elem = ET.Element("vType", dict(base.attrib) if base is not None else {"length": "4.5", "minGap": "2.5"})
        cd_elem.attrib["id"] = "car_cd"
        cd_elem.attrib["accel"] = f"{self.countdown_front_accel:.2f}"
        cd_elem.attrib["startupDelay"] = f"{self.countdown_front_startup_delay:.2f}"
        root.insert(0, cd_elem)
        self._cd_tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        out_path = Path(self._cd_tmpdir.name) / Path(route_file).name
        tree.write(out_path, encoding="utf-8", xml_declaration=True)
        return str(out_path)

    def close(self) -> None:
        """Close SUMO simulation and clean any temporary countdown route file."""
        if hasattr(self, "sumo"):
            super().close()
        if getattr(self, "_cd_tmpdir", None) is not None and getattr(self, "sumo", None) is None:
            self._cd_tmpdir.cleanup()
            self._cd_tmpdir = None

    def reset(self, seed: Optional[int] = None, **kwargs):
        """Reset simulation and attach SafeTrafficSignal controllers."""
        super(SumoEnvironment, self).reset(seed=seed, **kwargs)

        if self.episode != 0:
            self.close()
            self.save_csv(self.out_csv_name, self.episode)
        self.episode += 1
        self.metrics = []

        if seed is not None:
            self.sumo_seed = seed
        self._start_simulation()

        if isinstance(self.reward_fn, dict):
            self.traffic_signals = {
                ts: SafeTrafficSignal(
                    self, ts, self.delta_time, self.yellow_time, self.all_red_time,
                    self.min_green, self.max_green, self.begin_time, self.reward_fn[ts], self.sumo,
                    fairness_threshold_s=self.fairness_threshold_s,
                    fairness_weight=self.fairness_weight,
                    switch_penalty_weight=self.switch_penalty_weight,
                    pressure_weight=self.pressure_weight,
                )
                for ts in self.ts_ids
            }
        else:
            self.traffic_signals = {
                ts: SafeTrafficSignal(
                    self, ts, self.delta_time, self.yellow_time, self.all_red_time,
                    self.min_green, self.max_green, self.begin_time, self.reward_fn, self.sumo,
                    fairness_threshold_s=self.fairness_threshold_s,
                    fairness_weight=self.fairness_weight,
                    switch_penalty_weight=self.switch_penalty_weight,
                    pressure_weight=self.pressure_weight,
                )
                for ts in self.ts_ids
            }

        self.guard_override_count = 0
        self.guard_phase_in_lanes = {}
        self.guard_red_wait = {}
        if self.guard_max_red_wait > 0 and not self.fixed_ts:
            for ts_id, ts in self.traffic_signals.items():
                links = self.sumo.trafficlight.getControlledLinks(ts_id)
                phase_lanes: list[list[str]] = []
                for green_phase in ts.green_phases:
                    seen: list[str] = []
                    for link_idx, ch in enumerate(green_phase.state):
                        if ch not in ("G", "g"):
                            continue
                        for in_lane, _out, _via in links[link_idx]:
                            if in_lane not in seen:
                                seen.append(in_lane)
                    phase_lanes.append(seen)
                self.guard_phase_in_lanes[ts_id] = phase_lanes
                self.guard_red_wait[ts_id] = [0] * ts.num_green_phases

        self.vehicles = dict()
        self._step_lane_occ_cache.clear()
        self._veh_space_cache.clear()
        self._init_countdown_state()
        obs = self._compute_observations()
        if self.single_agent:
            return obs[self.ts_ids[0]], self._compute_info()
        return obs

    def _apply_actions(self, actions) -> None:
        """Apply chosen actions, enforcing the 90s anti-starvation guard if configured."""
        if self.guard_max_red_wait <= 0 or self.fixed_ts:
            super()._apply_actions(actions)
            return

        guarded = dict(actions)
        for ts_id, ts in self.traffic_signals.items():
            if ts.time_to_act:
                phase_lanes = self.guard_phase_in_lanes[ts_id]
                in_queues = [
                    sum(int(self.sumo.lane.getLastStepHaltingNumber(l)) for l in lanes)
                    for lanes in phase_lanes
                ]
                red_waits = self.guard_red_wait[ts_id]
                for p_idx in range(ts.num_green_phases):
                    if p_idx == ts.green_phase and ts.phase_state == "GREEN":
                        red_waits[p_idx] = 0
                    elif in_queues[p_idx] > 0:
                        red_waits[p_idx] += ts.delta_time
                    else:
                        red_waits[p_idx] = 0

                starved = [
                    (red_waits[p_idx], p_idx)
                    for p_idx in range(ts.num_green_phases)
                    if in_queues[p_idx] > 0 and red_waits[p_idx] >= self.guard_max_red_wait
                ]
                if starved:
                    forced_phase = max(starved)[1]
                    if forced_phase != int(guarded[ts_id]) and ts.phase_state == "GREEN" and ts.green_elapsed >= ts.min_green:
                        self.guard_override_count += 1
                    guarded[ts_id] = forced_phase

        super()._apply_actions(guarded)

    def _compute_rewards(self) -> dict[str, float]:
        """Compute per-signal rewards and optionally blend neighbour rewards (Stage C2)."""
        rewards = super()._compute_rewards()
        if self.neighbour_reward_weight <= 0.0 or not rewards:
            return rewards

        own_rewards = {ts_id: float(val) for ts_id, val in rewards.items()}
        corridor = list(getattr(self, "corridor_junction_ids", self.ts_ids))
        idx_map = {j_id: pos for pos, j_id in enumerate(corridor)}
        shared: dict[str, float] = {}
        for ts_id, own_r in own_rewards.items():
            pos = idx_map.get(ts_id)
            nbrs: list[str] = []
            if pos is not None:
                if pos > 0 and corridor[pos - 1] in own_rewards:
                    nbrs.append(corridor[pos - 1])
                if pos + 1 < len(corridor) and corridor[pos + 1] in own_rewards:
                    nbrs.append(corridor[pos + 1])
            nbr_mean = sum(own_rewards[n] for n in nbrs) / len(nbrs) if nbrs else 0.0
            nbr_bonus = self.neighbour_reward_weight * nbr_mean
            total_r = own_r + nbr_bonus
            self.rewards[ts_id] = total_r
            self.traffic_signals[ts_id].last_reward_parts["neighbour_reward"] = nbr_bonus
            self.traffic_signals[ts_id].last_reward_parts["total_reward"] = total_r
            shared[ts_id] = total_r
        return shared

    def get_spillback_stats(self) -> dict[str, Union[int, float]]:
        """Aggregate hard spillback triggers, blocks, cutoffs, and max downstream fullness."""
        triggers = 0
        cutoffs = 0
        denials = 0
        blocked_s = 0
        demand_blocked_s = 0
        over_thresh_s = 0
        max_full = 0.0
        for ts in self.traffic_signals.values():
            k = getattr(ts, "kernel", None)
            if k is None:
                continue
            triggers += int(k.spillback_triggers)
            cutoffs += int(k.spillback_cutoffs)
            denials += int(k.spillback_denials)
            blocked_s += int(k.spillback_blocked_s)
            demand_blocked_s += int(k.spillback_demand_blocked_s)
            over_thresh_s += int(k.spillback_over_thresh_s)
            if k.max_downstream_fullness > max_full:
                max_full = float(k.max_downstream_fullness)
        return {
            "spillback_triggers": triggers,
            "spillback_cutoffs": cutoffs,
            "spillback_denials": denials,
            "spillback_blocked_s": blocked_s,
            "spillback_demand_blocked_s": demand_blocked_s,
            "spillback_over_thresh_s": over_thresh_s,
            "max_downstream_fullness": round(max_full, 4),
        }

    def _init_countdown_state(self) -> None:
        """Initialize car_cd vehicle type and per-movement stopbar lane maps when countdown is active."""
        self._cd_lanes_by_ts_mov.clear()
        self._cd_lane_lengths.clear()
        self._prev_mov_green.clear()
        self._cd_tracked.clear()
        self._cd_eligible_by_ts_mov.clear()
        self.countdown_boosted_greens = 0
        self.countdown_boosted_vehicles_total = 0
        if not self.countdown_enabled:
            return

        vtypes = [v for v in self.sumo.vehicletype.getIDList() if not v.startswith("DEFAULT_")]
        base_vt = "car" if "car" in vtypes else (vtypes[0] if vtypes else "DEFAULT_VEHTYPE")
        self._cd_base_vtype = base_vt
        if "car_cd" not in vtypes:
            self.sumo.vehicletype.copy(base_vt, "car_cd")
        self.sumo.vehicletype.setAccel("car_cd", self.countdown_front_accel)

        n_mov = len(self.dual_ring_spec.movement_names)
        for ts_id, ts in self.traffic_signals.items():
            links = self.sumo.trafficlight.getControlledLinks(ts_id)
            mov_lanes: list[list[str]] = []
            for link_group in self.dual_ring_spec.link_groups:
                seen: list[str] = []
                for link_idx in link_group:
                    for in_lane, _out, _via in links[link_idx]:
                        if in_lane not in seen:
                            seen.append(in_lane)
                            if in_lane not in self._cd_lane_lengths:
                                self._cd_lane_lengths[in_lane] = float(self.sumo.lane.getLength(in_lane))
                mov_lanes.append(seen)
            self._cd_lanes_by_ts_mov[ts_id] = mov_lanes
            self._cd_eligible_by_ts_mov[ts_id] = [set() for _ in range(n_mov)]
            if ts.kernel is not None:
                self._prev_mov_green[ts_id] = [st == "GREEN" for st in ts.kernel.states]
            else:
                self._prev_mov_green[ts_id] = [False] * n_mov

    def record_dynamic_countdown_witnesses(
        self, ts_id: str, mov_idx: int, veh_ids: set[str] | list[str]
    ) -> None:
        """Record stopped front-queue vehicle IDs that saw a dynamic closing countdown on RED."""
        if self.countdown_enabled and self.dynamic_countdown_only and veh_ids:
            ts_lists = self._cd_eligible_by_ts_mov.get(ts_id)
            if ts_lists is not None:
                ts_lists[mov_idx].update(veh_ids)

    def clear_dynamic_countdown_witnesses(self, ts_id: str, mov_idx: int) -> None:
        """Clear pending dynamic countdown witnesses for a RED movement without an active display."""
        ts_lists = self._cd_eligible_by_ts_mov.get(ts_id)
        if ts_lists is not None:
            ts_lists[mov_idx].clear()

    def _apply_countdown_step(self) -> None:
        """Switch front k stopped queued vehicles per lane on newly GREEN movements to car_cd."""
        if not self.countdown_enabled:
            return

        if self._cd_tracked:
            active_ids = set(self.sumo.vehicle.getIDList())
            for vid, (origin_edge, orig_vt) in list(self._cd_tracked.items()):
                if vid not in active_ids:
                    del self._cd_tracked[vid]
                elif self.sumo.vehicle.getRoadID(vid) != origin_edge:
                    self.sumo.vehicle.setType(vid, orig_vt)
                    del self._cd_tracked[vid]

        for ts_id, ts in self.traffic_signals.items():
            if ts.kernel is None:
                continue
            prev_flags = self._prev_mov_green[ts_id]
            mov_lanes = self._cd_lanes_by_ts_mov[ts_id]
            for m_idx, m_state in enumerate(ts.kernel.states):
                is_green = m_state == "GREEN"
                if is_green and not prev_flags[m_idx]:
                    eligible = (
                        self._cd_eligible_by_ts_mov[ts_id][m_idx]
                        if self.dynamic_countdown_only
                        else None
                    )
                    green_boosted = 0
                    for lane_id in mov_lanes[m_idx]:
                        lane_len = self._cd_lane_lengths[lane_id]
                        edge_id = lane_id.rsplit("_", 1)[0]
                        vehs = list(self.sumo.lane.getLastStepVehicleIDs(lane_id))
                        boosted = 0
                        for vid in reversed(vehs):
                            dist_to_stop = lane_len - float(self.sumo.vehicle.getLanePosition(vid))
                            if dist_to_stop > self.countdown_zone_m:
                                break
                            if float(self.sumo.vehicle.getSpeed(vid)) < 1.5:
                                if eligible is not None and vid not in eligible:
                                    continue
                                if vid not in self._cd_tracked:
                                    orig_vt = self.sumo.vehicle.getTypeID(vid)
                                    if orig_vt != "car_cd":
                                        self.sumo.vehicle.setType(vid, "car_cd")
                                        self._cd_tracked[vid] = (edge_id, orig_vt)
                                boosted += 1
                                green_boosted += 1
                                if boosted >= self.countdown_front_vehicles:
                                    break
                    if green_boosted > 0:
                        self.countdown_boosted_greens += 1
                        self.countdown_boosted_vehicles_total += green_boosted
                    if eligible is not None:
                        eligible.clear()
                prev_flags[m_idx] = is_green

    def _sumo_step(self) -> None:
        """Finalize tick spillback telemetry, apply countdown launch if enabled, advance SUMO 1s."""
        self._apply_countdown_step()
        for ts in self.traffic_signals.values():
            if getattr(ts, "kernel", None) is not None:
                ts.kernel.finalize_sim_tick()
        super()._sumo_step()
        self._step_lane_occ_cache.clear()
        for ts in self.traffic_signals.values():
            if getattr(ts, "kernel", None) is not None:
                ts.kernel.clear_step_caches()
        if self.step_callback is not None:
            states = {ts: self.sumo.trafficlight.getRedYellowGreenState(ts) for ts in self.ts_ids}
            self.step_callback(self.sim_step, states)
