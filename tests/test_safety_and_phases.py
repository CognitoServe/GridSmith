"""Phase 2 & 3 safety, timing, and simulation tests for the left-hand 3-junction network."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sumo_rl import SumoEnvironment

from envs.safe_env import (
    SafeSumoEnvironment,
    find_state_conflicts,
    load_config,
    load_network_foes,
)


def write_test_routes(path: Path) -> None:
    """Create a small route file with vehicles making straight, left, and right turns."""
    routes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<routes>
    <vType id="car" accel="2.6" decel="4.5" length="4.5" maxSpeed="13.89"/>

    <route id="ew_through" edges="W_to_J1 J1_to_J2 J2_to_J3 J3_to_E"/>
    <route id="we_through" edges="E_to_J3 J3_to_J2 J2_to_J1 J1_to_W"/>
    <route id="ew_left_j1" edges="W_to_J1 J1_to_N1"/>
    <route id="ew_right_j1" edges="W_to_J1 J1_to_S1"/>
    <route id="we_left_j2" edges="E_to_J3 J3_to_J2 J2_to_S2"/>
    <route id="we_right_j2" edges="E_to_J3 J3_to_J2 J2_to_N2"/>
    <route id="ns_straight_j1" edges="N1_to_J1 J1_to_S1"/>
    <route id="sn_straight_j2" edges="S2_to_J2 J2_to_N2"/>
    <route id="ns_right_j3" edges="N3_to_J3 J3_to_J2 J2_to_J1 J1_to_W"/>
    <route id="sn_left_j3" edges="S3_to_J3 J3_to_J2"/>

    <vehicle id="v01" type="car" route="ew_through" depart="0" departLane="1"/>
    <vehicle id="v02" type="car" route="we_through" depart="2" departLane="1"/>
    <vehicle id="v03" type="car" route="ew_left_j1" depart="4" departLane="0"/>
    <vehicle id="v04" type="car" route="ew_right_j1" depart="6" departLane="2"/>
    <vehicle id="v05" type="car" route="we_left_j2" depart="8" departLane="0"/>
    <vehicle id="v06" type="car" route="we_right_j2" depart="10" departLane="2"/>
    <vehicle id="v07" type="car" route="ns_straight_j1" depart="12" departLane="0"/>
    <vehicle id="v08" type="car" route="sn_straight_j2" depart="14" departLane="0"/>
    <vehicle id="v09" type="car" route="ns_right_j3" depart="16" departLane="1"/>
    <vehicle id="v10" type="car" route="sn_left_j3" depart="18" departLane="0"/>
    <vehicle id="v11" type="car" route="ew_through" depart="25" departLane="1"/>
    <vehicle id="v12" type="car" route="we_through" depart="30" departLane="1"/>
    <vehicle id="v13" type="car" route="ns_straight_j1" depart="35" departLane="0"/>
    <vehicle id="v14" type="car" route="ew_right_j1" depart="40" departLane="2"/>
</routes>
"""
    path.write_text(routes_xml, encoding="utf-8")


def classify_state(state: str) -> str:
    """Classify a SUMO signal string into GREEN, YELLOW, or ALL_RED."""
    if "y" in state:
        return "YELLOW"
    if "G" in state or "g" in state:
        return "GREEN"
    return "ALL_RED"


def extract_runs(states: list[str]) -> list[tuple[str, str, int]]:
    """Collapse per-second signal states into [(kind, state_str, duration_s), ...]."""
    runs: list[tuple[str, str, int]] = []
    for state in states:
        kind = classify_state(state)
        if runs and runs[-1][1] == state:
            prev_kind, prev_state, count = runs[-1]
            runs[-1] = (prev_kind, prev_state, count + 1)
        else:
            runs.append((kind, state, 1))
    return runs


def check_right_vs_oncoming_straight(net_file: Path, j_id: str, state: str) -> list[str]:
    """Verify no right-turn link is green alongside oncoming straight traffic."""
    tree = ET.parse(net_file)
    root = tree.getroot()
    conns = {
        int(c.attrib["linkIndex"]): c.attrib
        for c in root.findall(f'./connection[@tl="{j_id}"]')
    }
    opposite_straight = {
        6: (11, 12),   # E->N right vs W->E straight
        13: (4, 5),    # W->S right vs E->W straight
        2: (8,),       # S->E right vs N->S straight
        9: (1,),       # N->W right vs S->N straight
    }
    violations = []
    for right_idx, oncoming_indices in opposite_straight.items():
        assert conns[right_idx]["dir"] == "r"
        if state[right_idx] in ("G", "g"):
            for straight_idx in oncoming_indices:
                assert conns[straight_idx]["dir"] == "s"
                if state[straight_idx] in ("G", "g"):
                    violations.append(
                        f"{j_id}: right link {right_idx} green with oncoming straight {straight_idx}"
                    )
    return violations


class TestNetworkAndSafety(unittest.TestCase):
    """Verify network layout, conflict-free phases, clearance, and max_green."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.net_file = ROOT / cls.cfg["network"]["net_file"]
        cls.foes = load_network_foes(cls.net_file)
        cls.timings = cls.cfg["signal_timings"]

    def test_network_left_hand_and_geometry(self) -> None:
        """Check lefthand=true, 3 junctions ~500m apart, and 3/2 lane counts."""
        root = ET.parse(self.net_file).getroot()
        self.assertEqual(root.attrib.get("lefthand"), "true")

        loc = root.find("location")
        net_offset_x, net_offset_y = (float(v) for v in loc.attrib["netOffset"].split(","))
        positions = {}
        for j_id in self.cfg["network"]["junction_ids"]:
            j = root.find(f'./junction[@id="{j_id}"]')
            self.assertIsNotNone(j)
            self.assertEqual(j.attrib["type"], "traffic_light")
            positions[j_id] = (
                float(j.attrib["x"]) - net_offset_x,
                float(j.attrib["y"]) - net_offset_y,
            )

        self.assertAlmostEqual(positions["J2"][0] - positions["J1"][0], 500.0)
        self.assertAlmostEqual(positions["J3"][0] - positions["J2"][0], 500.0)
        self.assertAlmostEqual(positions["J1"][1], 0.0)
        self.assertAlmostEqual(positions["J2"][1], 0.0)
        self.assertAlmostEqual(positions["J3"][1], 0.0)

        for ew_edge in ("W_to_J1", "J1_to_J2", "J2_to_J3", "J3_to_E"):
            edge = root.find(f'./edge[@id="{ew_edge}"]')
            self.assertEqual(len(edge.findall("lane")), self.cfg["network"]["main_road_lanes"])

        for ns_edge in ("N1_to_J1", "S1_to_J1", "N2_to_J2", "S2_to_J2", "N3_to_J3", "S3_to_J3"):
            edge = root.find(f'./edge[@id="{ns_edge}"]')
            self.assertEqual(len(edge.findall("lane")), self.cfg["network"]["cross_road_lanes"])

    def test_static_phases_conflict_free_and_detector_works(self) -> None:
        """Check all 4 safe phases have 0 conflicts and detector catches bad states."""
        root = ET.parse(self.net_file).getroot()
        for j_id in self.cfg["network"]["junction_ids"]:
            tl = root.find(f'./tlLogic[@id="{j_id}"]')
            phases = tl.findall("phase")
            self.assertEqual(len(phases), 12)
            for phase in phases:
                state = phase.attrib["state"]
                self.assertEqual(find_state_conflicts(state, self.foes[j_id]), [])
                self.assertEqual(check_right_vs_oncoming_straight(self.net_file, j_id, state), [])

        # Confirm the conflict checker actually fails on an unsafe permissive state.
        unsafe_permissive = "rrrGGGgrrrGGGg"
        self.assertNotEqual(find_state_conflicts(unsafe_permissive, self.foes["J1"]), [])
        self.assertNotEqual(
            check_right_vs_oncoming_straight(self.net_file, "J1", unsafe_permissive), []
        )

    def test_base_sumo_rl_ignores_max_green(self) -> None:
        """Prove stock sumo-rl does not force a phase change after max_green."""
        steps_past_max = int(self.timings["max_green"]) // int(self.timings["delta_time"]) + 3
        sim_seconds = (steps_past_max + 2) * int(self.timings["delta_time"])
        with tempfile.TemporaryDirectory() as tmp:
            route_file = Path(tmp) / "test.rou.xml"
            write_test_routes(route_file)
            env = SumoEnvironment(
                net_file=str(self.net_file),
                route_file=str(route_file),
                num_seconds=sim_seconds,
                delta_time=self.timings["delta_time"],
                yellow_time=self.timings["yellow_time"],
                min_green=self.timings["min_green"],
                max_green=self.timings["max_green"],
                sumo_warnings=False,
                sumo_seed=42,
            )
            try:
                env.reset(seed=42)
                for _ in range(steps_past_max):
                    env.step({ts: 0 for ts in env.ts_ids})
                # Stock sumo-rl leaves J1 in phase 0 even past max_green.
                self.assertEqual(env.traffic_signals["J1"].green_phase, 0)
                self.assertGreater(
                    env.traffic_signals["J1"].time_since_last_phase_change,
                    self.timings["max_green"],
                )
            finally:
                env.close()

    def _assert_trace_safe(self, trace: dict[str, list[str]]) -> None:
        """Verify zero conflicts, exact yellow/all-red clearance, min_green, and max_green."""
        yellow_s = self.timings["yellow_time"]
        all_red_s = self.timings["all_red_time"]
        min_green_s = self.timings["min_green"]
        max_green_s = self.timings["max_green"]

        for j_id, states in trace.items():
            for sec_idx, state in enumerate(states):
                conflicts = find_state_conflicts(state, self.foes[j_id])
                self.assertEqual(conflicts, [], f"{j_id} t={sec_idx+1} conflict: {conflicts}")
                rt_bad = check_right_vs_oncoming_straight(self.net_file, j_id, state)
                self.assertEqual(rt_bad, [], f"{j_id} t={sec_idx+1}: {rt_bad}")

            runs = extract_runs(states)
            for idx, (kind, _state, dur) in enumerate(runs):
                is_last = idx == len(runs) - 1
                if kind == "GREEN":
                    self.assertLessEqual(
                        dur, max_green_s, f"{j_id} stayed green {dur}s > max_green {max_green_s}s"
                    )
                    if not is_last:
                        self.assertGreaterEqual(
                            dur, min_green_s, f"{j_id} switched after {dur}s < min_green {min_green_s}s"
                        )
                        self.assertEqual(
                            runs[idx + 1][0], "YELLOW", f"{j_id} did not show yellow after green"
                        )
                elif kind == "YELLOW" and not is_last:
                    self.assertEqual(dur, yellow_s, f"{j_id} yellow was {dur}s != {yellow_s}s")
                    self.assertEqual(
                        runs[idx + 1][0], "ALL_RED", f"{j_id} did not show all-red after yellow"
                    )
                elif kind == "ALL_RED" and not is_last:
                    self.assertEqual(dur, all_red_s, f"{j_id} all-red was {dur}s != {all_red_s}s")
                    self.assertEqual(
                        runs[idx + 1][0], "GREEN", f"{j_id} did not switch to green after all-red"
                    )

    def test_safe_env_enforces_max_green_and_min_green(self) -> None:
        """Hold action=0 (force switches at max_green) and spam switches (enforce min_green)."""
        max_green_s = int(self.timings["max_green"])
        cycle_step = max_green_s + int(self.timings["yellow_time"]) + int(self.timings["all_red_time"])
        # Run long enough for at least 2 forced max_green transitions (7+ state runs).
        hold_steps = (2 * cycle_step) // int(self.timings["delta_time"]) + 3
        hold_seconds = hold_steps * int(self.timings["delta_time"])

        with tempfile.TemporaryDirectory() as tmp:
            route_file = Path(tmp) / "test.rou.xml"
            write_test_routes(route_file)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}

            def record(_sim_step: float, states: dict[str, str]) -> None:
                for ts, st in states.items():
                    trace[ts].append(st)

            env = SafeSumoEnvironment(
                route_file=str(route_file),
                num_seconds=hold_seconds,
                step_callback=record,
                sumo_warnings=False,
                sumo_seed=7,
            )
            try:
                env.reset(seed=7)
                # Hold phase 0 every step: max_green MUST force phase transitions.
                for _ in range(hold_steps):
                    env.step({ts: 0 for ts in env.ts_ids})
                self._assert_trace_safe(trace)
                self.assertGreaterEqual(len(extract_runs(trace["J1"])), 7)

                # Now reset and try switching to a new phase every 5s: min_green MUST hold 15s.
                for j in trace:
                    trace[j].clear()
                env.reset(seed=8)
                for step_idx in range(24):
                    action = (step_idx + 1) % 4
                    env.step({ts: action for ts in env.ts_ids})
                self._assert_trace_safe(trace)
            finally:
                env.close()

    def test_short_sim_with_test_cars_passes_safety_checks(self) -> None:
        """Run 180s simulation with test cars across all turns and verify traffic flows safely."""
        with tempfile.TemporaryDirectory() as tmp:
            route_file = Path(tmp) / "test.rou.xml"
            write_test_routes(route_file)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            arrived_total = 0

            def record(_sim_step: float, states: dict[str, str]) -> None:
                nonlocal arrived_total
                for ts, st in states.items():
                    trace[ts].append(st)
                arrived_total += env.sumo.simulation.getArrivedNumber()

            env = SafeSumoEnvironment(
                route_file=str(route_file),
                num_seconds=180,
                step_callback=record,
                sumo_warnings=False,
                sumo_seed=42,
            )
            try:
                env.reset(seed=42)
                for step_idx in range(36):  # 36 * 5s = 180s
                    # Cycle through phases every ~20s so all approaches serve their test vehicles.
                    target = (step_idx // 4) % 4
                    env.step({ts: target for ts in env.ts_ids})
                self._assert_trace_safe(trace)
                self.assertGreater(arrived_total, 0, "Expected test vehicles to complete trips")
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
