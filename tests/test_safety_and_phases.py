"""Safety, timing, and dual-ring simulation tests for the left-hand 3-junction network."""

import itertools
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
    check_dual_ring_trace_safety,
    check_right_vs_oncoming_straight,
    find_state_conflicts,
    load_config,
    load_dual_ring_spec,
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


def write_eb_only_routes(path: Path, n_cars: int = 35, spacing_s: float = 2.5) -> None:
    """Create eastbound-only traffic on J1 (leaving WB, NB, SB empty)."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" length="4.5" maxSpeed="13.89"/>',
        '    <route id="eb_only" edges="W_to_J1 J1_to_J2 J2_to_J3 J3_to_E"/>',
    ]
    for i in range(n_cars):
        lines.append(
            f'    <vehicle id="eb_{i:02d}" type="car" route="eb_only" depart="{i * spacing_s:.1f}" departLane="1"/>'
        )
    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _mask_to_state(mask: tuple[bool, ...], spec) -> str:
    chars = ["r"] * spec.num_links
    for active, links in zip(mask, spec.link_groups):
        if active:
            for k in links:
                chars[k] = "G"
    return "".join(chars)


class TestNetworkAndDualRingSafety(unittest.TestCase):
    """Verify network layout, all 256 dual-ring combinations, independent termination, and skip-empty rules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.net_file = ROOT / cls.cfg["network"]["net_file"]
        cls.foes = load_network_foes(cls.net_file)
        cls.timings = cls.cfg["signal_timings"]
        cls.spec = load_dual_ring_spec(cls.cfg)

    def test_network_left_hand_and_geometry(self) -> None:
        """Check lefthand=true, 3 junctions 500m apart, 3/2 lane counts, and 8/4/2/60 timings."""
        self.assertEqual(int(self.timings["min_green"]), 8)
        self.assertEqual(int(self.timings["yellow_time"]), 4)
        self.assertEqual(int(self.timings["all_red_time"]), 2)
        self.assertEqual(int(self.timings["max_green"]), 60)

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

        for ew_edge in ("W_to_J1", "J1_to_J2", "J2_to_J3", "J3_to_E"):
            edge = root.find(f'./edge[@id="{ew_edge}"]')
            self.assertEqual(len(edge.findall("lane")), self.cfg["network"]["main_road_lanes"])

        for ns_edge in ("N1_to_J1", "S1_to_J1", "N2_to_J2", "S2_to_J2", "N3_to_J3", "S3_to_J3"):
            edge = root.find(f'./edge[@id="{ns_edge}"]')
            self.assertEqual(len(edge.findall("lane")), self.cfg["network"]["cross_road_lanes"])

    def test_exhaustive_256_movement_combinations_safety(self) -> None:
        """Check ALL 2^8 movement combinations: exactly 17 legal (all-red, 8 singles, 8 pairs) and 239 rejected."""
        root = ET.parse(self.net_file).getroot()
        for j_id in self.cfg["network"]["junction_ids"]:
            tl = root.find(f'./tlLogic[@id="{j_id}"]')
            phases = tl.findall("phase")
            self.assertEqual(len(phases), 24)
            for phase in phases:
                state = phase.attrib["state"]
                self.assertEqual(find_state_conflicts(state, self.foes[j_id]), [])
                self.assertEqual(check_right_vs_oncoming_straight(state), [])

        expected_pairs = {
            ("EB_SL", "WB_SL"),
            ("EB_R", "WB_R"),
            ("EB_SL", "EB_R"),
            ("WB_SL", "WB_R"),
            ("NB_SL", "SB_SL"),
            ("NB_R", "SB_R"),
            ("NB_SL", "NB_R"),
            ("SB_SL", "SB_R"),
        }
        legal_count = 0
        illegal_count = 0
        for bits in itertools.product((False, True), repeat=8):
            state = _mask_to_state(bits, self.spec)
            active_names = tuple(
                self.spec.movement_names[i] for i, on in enumerate(bits) if on
            )
            barriers = {self.spec.barriers[i] for i, on in enumerate(bits) if on}
            is_legal = bits in self.spec.legal_masks

            foe_bad = find_state_conflicts(state, self.foes["J1"])
            rt_bad = check_right_vs_oncoming_straight(state)
            trace_bad = check_dual_ring_trace_safety(
                {"J1": [state]}, self.foes, self.timings, max_green_s=60, spec=self.spec
            )

            if len(active_names) == 0 or len(active_names) == 1:
                self.assertTrue(is_legal)
            elif len(active_names) == 2:
                pair_sorted = tuple(active_names)
                both_legal = (pair_sorted in expected_pairs) or ((pair_sorted[1], pair_sorted[0]) in expected_pairs)
                self.assertEqual(is_legal, both_legal)
            else:
                self.assertFalse(is_legal)

            if is_legal:
                legal_count += 1
                self.assertEqual(foe_bad, [], f"Legal state {active_names} has SUMO foes: {foe_bad}")
                self.assertEqual(rt_bad, [], f"Legal state {active_names} overlaps oncoming straight: {rt_bad}")
                self.assertLessEqual(len(barriers), 1)
                self.assertEqual(trace_bad, 0, f"Legal state {active_names} failed trace safety")
            else:
                illegal_count += 1
                self.assertGreater(trace_bad, 0, f"Illegal state {active_names} slipped past safety check!")
                # Every illegal combo fails either SUMO conflict check, right-vs-straight, or main+cross barrier.
                self.assertTrue(bool(foe_bad) or bool(rt_bad) or len(barriers) > 1 or len(active_names) > 2)

        self.assertEqual(legal_count, 17)
        self.assertEqual(illegal_count, 239)

    def test_negative_safety_detector_catches_timing_and_clearance_violations(self) -> None:
        """Confirm check_dual_ring_trace_safety catches short green, >max green, bad yellow, and clipped clearance."""
        eb_wb_sl = self.spec.pair_states[0]  # rrrGGGrrrrGGGr
        eb_wb_y = "rrryyyrrrryyyr"
        all_red = "r" * 14
        ns_sl = self.spec.pair_states[4]     # GGrrrrrGGrrrrr

        # 1) Green too short (7s < 8s min_green)
        short_g = [eb_wb_sl] * 7 + [eb_wb_y] * 4 + [all_red] * 2 + [ns_sl] * 8
        self.assertGreater(check_dual_ring_trace_safety({"J1": short_g}, self.foes, self.timings), 0)

        # 2) Green too long (61s > 60s max_green)
        long_g = [eb_wb_sl] * 61
        self.assertGreater(check_dual_ring_trace_safety({"J1": long_g}, self.foes, self.timings), 0)

        # 3) Yellow wrong length (3s != 4s)
        bad_y = [eb_wb_sl] * 8 + [eb_wb_y] * 3 + [all_red] * 2 + [ns_sl] * 8
        self.assertGreater(check_dual_ring_trace_safety({"J1": bad_y}, self.foes, self.timings), 0)

        # 4) Clipped all-red clearance before conflicting green (1s < 2s)
        short_clr = [eb_wb_sl] * 8 + [eb_wb_y] * 4 + [all_red] * 1 + [ns_sl] * 8
        self.assertGreater(check_dual_ring_trace_safety({"J1": short_clr}, self.foes, self.timings), 0)

        # 5) Valid exact 8s -> 4s yellow -> 2s all-red -> 8s cross passes with 0 violations
        valid = [eb_wb_sl] * 8 + [eb_wb_y] * 4 + [all_red] * 2 + [ns_sl] * 8
        self.assertEqual(check_dual_ring_trace_safety({"J1": valid}, self.foes, self.timings), 0)

    def test_base_sumo_rl_ignores_max_green(self) -> None:
        """Prove stock sumo-rl still ignores max_green so SafeSumoEnvironment enforcement is needed."""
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
                self.assertEqual(env.traffic_signals["J1"].green_phase, 0)
                self.assertGreater(
                    env.traffic_signals["J1"].time_since_last_phase_change,
                    self.timings["max_green"],
                )
            finally:
                env.close()

    def test_independent_side_termination_eb_continues_wb_ends_eb_right_joins(self) -> None:
        """Verify WB_SL clears (4s yellow + 2s r) while EB_SL stays continuously G and EB_R joins seamlessly."""
        with tempfile.TemporaryDirectory() as tmp:
            route_file = Path(tmp) / "test.rou.xml"
            write_test_routes(route_file)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}

            def record(_sim_step: float, states: dict[str, str]) -> None:
                for ts, st in states.items():
                    trace[ts].append(st)

            env = SafeSumoEnvironment(
                route_file=str(route_file),
                num_seconds=40,
                skip_empty_movements=False,
                step_callback=record,
                sumo_warnings=False,
                sumo_seed=42,
            )
            try:
                env.reset(seed=42)
                # Steps 0..1 (t=0..10s): P1 (EB_SL + WB_SL)
                for _ in range(2):
                    env.step({ts: 0 for ts in env.ts_ids})
                # Steps 2..4 (t=10..25s): switch to P3 (EB_SL + EB_R) -> WB_SL ends while EB_SL continues!
                for _ in range(3):
                    env.step({ts: 2 for ts in env.ts_ids})
                # Steps 5..7 (t=25..40s): switch to P2 (EB_R + WB_R) -> EB_SL ends while EB_R continues!
                for _ in range(3):
                    env.step({ts: 1 for ts in env.ts_ids})
            finally:
                env.close()

            j1 = trace["J1"]
            self.assertEqual(
                check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec),
                0,
            )
            # First 10s: EB_SL + WB_SL
            self.assertEqual(j1[:10], ["rrrGGGrrrrGGGr"] * 10)
            # Next 4s (t=10..14): WB_SL shows 'y', EB_SL stays 'G', EB_R stays 'r'
            self.assertEqual(j1[10:14], ["rrryyyrrrrGGGr"] * 4)
            # Next 2s (t=14..16): WB_SL shows 'r' clearance, EB_SL stays 'G', EB_R waits as 'r'
            self.assertEqual(j1[14:16], ["rrrrrrrrrrGGGr"] * 2)
            # t=16..25: EB_R joins -> all eastbound 'rrrrrrrrrrGGGG'!
            self.assertEqual(j1[16:25], ["rrrrrrrrrrGGGG"] * 9)
            # t=25..29: EB_SL shows 'y', EB_R stays 'G'!
            self.assertEqual(j1[25:29], ["rrrrrrrrrryyyG"] * 4)
            # t=29..31: EB_SL clears 'r', EB_R stays 'G', WB_R waits 'r'!
            self.assertEqual(j1[29:31], ["rrrrrrrrrrrrrG"] * 2)
            # t=31..40: WB_R joins -> EB_R + WB_R!
            self.assertEqual(j1[31:40], ["rrrrrrGrrrrrrG"] * 9)

    def test_safe_env_enforces_min_8s_and_max_60s_including_continued_side(self) -> None:
        """Hold P1 forever AND attempt rapid toggling; no movement exceeds 60s even across transitions."""
        with tempfile.TemporaryDirectory() as tmp:
            route_file = Path(tmp) / "test.rou.xml"
            write_test_routes(route_file)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}

            def record(_sim_step: float, states: dict[str, str]) -> None:
                for ts, st in states.items():
                    trace[ts].append(st)

            env = SafeSumoEnvironment(
                route_file=str(route_file),
                num_seconds=160,
                skip_empty_movements=False,
                step_callback=record,
                sumo_warnings=False,
                sumo_seed=7,
            )
            try:
                env.reset(seed=7)
                # Hold EB_SL+WB_SL past 60s -> forced off at 60s, then try keeping EB_SL via P3 at 55s in run 2!
                for step_idx in range(32):
                    action = 2 if step_idx in (22, 23, 24) else 0
                    env.step({ts: action for ts in env.ts_ids})
                self.assertEqual(
                    check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec),
                    0,
                )

                # Spam switching every 5s: min_green = 8s must protect every movement.
                for j in trace:
                    trace[j].clear()
                env.reset(seed=8)
                for step_idx in range(28):
                    action = (step_idx + 1) % 8
                    env.step({ts: action for ts in env.ts_ids})
                self.assertEqual(
                    check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec),
                    0,
                )
            finally:
                env.close()

    def test_skip_empty_movements_leaves_empty_approaches_red(self) -> None:
        """When only EB_SL carries traffic, WB_SL and all cross/right movements stay red (skipped)."""
        with tempfile.TemporaryDirectory() as tmp:
            route_file = Path(tmp) / "eb_only.rou.xml"
            write_eb_only_routes(route_file, n_cars=20, spacing_s=3.0)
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
                skip_empty_movements=True,
                step_callback=record,
                sumo_warnings=False,
                sumo_seed=42,
            )
            try:
                env.reset(seed=42)
                for _ in range(36):
                    env.step({ts: 0 for ts in env.ts_ids})
                self.assertEqual(
                    check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec),
                    0,
                )
                # Empty WB_SL (links 3,4,5) never turns green anywhere when WB is empty.
                for j_id, states in trace.items():
                    self.assertTrue(any(st[11] == "G" for st in states), f"{j_id} never served EB_SL")
                    self.assertTrue(all(st[4] == "r" for st in states), f"{j_id} needlessly lit empty WB_SL")
                self.assertGreater(arrived_total, 0)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
