"""Automated test per authorised roundabout safety rule in envs/roundabout_rules.md."""

from __future__ import annotations

import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import traci

from agents.run_v5_pilot import generate_d2_pilot_route
from envs.roundabout_env import (
    ADJACENT_FOES,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutKernel,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
    run_roundabout_episode,
)

ROOT = Path(__file__).resolve().parent.parent
PILOT_NET = ROOT / "network" / "roundabout_pilot" / "d2_pilot.net.xml"
PILOT_META = ROOT / "network" / "roundabout_pilot" / "d2_pilot_meta.json"


class TestRoundaboutRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = parse_roundabout_specs(PILOT_NET, PILOT_META)
        cls.spec = cls.specs["D2"]

    def test_circulating_lanes_have_no_traffic_light(self) -> None:
        root = ET.parse(PILOT_NET).getroot()
        for c in root.findall("./connection[@tl]"):
            self.assertNotIn("_ring_", c.attrib["from"], f"Ring edge controlled by TLS: {c.attrib}")
        for j in root.findall("junction"):
            jid = j.attrib["id"]
            if "_r_" in jid and not jid.startswith(":"):
                self.assertEqual(j.attrib["type"], "priority")

    def test_clockwise_lefthand_ring_topology(self) -> None:
        expected = {"D2_ring_NW_NE", "D2_ring_NE_SE", "D2_ring_SE_SW", "D2_ring_SW_NW"}
        self.assertEqual(set(self.spec.all_ring_edges), expected)

    def test_entering_vehicles_give_way_to_circulating(self) -> None:
        root = ET.parse(PILOT_NET).getroot()
        for c in root.findall("connection"):
            if c.attrib.get("from", "").startswith("D2_in_") and "_ring_" in c.attrib.get("to", ""):
                self.assertEqual(c.attrib.get("state"), "m", f"Entry should yield ('m'): {c.attrib}")
            if "_ring_" in c.attrib.get("from", "") and "_ring_" in c.attrib.get("to", ""):
                self.assertEqual(c.attrib.get("state"), "M", f"Ring should have priority ('M'): {c.attrib}")

    def test_yellow_4s_and_all_red_2s_enforced(self) -> None:
        k = RoundaboutKernel(self.spec, yellow_time=4, all_red_time=2, min_green=8, max_green=60, ring_full_enabled=False)
        aud = RoundaboutSafetyAuditor(self.specs, 4, 2, 8, 60)
        t = 0
        # Open NW (0) for 9 ticks, then switch to NE (2)
        for _ in range(9):
            aud.check_tick(t, {"D2": k.step_second(None, frozenset((0,)), {})}); t += 1
        self.assertEqual(k.states[0], "GREEN")
        for _ in range(8):
            aud.check_tick(t, {"D2": k.step_second(None, frozenset((2,)), {})}); t += 1
        self.assertEqual(aud.violations, [])
        self.assertEqual(k.states[2], "GREEN")

    def test_min_green_8s_enforced(self) -> None:
        k = RoundaboutKernel(self.spec, yellow_time=4, all_red_time=2, min_green=8, max_green=60, ring_full_enabled=False)
        aud = RoundaboutSafetyAuditor(self.specs, 4, 2, 8, 60)
        # Immediately request NE after turning NW green -> NW must hold at least 8 ticks!
        aud.check_tick(0, {"D2": k.step_second(None, frozenset((0,)), {})})
        for t in range(1, 12):
            aud.check_tick(t, {"D2": k.step_second(None, frozenset((2,)), {})})
        self.assertEqual(aud.violations, [])

    def test_max_green_60s_enforced(self) -> None:
        k = RoundaboutKernel(self.spec, yellow_time=4, all_red_time=2, min_green=8, max_green=60, ring_full_enabled=False)
        aud = RoundaboutSafetyAuditor(self.specs, 4, 2, 8, 60)
        for t in range(61):
            aud.check_tick(t, {"D2": k.step_second(None, frozenset((0,)), {})})
        self.assertEqual(aud.violations, [])
        self.assertEqual(k.states[0], "YELLOW")

    def test_no_adjacent_entries_ever_green_together(self) -> None:
        k = RoundaboutKernel(self.spec, yellow_time=4, all_red_time=2, min_green=8, max_green=60, ring_full_enabled=False)
        aud = RoundaboutSafetyAuditor(self.specs, 4, 2, 8, 60)
        # Request ALL 4 entries simultaneously -> kernel must refuse adjacent pairs!
        for t in range(25):
            tm = k.step_second(None, frozenset((0, 1, 2, 3)), {})
            aud.check_tick(t, {"D2": tm})
            active = [i for i in range(4) if k.states[i] in ("GREEN", "YELLOW")]
            for a in active:
                for b in active:
                    self.assertNotIn(b, ADJACENT_FOES[a])
        self.assertEqual(aud.violations, [])

    def test_skip_empty_entry(self) -> None:
        ctrl = ActuatedRoundaboutController(self.specs, recall_mode="off")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            rp = Path(td) / "empty.rou.xml"
            generate_d2_pilot_route(rp, seed=1100013, duration_s=60, nw_vph=0, se_vph=0, ne_vph=0, sw_vph=0)
            res = run_roundabout_episode(PILOT_NET, rp, 1100013, ctrl, self.specs, warmup_s=0, total_s=60)
            self.assertEqual(res["switches_per_hour"], 0.0)
            self.assertEqual(res["safety_violations"], 0)

    def test_ring_full_gate_blocks_and_cuts_after_min_green(self) -> None:
        k = RoundaboutKernel(self.spec, ring_full_enabled=True, ring_full_threshold=0.80)
        # Simulate ring segment ahead being >80% full via tiny mock SUMO
        class _MockLane:
            def getLastStepVehicleIDs(self, lid):
                return ["v1", "v2"] if "_ring_NW_NE" in lid else []
        class _MockVeh:
            def getLength(self, _): return 25.0
            def getMinGap(self, _): return 20.0
            def getRoute(self, _): return []
        class _MockSumo:
            lane = _MockLane()
            vehicle = _MockVeh()
        ms = _MockSumo()
        self.assertTrue(k.is_ring_full_blocked(ms, 0, {}))
        k.step_second(ms, frozenset((0,)), {})
        self.assertEqual(k.states[0], "RED")
        self.assertGreater(k.ring_full_skips, 0)

    def test_cross_fairness_guard_stops_coord_yield(self) -> None:
        ctrl = ActuatedRoundaboutController(self.specs, cross_fairness_wait_s=90.0)
        ctrl.apply_tuner_params(cycle_s=90.0, coord_strength=0.8, offsets_by_j={"D2": 0.0})
        ctrl.coord_ref_time = 0.0
        spec = self.specs["D2"]

        class _MockLane:
            def __init__(self, spec_):
                self.ne_lanes = set(spec_.approach_lanes["NE"])
            def getLastStepVehicleIDs(self, lid):
                return ["v_cross"] if lid in self.ne_lanes else []
        class _MockVeh:
            def __init__(self, wait_s): self.wait_s = wait_s
            def getAccumulatedWaitingTime(self, _): return self.wait_s
        class _MockSumo:
            def __init__(self, wait_s):
                self.lane = _MockLane(spec)
                self.vehicle = _MockVeh(wait_s)

        # Force MAIN call present so _coord_yield_cross would normally cut CROSS
        ctrl._has_call = lambda sumo, j, i, vsc: (i == 0)
        self.assertTrue(ctrl._coord_yield_cross(_MockSumo(30.0), "D2", {}))
        self.assertEqual(ctrl.fairness_overrides, 0)
        # Once any CROSS vehicle exceeds 90 s wait, coordination yield MUST be suppressed
        self.assertFalse(ctrl._coord_yield_cross(_MockSumo(95.0), "D2", {}))
        self.assertEqual(ctrl.fairness_overrides, 1)

    def test_fixed_time_and_adaptive_share_identical_transition_kernel(self) -> None:
        ft = FixedTimeRoundaboutController(self.specs, {"D2": (20, 12)})
        ad = ActuatedRoundaboutController(self.specs)
        self.assertIs(type(ft.kernels["D2"]), type(ad.kernels["D2"]))
        self.assertIs(type(ft.kernels["D2"]), RoundaboutKernel)
        self.assertEqual(ft.kernels["D2"].yellow_time, ad.kernels["D2"].yellow_time)
        self.assertEqual(ft.kernels["D2"].all_red_time, ad.kernels["D2"].all_red_time)
        self.assertEqual(ft.kernels["D2"].min_green, ad.kernels["D2"].min_green)
        self.assertEqual(ft.kernels["D2"].max_green, ad.kernels["D2"].max_green)
        self.assertEqual(ft.kernels["D2"].ring_full_threshold, ad.kernels["D2"].ring_full_threshold)

    def test_d2_pilot_live_zero_violations_collisions_teleports(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            rp = Path(td) / "pilot_live.rou.xml"
            generate_d2_pilot_route(rp, seed=1100013, duration_s=360, nw_vph=700, se_vph=400, ne_vph=200, sw_vph=200)
            for ctrl in (
                FixedTimeRoundaboutController(self.specs, {"D2": (24, 16)}),
                ActuatedRoundaboutController(self.specs, green_extension_s=2.0, max_gap_s=3.0),
            ):
                r = run_roundabout_episode(PILOT_NET, rp, 1100013, ctrl, self.specs, warmup_s=60, total_s=360)
                self.assertEqual(r["safety_violations"], 0)
                self.assertEqual(r["collisions"], 0)
                self.assertEqual(r["teleports"], 0)


if __name__ == "__main__":
    unittest.main()
