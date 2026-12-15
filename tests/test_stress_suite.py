"""Unit and integration tests for Item 2c corridor stress route generation and lane-blockage hook."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.actuated_dual_ring import ActuatedDualRingController
from baselines.run_baselines import DualRingRunRecorder, load_phase_state_map
from baselines.run_stress_suite import _resolve_qualified_c1_models, build_surge_route_file, prepare_stress_routes
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)


class StressSuiteTests(unittest.TestCase):
    """Verify stress-test route generation and runtime lane-blockage incident hooks stay safe."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.foes = load_network_foes(ROOT / cls.cfg["network"]["net_file"])
        cls.spec = load_dual_ring_spec(cls.cfg)
        tll_file = ROOT / cls.cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
        cls.phase_map = load_phase_state_map(tll_file, list(cls.cfg["network"]["junction_ids"]))

    def test_stress_route_builders_and_surge_window(self) -> None:
        """Verify 15m surge appends EB arrivals only in [1200, 2100) sorted by depart time."""
        base_route = ROOT / "demand" / "val" / "morning_seed501.rou.xml"
        base_root = ET.parse(base_route).getroot()
        base_n = len(base_root.findall("vehicle"))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_p = Path(tmpdir) / "surge_test.rou.xml"
            added = build_surge_route_file(base_route, self.cfg, 501, out_p, 750.0, 1200, 2100)
            self.assertGreater(added, 120)
            new_root = ET.parse(out_p).getroot()
            vehs = new_root.findall("vehicle")
            self.assertEqual(len(vehs), base_n + added)
            departs = [float(v.attrib["depart"]) for v in vehs]
            self.assertEqual(departs, sorted(departs))
            surge_vehs = [v for v in vehs if v.attrib["id"].startswith("surge_eb_")]
            self.assertTrue(all(1200.0 <= float(v.attrib["depart"]) < 2100.0 for v in surge_vehs))
        c1_models = _resolve_qualified_c1_models(self.cfg)
        self.assertEqual([s for s, _ in c1_models], [1000, 2000])

    def test_lane_blocked_incident_hook_toggles_cleanly_with_zero_violations(self) -> None:
        """Recorder blocked_lane hook disallows lane at block_start_s, restores at block_end_s, 0 violations."""
        val_route = str(ROOT / "demand" / "val" / "morning_seed501.rou.xml")
        bn_cfg = {"blocked_lane": "J1_to_J2_1", "block_start_s": 60, "block_end_s": 140}
        recorder = DualRingRunRecorder(
            cfg=self.cfg,
            controller_name="actuated_dual_ring",
            scenario="morning",
            seed=501,
            warmup_s=30,
            total_s=180,
            min_green_s=int(self.cfg["signal_timings"]["min_green"]),
            max_green_s=int(self.cfg["signal_timings"]["max_green"]),
            decision_step_s=1,
            phase_map=self.phase_map,
            bottleneck_cfg=bn_cfg,
        )
        env = SafeSumoEnvironment(
            route_file=val_route,
            num_seconds=180,
            delta_time=1,
            fixed_ts=False,
            single_agent=False,
            observation_class=NullObservationFunction,
            reward_fn=lambda _ts: 0.0,
            skip_empty_movements=True,
            step_callback=recorder.on_step,
            sumo_warnings=False,
            sumo_seed=501,
        )
        seen_disallowed_during = []
        seen_disallowed_after = []
        try:
            env.reset(seed=501)
            recorder.attach(env)
            ctrl = ActuatedDualRingController(env, self.cfg)
            for t in range(180):
                _, _, done, _ = env.step(ctrl.select_actions())
                if t == 100:
                    seen_disallowed_during.append(env.sumo.lane.getDisallowed("J1_to_J2_1"))
                elif t == 160:
                    seen_disallowed_after.append(env.sumo.lane.getDisallowed("J1_to_J2_1"))
                if done["__all__"]:
                    break
        finally:
            env.close()

        self.assertIn("passenger", seen_disallowed_during[0])
        self.assertEqual(tuple(seen_disallowed_after[0]), ())
        self.assertEqual(
            check_dual_ring_trace_safety(
                recorder.trace, self.foes, self.cfg["signal_timings"], spec=self.spec
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
