"""Unit and live-SUMO tests for Item 2d free-left slip lanes + 50% longer (150m) right-turn bay layout."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import actuated_dual_ring, scats
from baselines.run_baselines import evaluate_run, load_phase_state_map
from envs.safe_env import (
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
    load_network_spillback_lanes,
)
from network.build_slip_right_layout import (
    build_layout_network,
    translate_canonical_route_edges,
    translate_route_file,
)


class LayoutSlipRightTests(unittest.TestCase):
    """Verify slip-lane geometry, spillback group continuity, route translation, and 0-violation sim."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base_cfg = load_config()
        cls.net_path, cls.tll_path, cls.layout_cfg_path = build_layout_network(cls.base_cfg)
        cls.l_cfg = load_config(cls.layout_cfg_path)
        cls.spec = load_dual_ring_spec(cls.l_cfg)
        cls.foes = load_network_foes(cls.net_path)

    def test_geometry_slip_edges_and_extended_bay_lengths(self) -> None:
        """Network has 12 free-left slip edges, 150m right-turn bays, 500m spacing, and 10 links/tl."""
        self.assertEqual(self.spec.num_links, 10)
        net_root = ET.parse(self.net_path).getroot()
        edges = {e.attrib["id"]: e for e in net_root.findall("edge") if not e.attrib["id"].startswith(":")}
        slip_edges = [eid for eid in edges if eid.startswith("SLIP_")]
        self.assertEqual(len(slip_edges), 12)
        for j_id in self.l_cfg["network"]["junction_ids"]:
            for arm in ("W", "E", "N", "S"):
                bay_e = edges[f"{j_id}_{arm}_to_{j_id}"]
                lanes = bay_e.findall("lane")
                exp_lanes = 3 if arm in ("W", "E") else 2
                self.assertEqual(len(lanes), exp_lanes)
                # Center-to-center offset is 150 m; netconvert subtracts junction polygon radii (~21 m).
                self.assertGreater(float(lanes[-1].attrib["length"]), 120.0)
                self.assertLessEqual(float(lanes[-1].attrib["length"]), 150.0)

        # Verify J1 EB_SL spillback monitors all 3 split segments without counting right-turn pocket lane 2.
        sb = load_network_spillback_lanes(self.net_path, self.spec)
        eb_sb = sb["J1"][0][0]
        self.assertIn("J1_to_J1_E_0", eb_sb)
        self.assertIn("J1_E_to_J2_W_0", eb_sb)
        self.assertIn("J2_W_to_J2_0", eb_sb)
        self.assertNotIn("J2_W_to_J2_2", eb_sb)

    def test_route_translation_sends_left_turns_through_slip_only(self) -> None:
        """Left turns must divert through corner SLIP_* edges cleanly without touching J_k."""
        j_ids = list(self.l_cfg["network"]["junction_ids"])
        # EB left turn at J1 (W -> J1 -> N1)
        left_eb = translate_canonical_route_edges(["W_to_J1", "J1_to_N1"], j_ids)
        self.assertEqual(left_eb, ["W_to_J1_W", "SLIP_J1_WN", "J1_N_to_N1"])
        # WB straight at J2 then right at J1 (J2 -> J1 -> N1 is right turn, goes through J1)
        right_wb = translate_canonical_route_edges(["J2_to_J1", "J1_to_N1"], j_ids)
        self.assertIn("J1_E_to_J1", right_wb)
        self.assertIn("J1_to_J1_N", right_wb)

    def test_live_layout_actuated_and_scats_cd_zero_violations(self) -> None:
        """Actuated DR and SCATS (Countdown) stay 0-violation and complete cleanly on layout routes."""
        j_ids = list(self.l_cfg["network"]["junction_ids"])
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            r_out = tmp / "m501_slip.rou.xml"
            n_veh = translate_route_file(ROOT / "demand" / "val" / "morning_seed501.rou.xml", r_out, j_ids)
            self.assertGreater(n_veh, 2500)
            for mod, cd in ((actuated_dual_ring, False), (scats, True)):
                trace = {j: [] for j in j_ids}
                mod.run_episode(
                    route_file=str(r_out),
                    seed=501,
                    total_seconds=220,
                    step_callback=lambda _t, st, tr=trace: [tr[j].append(v) for j, v in st.items()],
                    tripinfo_file=str(tmp / f"{mod.__name__}.xml"),
                    config_path=self.layout_cfg_path,
                    scenario="morning",
                    countdown_enabled=cd,
                )
                self.assertEqual(
                    check_dual_ring_trace_safety(
                        trace,
                        self.foes,
                        self.l_cfg["signal_timings"],
                        spec=self.spec,
                        allow_initial_mid_cycle=(mod == scats),
                    ),
                    0,
                )

    def test_evaluate_run_supports_layout_config_and_recorder_finalize(self) -> None:
        """evaluate_run + DualRingRunRecorder.finalize work cleanly on the 10-link layout config."""
        j_ids = list(self.l_cfg["network"]["junction_ids"])
        phase_map = load_phase_state_map(self.tll_path, j_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            translate_route_file(
                ROOT / "demand" / "val" / "offpeak_seed501.rou.xml",
                tmp / "offpeak_seed501.rou.xml",
                j_ids,
            )
            row, _ = evaluate_run(
                "actuated_dual_ring",
                "offpeak",
                501,
                int(self.l_cfg["signal_timings"]["max_green"]),
                self.l_cfg,
                self.foes,
                phase_map=phase_map,
                route_dir=tmp,
                config_path=self.layout_cfg_path,
            )
            self.assertEqual(int(row["safety_violations"]), 0)
            self.assertEqual(int(row["teleports"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
