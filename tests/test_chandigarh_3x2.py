"""Safety, left-hand rotated-geometry, adjacency, and live-SUMO tests for Chandigarh 3x2 grid."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")

from envs.grid_3x2_env import (
    GRID_NEIGHBOURS,
    MOVEMENT_INDEX,
    MOVEMENT_NAMES,
    PAIR_MOVEMENTS,
    RING_MOVEMENTS,
    ActuatedGridController,
    CoordinatedActuatedGridController,
    FixedTimeGridController,
    compute_webster_grid_plan,
    is_link_pair_conflicting,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)

ROOT = Path(__file__).resolve().parent.parent


class Chandigarh3x2SafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_grid_config()
        cls.net_file = ROOT / cls.cfg["network"]["net_file"]
        cls.j_ids = list(cls.cfg["network"]["junction_ids"])
        cls.specs = parse_grid_network_specs(cls.net_file, cls.j_ids)

    def test_all_six_junctions_dual_ring_pairs_conflict_free(self) -> None:
        """Every approved dual-ring pair has ZERO conflicting green links on all 6 junctions."""
        for j_id in self.j_ids:
            spec = self.specs[j_id]
            for m1_name, m2_name in PAIR_MOVEMENTS:
                m1, m2 = MOVEMENT_INDEX[m1_name], MOVEMENT_INDEX[m2_name]
                g_links = list(spec.mov_links[m1]) + list(spec.mov_links[m2])
                for i in range(len(g_links)):
                    for j in range(i + 1, len(g_links)):
                        self.assertFalse(
                            is_link_pair_conflicting(spec, g_links[i], g_links[j]),
                            f"CONFLICT at {j_id} pair ({m1_name}, {m2_name}): links {g_links[i]} & {g_links[j]}",
                        )

    def test_right_turn_never_allowed_with_oncoming_straight_rotated_lefthand(self) -> None:
        """Explicitly verify on rotated OSM geometry that EVERY right turn conflicts with oncoming straight."""
        opposed_pairs = [
            ("NW_R", "SE_SL"),
            ("SE_R", "NW_SL"),
            ("NE_R", "SW_SL"),
            ("SW_R", "NE_SL"),
        ]
        for j_id in self.j_ids:
            spec = self.specs[j_id]
            for r_name, opp_sl_name in opposed_pairs:
                r_idx = MOVEMENT_INDEX[r_name]
                opp_idx = MOVEMENT_INDEX[opp_sl_name]
                self.assertIn(
                    opp_idx,
                    spec.mov_foes[r_idx],
                    f"LEFT-HAND BUG at {j_id}: {r_name} MUST conflict with oncoming {opp_sl_name}!",
                )
                # Ensure no approved pair ever contains both
                for p1, p2 in PAIR_MOVEMENTS:
                    self.assertFalse(
                        {p1, p2} == {r_name, opp_sl_name},
                        f"Approved pair illegally mixes {r_name} and {opp_sl_name}!",
                    )
                # Ensure every single link of right turn is NOT paired with oncoming straight in safe_4p
                r_links = spec.mov_links[r_idx]
                s_links = spec.mov_links[opp_idx]
                self.assertTrue(len(r_links) >= 1 and len(s_links) >= 1)
                self.assertTrue(
                    any(is_link_pair_conflicting(spec, rl, sl) for rl in r_links for sl in s_links),
                    f"SUMO foes missing conflict between {r_name} and {opp_sl_name} at {j_id}!",
                )

    def test_grid_four_neighbour_adjacency_is_symmetric(self) -> None:
        """Check up-to-4-neighbour slots (NW<->SE, SW<->NE) are exact and symmetric."""
        opp = {"NW": "SE", "SE": "NW", "SW": "NE", "NE": "SW"}
        self.assertEqual(set(GRID_NEIGHBOURS.keys()), set(self.j_ids))
        for j_id, nmap in GRID_NEIGHBOURS.items():
            self.assertEqual(set(nmap.keys()), {"NW", "SE", "SW", "NE"})
            for slot, nbr in nmap.items():
                if nbr is not None:
                    self.assertEqual(GRID_NEIGHBOURS[nbr][opp[slot]], j_id)

    def test_live_sumo_controllers_zero_violations_collisions_teleports(self) -> None:
        """Run 300s uniform mixed traffic on Fixed-Time, Actuated, and Coordinated-Actuated: all 0s."""
        route_file = str(ROOT / "demand" / "chandigarh_3x2" / "uniform_test.rou.xml")
        greens, offsets, _ = compute_webster_grid_plan(self.cfg, "uniform")
        for label, ctrl in [
            ("fixed_time", FixedTimeGridController(self.specs, self.cfg, greens, offsets)),
            ("actuated", ActuatedGridController(self.specs, self.cfg)),
            ("coord_actuated", CoordinatedActuatedGridController(self.specs, self.cfg)),
        ]:
            res = run_grid_episode(
                route_file=route_file,
                seed=600017,
                controller=ctrl,
                cfg=self.cfg,
                specs=self.specs,
                warmup_s=60,
                total_s=300,
            )
            self.assertEqual(res["safety_violations"], 0, f"{label}: {res['violations_sample']}")
            self.assertEqual(res["collisions"], 0, f"{label} had collisions!")
            self.assertEqual(res["teleports"], 0, f"{label} had teleports!")
            self.assertIn("collisions", res)


if __name__ == "__main__":
    unittest.main()
