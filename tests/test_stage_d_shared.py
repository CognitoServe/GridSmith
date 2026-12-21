"""Unit tests for parameter-shared 6-junction Stage D environment & DualHead policy."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from agents.train_stage_d_shared import DualHeadActorCriticPolicy
from envs.grid_3x2_env import GRID_NEIGHBOURS, load_grid_config, parse_grid_network_specs
from envs.stage_d_shared_env import (
    NBR_DIRS,
    SHARED_ACT_DIM,
    SHARED_OBS_DIM,
    _SharedGridSim,
    decode_shared_actions,
)

ROOT = Path(__file__).resolve().parent.parent


class TestStageDShared(unittest.TestCase):
    def test_decode_shared_actions_bounds(self) -> None:
        j_ids = ["D1", "D2", "D3", "U1", "U2", "U3"]
        base_plan = {
            "cycle_s": 90.0,
            "coord_strength": 0.65,
            "offsets_by_j": {"D1": 0.0, "D2": 60.0, "D3": 30.0, "U1": 0.0, "U2": 60.0, "U3": 30.0},
            "splits_by_j": {j: {m: 22 for m in ("NW_SL", "SE_SL", "NW_R", "SE_R", "NE_SL", "SW_SL", "NE_R", "SW_R")} for j in j_ids},
        }
        rng = np.random.default_rng(7)
        for _ in range(10):
            act = rng.uniform(-1.5, 1.5, size=(6, SHARED_ACT_DIM)).astype(np.float32)
            dec = decode_shared_actions(act, j_ids, base_plan, min_g=8, max_g=60)
            self.assertGreaterEqual(dec["cycle_s"], 56.0)
            self.assertLessEqual(dec["cycle_s"], 150.0)
            self.assertEqual(dec["offsets_by_j"]["D1"], 0.0)
            self.assertGreaterEqual(dec["coord_strength"], 0.0)
            self.assertLessEqual(dec["coord_strength"], 1.0)
            for j in j_ids:
                self.assertIn(dec["max_gap_by_j"][j], (2.0, 3.0, 4.0))
                for c in dec["mov_max_greens_by_j"][j]:
                    self.assertGreaterEqual(c, 8)
                    self.assertLessEqual(c, 60)

    def test_dual_head_policy_shapes(self) -> None:
        obs_sp = spaces.Box(low=-2.5, high=2.5, shape=(SHARED_OBS_DIM,), dtype=np.float32)
        act_sp = spaces.Box(low=-1.0, high=1.0, shape=(SHARED_ACT_DIM,), dtype=np.float32)
        pol = DualHeadActorCriticPolicy(obs_sp, act_sp, lambda _: 3e-4, net_arch=[64, 64])
        obs = torch.zeros((6, SHARED_OBS_DIM), dtype=torch.float32)
        obs[:3, 48] = 1.0  # D1-D3 Dakshin
        obs[3:, 49] = 1.0  # U1-U3 Udyog
        acts, vals, lp = pol.forward(obs, deterministic=True)
        self.assertEqual(acts.shape, (6, SHARED_ACT_DIM))
        self.assertEqual(vals.shape, (6, 1))
        self.assertEqual(lp.shape, (6,))
        ev, elp, ent = pol.evaluate_actions(obs, acts)
        self.assertEqual(ev.shape, (6, 1))
        self.assertEqual(elp.shape, (6,))
        self.assertEqual(ent.shape, (6,))

    def test_shared_sim_obs_mask_and_comm_drop(self) -> None:
        cfg = load_grid_config()
        sim = _SharedGridSim(cfg, worker_id=0, train_seed_start=720999, num_seconds=260, warmup_s=60)
        try:
            obs = sim.reset()
            self.assertEqual(obs.shape, (6, SHARED_OBS_DIM))
            self.assertTrue(np.all(np.isfinite(obs)))
            # Verify road-type id and neighbour masks match GRID_NEIGHBOURS
            for ji, j in enumerate(sim.j_ids):
                self.assertEqual(float(obs[ji, 48]), 1.0 if j.startswith("D") else 0.0)
                self.assertEqual(float(obs[ji, 49]), 0.0 if j.startswith("D") else 1.0)
                for di, d in enumerate(NBR_DIRS):
                    base = 51 + di * 11
                    expected = 1.0 if GRID_NEIGHBOURS[j][d] is not None else 0.0
                    self.assertEqual(float(obs[ji, base]), expected, f"Mask mismatch at {j} dir {d}")
                    if expected == 0.0:
                        self.assertTrue(np.all(obs[ji, base:base + 11] == 0.0))

            # Verify comm_drop zeroes D2's slots AND D2's slot inside D1, D3, U2
            import traci
            bp = sim.ctrl.last_base_plan
            obs_drop = sim.tracker.build_shared_obs(
                traci, sim.ctrl, sim.vsc, sim.last_cycle_s, sim.last_cs, bp,
                {j: 0 for j in sim.j_ids}, comm_drop_junctions={"D2"},
            )
            d2_i = sim.j_ids.index("D2")
            self.assertTrue(np.all(obs_drop[d2_i, 51:51 + 44] == 0.0))
            d1_i = sim.j_ids.index("D1")
            self.assertTrue(np.all(obs_drop[d1_i, 51 + 1 * 11:51 + 2 * 11] == 0.0))  # D1 SE slot -> D2

            # Take 2 cycle steps cleanly with zero safety violations
            for _ in range(2):
                obs, rews, done, info = sim.step(np.zeros((6, SHARED_ACT_DIM), dtype=np.float32))
                self.assertEqual(obs.shape, (6, SHARED_OBS_DIM))
                self.assertEqual(rews.shape, (6,))
                self.assertTrue(np.all(np.isfinite(rews)))
                self.assertEqual(info["violations"], 0)
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
