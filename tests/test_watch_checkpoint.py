"""Tests for agents/watch_checkpoint.py wait-time colors, path resolution, and headless execution."""

import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from agents.watch_checkpoint import (
    color_for_wait_time,
    infer_exp_from_path_or_model,
    resolve_model_path,
    resolve_route_file,
    watch,
)
from envs.safe_env import load_config


class TestWatchCheckpoint(unittest.TestCase):
    """Verify wait-time color mapping, checkpoint/route lookup, and short headless replay."""

    def test_color_for_wait_time_ramp(self) -> None:
        self.assertEqual(color_for_wait_time(0.0), (46, 204, 113, 255))
        r30, g30, b30, a30 = color_for_wait_time(30.0)
        self.assertEqual((r30, g30, b30, a30), (241, 196, 15, 255))
        r90, g90, b90, a90 = color_for_wait_time(90.0)
        self.assertEqual((r90, g90, b90, a90), (220, 20, 60, 255))
        self.assertEqual(color_for_wait_time(200.0), (220, 20, 60, 255))

    def test_resolve_model_and_route_paths(self) -> None:
        cfg = load_config()
        exp, ckpt_path = resolve_model_path(cfg, controller="exp_c", checkpoint="300000", model_arg=None)
        self.assertEqual(exp, "exp_c")
        self.assertEqual(ckpt_path.name, "ckpt_300000.zip")

        inferred = infer_exp_from_path_or_model(ROOT / "results" / "stage_a" / "best_stage_a_ppo.zip", cfg)
        self.assertEqual(inferred, "stage_a")

        with tempfile.TemporaryDirectory() as tmp:
            route_test, src_test = resolve_route_file(cfg, "morning", 42, Path(tmp))
            self.assertEqual(src_test, "test demand")
            self.assertTrue(route_test.exists())

            route_val, src_val = resolve_route_file(cfg, "evening", 501, Path(tmp))
            self.assertEqual(src_val, "validation demand")
            self.assertTrue(route_val.exists())

    def test_watch_headless_smoke_actuated_dual_ring_and_max_pressure(self) -> None:
        stats_act = watch(controller="actuated_dual_ring", scenario="offpeak", seed=501, seconds=60, delay_ms=0, use_gui=False)
        self.assertGreater(stats_act["steps"], 0)
        self.assertEqual(stats_act["teleports"], 0)

        stats_mp = watch(controller="max_pressure", scenario="offpeak", seed=501, seconds=60, delay_ms=0, use_gui=False)
        self.assertGreater(stats_mp["steps"], 0)
        self.assertEqual(stats_mp["teleports"], 0)


if __name__ == "__main__":
    unittest.main()
