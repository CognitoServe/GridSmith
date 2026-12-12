"""Tests for Phase 6/7 seed separation, phase telemetry, fairness reward, and 90s guard."""

import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

from agents.eval_stage_a import (
    PHASE_SHORT,
    load_phase_state_map,
    select_best_checkpoint,
    summarize_junction_metrics,
    validate_seed_separation,
)
from envs.safe_env import SafeSumoEnvironment, load_config


class TestStageAPipeline(unittest.TestCase):
    """Verify seed separation, strict 0-teleport selection, fairness reward, and hard guard."""

    def test_seed_sets_are_disjoint(self) -> None:
        cfg = load_config()
        for exp in ("stage_a", "exp_a", "exp_b"):
            val_seeds, test_seeds = validate_seed_separation(cfg, exp_name=exp)
            train_start = int(cfg["training"][exp]["train_seed_start"])
            self.assertEqual(len(val_seeds), 5)
            self.assertEqual(len(test_seeds), 5)
            self.assertEqual(set(val_seeds) & set(test_seeds), set())
            self.assertLess(max(test_seeds), train_start)
            self.assertLess(max(val_seeds), train_start)

    def test_phase_telemetry_counts_and_truncation(self) -> None:
        cfg = load_config()
        j_ids = list(cfg["network"]["junction_ids"])
        tll_file = ROOT / cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
        phase_map = load_phase_state_map(tll_file, j_ids)

        inv = {j: {p: s for s, p in phase_map[j].items()} for j in j_ids}
        all_red = "r" * len(inv["J1"]["P1"])
        yellow = "y" * len(inv["J1"]["P1"])

        trace = {j: [inv[j]["P1"]] * 5 + [inv[j]["P2"]] * 15 + [yellow] * 4 + [all_red] * 2 + [inv[j]["P3"]] * 10 for j in j_ids}
        veh_wait = {"J1": {"carA": 42, "carB": 11}, "J2": {"carC": 19}, "J3": {}}

        rows = summarize_junction_metrics(trace, veh_wait, phase_map, j_ids, warmup_s=5, scenario="morning", seed=501)
        by_jp = {(r["junction_id"], r["phase"]): r for r in rows}

        self.assertEqual(len(rows), len(j_ids) * len(PHASE_SHORT))
        self.assertEqual(by_jp[("J1", "P2")]["picks"], 1)
        self.assertEqual(by_jp[("J1", "P2")]["avg_green_s"], 15.0)
        self.assertEqual(by_jp[("J1", "P3")]["picks"], 1)
        self.assertTrue(by_jp[("J1", "P3")]["avg_green_s"] != by_jp[("J1", "P3")]["avg_green_s"])
        self.assertEqual(by_jp[("J1", "P1")]["junction_max_wait_s"], 42.0)
        self.assertEqual(by_jp[("J3", "P1")]["junction_max_wait_s"], 0.0)

    def test_strict_zero_teleport_checkpoint_selection(self) -> None:
        df_with_zero = pd.DataFrame(
            [
                {"checkpoint": "ckpt_050000", "step": 50000, "safety_violations_sum": 0, "teleports_sum": 3, "avg_waiting_time_s_mean": 40.0, "avg_travel_time_s_mean": 150.0, "max_waiting_time_s_mean": 400.0},
                {"checkpoint": "ckpt_100000", "step": 100000, "safety_violations_sum": 0, "teleports_sum": 0, "avg_waiting_time_s_mean": 48.0, "avg_travel_time_s_mean": 158.0, "max_waiting_time_s_mean": 210.0},
            ]
        )
        best, _ = select_best_checkpoint(df_with_zero)
        self.assertIsNotNone(best)
        self.assertEqual(best["checkpoint"], "ckpt_100000")

        df_no_zero = pd.DataFrame(
            [
                {"checkpoint": "ckpt_050000", "step": 50000, "safety_violations_sum": 0, "teleports_sum": 8, "avg_waiting_time_s_mean": 42.0, "avg_travel_time_s_mean": 152.0, "max_waiting_time_s_mean": 450.0},
                {"checkpoint": "ckpt_100000", "step": 100000, "safety_violations_sum": 0, "teleports_sum": 2, "avg_waiting_time_s_mean": 45.0, "avg_travel_time_s_mean": 155.0, "max_waiting_time_s_mean": 320.0},
            ]
        )
        best_none, reason = select_best_checkpoint(df_no_zero)
        self.assertIsNone(best_none)
        self.assertIn("NO_QUALIFYING_CHECKPOINT", reason)

    def test_exp_a_fairness_reward_and_exp_b_hard_guard(self) -> None:
        cfg = load_config()
        route = str(ROOT / cfg["demand"]["output_dir"] / "morning_seed42.rou.xml")
        j_ids = list(cfg["network"]["junction_ids"])

        # Experiment A: reward parts tracked cleanly and penalty triggers once wait exceeds 90s.
        env_a = SafeSumoEnvironment(
            route_file=route,
            num_seconds=200,
            single_agent=False,
            reward_fn="diff_waiting_time_plus_fairness",
            fairness_threshold_s=90.0,
            fairness_weight=4.0,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            env_a.reset(seed=42)
            saw_penalty = False
            for _ in range(30):
                # Hold phase 0 on every junction so red phases queue past 90s.
                _, _, done, _ = env_a.step({j: 0 for j in j_ids})
                parts = env_a.traffic_signals["J1"].last_reward_parts
                self.assertAlmostEqual(parts["total_reward"], parts["wait_reward"] + parts["fairness_penalty"], places=6)
                if parts["fairness_penalty"] < 0:
                    saw_penalty = True
                if done["__all__"]:
                    break
            self.assertTrue(saw_penalty)
        finally:
            env_a.close()

        # Experiment B: hard 90s guard forces switch even if agent always picks phase 0.
        env_b = SafeSumoEnvironment(
            route_file=route,
            num_seconds=200,
            single_agent=False,
            reward_fn="diff-waiting-time",
            guard_max_red_wait=90,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            env_b.reset(seed=42)
            for _ in range(30):
                _, _, done, _ = env_b.step({j: 0 for j in j_ids})
                if done["__all__"]:
                    break
            self.assertGreater(env_b.guard_override_count, 0)
        finally:
            env_b.close()


if __name__ == "__main__":
    unittest.main()
