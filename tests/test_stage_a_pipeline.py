"""Tests for Stage A seed separation, phase telemetry, and deterministic evaluation."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import pandas as pd

from agents.eval_stage_a import (
    PHASE_SHORT,
    load_phase_state_map,
    select_best_checkpoint,
    summarize_junction_metrics,
    validate_seed_separation,
)
from envs.safe_env import load_config


class TestStageAPipeline(unittest.TestCase):
    """Verify seed separation and phase-summary telemetry without leakage."""

    def test_seed_sets_are_disjoint(self) -> None:
        cfg = load_config()
        val_seeds, test_seeds = validate_seed_separation(cfg)
        train_start = int(cfg["training"]["stage_a"]["train_seed_start"])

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

        # Synthetic 1-s trace: warmup=5; at step 6 switch to P2 for 15s, yellow 4s, all-red 2s, then P3 truncated at end (10s).
        trace = {j: [inv[j]["P1"]] * 5 + [inv[j]["P2"]] * 15 + [yellow] * 4 + [all_red] * 2 + [inv[j]["P3"]] * 10 for j in j_ids}
        veh_wait = {"J1": {"carA": 42, "carB": 11}, "J2": {"carC": 19}, "J3": {}}

        rows = summarize_junction_metrics(trace, veh_wait, phase_map, j_ids, warmup_s=5, scenario="morning", seed=501)
        by_jp = {(r["junction_id"], r["phase"]): r for r in rows}

        self.assertEqual(len(rows), len(j_ids) * len(PHASE_SHORT))
        self.assertEqual(by_jp[("J1", "P2")]["picks"], 1)
        self.assertEqual(by_jp[("J1", "P2")]["avg_green_s"], 15.0)
        self.assertEqual(by_jp[("J1", "P3")]["picks"], 1)
        # End-truncated P3 must not pollute completed avg_green_s.
        self.assertTrue(by_jp[("J1", "P3")]["avg_green_s"] != by_jp[("J1", "P3")]["avg_green_s"])  # NaN
        self.assertEqual(by_jp[("J1", "P1")]["junction_max_wait_s"], 42.0)
        self.assertEqual(by_jp[("J3", "P1")]["junction_max_wait_s"], 0.0)

    def test_checkpoint_selection_prefers_zero_teleports_with_fallback(self) -> None:
        df_with_zero = pd.DataFrame(
            [
                {"checkpoint": "ckpt_050000", "step": 50000, "safety_violations_sum": 0, "teleports_sum": 3, "avg_waiting_time_s_mean": 40.0, "avg_travel_time_s_mean": 150.0, "max_waiting_time_s_mean": 400.0},
                {"checkpoint": "ckpt_100000", "step": 100000, "safety_violations_sum": 0, "teleports_sum": 0, "avg_waiting_time_s_mean": 48.0, "avg_travel_time_s_mean": 158.0, "max_waiting_time_s_mean": 210.0},
            ]
        )
        best, _ = select_best_checkpoint(df_with_zero)
        self.assertEqual(best["checkpoint"], "ckpt_100000")

        df_no_zero = pd.DataFrame(
            [
                {"checkpoint": "ckpt_050000", "step": 50000, "safety_violations_sum": 0, "teleports_sum": 8, "avg_waiting_time_s_mean": 42.0, "avg_travel_time_s_mean": 152.0, "max_waiting_time_s_mean": 450.0},
                {"checkpoint": "ckpt_100000", "step": 100000, "safety_violations_sum": 0, "teleports_sum": 2, "avg_waiting_time_s_mean": 45.0, "avg_travel_time_s_mean": 155.0, "max_waiting_time_s_mean": 320.0},
            ]
        )
        best_fb, _ = select_best_checkpoint(df_no_zero)
        self.assertEqual(best_fb["checkpoint"], "ckpt_100000")


if __name__ == "__main__":
    unittest.main()
