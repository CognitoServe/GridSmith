"""Tests for multi-seed robustness seed separation, directory resolution, and spread analysis."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

from agents.robustness_eval import (
    check_robustness_seed_disjointness,
    collect_method_runs,
    compare_methods_vs_spread,
    summarize_across_runs,
    summarize_per_run,
)
from envs.safe_env import load_config, resolve_exp_run_dir


class TestRobustnessPipeline(unittest.TestCase):
    """Verify robustness seed disjointness, run dirs, and spread-based comparison verdicts."""

    def test_robustness_seed_sets_and_episode_streams_are_disjoint(self) -> None:
        cfg = load_config()
        info = check_robustness_seed_disjointness(cfg, episodes_per_worker=80)
        self.assertEqual(info["train_seeds"], [1000, 2000, 3000])
        self.assertEqual(info["episodes_checked_per_run"], 800)

    def test_resolve_exp_run_dir_preserves_legacy_and_splits_extra_seeds(self) -> None:
        cfg = load_config()
        self.assertEqual(resolve_exp_run_dir(cfg, "exp_c"), ROOT / "results/exp_c_fairness_obs")
        self.assertEqual(resolve_exp_run_dir(cfg, "exp_c", train_seed=1000), ROOT / "results/exp_c_fairness_obs")
        self.assertEqual(resolve_exp_run_dir(cfg, "exp_c", train_seed=2000), ROOT / "results/robustness/exp_c/seed_2000")
        self.assertEqual(resolve_exp_run_dir(cfg, "stage_c1", train_seed=3000), ROOT / "results/robustness/stage_c1/seed_3000")

    def test_compare_methods_vs_spread_distinguishes_noise_from_clear_effect(self) -> None:
        rows = []
        # Method A vs B in morning: overlapping noisy runs -> WITHIN RUN-TO-RUN NOISE
        # Method A vs C in morning: well-separated across all 3 seeds -> stage_c1 CLEARLY BETTER
        data = {
            ("exp_c", 1000, "morning"): 51.0,
            ("exp_c", 2000, "morning"): 49.0,
            ("exp_c", 3000, "morning"): 52.0,
            ("stage_b", 1000, "morning"): 52.5,
            ("stage_b", 2000, "morning"): 49.5,
            ("stage_b", 3000, "morning"): 50.8,
            ("stage_c1", 1000, "morning"): 45.0,
            ("stage_c1", 2000, "morning"): 44.5,
            ("stage_c1", 3000, "morning"): 45.2,
        }
        for (m, s, sc), w in data.items():
            rows.append(
                {
                    "method": m,
                    "controller": m,
                    "train_seed": s,
                    "best_checkpoint": "ckpt_300000",
                    "scenario": sc,
                    "test_seeds": 5,
                    "avg_travel_time_s": 150.0,
                    "avg_waiting_time_s": w,
                    "max_waiting_time_s": 190.0,
                    "avg_queue_length": 35.0,
                    "throughput_per_hour": 2720.0,
                    "num_phase_switches": 420.0,
                    "lost_time_total_s": 2520.0,
                    "avg_green_length_s": 19.2,
                    "guard_overrides": 0.0,
                    "mp_wait_s": 51.4,
                    "wait_diff_vs_mp_s": w - 51.4,
                    "seed_wins_vs_mp": 3,
                    "safety_violations_total": 0,
                    "teleports_total": 0,
                    "winner_eligible": True,
                    "run_beats_mp": w < 51.4,
                }
            )
        per_run = pd.DataFrame(rows)
        comp = compare_methods_vs_spread(per_run, ["exp_c", "stage_b", "stage_c1"])
        ab = comp[(comp["scenario"] == "morning") & (comp["method_a"] == "exp_c") & (comp["method_b"] == "stage_b")].iloc[0]
        ac = comp[(comp["scenario"] == "morning") & (comp["method_a"] == "exp_c") & (comp["method_b"] == "stage_c1")].iloc[0]
        self.assertFalse(bool(ab["holds_across_runs"]))
        self.assertEqual(ab["verdict"], "WITHIN RUN-TO-RUN NOISE")
        self.assertTrue(bool(ac["holds_across_runs"]))
        self.assertEqual(ac["verdict"], "stage_c1 CLEARLY BETTER")

    def test_collect_method_runs_ignores_unqualified_test_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1000 = root / "s1000"
            s2000 = root / "s2000"
            s1000.mkdir()
            s2000.mkdir()
            (s1000 / "validation_selected.json").write_text(
                json.dumps({"status": "QUALIFIED", "best_checkpoint": "ckpt_300000", "best_step": 300000, "val_avg_waiting_time_s": 45.0, "val_teleports_sum": 0}),
                encoding="utf-8",
            )
            pd.DataFrame(
                [{"controller": "exp_c_fairness_obs", "scenario": "morning", "seed": 42, "avg_waiting_time_s": 50.0, "avg_travel_time_s": 160.0, "max_waiting_time_s": 190.0, "avg_queue_length": 35.0, "throughput_per_hour": 2720.0, "num_phase_switches": 428, "lost_time_total_s": 2568, "avg_green_length_s": 19.2, "guard_overrides": 0, "safety_violations": 0, "teleports": 0}]
            ).to_csv(s1000 / "test_runs.csv", index=False)
            (s2000 / "validation_selected.json").write_text(
                json.dumps({"status": "NO_QUALIFYING_CHECKPOINT", "best_checkpoint": None, "best_step": None}),
                encoding="utf-8",
            )

            cfg = load_config()
            cfg["training"]["exp_c"]["results_dir"] = str(s1000)
            cfg["robustness"]["results_dir"] = str(root)
            s2000_exp = root / "exp_c" / "seed_2000"
            s2000_exp.mkdir(parents=True)
            (s2000_exp / "validation_selected.json").write_text(
                (s2000 / "validation_selected.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            val_df, test_df = collect_method_runs(cfg, methods=["exp_c"], train_seeds=[1000, 2000])
            self.assertEqual(len(val_df), 2)
            self.assertEqual(int((val_df["status"] == "QUALIFIED").sum()), 1)
            self.assertEqual(len(test_df), 1)
            base_mp = pd.DataFrame(
                [{"max_green_s": 60, "controller": "max_pressure", "scenario": "morning", "seed": 42, "avg_waiting_time_s": 51.0, "avg_travel_time_s": 162.0, "max_waiting_time_s": 205.0, "avg_queue_length": 36.0, "throughput_per_hour": 2720.0, "num_phase_switches": 430, "lost_time_total_s": 2580, "avg_green_length_s": 19.1, "guard_overrides": 70, "safety_violations": 0, "teleports": 0}]
            )
            for b_extra in ("fixed_time", "coordinated_fixed_time"):
                base_mp = pd.concat([base_mp, base_mp.assign(controller=b_extra, avg_waiting_time_s=65.0, guard_overrides=0)], ignore_index=True)
            per_run = summarize_per_run(test_df, base_mp)
            rob_df, mp_df = summarize_across_runs(per_run, val_df, base_mp, ["exp_c"])
            row = mp_df[mp_df["method"] == "exp_c"].iloc[0]
            self.assertEqual(int(row["runs_qualified"]), 1)
            self.assertEqual(int(rob_df[rob_df["method"] == "exp_c"].iloc[0]["runs_planned"]), 2)


if __name__ == "__main__":
    unittest.main()
