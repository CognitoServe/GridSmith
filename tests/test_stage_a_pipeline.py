"""Tests for Phase 6/7 seed separation, phase telemetry, fairness reward, and 90s guard."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

from agents.eval_stage_a import (
    PHASE_SHORT,
    build_paired_comparison,
    load_phase_state_map,
    select_best_checkpoint,
    summarize_junction_metrics,
    summarize_trace_lost_time,
    validate_seed_separation,
)
from baselines.max_pressure import MaxPressureController
from envs.safe_env import SafeSumoEnvironment, load_config, load_network_foes, resolve_exp_run_dir


class TestStageAPipeline(unittest.TestCase):
    """Verify seed separation, strict 0-teleport selection, fairness reward, and hard guard."""

    def test_seed_sets_are_disjoint(self) -> None:
        cfg = load_config()
        for exp in ("stage_a", "exp_a", "exp_b", "exp_c", "exp_d", "exp_e_small", "exp_e_medium", "exp_e_large", "stage_b", "stage_c1", "stage_c2"):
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
        self.assertEqual(by_jp[("J1", "P1")]["junction_yellow_s"], 4)
        self.assertEqual(by_jp[("J1", "P1")]["junction_all_red_s"], 2)
        self.assertEqual(by_jp[("J1", "P1")]["junction_lost_time_s"], 6)
        self.assertEqual(summarize_trace_lost_time(trace, warmup_s=5), (12, 6, 18))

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
            skip_empty_movements=False,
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

    def test_exp_c_max_wait_obs_and_diff_wait_logging(self) -> None:
        cfg = load_config()
        route = str(ROOT / cfg["demand"]["output_dir"] / "morning_seed42.rou.xml")
        j_ids = list(cfg["network"]["junction_ids"])
        norm_s = float(cfg["training"]["exp_c"]["obs_max_wait_norm_s"])

        env_c = SafeSumoEnvironment(
            route_file=route,
            num_seconds=180,
            single_agent=False,
            reward_fn="diff-waiting-time",
            obs_include_max_wait=True,
            obs_max_wait_norm_s=norm_s,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            obs = env_c.reset(seed=42)
            self.assertEqual(obs["J1"].shape, (39,))
            saw_positive_max_wait = False
            for _ in range(25):
                obs, _, done, _ = env_c.step({j: 0 for j in j_ids})
                self.assertEqual(obs["J1"].shape, (39,))
                self.assertTrue((obs["J1"] >= 0.0).all() and (obs["J1"] <= 1.0).all())
                if float(obs["J1"][29:].max()) > 0.0:
                    saw_positive_max_wait = True
                parts = env_c.traffic_signals["J1"].last_reward_parts
                self.assertEqual(parts["fairness_penalty"], 0.0)
                self.assertAlmostEqual(parts["total_reward"], parts["wait_reward"], places=6)
                if done["__all__"]:
                    break
            self.assertTrue(saw_positive_max_wait)
        finally:
            env_c.close()

    def test_max_pressure_guard_override_counter(self) -> None:
        cfg = load_config()
        route = str(ROOT / cfg["demand"]["output_dir"] / "morning_seed42.rou.xml")
        env = SafeSumoEnvironment(
            route_file=route,
            num_seconds=900,
            single_agent=False,
            fixed_ts=False,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            env.reset(seed=42)
            ctrl = MaxPressureController(env, max_red_wait=int(cfg["baselines"]["max_pressure"]["max_red_wait"]))
            done = {"__all__": False}
            while not done["__all__"]:
                _, _, done, _ = env.step(ctrl.select_actions())
            self.assertGreaterEqual(ctrl.guard_overrides, 0)
        finally:
            env.close()

    def test_paired_comparison_and_teleport_disqualification(self) -> None:
        df = pd.DataFrame(
            [
                # Max-Pressure baseline on morning seeds 42 and 101
                {"controller": "max_pressure", "scenario": "morning", "seed": 42, "avg_waiting_time_s": 50.0, "avg_travel_time_s": 160.0, "max_waiting_time_s": 200.0, "throughput_per_hour": 2700.0, "guard_overrides": 10, "teleports": 0},
                {"controller": "max_pressure", "scenario": "morning", "seed": 101, "avg_waiting_time_s": 52.0, "avg_travel_time_s": 162.0, "max_waiting_time_s": 210.0, "throughput_per_hour": 2710.0, "guard_overrides": 12, "teleports": 0},
                # Exp B: wins seed 42 (lower wait, 0 tel), loses seed 101 (even if lower wait, tel > 0 disqualifies it!)
                {"controller": "exp_b_hard_guard", "scenario": "morning", "seed": 42, "avg_waiting_time_s": 47.5, "avg_travel_time_s": 157.0, "max_waiting_time_s": 195.0, "throughput_per_hour": 2705.0, "guard_overrides": 8, "teleports": 0},
                {"controller": "exp_b_hard_guard", "scenario": "morning", "seed": 101, "avg_waiting_time_s": 45.0, "avg_travel_time_s": 155.0, "max_waiting_time_s": 300.0, "throughput_per_hour": 2690.0, "guard_overrides": 15, "teleports": 1},
            ]
        )
        runs_df, sum_df = build_paired_comparison(df, baseline_ctrl="max_pressure")
        self.assertEqual(len(runs_df), 2)
        self.assertEqual(list(runs_df["pair_winner"]), ["rl", "max_pressure"])
        self.assertAlmostEqual(float(runs_df.iloc[0]["wait_diff_s"]), -2.5, places=3)
        self.assertEqual(int(sum_df.iloc[0]["rl_wins"]), 1)
        self.assertEqual(int(sum_df.iloc[0]["mp_wins"]), 1)
        self.assertEqual(int(sum_df.iloc[0]["rl_teleports_total"]), 1)
        self.assertAlmostEqual(float(sum_df.iloc[0]["overrides_diff_mean"]), 0.5, places=2)

    def test_exp_e_switching_penalty_only_fires_on_real_switch(self) -> None:
        cfg = load_config()
        route = str(ROOT / cfg["demand"]["output_dir"] / "morning_seed42.rou.xml")
        j_ids = list(cfg["network"]["junction_ids"])

        env = SafeSumoEnvironment(
            route_file=route,
            num_seconds=120,
            single_agent=False,
            reward_fn="diff_waiting_time_plus_fairness_plus_switch",
            fairness_threshold_s=90.0,
            fairness_weight=4.0,
            switch_penalty_weight=0.5,
            obs_include_max_wait=True,
            obs_max_wait_norm_s=180.0,
            skip_empty_movements=False,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            env.reset(seed=42)
            # Step 1 (sim_step 0->5, green_elapsed < min_green=15): trying phase 1 must NOT switch or trigger switch_penalty.
            env.step({j: 1 for j in j_ids})
            parts_blocked = env.traffic_signals["J1"].last_reward_parts
            self.assertEqual(parts_blocked["switch_penalty"], 0.0)

            # Hold phase 0 until past min_green (step 2 -> sim_step 10, step 3 -> sim_step 15), then keep 0 on step 4 -> 0 penalty.
            for _ in range(3):
                env.step({j: 0 for j in j_ids})
            self.assertEqual(env.traffic_signals["J1"].last_reward_parts["switch_penalty"], 0.0)

            # Now green_elapsed >= 15 and phase is GREEN: switching to phase 1 MUST incur exact -0.5 switch_penalty once,
            # followed by 0.0 on the immediately following YELLOW step.
            env.step({j: 1 for j in j_ids})
            parts_switched = env.traffic_signals["J1"].last_reward_parts
            self.assertAlmostEqual(parts_switched["switch_penalty"], -0.5, places=6)
            self.assertAlmostEqual(
                parts_switched["total_reward"],
                parts_switched["wait_reward"] + parts_switched["fairness_penalty"] + parts_switched["switch_penalty"],
                places=6,
            )

            env.step({j: 2 for j in j_ids})
            self.assertEqual(env.traffic_signals["J1"].last_reward_parts["switch_penalty"], 0.0)
        finally:
            env.close()

    def test_paired_comparison_against_exp_c(self) -> None:
        df = pd.DataFrame(
            [
                {"controller": "exp_c_fairness_obs", "scenario": "offpeak", "seed": 42, "avg_waiting_time_s": 35.0, "avg_travel_time_s": 140.0, "max_waiting_time_s": 170.0, "throughput_per_hour": 1100.0, "num_phase_switches": 406, "lost_time_total_s": 2436, "guard_overrides": 0, "teleports": 0},
                {"controller": "exp_e_small", "scenario": "offpeak", "seed": 42, "avg_waiting_time_s": 34.0, "avg_travel_time_s": 139.0, "max_waiting_time_s": 165.0, "throughput_per_hour": 1100.0, "num_phase_switches": 360, "lost_time_total_s": 2160, "guard_overrides": 0, "teleports": 0},
            ]
        )
        runs_df, sum_df = build_paired_comparison(df, baseline_ctrl="exp_c_fairness_obs")
        self.assertEqual(len(runs_df), 1)
        self.assertEqual(runs_df.iloc[0]["pair_winner"], "rl")
        self.assertEqual(int(runs_df.iloc[0]["switches_diff"]), -46)
        self.assertAlmostEqual(float(runs_df.iloc[0]["lost_time_diff_s"]), -276.0, places=2)
        self.assertEqual(int(sum_df.iloc[0]["base_wins"]), 0)
        self.assertEqual(int(sum_df.iloc[0]["rl_wins"]), 1)

    def test_stage_b_neighbour_obs_position_and_exp_c_reward(self) -> None:
        cfg = load_config()
        b_cfg = cfg["training"]["stage_b"]
        route = str(ROOT / cfg["demand"]["output_dir"] / "morning_seed42.rou.xml")
        j_ids = list(cfg["network"]["junction_ids"])

        # Stage B = exact Exp C reward/settings + obs_include_neighbours only.
        self.assertEqual(b_cfg["reward_fn"], "diff_waiting_time_plus_fairness")
        self.assertEqual(float(b_cfg["switch_penalty_weight"]), 0.0)
        self.assertEqual(int(b_cfg["guard_max_red_wait"]), 0)
        self.assertTrue(bool(b_cfg["obs_include_max_wait"]))
        self.assertTrue(bool(b_cfg["obs_include_neighbours"]))

        env = SafeSumoEnvironment(
            route_file=route,
            num_seconds=180,
            single_agent=False,
            reward_fn=str(b_cfg["reward_fn"]),
            fairness_threshold_s=float(b_cfg["fairness_threshold_s"]),
            fairness_weight=float(b_cfg["fairness_weight"]),
            switch_penalty_weight=float(b_cfg["switch_penalty_weight"]),
            guard_max_red_wait=int(b_cfg["guard_max_red_wait"]),
            obs_include_max_wait=True,
            obs_max_wait_norm_s=float(b_cfg["obs_max_wait_norm_s"]),
            obs_include_neighbours=True,
            skip_empty_movements=False,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            obs = env.reset(seed=42)
            for j in j_ids:
                self.assertEqual(obs[j].shape, (64,))
                self.assertEqual(env.observation_spaces(j).shape, (64,))
            # Position one-hot [39:42] differentiates shared-policy junctions.
            self.assertEqual(list(obs["J1"][39:42]), [1.0, 0.0, 0.0])
            self.assertEqual(list(obs["J2"][39:42]), [0.0, 1.0, 0.0])
            self.assertEqual(list(obs["J3"][39:42]), [0.0, 0.0, 1.0])
            # Boundary missing-neighbour slots remain all zeros (west [42:53], east [53:64]).
            self.assertTrue((obs["J1"][42:53] == 0.0).all())
            self.assertTrue((obs["J3"][53:64] == 0.0).all())

            saw_link_activity = False
            saw_clearance_reset = False
            saw_positive_time = False
            # Run 95s: hold J1=P1, J2=P1 initially, then switch J2 -> P2 at t=15s and observe J1 east slot & J2 timers.
            for step_idx in range(25):
                actions = {"J1": 0, "J2": 1 if step_idx >= 3 else 0, "J3": 0}
                obs, _, done, _ = env.step(actions)
                for j in j_ids:
                    self.assertTrue((obs[j] >= 0.0).all() and (obs[j] <= 1.0).all())
                self.assertTrue((obs["J1"][42:53] == 0.0).all())
                self.assertTrue((obs["J3"][53:64] == 0.0).all())

                j2_state = env.traffic_signals["J2"]
                self.assertEqual(obs["J1"][53 + j2_state.green_phase], 1.0)
                if j2_state.phase_state != "GREEN":
                    self.assertEqual(float(obs["J1"][61]), 0.0)
                    saw_clearance_reset = True
                else:
                    if j2_state.green_elapsed > 0:
                        self.assertAlmostEqual(float(obs["J1"][61]), j2_state.green_elapsed / float(j2_state.max_green), places=5)
                        saw_positive_time = True

                if float(obs["J2"][51]) > 0.0 or float(obs["J1"][63]) > 0.0 or float(obs["J2"][62]) > 0.0:
                    saw_link_activity = True
                self.assertEqual(env.traffic_signals["J1"].last_reward_parts["switch_penalty"], 0.0)
                if done["__all__"]:
                    break

            self.assertTrue(saw_clearance_reset)
            self.assertTrue(saw_positive_time)
            self.assertTrue(saw_link_activity)
        finally:
            env.close()

    def test_stage_b_east_vs_west_mirror_symmetry(self) -> None:
        """Identical eastbound vs westbound traffic produces mirrored neighbour slots across J1, J2, J3."""
        def _write_corridor_route(path: Path, edges: list[str], n_cars: int = 8) -> None:
            root = ET.Element("routes")
            ET.SubElement(
                root, "vType", id="car", accel="2.6", decel="4.5", sigma="0.0", length="4.5", maxSpeed="13.89"
            )
            for idx in range(n_cars):
                veh = ET.SubElement(
                    root,
                    "vehicle",
                    id=f"c_{idx}",
                    type="car",
                    depart=f"{idx * 3:.1f}",
                    departLane="1",
                    departSpeed="max",
                )
                ET.SubElement(veh, "route", edges=" ".join(edges))
            ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

        def _collect_snapshots(route_file: Path, mirror_junctions: bool) -> list[dict[str, np.ndarray]]:
            env = SafeSumoEnvironment(
                route_file=str(route_file),
                num_seconds=120,
                single_agent=False,
                obs_include_max_wait=True,
                obs_include_neighbours=True,
                skip_empty_movements=False,
                sumo_warnings=False,
                sumo_seed=42,
            )
            snaps: list[dict[str, np.ndarray]] = []
            try:
                env.reset(seed=42)
                for step_idx in range(18):
                    # Switch J2 to symmetric cross N-S straight+left (action 4) at t=15s.
                    acts = {"J1": 0, "J2": 4 if step_idx >= 3 else 0, "J3": 0}
                    if mirror_junctions:
                        acts = {"J1": acts["J3"], "J2": acts["J2"], "J3": acts["J1"]}
                    obs, _, done, _ = env.step(acts)
                    if step_idx in (8, 12, 16):
                        snaps.append({j: obs[j].copy() for j in ("J1", "J2", "J3")})
                    if done["__all__"]:
                        break
            finally:
                env.close()
            return snaps

        with tempfile.TemporaryDirectory() as tmp:
            east_rou = Path(tmp) / "east.rou.xml"
            west_rou = Path(tmp) / "west.rou.xml"
            _write_corridor_route(east_rou, ["W_to_J1", "J1_to_J2", "J2_to_J3", "J3_to_E"])
            _write_corridor_route(west_rou, ["E_to_J3", "J3_to_J2", "J2_to_J1", "J1_to_W"])

            east_snaps = _collect_snapshots(east_rou, mirror_junctions=False)
            west_snaps = _collect_snapshots(west_rou, mirror_junctions=True)

        self.assertEqual(len(east_snaps), 3)
        saw_moving = False
        saw_out_queue = False
        for eo, wo in zip(east_snaps, west_snaps):
            # Missing slots stay identically zero on opposite ends (west [42:53], east [53:64]).
            self.assertTrue(np.allclose(eo["J1"][42:53], 0.0))
            self.assertTrue(np.allclose(wo["J3"][53:64], 0.0))
            # J1 east slot mirrors J3 west slot under West<->East symmetry.
            self.assertTrue(np.allclose(eo["J1"][53:64], wo["J3"][42:53], atol=1e-5))
            self.assertTrue(np.allclose(eo["J3"][42:53], wo["J1"][53:64], atol=1e-5))
            # J2 west slot matches J2 east slot in reverse flow.
            self.assertTrue(np.allclose(eo["J2"][42:53], wo["J2"][53:64], atol=1e-5))
            self.assertTrue(np.allclose(eo["J2"][53:64], wo["J2"][42:53], atol=1e-5))
            if float(eo["J2"][51]) > 0.0 and float(wo["J2"][62]) > 0.0:
                saw_moving = True
            if float(eo["J1"][52 + 11]) > 0.0 and float(wo["J3"][52]) > 0.0:
                saw_out_queue = True

        self.assertTrue(saw_moving)
        self.assertTrue(saw_out_queue)

    def test_stage_c1_pressure_and_stage_c2_shared_reward(self) -> None:
        """Verify C1 pressure penalty and C2 neighbour-reward sharing match exact formulas."""
        cfg = load_config()
        c1_cfg = cfg["training"]["stage_c1"]
        c2_cfg = cfg["training"]["stage_c2"]
        route = str(ROOT / cfg["demand"]["output_dir"] / "morning_seed42.rou.xml")
        j_ids = list(cfg["network"]["junction_ids"])

        self.assertEqual(float(c1_cfg["pressure_weight"]), 0.5)
        self.assertEqual(float(c1_cfg["neighbour_reward_weight"]), 0.0)
        self.assertEqual(float(c1_cfg["switch_penalty_weight"]), 0.0)
        self.assertEqual(int(c1_cfg["guard_max_red_wait"]), 0)
        self.assertEqual(float(c2_cfg["pressure_weight"]), 0.0)
        self.assertEqual(float(c2_cfg["neighbour_reward_weight"]), 0.5)
        self.assertEqual(float(c2_cfg["switch_penalty_weight"]), 0.0)
        self.assertEqual(int(c2_cfg["guard_max_red_wait"]), 0)

        # C1: pressure_penalty = -w * |Q_in - Q_out_internal| / 100.0 added to wait + fair reward.
        env_c1 = SafeSumoEnvironment(
            route_file=route,
            num_seconds=180,
            single_agent=False,
            reward_fn=str(c1_cfg["reward_fn"]),
            fairness_threshold_s=float(c1_cfg["fairness_threshold_s"]),
            fairness_weight=float(c1_cfg["fairness_weight"]),
            pressure_weight=float(c1_cfg["pressure_weight"]),
            obs_include_max_wait=True,
            obs_max_wait_norm_s=float(c1_cfg["obs_max_wait_norm_s"]),
            obs_include_neighbours=True,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            env_c1.reset(seed=42)
            all_in = {lane for ts in env_c1.traffic_signals.values() for lane in ts.lanes}
            saw_pressure = False
            for _ in range(20):
                _, rew, done, _ = env_c1.step({"J1": 0, "J2": 2, "J3": 0})
                for j in j_ids:
                    ts = env_c1.traffic_signals[j]
                    parts = ts.last_reward_parts
                    qin = sum(int(env_c1.sumo.lane.getLastStepHaltingNumber(l)) for l in ts.lanes)
                    qout = sum(int(env_c1.sumo.lane.getLastStepHaltingNumber(l)) for l in ts.out_lanes if l in all_in)
                    expected_pr = -0.5 * abs(qin - qout) / 100.0
                    self.assertAlmostEqual(parts["pressure_penalty"], expected_pr, places=6)
                    self.assertEqual(parts["neighbour_reward"], 0.0)
                    self.assertAlmostEqual(
                        rew[j],
                        parts["wait_reward"] + parts["fairness_penalty"] + parts["pressure_penalty"],
                        places=5,
                    )
                    if parts["pressure_penalty"] < 0.0:
                        saw_pressure = True
                if done["__all__"]:
                    break
            self.assertTrue(saw_pressure)
        finally:
            env_c1.close()

        # C2: total_reward = own_reward + 0.5 * mean(neighbours' own_rewards).
        env_c2 = SafeSumoEnvironment(
            route_file=route,
            num_seconds=180,
            single_agent=False,
            reward_fn=str(c2_cfg["reward_fn"]),
            fairness_threshold_s=float(c2_cfg["fairness_threshold_s"]),
            fairness_weight=float(c2_cfg["fairness_weight"]),
            neighbour_reward_weight=float(c2_cfg["neighbour_reward_weight"]),
            obs_include_max_wait=True,
            obs_max_wait_norm_s=float(c2_cfg["obs_max_wait_norm_s"]),
            obs_include_neighbours=True,
            sumo_warnings=False,
            sumo_seed=42,
        )
        try:
            env_c2.reset(seed=42)
            saw_nonzero_share = False
            for _ in range(20):
                _, rew, done, _ = env_c2.step({"J1": 0, "J2": 2, "J3": 0})
                own = {
                    j: env_c2.traffic_signals[j].last_reward_parts["wait_reward"]
                    + env_c2.traffic_signals[j].last_reward_parts["fairness_penalty"]
                    for j in j_ids
                }
                self.assertAlmostEqual(rew["J1"], own["J1"] + 0.5 * own["J2"], places=5)
                self.assertAlmostEqual(rew["J2"], own["J2"] + 0.5 * 0.5 * (own["J1"] + own["J3"]), places=5)
                self.assertAlmostEqual(rew["J3"], own["J3"] + 0.5 * own["J2"], places=5)
                if abs(env_c2.traffic_signals["J2"].last_reward_parts["neighbour_reward"]) > 1e-6:
                    saw_nonzero_share = True
                if done["__all__"]:
                    break
            self.assertTrue(saw_nonzero_share)
        finally:
            env_c2.close()

    def test_stage_c1_dual_ring_config_delta2_and_zero_collapse_selection(self) -> None:
        """Verify stage_c1_dr config (dt=2s, 8 pairs, C1 reward), seed subdirs, and 0-collapse selection rule."""
        from envs.safe_env import check_dual_ring_trace_safety, load_dual_ring_spec

        cfg = load_config()
        dr_cfg = cfg["training"]["stage_c1_dr"]
        self.assertEqual(int(dr_cfg["delta_time"]), 2)
        self.assertEqual(float(dr_cfg["gamma"]), 0.98)
        self.assertAlmostEqual(float(dr_cfg["fairness_weight"]), 1.6)
        self.assertAlmostEqual(float(dr_cfg["pressure_weight"]), 0.2)
        self.assertEqual(float(dr_cfg["switch_penalty_weight"]), 0.0)
        self.assertEqual(float(dr_cfg["neighbour_reward_weight"]), 0.0)
        self.assertEqual(int(dr_cfg["guard_max_red_wait"]), 0)
        self.assertTrue(bool(dr_cfg["obs_include_max_wait"]))
        self.assertTrue(bool(dr_cfg["obs_include_neighbours"]))
        self.assertEqual(list(dr_cfg["train_seeds"]), [1000, 2000, 3000])

        val_seeds, test_seeds = validate_seed_separation(cfg, exp_name="stage_c1_dr")
        self.assertFalse(set(val_seeds) & set(test_seeds))
        self.assertEqual(resolve_exp_run_dir(cfg, "stage_c1_dr", train_seed=1000), ROOT / "results/stage_c1_dual_ring/seed_1000")
        self.assertEqual(resolve_exp_run_dir(cfg, "stage_c1_dr", train_seed=2000), ROOT / "results/stage_c1_dual_ring/seed_2000")

        # Selection rule must disqualify checkpoints with teleports > 0 OR collapsed_runs > 0.
        df_col = pd.DataFrame(
            [
                {"checkpoint": "ckpt_050000", "step": 50000, "safety_violations_sum": 0, "teleports_sum": 0, "collapsed_runs_sum": 2, "avg_waiting_time_s_mean": 35.0, "avg_travel_time_s_mean": 145.0, "max_waiting_time_s_mean": 210.0},
                {"checkpoint": "ckpt_100000", "step": 100000, "safety_violations_sum": 0, "teleports_sum": 0, "collapsed_runs_sum": 0, "avg_waiting_time_s_mean": 41.0, "avg_travel_time_s_mean": 151.0, "max_waiting_time_s_mean": 195.0},
            ]
        )
        best, _ = select_best_checkpoint(df_col)
        self.assertIsNotNone(best)
        self.assertEqual(best["checkpoint"], "ckpt_100000")

        df_all_col = df_col.assign(collapsed_runs_sum=1)
        best_none, reason = select_best_checkpoint(df_all_col)
        self.assertIsNone(best_none)
        self.assertIn("NO_QUALIFYING_CHECKPOINT", reason)

        # Live SUMO run at dt=2s with 8-pair actions obeys 8s min_green, 4y+2ar, and 64-dim C1 obs.
        route = str(ROOT / "demand" / "val" / "morning_seed501.rou.xml")
        j_ids = list(cfg["network"]["junction_ids"])
        trace: dict[str, list[str]] = {j: [] for j in j_ids}
        spec = load_dual_ring_spec(cfg)
        foes = load_network_foes(ROOT / cfg["network"]["net_file"])
        env = SafeSumoEnvironment(
            route_file=route,
            num_seconds=120,
            delta_time=int(dr_cfg["delta_time"]),
            single_agent=False,
            reward_fn=str(dr_cfg["reward_fn"]),
            fairness_threshold_s=float(dr_cfg["fairness_threshold_s"]),
            fairness_weight=float(dr_cfg["fairness_weight"]),
            pressure_weight=float(dr_cfg["pressure_weight"]),
            obs_include_max_wait=True,
            obs_max_wait_norm_s=float(dr_cfg["obs_max_wait_norm_s"]),
            obs_include_neighbours=True,
            sumo_warnings=False,
            sumo_seed=501,
            step_callback=lambda _t, states: [trace[j].append(s) for j, s in states.items()],
        )
        try:
            obs = env.reset(seed=501)
            self.assertEqual(env.delta_time, 2)
            self.assertEqual(int(env.action_spaces("J1").n), 8)
            self.assertEqual(obs["J1"].shape, (64,))
            done = {"__all__": False}
            step_idx = 0
            while not done["__all__"]:
                pair = (step_idx // 6) % 8
                obs, _, done, _ = env.step({j: pair for j in j_ids})
                step_idx += 1
        finally:
            env.close()

        self.assertEqual(
            check_dual_ring_trace_safety(trace, foes, cfg["signal_timings"], spec=spec),
            0,
        )


if __name__ == "__main__":
    unittest.main()
