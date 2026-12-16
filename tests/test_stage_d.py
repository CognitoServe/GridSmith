"""Safety, action-bound, parity, and layout compatibility tests for Stage D."""

import unittest
from pathlib import Path

import numpy as np

from baselines.actuated_dual_ring import ActuatedDualRingController
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
    resolve_exp_run_dir,
)
from envs.stage_d_env import (
    StageDCorridorEnv,
    compute_stage_d_dimensions,
    decode_stage_d_action,
    decode_stage_d_v2_action,
)


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.toml"
LAYOUT_CONFIG_PATH = ROOT / "network" / "layout_slip_right" / "settings.toml"
VAL_MORNING_ROUTE = ROOT / "demand" / "val" / "morning_seed501.rou.xml"
LAYOUT_MORNING_ROUTE = ROOT / "results" / "layout_slip_right_val" / "routes" / "morning_seed501.rou.xml"


class StageDCorridorTests(unittest.TestCase):
    """Verify Stage D decoding, safety invariance, parity, and layout compatibility."""

    def test_decode_action_bounds_and_offsets(self) -> None:
        cfg = load_config(CONFIG_PATH)
        spec = load_dual_ring_spec(cfg)
        obs_dim, act_dim = compute_stage_d_dimensions(cfg, spec)
        self.assertEqual(obs_dim, 166)
        self.assertEqual(act_dim, 43)

        # Neutral action matches defaults cleanly.
        mid = decode_stage_d_action(np.zeros(act_dim, dtype=np.float32), cfg, spec)
        for j_id in ("J1", "J2", "J3"):
            self.assertEqual(mid["max_gap_by_j"][j_id], 3.0)
            for key, seq in spec.ring_movements.items():
                self.assertEqual(mid["ring_order_by_j"][j_id][key], seq)
            for m_idx, m_name in enumerate(spec.movement_names):
                cap = mid["mov_max_greens_by_j"][j_id][m_idx]
                lo = 12 if m_name.endswith("_SL") else 8
                self.assertGreaterEqual(cap, lo)
                self.assertLessEqual(cap, 60)

        # Random extremes remain strictly inside safety bounds [8, 60] and gap {2, 3, 4}.
        rng = np.random.default_rng(123)
        for _ in range(25):
            raw = rng.uniform(-2.0, 2.0, size=act_dim).astype(np.float32)
            dec = decode_stage_d_action(raw, cfg, spec)
            self.assertGreaterEqual(dec["cycle_s"], 50.0)
            self.assertLessEqual(dec["cycle_s"], 106.0)
            self.assertGreaterEqual(dec["coord_strength"], 0.0)
            self.assertLessEqual(dec["coord_strength"], 1.0)
            for j_id in ("J1", "J2", "J3"):
                self.assertIn(dec["max_gap_by_j"][j_id], (2.0, 3.0, 4.0))
                for m_idx, m_name in enumerate(spec.movement_names):
                    cap = dec["mov_max_greens_by_j"][j_id][m_idx]
                    lo = 12 if m_name.endswith("_SL") else 8
                    self.assertGreaterEqual(cap, max(8, lo))
                    self.assertLessEqual(cap, 60)

        # Reversing pair-order logits flips SL/R priority.
        rev_act = np.zeros(act_dim, dtype=np.float32)
        rev_act[27:39] = -1.0
        rev_dec = decode_stage_d_action(rev_act, cfg, spec)
        for j_id in ("J1", "J2", "J3"):
            for key, seq in spec.ring_movements.items():
                self.assertEqual(rev_dec["ring_order_by_j"][j_id][key], tuple(reversed(seq)))

        # Gap binning covers {2.0, 3.0, 4.0} cleanly around [-0.22, +0.22].
        gap_act = np.zeros(act_dim, dtype=np.float32)
        gap_act[24:27] = np.array([-0.3, 0.0, 0.3], dtype=np.float32)
        gap_dec = decode_stage_d_action(gap_act, cfg, spec)
        self.assertEqual(gap_dec["max_gap_by_j"]["J1"], 2.0)
        self.assertEqual(gap_dec["max_gap_by_j"]["J2"], 3.0)
        self.assertEqual(gap_dec["max_gap_by_j"]["J3"], 4.0)

        # Positive offsets produce J1->J2->J3 progression mod cycle_s.
        off_act = np.zeros(act_dim, dtype=np.float32)
        # cycle = 72: (72 - 50) / (106 - 50) = 22/56 -> unit = 0.392857 -> a = -0.2143
        off_act[39] = (2.0 * ((72.0 - 50.0) / (106.0 - 50.0))) - 1.0
        # rel = +36s inside [-42, 42] -> a = 36 / 42
        off_act[40] = 36.0 / 42.0
        off_act[41] = 36.0 / 42.0
        off_dec = decode_stage_d_action(off_act, cfg, spec)
        self.assertEqual(off_dec["cycle_s"], 72.0)
        self.assertAlmostEqual(off_dec["offsets_by_j"]["J1"], 0.0, places=3)
        self.assertAlmostEqual(off_dec["offsets_by_j"]["J2"], 36.0, places=3)
        self.assertAlmostEqual(off_dec["offsets_by_j"]["J3"], 0.0, places=3)

    def test_neutral_hooks_match_stock_actuated_dual_ring(self) -> None:
        cfg = load_config(CONFIG_PATH)
        spec = load_dual_ring_spec(cfg)

        def _collect_trace(apply_neutral: bool) -> tuple[dict[str, list[str]], int]:
            traces: dict[str, list[str]] = {}
            env = SafeSumoEnvironment(
                route_file=str(VAL_MORNING_ROUTE),
                config_path=CONFIG_PATH,
                num_seconds=120,
                fixed_ts=False,
                single_agent=False,
                add_system_info=False,
                add_per_agent_info=False,
                sumo_warnings=False,
                sumo_seed=501,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
            )
            try:
                env.reset(seed=501)
                for j_id in env.ts_ids:
                    traces[j_id] = []
                ctrl = ActuatedDualRingController(env, cfg)
                if apply_neutral:
                    ctrl.apply_tuner_params(
                        mov_max_greens_by_j={j: [60] * len(spec.movement_names) for j in env.ts_ids},
                        max_gap_by_j={j: 3.0 for j in env.ts_ids},
                        ring_order_by_j={j: dict(spec.ring_movements) for j in env.ts_ids},
                        offsets_by_j={j: 0.0 for j in env.ts_ids},
                        cycle_s=72.0,
                        coord_strength=0.0,
                    )
                done = {"__all__": False}
                while not done["__all__"]:
                    actions = ctrl.select_actions()
                    _, _, done, _ = env.step(actions)
                    for j_id in env.ts_ids:
                        traces[j_id].append(env.sumo.trafficlight.getRedYellowGreenState(j_id))
                return traces, ctrl.gap_outs
            finally:
                env.close()

        stock_trace, stock_gaps = _collect_trace(False)
        neutral_trace, neutral_gaps = _collect_trace(True)
        self.assertEqual(stock_trace, neutral_trace)
        self.assertEqual(stock_gaps, neutral_gaps)

    def test_stage_d_env_zero_safety_violations_with_coordination(self) -> None:
        cfg = load_config(CONFIG_PATH)
        spec = load_dual_ring_spec(cfg)
        net_path = ROOT / cfg["network"]["net_file"]
        foes = load_network_foes(net_path)
        traces: dict[str, list[str]] = {j: [] for j in cfg["network"]["junction_ids"]}

        def _rec(_sim_step: int, states: dict[str, str]) -> None:
            for j_id, state in states.items():
                traces[j_id].append(state)

        env = StageDCorridorEnv(
            config_path=CONFIG_PATH,
            route_file=VAL_MORNING_ROUTE,
            num_seconds=480,
            sumo_seed=501,
            step_callback=_rec,
        )
        try:
            obs, _ = env.reset(seed=501)
            self.assertEqual(obs.shape, (166,))
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertGreater(float(np.abs(obs).sum()), 0.0)

            test_actions = [
                # Strong EB green-wave coordination, flipped J2 right-lead, tight gaps.
                np.concatenate(
                    [
                        np.full(24, 0.3, dtype=np.float32),
                        np.array([-1.0, 0.0, 1.0], dtype=np.float32),
                        np.concatenate([np.full(4, 1.0), np.full(4, -1.0), np.full(4, 1.0)]).astype(
                            np.float32
                        ),
                        np.array([-0.2, 36.0 / 42.0, 36.0 / 42.0, 1.0], dtype=np.float32),
                    ]
                ),
                # Short max greens [-1], gap 2s [-1], uncoordinated [-1].
                np.full(43, -1.0, dtype=np.float32),
                # Full 60s max greens [+1], gap 4s [+1], WB offsets.
                np.concatenate(
                    [
                        np.full(24, 1.0, dtype=np.float32),
                        np.full(3, 1.0, dtype=np.float32),
                        np.zeros(12, dtype=np.float32),
                        np.array([0.0, -36.0 / 42.0, -36.0 / 42.0, 0.8], dtype=np.float32),
                    ]
                ),
            ]
            step_idx = 0
            done = False
            while not done:
                act = test_actions[step_idx % len(test_actions)]
                obs, reward, terminated, truncated, info = env.step(act)
                done = bool(terminated or truncated)
                step_idx += 1
                self.assertEqual(obs.shape, (166,))
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertLessEqual(reward, 0.0)
                self.assertAlmostEqual(
                    reward,
                    info["reward_wait"] + info["reward_fairness"] + info["reward_collapse"],
                    places=5,
                )

            violations = check_dual_ring_trace_safety(
                traces,
                foes,
                cfg["signal_timings"],
                spec=spec,
            )
            self.assertEqual(violations, 0)
            self.assertGreater(step_idx, 2)
        finally:
            env.close()

    def test_training_seeds_disjoint_from_val_and_test(self) -> None:
        cfg = load_config(CONFIG_PATH)
        forbidden = set(int(s) for s in cfg["demand"]["seeds"]) | set(
            int(s) for s in cfg["training"]["stage_d"]["val_seeds"]
        )
        for seed_root in (1000, 2000, 3000):
            seen: set[int] = set()
            for w in range(10):
                for ep in range(40):
                    ep_seed = seed_root * 1000 + w * 1000 + ep
                    self.assertNotIn(ep_seed, forbidden)
                    seen.add(ep_seed)
            self.assertEqual(len(seen), 400)

    def test_stage_d_compatible_with_slip_right_layout(self) -> None:
        if not LAYOUT_CONFIG_PATH.exists():
            self.skipTest("layout_slip_right settings missing")
        l_cfg = load_config(LAYOUT_CONFIG_PATH)
        l_spec = load_dual_ring_spec(l_cfg)
        obs_dim, act_dim = compute_stage_d_dimensions(l_cfg, l_spec)
        self.assertEqual(obs_dim, 166)
        self.assertEqual(act_dim, 43)

        route_for_test = LAYOUT_MORNING_ROUTE if LAYOUT_MORNING_ROUTE.exists() else None
        if route_for_test is None:
            return
        l_foes = load_network_foes(ROOT / l_cfg["network"]["net_file"])
        traces: dict[str, list[str]] = {j: [] for j in l_cfg["network"]["junction_ids"]}
        env = StageDCorridorEnv(
            config_path=LAYOUT_CONFIG_PATH,
            route_file=route_for_test,
            num_seconds=260,
            sumo_seed=501,
            step_callback=lambda _sim_step, states: [
                traces[j].append(st) for j, st in states.items()
            ],
        )
        try:
            obs, _ = env.reset(seed=501)
            self.assertEqual(obs.shape, (166,))
            done = False
            while not done:
                obs, _rw, terminated, truncated, _info = env.step(np.zeros(43, dtype=np.float32))
                done = bool(terminated or truncated)
            violations = check_dual_ring_trace_safety(
                traces, l_foes, l_cfg["signal_timings"], spec=l_spec
            )
            self.assertEqual(violations, 0)
        finally:
            env.close()

    def test_watch_resolves_stage_d_seed_subdir(self) -> None:
        cfg = load_config(CONFIG_PATH)
        run_dir = resolve_exp_run_dir(cfg, "stage_d", train_seed=2000)
        self.assertEqual(run_dir, ROOT / "results" / "stage_d" / "seed_2000")
        run_dir_v2 = resolve_exp_run_dir(cfg, "stage_d_v2", train_seed=2000)
        self.assertEqual(run_dir_v2, ROOT / "results" / "stage_d_v2" / "seed_2000")

    def test_v2_decode_action_bounds_splits_and_wave_trims(self) -> None:
        cfg = load_config(CONFIG_PATH)
        spec = load_dual_ring_spec(cfg)
        obs_dim, act_dim = compute_stage_d_dimensions(cfg, spec, exp_name="stage_d_v2")
        self.assertEqual(obs_dim, 171)
        self.assertEqual(act_dim, 43)

        base_splits = {
            j_id: {
                "EB_SL": 28,
                "WB_SL": 16,
                "EB_R": 10,
                "WB_R": 10,
                "NB_SL": 14,
                "SB_SL": 14,
                "NB_R": 9,
                "SB_R": 9,
            }
            for j_id in ("J1", "J2", "J3")
        }
        base_plan = {
            "cycle_s": 88.0,
            "splits_by_j": base_splits,
            "base_rel_12_s": 44.0,
            "base_rel_23_s": 44.0,
            "coord_strength": 0.65,
            "busiest_ds": 0.90,
            "measured_speed_mps": 11.36,
        }

        mid = decode_stage_d_v2_action(np.zeros(act_dim, dtype=np.float32), cfg, spec, base_plan)
        self.assertEqual(mid["cycle_s"], 88.0)
        self.assertEqual(mid["rel_12_s"], 44.0)
        self.assertEqual(mid["rel_23_s"], 44.0)
        self.assertAlmostEqual(mid["coord_strength"], 0.65, places=4)
        self.assertEqual(mid["max_gap_by_j"]["J1"], 3.0)
        for m_idx, m_name in enumerate(spec.movement_names):
            self.assertEqual(mid["mov_max_greens_by_j"]["J1"][m_idx], base_splits["J1"][m_name])

        hi = decode_stage_d_v2_action(np.ones(act_dim, dtype=np.float32), cfg, spec, base_plan)
        self.assertEqual(hi["cycle_s"], 112.0)
        self.assertEqual(hi["d_rel_12_s"], 20.0)
        self.assertEqual(hi["rel_12_s"], 64.0)
        self.assertAlmostEqual(hi["coord_strength"], 1.0, places=4)
        self.assertEqual(hi["mov_max_greens_by_j"]["J2"], [60] * 8)

        rng = np.random.default_rng(77)
        for _ in range(25):
            dec = decode_stage_d_v2_action(
                rng.uniform(-2.0, 2.0, size=act_dim).astype(np.float32), cfg, spec, base_plan
            )
            self.assertGreaterEqual(dec["cycle_s"], 50.0)
            self.assertLessEqual(dec["cycle_s"], 150.0)
            self.assertGreaterEqual(dec["coord_strength"], 0.0)
            self.assertLessEqual(dec["coord_strength"], 1.0)
            for j_id in ("J1", "J2", "J3"):
                self.assertIn(dec["max_gap_by_j"][j_id], (2.0, 3.0, 4.0))
                for m_idx, m_name in enumerate(spec.movement_names):
                    cap = dec["mov_max_greens_by_j"][j_id][m_idx]
                    lo = 12 if m_name.endswith("_SL") else 8
                    self.assertGreaterEqual(cap, max(8, lo))
                    self.assertLessEqual(cap, 60)

    def test_v2_env_zero_safety_violations_and_wave_preservation(self) -> None:
        cfg = load_config(CONFIG_PATH)
        spec = load_dual_ring_spec(cfg)
        foes = load_network_foes(ROOT / cfg["network"]["net_file"])
        traces: dict[str, list[str]] = {j: [] for j in cfg["network"]["junction_ids"]}
        env = StageDCorridorEnv(
            config_path=CONFIG_PATH,
            route_file=VAL_MORNING_ROUTE,
            num_seconds=460,
            sumo_seed=501,
            step_callback=lambda _sim_step, states: [
                traces[j].append(st) for j, st in states.items()
            ],
            exp_name="stage_d_v2",
        )
        try:
            obs, _ = env.reset(seed=501)
            self.assertEqual(obs.shape, (171,))
            self.assertTrue(np.all(np.isfinite(obs)))
            # Morning flow sees EB > WB -> rule base provides positive forward lag (> 20s) across the episode.
            assert env.current_base_plan is not None
            rel12_seen = [float(env.current_base_plan["base_rel_12_s"])]

            step_acts = [
                np.zeros(43, dtype=np.float32),
                np.full(43, 0.5, dtype=np.float32),
                np.full(43, -0.5, dtype=np.float32),
            ]
            done = False
            idx = 0
            while not done:
                obs, rw, term, trunc, info = env.step(step_acts[idx % len(step_acts)])
                self.assertEqual(obs.shape, (171,))
                self.assertLessEqual(rw, 0.0)
                self.assertIn("base_rel_12_s", info["decoded"])
                rel12_seen.append(float(info["decoded"]["base_rel_12_s"]))
                done = bool(term or trunc)
                idx += 1
            self.assertGreater(max(rel12_seen), 20.0)
            violations = check_dual_ring_trace_safety(traces, foes, cfg["signal_timings"], spec=spec)
            self.assertEqual(violations, 0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
