"""Unit and safety tests for the Item 1 Coordinated-Actuated Dual-Ring controller."""

import unittest
from pathlib import Path

from baselines.coordinated_actuated import CoordinatedActuatedController
from baselines.scats import compute_scats_offsets, step_scats_cycle
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.toml"
VAL_DIR = ROOT / "demand" / "val"


class CoordinatedActuatedTests(unittest.TestCase):
    """Verify cycle sizing, speed-based offsets, early gap-outs, and dual-ring safety."""

    def test_cycle_ds_bounds_and_speed_offset_formula(self) -> None:
        # High DS pushes cycle upward within [50, 150]; low DS pulls downward cleanly.
        c_hi = step_scats_cycle(80, busiest_ds=1.10, min_cycle_s=50, max_cycle_s=150, floor_cycle_s=56)
        c_lo = step_scats_cycle(80, busiest_ds=0.45, min_cycle_s=50, max_cycle_s=150, floor_cycle_s=56)
        self.assertGreater(c_hi, 80)
        self.assertLessEqual(c_hi, 150)
        self.assertLess(c_lo, 80)
        self.assertGreaterEqual(c_lo, 56)

        # Slower measured speed produces larger green-wave travel lag (500 m / v).
        lags_fast = compute_scats_offsets(["J1", "J2", "J3"], 500.0, 13.89, eb_demand=1200.0, wb_demand=400.0)
        lags_slow = compute_scats_offsets(["J1", "J2", "J3"], 500.0, 10.0, eb_demand=1200.0, wb_demand=400.0)
        self.assertEqual(lags_fast, {"J1": 0, "J2": 36, "J3": 72})
        self.assertEqual(lags_slow, {"J1": 0, "J2": 50, "J3": 100})

        # Heavier westbound demand reverses progression (J3 -> J2 -> J1); balanced stays 0.
        lags_wb = compute_scats_offsets(["J1", "J2", "J3"], 500.0, 13.89, eb_demand=400.0, wb_demand=1200.0)
        lags_bal = compute_scats_offsets(["J1", "J2", "J3"], 500.0, 13.89, eb_demand=300.0, wb_demand=300.0)
        self.assertEqual(lags_wb, {"J3": 0, "J2": 36, "J1": 72})
        self.assertEqual(lags_bal, {"J1": 0, "J2": 0, "J3": 0})

    def test_live_validation_morning_evening_offpeak_adaptation_and_zero_violations(self) -> None:
        cfg = load_config(CONFIG_PATH)
        spec = load_dual_ring_spec(cfg)
        foes = load_network_foes(ROOT / cfg["network"]["net_file"])

        expected_dir = {"morning": "eb", "evening": "wb", "offpeak": "none"}
        for scenario, direction in expected_dir.items():
            route_file = VAL_DIR / f"{scenario}_seed501.rou.xml"
            traces: dict[str, list[str]] = {j: [] for j in cfg["network"]["junction_ids"]}
            env = SafeSumoEnvironment(
                route_file=str(route_file),
                config_path=CONFIG_PATH,
                num_seconds=300,
                fixed_ts=False,
                single_agent=False,
                add_system_info=False,
                add_per_agent_info=False,
                step_callback=lambda _t, states, tr=traces: [tr[j].append(st) for j, st in states.items()],
                sumo_warnings=False,
                sumo_seed=501,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
            )
            try:
                env.reset(seed=501)
                ctrl = CoordinatedActuatedController(env, cfg)
                done = {"__all__": False}
                while not done["__all__"]:
                    _, _, done, _ = env.step(ctrl.select_actions())

                violations = check_dual_ring_trace_safety(traces, foes, cfg["signal_timings"], spec=spec)
                self.assertEqual(violations, 0, msg=f"{scenario} safety violations > 0")
                self.assertGreaterEqual(len(ctrl.round_history), 3)
                self.assertGreater(ctrl.gap_outs, 0)
                self.assertGreaterEqual(ctrl.measured_speed_mps, 8.0)
                self.assertLessEqual(ctrl.measured_speed_mps, 13.89)

                last_round = ctrl.round_history[-1]
                lags = last_round["lags"]
                if direction == "eb":
                    self.assertEqual(lags["J1"], 0)
                    self.assertGreater(lags["J2"], 0)
                    self.assertGreater(lags["J3"], lags["J2"])
                elif direction == "wb":
                    self.assertEqual(lags["J3"], 0)
                    self.assertGreater(lags["J2"], 0)
                    self.assertGreater(lags["J1"], lags["J2"])
                else:
                    zero_rounds = sum(1 for r in ctrl.round_history if r["lags"] == {"J1": 0, "J2": 0, "J3": 0})
                    self.assertGreaterEqual(zero_rounds, max(1, len(ctrl.round_history) // 2))
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
