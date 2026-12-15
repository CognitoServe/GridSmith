"""Unit and live-SUMO tests for the Committed-Green countdown rule-based controller."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import committed_green
from baselines.committed_green import CommittedGreenController, compute_committed_green_s
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)


def _write_stopped_queue_route(path: Path, n_cars: int = 5) -> None:
    """Place n_cars stopped near J1's EB stop line right before green starts."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="1.08" decel="4.5" sigma="0.45" tau="1.0" minGap="2.5" length="4.5" maxSpeed="13.89" startupDelay="0.5"/>',
        '    <route id="eb" edges="W_to_J1 J1_to_J2"/>',
        '    <route id="nb" edges="S1_to_J1 J1_to_N1"/>',
    ]
    # Keep NB cross demand silent initially; release 5 EB stopped cars close to stopbar.
    for i in range(n_cars):
        pos = 480.0 - i * 8.0
        lines.append(
            f'    <vehicle id="eb_q{i}" type="car" route="eb" depart="0.0" departLane="1" departPos="{pos:.1f}" departSpeed="0.0"/>'
        )
    lines.append(
        '    <vehicle id="nb_after" type="car" route="nb" depart="10.0" departLane="0" departSpeed="0.0"/>'
    )
    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")


class CommittedGreenTests(unittest.TestCase):
    """Verify 4s + 2s*q_cars formula, min/max clamping, countdown tracking, and live safety."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.spec = load_dual_ring_spec(cls.cfg)
        cls.foes = load_network_foes(ROOT / cls.cfg["network"]["net_file"])
        cls.timings = cls.cfg["signal_timings"]

    def test_committed_green_formula_and_clamping(self) -> None:
        """4s + 2s*queued clamped to [8s, 60s]."""
        self.assertEqual(compute_committed_green_s(0), 8)
        self.assertEqual(compute_committed_green_s(1), 8)
        self.assertEqual(compute_committed_green_s(2), 8)
        self.assertEqual(compute_committed_green_s(3), 10)
        self.assertEqual(compute_committed_green_s(5), 14)
        self.assertEqual(compute_committed_green_s(28), 60)
        self.assertEqual(compute_committed_green_s(45), 60)

    def test_locked_green_matches_initial_queue_and_countdown_counts_down(self) -> None:
        """5 queued EB cars commit J1 EB_SL to exact 14s green regardless of moving arrivals."""
        with tempfile.TemporaryDirectory() as tmpdir:
            route = Path(tmpdir) / "q5.rou.xml"
            _write_stopped_queue_route(route, n_cars=5)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            env = SafeSumoEnvironment(
                route_file=str(route),
                num_seconds=70,
                delta_time=1,
                fixed_ts=False,
                single_agent=False,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                countdown_enabled=True,
                step_callback=lambda _s, st: [trace[j].append(v) for j, v in st.items()],
                sumo_warnings=False,
                sumo_seed=501,
            )
            rem_seq: list[int] = []
            try:
                env.reset(seed=501)
                ctrl = CommittedGreenController(env, self.cfg)
                done = {"__all__": False}
                while not done["__all__"]:
                    acts = ctrl.select_actions()
                    _, _, done, _ = env.step(acts)
                    rem = ctrl.countdown_remaining_s("J1", self.spec.movement_index["EB_SL"])
                    if rem is not None:
                        rem_seq.append(rem)
            finally:
                env.close()

            self.assertEqual(check_dual_ring_trace_safety(trace, self.foes, self.timings, spec=self.spec), 0)
            eb_green_secs = sum(1 for st in trace["J1"] if st[11] == "G")
            self.assertEqual(eb_green_secs, 14)
            # Right after each step from 1..13 while GREEN, remaining countdown descends smoothly 13..1.
            self.assertGreaterEqual(len(rem_seq), 13)
            self.assertEqual(rem_seq[:13], list(range(13, 0, -1)))

    def test_live_validation_traffic_zero_violations_with_and_without_countdown(self) -> None:
        """Both No-CD and Countdown Committed-Green pass 240s validation safety with 0 violations."""
        val_route = str(ROOT / self.cfg["training"]["stage_c1"]["val_demand_dir"] / "morning_seed501.rou.xml")
        with tempfile.TemporaryDirectory() as tmpdir:
            for cd_flag in (False, True):
                trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
                info = committed_green.run_episode(
                    route_file=val_route,
                    seed=501,
                    total_seconds=240,
                    step_callback=lambda _s, st, tr=trace: [tr[j].append(v) for j, v in st.items()],
                    tripinfo_file=str(Path(tmpdir) / f"cg_{cd_flag}.xml"),
                    countdown_enabled=cd_flag,
                )
                self.assertEqual(check_dual_ring_trace_safety(trace, self.foes, self.timings, spec=self.spec), 0)
                self.assertGreater(info["committed_greens_started"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
