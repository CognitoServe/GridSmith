"""Unit and integration tests for hard 80% downstream spillback prevention."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import actuated_dual_ring, coordinated_fixed_time, fixed_time, max_pressure
from baselines.actuated_dual_ring import ActuatedDualRingController
from baselines.max_pressure import MaxPressureController
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)


def _write_spillback_test_route(
    path: Path,
    n_jam_j12: int,
    stop_dur_s: int = 120,
    include_cross_south: bool = True,
) -> None:
    """Place stopped vehicles on J1_to_J2_{0,1} at t=0 plus upstream demand on W_to_J1 (and N1_to_J1)."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" sigma="0.0" length="4.5" minGap="2.5" maxSpeed="13.89"/>',
        '    <route id="park_j12" edges="J1_to_J2"/>',
        '    <route id="eb_j1" edges="W_to_J1 J1_to_J2"/>',
        '    <route id="sb_j1" edges="N1_to_J1 J1_to_S1"/>',
    ]

    vehs: list[tuple[float, int, str]] = []

    # Insert pre-parked cars on J1_to_J2_0 and J1_to_J2_1 spaced 7.2 m apart (lane len 479.20 m).
    for idx in range(n_jam_j12):
        lane_idx = idx % 2
        row = idx // 2
        pos = 475.0 - row * 7.2
        end_pos = min(479.0, pos + 0.5)
        vehs.append(
            (
                0.0,
                idx,
                f'    <vehicle id="blk_{idx:03d}" type="car" route="park_j12" depart="0.0" '
                f'departLane="{lane_idx}" departPos="{pos:.2f}" departSpeed="0.0">'
                f'<stop lane="J1_to_J2_{lane_idx}" endPos="{end_pos:.2f}" duration="{stop_dur_s}"/></vehicle>',
            )
        )

    # Waiting upstream eastbound vehicles at J1 (wanting to enter J1_to_J2 via EB_SL).
    for i in range(12):
        dep = i * 2.0
        vehs.append(
            (
                dep,
                1000 + i,
                f'    <vehicle id="eb_{i:02d}" type="car" route="eb_j1" depart="{dep:.1f}" '
                f'departLane="{i % 2}" departSpeed="max"/>',
            )
        )

    # Cross-road southbound vehicles at J1 whose straight road J1_to_S1 is completely empty.
    if include_cross_south:
        for i in range(8):
            dep = 2.0 + i * 2.5
            vehs.append(
                (
                    dep,
                    2000 + i,
                    f'    <vehicle id="sb_{i:02d}" type="car" route="sb_j1" depart="{dep:.1f}" '
                    f'departLane="0" departSpeed="max"/>',
                )
            )

    vehs.sort(key=lambda item: (item[0], item[1]))
    lines.extend(tag for _, _, tag in vehs)

    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")


class TestSpillbackPrevention(unittest.TestCase):
    """Verify 80% threshold boundary, min_green preservation, cross freedom, and all 4 baselines."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.foes = load_network_foes(ROOT / cls.cfg["network"]["net_file"])
        cls.spec = load_dual_ring_spec(cls.cfg)
        cls.timings = cls.cfg["signal_timings"]

    def test_threshold_boundary_79_vs_82_and_min_green_and_recovery(self) -> None:
        """79% full does not trigger; 82% preserves min_green=8s then forces RED until drain <=80%."""
        # Case 1: 108 cars * 7.0 m / 958.40 m = 78.88% <= 80% -> NO trigger when holding EB_SL.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            route_79 = Path(tmp) / "jam79.rou.xml"
            _write_spillback_test_route(route_79, n_jam_j12=108, stop_dur_s=40, include_cross_south=False)
            env = SafeSumoEnvironment(
                route_file=str(route_79),
                num_seconds=25,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=False,
                sumo_warnings=False,
                sumo_seed=7,
            )
            try:
                env.reset(seed=7)
                eb_idx = self.spec.movement_index["EB_SL"]
                j1_k = env.traffic_signals["J1"].kernel
                assert j1_k is not None
                done = {"__all__": False}
                while not done["__all__"]:
                    _, _, done, _ = env.step({"J1": 0, "J2": 0, "J3": 0})
                full = j1_k.movement_downstream_fullness(eb_idx)
                self.assertLessEqual(full, 0.80)
                self.assertEqual(env.get_spillback_stats()["spillback_triggers"], 0)
            finally:
                env.close()

        # Case 2: 112 cars * 7.0 m / 958.40 m = 81.80% > 80% for 24s, then stop releases so < 80%.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            route_82 = Path(tmp) / "jam82.rou.xml"
            _write_spillback_test_route(route_82, n_jam_j12=112, stop_dur_s=24, include_cross_south=False)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            eb_states_over_time: list[tuple[int, str, float]] = []

            env = SafeSumoEnvironment(
                route_file=str(route_82),
                num_seconds=70,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=False,
                sumo_warnings=False,
                sumo_seed=7,
            )

            eb_idx = self.spec.movement_index["EB_SL"]

            def rec(s: float, st: dict[str, str]) -> None:
                for j, val in st.items():
                    trace[j].append(val)
                k = env.traffic_signals["J1"].kernel
                assert k is not None
                eb_ch = st["J1"][self.spec.link_groups[eb_idx][1]]
                eb_states_over_time.append((int(round(s)), eb_ch, k.movement_downstream_fullness(eb_idx)))

            env.step_callback = rec
            try:
                env.reset(seed=7)
                done = {"__all__": False}
                # Force every agent to hold pair P1 (EB_SL+WB_SL) continuously; hard rule must stop EB_SL!
                while not done["__all__"]:
                    _, _, done, _ = env.step({"J1": 0, "J2": 0, "J3": 0})

                stats = env.get_spillback_stats()
                self.assertGreater(stats["spillback_triggers"], 0)
                self.assertGreater(stats["spillback_blocked_s"], 5)
            finally:
                env.close()

            self.assertEqual(check_dual_ring_trace_safety(trace, self.foes, self.timings), 0)
            # First 8 seconds of initial GREEN must stay GREEN (min_green=8s never violated),
            # then during congested window (t=16..24s) EB_SL must be RED ('r'), then reopen ('G') after drain!
            states_by_t = {t: (ch, full) for t, ch, full in eb_states_over_time}
            for t in range(1, 9):
                self.assertEqual(states_by_t[t][0], "G", f"min_green violated at t={t}")
            self.assertEqual(states_by_t[20][0], "r", "EB_SL must stay RED while >80% full")
            self.assertTrue(
                any(ch == "G" for t, ch, _ in eb_states_over_time if t >= 35),
                "EB_SL failed to recover and reopen after downstream drained <=80%",
            )

    def test_cross_straight_not_falsely_blocked_when_corridor_jammed(self) -> None:
        """Unjammed N1->S1 straight movement gets green cleanly even while J1_to_J2 is >82% full."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            route = Path(tmp) / "cross_free.rou.xml"
            _write_spillback_test_route(route, n_jam_j12=114, stop_dur_s=90, include_cross_south=True)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            env = SafeSumoEnvironment(
                route_file=str(route),
                num_seconds=80,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                step_callback=lambda _s, st: [trace[j].append(v) for j, v in st.items()],
                sumo_warnings=False,
                sumo_seed=11,
            )
            sb_idx = self.spec.movement_index["SB_SL"]
            eb_idx = self.spec.movement_index["EB_SL"]
            try:
                env.reset(seed=11)
                ctrl = ActuatedDualRingController(env, self.cfg)
                done = {"__all__": False}
                while not done["__all__"]:
                    _, _, done, _ = env.step(ctrl.select_actions())
            finally:
                env.close()

            self.assertEqual(check_dual_ring_trace_safety(trace, self.foes, self.timings), 0)
            eb_s_link = self.spec.link_groups[eb_idx][1]
            sb_s_link = self.spec.link_groups[sb_idx][1]
            eb_green_after_min = sum(1 for st in trace["J1"][10:] if st[eb_s_link] in ("G", "g"))
            sb_green_secs = sum(1 for st in trace["J1"] if st[sb_s_link] in ("G", "g"))
            self.assertEqual(eb_green_after_min, 0, "Jammed EB_SL must not turn green after t=10")
            self.assertGreaterEqual(sb_green_secs, 8, "Unjammed SB_SL must receive green cleanly")

    def test_all_four_baselines_enforce_spillback_and_negative_control_fails(self) -> None:
        """All 4 baseline runners hold EB_SL RED when J1_to_J2 > 82% full; disabling spillback leaks green."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            route = Path(tmp) / "all_baselines_jam.rou.xml"
            _write_spillback_test_route(route, n_jam_j12=114, stop_dur_s=150, include_cross_south=True)
            eb_idx = self.spec.movement_index["EB_SL"]
            eb_s_link = self.spec.link_groups[eb_idx][1]

            for name, mod in (
                ("fixed_time", fixed_time),
                ("coordinated_fixed_time", coordinated_fixed_time),
                ("max_pressure", max_pressure),
                ("actuated_dual_ring", actuated_dual_ring),
            ):
                with self.subTest(controller=name):
                    tripinfo = Path(tmp) / f"{name}_trip.xml"
                    trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
                    info = mod.run_episode(
                        route_file=str(route),
                        seed=5,
                        total_seconds=120,
                        step_callback=lambda _s, st: [trace[j].append(v) for j, v in st.items()],
                        tripinfo_file=str(tripinfo),
                        spillback_enabled_override=True,
                        track_spillback_exposure=True,
                    )
                    self.assertGreater(info["spillback_triggers"], 0, f"{name} did not trigger spillback gate")
                    self.assertGreater(info["spillback_blocked_s"], 0, f"{name} blocked_s was 0")
                    eb_green_after_init = sum(1 for st in trace["J1"][14:] if st[eb_s_link] in ("G", "g"))
                    self.assertEqual(
                        eb_green_after_init,
                        0,
                        f"{name} gave EB_SL green ({eb_green_after_init}s) into >82% full road",
                    )
                    self.assertEqual(
                        check_dual_ring_trace_safety(
                            trace,
                            self.foes,
                            self.timings,
                            allow_initial_mid_cycle=(name == "coordinated_fixed_time"),
                        ),
                        0,
                    )

            # Negative control: with spillback disabled, static Fixed-Time DOES pour green into the jammed link.
            off_trip = Path(tmp) / "ft_off_trip.xml"
            off_trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            off_info = fixed_time.run_episode(
                route_file=str(route),
                seed=5,
                total_seconds=120,
                step_callback=lambda _s, st: [off_trace[j].append(v) for j, v in st.items()],
                tripinfo_file=str(off_trip),
                spillback_enabled_override=False,
                track_spillback_exposure=True,
            )
            self.assertEqual(off_info["spillback_triggers"], 0)
            self.assertGreater(
                sum(1 for st in off_trace["J1"][14:] if st[eb_s_link] in ("G", "g")),
                20,
                "Negative control expected Fixed-Time without spillback gate to keep giving EB_SL green",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
