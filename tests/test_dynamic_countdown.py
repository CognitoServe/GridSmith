"""Unit and integration tests for Item 2: Dynamic 8s Closing Countdown."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.actuated_dual_ring import ActuatedDualRingController, run_episode as run_actuated_episode
from baselines.coordinated_actuated import run_episode as run_coord_actuated_episode
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)
from envs.stage_d_env import StageDCorridorEnv


def _write_route_xml(path: Path, trips: list[tuple[str, float, tuple[str, ...]]]) -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="1.08" decel="4.5" sigma="0.45" startupDelay="0.50" length="4.5" minGap="2.5" tau="1.0" maxSpeed="13.89"/>',
    ]
    for idx, (_tid, depart, edges) in enumerate(sorted(trips, key=lambda x: x[1])):
        edge_str = " ".join(edges)
        lines.append(
            f'    <vehicle id="v_{idx}" type="car" depart="{depart:.1f}" departLane="best" departSpeed="max">'
            f'<route edges="{edge_str}"/></vehicle>'
        )
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class DynamicCountdownTests(unittest.TestCase):
    """Verify 8s closing lock mechanics, witness-only car_cd gating, and 0-violation live runs."""

    def setUp(self) -> None:
        self.cfg = load_config()
        self.lock_s = int(self.cfg["startup_delay_study"]["dynamic_countdown_lock_s"])

    def test_idle_start_gets_no_boost_while_waiting_queue_after_lock_does(self) -> None:
        """Vehicles arriving on IDLE get 0 countdown boost; waiting queues after an 8s lock get car_cd."""
        with tempfile.TemporaryDirectory() as tmp:
            rou = Path(tmp) / "dyn_cd_test.rou.xml"
            trips = [
                # Idle EB_SL vehicle arrives at t=2 -> opens from IDLE with zero countdown displayed.
                ("eb0", 2.0, ("W_to_J1", "J1_to_J2")),
                # Additional EB_SL platoon extends past 8s, then gaps out cleanly.
                ("eb1", 7.0, ("W_to_J1", "J1_to_J2")),
                ("eb2", 9.0, ("W_to_J1", "J1_to_J2")),
                # NB_SL waiting queue arrives at t=8 while EB_SL is extending freely; waits through lock -> 8s CD!
                ("nb0", 8.0, ("S1_to_J1", "J1_to_N1")),
                ("nb1", 9.5, ("S1_to_J1", "J1_to_N1")),
            ]
            _write_route_xml(rou, trips)

            env = SafeSumoEnvironment(
                route_file=str(rou),
                num_seconds=80,
                fixed_ts=False,
                single_agent=False,
                add_system_info=False,
                add_per_agent_info=False,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                countdown_enabled=True,
                dynamic_countdown_only=True,
            )
            try:
                env.reset(seed=77)
                ctrl = ActuatedDualRingController(env, self.cfg, dynamic_countdown_s=self.lock_s)
                eb_seen_cd_lock = False
                nb_green_started_t = None
                eb_lock_el = None
                eb_end_t = None

                for t in range(70):
                    acts = ctrl.select_actions()
                    k = env.traffic_signals["J1"].kernel
                    assert k is not None
                    if k.states[0] == "GREEN" and ctrl.countdown_end_at["J1"][0] is not None and not eb_seen_cd_lock:
                        eb_seen_cd_lock = True
                        eb_lock_el = int(k.elapsed[0])
                        eb_end_t = int(ctrl.countdown_end_at["J1"][0])
                    _, _, done, _ = env.step(acts)
                    if nb_green_started_t is None and k.states[4] == "GREEN":
                        nb_green_started_t = t
                    if done["__all__"]:
                        break

                # Opening from IDLE gave NO countdown boost; NB_SL waiting behind locked EB_SL DID get boosted.
                self.assertTrue(eb_seen_cd_lock, "EB_SL must trigger dynamic 8s lock after gap-out")
                assert eb_lock_el is not None and eb_end_t is not None
                self.assertEqual(eb_end_t, eb_lock_el + self.lock_s)
                self.assertGreaterEqual(ctrl.dyn_cd_locks_gap_or_force, 1)
                self.assertGreaterEqual(ctrl.dyn_cd_waiting_greens_without_cd, 1)
                self.assertGreaterEqual(ctrl.dyn_cd_waiting_greens_with_cd, 1)
                self.assertGreaterEqual(env.countdown_boosted_greens, 1)
                self.assertGreaterEqual(env.countdown_boosted_vehicles_total, 1)
                self.assertIsNotNone(nb_green_started_t)
            finally:
                env.close()

    def test_limit_lock_and_no_extension_past_locked_window(self) -> None:
        """Late arrivals during locked 8s cannot extend green; cap_s limit locks [cap_s-8, cap_s]."""
        with tempfile.TemporaryDirectory() as tmp:
            rou = Path(tmp) / "dyn_lock_ext.rou.xml"
            # Heavy EB_SL stream stays saturated to hit a tuned 20s limit, plus NB call waiting.
            trips = [("eb", float(i) * 1.5, ("W_to_J1", "J1_to_J2")) for i in range(32)]
            trips.append(("nb", 30.0, ("S1_to_J1", "J1_to_N1")))
            _write_route_xml(rou, trips)

            env = SafeSumoEnvironment(
                route_file=str(rou),
                num_seconds=120,
                fixed_ts=False,
                single_agent=False,
                add_system_info=False,
                add_per_agent_info=False,
                delta_time=1,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                countdown_enabled=True,
                dynamic_countdown_only=True,
            )
            try:
                env.reset(seed=88)
                ctrl = ActuatedDualRingController(env, self.cfg, dynamic_countdown_s=self.lock_s)
                ctrl.apply_tuner_params(mov_max_greens_by_j={"J1": [20] * 8})

                eb_green_len = 0
                lock_el_seen = None
                for _t in range(110):
                    acts = ctrl.select_actions()
                    k = env.traffic_signals["J1"].kernel
                    assert k is not None
                    if k.states[0] == "GREEN":
                        if lock_el_seen is None and ctrl.countdown_end_at["J1"][0] is not None:
                            lock_el_seen = int(k.elapsed[0])
                    _, _, done, _ = env.step(acts)
                    if k.states[0] == "GREEN":
                        eb_green_len += 1
                    elif eb_green_len > 0:
                        break
                    if done["__all__"]:
                        break

                self.assertEqual(lock_el_seen, 20 - self.lock_s)
                self.assertEqual(eb_green_len, 20)
                self.assertGreaterEqual(ctrl.dyn_cd_locks_limit, 1)
            finally:
                env.close()

    def test_live_validation_traffic_zero_violations_all_three_controllers(self) -> None:
        """Actuated, Coordinated-Actuated, and Stage D pass 240s validation with dynamic 8s countdown."""
        route = str(Path("demand") / "val" / "morning_seed501.rou.xml")
        spec = load_dual_ring_spec(self.cfg)
        foes = load_network_foes(self.cfg["network"]["net_file"])
        j_ids = list(self.cfg["network"]["junction_ids"])

        with tempfile.TemporaryDirectory() as tmp:
            for name, runner in (
                ("actuated_dual_ring", run_actuated_episode),
                ("coordinated_actuated", run_coord_actuated_episode),
            ):
                traces: dict[str, list[str]] = {j: [] for j in j_ids}

                def _cb(_sim_t, states, tr=traces):
                    for j_id, st in states.items():
                        tr[j_id].append(st)

                trip_xml = Path(tmp) / f"{name}.xml"
                info = runner(
                    route_file=route,
                    seed=501,
                    total_seconds=240,
                    step_callback=_cb,
                    tripinfo_file=str(trip_xml),
                    scenario="morning",
                    dynamic_countdown_s=self.lock_s,
                    dynamic_countdown_effect=True,
                )
                viols = check_dual_ring_trace_safety(
                    traces, foes, self.cfg["signal_timings"], spec=spec
                )
                self.assertEqual(viols, 0, msg=f"{name} had {viols} safety violations")
                self.assertGreater(info["countdown_boosted_vehicles_total"], 0)
                self.assertGreater(
                    info["dyn_cd_locks_gap_or_force"] + info["dyn_cd_locks_limit"], 0
                )

            traces_sd: dict[str, list[str]] = {j: [] for j in j_ids}

            def _cb_sd(_sim_t, states):
                for j_id, st in states.items():
                    traces_sd[j_id].append(st)

            sd_env = StageDCorridorEnv(
                route_file=route,
                num_seconds=240,
                sumo_seed=501,
                step_callback=_cb_sd,
                dynamic_countdown_s=self.lock_s,
                dynamic_countdown_effect=True,
            )
            try:
                obs, _ = sd_env.reset(seed=501)
                self.assertEqual(obs.shape, sd_env.observation_space.shape)
                zero_act = np.zeros(sd_env.action_space.shape, dtype=np.float32)
                done = False
                while not done:
                    obs, _r, term, trunc, _info = sd_env.step(zero_act)
                    done = bool(term or trunc)
                assert sd_env.controller is not None
                stats = sd_env.controller.get_dynamic_countdown_stats()
                viols_sd = check_dual_ring_trace_safety(
                    traces_sd, foes, self.cfg["signal_timings"], spec=spec
                )
                self.assertEqual(viols_sd, 0, msg=f"stage_d had {viols_sd} violations")
                self.assertGreater(stats["countdown_boosted_vehicles_total"], 0)
            finally:
                sd_env.close()


if __name__ == "__main__":
    unittest.main()
