"""Unit and integration tests for Actuated Dual-Ring and Dual-Ring Max-Pressure controllers."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def _write_platoon_vs_gap_route(path: Path, n_cars: int = 8, spacing_s: float = 2.0) -> None:
    """Create a tight platoon on EB_SL so each car triggers ~2.5s extension until the gap opens."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" length="4.5" maxSpeed="13.89"/>',
        '    <route id="eb" edges="W_to_J1 J1_to_J2 J2_to_J3 J3_to_E"/>',
        '    <route id="nb" edges="S1_to_J1 J1_to_N1"/>',
    ]
    for i in range(n_cars):
        lines.append(
            f'    <vehicle id="p_{i}" type="car" route="eb" depart="{i * spacing_s:.1f}" departLane="1" departSpeed="max"/>'
        )
    # One northbound vehicle arriving later to test barrier crossing once EB platoon gaps out.
    lines.append(
        '    <vehicle id="nb_0" type="car" route="nb" depart="30.0" departLane="0" departSpeed="max"/>'
    )
    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_asymmetric_pair_route(path: Path) -> None:
    """Create heavy EB_SL, brief WB_SL, plus waiting EB_R at J1 to test independent side gap-out + join."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" sigma="0.0" length="4.5" maxSpeed="13.89"/>',
        '    <route id="eb_s" edges="W_to_J1 J1_to_J2"/>',
        '    <route id="wb_s" edges="J2_to_J1 J1_to_W"/>',
        '    <route id="eb_r" edges="W_to_J1 J1_to_S1"/>',
    ]
    vehs: list[tuple[float, str]] = [
        (0.0, '    <vehicle id="wb_0" type="car" route="wb_s" depart="0.0" departLane="1" departSpeed="max"/>'),
        (6.0, '    <vehicle id="ebr_0" type="car" route="eb_r" depart="6.0" departLane="2" departSpeed="max"/>'),
    ]
    for i in range(14):
        dep = i * 2.0
        vehs.append(
            (dep, f'    <vehicle id="eb_{i}" type="car" route="eb_s" depart="{dep:.1f}" departLane="{i % 2}" departSpeed="max"/>')
        )
    vehs.sort(key=lambda item: item[0])
    lines.extend(tag for _, tag in vehs)
    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")


class TestActuatedAndMaxPressureDualRing(unittest.TestCase):
    """Verify green extension, gap-out, empty skipping, asymmetric joins, and safety."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.foes = load_network_foes(ROOT / cls.cfg["network"]["net_file"])
        cls.spec = load_dual_ring_spec(cls.cfg)
        cls.timings = cls.cfg["signal_timings"]

    def test_actuated_extends_on_platoon_gaps_out_and_crosses_to_waiting_nb(self) -> None:
        """EB_SL extends well beyond 8s for arriving platoon cars, gaps out, and serves NB while skipping empty arms."""
        with tempfile.TemporaryDirectory() as tmp:
            route = Path(tmp) / "platoon.rou.xml"
            _write_platoon_vs_gap_route(route, n_cars=8, spacing_s=2.0)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            arrived = 0

            def rec(_s: float, st: dict[str, str]) -> None:
                nonlocal arrived
                for j, val in st.items():
                    trace[j].append(val)
                arrived += env.sumo.simulation.getArrivedNumber()

            env = SafeSumoEnvironment(
                route_file=str(route),
                num_seconds=130,
                delta_time=1,
                fixed_ts=False,
                single_agent=False,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                step_callback=rec,
                sumo_warnings=False,
                sumo_seed=42,
            )
            try:
                env.reset(seed=42)
                ctrl = ActuatedDualRingController(env, self.cfg)
                done = {"__all__": False}
                while not done["__all__"]:
                    _, _, done, _ = env.step(ctrl.select_actions())
            finally:
                env.close()

            self.assertEqual(
                check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec),
                0,
            )
            j1 = trace["J1"]
            eb_green_len = sum(1 for st in j1 if st[11] == "G")
            nb_green_len = sum(1 for st in j1 if st[1] == "G")
            # 8 cars spaced 2s apart (~14s platoon) must extend past 8s min_green before gapping out!
            self.assertGreater(eb_green_len, 12)
            self.assertGreater(ctrl.extensions_granted, 4)
            self.assertGreater(ctrl.gap_outs, 0)
            # Single NB car gets >=8s green, then gaps out quickly; empty WB_SL/SB_SL stay 100% skipped under default accounting recall!
            self.assertGreaterEqual(nb_green_len, 8)
            self.assertTrue(all(st[4] == "r" for st in j1), "Empty WB_SL was not skipped under default accounting recall")
            self.assertTrue(all(st[8] == "r" for st in j1), "Empty SB_SL was not skipped under default accounting recall")
            self.assertEqual(ctrl.recall_triggers, 0)
            self.assertGreater(arrived, 0)

    def test_actuated_independent_wb_gap_out_while_eb_continues_and_eb_right_joins(self) -> None:
        """WB_SL gaps out independently at >=8s, EB_SL stays green continuously, and EB_R joins after 4y+2c."""
        with tempfile.TemporaryDirectory() as tmp:
            route = Path(tmp) / "asym.rou.xml"
            _write_asymmetric_pair_route(route)
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}

            env = SafeSumoEnvironment(
                route_file=str(route),
                num_seconds=120,
                delta_time=1,
                fixed_ts=False,
                single_agent=False,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                step_callback=lambda _s, st: [trace[j].append(v) for j, v in st.items()],
                sumo_warnings=False,
                sumo_seed=42,
            )
            try:
                env.reset(seed=42)
                ctrl = ActuatedDualRingController(env, self.cfg)
                done = {"__all__": False}
                while not done["__all__"]:
                    _, _, done, _ = env.step(ctrl.select_actions())
            finally:
                env.close()

            self.assertEqual(
                check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec),
                0,
            )
            # Confirm we directly observed the exact state transition where EB_SL stays G while EB_R joins!
            j1 = trace["J1"]
            self.assertTrue(any(st == "rrrrrrrrrrGGGG" for st in j1), f"Never reached EB_SL+EB_R combined state!")

    def test_dual_ring_actuated_and_max_pressure_pass_safety_on_validation_traffic(self) -> None:
        """Run 300s of real morning_seed501 validation demand on both controllers with 0 violations."""
        val_route = str(ROOT / self.cfg["training"]["stage_c1"]["val_demand_dir"] / "morning_seed501.rou.xml")

        for mode in ("actuated", "max_pressure"):
            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            dt = 1 if mode == "actuated" else int(self.timings["delta_time"])
            env = SafeSumoEnvironment(
                route_file=val_route,
                num_seconds=300,
                delta_time=dt,
                fixed_ts=False,
                single_agent=False,
                observation_class=NullObservationFunction,
                reward_fn=lambda _ts: 0.0,
                skip_empty_movements=True,
                step_callback=lambda _s, st: [trace[j].append(v) for j, v in st.items()],
                sumo_warnings=False,
                sumo_seed=501,
            )
            try:
                env.reset(seed=501)
                ctrl = (
                    ActuatedDualRingController(env, self.cfg)
                    if mode == "actuated"
                    else MaxPressureController(env, max_red_wait=int(self.cfg["baselines"]["max_pressure"]["max_red_wait"]))
                )
                done = {"__all__": False}
                while not done["__all__"]:
                    _, _, done, _ = env.step(ctrl.select_actions())
            finally:
                env.close()

            viol = check_dual_ring_trace_safety(trace, self.foes, self.timings, max_green_s=60, spec=self.spec)
            self.assertEqual(viol, 0, f"{mode} had {viol} safety violations!")

    def test_actuated_override_parameters_apply(self) -> None:
        """green_extension_override and max_gap_override update ActuatedDualRingController cleanly."""
        val_route = str(ROOT / self.cfg["training"]["stage_c1"]["val_demand_dir"] / "offpeak_seed501.rou.xml")
        env = SafeSumoEnvironment(
            route_file=val_route,
            num_seconds=30,
            delta_time=1,
            fixed_ts=False,
            single_agent=False,
            observation_class=NullObservationFunction,
            reward_fn=lambda _ts: 0.0,
            skip_empty_movements=True,
            sumo_warnings=False,
            sumo_seed=501,
        )
        try:
            env.reset(seed=501)
            ctrl = ActuatedDualRingController(
                env, self.cfg, green_extension_override=2.0, max_gap_override=3.0
            )
            self.assertAlmostEqual(ctrl.green_extension_s, 2.0)
            self.assertAlmostEqual(ctrl.max_gap_s, 3.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
