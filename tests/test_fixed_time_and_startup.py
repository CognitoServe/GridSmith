"""Unit and integration tests for Webster dual-ring Fixed-Time plans and SUMO startupDelay."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import actuated_dual_ring, coordinated_fixed_time, fixed_time, max_pressure, scats
from baselines.calibrate_startup import run_single_queue_discharge
from baselines.coordinated_fixed_time import compute_green_wave_lags
from baselines.fixed_time import build_dual_ring_timeline, compute_webster_dual_ring_plan
from baselines.scats import compute_scats_offsets, compute_scats_splits, step_scats_cycle
from baselines.run_baselines import (
    compute_entry_backlog_trend,
    count_demand_in_window,
    prepare_route_with_startup_delay,
    read_route_startup_delay,
)
from envs.safe_env import (
    NullObservationFunction,
    SafeSumoEnvironment,
    check_dual_ring_trace_safety,
    load_config,
    load_dual_ring_spec,
    load_network_foes,
)


def _slots_to_trace(
    slots: list[tuple[frozenset[int], list[str], list[int]]],
    spec,
    junction_ids: list[str],
    lags: dict[str, int] | None = None,
    cycles: int = 2,
) -> dict[str, list[str]]:
    """Expand 1-second circular timeline slots into full per-junction SUMO signal strings."""
    cycle_s = len(slots)
    mov_to_char = {"GREEN": "G", "YELLOW": "y", "CLEARING": "r", "RED": "r"}
    trace: dict[str, list[str]] = {j_id: [] for j_id in junction_ids}
    for j_id in junction_ids:
        lag = int((lags or {}).get(j_id, 0))
        for step_t in range(cycles * cycle_s):
            _, m_states, _ = slots[(step_t - lag) % cycle_s]
            sig = ["r"] * spec.num_links
            for m_idx, st in enumerate(m_states):
                ch = mov_to_char[st]
                for link_idx in spec.link_groups[m_idx]:
                    sig[link_idx] = ch
            trace[j_id].append("".join(sig))
    return trace


def _write_single_stop_car_route(path: Path) -> None:
    """Create a 1-car deterministic route where car v0 stops at J1 red light before green."""
    path.write_text(
        "\n".join(
            [
                '<?xml version="1.0" encoding="UTF-8"?>',
                "<routes>",
                '    <vType id="car" accel="2.6" decel="4.5" sigma="0.0" length="4.5" minGap="2.5" maxSpeed="13.89"/>',
                '    <route id="eb" edges="W_to_J1 J1_to_J2"/>',
                '    <vehicle id="v0" type="car" route="eb" depart="14.0" departLane="1" departPos="460.0" departSpeed="0.0"/>',
                "</routes>",
                "",
            ]
        ),
        encoding="utf-8",
    )


class FixedTimeAndStartupTests(unittest.TestCase):
    """Verify dual-ring Webster timing math, safety traces, and SUMO startupDelay physics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.spec = load_dual_ring_spec(cls.cfg)
        cls.foes = load_network_foes(str(ROOT / cls.cfg["network"]["net_file"]))

    def test_webster_dual_ring_plans_undersaturated_and_symmetric(self) -> None:
        """All 3 scenario plans must obey [min_green, max_green], keep v/c < 0.90, and mirror peaks."""
        min_g = int(self.cfg["signal_timings"]["min_green"])
        max_g = int(self.cfg["signal_timings"]["max_green"])

        plans_0 = {
            sc: compute_webster_dual_ring_plan(self.cfg, scenario=sc, startup_delay_s=0.0)
            for sc in ("morning", "evening", "offpeak")
        }
        plans_3 = {
            sc: compute_webster_dual_ring_plan(self.cfg, scenario=sc, startup_delay_s=3.0)
            for sc in ("morning", "evening", "offpeak")
        }

        for sc, plan in plans_0.items():
            self.assertLess(plan["max_vc"], 0.90, f"{sc} exceeds 90% v/c even at 0 s startup delay")
            for mov, g in plan["movement_greens"].items():
                self.assertGreaterEqual(g, min_g, f"{sc} {mov} green below min_green")
                self.assertLessEqual(g, max_g, f"{sc} {mov} green above max_green")

        for sc, plan in plans_3.items():
            self.assertLess(plan["max_vc"], 0.90, f"{sc} exceeds 90% v/c at 3 s startup delay")

        m_g = plans_0["morning"]["movement_greens"]
        e_g = plans_0["evening"]["movement_greens"]
        self.assertEqual(plans_0["morning"]["cycle_length_s"], plans_0["evening"]["cycle_length_s"])
        self.assertEqual(m_g["EB_SL"], e_g["WB_SL"])
        self.assertEqual(m_g["EB_R"], e_g["WB_R"])
        self.assertEqual(m_g["WB_SL"], e_g["EB_SL"])
        self.assertEqual(m_g["WB_R"], e_g["EB_R"])
        self.assertLessEqual(plans_0["offpeak"]["cycle_length_s"], plans_0["morning"]["cycle_length_s"])

    def test_webster_timelines_and_offsets_zero_safety_violations(self) -> None:
        """Generated 1-second dual-ring timelines (with and without offsets) must have 0 violations."""
        timings = self.cfg["signal_timings"]
        j_ids = list(self.cfg["network"]["junction_ids"])

        for sc in ("morning", "evening", "offpeak"):
            plan = compute_webster_dual_ring_plan(self.cfg, scenario=sc)
            slots, cycle_s = build_dual_ring_timeline(
                self.spec,
                plan["movement_greens"],
                int(timings["yellow_time"]),
                int(timings["all_red_time"]),
            )
            self.assertEqual(cycle_s, plan["cycle_length_s"])

            base_trace = _slots_to_trace(slots, self.spec, j_ids, lags=None, cycles=2)
            self.assertEqual(
                check_dual_ring_trace_safety(
                    base_trace, self.foes, timings, spec=self.spec, allow_initial_mid_cycle=True
                ),
                0,
                f"Uncoordinated {sc} timeline has safety violations",
            )

            offsets = compute_green_wave_lags(self.cfg, sc)
            coord_trace = _slots_to_trace(slots, self.spec, j_ids, lags=offsets, cycles=2)
            self.assertEqual(
                check_dual_ring_trace_safety(
                    coord_trace, self.foes, timings, spec=self.spec, allow_initial_mid_cycle=True
                ),
                0,
                f"Coordinated {sc} timeline has safety violations",
            )

    def test_live_fixed_time_and_coordinated_ft_zero_violations(self) -> None:
        """Short live SUMO runs of both Webster FT and Coordinated FT must produce 0 violations."""
        demo_route = str(ROOT / "demand" / "demo.rou.xml")
        timings = self.cfg["signal_timings"]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            ft_trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            fixed_time.run_episode(
                route_file=demo_route,
                seed=501,
                total_seconds=220,
                step_callback=lambda _t, states: [ft_trace[j].append(s) for j, s in states.items()],
                tripinfo_file=str(tmp / "ft_trip.xml"),
                scenario="morning",
            )
            self.assertEqual(
                check_dual_ring_trace_safety(
                    ft_trace, self.foes, timings, spec=self.spec, allow_initial_mid_cycle=True
                ),
                0,
            )

            cft_trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            coordinated_fixed_time.run_episode(
                route_file=demo_route,
                seed=501,
                total_seconds=220,
                step_callback=lambda _t, states: [cft_trace[j].append(s) for j, s in states.items()],
                tripinfo_file=str(tmp / "cft_trip.xml"),
                scenario="evening",
            )
            self.assertEqual(
                check_dual_ring_trace_safety(
                    cft_trace, self.foes, timings, spec=self.spec, allow_initial_mid_cycle=True
                ),
                0,
            )

    def test_startup_delay_helper_and_sumo_physics(self) -> None:
        """prepare_route_with_startup_delay must set vType startupDelay and delay queue release in SUMO."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "base.rou.xml"
            dst_0 = tmp / "delay0.rou.xml"
            dst_2 = tmp / "delay2.rou.xml"
            _write_single_stop_car_route(src)

            prepare_route_with_startup_delay(src, dst_0, 0.0)
            prepare_route_with_startup_delay(src, dst_2, 2.0)

            self.assertNotIn("startupDelay", ET.parse(src).getroot().find("vType").attrib)
            self.assertEqual(ET.parse(dst_0).getroot().find("vType").attrib["startupDelay"], "0.00")
            self.assertEqual(ET.parse(dst_2).getroot().find("vType").attrib["startupDelay"], "2.00")

            eb_link = self.spec.link_groups[self.spec.movement_index["EB_SL"]][0]
            first_move_t: dict[float, int] = {}
            first_green_t: dict[float, int] = {}

            for delay_val, route_path in ((0.0, dst_0), (2.0, dst_2)):
                records: list[tuple[int, str, float]] = []
                env_ref: list[SafeSumoEnvironment] = []

                def _cb(sim_t: float, states: dict[str, str], _rec=records, _env=env_ref) -> None:
                    e = _env[0]
                    spd = e.sumo.vehicle.getSpeed("v0") if "v0" in e.sumo.vehicle.getIDList() else -1.0
                    _rec.append((int(round(sim_t)), states["J1"][eb_link], float(spd)))

                env = SafeSumoEnvironment(
                    route_file=str(route_path),
                    net_file=str(ROOT / self.cfg["network"]["net_file"]),
                    num_seconds=45,
                    fixed_ts=False,
                    single_agent=False,
                    delta_time=1,
                    min_green=8,
                    max_green=60,
                    skip_empty_movements=False,
                    spillback_enabled=False,
                    add_system_info=False,
                    add_per_agent_info=False,
                    observation_class=NullObservationFunction,
                    sumo_warnings=False,
                    sumo_seed=42,
                    step_callback=_cb,
                )
                env_ref.append(env)
                try:
                    env.reset(seed=42)
                    # Hold P5 (NB_SL+SB_SL, pair 4) for 24 s so EB_SL stays RED long enough
                    # for v0 (inserted at t=14 s) to wait stopped (>= 2 s threshold), then return to P1.
                    done = {"__all__": False}
                    while not done["__all__"]:
                        pair = 4 if int(round(env.sim_step)) < 24 else 0
                        actions = {j: pair for j in env.ts_ids}
                        _, _, done, _ = env.step(actions)
                finally:
                    env.close()

                green_times = [t for t, ch, _ in records if t >= 20 and ch == "G"]
                self.assertTrue(green_times, f"EB_SL never returned to green at delay={delay_val}")
                g0 = green_times[0]
                move_times = [t for t, ch, spd in records if t >= g0 and ch == "G" and spd > 0.1]
                self.assertTrue(move_times, f"Vehicle v0 never started moving at delay={delay_val}")
                first_green_t[delay_val] = g0
                first_move_t[delay_val] = move_times[0]

            self.assertEqual(first_green_t[0.0], first_green_t[2.0])
            self.assertLessEqual(first_move_t[0.0] - first_green_t[0.0], 1)
            self.assertEqual(first_move_t[2.0] - first_move_t[0.0], 2)

    def test_calibration_default_and_countdown_targets(self) -> None:
        """Calibrated default must give ~4 s L1 and ~2.0 s headway; countdown cuts L1 without slowing steady headway."""
        net_file = str(ROOT / self.cfg["network"]["net_file"])
        vt = self.cfg["demand"]["vehicle_type"]
        sd_cfg = self.cfg["startup_delay_study"]

        old_trials = [
            run_single_queue_discharge(
                net_file=net_file, tau=1.0, startup_delay=0.0, accel=2.6, sigma=0.5, seed=500 + s
            )
            for s in range(3)
        ]
        cal_trials = [
            run_single_queue_discharge(
                net_file=net_file,
                tau=float(vt["tau"]),
                startup_delay=float(vt["startup_delay"]),
                accel=float(vt["accel"]),
                sigma=float(vt["sigma"]),
                min_gap=float(vt["min_gap"]),
                length=float(vt["length"]),
                max_speed=float(self.cfg["network"]["main_road_speed_mps"]),
                seed=500 + s,
            )
            for s in range(3)
        ]
        cd_trials = [
            run_single_queue_discharge(
                net_file=net_file,
                tau=float(vt["tau"]),
                startup_delay=float(vt["startup_delay"]),
                accel=float(vt["accel"]),
                sigma=float(vt["sigma"]),
                min_gap=float(vt["min_gap"]),
                length=float(vt["length"]),
                max_speed=float(self.cfg["network"]["main_road_speed_mps"]),
                countdown_front_k=int(sd_cfg["countdown_front_vehicles"]),
                cd_accel=float(sd_cfg["countdown_front_accel"]),
                cd_startup_delay=float(sd_cfg["countdown_front_startup_delay"]),
                seed=500 + s,
            )
            for s in range(3)
        ]

        old_l1 = sum(r["lost_time_total_s"] for r in old_trials) / len(old_trials)
        cal_h = sum(r["headway_7_20_s"] for r in cal_trials) / len(cal_trials)
        cal_l1 = sum(r["lost_time_total_s"] for r in cal_trials) / len(cal_trials)
        cd_h = sum(r["headway_7_20_s"] for r in cd_trials) / len(cd_trials)
        cd_l1 = sum(r["lost_time_total_s"] for r in cd_trials) / len(cd_trials)

        self.assertLess(old_l1, 1.5)
        self.assertTrue(1.85 <= cal_h <= 2.15, f"Calibrated headway out of range: {cal_h}")
        self.assertTrue(3.5 <= cal_l1 <= 5.0, f"Calibrated lost time out of range: {cal_l1}")
        self.assertLess(abs(cd_h - cal_h), 0.08, "Countdown must not materially change steady headway")
        self.assertLess(cd_l1, cal_l1 - 0.8, f"Countdown L1 ({cd_l1:.2f}s) did not reduce vs base ({cal_l1:.2f}s)")
        self.assertLess(cd_l1, 3.6)

    def test_countdown_rejected_on_dynamic_and_safe_on_static(self) -> None:
        """Dynamic controllers reject countdown_enabled=True; Coordinated FT with countdown stays 0-violation."""
        val_route = str(ROOT / "demand" / "val" / "morning_seed501.rou.xml")
        timings = self.cfg["signal_timings"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(ValueError):
                max_pressure.run_episode(
                    route_file=val_route,
                    seed=501,
                    total_seconds=60,
                    step_callback=None,
                    tripinfo_file=str(tmp / "mp.xml"),
                    countdown_enabled=True,
                )
            with self.assertRaises(ValueError):
                actuated_dual_ring.run_episode(
                    route_file=val_route,
                    seed=501,
                    total_seconds=60,
                    step_callback=None,
                    tripinfo_file=str(tmp / "act.xml"),
                    countdown_enabled=True,
                )

            trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
            coordinated_fixed_time.run_episode(
                route_file=val_route,
                seed=501,
                total_seconds=220,
                step_callback=lambda _t, states: [trace[j].append(s) for j, s in states.items()],
                tripinfo_file=str(tmp / "cft_cd.xml"),
                scenario="morning",
                countdown_enabled=True,
            )
            self.assertEqual(
                check_dual_ring_trace_safety(
                    trace, self.foes, timings, spec=self.spec, allow_initial_mid_cycle=True
                ),
                0,
            )

    def test_collapse_detection_rules(self) -> None:
        """Verify entry backlog trend check and route demand/startupDelay XML readers."""
        flat = [0 if i % 7 else 1 for i in range(3600)]
        flat_res = compute_entry_backlog_trend(flat)
        self.assertFalse(flat_res["growing"])

        growing = [int(i / 60) for i in range(3600)]
        grow_res = compute_entry_backlog_trend(growing)
        self.assertTrue(grow_res["growing"])
        self.assertGreater(grow_res["end"], grow_res["start"])
        self.assertGreater(grow_res["slope_per_h"], 5.0)

        m501 = ROOT / "demand" / "val" / "morning_seed501.rou.xml"
        self.assertAlmostEqual(read_route_startup_delay(m501), float(self.cfg["demand"]["vehicle_type"]["startup_delay"]))
        demand_h = count_demand_in_window(m501, 300, 3900)
        self.assertGreater(demand_h, 2500.0)

    def test_official_max_pressure_min_green_from_config(self) -> None:
        """Official Max-Pressure uses [baselines.max_pressure].min_green (12 s) while global safety min_green remains 8 s."""
        self.assertEqual(int(self.cfg["signal_timings"]["min_green"]), 8)
        mp_min_g = int(self.cfg["baselines"]["max_pressure"]["min_green"])
        self.assertEqual(mp_min_g, 12)

        val_route = str(ROOT / "demand" / "val" / "morning_seed501.rou.xml")
        mp_timings = dict(self.cfg["signal_timings"])
        mp_timings["min_green"] = mp_min_g
        trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
        recorded_min_g: list[int] = []

        def _capture_min_green(env) -> None:
            first_ts = next(iter(env.traffic_signals.values()))
            recorded_min_g.append(int(first_ts.min_green))

        with tempfile.TemporaryDirectory() as tmpdir:
            max_pressure.run_episode(
                route_file=val_route,
                seed=501,
                total_seconds=220,
                step_callback=lambda _t, states: [trace[j].append(s) for j, s in states.items()],
                tripinfo_file=str(Path(tmpdir) / "mp_12s.xml"),
                on_start=_capture_min_green,
            )

        self.assertEqual(recorded_min_g, [mp_min_g])
        self.assertEqual(check_dual_ring_trace_safety(trace, self.foes, mp_timings, spec=self.spec), 0)

    def test_scats_cycle_logic_and_countdown_safety(self) -> None:
        """SCATS offsets, DS-based cycle steps, proportional splits, and live episode (No CD + CD) stay 0-violation."""
        j_ids = ["J1", "J2", "J3"]
        self.assertEqual(compute_scats_offsets(j_ids, 500.0, 13.89, 1250.0, 400.0), {"J1": 0, "J2": 36, "J3": 72})
        self.assertEqual(compute_scats_offsets(j_ids, 500.0, 13.89, 400.0, 1250.0), {"J3": 0, "J2": 36, "J1": 72})
        self.assertEqual(compute_scats_offsets(j_ids, 500.0, 13.89, 500.0, 500.0), {"J1": 0, "J2": 0, "J3": 0})

        self.assertGreater(step_scats_cycle(80, 1.10, 50, 150), 80)
        self.assertEqual(step_scats_cycle(80, 0.90, 50, 150), 80)
        self.assertLess(step_scats_cycle(80, 0.40, 50, 150), 80)
        self.assertEqual(step_scats_cycle(56, 0.20, 50, 150), 56)

        splits = compute_scats_splits(
            {"EB_SL": 0.35, "WB_SL": 0.12, "EB_R": 0.10, "WB_R": 0.04, "NB_SL": 0.08, "SB_SL": 0.08, "NB_R": 0.02, "SB_R": 0.02},
            cycle_s=96,
            clr=6,
            min_g=8,
            max_g=60,
        )
        for v in splits.values():
            self.assertGreaterEqual(v, 8)
            self.assertLessEqual(v, 60)

        val_route = str(ROOT / "demand" / "val" / "morning_seed501.rou.xml")
        timings = self.cfg["signal_timings"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for idx, cd in enumerate((False, True)):
                trace: dict[str, list[str]] = {j: [] for j in self.cfg["network"]["junction_ids"]}
                info = scats.run_episode(
                    route_file=val_route,
                    seed=501,
                    total_seconds=260,
                    step_callback=lambda _t, states, tr=trace: [tr[j].append(s) for j, s in states.items()],
                    tripinfo_file=str(tmp / f"scats_{idx}.xml"),
                    countdown_enabled=cd,
                )
                self.assertGreaterEqual(int(info["scats_rounds"]), 2)
                self.assertEqual(
                    check_dual_ring_trace_safety(
                        trace, self.foes, timings, spec=self.spec, allow_initial_mid_cycle=True
                    ),
                    0,
                )


if __name__ == "__main__":
    unittest.main()
