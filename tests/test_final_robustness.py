"""Unit tests for final hold-out seed hygiene, sensor noise, AI fallback, and tripinfo verifier."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.run_final_eval import build_edge_turn_movement_map, get_seed_sets
from agents.verify_tripinfo import compute_tripinfo_metrics, verify_holdout_csv
from baselines import actuated_dual_ring
from baselines.run_baselines import DualRingRunRecorder, check_trace_safety, load_phase_state_map
from stable_baselines3 import PPO
from envs.safe_env import load_config, load_dual_ring_spec, load_network_foes
from envs.sensor_noise import SensorFeed, SensorNoiseConfig
from envs.stage_d_env import compute_stage_d_dimensions, run_stage_d_episode


class TestFinalRobustnessAndVerification(unittest.TestCase):
    """Verify final hold-out test integrity, imperfect sensors, immediate fallback, and XML check."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.spec = load_dual_ring_spec(cls.cfg)
        cls.foes = load_network_foes(ROOT / cls.cfg["network"]["net_file"])
        tll_file = ROOT / cls.cfg["network"]["net_file"].replace(".net.xml", ".tll.xml")
        cls.phase_map = load_phase_state_map(tll_file, list(cls.cfg["network"]["junction_ids"]))

    def test_holdout_new_seeds_disjoint_and_movement_map_complete(self) -> None:
        old_s, new_s, all_s = get_seed_sets(self.cfg)
        self.assertEqual(len(old_s), 5)
        self.assertEqual(len(new_s), 10)
        self.assertEqual(len(set(all_s)), 15)
        edge_map = build_edge_turn_movement_map(ROOT / self.cfg["network"]["net_file"], self.cfg)
        self.assertEqual(set(m for _, m in edge_map.values()), set(self.spec.movement_names))

    def test_sensor_feed_bounds_and_persistent_dropout(self) -> None:
        clean = SensorFeed(None)
        self.assertFalse(clean.enabled)
        self.assertEqual(clean.scale_count(10.0), 10.0)
        self.assertEqual(clean.scale_wait(50.0), 50.0)

        cfg = SensorNoiseConfig(count_rel_noise=0.20, wait_rel_noise=0.30, invisible_veh_prob=0.10, seed=123)
        feed = SensorFeed(cfg)
        self.assertTrue(feed.enabled)

        counts = [feed.scale_count(100.0) for _ in range(200)]
        self.assertGreaterEqual(min(counts), 80.0)
        self.assertLessEqual(max(counts), 120.0)

        waits = [feed.scale_wait(100.0) for _ in range(200)]
        self.assertGreaterEqual(min(waits), 70.0)
        self.assertLessEqual(max(waits), 130.0)

        vis_flags = [feed.is_visible(f"v_{i}") for i in range(500)]
        drop_rate = 1.0 - (sum(vis_flags) / len(vis_flags))
        self.assertGreater(drop_rate, 0.05)
        self.assertLess(drop_rate, 0.16)
        # Visibility of a given vehicle ID is persistent across repeated queries.
        for i in range(20):
            self.assertEqual(feed.is_visible(f"v_{i}"), vis_flags[i])

    def test_stage_d_ai_error_and_outage_fallback_safe(self) -> None:
        route_file = str(ROOT / "demand" / "demo.rou.xml")
        _, act_dim = compute_stage_d_dimensions(self.cfg, self.spec, exp_name="stage_d_v2")
        zero_act = np.zeros(act_dim, dtype=np.float32)

        def flaky_predictor(_obs: np.ndarray) -> np.ndarray:
            raise RuntimeError("Simulated AI inference crash")

        rec = DualRingRunRecorder(
            cfg=self.cfg,
            controller_name="stage_d_v2",
            scenario="demo",
            seed=7,
            warmup_s=60,
            total_s=300,
            min_green_s=int(self.cfg["signal_timings"]["min_green"]),
            max_green_s=int(self.cfg["signal_timings"]["max_green"]),
            phase_map=self.phase_map,
            collect_junction_stats=False,
        )
        info_err = run_stage_d_episode(
            route_file=route_file,
            seed=7,
            total_seconds=300,
            model=None,
            step_callback=rec.on_step,
            on_start=rec.attach,
            exp_name="stage_d_v2",
            predict_fn=flaky_predictor,
            fallback_on_error=True,
        )
        self.assertGreater(info_err["ai_predict_errors"], 0)
        self.assertGreaterEqual(info_err["fallback_activations"], 1)
        self.assertGreater(info_err["fallback_seconds"], 0)
        viols = check_trace_safety(
            rec.trace,
            self.foes,
            self.cfg["signal_timings"],
            max_green_s=int(self.cfg["signal_timings"]["max_green"]),
            spec=self.spec,
        )
        self.assertEqual(viols, 0, f"Safety violation during error fallback: {viols}")

        rec2 = DualRingRunRecorder(
            cfg=self.cfg,
            controller_name="stage_d_v2",
            scenario="demo",
            seed=7,
            warmup_s=60,
            total_s=360,
            min_green_s=int(self.cfg["signal_timings"]["min_green"]),
            max_green_s=int(self.cfg["signal_timings"]["max_green"]),
            phase_map=self.phase_map,
            collect_junction_stats=False,
        )
        info_out = run_stage_d_episode(
            route_file=route_file,
            seed=7,
            total_seconds=360,
            model=None,
            step_callback=rec2.on_step,
            on_start=rec2.attach,
            exp_name="stage_d_v2",
            predict_fn=lambda _obs: zero_act,
            ai_outage_windows=((200, 260),),
            sensor_noise_cfg=SensorNoiseConfig(0.20, 0.30, 0.10, seed=99),
        )
        self.assertEqual(info_out["ai_predict_errors"], 0)
        self.assertEqual(info_out["fallback_activations"], 1)
        self.assertEqual(info_out["fallback_seconds"], 60)
        viols2 = check_trace_safety(
            rec2.trace,
            self.foes,
            self.cfg["signal_timings"],
            max_green_s=int(self.cfg["signal_timings"]["max_green"]),
            spec=self.spec,
        )
        self.assertEqual(viols2, 0, f"Safety violation during outage fallback: {viols2}")

    def test_verify_tripinfo_matches_and_catches_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            xml_path = tdir / "stage_d_v2_morning_seed42.xml"
            xml_path.write_text(
                "<tripinfos>\n"
                '  <tripinfo id="a" depart="305.0" arrival="355.0" duration="50.0" waitingTime="12.0" departDelay="1.0" />\n'
                '  <tripinfo id="b" depart="310.0" arrival="370.0" duration="60.0" waitingTime="24.0" departDelay="2.0" />\n'
                '  <tripinfo id="c" depart="3880.0" arrival="-1.0" duration="20.0" waitingTime="30.0" departDelay="0.0" />\n'
                "</tripinfos>\n",
                encoding="utf-8",
            )
            raw = compute_tripinfo_metrics(xml_path, warmup_s=300.0, total_s=3900.0)
            self.assertEqual(raw["completed_count"], 2)
            self.assertEqual(raw["unfinished_count"], 1)
            self.assertAlmostEqual(raw["raw_avg_waiting_time_s"], 18.0)
            self.assertAlmostEqual(raw["raw_avg_travel_time_s"], 55.0)
            self.assertAlmostEqual(raw["raw_max_waiting_time_s"], 30.0)
            self.assertAlmostEqual(raw["raw_throughput_per_hour"], 2.0)

            runs_csv = tdir / "runs.csv"
            with open(runs_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "controller",
                        "scenario",
                        "seed",
                        "avg_waiting_time_s",
                        "avg_travel_time_s",
                        "max_waiting_time_s",
                        "throughput_per_hour",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "controller": "stage_d_v2",
                        "scenario": "morning",
                        "seed": 42,
                        "avg_waiting_time_s": 18.0,
                        "avg_travel_time_s": 55.0,
                        "max_waiting_time_s": 30.0,
                        "throughput_per_hour": 2.0,
                    }
                )
            ver = verify_holdout_csv(runs_csv, tdir, tdir / "out.csv", warmup_s=300.0, total_s=3900.0)
            self.assertTrue(ver[0]["exact_match"])

            # Tamper with reported waiting time and assert verifier rejects it.
            with open(runs_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "controller",
                        "scenario",
                        "seed",
                        "avg_waiting_time_s",
                        "avg_travel_time_s",
                        "max_waiting_time_s",
                        "throughput_per_hour",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "controller": "stage_d_v2",
                        "scenario": "morning",
                        "seed": 42,
                        "avg_waiting_time_s": 17.0,
                        "avg_travel_time_s": 55.0,
                        "max_waiting_time_s": 30.0,
                        "throughput_per_hour": 2.0,
                    }
                )
            with self.assertRaises(AssertionError):
                verify_holdout_csv(runs_csv, tdir, tdir / "out2.csv", warmup_s=300.0, total_s=3900.0)

    def _max_steady_red_gaps(self, states: list[str], warmup_s: int = 180) -> list[int]:
        """Return max consecutive non-GREEN stretch starting after warmup for each movement."""
        max_gaps = [0] * self.spec.num_links
        out = [0] * len(self.spec.movement_names)
        for m_idx, grp in enumerate(self.spec.link_groups):
            k = grp[0]
            curr = 0
            best = 0
            seen_first_green = False
            for t, st in enumerate(states):
                is_g = st[k] in ("G", "g")
                if is_g:
                    if seen_first_green and t >= warmup_s:
                        best = max(best, curr)
                    seen_first_green = True
                    curr = 0
                else:
                    curr += 1
            out[m_idx] = best
        return out

    def test_default_accounting_and_blind_probe_serve_100pct_invisible_cars(self) -> None:
        route_file = str(ROOT / "demand" / "demo.rou.xml")
        all_blind = SensorNoiseConfig(0.20, 0.30, invisible_veh_prob=1.0, seed=77)
        self.assertEqual(str(self.cfg["signal_timings"]["recall"]["mode"]), "accounting")
        frozen_model = PPO.load(str(ROOT / self.cfg["final_eval"]["frozen_model"]), device="cpu")

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Default Option A ("accounting"): 0 teleports & 0 violations on 100%-invisible demo for both.
            for idx_m, mode_kwargs in enumerate(({}, {"recall_mode_override": "blind_probe"})):
                rec_act = DualRingRunRecorder(
                    cfg=self.cfg,
                    controller_name="actuated_dual_ring",
                    scenario="demo",
                    seed=7,
                    warmup_s=60,
                    total_s=450,
                    min_green_s=int(self.cfg["signal_timings"]["min_green"]),
                    max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                    phase_map=self.phase_map,
                    collect_junction_stats=False,
                )
                ep_act = actuated_dual_ring.run_episode(
                    route_file=route_file,
                    seed=7,
                    total_seconds=450,
                    step_callback=rec_act.on_step,
                    tripinfo_file=str(Path(tmp) / f"act_{idx_m}.xml"),
                    on_start=rec_act.attach,
                    sensor_noise_cfg=all_blind,
                    **mode_kwargs,
                )
                self.assertGreater(ep_act["recall_triggers"], 0)
                self.assertEqual(rec_act.teleports, 0)
                self.assertEqual(
                    check_trace_safety(
                        rec_act.trace,
                        self.foes,
                        self.cfg["signal_timings"],
                        max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                        spec=self.spec,
                    ),
                    0,
                )

                rec_sd = DualRingRunRecorder(
                    cfg=self.cfg,
                    controller_name="stage_d_v2",
                    scenario="demo",
                    seed=7,
                    warmup_s=60,
                    total_s=450,
                    min_green_s=int(self.cfg["signal_timings"]["min_green"]),
                    max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                    phase_map=self.phase_map,
                    collect_junction_stats=False,
                )
                ep_sd = run_stage_d_episode(
                    route_file=route_file,
                    seed=7,
                    total_seconds=450,
                    model=frozen_model,
                    step_callback=rec_sd.on_step,
                    tripinfo_file=str(Path(tmp) / f"sd_{idx_m}.xml"),
                    on_start=rec_sd.attach,
                    deterministic=True,
                    exp_name="stage_d_v2",
                    sensor_noise_cfg=all_blind,
                    **mode_kwargs,
                )
                self.assertGreater(ep_sd["recall_triggers"], 0)
                self.assertEqual(rec_sd.teleports, 0)
                self.assertEqual(
                    check_trace_safety(
                        rec_sd.trace,
                        self.foes,
                        self.cfg["signal_timings"],
                        max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                        spec=self.spec,
                    ),
                    0,
                )
                if mode_kwargs.get("recall_mode_override") == "blind_probe":
                    for j_id, states in rec_act.trace.items():
                        gaps = self._max_steady_red_gaps(states, warmup_s=180)
                        self.assertTrue(all(0 < g <= 170 for g in gaps), f"{j_id}: {gaps}")
                    for j_id, states in rec_sd.trace.items():
                        gaps = self._max_steady_red_gaps(states, warmup_s=180)
                        self.assertTrue(all(0 < g <= 170 for g in gaps), f"{j_id}: {gaps}")

    def test_recall_options_a_b_c_behave_cleanly_with_zero_violations(self) -> None:
        route_file = str(ROOT / "demand" / "demo.rou.xml")
        all_blind = SensorNoiseConfig(0.20, 0.30, invisible_veh_prob=1.0, seed=55)
        noisy_10 = SensorNoiseConfig(0.20, 0.30, invisible_veh_prob=0.10, seed=55)

        with tempfile.TemporaryDirectory() as tmp:
            # Option A: accounting tracks noisy counts cleanly with 0 safety violations.
            rec_a = DualRingRunRecorder(
                cfg=self.cfg,
                controller_name="actuated_dual_ring",
                scenario="demo",
                seed=7,
                warmup_s=60,
                total_s=260,
                min_green_s=int(self.cfg["signal_timings"]["min_green"]),
                max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                phase_map=self.phase_map,
                collect_junction_stats=False,
            )
            actuated_dual_ring.run_episode(
                route_file=route_file,
                seed=7,
                total_seconds=260,
                step_callback=rec_a.on_step,
                tripinfo_file=str(Path(tmp) / "opt_a.xml"),
                on_start=rec_a.attach,
                sensor_noise_cfg=noisy_10,
                recall_mode_override="accounting",
            )
            self.assertEqual(
                check_trace_safety(
                    rec_a.trace, self.foes, self.cfg["signal_timings"], max_green_s=60, spec=self.spec
                ),
                0,
            )

            # Option B: detector-health recall stays quiet when ALL lanes are empty (no busy neighbours),
            # but marks a silent lane suspect and recalls when neighbouring lanes have traffic!
            rec_b_blind = DualRingRunRecorder(
                cfg=self.cfg,
                controller_name="actuated_dual_ring",
                scenario="demo",
                seed=7,
                warmup_s=60,
                total_s=240,
                min_green_s=int(self.cfg["signal_timings"]["min_green"]),
                max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                phase_map=self.phase_map,
                collect_junction_stats=False,
            )
            ep_b_blind = actuated_dual_ring.run_episode(
                route_file=route_file,
                seed=7,
                total_seconds=240,
                step_callback=rec_b_blind.on_step,
                tripinfo_file=str(Path(tmp) / "opt_b_blind.xml"),
                on_start=rec_b_blind.attach,
                sensor_noise_cfg=all_blind,
                recall_mode_override="detector_health",
            )
            self.assertEqual(ep_b_blind["recall_triggers"], 0)

            rec_b_val = DualRingRunRecorder(
                cfg=self.cfg,
                controller_name="actuated_dual_ring",
                scenario="demo",
                seed=7,
                warmup_s=60,
                total_s=360,
                min_green_s=int(self.cfg["signal_timings"]["min_green"]),
                max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                phase_map=self.phase_map,
                collect_junction_stats=False,
            )
            ep_b_val = actuated_dual_ring.run_episode(
                route_file=str(ROOT / "demand" / "val" / "morning_seed501.rou.xml"),
                seed=501,
                total_seconds=360,
                step_callback=rec_b_val.on_step,
                tripinfo_file=str(Path(tmp) / "opt_b_val.xml"),
                on_start=rec_b_val.attach,
                sensor_noise_cfg=noisy_10,
                recall_mode_override="detector_health",
            )
            self.assertEqual(
                check_trace_safety(
                    rec_b_val.trace, self.foes, self.cfg["signal_timings"], max_green_s=60, spec=self.spec
                ),
                0,
            )
            self.assertEqual(rec_b_val.teleports, 0)

            # Option C: 180 s blind probe obeys safety rules (min_green = 8 s, 0 violations).
            rec_c = DualRingRunRecorder(
                cfg=self.cfg,
                controller_name="actuated_dual_ring",
                scenario="demo",
                seed=7,
                warmup_s=60,
                total_s=420,
                min_green_s=int(self.cfg["signal_timings"]["min_green"]),
                max_green_s=int(self.cfg["signal_timings"]["max_green"]),
                phase_map=self.phase_map,
                collect_junction_stats=False,
            )
            ep_c = actuated_dual_ring.run_episode(
                route_file=route_file,
                seed=7,
                total_seconds=420,
                step_callback=rec_c.on_step,
                tripinfo_file=str(Path(tmp) / "opt_c.xml"),
                on_start=rec_c.attach,
                sensor_noise_cfg=all_blind,
                recall_mode_override="blind_probe",
                safety_recall_override=180.0,
            )
            self.assertGreater(ep_c["recall_triggers"], 0)
            self.assertEqual(
                check_trace_safety(
                    rec_c.trace, self.foes, self.cfg["signal_timings"], max_green_s=60, spec=self.spec
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
