"""Unit tests for v8.1 roundabout off-by-one fix and synchronised-pair option.

Verifies:
  1. ActuatedRoundaboutController cap of N seconds emits EXACTLY N seconds of green
     for N in [8, 9, 10, 12, 15, 20, 30, 45, 58, 60] (no +1 s off-by-one).
  2. RoundaboutKernel / FixedTimeRoundaboutController also emits EXACTLY N seconds
     for N in [8, 10, 12, 20, 58, 60] (including min_green = 8 s).
  3. Zero RoundaboutSafetyAuditor violations (exact 4 s yellow, 2 s all-red, no conflicts).
  4. synchronized_pairs=True releases both opposite entries together on the same tick
     even when one side has 0 waiting vehicles, and retires them together on cap.
  5. synchronized_pairs=False (default) keeps backward-compatible per-entry gating.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    RoundaboutSafetyAuditor,
    parse_roundabout_specs,
)

ROOT = Path(__file__).resolve().parent.parent
NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"


class _FakeLane:
    def __init__(self, active_lanes: set[str]) -> None:
        self.active_lanes = active_lanes

    def getLastStepVehicleIDs(self, lid: str) -> list[str]:
        return [f"v_{lid}"] if lid in self.active_lanes else []


class _FakeVehicle:
    def getSpeed(self, vid: str) -> float:
        return 0.0  # stopped car holding continuous call

    def getLanePosition(self, vid: str) -> float:
        return 100.0

    def getAccumulatedWaitingTime(self, vid: str) -> float:
        return 0.0

    def getRoute(self, vid: str) -> list[str]:
        return []


class _FakeSumo:
    def __init__(self, active_lanes: set[str]) -> None:
        self.lane = _FakeLane(active_lanes)
        self.vehicle = _FakeVehicle()


class TestRoundaboutV81Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = parse_roundabout_specs(NET, META)
        cls.d1_spec = {"D1": cls.specs["D1"]}

    def _measure_green_runs(self, ctrl, fake_sumo, j_id: str, arm: str, n_ticks: int = 160) -> tuple[list[int], int]:
        aud = RoundaboutSafetyAuditor({"D1": self.specs[j_id]})
        runs: list[int] = []
        cur = 0
        for t in range(n_ticks):
            out = ctrl.step_all(fake_sumo, {})
            aud.check_tick(t, out)
            if "G" in out[j_id][self.specs[j_id].tls_ids[arm]]:
                cur += 1
            elif cur > 0:
                runs.append(cur)
                cur = 0
        return runs, len(aud.violations)

    def test_fixed_time_exact_green_durations(self) -> None:
        sp = self.specs["D1"]
        fake = _FakeSumo(set(sp.approach_lanes["NW"]))
        for cap in (8, 10, 12, 20, 58, 60):
            ctrl = FixedTimeRoundaboutController(self.d1_spec, {"D1": (cap, 10)}, ring_full_enabled=False)
            runs, n_viol = self._measure_green_runs(ctrl, fake, "D1", "NW", n_ticks=cap + 40)
            self.assertEqual(n_viol, 0, f"FT cap={cap} had violations")
            self.assertGreaterEqual(len(runs), 1)
            self.assertEqual(runs[0], cap, f"FT cap={cap} emitted {runs[0]} s instead of {cap} s")

    def test_actuated_exact_green_durations_no_off_by_one(self) -> None:
        sp = self.specs["D1"]
        # Continuous call on NW and NE so controller hits its configured caps cleanly
        active = set(sp.approach_lanes["NW"]) | set(sp.approach_lanes["NE"])
        fake = _FakeSumo(active)
        for cap in (8, 9, 10, 12, 15, 20, 30, 45, 58, 60):
            ctrl = ActuatedRoundaboutController(
                self.d1_spec,
                ring_full_enabled=False,
                cross_fairness_wait_s=0.0,
                synchronized_pairs=True,
                hold_clamp_max_s=60.0,
            )
            ctrl.apply_tuner_params(
                entry_caps_by_j={"D1": [cap, cap, 10, 10]},
                main_min_hold_by_j={"D1": float(cap)},
                cross_min_hold_by_j={"D1": 10.0},
                ext_by_j={"D1": 5.0},
                gap_by_j={"D1": 8.0},
            )
            runs, n_viol = self._measure_green_runs(ctrl, fake, "D1", "NW", n_ticks=cap + 40)
            self.assertEqual(n_viol, 0, f"Actuated cap={cap} had violations")
            self.assertGreaterEqual(len(runs), 1)
            self.assertEqual(runs[0], cap, f"Actuated cap={cap} emitted {runs[0]} s instead of {cap} s")

            # Also verify CROSS entry (cap=10) matches exact 10 s
            ctrl2 = ActuatedRoundaboutController(
                self.d1_spec,
                ring_full_enabled=False,
                cross_fairness_wait_s=0.0,
                synchronized_pairs=True,
                hold_clamp_max_s=60.0,
            )
            ctrl2.apply_tuner_params(
                entry_caps_by_j={"D1": [10, 10, cap, cap]},
                main_min_hold_by_j={"D1": 10.0},
                cross_min_hold_by_j={"D1": float(cap)},
                ext_by_j={"D1": 5.0},
                gap_by_j={"D1": 8.0},
            )
            c_runs, c_viol = self._measure_green_runs(ctrl2, fake, "D1", "NE", n_ticks=cap + 55)
            self.assertEqual(c_viol, 0, f"Actuated CROSS cap={cap} had violations")
            self.assertGreaterEqual(len(c_runs), 1)
            self.assertEqual(c_runs[0], cap, f"Actuated CROSS cap={cap} emitted {c_runs[0]} s instead of {cap} s")

    def test_synchronized_pairs_releases_and_retires_opposite_together(self) -> None:
        sp = self.specs["D1"]
        # Call on NW ONLY — SE is completely empty!
        fake = _FakeSumo(set(sp.approach_lanes["NW"]))

        # Default (synchronized_pairs=False): SE stays RED while NW gets GREEN
        ctrl_off = ActuatedRoundaboutController(self.d1_spec, ring_full_enabled=False, synchronized_pairs=False)
        self.assertFalse(ctrl_off.synchronized_pairs)
        ctrl_off.apply_tuner_params(entry_caps_by_j={"D1": [12, 12, 10, 10]})
        out0 = ctrl_off.step_all(fake, {})
        self.assertIn("G", out0["D1"][sp.tls_ids["NW"]])
        self.assertNotIn("G", out0["D1"][sp.tls_ids["SE"]])

        # synchronized_pairs=True: BOTH NW and SE start GREEN on tick 0 and turn YELLOW together on tick 12!
        ctrl_on = ActuatedRoundaboutController(
            self.d1_spec,
            ring_full_enabled=False,
            cross_fairness_wait_s=0.0,
            synchronized_pairs=True,
            hold_clamp_max_s=60.0,
        )
        ctrl_on.apply_tuner_params(
            entry_caps_by_j={"D1": [12, 12, 10, 10]},
            main_min_hold_by_j={"D1": 12.0},
        )
        aud = RoundaboutSafetyAuditor(self.d1_spec)
        nw_seq, se_seq = [], []
        for t in range(20):
            out = ctrl_on.step_all(fake, {})
            aud.check_tick(t, out)
            nw_seq.append(out["D1"][sp.tls_ids["NW"]][0])
            se_seq.append(out["D1"][sp.tls_ids["SE"]][0])
        self.assertEqual(len(aud.violations), 0)
        self.assertEqual(nw_seq, se_seq, "Opposite entries must start, hold, and turn yellow on exact same ticks")
        self.assertEqual(nw_seq[:18].count("G"), 12, f"Expected exact 12 G ticks in first 18s, got {nw_seq[:18].count('G')}: {nw_seq}")
        self.assertEqual(nw_seq[12], "y")
        self.assertEqual(nw_seq[16], "r")


if __name__ == "__main__":
    unittest.main()
