"""Parameter-shared RESIDUAL learned policy for 6 signalised roundabouts (v5 Part 2d).

ONE network used at all 6 roundabouts (D1-D3 Dakshin, U1-U3 Udyog), outputting RESIDUAL
adjustments AROUND the black-box-optimised base plan (c), INCLUDING green_extension,
gap, per-entry caps, cycle delta, offset trim, and coord_strength!

Per-roundabout observation (59-D, clipped to [-2.5, 2.5]):
  - 16: own 4 entries x [flow/1800, h_mean/25, maxW/120, ring_occ_ahead]
  -  2: junction-type id [is_dakshin_3l, is_udyog_2l]
  - 32: 4 padded neighbour slots (NW, SE, SW, NE) x [mask, nb_is_D, in_halted/25, in_moving/25,
        out_fullness, nb_main_h/25, nb_cross_h/25, nb_ring_occ] (zeroed if absent or comm-dropped!)
  -  9: context [last_cyc/120, last_cs, own_pend/25, base_cyc/120, base_ext/3, base_gap/3,
        is_morning, is_evening, is_offpeak]

Per-roundabout residual action (9-D in [-1, 1]):
  - 0..3: delta entry max-green caps around bb_opt base (+-16 s, clipped [8, 60])
  -    4: delta green_extension_s around bb_opt base (+-1.0 s, clipped [0.5, 4.0])
  -    5: delta max_gap_s around bb_opt base (+-1.2 s, clipped [1.0, 5.0])
  -    6: delta cycle_s (+-16 s, averaged across 6 roundabouts, clipped [45, 140])
  -    7: delta offset trim (+-15 s, anchored D1 = 0)
  -    8: delta coord_strength (+-0.35, averaged across 6 roundabouts, clipped [0, 1])
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import traci

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    RoundaboutSafetyAuditor,
    RoundaboutSpec,
    parse_roundabout_specs,
)
from envs.sensor_noise import SensorFeed, SensorNoiseConfig

ROOT = Path(__file__).resolve().parent.parent
NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"

J_IDS: tuple[str, ...] = ("D1", "D2", "D3", "U1", "U2", "U3")
NBR_DIRS: tuple[str, ...] = ("NW", "SE", "SW", "NE")
GRID_NBR: dict[str, dict[str, Optional[str]]] = {
    "D1": {"NW": None, "SE": "D2", "SW": None, "NE": "U1"},
    "D2": {"NW": "D1", "SE": "D3", "SW": None, "NE": "U2"},
    "D3": {"NW": "D2", "SE": None, "SW": None, "NE": "U3"},
    "U1": {"NW": None, "SE": "U2", "SW": "D1", "NE": None},
    "U2": {"NW": "U1", "SE": "U3", "SW": "D2", "NE": None},
    "U3": {"NW": "U2", "SE": None, "SW": "D3", "NE": None},
}
RB_OBS_DIM = 16 + 2 + 4 * 8 + 12  # 62 (added base_hold, base_cthr, base_mincyc)
RB_ACT_DIM = 12

STUB_TO_RB = {
    "D_NW_to_D1": "D1", "S1_SW_to_D1": "D1", "S2_SW_to_D2": "D2",
    "D_SE_to_D3": "D3", "S3_SW_to_D3": "D3", "U_NW_to_U1": "U1",
    "S1_NE_to_U1": "U1", "S2_NE_to_U2": "U2", "U_SE_to_U3": "U3", "S3_NE_to_U3": "U3",
}


def _pending_by_rb(sumo, cache: dict[str, str]) -> dict[str, int]:
    c = {j: 0 for j in J_IDS}
    for vid in sumo.simulation.getPendingVehicles():
        j = cache.get(vid)
        if j is None:
            try:
                rt = sumo.vehicle.getRoute(vid)
                j = STUB_TO_RB.get(rt[0], "") if rt else ""
            except Exception:
                j = ""
            cache[vid] = j
        if j in c:
            c[j] += 1
    return c


def decode_rb6_residual(acts_6x9: np.ndarray, base_p: dict[str, Any]) -> dict[str, Any]:
    arr = np.clip(np.asarray(acts_6x9, dtype=np.float32), -1.0, 1.0)
    base_cyc = float(base_p["cycle_s"])
    base_cs = float(base_p["coord_strength"])
    base_off = {
        "D1": 0.0, "D2": float(base_p["off_d2"]), "D3": float(base_p["off_d3"]),
        "U1": float(base_p["off_u1"]), "U2": float(base_p["off_u2"]), "U3": float(base_p["off_u3"]),
    }
    caps, exts, gaps, trims, holds, cthrs, mcycs = {}, {}, {}, {}, {}, {}, {}
    cyc_ds, cs_ds = [], []
    for ji, j in enumerate(J_IDS):
        a = arr[ji]
        is_d = j.startswith("D")
        bc = base_p["d_caps"] if is_d else base_p["u_caps"]
        caps[j] = [int(round(np.clip(float(bc[i]) + float(a[i]) * 16.0, 8.0, 60.0))) for i in range(4)]
        be = float(base_p["d_ext"] if is_d else base_p["u_ext"])
        bg = float(base_p["d_gap"] if is_d else base_p["u_gap"])
        bh = float(base_p.get("d_main_hold_s" if is_d else "u_main_hold_s", 0.0))
        bct = float(base_p.get("d_cross_thr" if is_d else "u_cross_thr", 1))
        bmc = float(base_p.get("min_cycle_s", 0.0))
        exts[j] = float(np.clip(be + float(a[4]) * 1.0, 0.5, 4.0))
        gaps[j] = float(np.clip(bg + float(a[5]) * 1.2, 1.0, 5.0))
        cyc_ds.append(float(a[6]) * 16.0)
        trims[j] = float(a[7]) * 15.0
        cs_ds.append(float(a[8]) * 0.35)
        holds[j] = float(np.clip(bh + float(a[9]) * 16.0, 0.0, 55.0))
        cthrs[j] = int(round(np.clip(bct + float(a[10]) * 3.0, 1.0, 10.0)))
        mcycs[j] = float(np.clip(bmc + float(a[11]) * 24.0, 0.0, 120.0))
    cyc = float(int(round(np.clip(base_cyc + float(np.mean(cyc_ds)), 45.0, 140.0))))
    anc = trims["D1"]
    offs = {j: (0.0 if j == "D1" else float((base_off[j] + trims[j] - anc) % cyc)) for j in J_IDS}
    cs = float(np.clip(base_cs + float(np.mean(cs_ds)), 0.0, 1.0))
    return {"entry_caps_by_j": caps, "ext_by_j": exts, "gap_by_j": gaps,
            "offsets_by_j": offs, "cycle_s": cyc, "coord_strength": cs,
            "main_min_hold_by_j": holds, "cross_call_threshold_by_j": cthrs, "min_cycle_by_j": mcycs}


class _RBTracker:
    def __init__(self, specs: dict[str, RoundaboutSpec], sensor: SensorFeed) -> None:
        self.specs = specs
        self.sensor = sensor
        self.prev_v: dict[str, list[set[str]]] = {j: [set() for _ in range(4)] for j in J_IDS}
        self.orig_cache: dict[str, str] = {}
        self.reset({j: 0 for j in J_IDS})

    def reset(self, pend_by_j: dict[str, int]) -> None:
        self.ticks = 0
        self.served = {j: np.zeros(4, dtype=np.float64) for j in J_IDS}
        self.h_sum = {j: np.zeros(4, dtype=np.float64) for j in J_IDS}
        self.mw = {j: np.zeros(4, dtype=np.float64) for j in J_IDS}
        self.j_hsum = {j: 0.0 for j in J_IDS}
        self.j_exsum = {j: 0.0 for j in J_IDS}
        self.p_start = dict(pend_by_j)
        self.tel = 0
        self.col = 0

    def tick(self, sumo, ctrl: ActuatedRoundaboutController) -> None:
        self.ticks += 1
        self.tel += int(sumo.simulation.getStartingTeleportNumber())
        self.col += int(sumo.simulation.getCollidingVehiclesNumber())
        for j in J_IDS:
            k = ctrl.kernels[j]
            for i, arm in enumerate(ENTRY_ORDER):
                cv: set[str] = set()
                hi = 0
                mwi = 0.0
                for lid in k.spec.approach_lanes[arm]:
                    vids = self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)
                    for vid in vids:
                        cv.add(vid)
                        if float(sumo.vehicle.getSpeed(vid)) < 0.1:
                            hi += 1
                        w = float(sumo.vehicle.getAccumulatedWaitingTime(vid))
                        if self.sensor.enabled:
                            w = self.sensor.scale_wait(w)
                        if w > mwi:
                            mwi = w
                        if w > 90.0:
                            self.j_exsum[j] += (w - 90.0)
                self.h_sum[j][i] += hi
                self.j_hsum[j] += hi
                if mwi > self.mw[j][i]:
                    self.mw[j][i] = mwi
                if k.states[i] in ("GREEN", "YELLOW"):
                    self.served[j][i] += len(self.prev_v[j][i] - cv)
                self.prev_v[j][i] = cv

    def build_obs(
        self, sumo, ctrl: ActuatedRoundaboutController, vsc: dict[str, float],
        base_p: dict[str, Any], scenario: str, pend_by_j: dict[str, int],
        comm_drop: Optional[set[str]] = None,
    ) -> np.ndarray:
        dt = max(1.0, float(self.ticks))
        drop = comm_drop or set()
        obs = np.zeros((6, RB_OBS_DIM), dtype=np.float32)
        sc_oh = [1.0 if scenario == "morning" else 0.0, 1.0 if scenario == "evening" else 0.0, 1.0 if scenario == "offpeak" else 0.0]
        for ji, j in enumerate(J_IDS):
            k = ctrl.kernels[j]
            is_d = 1.0 if j.startswith("D") else 0.0
            f: list[float] = []
            for i in range(4):
                f.extend([
                    self.served[j][i] * (3600.0 / dt) / 1800.0,
                    (self.h_sum[j][i] / dt) / 25.0,
                    self.mw[j][i] / 120.0,
                    float(k.ring_and_exit_occupancy(sumo, i, vsc)),
                ])
            f.extend([is_d, 1.0 - is_d])
            for d_name in NBR_DIRS:
                nb = GRID_NBR[j][d_name]
                if nb is None or j in drop or nb in drop:
                    f.extend([0.0] * 8)
                    continue
                nb_is_d = 1.0 if nb.startswith("D") else 0.0
                # Approach into j from nb
                in_arm = {"NW": "NW", "SE": "SE", "SW": "SW", "NE": "NE"}[d_name]
                hl = mv = 0
                for lid in k.spec.approach_lanes[in_arm]:
                    for vid in (self.sensor.lane_vehicle_ids(sumo, lid) if self.sensor.enabled else sumo.lane.getLastStepVehicleIDs(lid)):
                        if float(sumo.vehicle.getSpeed(vid)) < 0.1:
                            hl += 1
                        else:
                            mv += 1
                f.extend([
                    1.0, nb_is_d, hl / 25.0, mv / 25.0,
                    float(k.ring_and_exit_occupancy(sumo, ENTRY_ORDER.index(in_arm), vsc)),
                    float(0.5 * (self.h_sum[nb][0] + self.h_sum[nb][1]) / dt) / 25.0,
                    float(0.5 * (self.h_sum[nb][2] + self.h_sum[nb][3]) / dt) / 25.0,
                    float(ctrl.kernels[nb].mean_ring_occupancy(sumo, vsc)),
                ])
            be = float(base_p["d_ext"] if is_d else base_p["u_ext"])
            bg = float(base_p["d_gap"] if is_d else base_p["u_gap"])
            bh = float(base_p.get("d_main_hold_s" if is_d else "u_main_hold_s", 0.0))
            bct = float(base_p.get("d_cross_thr" if is_d else "u_cross_thr", 1))
            bmc = float(base_p.get("min_cycle_s", 0.0))
            f.extend([
                float(ctrl.coord_cycle_s) / 120.0, float(ctrl.coord_strength),
                float(pend_by_j.get(j, 0)) / 25.0, float(base_p["cycle_s"]) / 120.0,
                be / 3.0, bg / 3.0, bh / 60.0, bct / 10.0, bmc / 120.0, *sc_oh,
            ])
            obs[ji] = np.clip(np.asarray(f, dtype=np.float32), -2.5, 2.5)
        return obs

    def rewards(self, pend_end: dict[str, int]) -> np.ndarray:
        dt = max(1.0, float(self.ticks))
        sc_t = 60.0 / max(15.0, dt)
        own = {}
        for j in J_IDS:
            bl_g = max(0.0, float(pend_end[j] - self.p_start[j]))
            own[j] = (
                self.j_hsum[j] / dt
                + 0.06 * self.j_exsum[j] / dt
                + 0.40 * (bl_g * sc_t + 0.25 * float(pend_end[j]))
                + 50.0 * float(self.tel + self.col) * sc_t / 6.0
            )
        r = np.zeros(6, dtype=np.float32)
        for ji, j in enumerate(J_IDS):
            nbs = [nb for nb in GRID_NBR[j].values() if nb is not None]
            r[ji] = float(-0.05 * (0.70 * own[j] + 0.30 * float(np.mean([own[n] for n in nbs]))))
        return r


class _RB6Sim:
    def __init__(self, wid: int, seed_start: int, bb_plans: dict[str, Any], num_s: int = 1200, warmup_s: int = 180) -> None:
        self.wid = wid
        self.seed_start = seed_start
        self.bb_plans = bb_plans
        self.cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
        self.specs = parse_roundabout_specs(NET, META)
        self.num_s = num_s
        self.warmup_s = warmup_s
        self.ep = 0
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.active = False
        self.sc = "morning"

    def _close(self) -> None:
        if self.active:
            try:
                traci.close()
            except Exception:
                pass
            self.active = False

    def reset(self) -> np.ndarray:
        self._close()
        scs = ("morning", "evening", "offpeak")
        self.sc = scs[(self.wid + self.ep) % 3]
        seed = self.seed_start + self.wid * 1000 + self.ep
        self.ep += 1
        sd = self.cfg["demand"]["scenarios"][self.sc]
        rp = Path(self.tmp.name) / f"rb_{self.wid}.rou.xml"
        generate_rb6_route(rp, seed, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"], duration_s=self.num_s)
        traci.start(["sumo", "-n", str(NET), "-r", str(rp), "--seed", str(seed), "--step-length", "1.0",
                     "--lateral-resolution", "0", "--time-to-teleport", "300", "--no-warnings", "true", "--no-step-log", "true"])
        self.active = True
        self.ctrl = ActuatedRoundaboutController(self.specs)
        self.base_p = self.bb_plans[self.sc]
        self.ctrl.apply_tuner_params(**decode_rb6_residual(np.zeros((6, RB_ACT_DIM), dtype=np.float32), self.base_p))
        self.tracker = _RBTracker(self.specs, SensorFeed(None))
        self.aud = RoundaboutSafetyAuditor(self.specs)
        self.vsc: dict[str, float] = {}
        self.t = 0
        for _ in range(self.warmup_s):
            tm = self.ctrl.step_all(traci, self.vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            self.aud.check_tick(self.t, tm)
            traci.simulationStep()
            self.tracker.tick(traci, self.ctrl)
            self.t += 1
        pj = _pending_by_rb(traci, self.tracker.orig_cache)
        obs = self.tracker.build_obs(traci, self.ctrl, self.vsc, self.base_p, self.sc, pj)
        self.tracker.reset(pj)
        return obs

    def step(self, acts_6x9: np.ndarray):
        dec = decode_rb6_residual(acts_6x9, self.base_p)
        self.ctrl.apply_tuner_params(**dec)
        ticks = max(1, min(int(round(dec["cycle_s"])), self.num_s - self.t))
        for _ in range(ticks):
            tm = self.ctrl.step_all(traci, self.vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            self.aud.check_tick(self.t, tm)
            traci.simulationStep()
            self.tracker.tick(traci, self.ctrl)
            self.t += 1
        pj = _pending_by_rb(traci, self.tracker.orig_cache)
        rew = self.tracker.rewards(pj)
        obs = self.tracker.build_obs(traci, self.ctrl, self.vsc, self.base_p, self.sc, pj)
        self.tracker.reset(pj)
        done = self.t >= self.num_s
        return obs, rew, done, {"TimeLimit.truncated": bool(done)}

    def close(self) -> None:
        self._close()
        self.tmp.cleanup()


def _wk_fn(conn, wid: int, seed_start: int, bb_path: str) -> None:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    bb_plans = json.loads(Path(bb_path).read_text(encoding="utf-8"))
    sim = _RB6Sim(wid, seed_start, bb_plans)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(sim.reset())
            elif cmd == "step":
                o, r, d, inf = sim.step(data)
                if d:
                    inf["terminal_observation"] = o
                    o = sim.reset()
                conn.send((o, r, d, inf))
            elif cmd == "close":
                sim.close(); conn.close(); break
    except Exception:
        sim.close(); conn.close()


class RB6SharedVecEnv(VecEnv):
    def __init__(self, n_workers: int, seed_start: int, bb_path: Path) -> None:
        self.n_workers = int(n_workers)
        super().__init__(
            self.n_workers * 6,
            spaces.Box(low=-2.5, high=2.5, shape=(RB_OBS_DIM,), dtype=np.float32),
            spaces.Box(low=-1.0, high=1.0, shape=(RB_ACT_DIM,), dtype=np.float32),
        )
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for wid in range(self.n_workers):
            p, c = ctx.Pipe()
            pr = ctx.Process(target=_wk_fn, args=(c, wid, seed_start, str(bb_path)))
            pr.daemon = True; pr.start(); c.close()
            self.conns.append(p); self.procs.append(pr)

    def reset(self):
        for c in self.conns: c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        arr = np.asarray(actions, dtype=np.float32).reshape(self.n_workers, 6, RB_ACT_DIM)
        for c, a in zip(self.conns, arr): c.send(("step", a))

    def step_wait(self):
        ol, rl, dl, il = [], [], [], []
        for c in self.conns:
            o, r, d, inf = c.recv()
            ol.append(o); rl.append(r); dl.append(np.full(6, bool(d), dtype=bool))
            to = inf.get("terminal_observation")
            for ji in range(6):
                di = {"TimeLimit.truncated": bool(inf.get("TimeLimit.truncated", False))}
                if to is not None: di["terminal_observation"] = to[ji]
                il.append(di)
        return np.concatenate(ol), np.concatenate(rl).astype(np.float32), np.concatenate(dl), il

    def close(self) -> None:
        for c in self.conns:
            try: c.send(("close", None))
            except Exception: pass
        for pr in self.procs: pr.join(timeout=5)

    def get_attr(self, attr_name, indices=None): return [None] * self.num_envs
    def set_attr(self, attr_name, value, indices=None): pass
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs): return [None] * self.num_envs
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * self.num_envs


def evaluate_rb6_residual(
    model,
    route_file: Path,
    seed: int,
    scenario: str,
    bb_base_p: dict[str, Any],
    specs: dict[str, RoundaboutSpec],
    warmup_s: int = 300,
    total_s: int = 3900,
    tripinfo_file: Optional[Path] = None,
    sensor_noise_cfg: Optional[SensorNoiseConfig] = None,
    sensor_feed_override: Optional[SensorFeed] = None,
    recall_mode: str = "accounting",
    accounting_upstream_independent: bool = True,
    backstop_interval_s: float = 0.0,
    outage_window_s: Optional[tuple[int, int]] = None,
    comm_drop_j: Optional[set[str]] = None,
    dead_detector_w: Optional[tuple[str, int, int]] = None,
    blocked_lane_cfg: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    import xml.etree.ElementTree as ET
    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if tripinfo_file is None else None
    ti_path = Path(tripinfo_file) if tripinfo_file is not None else (Path(tmp_ctx.name) / "ti.xml")
    ti_path.parent.mkdir(parents=True, exist_ok=True)
    sensor = sensor_feed_override if sensor_feed_override is not None else SensorFeed(sensor_noise_cfg)
    ctrl = ActuatedRoundaboutController(
        specs, sensor_noise_cfg=sensor_noise_cfg, sensor_feed_override=sensor,
        recall_mode=recall_mode, accounting_upstream_independent=accounting_upstream_independent,
        backstop_interval_s=backstop_interval_s,
    )
    ctrl.apply_tuner_params(**decode_rb6_residual(np.zeros((6, RB_ACT_DIM), dtype=np.float32), bb_base_p))
    tracker = _RBTracker(specs, sensor)
    aud = RoundaboutSafetyAuditor(specs)
    vsc: dict[str, float] = {}
    cmd = ["sumo", "-n", str(NET), "-r", str(route_file), "--seed", str(int(seed)),
           "--step-length", "1.0", "--lateral-resolution", "0", "--time-to-teleport", "300",
           "--no-warnings", "true", "--no-step-log", "true",
           "--tripinfo-output", str(ti_path), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"]
    tel = col = pend_s = pend_e = switches = occ_n = stuck_n = 0
    occ_sum = occ_max = 0.0
    prev_g: dict[tuple[str, int], bool] = {}
    next_dec = warmup_s
    out_on = False
    bn_on = False
    traci.start(cmd)
    try:
        for t in range(int(total_s)):
            if blocked_lane_cfg is not None:
                bs, be, bl = int(blocked_lane_cfg["start_s"]), int(blocked_lane_cfg["end_s"]), str(blocked_lane_cfg["lane_id"])
                if t == bs and not bn_on: traci.lane.setDisallowed(bl, ["all"]); bn_on = True
                elif t == be and bn_on: traci.lane.setDisallowed(bl, []); bn_on = False
            in_out = outage_window_s is not None and (outage_window_s[0] <= t < outage_window_s[1])
            if in_out and not out_on:
                ctrl.apply_plain_defaults(); out_on = True
            elif not in_out and out_on:
                out_on = False; next_dec = t
            if not in_out and t >= next_dec:
                pj = _pending_by_rb(traci, tracker.orig_cache)
                obs = tracker.build_obs(traci, ctrl, vsc, bb_base_p, scenario, pj, comm_drop=comm_drop_j)
                acts, _ = model.predict(obs, deterministic=True)
                dec = decode_rb6_residual(acts, bb_base_p)
                ctrl.apply_tuner_params(**dec)
                tracker.reset(pj)
                next_dec = t + max(15, int(round(dec["cycle_s"])))
            if dead_detector_w is not None and dead_detector_w[1] <= t < dead_detector_w[2]:
                dj = dead_detector_w[0]
                saved = ctrl.j_ids
                ctrl.j_ids = [jj for jj in saved if jj != dj]
                tm = ctrl.step_all(traci, vsc)
                ctrl.j_ids = saved
                cp = (t - dead_detector_w[1]) % 80
                req = frozenset((0, 1)) if cp < 42 else (frozenset() if cp < 48 else (frozenset((2, 3)) if cp < 74 else frozenset()))
                tm[dj] = ctrl.kernels[dj].step_second(traci, req, vsc)
            else:
                tm = ctrl.step_all(traci, vsc)
            for j, m in tm.items():
                for tl, s in m.items():
                    traci.trafficlight.setRedYellowGreenState(tl, s)
            aud.check_tick(t, tm)
            traci.simulationStep()
            tracker.tick(traci, ctrl)
            tel += int(traci.simulation.getStartingTeleportNumber())
            col += int(traci.simulation.getCollidingVehiclesNumber())
            if t == warmup_s: pend_s = len(traci.simulation.getPendingVehicles())
            if t >= warmup_s:
                if t % 5 == 0:
                    occs = [ctrl.kernels[j].mean_ring_occupancy(traci, vsc) for j in J_IDS]
                    occ_sum += float(np.mean(occs)); occ_max = max(occ_max, max(occs)); occ_n += 1
                    if max(occs) > 0.85: stuck_n += 1
                for j, sp in specs.items():
                    for i, arm in enumerate(ENTRY_ORDER):
                        hg = "G" in tm[j][sp.tls_ids[arm]]
                        if (j, i) in prev_g and not prev_g[(j, i)] and hg: switches += 1
                        prev_g[(j, i)] = hg
            if t == total_s - 1: pend_e = len(traci.simulation.getPendingVehicles())
    finally:
        traci.close()

    waits, durs = [], []
    mw = 0.0; unfin = undep = tot_dem = 0
    for tr in ET.parse(ti_path).getroot().findall("tripinfo"):
        dep, arr, wt, dur = float(tr.attrib["depart"]), float(tr.attrib["arrival"]), float(tr.attrib["waitingTime"]), float(tr.attrib["duration"])
        if dep < 0: undep += 1
        elif arr < 0: unfin += 1; mw = max(mw, wt)
        elif warmup_s <= arr <= total_s: waits.append(wt); durs.append(dur); mw = max(mw, wt)
        if warmup_s <= max(0.0, dep) <= total_s: tot_dem += 1
    meas_h = max(1e-6, (total_s - warmup_s) / 3600.0)
    tput_pct = 100.0 * (len(waits) / meas_h) / max(1.0, tot_dem / meas_h)
    collapsed = bool(tput_pct < 95.0 or (pend_e - pend_s) > 25)
    if tmp_ctx is not None: tmp_ctx.cleanup()
    return {
        "seed": int(seed),
        "avg_waiting_time_s": round(float(np.mean(waits)) if waits else 0.0, 4),
        "avg_travel_time_s": round(float(np.mean(durs)) if durs else 0.0, 4),
        "max_waiting_time_s": round(float(mw), 4),
        "throughput_per_hour": round(len(waits) / meas_h, 2),
        "throughput_pct_of_demand": round(tput_pct, 2),
        "pending_start": int(pend_s), "pending_end": int(pend_e),
        "unfinished_count": int(unfin), "undeparted_count": int(undep),
        "switches_per_hour": round(switches / meas_h, 1),
        "ring_occ_mean": round(occ_sum / max(1, occ_n), 4),
        "ring_occ_max": round(occ_max, 4), "ring_stuck_samples": int(stuck_n),
        "safety_violations": int(len(aud.violations)),
        "teleports": int(tel), "collisions": int(col),
        "collapsed": collapsed, "disqualified": bool(tel > 0 or col > 0 or len(aud.violations) > 0 or collapsed),
        "recall_triggers": int(ctrl.recall_triggers),
        "backstop_triggers": int(ctrl.backstop_triggers),
    }
