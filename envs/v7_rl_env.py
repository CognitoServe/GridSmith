"""v7 RL environments for E3 (ablations) & E4 (randomised demand generalisation).

Reuses the exact frozen safety shield (CoordinatedActuatedGridController + GridSafetyAuditor),
observation vector (104-D), and action decoder (16-D) from envs/stage_d_shared_env.py
WITHOUT modifying any frozen env or controller file.

Modes:
  - 'direct_queue_rew': existing stage_d_shared baseline (dynamic rule-based base_plan + queue reward)
  - 'residual_bbopt'  : E3 ablation — actions are bounded residuals around bb_opt_best_params.json
  - 'direct_delay_rew': E3 ablation — identical direct base_plan, DELAY-based reward instead of queue-based
  - 'randmix'         : E4 key study — direct base_plan + queue reward trained on generate_randmix_episode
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

from demand.generate_chandigarh_3x2 import generate_scenario_file
from demand.generate_v7_demand import generate_randmix_episode
from envs.grid_3x2_env import (
    BAR_RING_KEYS,
    GRID_NEIGHBOURS,
    MOVEMENT_NAMES,
    RING_MOVEMENTS,
    CoordinatedActuatedGridController,
    GridSafetyAuditor,
    JunctionNetSpec,
    load_grid_config,
)
from envs.sensor_noise import SensorFeed
from envs.stage_d_shared_env import (
    SHARED_ACT_DIM,
    SHARED_OBS_DIM,
    _SharedCycleTracker,
    _pending_by_junction,
    decode_shared_actions,
)

ROOT = Path(__file__).resolve().parent.parent
BB_PARAMS_PATH = ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json"


def _bb_base_plan_for_scenario(bb_all: dict[str, Any], scenario: str, j_ids: list[str]) -> dict[str, Any]:
    """Convert a bb_opt_best_params.json entry into the exact base_plan dict format expected by decode_shared_actions."""
    p = bb_all[scenario]
    cyc = float(p["cycle_s"])
    splits = {}
    for j in j_ids:
        caps = p["d_caps"] if j.startswith("D") else p["u_caps"]
        splits[j] = {MOVEMENT_NAMES[i]: int(caps[i]) for i in range(8)}
    offs = {
        "D1": 0.0, "D2": float(p["off_d2"]) % cyc, "D3": float(p["off_d3"]) % cyc,
        "U1": float(p["off_u1"]) % cyc, "U2": float(p["off_u2"]) % cyc, "U3": float(p["off_u3"]) % cyc,
    }
    return {
        "splits_by_j": splits,
        "offsets_by_j": offs,
        "cycle_s": cyc,
        "coord_strength": float(p["coord_strength"]),
        "measured_speed_mps": 12.0,
        "busiest_ds": 0.90,
        "ext_s": float(p["ext_s"]),
        "d_gap": float(p["d_gap"]),
        "u_gap": float(p["u_gap"]),
        "d_ord": list(p["d_ord"]),
        "u_ord": list(p["u_ord"]),
    }


def _decode_residual_bbopt(
    actions_6x16: np.ndarray,
    j_ids: list[str],
    bb_bp: dict[str, Any],
    min_g: int = 8,
    max_g: int = 60,
) -> dict[str, Any]:
    """Bounded residual around bb_opt_best_params.json (action=0 => exact bb_opt parameters)."""
    arr = np.clip(np.asarray(actions_6x16, dtype=np.float32), -1.0, 1.0)
    base_c = float(bb_bp["cycle_s"])
    cs_base = float(bb_bp["coord_strength"])
    base_off = bb_bp["offsets_by_j"]

    mov_max_greens, gaps, orders = {}, {}, {}
    cyc_ds, cs_ds = [], []
    raw_trims: dict[str, float] = {}
    for ji, j in enumerate(j_ids):
        a = arr[ji]
        is_d = j.startswith("D")
        js = bb_bp["splits_by_j"][j]
        caps = []
        for mi, mn in enumerate(MOVEMENT_NAMES):
            lo = 12 if mn.endswith("_SL") else min_g
            bc = float(max(lo, min(max_g, int(js[mn]))))
            caps.append(int(np.clip(round(bc + float(a[mi]) * 16.0), lo, max_g)))
        mov_max_greens[j] = caps
        bg = float(bb_bp["d_gap"] if is_d else bb_bp["u_gap"])
        gaps[j] = float(np.clip(round(bg + float(a[8]) * 1.0), 2.0, 4.0))
        b_ord = bb_bp["d_ord"] if is_d else bb_bp["u_ord"]
        om = {}
        for ki, key in enumerate(BAR_RING_KEYS):
            seq = RING_MOVEMENTS[key]
            # action=0 preserves bb_opt ring order; strong signal (>0.5 / <-0.5) flips it
            keep = (b_ord[ki] == 1)
            if float(a[9 + ki]) > 0.5:
                keep = True
            elif float(a[9 + ki]) < -0.5:
                keep = False
            om[key] = seq if keep else tuple(reversed(seq))
        orders[j] = om
        cyc_ds.append(float(a[13]) * 16.0)
        raw_trims[j] = float(a[14]) * 15.0
        cs_ds.append(float(a[15]) * 0.35)

    cycle_s = float(int(round(np.clip(base_c + float(np.mean(cyc_ds)), 56.0, 150.0))))
    anchor = raw_trims.get("D1", 0.0)
    offsets = {j: (0.0 if j == "D1" else float((float(base_off[j]) + raw_trims[j] - anchor) % cycle_s)) for j in j_ids}
    cs = float(np.clip(cs_base + float(np.mean(cs_ds)), 0.0, 1.0))
    return {
        "mov_max_greens_by_j": mov_max_greens,
        "max_gap_by_j": gaps,
        "ring_order_by_j": orders,
        "cycle_s": cycle_s,
        "offsets_by_j": offsets,
        "coord_strength": cs,
        "ext_s": float(bb_bp["ext_s"]),
    }


class _DelayCycleTracker(_SharedCycleTracker):
    """Same observations as _SharedCycleTracker, but reward uses accumulated vehicle WAIT TIME (delay) instead of halted count."""

    def reset_window(self, pending_by_j: dict[str, int]) -> None:
        super().reset_window(pending_by_j)
        self.j_wait_sum = {j: 0.0 for j in self.j_ids}
        self.j_veh_seen = {j: 0 for j in self.j_ids}
        self.prev_veh_w: dict[str, float] = {}

    def record_tick(self, sumo, ctrl: CoordinatedActuatedGridController, active_j_mask=None) -> None:
        super().record_tick(sumo, ctrl, active_j_mask)
        for j in self.j_ids:
            for l_id in self.unique_lanes[j]:
                for vid in sumo.lane.getLastStepVehicleIDs(l_id):
                    # Marginal delay added this tick = 1 s when stopped (< 0.1 m/s)
                    if float(sumo.vehicle.getSpeed(vid)) < 0.1:
                        self.j_wait_sum[j] += 1.0
                    self.j_veh_seen[j] += 1

    def compute_rewards(self, pending_end_by_j: dict[str, int]) -> np.ndarray:
        """Pure delay-based cooperative reward (no residual-queue penalty, uses vehicle-delay rate + excess>90s + backlog)."""
        dt = max(1.0, float(self.ticks))
        scale_t = 60.0 / max(15.0, dt)
        own_costs: dict[str, float] = {}
        for j in self.j_ids:
            # Delay per vehicle-minute inside junction approaches + excess wait + entry backlog growth
            mean_veh_wait_rate = self.j_wait_sum[j] / dt  # identical units (veh-s/s) smoothed by excess + delay
            excess_rate = self.j_excess_sum[j] / max(1.0, float(self.j_veh_seen[j]))
            p_start = float(self.pending_start.get(j, 0))
            p_end = float(pending_end_by_j.get(j, 0))
            bl_grow = max(0.0, p_end - p_start)
            # Notice: drops residual-queue penalty (5.0 * max(0, mean_rq - 1.5)) and uses normalized per-vehicle excess delay
            own_costs[j] = (
                0.85 * mean_veh_wait_rate
                + 2.5 * excess_rate
                + 0.45 * (bl_grow * scale_t + 0.25 * p_end)
                + 50.0 * float(self.teleports_sum + self.collisions_sum) * scale_t / len(self.j_ids)
            )
        rews = np.zeros(len(self.j_ids), dtype=np.float32)
        for ji, j in enumerate(self.j_ids):
            nbs = [nb for nb in GRID_NEIGHBOURS[j].values() if nb is not None]
            nb_c = float(np.mean([own_costs[nb] for nb in nbs])) if nbs else own_costs[j]
            rews[ji] = float(-0.05 * (0.70 * own_costs[j] + 0.30 * nb_c))
        return rews


class _V7Sim:
    def __init__(
        self,
        cfg: dict[str, Any],
        worker_id: int,
        train_seed_start: int,
        mode: str,
        num_seconds: int = 1380,
        warmup_s: int = 180,
        bb_all: Optional[dict[str, Any]] = None,
    ) -> None:
        from envs.grid_3x2_env import parse_grid_network_specs
        self.cfg = cfg
        self.j_ids = list(cfg["network"]["junction_ids"])
        self.specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], self.j_ids)
        self.worker_id = int(worker_id)
        self.train_seed_start = int(train_seed_start)
        self.mode = mode
        self.num_seconds = int(num_seconds)
        self.warmup_s = int(warmup_s)
        self.bb_all = bb_all
        self.sensor = SensorFeed(None)
        self._ep_idx = 0
        self._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._sumo_active = False
        self.ctrl: Optional[CoordinatedActuatedGridController] = None
        self.tracker: Optional[_SharedCycleTracker] = None
        self.auditor: Optional[GridSafetyAuditor] = None
        self.vsc: dict[str, float] = {}
        self.sim_t = 0
        self.last_cycle_s = 82.0
        self.last_cs = 0.0
        self.curr_sc = "morning"
        self.ep_rew_sum = 0.0
        self.ep_steps = 0

    def _close_sumo(self) -> None:
        if self._sumo_active:
            try:
                traci.close()
            except Exception:
                pass
            self._sumo_active = False

    def reset(self) -> np.ndarray:
        self._close_sumo()
        run_seed = self.train_seed_start + self.worker_id * 1000 + self._ep_idx
        self._ep_idx += 1
        r_p = Path(self._tmp_dir.name) / f"v7w{self.worker_id}.rou.xml"
        if self.mode == "randmix":
            self.curr_sc = "randmix"
            generate_randmix_episode(self.cfg, run_seed, r_p, duration_s=self.num_seconds)
        else:
            sc_list = ("morning", "evening", "offpeak")
            self.curr_sc = sc_list[(self.worker_id + self._ep_idx - 1) % 3]
            generate_scenario_file(self.cfg, self.curr_sc, run_seed, r_p, duration_s=self.num_seconds)
        ti_p = Path(self._tmp_dir.name) / f"v7ti_{self.worker_id}.xml"
        st_cfg = self.cfg["signal_timings"]
        traci.start([
            "sumo", "-n", str(ROOT / self.cfg["network"]["net_file"]), "-r", str(r_p),
            "--seed", str(int(run_seed)), "--step-length", "1.0", "--lateral-resolution", "0",
            "--time-to-teleport", str(int(st_cfg.get("time_to_teleport", 300))),
            "--no-warnings", "true", "--no-step-log", "true", "--tripinfo-output", str(ti_p),
        ])
        self._sumo_active = True
        self.ctrl = CoordinatedActuatedGridController(self.specs, self.cfg, auto_update=False)
        if self.mode == "residual_bbopt" and self.bb_all is not None:
            bp0 = _bb_base_plan_for_scenario(self.bb_all, self.curr_sc, self.j_ids)
            self.ctrl.green_extension_s = float(bp0["ext_s"])
        self.tracker = _DelayCycleTracker(self.specs, self.sensor) if self.mode == "direct_delay_rew" else _SharedCycleTracker(self.specs, self.sensor)
        self.auditor = GridSafetyAuditor(self.specs, int(st_cfg["yellow_time"]), int(st_cfg["all_red_time"]), int(st_cfg["min_green"]), int(st_cfg["max_green"]))
        self.vsc = {}
        self.sim_t = 0
        self.last_cycle_s = 82.0
        self.last_cs = 0.0
        self.ep_rew_sum = 0.0
        self.ep_steps = 0

        for _ in range(self.warmup_s):
            sm = self.ctrl.step_all(traci, self.vsc)
            for j, st in sm.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            self.auditor.check_tick(self.sim_t, sm)
            traci.simulationStep()
            self.tracker.record_tick(traci, self.ctrl)
            self.sim_t += 1

        if self.mode == "residual_bbopt" and self.bb_all is not None:
            bp = _bb_base_plan_for_scenario(self.bb_all, self.curr_sc, self.j_ids)
        else:
            bp = self.ctrl._compute_plan()
        self.ctrl.last_base_plan = bp
        p_by_j = _pending_by_junction(traci, self.j_ids, self.tracker.orig_cache)
        obs = self.tracker.build_shared_obs(traci, self.ctrl, self.vsc, self.last_cycle_s, self.last_cs, bp, p_by_j)
        self.tracker.reset_window(p_by_j)
        return obs

    def step(self, actions_6x16: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        assert self.ctrl is not None and self.tracker is not None and self.auditor is not None
        bp = self.ctrl.last_base_plan
        if self.mode == "residual_bbopt" and self.bb_all is not None:
            dec = _decode_residual_bbopt(actions_6x16, self.j_ids, bp, self.ctrl.min_green, self.ctrl.max_green)
            self.ctrl.green_extension_s = float(dec["ext_s"])
        else:
            dec = decode_shared_actions(actions_6x16, self.j_ids, bp, self.ctrl.min_green, self.ctrl.max_green)
        self.ctrl.apply_tuner_params(
            mov_max_greens_by_j=dec["mov_max_greens_by_j"],
            max_gap_by_j=dec["max_gap_by_j"],
            ring_order_by_j=dec["ring_order_by_j"],
            offsets_by_j=dec["offsets_by_j"],
            cycle_s=dec["cycle_s"],
            coord_strength=dec["coord_strength"],
        )
        self.last_cycle_s = float(dec["cycle_s"])
        self.last_cs = float(dec["coord_strength"])
        run_ticks = max(1, min(int(round(self.last_cycle_s)), self.num_seconds - self.sim_t))
        for _ in range(run_ticks):
            sm = self.ctrl.step_all(traci, self.vsc)
            for j, st in sm.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
            self.auditor.check_tick(self.sim_t, sm)
            traci.simulationStep()
            self.tracker.record_tick(traci, self.ctrl)
            self.sim_t += 1

        p_by_j = _pending_by_junction(traci, self.j_ids, self.tracker.orig_cache)
        rews = self.tracker.compute_rewards(p_by_j)
        self.ep_rew_sum += float(np.mean(rews))
        self.ep_steps += 1
        if self.mode == "residual_bbopt" and self.bb_all is not None:
            bp_next = _bb_base_plan_for_scenario(self.bb_all, self.curr_sc, self.j_ids)
        else:
            bp_next = self.ctrl._compute_plan()
        self.ctrl.last_base_plan = bp_next
        obs = self.tracker.build_shared_obs(traci, self.ctrl, self.vsc, self.last_cycle_s, self.last_cs, bp_next, p_by_j)
        self.tracker.reset_window(p_by_j)
        done = self.sim_t >= self.num_seconds
        info: dict[str, Any] = {"TimeLimit.truncated": bool(done), "violations": len(self.auditor.violations)}
        if done:
            info["ep_reward"] = float(self.ep_rew_sum)
            info["ep_len"] = int(self.ep_steps)
        return obs, rews, done, info

    def close(self) -> None:
        self._close_sumo()
        self._tmp_dir.cleanup()


def _v7_worker_fn(conn, worker_id: int, cfg_path: str, train_seed_start: int, mode: str, num_seconds: int, warmup_s: int) -> None:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    cfg = load_grid_config(Path(cfg_path))
    bb_all = json.loads(BB_PARAMS_PATH.read_text(encoding="utf-8")) if mode == "residual_bbopt" else None
    sim = _V7Sim(cfg, worker_id, train_seed_start, mode=mode, num_seconds=num_seconds, warmup_s=warmup_s, bb_all=bb_all)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(sim.reset())
            elif cmd == "step":
                obs, rews, done, info = sim.step(data)
                if done:
                    info["terminal_observation"] = obs
                    obs = sim.reset()
                conn.send((obs, rews, done, info))
            elif cmd == "close":
                sim.close()
                conn.close()
                break
    except Exception:
        sim.close()
        conn.close()


class V7SharedGridVecEnv(VecEnv):
    """Parameter-shared SB3 VecEnv supporting E3 ablations & E4 randomised demand."""

    def __init__(self, n_workers: int, cfg_path: Path, train_seed_start: int, mode: str, num_seconds: int = 1380, warmup_s: int = 180) -> None:
        self.n_workers = int(n_workers)
        self.n_junctions = 6
        self.mode = mode
        obs_sp = spaces.Box(low=-2.5, high=2.5, shape=(SHARED_OBS_DIM,), dtype=np.float32)
        act_sp = spaces.Box(low=-1.0, high=1.0, shape=(SHARED_ACT_DIM,), dtype=np.float32)
        super().__init__(self.n_workers * self.n_junctions, obs_sp, act_sp)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for wid in range(self.n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_v7_worker_fn,
                args=(child, wid, str(cfg_path), train_seed_start, mode, num_seconds, warmup_s),
            )
            p.daemon = True
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        arr = np.asarray(actions, dtype=np.float32).reshape(self.n_workers, self.n_junctions, SHARED_ACT_DIM)
        for c, a in zip(self.conns, arr):
            c.send(("step", a))

    def step_wait(self):
        obs_l, rew_l, done_l, info_l = [], [], [], []
        for c in self.conns:
            obs, rews, done, info = c.recv()
            obs_l.append(obs)
            rew_l.append(rews)
            done_l.append(np.full(self.n_junctions, bool(done), dtype=bool))
            term_obs = info.get("terminal_observation")
            for ji in range(self.n_junctions):
                di = {"TimeLimit.truncated": bool(info.get("TimeLimit.truncated", False))}
                if term_obs is not None:
                    di["terminal_observation"] = term_obs[ji]
                if ji == 0 and "ep_reward" in info:
                    di["ep_reward"] = info["ep_reward"]
                    di["ep_len"] = info["ep_len"]
                info_l.append(di)
        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(rew_l, axis=0).astype(np.float32),
            np.concatenate(done_l, axis=0),
            info_l,
        )

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def evaluate_v7_shared_episode(
    model,
    route_file: str,
    seed: int,
    cfg: dict[str, Any],
    specs: dict[str, JunctionNetSpec],
    mode: str,
    scenario_hint: str = "morning",
    warmup_s: int = 300,
    total_s: int = 3900,
    tripinfo_file: Optional[str] = None,
    backstop_interval_s: float = 0.0,
    backstop_movements: Optional[set[str]] = None,
    audit_transitions: bool = False,
) -> dict[str, Any]:
    """Evaluate a v7 parameter-shared PPO checkpoint with optional Safe mode (optA_m6_180) and raw state transition audit."""
    st_cfg = cfg["signal_timings"]
    bb_all = json.loads(BB_PARAMS_PATH.read_text(encoding="utf-8")) if mode == "residual_bbopt" else None
    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if tripinfo_file is None else None
    ti_path = Path(tripinfo_file) if tripinfo_file is not None else (Path(tmp_ctx.name) / "ti.xml")
    ti_path.parent.mkdir(parents=True, exist_ok=True)
    j_ids = list(specs.keys())

    sensor = SensorFeed(None)
    ctrl = CoordinatedActuatedGridController(
        specs, cfg, auto_update=False,
        backstop_interval_s=backstop_interval_s,
        backstop_movements=backstop_movements,
    )
    if bb_all is not None:
        bp0 = _bb_base_plan_for_scenario(bb_all, scenario_hint, j_ids)
        ctrl.green_extension_s = float(bp0["ext_s"])
    tracker = _SharedCycleTracker(specs, sensor)
    auditor = GridSafetyAuditor(specs, int(st_cfg["yellow_time"]), int(st_cfg["all_red_time"]), int(st_cfg["min_green"]), int(st_cfg["max_green"]))
    vsc: dict[str, float] = {}
    phase_changes = 0
    prev_sm: dict[str, str] = {}
    tel = col = 0
    traci.start([
        "sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", str(route_file),
        "--seed", str(int(seed)), "--step-length", "1.0", "--lateral-resolution", "0",
        "--time-to-teleport", str(int(st_cfg.get("time_to_teleport", 300))),
        "--no-warnings", "true", "--no-step-log", "true",
        "--tripinfo-output", str(ti_path),
        "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted",
    ])
    try:
        last_cyc = 82.0
        last_cs = 0.0
        next_dec = warmup_s
        for t in range(total_s):
            if t >= next_dec:
                bp = _bb_base_plan_for_scenario(bb_all, scenario_hint, j_ids) if bb_all is not None else ctrl._compute_plan()
                ctrl.last_base_plan = bp
                pj = _pending_by_junction(traci, j_ids, tracker.orig_cache)
                obs = tracker.build_shared_obs(traci, ctrl, vsc, last_cyc, last_cs, bp, pj)
                acts, _ = model.predict(obs, deterministic=True)
                if bb_all is not None:
                    dec = _decode_residual_bbopt(acts, j_ids, bp, ctrl.min_green, ctrl.max_green)
                    ctrl.green_extension_s = float(dec["ext_s"])
                else:
                    dec = decode_shared_actions(acts, j_ids, bp, ctrl.min_green, ctrl.max_green)
                last_cyc = float(dec["cycle_s"])
                last_cs = float(dec["coord_strength"])
                ctrl.apply_tuner_params(dec["mov_max_greens_by_j"], dec["max_gap_by_j"], dec["ring_order_by_j"], dec["offsets_by_j"], last_cyc, last_cs)
                tracker.reset_window(pj)
                next_dec = t + max(15, int(round(last_cyc)))
            sm = ctrl.step_all(traci, vsc)
            for j, st in sm.items():
                traci.trafficlight.setRedYellowGreenState(j, st)
                if audit_transitions and j in prev_sm and prev_sm[j] != st:
                    phase_changes += 1
                prev_sm[j] = st
            auditor.check_tick(t, sm)
            traci.simulationStep()
            tracker.record_tick(traci, ctrl)
            if t >= warmup_s:
                tel += int(traci.simulation.getStartingTeleportNumber())
                col += int(traci.simulation.getCollidingVehiclesNumber())
    finally:
        traci.close()

    from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
    xm = compute_xml_metrics(ti_path, parse_route_departs_and_origins(Path(route_file)), warmup_s=float(warmup_s), total_s=float(total_s))
    n_fin = int(xm.get("xml_fin_n", 0))
    n_dem = max(1, int(xm.get("xml_dem_n", 1)))
    n_undep = int(xm.get("xml_undep_n", 0))
    tput_pct = 100.0 * n_fin / n_dem
    collapsed = int(tput_pct < 95.0 or n_undep > 150)
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    return {
        "bl_delay_s": round(float(xm["backlog_incl_delay_s"]), 3),
        "avg_wait_s": round(float(xm["xml_avg_wait_s"]), 3),
        "max_wait_s": round(float(xm["xml_max_wait_s"]), 1),
        "throughput": n_fin,
        "demand_n": n_dem,
        "tput_pct": round(tput_pct, 2),
        "undeparted": n_undep,
        "teleports": int(tel),
        "collisions": int(col),
        "safety_violations": len(auditor.violations),
        "collapsed": collapsed,
        "phase_changes": phase_changes,
    }
