"""Vectorized multi-agent SUMO-RL environment for Stage A / Phase 7 PPO training."""

import copy
import multiprocessing as mp
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs, VecEnvStepReturn

from demand.generate_demand import generate_scenario_file
from envs.safe_env import SafeSumoEnvironment, load_config


SCENARIOS = ("morning", "evening", "offpeak")


def _worker_loop(
    conn,
    worker_id: int,
    config_path: Optional[str],
    exp_name: str,
    train_seed_start: int,
    chunk_seconds: int,
    delta_time: int,
    reward_fn: str,
    fairness_threshold_s: float,
    fairness_weight: float,
    switch_penalty_weight: float,
    pressure_weight: float,
    neighbour_reward_weight: float,
    guard_max_red_wait: int,
    obs_include_max_wait: bool,
    obs_max_wait_norm_s: float,
    obs_include_neighbours: bool,
    test_seeds: set[int],
) -> None:
    """Run one SUMO instance per worker process, stepping J1, J2, and J3 together."""
    cfg = load_config(config_path)
    j_ids = list(cfg["network"]["junction_ids"])
    chunk_cfg = copy.deepcopy(cfg)
    chunk_cfg["demand"]["warmup_seconds"] = 0
    chunk_cfg["demand"]["measure_seconds"] = int(chunk_seconds)

    with tempfile.TemporaryDirectory() as tmp_dir:
        route_path = Path(tmp_dir) / f"worker_{worker_id}.rou.xml"
        ep_idx = 0

        def next_episode_route() -> tuple[str, int]:
            nonlocal ep_idx
            scenario = SCENARIOS[(worker_id + ep_idx) % len(SCENARIOS)]
            seed = train_seed_start + worker_id * 10000 + ep_idx
            if seed in test_seeds:
                raise ValueError(f"Training seed {seed} collides with held-out val/test seeds {sorted(test_seeds)}")
            ep_idx += 1
            generate_scenario_file(chunk_cfg, scenario, seed, route_path)
            return scenario, seed

        current_scenario, current_seed = next_episode_route()
        env = SafeSumoEnvironment(
            route_file=str(route_path),
            config_path=config_path,
            num_seconds=int(chunk_seconds),
            delta_time=int(delta_time),
            single_agent=False,
            reward_fn=reward_fn,
            fairness_threshold_s=fairness_threshold_s,
            fairness_weight=fairness_weight,
            switch_penalty_weight=switch_penalty_weight,
            pressure_weight=pressure_weight,
            neighbour_reward_weight=neighbour_reward_weight,
            guard_max_red_wait=guard_max_red_wait,
            obs_include_max_wait=obs_include_max_wait,
            obs_max_wait_norm_s=obs_max_wait_norm_s,
            obs_include_neighbours=obs_include_neighbours,
            add_system_info=False,
            add_per_agent_info=False,
            sumo_warnings=False,
            sumo_seed=current_seed,
        )
        all_in_lanes = sorted({lane for ts in env.traffic_signals.values() for lane in ts.lanes})

        ep_rewards = np.zeros(len(j_ids), dtype=np.float64)
        ep_wait_rewards = np.zeros(len(j_ids), dtype=np.float64)
        ep_fairness_penalties = np.zeros(len(j_ids), dtype=np.float64)
        ep_switch_penalties = np.zeros(len(j_ids), dtype=np.float64)
        ep_pressure_penalties = np.zeros(len(j_ids), dtype=np.float64)
        ep_neighbour_rewards = np.zeros(len(j_ids), dtype=np.float64)
        ep_steps = 0
        ep_queue_sum = 0.0
        ep_start_time = time.perf_counter()

        try:
            while True:
                cmd, data = conn.recv()
                if cmd == "reset":
                    obs_dict = env.reset(seed=current_seed)
                    ep_rewards.fill(0.0)
                    ep_wait_rewards.fill(0.0)
                    ep_fairness_penalties.fill(0.0)
                    ep_switch_penalties.fill(0.0)
                    ep_pressure_penalties.fill(0.0)
                    ep_neighbour_rewards.fill(0.0)
                    ep_steps = 0
                    ep_queue_sum = 0.0
                    ep_start_time = time.perf_counter()
                    obs_arr = np.stack([obs_dict[j] for j in j_ids], axis=0).astype(np.float32)
                    conn.send(obs_arr)
                elif cmd == "step":
                    action_dict = {j_id: int(data[i]) for i, j_id in enumerate(j_ids)}
                    obs_dict, rew_dict, done_dict, _ = env.step(action_dict)

                    obs_arr = np.stack([obs_dict[j] for j in j_ids], axis=0).astype(np.float32)
                    rew_arr = np.array([float(rew_dict[j]) for j in j_ids], dtype=np.float32)
                    wait_arr = np.array(
                        [float(env.traffic_signals[j].last_reward_parts["wait_reward"]) for j in j_ids],
                        dtype=np.float64,
                    )
                    fair_arr = np.array(
                        [float(env.traffic_signals[j].last_reward_parts["fairness_penalty"]) for j in j_ids],
                        dtype=np.float64,
                    )
                    switch_arr = np.array(
                        [float(env.traffic_signals[j].last_reward_parts["switch_penalty"]) for j in j_ids],
                        dtype=np.float64,
                    )
                    pressure_arr = np.array(
                        [float(env.traffic_signals[j].last_reward_parts.get("pressure_penalty", 0.0)) for j in j_ids],
                        dtype=np.float64,
                    )
                    nbr_rew_arr = np.array(
                        [float(env.traffic_signals[j].last_reward_parts.get("neighbour_reward", 0.0)) for j in j_ids],
                        dtype=np.float64,
                    )
                    done_flag = bool(done_dict["__all__"])

                    ep_rewards += rew_arr
                    ep_wait_rewards += wait_arr
                    ep_fairness_penalties += fair_arr
                    ep_switch_penalties += switch_arr
                    ep_pressure_penalties += pressure_arr
                    ep_neighbour_rewards += nbr_rew_arr
                    ep_steps += 1
                    halting = sum(int(env.sumo.lane.getLastStepHaltingNumber(l)) for l in all_in_lanes)
                    ep_queue_sum += halting

                    dones = np.full(len(j_ids), done_flag, dtype=bool)
                    infos: list[dict[str, Any]] = [{} for _ in j_ids]

                    if done_flag:
                        elapsed = time.perf_counter() - ep_start_time
                        ep_summary = {
                            "exp": exp_name,
                            "scenario": current_scenario,
                            "seed": current_seed,
                            "mean_ep_reward": float(ep_rewards.mean()),
                            "mean_ep_wait_reward": float(ep_wait_rewards.mean()),
                            "mean_ep_fairness_penalty": float(ep_fairness_penalties.mean()),
                            "mean_ep_switch_penalty": float(ep_switch_penalties.mean()),
                            "mean_ep_pressure_penalty": float(ep_pressure_penalties.mean()),
                            "mean_ep_neighbour_reward": float(ep_neighbour_rewards.mean()),
                            "mean_ep_queue": float(ep_queue_sum / max(1, ep_steps)),
                            "ep_guard_overrides": int(env.guard_override_count),
                        }
                        for idx in range(len(j_ids)):
                            infos[idx]["terminal_observation"] = obs_arr[idx].copy()
                            infos[idx]["episode"] = {
                                "r": float(ep_rewards[idx]),
                                "l": int(ep_steps),
                                "t": float(elapsed),
                            }
                        infos[0]["stage_a_episode"] = ep_summary

                        current_scenario, current_seed = next_episode_route()
                        env._route = str(route_path)
                        next_obs_dict = env.reset(seed=current_seed)
                        obs_arr = np.stack([next_obs_dict[j] for j in j_ids], axis=0).astype(np.float32)
                        ep_rewards.fill(0.0)
                        ep_wait_rewards.fill(0.0)
                        ep_fairness_penalties.fill(0.0)
                        ep_switch_penalties.fill(0.0)
                        ep_pressure_penalties.fill(0.0)
                        ep_neighbour_rewards.fill(0.0)
                        ep_steps = 0
                        ep_queue_sum = 0.0
                        ep_start_time = time.perf_counter()

                    conn.send((obs_arr, rew_arr, dones, infos))
                elif cmd == "close":
                    env.close()
                    conn.send(None)
                    break
        finally:
            try:
                env.close()
            except Exception:
                pass
            conn.close()


class MultiJunctionSumoVecEnv(VecEnv):
    """SB3 VecEnv running N parallel SUMO workers, exposing N * 3 independent agent streams."""

    def __init__(
        self,
        n_workers: int,
        config_path: Optional[str] = None,
        exp_name: str = "stage_a",
        train_seed_override: Optional[int] = None,
    ) -> None:
        """Spawn worker processes for the given training experiment config section."""
        cfg = load_config(config_path)
        exp_cfg = cfg["training"][exp_name]
        self.exp_name = exp_name
        self.n_workers = int(n_workers)
        self.j_ids = list(cfg["network"]["junction_ids"])
        self.n_agents = len(self.j_ids)
        self.chunk_seconds = int(exp_cfg["chunk_seconds"])
        self.delta_time = int(exp_cfg.get("delta_time", cfg["signal_timings"]["delta_time"]))
        self.reward_fn = str(exp_cfg["reward_fn"])
        self.fairness_threshold_s = float(exp_cfg.get("fairness_threshold_s", 90.0))
        self.fairness_weight = float(exp_cfg.get("fairness_weight", 0.0))
        self.switch_penalty_weight = float(exp_cfg.get("switch_penalty_weight", 0.0))
        self.pressure_weight = float(exp_cfg.get("pressure_weight", 0.0))
        self.neighbour_reward_weight = float(exp_cfg.get("neighbour_reward_weight", 0.0))
        self.guard_max_red_wait = int(exp_cfg.get("guard_max_red_wait", 0))
        self.obs_include_max_wait = bool(exp_cfg.get("obs_include_max_wait", False))
        self.obs_max_wait_norm_s = float(exp_cfg.get("obs_max_wait_norm_s", 180.0))
        self.obs_include_neighbours = bool(exp_cfg.get("obs_include_neighbours", False))
        self.train_seed_start = (
            int(train_seed_override) if train_seed_override is not None else int(exp_cfg["train_seed_start"])
        )

        val_seeds = {int(s) for s in exp_cfg.get("val_seeds", [])}
        raw_test_seeds = {int(s) for s in cfg["demand"]["seeds"]}
        if val_seeds & raw_test_seeds:
            raise ValueError(f"Validation and test seeds overlap: {sorted(val_seeds & raw_test_seeds)}")
        self.test_seeds = raw_test_seeds | val_seeds

        if self.train_seed_start <= max(self.test_seeds):
            raise ValueError(
                f"train_seed_start ({self.train_seed_start}) must exceed all val/test seeds {sorted(self.test_seeds)}"
            )

        root_dir = Path(__file__).resolve().parent.parent
        sample_route = str(root_dir / cfg["demand"]["output_dir"] / "demo.rou.xml")
        probe_env = SafeSumoEnvironment(
            route_file=sample_route,
            config_path=config_path,
            num_seconds=60,
            delta_time=self.delta_time,
            single_agent=False,
            obs_include_max_wait=self.obs_include_max_wait,
            obs_max_wait_norm_s=self.obs_max_wait_norm_s,
            obs_include_neighbours=self.obs_include_neighbours,
            sumo_warnings=False,
        )
        obs_space = probe_env.observation_spaces(self.j_ids[0])
        act_space = probe_env.action_spaces(self.j_ids[0])
        probe_env.close()

        self._waiting = False
        self._closed = False
        ctx = mp.get_context("spawn")
        self._remotes: list = []
        self._processes: list = []

        for wid in range(self.n_workers):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    wid,
                    config_path,
                    self.exp_name,
                    self.train_seed_start,
                    self.chunk_seconds,
                    self.delta_time,
                    self.reward_fn,
                    self.fairness_threshold_s,
                    self.fairness_weight,
                    self.switch_penalty_weight,
                    self.pressure_weight,
                    self.neighbour_reward_weight,
                    self.guard_max_red_wait,
                    self.obs_include_max_wait,
                    self.obs_max_wait_norm_s,
                    self.obs_include_neighbours,
                    self.test_seeds,
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._remotes.append(parent_conn)
            self._processes.append(proc)

        super().__init__(
            num_envs=self.n_workers * self.n_agents,
            observation_space=spaces.Box(
                low=obs_space.low, high=obs_space.high, shape=obs_space.shape, dtype=np.float32
            ),
            action_space=act_space,
        )

    def reset(self) -> VecEnvObs:
        """Reset all workers and return stacked observations of shape (n_workers * 3, obs_dim)."""
        for remote in self._remotes:
            remote.send(("reset", None))
        obs_list = [remote.recv() for remote in self._remotes]
        return np.concatenate(obs_list, axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        """Dispatch 3 actions per worker process asynchronously."""
        self._waiting = True
        actions_arr = np.asarray(actions, dtype=np.int64).reshape(self.n_workers, self.n_agents)
        for remote, act_slice in zip(self._remotes, actions_arr):
            remote.send(("step", act_slice))

    def step_wait(self) -> VecEnvStepReturn:
        """Gather observations, rewards, dones, and infos from all workers."""
        self._waiting = False
        results = [remote.recv() for remote in self._remotes]
        obs = np.concatenate([r[0] for r in results], axis=0)
        rews = np.concatenate([r[1] for r in results], axis=0)
        dones = np.concatenate([r[2] for r in results], axis=0)
        infos = [info for r in results for info in r[3]]
        return obs, rews, dones, infos

    def close(self) -> None:
        """Shut down all SUMO worker processes cleanly."""
        if self._closed:
            return
        self._closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
                remote.recv()
            except Exception:
                pass
            remote.close()
        for proc in self._processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        """Return attribute placeholders required by SB3 VecEnv."""
        target = self._get_indices(indices)
        if attr_name == "render_mode":
            return [None for _ in target]
        raise AttributeError(f"Attribute '{attr_name}' is not exposed by MultiJunctionSumoVecEnv")

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        """No-op set_attr required by SB3 VecEnv."""
        return None

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> list[Any]:
        """No-op env_method required by SB3 VecEnv."""
        return []

    def env_is_wrapped(self, wrapper_class: type, indices: VecEnvIndices = None) -> list[bool]:
        """Report unwrapped status required by SB3 VecEnv."""
        return [False for _ in self._get_indices(indices)]

    def seed(self, seed: Optional[int] = None) -> list[None]:
        """Seeds are managed per worker episode from train_seed_start."""
        return [None for _ in range(self.num_envs)]
