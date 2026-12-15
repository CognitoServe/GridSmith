"""Independent shared PPO training across Stage A, Exp A (fairness reward), and Exp B (90s guard)."""

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.rl_vec_env import MultiJunctionSumoVecEnv
from envs.safe_env import load_config, resolve_exp_run_dir


class StageALogCallback(BaseCallback):
    """Record per-episode reward parts/queues, log updates, and save periodic checkpoints."""

    def __init__(
        self,
        total_updates: int,
        ckpt_dir: Path | None = None,
        ckpt_freq_steps: int = 0,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.total_updates = total_updates
        self.ckpt_dir = ckpt_dir
        self.ckpt_freq_steps = int(ckpt_freq_steps)
        self.next_ckpt_step = self.ckpt_freq_steps if (ckpt_dir and self.ckpt_freq_steps > 0) else 0
        self.start_time = 0.0
        self.update_idx = 0
        self.episode_rows: list[dict] = []
        self.update_rows: list[dict] = []
        self.checkpoint_rows: list[dict] = []

    def _on_training_start(self) -> None:
        self.start_time = time.perf_counter()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep_info = info.get("stage_a_episode")
            if ep_info is not None:
                self.episode_rows.append(
                    {
                        "episode": len(self.episode_rows) + 1,
                        "timesteps": int(self.num_timesteps),
                        "elapsed_s": round(time.perf_counter() - self.start_time, 2),
                        "exp": ep_info["exp"],
                        "scenario": ep_info["scenario"],
                        "seed": ep_info["seed"],
                        "mean_ep_reward": ep_info["mean_ep_reward"],
                        "mean_ep_wait_reward": ep_info["mean_ep_wait_reward"],
                        "mean_ep_fairness_penalty": ep_info["mean_ep_fairness_penalty"],
                        "mean_ep_switch_penalty": ep_info.get("mean_ep_switch_penalty", 0.0),
                        "mean_ep_pressure_penalty": ep_info.get("mean_ep_pressure_penalty", 0.0),
                        "mean_ep_neighbour_reward": ep_info.get("mean_ep_neighbour_reward", 0.0),
                        "mean_ep_queue": ep_info["mean_ep_queue"],
                        "ep_guard_overrides": ep_info["ep_guard_overrides"],
                    }
                )

        if self.ckpt_dir is not None and self.next_ckpt_step > 0 and self.num_timesteps >= self.next_ckpt_step:
            target_step = self.next_ckpt_step
            ckpt_path = self.ckpt_dir / f"ckpt_{target_step:06d}.zip"
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(ckpt_path.with_suffix("")))
            self.checkpoint_rows.append(
                {
                    "target_step": target_step,
                    "saved_step": int(self.num_timesteps),
                    "elapsed_s": round(time.perf_counter() - self.start_time, 2),
                    "path": str(ckpt_path),
                }
            )
            print(f"  [Checkpoint saved] target={target_step} actual_steps={self.num_timesteps} -> {ckpt_path.name}", flush=True)
            while self.next_ckpt_step <= self.num_timesteps:
                self.next_ckpt_step += self.ckpt_freq_steps
        return True

    def _on_rollout_end(self) -> None:
        self.update_idx += 1
        elapsed = time.perf_counter() - self.start_time
        recent = self.episode_rows[-30:] if self.episode_rows else []
        mean_rew = sum(r["mean_ep_reward"] for r in recent) / len(recent) if recent else float("nan")
        mean_wait_r = sum(r["mean_ep_wait_reward"] for r in recent) / len(recent) if recent else float("nan")
        mean_fair_p = sum(r["mean_ep_fairness_penalty"] for r in recent) / len(recent) if recent else float("nan")
        mean_sw_p = sum(r["mean_ep_switch_penalty"] for r in recent) / len(recent) if recent else float("nan")
        mean_pr_p = sum(r["mean_ep_pressure_penalty"] for r in recent) / len(recent) if recent else float("nan")
        mean_nbr_r = sum(r["mean_ep_neighbour_reward"] for r in recent) / len(recent) if recent else float("nan")
        mean_q = sum(r["mean_ep_queue"] for r in recent) / len(recent) if recent else float("nan")
        mean_ov = sum(r["ep_guard_overrides"] for r in recent) / len(recent) if recent else float("nan")
        self.update_rows.append(
            {
                "update": self.update_idx,
                "timesteps": int(self.num_timesteps),
                "elapsed_s": round(elapsed, 2),
                "episodes_done": len(self.episode_rows),
                "rolling_mean_ep_reward": mean_rew,
                "rolling_mean_ep_wait_reward": mean_wait_r,
                "rolling_mean_ep_fairness_penalty": mean_fair_p,
                "rolling_mean_ep_switch_penalty": mean_sw_p,
                "rolling_mean_ep_pressure_penalty": mean_pr_p,
                "rolling_mean_ep_neighbour_reward": mean_nbr_r,
                "rolling_mean_ep_queue": mean_q,
                "rolling_mean_guard_overrides": mean_ov,
            }
        )
        print(
            f"Update {self.update_idx:>3d}/{self.total_updates} | "
            f"steps={self.num_timesteps:>6d} | eps={len(self.episode_rows):>3d} | "
            f"rew={mean_rew:7.2f} (wait={mean_wait_r:6.2f}, fair={mean_fair_p:6.2f}, "
            f"sw={mean_sw_p:5.2f}, pr={mean_pr_p:6.2f}, nbr={mean_nbr_r:6.2f}) | "
            f"q={mean_q:5.1f} | ov={mean_ov:4.1f} | elapsed={elapsed:6.1f}s",
            flush=True,
        )


def plot_learning_curve(ep_df: pd.DataFrame, out_path: Path, title_prefix: str) -> None:
    """Plot episode reward components and queue length over training timesteps."""
    has_fairness = ep_df is not None and not ep_df.empty and (ep_df["mean_ep_fairness_penalty"].abs().max() > 1e-6)
    has_switch = (
        ep_df is not None
        and not ep_df.empty
        and "mean_ep_switch_penalty" in ep_df.columns
        and (ep_df["mean_ep_switch_penalty"].abs().max() > 1e-6)
    )
    has_pressure = (
        ep_df is not None
        and not ep_df.empty
        and "mean_ep_pressure_penalty" in ep_df.columns
        and (ep_df["mean_ep_pressure_penalty"].abs().max() > 1e-6)
    )
    has_nbr_rew = (
        ep_df is not None
        and not ep_df.empty
        and "mean_ep_neighbour_reward" in ep_df.columns
        and (ep_df["mean_ep_neighbour_reward"].abs().max() > 1e-6)
    )
    n_panels = 2 + int(has_fairness) + int(has_switch) + int(has_pressure) + int(has_nbr_rew)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels + 1.2, 4.6))

    if ep_df is not None and not ep_df.empty:
        ep_df = ep_df.sort_values("episode").reset_index(drop=True)
        cols = ["mean_ep_reward", "mean_ep_wait_reward", "mean_ep_fairness_penalty", "mean_ep_queue"]
        for extra_col in ("mean_ep_switch_penalty", "mean_ep_pressure_penalty", "mean_ep_neighbour_reward"):
            if extra_col in ep_df.columns:
                cols.append(extra_col)
        batch_df = ep_df.groupby("timesteps", as_index=False)[cols].mean().sort_values("timesteps")
        win = max(2, min(5, len(batch_df) // 4)) if len(batch_df) >= 4 else 1

        axes[0].scatter(ep_df["timesteps"], ep_df["mean_ep_reward"], alpha=0.28, s=15, color="#1f77b4", label="Episode total")
        axes[0].plot(
            batch_df["timesteps"],
            batch_df["mean_ep_reward"].rolling(window=win, min_periods=1).mean(),
            color="#0b3c5d",
            linewidth=2.2,
            label=f"Total mean ({win} waves)",
        )
        if has_fairness or has_switch or has_pressure or has_nbr_rew:
            axes[0].plot(
                batch_df["timesteps"],
                batch_df["mean_ep_wait_reward"].rolling(window=win, min_periods=1).mean(),
                color="#2ca02c",
                linestyle="--",
                linewidth=1.8,
                label="Wait part",
            )
        axes[0].set_xlabel("Training Timesteps")
        axes[0].set_ylabel("Mean Junction Episode Reward")
        axes[0].set_title("Total Episode Reward")
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(fontsize=8.5)

        axes[1].scatter(ep_df["timesteps"], ep_df["mean_ep_queue"], alpha=0.28, s=15, color="#d95f02", label="Episode mean")
        axes[1].plot(
            batch_df["timesteps"],
            batch_df["mean_ep_queue"].rolling(window=win, min_periods=1).mean(),
            color="#8c2d04",
            linewidth=2.2,
            label=f"Rolling mean ({win} waves)",
        )
        axes[1].set_xlabel("Training Timesteps")
        axes[1].set_ylabel("Mean Stopped Cars (J1+J2+J3)")
        axes[1].set_title("Mean Queue Length")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=8.5)

        panel_idx = 2
        if has_fairness:
            ax_f = axes[panel_idx]
            panel_idx += 1
            ax_f.scatter(ep_df["timesteps"], ep_df["mean_ep_fairness_penalty"], alpha=0.28, s=15, color="#d62728", label="Episode penalty")
            ax_f.plot(
                batch_df["timesteps"],
                batch_df["mean_ep_fairness_penalty"].rolling(window=win, min_periods=1).mean(),
                color="#7f0000",
                linewidth=2.2,
                label=f"Penalty mean ({win} waves)",
            )
            ax_f.set_xlabel("Training Timesteps")
            ax_f.set_ylabel("Fairness Penalty (>90s wait)")
            ax_f.set_title("Fairness Penalty Term")
            ax_f.grid(True, linestyle="--", alpha=0.4)
            ax_f.legend(fontsize=8.5)

        if has_switch:
            ax_s = axes[panel_idx]
            panel_idx += 1
            ax_s.scatter(ep_df["timesteps"], ep_df["mean_ep_switch_penalty"], alpha=0.28, s=15, color="#9467bd", label="Episode switch penalty")
            ax_s.plot(
                batch_df["timesteps"],
                batch_df["mean_ep_switch_penalty"].rolling(window=win, min_periods=1).mean(),
                color="#4b2c70",
                linewidth=2.2,
                label=f"Switch mean ({win} waves)",
            )
            ax_s.set_xlabel("Training Timesteps")
            ax_s.set_ylabel("Switching Penalty")
            ax_s.set_title("Switching Penalty Term")
            ax_s.grid(True, linestyle="--", alpha=0.4)
            ax_s.legend(fontsize=8.5)

        if has_pressure:
            ax_p = axes[panel_idx]
            panel_idx += 1
            ax_p.scatter(ep_df["timesteps"], ep_df["mean_ep_pressure_penalty"], alpha=0.28, s=15, color="#17becf", label="Episode pressure penalty")
            ax_p.plot(
                batch_df["timesteps"],
                batch_df["mean_ep_pressure_penalty"].rolling(window=win, min_periods=1).mean(),
                color="#0c5c66",
                linewidth=2.2,
                label=f"Pressure mean ({win} waves)",
            )
            ax_p.set_xlabel("Training Timesteps")
            ax_p.set_ylabel("Queue-Balance Penalty (-|Qin-Qout|/100)")
            ax_p.set_title("Queue-Balance Penalty Term (C1)")
            ax_p.grid(True, linestyle="--", alpha=0.4)
            ax_p.legend(fontsize=8.5)

        if has_nbr_rew:
            ax_n = axes[panel_idx]
            ax_n.scatter(ep_df["timesteps"], ep_df["mean_ep_neighbour_reward"], alpha=0.28, s=15, color="#bcbd22", label="Episode shared bonus")
            ax_n.plot(
                batch_df["timesteps"],
                batch_df["mean_ep_neighbour_reward"].rolling(window=win, min_periods=1).mean(),
                color="#5c5e08",
                linewidth=2.2,
                label=f"Shared mean ({win} waves)",
            )
            ax_n.set_xlabel("Training Timesteps")
            ax_n.set_ylabel("Neighbour Shared Reward (0.5x)")
            ax_n.set_title("Neighbour Reward Term (C2)")
            ax_n.grid(True, linestyle="--", alpha=0.4)
            ax_n.legend(fontsize=8.5)

        if len(ep_df) > 0:
            pass
    dt_label = ""
    if ep_df is not None and not ep_df.empty and "delta_time_s" in ep_df.columns:
        dt_label = f", dt={int(ep_df['delta_time_s'].iloc[0])}s"
    fig.suptitle(f"{title_prefix}: Shared PPO (10 CPU workers{dt_label}, max_green=60s)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(
    exp_name: str,
    mode: str,
    total_timesteps_override: int | None = None,
    ckpt_freq_override: int | None = None,
    train_seed_override: int | None = None,
    results_dir_override: Path | None = None,
) -> None:
    """Run short test training or full long training for the given experiment config."""
    cfg = load_config()
    exp_cfg = cfg["training"][exp_name]
    n_workers = int(exp_cfg["n_workers"])
    n_agents = len(cfg["network"]["junction_ids"])
    target_rollout = int(exp_cfg["target_rollout_size"])
    n_steps = target_rollout // (n_workers * n_agents)
    actual_rollout = n_steps * n_workers * n_agents

    if total_timesteps_override is not None:
        total_timesteps = int(total_timesteps_override)
    elif mode == "short":
        total_timesteps = int(exp_cfg.get("short_test_timesteps", 57600))
    else:
        total_timesteps = int(exp_cfg["long_train_timesteps"])

    if ckpt_freq_override is not None:
        ckpt_freq = int(ckpt_freq_override)
    elif mode == "long":
        ckpt_freq = int(exp_cfg.get("checkpoint_freq_steps", 50000))
    else:
        ckpt_freq = 0

    effective_seed = int(train_seed_override) if train_seed_override is not None else int(exp_cfg["train_seed_start"])
    delta_time_s = int(exp_cfg.get("delta_time", cfg["signal_timings"]["delta_time"]))
    total_updates = max(1, (total_timesteps + actual_rollout - 1) // actual_rollout)
    out_dir = resolve_exp_run_dir(cfg, exp_name, train_seed=effective_seed, results_dir=results_dir_override)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "short_test" if mode == "short" else "long_train"
    ckpt_dir = (out_dir / "checkpoints") if ckpt_freq > 0 else None

    print(
        f"Starting {exp_name} PPO ({mode}, train_seed={effective_seed}): workers={n_workers}, dt={delta_time_s}s, "
        f"gamma={float(exp_cfg['gamma'])}, n_steps={n_steps}, rollout={actual_rollout}, "
        f"batch_size={exp_cfg['batch_size']}, reward={exp_cfg['reward_fn']}, "
        f"fair_w={exp_cfg.get('fairness_weight', 0.0)}, sw_w={exp_cfg.get('switch_penalty_weight', 0.0)}, "
        f"pr_w={exp_cfg.get('pressure_weight', 0.0)}, nbr_w={exp_cfg.get('neighbour_reward_weight', 0.0)}, "
        f"guard={exp_cfg.get('guard_max_red_wait', 0)}, obs_maxW={exp_cfg.get('obs_include_max_wait', False)}, "
        f"obs_nbr={exp_cfg.get('obs_include_neighbours', False)}, total_timesteps={total_timesteps}, ckpt_freq={ckpt_freq}",
        flush=True,
    )

    vec_env = MultiJunctionSumoVecEnv(n_workers=n_workers, exp_name=exp_name, train_seed_override=effective_seed)
    callback = StageALogCallback(
        total_updates=total_updates,
        ckpt_dir=ckpt_dir,
        ckpt_freq_steps=ckpt_freq,
    )
    t0 = time.perf_counter()

    try:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(exp_cfg["learning_rate"]),
            n_steps=n_steps,
            batch_size=int(exp_cfg["batch_size"]),
            n_epochs=int(exp_cfg["n_epochs"]),
            gamma=float(exp_cfg["gamma"]),
            gae_lambda=float(exp_cfg["gae_lambda"]),
            clip_range=float(exp_cfg["clip_range"]),
            ent_coef=float(exp_cfg["ent_coef"]),
            device="cpu",
            seed=effective_seed,
            verbose=0,
        )
        model.learn(total_timesteps=total_timesteps, callback=callback)
        elapsed = time.perf_counter() - t0
        final_path = out_dir / f"{prefix}_ppo"
        model.save(str(final_path))
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            final_ckpt = ckpt_dir / f"ckpt_{total_timesteps:06d}.zip"
            model.save(str(final_ckpt.with_suffix("")))
            callback.checkpoint_rows.append(
                {
                    "target_step": total_timesteps,
                    "saved_step": int(model.num_timesteps),
                    "elapsed_s": round(elapsed, 2),
                    "path": str(final_ckpt),
                }
            )
    finally:
        vec_env.close()

    ep_df = pd.DataFrame(callback.episode_rows)
    if not ep_df.empty:
        ep_df["delta_time_s"] = delta_time_s
    upd_df = pd.DataFrame(callback.update_rows)
    ep_csv = out_dir / f"{prefix}_episodes.csv"
    upd_csv = out_dir / f"{prefix}_updates.csv"
    curve_png = out_dir / f"{prefix}_learning_curve.png"

    ep_df.to_csv(ep_csv, index=False)
    upd_df.to_csv(upd_csv, index=False)
    if ckpt_dir is not None and callback.checkpoint_rows:
        pd.DataFrame(callback.checkpoint_rows).to_csv(out_dir / f"{prefix}_checkpoints.csv", index=False)
    plot_learning_curve(ep_df, curve_png, f"{exp_name} ({mode}, seed={effective_seed})")

    print(f"Training finished in {elapsed:.1f}s ({len(ep_df)} 20-min episodes completed).", flush=True)
    if len(upd_df) >= 2:
        print(
            f"Rolling episode reward: total={upd_df['rolling_mean_ep_reward'].iloc[-1]:.2f} "
            f"(wait={upd_df['rolling_mean_ep_wait_reward'].iloc[-1]:.2f}, "
            f"fair={upd_df['rolling_mean_ep_fairness_penalty'].iloc[-1]:.2f}, "
            f"pr={upd_df['rolling_mean_ep_pressure_penalty'].iloc[-1]:.2f}, "
            f"sw={upd_df['rolling_mean_ep_switch_penalty'].iloc[-1]:.2f}), "
            f"queue={upd_df['rolling_mean_ep_queue'].iloc[-1]:.2f}",
            flush=True,
        )
    print(f"Saved: {curve_png}, {ep_csv}, {upd_csv}", flush=True)


def main() -> None:
    """CLI entrypoint for shared-policy PPO training across Stage A and Stage B experiments."""
    parser = argparse.ArgumentParser(description="Train shared-policy PPO across signal experiments.")
    parser.add_argument("--exp", default="stage_a", help="Config key under [training.<exp>] (e.g. stage_a, exp_c, stage_c1, stage_c1_dr).")
    parser.add_argument("--mode", choices=["short", "long"], default="long")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--ckpt-freq", type=int, default=None)
    parser.add_argument("--train-seed", type=int, default=None, help="Override train_seed_start (PPO + training traffic seed base).")
    parser.add_argument("--results-dir", type=str, default=None, help="Override output results directory.")
    args = parser.parse_args()
    train(
        exp_name=args.exp,
        mode=args.mode,
        total_timesteps_override=args.timesteps,
        ckpt_freq_override=args.ckpt_freq,
        train_seed_override=args.train_seed,
        results_dir_override=Path(args.results_dir) if args.results_dir else None,
    )


if __name__ == "__main__":
    main()
