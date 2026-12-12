"""Stage A training: independent PPO with a shared policy across J1, J2, J3."""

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
from envs.safe_env import load_config


class StageALogCallback(BaseCallback):
    """Record per-episode rewards/queues, log updates, and save periodic checkpoints."""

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
                        "scenario": ep_info["scenario"],
                        "seed": ep_info["seed"],
                        "mean_ep_reward": ep_info["mean_ep_reward"],
                        "mean_ep_queue": ep_info["mean_ep_queue"],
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
        mean_q = sum(r["mean_ep_queue"] for r in recent) / len(recent) if recent else float("nan")
        self.update_rows.append(
            {
                "update": self.update_idx,
                "timesteps": int(self.num_timesteps),
                "elapsed_s": round(elapsed, 2),
                "episodes_done": len(self.episode_rows),
                "rolling_mean_ep_reward": mean_rew,
                "rolling_mean_ep_queue": mean_q,
            }
        )
        print(
            f"Update {self.update_idx:>3d}/{self.total_updates} | "
            f"steps={self.num_timesteps:>6d} | eps={len(self.episode_rows):>3d} | "
            f"rolling_rew={mean_rew:7.2f} | rolling_q={mean_q:5.1f} | "
            f"elapsed={elapsed:5.1f}s",
            flush=True,
        )


def plot_learning_curve(ep_df: pd.DataFrame, out_path: Path, title_prefix: str) -> None:
    """Plot Stage A episode reward and queue length over training timesteps."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    if ep_df is not None and not ep_df.empty:
        ep_df = ep_df.sort_values("episode").reset_index(drop=True)
        batch_df = (
            ep_df.groupby("timesteps", as_index=False)[["mean_ep_reward", "mean_ep_queue"]]
            .mean()
            .sort_values("timesteps")
        )
        win = max(2, min(5, len(batch_df) // 4)) if len(batch_df) >= 4 else 1
        rew_roll = batch_df["mean_ep_reward"].rolling(window=win, min_periods=1).mean()
        q_roll = batch_df["mean_ep_queue"].rolling(window=win, min_periods=1).mean()

        axes[0].scatter(ep_df["timesteps"], ep_df["mean_ep_reward"], alpha=0.30, s=16, color="#1f77b4", label="Episode mean")
        axes[0].plot(batch_df["timesteps"], rew_roll, color="#0b3c5d", linewidth=2.2, label=f"Rolling batch mean ({win} waves)")
        axes[0].set_xlabel("Training Timesteps (agent steps)")
        axes[0].set_ylabel("Mean Junction Episode Reward")
        axes[0].set_title("Stage A Episode Reward (Step 1: diff-waiting-time)")
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(fontsize=8.5)

        axes[1].scatter(ep_df["timesteps"], ep_df["mean_ep_queue"], alpha=0.30, s=16, color="#d95f02", label="Episode mean")
        axes[1].plot(batch_df["timesteps"], q_roll, color="#8c2d04", linewidth=2.2, label=f"Rolling batch mean ({win} waves)")
        axes[1].set_xlabel("Training Timesteps (agent steps)")
        axes[1].set_ylabel("Mean Stopped Cars (J1+J2+J3)")
        axes[1].set_title("Mean Queue Length During Training")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=8.5)

    fig.suptitle(f"{title_prefix}: Stage A Shared PPO (10 CPU workers, max_green=60s)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(
    mode: str,
    total_timesteps_override: int | None = None,
    ckpt_freq_override: int | None = None,
) -> None:
    """Run short test training or full long training for Stage A PPO."""
    cfg = load_config()
    stage_cfg = cfg["training"]["stage_a"]
    n_workers = int(stage_cfg["n_workers"])
    n_agents = len(cfg["network"]["junction_ids"])
    target_rollout = int(stage_cfg["target_rollout_size"])
    n_steps = target_rollout // (n_workers * n_agents)
    actual_rollout = n_steps * n_workers * n_agents

    if total_timesteps_override is not None:
        total_timesteps = int(total_timesteps_override)
    elif mode == "short":
        total_timesteps = int(stage_cfg["short_test_timesteps"])
    else:
        total_timesteps = int(stage_cfg["long_train_timesteps"])

    if ckpt_freq_override is not None:
        ckpt_freq = int(ckpt_freq_override)
    elif mode == "long":
        ckpt_freq = int(stage_cfg.get("checkpoint_freq_steps", 50000))
    else:
        ckpt_freq = 0

    total_updates = max(1, (total_timesteps + actual_rollout - 1) // actual_rollout)
    out_dir = ROOT / stage_cfg["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "short_test" if mode == "short" else "long_train"
    ckpt_dir = (out_dir / "checkpoints") if ckpt_freq > 0 else None

    print(
        f"Starting Stage A PPO ({mode}): workers={n_workers}, agent_streams={n_workers * n_agents}, "
        f"n_steps={n_steps}, rollout_batch={actual_rollout}, batch_size={stage_cfg['batch_size']}, "
        f"total_timesteps={total_timesteps}, ckpt_freq={ckpt_freq}, device=cpu",
        flush=True,
    )

    vec_env = MultiJunctionSumoVecEnv(n_workers=n_workers)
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
            learning_rate=float(stage_cfg["learning_rate"]),
            n_steps=n_steps,
            batch_size=int(stage_cfg["batch_size"]),
            n_epochs=int(stage_cfg["n_epochs"]),
            gamma=float(stage_cfg["gamma"]),
            gae_lambda=float(stage_cfg["gae_lambda"]),
            clip_range=float(stage_cfg["clip_range"]),
            ent_coef=float(stage_cfg["ent_coef"]),
            device="cpu",
            seed=int(stage_cfg["train_seed_start"]),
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
    upd_df = pd.DataFrame(callback.update_rows)
    ep_csv = out_dir / f"{prefix}_episodes.csv"
    upd_csv = out_dir / f"{prefix}_updates.csv"
    curve_png = out_dir / f"{prefix}_learning_curve.png"

    ep_df.to_csv(ep_csv, index=False)
    upd_df.to_csv(upd_csv, index=False)
    if ckpt_dir is not None and callback.checkpoint_rows:
        pd.DataFrame(callback.checkpoint_rows).to_csv(out_dir / f"{prefix}_checkpoints.csv", index=False)
    plot_learning_curve(ep_df, curve_png, "Short Test" if mode == "short" else "Long Run")

    print(f"Training finished in {elapsed:.1f}s ({len(ep_df)} 20-min episodes completed).", flush=True)
    if len(upd_df) >= 2:
        print(
            f"Rolling episode reward: start={upd_df['rolling_mean_ep_reward'].iloc[0]:.2f} -> "
            f"end={upd_df['rolling_mean_ep_reward'].iloc[-1]:.2f}",
            flush=True,
        )
        print(
            f"Rolling mean queue:     start={upd_df['rolling_mean_ep_queue'].iloc[0]:.2f} -> "
            f"end={upd_df['rolling_mean_ep_queue'].iloc[-1]:.2f}",
            flush=True,
        )
    print(f"Saved: {curve_png}, {ep_csv}, {upd_csv}", flush=True)


def main() -> None:
    """CLI entrypoint for Stage A PPO training."""
    parser = argparse.ArgumentParser(description="Train Stage A independent PPO agents.")
    parser.add_argument("--mode", choices=["short", "long"], default="short")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--ckpt-freq", type=int, default=None)
    args = parser.parse_args()
    train(mode=args.mode, total_timesteps_override=args.timesteps, ckpt_freq_override=args.ckpt_freq)


if __name__ == "__main__":
    main()
