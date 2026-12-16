"""Train the Stage D cycle-level corridor PPO agent tuning Actuated Dual-Ring."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.safe_env import check_dual_ring_trace_safety, load_config, load_dual_ring_spec, load_network_foes
from envs.stage_d_env import StageDCorridorVecEnv, run_stage_d_episode


class StageDTrainingCallback(BaseCallback):
    """Track per-episode cycle reward components, teleports, and periodic checkpoints."""

    def __init__(
        self,
        n_workers: int,
        checkpoint_freq_steps: int,
        run_dir: Path,
        total_timesteps: int,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.n_workers = int(n_workers)
        self.checkpoint_freq = int(checkpoint_freq_steps)
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.total_timesteps = int(total_timesteps)
        self.next_ckpt = self.checkpoint_freq

        self.ep_rew = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_wait = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_fair = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_col = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_halted_ticks = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_rew_ticks = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_ticks = np.zeros(self.n_workers, dtype=np.float64)
        self.ep_len = np.zeros(self.n_workers, dtype=np.int64)
        self.ep_tele = np.zeros(self.n_workers, dtype=np.float64)
        self.records: list[dict] = []
        self.start_time = time.time()

    def _on_step(self) -> bool:
        rews = self.locals["rewards"]
        dones = self.locals["dones"]
        infos = self.locals["infos"]

        for idx in range(self.n_workers):
            info = infos[idx]
            w_t = float(info.get("reward_wait", 0.0))
            f_t = float(info.get("reward_fairness", 0.0))
            c_t = float(info.get("reward_collapse", 0.0))
            raw_r = (w_t + f_t + c_t) if ("reward_wait" in info) else float(rews[idx])
            dt_ticks = float(info.get("step_ticks", 1))
            self.ep_rew[idx] += raw_r
            self.ep_wait[idx] += w_t
            self.ep_fair[idx] += f_t
            self.ep_col[idx] += c_t
            self.ep_halted_ticks[idx] += float(info.get("mean_halted", 0.0)) * dt_ticks
            self.ep_rew_ticks[idx] += raw_r * dt_ticks
            self.ep_ticks[idx] += dt_ticks
            self.ep_tele[idx] += float(info.get("teleports_cycle", 0.0))
            self.ep_len[idx] += 1

            if dones[idx]:
                dec = info.get("decoded", {})
                tot_ticks = max(1.0, float(self.ep_ticks[idx]))
                mean_rate_r = float(self.ep_rew_ticks[idx]) / tot_ticks
                mean_halted = float(self.ep_halted_ticks[idx]) / tot_ticks
                self.records.append(
                    {
                        "timesteps": int(self.num_timesteps),
                        "worker": idx,
                        "scenario": str(info.get("scenario", "unknown")),
                        "episode_seed": int(info.get("episode_seed", -1)),
                        "ep_len": int(self.ep_len[idx]),
                        "ep_reward": mean_rate_r,
                        "ep_sum_reward": float(self.ep_rew[idx]),
                        "ep_mean_halted": mean_halted,
                        "ep_wait_term": float(self.ep_wait[idx]) / max(1, int(self.ep_len[idx])),
                        "ep_fairness_term": float(self.ep_fair[idx]) / max(1, int(self.ep_len[idx])),
                        "ep_collapse_term": float(self.ep_col[idx]) / max(1, int(self.ep_len[idx])),
                        "ep_teleports": float(self.ep_tele[idx]),
                        "last_cycle_s": float(dec.get("cycle_s", 0.0)),
                        "last_coord_strength": float(dec.get("coord_strength", 0.0)),
                        "elapsed_s": float(time.time() - self.start_time),
                    }
                )
                self.ep_rew[idx] = 0.0
                self.ep_wait[idx] = 0.0
                self.ep_fair[idx] = 0.0
                self.ep_col[idx] = 0.0
                self.ep_halted_ticks[idx] = 0.0
                self.ep_rew_ticks[idx] = 0.0
                self.ep_ticks[idx] = 0.0
                self.ep_len[idx] = 0
                self.ep_tele[idx] = 0.0

        while self.checkpoint_freq > 0 and self.num_timesteps >= self.next_ckpt:
            ckpt_path = self.ckpt_dir / f"stage_d_{self.next_ckpt}_steps.zip"
            self.model.save(ckpt_path)
            recent = self.records[-30:] if self.records else []
            mean_rew = float(np.mean([r["ep_reward"] for r in recent])) if recent else float("nan")
            mean_col = float(np.mean([r["ep_collapse_term"] for r in recent])) if recent else float("nan")
            elapsed = time.time() - self.start_time
            print(
                f"  [ckpt {self.next_ckpt}/{self.total_timesteps}] "
                f"mean_ep_rew={mean_rew:.3f}, mean_col={mean_col:.3f}, "
                f"eps={len(self.records)}, elapsed={elapsed:.1f}s",
                flush=True,
            )
            self.next_ckpt += self.checkpoint_freq

        return True


def save_training_artifacts(records: list[dict], run_dir: Path, title_suffix: str) -> dict:
    """Save training log CSV + learning curve plot and summarize curve progression."""
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "training_log.csv"
    df = pd.DataFrame(records)
    df.to_csv(log_path, index=False)

    summary = {
        "episodes": len(df),
        "early_mean_reward": float("nan"),
        "late_mean_reward": float("nan"),
        "reward_delta": float("nan"),
        "morning_delta": float("nan"),
        "evening_delta": float("nan"),
        "offpeak_delta": float("nan"),
        "total_teleports": 0.0,
    }
    if not df.empty:
        df = df.sort_values("timesteps").reset_index(drop=True)
        sc_early: list[float] = []
        sc_late: list[float] = []
        sc_deltas: dict[str, float] = {}
        for sc_name in ("morning", "evening", "offpeak"):
            sub = df[df["scenario"] == sc_name]
            if not sub.empty:
                k = max(1, len(sub) // 4 if len(sub) >= 4 else len(sub))
                e_m = float(sub["ep_reward"].iloc[:k].mean())
                l_m = float(sub["ep_reward"].iloc[-k:].mean())
                sc_early.append(e_m)
                sc_late.append(l_m)
                sc_deltas[sc_name] = l_m - e_m
        early = float(np.mean(sc_early)) if sc_early else float(df["ep_reward"].mean())
        late = float(np.mean(sc_late)) if sc_late else float(df["ep_reward"].mean())
        summary.update(
            {
                "early_mean_reward": early,
                "late_mean_reward": late,
                "reward_delta": late - early,
                "morning_delta": float(sc_deltas.get("morning", float("nan"))),
                "evening_delta": float(sc_deltas.get("evening", float("nan"))),
                "offpeak_delta": float(sc_deltas.get("offpeak", float("nan"))),
                "total_teleports": float(df["ep_teleports"].sum()),
            }
        )

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
        for sc_name, col in (("morning", "#d95f02"), ("evening", "#7570b3"), ("offpeak", "#1b9e77")):
            sub = df[df["scenario"] == sc_name]
            if not sub.empty:
                w_sc = max(3, min(20, len(sub) // 6 if len(sub) >= 12 else 2))
                axes[0].plot(
                    sub["timesteps"],
                    sub["ep_reward"].rolling(w_sc, min_periods=1).mean(),
                    color=col,
                    linewidth=2.0,
                    label=f"{sc_name.title()} ({w_sc} ep mean)",
                )
        axes[0].set_title(f"Stage D Learning Curve by Scenario ({title_suffix})")
        axes[0].set_xlabel("Cycle Steps")
        axes[0].set_ylabel("Time-Weighted Cycle Reward Rate")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        win = max(5, min(40, len(df) // 8 if len(df) >= 16 else 3))
        axes[1].plot(
            df["timesteps"],
            df["ep_wait_term"].rolling(win, min_periods=1).mean(),
            label="Wait term",
            linewidth=1.8,
        )
        axes[1].plot(
            df["timesteps"],
            df["ep_fairness_term"].rolling(win, min_periods=1).mean(),
            label="Fairness >90s term",
            linewidth=1.8,
        )
        axes[1].plot(
            df["timesteps"],
            df["ep_collapse_term"].rolling(win, min_periods=1).mean(),
            label="Collapse term",
            linewidth=1.8,
        )
        axes[1].set_title("Corridor Reward Components (Rolling Mean)")
        axes[1].set_xlabel("Cycle Steps")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.savefig(run_dir / "learning_curve.png", dpi=150)
        plt.close(fig)
    return summary


def quick_safety_audit(model, cfg: dict, config_path: Path, exp_name: str = "stage_d") -> int:
    """Run one morning validation episode on final model and return violation count."""
    sd_cfg = cfg["training"][exp_name]
    spec = load_dual_ring_spec(cfg)
    foes = load_network_foes(ROOT / cfg["network"]["net_file"])
    val_dir = ROOT / sd_cfg.get("val_demand_dir", "demand/val")
    route_file = str(val_dir / "morning_seed501.rou.xml")
    total_s = int(sd_cfg.get("val_total_seconds", 3900))
    traces: dict[str, list[str]] = {j: [] for j in cfg["network"]["junction_ids"]}
    run_stage_d_episode(
        route_file=route_file,
        seed=501,
        total_seconds=total_s,
        model=model,
        step_callback=lambda _sim_step, states: [
            traces[j].append(st) for j, st in states.items()
        ],
        tripinfo_file=None,
        config_path=config_path,
        deterministic=True,
        exp_name=exp_name,
    )
    return int(check_dual_ring_trace_safety(traces, foes, cfg["signal_timings"], spec=spec))


def train_single_run(
    config_path: Path,
    train_seed: int,
    total_timesteps: int,
    run_dir: Path,
    short_test: bool = False,
    exp_name: str = "stage_d",
) -> dict:
    """Train one Stage D corridor PPO run and return timing + learning-curve summary."""
    torch.set_num_threads(1)
    cfg = load_config(config_path)
    sd_cfg = cfg["training"][exp_name]
    n_workers = int(sd_cfg.get("n_workers", 10))
    ckpt_freq = int(sd_cfg.get("checkpoint_freq_steps", 3200))
    scratch_dir = run_dir / "_worker_routes"
    run_dir.mkdir(parents=True, exist_ok=True)

    tk_raw = float(sd_cfg.get("target_kl", 0.0))
    target_kl = tk_raw if tk_raw > 0.0 else None
    t0 = time.time()
    raw_vec_env = StageDCorridorVecEnv(
        n_workers=n_workers,
        config_path=config_path,
        train_seed_start=train_seed,
        route_scratch_dir=scratch_dir,
        exp_name=exp_name,
    )
    vec_env = VecNormalize(
        raw_vec_env,
        norm_obs=False,
        norm_reward=True,
        clip_reward=10.0,
        gamma=float(sd_cfg.get("gamma", 0.90)),
    )
    try:
        policy_kwargs = {
            "net_arch": dict(
                pi=list(sd_cfg.get("net_arch", [128, 128])),
                vf=list(sd_cfg.get("net_arch", [128, 128])),
            ),
            "log_std_init": float(sd_cfg.get("log_std_init", -1.2)),
        }
        model = PPO(
            "MlpPolicy",
            vec_env,
            n_steps=int(sd_cfg.get("n_steps", 64)),
            batch_size=int(sd_cfg.get("batch_size", 128)),
            n_epochs=int(sd_cfg.get("n_epochs", 6)),
            learning_rate=float(sd_cfg.get("learning_rate", 0.00018)),
            gamma=float(sd_cfg.get("gamma", 0.90)),
            gae_lambda=float(sd_cfg.get("gae_lambda", 0.95)),
            clip_range=float(sd_cfg.get("clip_range", 0.2)),
            ent_coef=float(sd_cfg.get("ent_coef", 0.0)),
            vf_coef=float(sd_cfg.get("vf_coef", 1.0)),
            target_kl=target_kl,
            seed=int(train_seed),
            device="cpu",
            policy_kwargs=policy_kwargs,
            verbose=1,
        )
        # Warm-start action mean near champion Actuated Dual-Ring so step 0 doesn't chop platoons or inject noisy 0s-offset coordination.
        n_j = len(cfg["network"]["junction_ids"])
        n_mov = len(load_dual_ring_spec(cfg).movement_names)
        mov_end = n_j * n_mov
        gap_end = mov_end + n_j
        ord_end = gap_end + n_j * 4
        with torch.no_grad():
            bias = model.policy.action_net.bias
            bias[:mov_end] = float(sd_cfg.get("policy_prior_mov_bias", 0.7))
            bias[mov_end:gap_end] = 0.0
            bias[gap_end:ord_end] = float(sd_cfg.get("policy_prior_order_bias", 0.2))
            bias[ord_end] = float(sd_cfg.get("policy_prior_cycle_bias", -0.1))
            bias[ord_end + 1 : ord_end + 3] = 0.0
            bias[ord_end + 3] = float(sd_cfg.get("policy_prior_coord_bias", -0.3))
            ls_aux = float(sd_cfg.get("log_std_aux", -1.4))
            ls_core = float(sd_cfg.get("log_std_core", -0.55))
            log_std = model.policy.log_std
            log_std[:mov_end] = ls_aux
            log_std[mov_end:gap_end] = ls_core
            log_std[gap_end:ord_end] = ls_aux
            log_std[ord_end:] = ls_core
        cb = StageDTrainingCallback(
            n_workers=n_workers,
            checkpoint_freq_steps=ckpt_freq,
            run_dir=run_dir,
            total_timesteps=total_timesteps,
        )
        print(
            f"[Stage D] Starting {'SHORT TEST' if short_test else f'seed {train_seed}'} "
            f"({total_timesteps} cycle steps, {n_workers} workers)...",
            flush=True,
        )
        model.learn(total_timesteps=int(total_timesteps), callback=cb)
        final_path = run_dir / "stage_d_final.zip"
        model.save(final_path)
    finally:
        vec_env.close()
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir, ignore_errors=True)

    elapsed_s = time.time() - t0
    tag = f"{exp_name}_{'short_test' if short_test else f'seed_{train_seed}'}"
    curve_summary = save_training_artifacts(cb.records, run_dir, tag)
    safety_violations = quick_safety_audit(model, cfg, config_path, exp_name=exp_name)
    result = {
        "train_seed": int(train_seed),
        "short_test": bool(short_test),
        "total_timesteps": int(total_timesteps),
        "elapsed_s": float(elapsed_s),
        "safety_violations_audit": int(safety_violations),
        "final_model_path": str(run_dir / "stage_d_final.zip"),
        **curve_summary,
    }
    print(
        f"[Stage D {tag} DONE] elapsed={elapsed_s:.1f}s ({elapsed_s/60.0:.2f}m), "
        f"eps={result['episodes']}, macro_early={result['early_mean_reward']:.3f}, "
        f"macro_late={result['late_mean_reward']:.3f}, macro_delta={result['reward_delta']:+.3f} "
        f"(M={result['morning_delta']:+.3f}, E={result['evening_delta']:+.3f}, O={result['offpeak_delta']:+.3f}), "
        f"teleports={result['total_teleports']:.0f}, safety_violations={safety_violations}",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage D corridor PPO tuning Actuated/Coordinated-Actuated Dual-Ring.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "settings.toml")
    parser.add_argument("--exp", type=str, default="stage_d", choices=("stage_d", "stage_d_v2"))
    parser.add_argument("--short-test", action="store_true", help="Run quick test training run.")
    parser.add_argument("--train-seed", type=int, default=None, help="Run one specific training seed.")
    parser.add_argument("--all-seeds", action="store_true", help="Run all configured train_seeds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    exp_name = str(args.exp)
    sd_cfg = cfg["training"][exp_name]
    out_root = ROOT / sd_cfg.get("results_dir", f"results/{exp_name}")

    if args.short_test:
        short_steps = int(sd_cfg.get("short_test_timesteps", 6400))
        long_steps = int(sd_cfg.get("long_train_timesteps", 25600))
        res = train_single_run(
            config_path=args.config,
            train_seed=int(sd_cfg.get("train_seed_start", 1000)),
            total_timesteps=short_steps,
            run_dir=out_root / "short_test",
            short_test=True,
            exp_name=exp_name,
        )
        est_one_full_min = (res["elapsed_s"] / max(1, short_steps)) * long_steps / 60.0
        est_three_full_min = est_one_full_min * len(sd_cfg.get("train_seeds", [1000, 2000, 3000]))
        print(
            f"[{exp_name} Estimate] 1 full run ({long_steps} steps): ~{est_one_full_min:.1f} min; "
            f"3 full runs: ~{est_three_full_min:.1f} min.",
            flush=True,
        )
        return

    seeds = (
        [int(args.train_seed)]
        if args.train_seed is not None
        else [int(s) for s in sd_cfg.get("train_seeds", [1000, 2000, 3000])]
    )
    long_steps = int(sd_cfg.get("long_train_timesteps", 25600))
    summaries: list[dict] = []
    for seed in seeds:
        if not args.all_seeds and args.train_seed is None and len(seeds) > 1:
            print("Specify --short-test, --train-seed SEED, or --all-seeds.", flush=True)
            return
        res = train_single_run(
            config_path=args.config,
            train_seed=seed,
            total_timesteps=long_steps,
            run_dir=out_root / f"seed_{seed}",
            short_test=False,
            exp_name=exp_name,
        )
        summaries.append(res)

    if summaries:
        summary_csv = out_root / "training_runs_summary.csv"
        pd.DataFrame(summaries).to_csv(summary_csv, index=False)


if __name__ == "__main__":
    main()
