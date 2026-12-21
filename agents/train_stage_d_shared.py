"""Train parameter-shared 6-junction Stage D PPO policy on Chandigarh 3x2 grid.

ONE network controls all 6 junctions (Dakshin 3-lane & Udyog 2-lane) with 4 padded
neighbour slots + mask bits + road-type id. Uses the same simulator-cycle budget per seed
as the joint policy (25,600 simulator cycles/seed = 153,600 per-junction PPO transitions/seed).
Selects best checkpoint strictly on Stage 2b validation seeds [710113..718531] by:
  0 tel, 0 col, 0 viol, 0 collapses -> lowest backlog-inclusive delay.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.policies import ActorCriticPolicy

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import load_grid_config, parse_grid_network_specs
from envs.stage_d_shared_env import (
    StageDSharedGridVecEnv,
    evaluate_shared_ppo_episode,
)

S2B_VAL_SEEDS = (710113, 712217, 714319, 716429, 718531)
S2B_TRAIN_SEEDS = (720000, 730000, 740000)
SCENARIOS = ("morning", "evening", "offpeak")
VAL_DIR = ROOT / "demand" / "chandigarh_3x2" / "s2b_val"
OUT_ROOT = ROOT / "results" / "chandigarh_3x2" / "stage2b" / "stage_d_shared"


class DualHeadActorCriticPolicy(ActorCriticPolicy):
    """Optional variant: shared trunk with separate action heads for 3-lane Dakshin vs 2-lane Udyog."""

    def _build_mlp_extractor(self) -> None:
        super()._build_mlp_extractor()
        pi_dim = self.mlp_extractor.latent_dim_pi
        act_dim = int(self.action_space.shape[0])
        self.action_net_d = nn.Linear(pi_dim, act_dim)
        self.action_net_u = nn.Linear(pi_dim, act_dim)

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        return super()._get_action_dist_from_latent(latent_pi)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        values = self.value_net(latent_vf)
        is_d = obs[:, 48:49].clamp(0.0, 1.0)
        mean_actions = is_d * self.action_net_d(latent_pi) + (1.0 - is_d) * self.action_net_u(latent_pi)
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, values, log_prob

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        values = self.value_net(latent_vf)
        is_d = obs[:, 48:49].clamp(0.0, 1.0)
        mean_actions = is_d * self.action_net_d(latent_pi) + (1.0 - is_d) * self.action_net_u(latent_pi)
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def _predict(self, observation: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        features = self.extract_features(observation)
        latent_pi = self.mlp_extractor.forward_actor(features)
        is_d = observation[:, 48:49].clamp(0.0, 1.0)
        mean_actions = is_d * self.action_net_d(latent_pi) + (1.0 - is_d) * self.action_net_u(latent_pi)
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        return distribution.get_actions(deterministic=deterministic)


def ensure_val_routes(cfg: dict) -> None:
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    for sc in SCENARIOS:
        for seed in S2B_VAL_SEEDS:
            out_p = VAL_DIR / f"{sc}_seed{seed}.rou.xml"
            if not out_p.exists():
                generate_scenario_file(cfg, sc, seed, out_p)


def _val_worker(args: tuple[str, str, int, str, str]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ckpt_path, sc, seed, cfg_path, ti_path = args
    cfg = load_grid_config(Path(cfg_path))
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    model = PPO.load(ckpt_path, device="cpu")
    rp = VAL_DIR / f"{sc}_seed{seed}.rou.xml"
    r = evaluate_shared_ppo_episode(model, str(rp), seed, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=ti_path)
    sched = parse_route_departs_and_origins(rp)
    xm = compute_xml_metrics(Path(ti_path), sched)
    r["scenario"] = sc
    r["ckpt"] = Path(ckpt_path).stem
    r["backlog_incl_delay_s"] = round(xm["backlog_incl_delay_s"], 4)
    r["backlog_incl_max_s"] = round(xm["backlog_incl_max_s"], 4)
    return r


def select_best_checkpoint(seed_dir: Path, cfg_path: Path, workers: int = 10) -> dict[str, Any]:
    ckpts = sorted((seed_dir / "checkpoints").glob("*.zip"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {seed_dir / 'checkpoints'}")
    ti_dir = seed_dir / "val_tripinfo"
    ti_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (str(c), sc, s, str(cfg_path), str(ti_dir / f"{c.stem}_{sc}_s{s}.xml"))
        for c in ckpts for sc in SCENARIOS for s in S2B_VAL_SEEDS
    ]
    print(f"[Shared Val] Evaluating {len(ckpts)} ckpts x 15 val episodes = {len(tasks)} runs...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_val_worker, t) for t in tasks]):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    df.to_csv(seed_dir / "val_checkpoints_runs.csv", index=False)

    summary = []
    for ckpt, sub in df.groupby("ckpt"):
        tel = int(sub["teleports"].sum())
        col = int(sub["collisions"].sum())
        viol = int(sub["safety_violations"].sum())
        collapsed = int(sub["collapsed"].sum())
        ok = (tel == 0 and col == 0 and viol == 0 and collapsed == 0)
        summary.append({
            "ckpt": ckpt,
            "val_wait_s": round(float(sub["avg_waiting_time_s"].mean()), 3),
            "val_bl_delay_s": round(float(sub["backlog_incl_delay_s"].mean()), 3),
            "val_m_bl_s": round(float(sub[sub["scenario"] == "morning"]["backlog_incl_delay_s"].mean()), 3),
            "val_e_bl_s": round(float(sub[sub["scenario"] == "evening"]["backlog_incl_delay_s"].mean()), 3),
            "val_o_bl_s": round(float(sub[sub["scenario"] == "offpeak"]["backlog_incl_delay_s"].mean()), 3),
            "val_maxw_worst_s": round(float(sub["max_waiting_time_s"].max()), 1),
            "val_tel": tel,
            "val_col": col,
            "val_viol": viol,
            "val_collapsed": collapsed,
            "qualified": ok,
        })
    sdf = pd.DataFrame(summary).sort_values(
        ["qualified", "val_tel", "val_col", "val_viol", "val_collapsed", "val_bl_delay_s"],
        ascending=[False, True, True, True, True, True],
    )
    sdf.to_csv(seed_dir / "val_checkpoints_summary.csv", index=False)
    print(sdf.to_string(index=False), flush=True)
    qual = sdf[sdf["qualified"]]
    if qual.empty:
        return {"status": "NO_QUALIFIED", "best_ckpt": None, "val_wait_s": float("nan"), "val_bl_delay_s": float("nan")}
    best = qual.iloc[0]
    best_src = seed_dir / "checkpoints" / f"{best['ckpt']}.zip"
    best_dst = seed_dir / "best_stage_d_shared.zip"
    best_dst.write_bytes(best_src.read_bytes())
    return {
        "status": "QUALIFIED",
        "best_ckpt": str(best["ckpt"]),
        "best_path": str(best_dst),
        "val_wait_s": float(best["val_wait_s"]),
        "val_bl_delay_s": float(best["val_bl_delay_s"]),
        "val_m_bl_s": float(best["val_m_bl_s"]),
        "val_e_bl_s": float(best["val_e_bl_s"]),
        "val_o_bl_s": float(best["val_o_bl_s"]),
        "val_maxw_worst_s": float(best["val_maxw_worst_s"]),
    }


def train_one_seed(
    train_seed: int,
    sim_cycles: int,
    n_workers: int,
    cfg_path: Path,
    ckpt_freq_cycles: int,
    separate_heads: bool = False,
    out_root: Path = OUT_ROOT,
) -> dict[str, Any]:
    seed_dir = out_root / f"seed_{train_seed}"
    (seed_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    total_sb3_steps = int(sim_cycles) * 6  # 6 junctions per simulator cycle
    t0 = time.time()
    vec = StageDSharedGridVecEnv(
        n_workers=n_workers, cfg_path=cfg_path, train_seed_start=train_seed, num_seconds=1380, warmup_s=180
    )
    try:
        policy_cls = DualHeadActorCriticPolicy if separate_heads else "MlpPolicy"
        model = PPO(
            policy_cls,
            vec,
            n_steps=64,
            batch_size=256,
            n_epochs=6,
            learning_rate=3e-4,
            gamma=0.90,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=1.0,
            policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.1},
            seed=train_seed,
            device="cpu",
            verbose=0,
        )
        cb = CheckpointCallback(
            save_freq=max(1, int(ckpt_freq_cycles) // n_workers),
            save_path=str(seed_dir / "checkpoints"),
            name_prefix="stage_d_shared",
        )
        print(f"[Shared Train seed={train_seed}] heads={'dual' if separate_heads else 'single'} sim_cycles={sim_cycles} sb3_steps={total_sb3_steps} workers={n_workers}...", flush=True)
        model.learn(total_timesteps=total_sb3_steps, callback=cb, progress_bar=False)
        model.save(str(seed_dir / "checkpoints" / f"stage_d_shared_{total_sb3_steps}_steps.zip"))
    finally:
        vec.close()
    dt_m = (time.time() - t0) / 60.0
    print(f"[Shared Train seed={train_seed}] Done in {dt_m:.2f} min", flush=True)
    sel = select_best_checkpoint(seed_dir, cfg_path, workers=min(10, n_workers))
    sel["train_seed"] = train_seed
    sel["train_minutes"] = round(dt_m, 2)
    sel["separate_heads"] = bool(separate_heads)
    return sel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "chandigarh_3x2.toml"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sim-cycles", type=int, default=25600)
    parser.add_argument("--ckpt-cycles", type=int, default=6400)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(S2B_TRAIN_SEEDS))
    parser.add_argument("--separate-heads", action="store_true")
    parser.add_argument("--out-root", type=str, default=str(OUT_ROOT))
    args = parser.parse_args()

    cfg_path = Path(args.config)
    out_root = Path(args.out_root)
    cfg = load_grid_config(cfg_path)
    ensure_val_routes(cfg)
    out_root.mkdir(parents=True, exist_ok=True)

    sels = []
    for s in args.seeds:
        sels.append(train_one_seed(
            int(s), int(args.sim_cycles), int(args.workers), cfg_path, int(args.ckpt_cycles),
            separate_heads=bool(args.separate_heads), out_root=out_root,
        ))
    sdf = pd.DataFrame(sels)
    sdf.to_csv(out_root / "seed_selection_summary.csv", index=False)
    print("\n=== SHARED STAGE D SEED SELECTION SUMMARY ===")
    print(sdf.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
