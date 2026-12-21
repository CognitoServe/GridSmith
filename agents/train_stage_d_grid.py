"""Train retuned 6-junction Stage D PPO agents on the Chandigarh 3x2 grid (multiple seeds)."""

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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import load_grid_config, parse_grid_network_specs
from envs.stage_d_grid_env import StageDGridEnv, StageDGridVecEnv, evaluate_grid_ppo_episode

VAL_SEEDS = (650113, 652217, 654319, 656429, 658531)
TRAIN_SEEDS = (620000, 630000, 640000)
SCENARIOS = ("morning", "evening", "offpeak")
VAL_DEMAND_DIR = ROOT / "demand" / "chandigarh_3x2" / "val"
OUT_ROOT = ROOT / "results" / "chandigarh_3x2" / "stage_d_grid"


def ensure_val_routes(cfg: dict) -> None:
    VAL_DEMAND_DIR.mkdir(parents=True, exist_ok=True)
    for sc in SCENARIOS:
        for seed in VAL_SEEDS:
            out_p = VAL_DEMAND_DIR / f"{sc}_seed{seed}.rou.xml"
            if not out_p.exists():
                generate_scenario_file(cfg, sc, seed, out_p)


def _val_worker(args: tuple[str, str, int, str]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ckpt_path, sc, seed, cfg_path = args
    cfg = load_grid_config(Path(cfg_path))
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    model = PPO.load(ckpt_path, device="cpu")
    r_file = str(VAL_DEMAND_DIR / f"{sc}_seed{seed}.rou.xml")
    res = evaluate_grid_ppo_episode(model, r_file, seed, cfg, specs, warmup_s=300, total_s=3900, mode="retuned_grid")
    res["scenario"] = sc
    res["ckpt"] = Path(ckpt_path).stem
    return res


def select_best_checkpoint(seed_dir: Path, cfg_path: Path, workers: int = 8) -> dict[str, Any]:
    ckpts = sorted((seed_dir / "checkpoints").glob("*.zip"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {seed_dir / 'checkpoints'}")
    tasks = [(str(c), sc, s, str(cfg_path)) for c in ckpts for sc in SCENARIOS for s in VAL_SEEDS]
    print(f"[Val] Evaluating {len(ckpts)} checkpoints x 15 val episodes = {len(tasks)} runs...", flush=True)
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
            "val_m_wait_s": round(float(sub[sub["scenario"] == "morning"]["avg_waiting_time_s"].mean()), 3),
            "val_e_wait_s": round(float(sub[sub["scenario"] == "evening"]["avg_waiting_time_s"].mean()), 3),
            "val_o_wait_s": round(float(sub[sub["scenario"] == "offpeak"]["avg_waiting_time_s"].mean()), 3),
            "val_maxw_worst_s": round(float(sub["max_waiting_time_s"].max()), 1),
            "val_tel": tel,
            "val_col": col,
            "val_viol": viol,
            "val_collapsed": collapsed,
            "qualified": ok,
        })
    sdf = pd.DataFrame(summary).sort_values(["qualified", "val_wait_s"], ascending=[False, True])
    sdf.to_csv(seed_dir / "val_checkpoints_summary.csv", index=False)
    print(sdf.to_string(index=False), flush=True)
    qual = sdf[sdf["qualified"]]
    if qual.empty:
        return {"status": "NO_QUALIFIED", "best_ckpt": None, "val_wait_s": float("nan")}
    best = qual.iloc[0]
    best_src = seed_dir / "checkpoints" / f"{best['ckpt']}.zip"
    best_dst = seed_dir / "best_stage_d_grid.zip"
    best_dst.write_bytes(best_src.read_bytes())
    return {
        "status": "QUALIFIED",
        "best_ckpt": str(best["ckpt"]),
        "best_path": str(best_dst),
        "val_wait_s": float(best["val_wait_s"]),
        "val_m_wait_s": float(best["val_m_wait_s"]),
        "val_e_wait_s": float(best["val_e_wait_s"]),
        "val_o_wait_s": float(best["val_o_wait_s"]),
        "val_maxw_worst_s": float(best["val_maxw_worst_s"]),
    }


def train_one_seed(train_seed: int, total_steps: int, n_workers: int, cfg_path: Path, ckpt_freq_steps: int) -> dict[str, Any]:
    seed_dir = OUT_ROOT / f"seed_{train_seed}"
    (seed_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vec = StageDGridVecEnv(n_workers=n_workers, cfg_path=cfg_path, train_seed_start=train_seed, num_seconds=1380, warmup_s=180)
    try:
        model = PPO(
            "MlpPolicy",
            vec,
            n_steps=64,
            batch_size=128,
            n_epochs=6,
            learning_rate=3e-4,
            gamma=0.90,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=1.0,
            policy_kwargs={"net_arch": [256, 256], "log_std_init": -1.1},
            seed=train_seed,
            device="cpu",
            verbose=0,
        )
        cb = CheckpointCallback(
            save_freq=max(1, ckpt_freq_steps // n_workers),
            save_path=str(seed_dir / "checkpoints"),
            name_prefix="stage_d_grid",
        )
        print(f"[Train seed={train_seed}] Starting {total_steps} steps with {n_workers} workers...", flush=True)
        model.learn(total_timesteps=total_steps, callback=cb, progress_bar=False)
        model.save(str(seed_dir / "checkpoints" / f"stage_d_grid_{total_steps}_steps.zip"))
    finally:
        vec.close()
    dt_m = (time.time() - t0) / 60.0
    print(f"[Train seed={train_seed}] Finished {total_steps} steps in {dt_m:.2f} min", flush=True)
    sel = select_best_checkpoint(seed_dir, cfg_path, workers=min(10, n_workers))
    sel["train_seed"] = train_seed
    sel["train_minutes"] = round(dt_m, 2)
    return sel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "chandigarh_3x2.toml"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=38400)
    parser.add_argument("--ckpt-freq", type=int, default=12800)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_grid_config(cfg_path)
    ensure_val_routes(cfg)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    sels = []
    for s in args.seeds:
        sels.append(train_one_seed(int(s), int(args.steps), int(args.workers), cfg_path, int(args.ckpt_freq)))
    sdf = pd.DataFrame(sels)
    sdf.to_csv(OUT_ROOT / "seed_selection_summary.csv", index=False)
    print("\n=== STAGE D GRID SEED SELECTION SUMMARY ===")
    print(sdf.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
