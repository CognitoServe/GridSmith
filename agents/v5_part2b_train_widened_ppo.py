"""Part B (v5 Part 2b): Train 3 seeds of widened parameter-shared residual PPO (62-D -> 12-D).

Trains around results/v5_roundabouts/part2b/bb_opt_widened_params.json with Rule 12
(cross_fairness_wait_s = 60 s) active and NO hybrid_tod.
Saves checkpoints and validation summaries to results/v5_roundabouts/part2b/residual_ppo_widened/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v5_part2_tune_baselines import VAL_DIR, VAL_SEEDS, compute_bl_delay
from envs.rb6_shared_env import RB6SharedVecEnv, evaluate_rb6_residual
from envs.roundabout_env import parse_roundabout_specs

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
BB_PATH = ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json"
OUT_ROOT = ROOT / "results" / "v5_roundabouts" / "part2b" / "residual_ppo_widened"
TRAIN_SEEDS = (1130000, 1140000, 1150000)
SCENARIOS = ("morning", "evening", "offpeak")


def _val_wk(args: tuple[str, str, int]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ckpt, sc, seed = args
    specs = parse_roundabout_specs(NET, META)
    bb = json.loads(BB_PATH.read_text(encoding="utf-8"))
    model = PPO.load(ckpt, device="cpu")
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_ROOT / f"val_tmp_{os.getpid()}_{Path(ckpt).stem}_{sc}_{seed}.xml"
    r = evaluate_rb6_residual(model, rp, seed, sc, bb[sc], specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    r.update({"ckpt": Path(ckpt).stem, "sc": sc, "bl": bl})
    return r


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sim-cycles", type=int, default=9600)
    parser.add_argument("--ckpt-cycles", type=int, default=3200)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sels = []
    for ts in TRAIN_SEEDS:
        sd = OUT_ROOT / f"seed_{ts}"
        (sd / "checkpoints").mkdir(parents=True, exist_ok=True)
        tot_steps = args.sim_cycles * 6
        t0 = time.time()
        vec = RB6SharedVecEnv(args.workers, ts + 700, BB_PATH)
        try:
            model = PPO(
                "MlpPolicy", vec, n_steps=64, batch_size=256, n_epochs=6,
                learning_rate=2e-4, gamma=0.90, gae_lambda=0.95, clip_range=0.2,
                ent_coef=0.0, vf_coef=1.0,
                policy_kwargs={"net_arch": [96, 96], "log_std_init": -1.4},
                seed=ts + 700, device="cpu", verbose=0,
            )
            cb = CheckpointCallback(
                save_freq=max(1, args.ckpt_cycles // args.workers),
                save_path=str(sd / "checkpoints"), name_prefix="rb6w_res",
            )
            print(f"[Part B Widened PPO seed={ts}] {args.sim_cycles} cycles ({tot_steps} SB3 steps)...", flush=True)
            model.learn(total_timesteps=tot_steps, callback=cb, progress_bar=False)
            model.save(str(sd / "checkpoints" / f"rb6w_res_{tot_steps}_steps.zip"))
        finally:
            vec.close()
        dt_m = (time.time() - t0) / 60.0
        ckpts = sorted((sd / "checkpoints").glob("*.zip"))
        tasks = [(str(c), sc, s) for c in ckpts for sc in SCENARIOS for s in VAL_SEEDS]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_val_wk, t) for t in tasks]):
                rows.append(fut.result())
        vdf = pd.DataFrame(rows)
        vdf.to_csv(sd / "val_ckpts_runs.csv", index=False)
        sm = vdf.groupby("ckpt").agg(
            wait_s=("avg_waiting_time_s", "mean"), bl_s=("bl", "mean"),
            tel=("teleports", "sum"), col=("collisions", "sum"), viol=("safety_violations", "sum"),
            collapsed=("collapsed", "sum"),
        ).reset_index()
        sm["qualified"] = (sm["tel"] == 0) & (sm["col"] == 0) & (sm["viol"] == 0) & (sm["collapsed"] == 0)
        sm = sm.sort_values(["qualified", "tel", "col", "viol", "collapsed", "bl_s"], ascending=[False, True, True, True, True, True])
        sm.to_csv(sd / "val_ckpts_summary.csv", index=False)
        print(f"[widened seed={ts} done in {dt_m:.1f} min]\n{sm.round(3).to_string(index=False)}", flush=True)
        b = sm.iloc[0]
        src = sd / "checkpoints" / f"{b['ckpt']}.zip"
        dst = sd / "best_rb6w_residual.zip"
        dst.write_bytes(src.read_bytes())
        sels.append({
            "train_seed": ts, "best_ckpt": str(b["ckpt"]), "qualified": bool(b["qualified"]),
            "val_bl_s": round(float(b["bl_s"]), 3), "val_wait_s": round(float(b["wait_s"]), 3),
            "val_tel": int(b["tel"]), "val_col": int(b["col"]), "val_viol": int(b["viol"]),
            "val_collapsed": int(b["collapsed"]), "train_minutes": round(dt_m, 2),
        })
    sdf = pd.DataFrame(sels)
    sdf.to_csv(OUT_ROOT / "seed_selection_summary.csv", index=False)
    print("\n=== v5 PART B WIDENED RESIDUAL PPO SEED SELECTION SUMMARY ===")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
