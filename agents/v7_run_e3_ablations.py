"""v7 E3: Equal-budget 3-seed RL ablations on Chandigarh 3x2 crossings (validation seeds ONLY).

Budget: 12,800 simulator cycles = 76,800 SB3 transitions per seed (matches existing
stage_d_shared_76800_steps checkpoints, which are REUSED rather than rerun!).

Variants compared:
  1. direct_queue_rew  (REUSED existing stage_d_shared seeds [720000, 730000, 740000] at 76,800 steps)
  2. residual_bbopt    (NEW 3 seeds [3410000, 3420000, 3430000] — residuals around bb_opt_best_params.json)
  3. direct_delay_rew  (NEW 3 seeds [3510000, 3520000, 3530000] — delay-based reward instead of queue-based)

Logs BOTH per-episode training reward curves (train_reward_curve.csv) AND validation delay curves
(val_checkpoints_summary.csv). Selects checkpoints strictly on s2b_val_5 [710113..718531].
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

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.grid_3x2_env import load_grid_config, parse_grid_network_specs
from envs.v7_rl_env import V7SharedGridVecEnv, evaluate_v7_shared_episode

S2B_VAL_SEEDS = (710113, 712217, 714319, 716429, 718531)
SCENARIOS = ("morning", "evening", "offpeak")
VAL_DIR = ROOT / "demand" / "chandigarh_3x2" / "s2b_val"
OUT_ROOT = ROOT / "results" / "v7_rl" / "e3_ablations"
CFG_PATH = ROOT / "config" / "chandigarh_3x2.toml"

VARIANT_SEEDS = {
    "residual_bbopt": (3410000, 3420000, 3430000),
    "direct_delay_rew": (3510000, 3520000, 3530000),
}


class RewardLogCallback(BaseCallback):
    """Lightweight callback recording episode reward vs SB3 timesteps."""

    def __init__(self, out_csv: Path) -> None:
        super().__init__()
        self.out_csv = out_csv
        self.rows: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "ep_reward" in info:
                self.rows.append({
                    "steps": int(self.num_timesteps),
                    "ep_reward": round(float(info["ep_reward"]), 4),
                    "ep_len": int(info.get("ep_len", 0)),
                })
        return True

    def _on_training_end(self) -> None:
        if self.rows:
            pd.DataFrame(self.rows).to_csv(self.out_csv, index=False)


def _val_worker(args: tuple[str, str, int, str, str]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    ckpt_p, sc, seed, mode, ti_p = args
    cfg = load_grid_config(CFG_PATH)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    model = PPO.load(ckpt_p, device="cpu")
    rp = VAL_DIR / f"{sc}_seed{seed}.rou.xml"
    r = evaluate_v7_shared_episode(
        model, str(rp), seed, cfg, specs, mode=mode, scenario_hint=sc,
        warmup_s=300, total_s=3900, tripinfo_file=ti_p,
    )
    Path(ti_p).unlink(missing_ok=True)
    r.update({"ckpt": Path(ckpt_p).stem, "scenario": sc, "seed": seed})
    return r


def run_variant(mode: str, seeds: tuple[int, ...], sim_cycles: int, ckpt_cycles: int, workers: int) -> dict[str, Any]:
    var_dir = OUT_ROOT / mode
    var_dir.mkdir(parents=True, exist_ok=True)
    sels = []
    tot_steps = sim_cycles * 6
    for s in seeds:
        sd = var_dir / f"seed_{s}"
        sel_p = sd / "val_checkpoints_summary.csv"
        meta_p = sd / "seed_meta.json"
        if meta_p.exists() and sel_p.exists():
            print(f"[E3 {mode} seed={s}] CACHED", flush=True)
            sels.append(json.loads(meta_p.read_text(encoding="utf-8")))
            continue
        (sd / "checkpoints").mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        vec = V7SharedGridVecEnv(n_workers=workers, cfg_path=CFG_PATH, train_seed_start=s, mode=mode, num_seconds=1380, warmup_s=180)
        try:
            model = PPO(
                "MlpPolicy", vec,
                n_steps=64, batch_size=256, n_epochs=6,
                learning_rate=3e-4, gamma=0.90, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.0, vf_coef=1.0,
                policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.1},
                seed=s, device="cpu", verbose=0,
            )
            cb_ckpt = CheckpointCallback(
                save_freq=max(1, ckpt_cycles // workers),
                save_path=str(sd / "checkpoints"),
                name_prefix=f"e3_{mode}",
            )
            cb_rew = RewardLogCallback(sd / "train_reward_curve.csv")
            print(f"[E3 {mode} seed={s}] Training {sim_cycles} cycles ({tot_steps} SB3 steps) on {workers} workers...", flush=True)
            model.learn(total_timesteps=tot_steps, callback=[cb_ckpt, cb_rew], progress_bar=False)
            model.save(str(sd / "checkpoints" / f"e3_{mode}_{tot_steps}_steps.zip"))
        finally:
            vec.close()
        dt_m = (time.time() - t0) / 60.0
        ckpts = sorted((sd / "checkpoints").glob("*.zip"))
        tasks = [
            (str(c), sc, vs, mode, str(sd / f"tmp_{os.getpid()}_{c.stem}_{sc}_{vs}.xml"))
            for c in ckpts for sc in SCENARIOS for vs in S2B_VAL_SEEDS
        ]
        print(f"[E3 {mode} seed={s}] Train done in {dt_m:.2f} min. Validating {len(tasks)} runs...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=min(12, workers)) as ex:
            for fut in as_completed([ex.submit(_val_worker, t) for t in tasks]):
                rows.append(fut.result())
        df = pd.DataFrame(rows)
        df.to_csv(sd / "val_checkpoints_runs.csv", index=False)
        sm = df.groupby("ckpt").agg(
            val_wait_s=("avg_waiting_time_s", "mean") if "avg_waiting_time_s" in df.columns else ("avg_wait_s", "mean"),
            val_bl_delay_s=("bl_delay_s", "mean"),
            val_tel=("teleports", "sum"),
            val_col=("collisions", "sum"),
            val_viol=("safety_violations", "sum"),
            val_collapsed=("collapsed", "sum"),
        ).reset_index()
        sm["qualified"] = (sm["val_tel"] == 0) & (sm["val_col"] == 0) & (sm["val_viol"] == 0) & (sm["val_collapsed"] == 0)
        sm = sm.sort_values(["qualified", "val_tel", "val_col", "val_viol", "val_collapsed", "val_bl_delay_s"],
                            ascending=[False, True, True, True, True, True])
        sm.to_csv(sel_p, index=False)
        print(sm.round(3).to_string(index=False), flush=True)
        best = sm.iloc[0]
        src = sd / "checkpoints" / f"{best['ckpt']}.zip"
        (sd / f"best_{mode}.zip").write_bytes(src.read_bytes())
        meta = {
            "mode": mode, "train_seed": int(s), "sim_cycles": sim_cycles, "sb3_steps": tot_steps,
            "best_ckpt": str(best["ckpt"]), "qualified": bool(best["qualified"]),
            "val_bl_delay_s": round(float(best["val_bl_delay_s"]), 3),
            "val_wait_s": round(float(best["val_wait_s"]), 3),
            "val_tel": int(best["val_tel"]), "val_col": int(best["val_col"]),
            "val_viol": int(best["val_viol"]), "val_collapsed": int(best["val_collapsed"]),
            "train_minutes": round(dt_m, 2),
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        sels.append(meta)
    pd.DataFrame(sels).to_csv(var_dir / "seed_selection_summary.csv", index=False)
    vals = [x["val_bl_delay_s"] for x in sels]
    return {
        "mode": mode, "n_seeds": len(sels), "sim_cycles": sim_cycles, "sb3_steps": tot_steps,
        "reused": False,
        "n_qualified": sum(1 for x in sels if x["qualified"]),
        "mean_val_bl_s": round(float(np.mean(vals)), 3),
        "sd_val_bl_s": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3),
        "total_train_minutes": round(sum(x["train_minutes"] for x in sels), 2),
        "seeds": sels,
    }


def load_reused_direct_queue() -> dict[str, Any]:
    """Reuse existing stage_d_shared checkpoints strictly at 76,800 SB3 steps (12,800 sim cycles) — NO rerun!"""
    base = ROOT / "results" / "chandigarh_3x2" / "stage2b" / "stage_d_shared"
    seeds = []
    for s in (720000, 730000, 740000):
        df = pd.read_csv(base / f"seed_{s}" / "val_checkpoints_summary.csv")
        row = df[df["ckpt"] == "stage_d_shared_76800_steps"].iloc[0]
        seeds.append({
            "mode": "direct_queue_rew", "train_seed": s, "sim_cycles": 12800, "sb3_steps": 76800,
            "best_ckpt": str(row["ckpt"]), "qualified": bool(row["qualified"]),
            "val_bl_delay_s": round(float(row["val_bl_delay_s"]), 3),
            "val_wait_s": round(float(row["val_wait_s"]), 3),
            "val_tel": int(row["val_tel"]), "val_col": int(row["val_col"]),
            "val_viol": int(row["val_viol"]), "val_collapsed": int(row["val_collapsed"]),
            "train_minutes": 0.0,  # reused checkpoint — 0 new compute!
        })
    vals = [x["val_bl_delay_s"] for x in seeds]
    return {
        "mode": "direct_queue_rew", "n_seeds": 3, "sim_cycles": 12800, "sb3_steps": 76800,
        "reused": True,
        "source_note": "Reused existing stage_d_shared checkpoints at 76,800 SB3 steps (12,800 sim cycles); zero rerun.",
        "n_qualified": sum(1 for x in seeds if x["qualified"]),
        "mean_val_bl_s": round(float(np.mean(vals)), 3),
        "sd_val_bl_s": round(float(np.std(vals, ddof=1)), 3),
        "total_train_minutes": 0.0,
        "seeds": seeds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-cycles", type=int, default=12800)
    parser.add_argument("--ckpt-cycles", type=int, default=6400)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--variants", nargs="+", default=["residual_bbopt", "direct_delay_rew"])
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = [load_reused_direct_queue()]
    for v in args.variants:
        results.append(run_variant(v, VARIANT_SEEDS[v], args.sim_cycles, args.ckpt_cycles, args.workers))

    # Reference line: bb_opt mean validation bl_delay_s across the 3 scenarios (no badge)
    bb = json.loads((ROOT / "results/chandigarh_3x2/stage3b/bb_opt_best_params.json").read_text(encoding="utf-8"))
    bb_val_mean = round(float(np.mean([bb[sc]["val_bl_delay_s"] for sc in SCENARIOS])), 3)

    summary = {
        "claim_label": (
            "Chandigarh-style simulation using real road geometry; traffic, demand level "
            "and the current-style signal plan NOT validated against real data."
        ),
        "budget_sim_cycles_per_seed": args.sim_cycles,
        "budget_sb3_steps_per_seed": args.sim_cycles * 6,
        "val_seeds": list(S2B_VAL_SEEDS),
        "bb_opt_val_mean_ref_s": bb_val_mean,
        "variants": results,
    }
    (OUT_ROOT / "e3_ablations_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== E3 ABLATIONS SUMMARY (VALIDATION SEEDS, EQUAL 12,800 CYCLES) ===")
    for r in results:
        print(f"  {r['mode']:20s}: {r['mean_val_bl_s']:6.3f} ± {r['sd_val_bl_s']:5.3f} s  ({r['n_qualified']}/{r['n_seeds']} qual, reused={r['reused']})")
    print(f"  bb_opt (ref)        : {bb_val_mean:6.3f} s")


if __name__ == "__main__":
    main()
