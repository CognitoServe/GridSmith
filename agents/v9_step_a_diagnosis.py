"""Step A (v9): Detailed morning-peak diagnosis of v8.1 adaptive vs ft_best_val on validation seeds ONLY.

Collects per-arm metrics on all 10 existing validation seeds (v5_val_5 + v8_rb_val_extra_5)
plus generates plots and writes results/v9_roundabouts/step_a_summary.json and
notes/V9_MORNING_DIAGNOSIS.md (with dark grey/orange matplotlib PNG plots in notes/).

Metrics per junction & arm:
  - avg wait / delay per arm (from raw tripinfo depart/origin edge)
  - queue-length time series per arm (1-min binned halted vehicles)
  - switches per hour
  - wasted green seconds (green ticks with zero vehicle leaving the approach stop line)
  - cross-arm waiting (NE/SW mean wait & p95 wait & max wait)
  - Rule 12 fairness override firings (and tick-by-tick count where any CROSS veh > 60 s)
  - spillback / ring-full gate skips & cuts
  - mean green duration & green share per group (MAIN vs CROSS)
"""

from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.roundabout_env import (
    ENTRY_ORDER,
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)
from agents.v81_reopt_and_stress import apply_v81_params, get_ft_best_val_plan
from agents.v5_part2_tune_baselines import compute_bl_delay

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
VAL_EXTRA_DIR = ROOT / "demand" / "v5_rb6" / "v8_val_extra"
V81_PARAMS_PATH = ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json"
OUT_DIR = ROOT / "results" / "v9_roundabouts"
NOTES_DIR = ROOT / "notes"

VAL_5 = (1120113, 1122217, 1124319, 1126429, 1128531)
VAL_EXTRA_5 = (4110113, 4112217, 4114319, 4116429, 4118531)
VAL_10 = VAL_5 + VAL_EXTRA_5
J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
WARMUP_S = 300
TOTAL_S = 3900


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    kind = task["kind"]
    seed = int(task["seed"])
    rp = Path(task["route"])
    specs = parse_roundabout_specs(NET, META)

    if kind == "ft":
        fp = task["params"]
        ctrl: Any = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in fp["greens_by_j"].items()},
            {j: int(v) for j, v in fp["offsets_by_j"].items()},
        )
    else:
        ap = task["params"]
        ctrl = ActuatedRoundaboutController(
            specs,
            cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(ap["synchronized_pairs"]),
            hold_clamp_max_s=60.0,
            rest_in_main=bool(ap["rest_in_main"]),
            force_serve_cross_in_sync=False,
        )
        apply_v81_params(ctrl, ap)

    # Precompute approach edge -> (j, arm) map & prev vehicle sets for discharge detection
    arm_prev_vids: dict[tuple[str, str], set[str]] = {(j, a): set() for j in J_IDS for a in ENTRY_ORDER}
    arm_green_s = {(j, a): 0 for j in J_IDS for a in ENTRY_ORDER}
    arm_wasted_g_s = {(j, a): 0 for j in J_IDS for a in ENTRY_ORDER}
    arm_wasted_zero_q_s = {(j, a): 0 for j in J_IDS for a in ENTRY_ORDER}
    arm_wait_sum_s = {(j, a): 0.0 for j in J_IDS for a in ENTRY_ORDER}
    arm_q_sum = {(j, a): 0.0 for j in J_IDS for a in ENTRY_ORDER}
    arm_switches = {(j, a): 0 for j in J_IDS for a in ENTRY_ORDER}
    arm_prev_g = {(j, a): False for j in J_IDS for a in ENTRY_ORDER}
    arm_green_runs: dict[tuple[str, str], list[int]] = {(j, a): [] for j in J_IDS for a in ENTRY_ORDER}
    arm_cur_run = {(j, a): 0 for j in J_IDS for a in ENTRY_ORDER}
    arm_discharged = {(j, a): 0 for j in J_IDS for a in ENTRY_ORDER}
    # 1-minute binned queue series (60 bins covering [300, 3900))
    n_bins = 60
    q_bins = np.zeros((n_bins, len(J_IDS), 4), dtype=np.float64)
    w_bins = np.zeros((n_bins, len(J_IDS), 4), dtype=np.float64)
    r12_ticks = {j: 0 for j in J_IDS}
    r12_events = {j: 0 for j in J_IDS}
    r12_prev = {j: False for j in J_IDS}

    def hook(t: int, traci, tm_by_j: dict[str, dict[str, str]]) -> None:
        nonlocal arm_prev_vids
        for ji, j in enumerate(J_IDS):
            sp = specs[j]
            any_cross_gt60 = False
            for ai, arm in enumerate(ENTRY_ORDER):
                key = (j, arm)
                cur_vids: set[str] = set()
                halted = 0
                wt_tick = 0.0
                for lid in sp.approach_lanes[arm]:
                    vids = traci.lane.getLastStepVehicleIDs(lid)
                    cur_vids.update(vids)
                    halted += int(traci.lane.getLastStepHaltingNumber(lid))
                    for vid in vids:
                        if float(traci.vehicle.getSpeed(vid)) < 0.1:
                            wt_tick += 1.0
                        if ai >= 2 and float(traci.vehicle.getAccumulatedWaitingTime(vid)) > 60.0:
                            any_cross_gt60 = True

                prev_vids = arm_prev_vids[key]
                left_cnt = len(prev_vids - cur_vids)
                arm_prev_vids[key] = cur_vids

                is_g = "G" in tm_by_j[j][sp.tls_ids[arm]]
                if t >= WARMUP_S:
                    bi = min(n_bins - 1, (t - WARMUP_S) // 60)
                    q_bins[bi, ji, ai] += halted
                    w_bins[bi, ji, ai] += wt_tick
                    arm_q_sum[key] += halted
                    arm_wait_sum_s[key] += wt_tick
                    if is_g:
                        arm_green_s[key] += 1
                        arm_cur_run[key] += 1
                        arm_discharged[key] += left_cnt
                        # Wasted green: green tick with zero vehicles leaving the stop line
                        if left_cnt == 0:
                            arm_wasted_g_s[key] += 1
                            if halted == 0 and len(cur_vids) == 0:
                                arm_wasted_zero_q_s[key] += 1
                        if not arm_prev_g[key]:
                            arm_switches[key] += 1
                    else:
                        if arm_prev_g[key] and arm_cur_run[key] > 0:
                            arm_green_runs[key].append(arm_cur_run[key])
                            arm_cur_run[key] = 0
                    arm_prev_g[key] = is_g

            if t >= WARMUP_S:
                if any_cross_gt60:
                    r12_ticks[j] += 1
                    if not r12_prev[j]:
                        r12_events[j] += 1
                r12_prev[j] = any_cross_gt60

    ti = OUT_DIR / "tmp_xml" / f"stepA_{kind}_{seed}.xml"
    res = run_roundabout_episode(
        NET, rp, seed, ctrl, specs,
        warmup_s=WARMUP_S, total_s=TOTAL_S, tripinfo_file=ti, step_hook=hook,
    )
    bl, _ = compute_bl_delay(ti, rp)

    # Flush trailing green runs
    for key in arm_cur_run:
        if arm_cur_run[key] > 0:
            arm_green_runs[key].append(arm_cur_run[key])

    # Cross-arm tripinfo wait breakdown (based on entry edge origin in route file)
    cross_waits = []
    main_waits = []
    for tr in ET.parse(ti).getroot().findall("tripinfo"):
        dep = float(tr.attrib["depart"])
        arr = float(tr.attrib["arrival"])
        if dep < 0 or not (WARMUP_S <= arr <= TOTAL_S):
            continue
        dl = tr.attrib.get("departLane", "")
        wt = float(tr.attrib["waitingTime"])
        if ("_NE" in dl) or ("_SW" in dl) or ("in_N" in dl) or ("in_S" in dl):
            cross_waits.append(wt)
        else:
            main_waits.append(wt)
    ti.unlink(missing_ok=True)

    # Summarize per-junction & per-arm
    arms_out: dict[str, Any] = {}
    for j in J_IDS:
        k = ctrl.kernels[j]
        arms_out[j] = {
            "ring_full_skips": int(k.ring_full_skips),
            "ring_full_cuts": int(k.ring_full_cuts),
            "r12_gt60_ticks": int(r12_ticks[j]),
            "r12_gt60_events": int(r12_events[j]),
            "arms": {},
        }
        for arm in ENTRY_ORDER:
            key = (j, arm)
            gs = arm_green_s[key]
            runs = arm_green_runs[key]
            arms_out[j]["arms"][arm] = {
                "wait_veh_s": round(arm_wait_sum_s[key], 1),
                "avg_q": round(arm_q_sum[key] / 3600.0, 3),
                "green_s": gs,
                "wasted_green_s": arm_wasted_g_s[key],
                "wasted_empty_s": arm_wasted_zero_q_s[key],
                "discharged": arm_discharged[key],
                "switches": arm_switches[key],
                "mean_green_len": round(float(np.mean(runs)) if runs else 0.0, 2),
                "min_green_len": int(min(runs)) if runs else 0,
                "max_green_len": int(max(runs)) if runs else 0,
            }

    return {
        "kind": kind,
        "seed": seed,
        "bl": float(bl),
        "avg_wait": float(res["avg_waiting_time_s"]),
        "max_wait": float(res["max_waiting_time_s"]),
        "switches_h": float(res["switches_per_hour"]),
        "fairness_overrides": int(getattr(ctrl, "fairness_overrides", 0)),
        "ring_occ_mean": float(res["ring_occ_mean"]),
        "ring_occ_max": float(res["ring_occ_max"]),
        "cross_wait_mean": float(np.mean(cross_waits)) if cross_waits else 0.0,
        "cross_wait_p95": float(np.percentile(cross_waits, 95)) if cross_waits else 0.0,
        "main_wait_mean": float(np.mean(main_waits)) if main_waits else 0.0,
        "col": int(res["collapsed"]),
        "tel": int(res["teleports"]),
        "viol": int(res["safety_violations"]),
        "arms": arms_out,
        "q_bins": (q_bins / 60.0).tolist(),  # mean halted vehicles per minute per (j, arm)
    }


def _make_plots(ft_rows: list[dict], ad_rows: list[dict], summary: dict[str, Any]) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0B0B0C",
        "axes.facecolor": "#131315",
        "axes.edgecolor": "#2D2D33",
        "axes.labelcolor": "#F2F2F0",
        "text.color": "#F2F2F0",
        "xtick.color": "#A1A1A6",
        "ytick.color": "#A1A1A6",
        "grid.color": "#232326",
        "font.size": 10,
    })

    # Plot 1: Per-arm waiting vehicle-seconds (FT grey vs v8.1 adaptive orange) across 24 arms
    labels = [f"{j}_{a}" for j in J_IDS for a in ENTRY_ORDER]
    ft_w = [summary["by_arm"][j][a]["ft_wait_veh_s"] for j in J_IDS for a in ENTRY_ORDER]
    ad_w = [summary["by_arm"][j][a]["ad_wait_veh_s"] for j in J_IDS for a in ENTRY_ORDER]
    ft_wg = [summary["by_arm"][j][a]["ft_wasted_g_s"] for j in J_IDS for a in ENTRY_ORDER]
    ad_wg = [summary["by_arm"][j][a]["ad_wasted_g_s"] for j in J_IDS for a in ENTRY_ORDER]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True)
    x = np.arange(len(labels))
    w = 0.38
    ax1.bar(x - w / 2, ft_w, w, color="#8A8A90", label="Tuned FT (ft_best_val)")
    ax1.bar(x + w / 2, ad_w, w, color="#FF6A1A", label="GridSmith OAC (v8.1)")
    ax1.set_ylabel("Stopped veh-s / hour")
    ax1.set_title("Morning Peak (10 val seeds) — Delay & Wasted Green by Junction Arm")
    ax1.grid(axis="y", alpha=0.5)
    ax1.legend(facecolor="#131315", edgecolor="#323238")

    ax2.bar(x - w / 2, ft_wg, w, color="#8A8A90", label="Tuned FT wasted green")
    ax2.bar(x + w / 2, ad_wg, w, color="#FF6A1A", label="OAC v8.1 wasted green")
    ax2.set_ylabel("Green s w/ 0 discharge")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax2.grid(axis="y", alpha=0.5)
    fig.tight_layout()
    fig.savefig(NOTES_DIR / "v9_morning_arm_breakdown.png", dpi=150)
    plt.close(fig)

    # Plot 2: Queue-length time series (1-min bins) averaged across 10 val seeds: MAIN (NW, SE) vs CROSS (NE, SW)
    ft_q = np.mean([np.array(r["q_bins"]) for r in ft_rows], axis=0)  # (60, 6, 4)
    ad_q = np.mean([np.array(r["q_bins"]) for r in ad_rows], axis=0)
    t_min = np.arange(60) + 5  # simulation minutes [5..64]

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), sharex=True)
    for idx, (ai, name) in enumerate([(0, "NW (heavy morning inbound)"), (1, "SE (opposing arterial)"), (2, "NE (cross arm)"), (3, "SW (cross arm)")]):
        ax = axes[idx // 2, idx % 2]
        ax.plot(t_min, ft_q[:, :, ai].sum(axis=1), color="#8A8A90", lw=2.0, label="Tuned FT")
        ax.plot(t_min, ad_q[:, :, ai].sum(axis=1), color="#FF6A1A", lw=2.0, label="OAC v8.1")
        ax.set_title(f"{name} — Total queue across 6 roundabouts")
        ax.set_ylabel("Halted vehicles")
        ax.grid(alpha=0.5)
        if idx == 0:
            ax.legend(facecolor="#131315", edgecolor="#323238")
        if idx >= 2:
            ax.set_xlabel("Simulation minute (after 5-min warmup)")
    fig.tight_layout()
    fig.savefig(NOTES_DIR / "v9_morning_queue_timeseries.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tmp_xml").mkdir(parents=True, exist_ok=True)

    ft_p = get_ft_best_val_plan("morning")
    ad_p = json.loads(V81_PARAMS_PATH.read_text(encoding="utf-8"))["morning"]

    tasks = []
    for s in VAL_10:
        rp = (VAL_DIR if s in VAL_5 else VAL_EXTRA_DIR) / f"morning_s{s}.rou.xml"
        tasks.append({"kind": "ft", "seed": s, "route": str(rp), "params": ft_p})
        tasks.append({"kind": "ad", "seed": s, "route": str(rp), "params": ad_p})

    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = [f.result() for f in as_completed([ex.submit(_run_one, t) for t in tasks])]

    ft_rows = sorted([r for r in rows if r["kind"] == "ft"], key=lambda r: r["seed"])
    ad_rows = sorted([r for r in rows if r["kind"] == "ad"], key=lambda r: r["seed"])

    by_arm: dict[str, dict[str, Any]] = {}
    by_j: dict[str, Any] = {}
    for j in J_IDS:
        by_arm[j] = {}
        by_j[j] = {
            "ft_r12_events": round(float(np.mean([r["arms"][j]["r12_gt60_events"] for r in ft_rows])), 2),
            "ad_r12_events": round(float(np.mean([r["arms"][j]["r12_gt60_events"] for r in ad_rows])), 2),
            "ft_r12_ticks": round(float(np.mean([r["arms"][j]["r12_gt60_ticks"] for r in ft_rows])), 1),
            "ad_r12_ticks": round(float(np.mean([r["arms"][j]["r12_gt60_ticks"] for r in ad_rows])), 1),
            "ft_skips": round(float(np.mean([r["arms"][j]["ring_full_skips"] for r in ft_rows])), 2),
            "ad_skips": round(float(np.mean([r["arms"][j]["ring_full_skips"] for r in ad_rows])), 2),
            "ft_cuts": round(float(np.mean([r["arms"][j]["ring_full_cuts"] for r in ft_rows])), 2),
            "ad_cuts": round(float(np.mean([r["arms"][j]["ring_full_cuts"] for r in ad_rows])), 2),
        }
        for arm in ENTRY_ORDER:
            fa = [r["arms"][j]["arms"][arm] for r in ft_rows]
            aa = [r["arms"][j]["arms"][arm] for r in ad_rows]
            by_arm[j][arm] = {
                "ft_wait_veh_s": round(float(np.mean([x["wait_veh_s"] for x in fa])), 1),
                "ad_wait_veh_s": round(float(np.mean([x["wait_veh_s"] for x in aa])), 1),
                "delta_wait_veh_s": round(float(np.mean([x["wait_veh_s"] for x in aa]) - np.mean([x["wait_veh_s"] for x in fa])), 1),
                "ft_avg_q": round(float(np.mean([x["avg_q"] for x in fa])), 3),
                "ad_avg_q": round(float(np.mean([x["avg_q"] for x in aa])), 3),
                "ft_green_s": round(float(np.mean([x["green_s"] for x in fa])), 1),
                "ad_green_s": round(float(np.mean([x["green_s"] for x in aa])), 1),
                "ft_wasted_g_s": round(float(np.mean([x["wasted_green_s"] for x in fa])), 1),
                "ad_wasted_g_s": round(float(np.mean([x["wasted_green_s"] for x in aa])), 1),
                "ft_wasted_empty_s": round(float(np.mean([x["wasted_empty_s"] for x in fa])), 1),
                "ad_wasted_empty_s": round(float(np.mean([x["wasted_empty_s"] for x in aa])), 1),
                "ft_discharged": round(float(np.mean([x["discharged"] for x in fa])), 1),
                "ad_discharged": round(float(np.mean([x["discharged"] for x in aa])), 1),
                "ft_switches": round(float(np.mean([x["switches"] for x in fa])), 1),
                "ad_switches": round(float(np.mean([x["switches"] for x in aa])), 1),
                "ft_mean_g": round(float(np.mean([x["mean_green_len"] for x in fa])), 2),
                "ad_mean_g": round(float(np.mean([x["mean_green_len"] for x in aa])), 2),
            }

    summary = {
        "n_val_seeds": len(VAL_10),
        "ft_bl_mean_s": round(float(np.mean([r["bl"] for r in ft_rows])), 3),
        "ad_bl_mean_s": round(float(np.mean([r["bl"] for r in ad_rows])), 3),
        "delta_bl_s": round(float(np.mean([r["bl"] for r in ad_rows]) - np.mean([r["bl"] for r in ft_rows])), 3),
        "ft_max_wait_s": round(float(np.mean([r["max_wait"] for r in ft_rows])), 2),
        "ad_max_wait_s": round(float(np.mean([r["max_wait"] for r in ad_rows])), 2),
        "ft_switches_h": round(float(np.mean([r["switches_h"] for r in ft_rows])), 1),
        "ad_switches_h": round(float(np.mean([r["switches_h"] for r in ad_rows])), 1),
        "ad_fairness_overrides_mean": round(float(np.mean([r["fairness_overrides"] for r in ad_rows])), 2),
        "ft_cross_wait_mean": round(float(np.mean([r["cross_wait_mean"] for r in ft_rows])), 2),
        "ad_cross_wait_mean": round(float(np.mean([r["cross_wait_mean"] for r in ad_rows])), 2),
        "ft_cross_wait_p95": round(float(np.mean([r["cross_wait_p95"] for r in ft_rows])), 2),
        "ad_cross_wait_p95": round(float(np.mean([r["cross_wait_p95"] for r in ad_rows])), 2),
        "ft_main_wait_mean": round(float(np.mean([r["main_wait_mean"] for r in ft_rows])), 2),
        "ad_main_wait_mean": round(float(np.mean([r["main_wait_mean"] for r in ad_rows])), 2),
        "ft_occ_mean": round(float(np.mean([r["ring_occ_mean"] for r in ft_rows])), 4),
        "ad_occ_mean": round(float(np.mean([r["ring_occ_mean"] for r in ad_rows])), 4),
        "by_j": by_j,
        "by_arm": by_arm,
    }
    (OUT_DIR / "step_a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _make_plots(ft_rows, ad_rows, summary)

    # Print crisp console digest
    print(f"FT bl={summary['ft_bl_mean_s']:.3f}s  AD_v81 bl={summary['ad_bl_mean_s']:.3f}s  Δ={summary['delta_bl_s']:+.3f}s")
    print(f"Switches/h: FT={summary['ft_switches_h']:.1f}  AD={summary['ad_switches_h']:.1f}  R12_overrides={summary['ad_fairness_overrides_mean']:.1f}")
    print(f"Cross wait mean/p95: FT={summary['ft_cross_wait_mean']:.2f}/{summary['ft_cross_wait_p95']:.2f}s  AD={summary['ad_cross_wait_mean']:.2f}/{summary['ad_cross_wait_p95']:.2f}s")
    print(f"Total wasted green (s/h, 24 arms): FT={sum(by_arm[j][a]['ft_wasted_g_s'] for j in J_IDS for a in ENTRY_ORDER):.0f}  AD={sum(by_arm[j][a]['ad_wasted_g_s'] for j in J_IDS for a in ENTRY_ORDER):.0f}")
    print(f"Total wasted EMPTY green (s/h, 24 arms): FT={sum(by_arm[j][a]['ft_wasted_empty_s'] for j in J_IDS for a in ENTRY_ORDER):.0f}  AD={sum(by_arm[j][a]['ad_wasted_empty_s'] for j in J_IDS for a in ENTRY_ORDER):.0f}")
    print("\nTop 8 worst Δ (AD - FT) arms by stopped veh-s/h:")
    flat = [(by_arm[j][a]["delta_wait_veh_s"], j, a, by_arm[j][a]) for j in J_IDS for a in ENTRY_ORDER]
    for d, j, a, x in sorted(flat, reverse=True)[:8]:
        print(f"  {j}_{a}: Δ={d:+7.1f}  FT_w={x['ft_wait_veh_s']:7.1f} AD_w={x['ad_wait_veh_s']:7.1f} | FT_g={x['ft_mean_g']:.1f} AD_g={x['ad_mean_g']:.1f} | wasted FT={x['ft_wasted_g_s']:.0f} AD={x['ad_wasted_g_s']:.0f} | sw FT={x['ft_switches']:.0f} AD={x['ad_switches']:.0f}")
    print("\nPer-junction Rule 12 (>60 s cross ticks/events) & spillback skips/cuts:")
    for j in J_IDS:
        bj = by_j[j]
        print(f"  {j}: r12_ev FT={bj['ft_r12_events']:.1f} AD={bj['ad_r12_events']:.1f} | r12_ticks FT={bj['ft_r12_ticks']:.0f} AD={bj['ad_r12_ticks']:.0f} | skips FT={bj['ft_skips']:.1f} AD={bj['ad_skips']:.1f} | cuts FT={bj['ft_cuts']:.1f} AD={bj['ad_cuts']:.1f}")
    print(f"[Step A] Done in {(time.time()-t0):.1f}s.")


if __name__ == "__main__":
    main()
