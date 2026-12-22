"""Part 2 (v5): No-AI demand sweep on the 6-roundabout Chandigarh-style network (chandigarh_rb6).

Uses ONLY fixed_time and actuated on v5_sweep_seeds ([1110003, 1110027, 1110051]).
No algorithm/AI runs until demand is LOCKED.
"""

from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "part2"
SWEEP_SEEDS = (1110003, 1110027, 1110051)


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    nw, se, cr, seed, cname = task["nw"], task["se"], task["cr"], task["seed"], task["ctrl"]
    rp = Path(task["rp"])
    if cname == "fixed_time":
        # Reasonable peak Webster-style split (~102s cycle: main 60/30 on D/U -> 54/36, 48/24)
        gm_d, gc_d = int(round(min(60, max(20, nw * 0.048)))), int(round(min(40, max(14, cr * 0.085))))
        gm_u, gc_u = int(round(min(60, max(20, nw * 0.052)))), int(round(min(40, max(14, cr * 0.080))))
        greens = {"D1": (gm_d, gc_d), "D2": (gm_d, gc_d), "D3": (gm_d, gc_d),
                  "U1": (gm_u, gc_u), "U2": (gm_u, gc_u), "U3": (gm_u, gc_u)}
        ctrl = FixedTimeRoundaboutController(specs, greens)
    else:
        ctrl = ActuatedRoundaboutController(specs, green_extension_s=2.0, max_gap_s=3.0)
    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, warmup_s=300, total_s=3900)
    r.update({"scale": task["scale"], "nw": nw, "se": se, "cr": cr, "controller": cname})
    return r


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Sweep peak scales around base (1100, 400, 220) -> up to heavy arterial loading
    scales = [0.75, 0.90, 1.05, 1.20, 1.35, 1.50]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tasks = []
        for sc in scales:
            nw = int(round(1100 * sc))
            se = int(round(400 * sc))
            cr = int(round(220 * sc))
            for seed in SWEEP_SEEDS:
                rp = Path(td) / f"rb6_sc{sc:.2f}_s{seed}.rou.xml"
                generate_rb6_route(rp, seed, nw, se, cr, duration_s=3900)
                for cname in ("fixed_time", "actuated"):
                    tasks.append({"scale": sc, "nw": nw, "se": se, "cr": cr, "seed": seed, "ctrl": cname, "rp": str(rp)})
        print(f"[v5 Demand Sweep] Running {len(tasks)} episodes on 10 workers...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=10) as ex:
            for fut in as_completed([ex.submit(_worker, t) for t in tasks]):
                rows.append(fut.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "demand_sweep_no_ai.csv", index=False)
    g = df.groupby(["scale", "nw", "se", "cr", "controller"]).agg(
        wait_s=("avg_waiting_time_s", "mean"), maxw=("max_waiting_time_s", "max"),
        tput_pct=("throughput_pct_of_demand", "mean"), pend_end=("pending_end", "mean"),
        ring_occ=("ring_occ_mean", "mean"), ring_max=("ring_occ_max", "max"),
        tel=("teleports", "sum"), col=("collisions", "sum"), viol=("safety_violations", "sum"),
        collapsed=("collapsed", "sum"),
    ).reset_index()
    g.to_csv(OUT_DIR / "demand_sweep_summary.csv", index=False)
    print("\n=== v5 6-ROUNDABOUT NO-AI DEMAND SWEEP ===")
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
