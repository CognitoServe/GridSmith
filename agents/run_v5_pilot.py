"""Part 1 (v5): D2 Real Signalised Roundabout Pilot — GATE P verification.

Runs D2 (Dakshin Marg x Sukhna Path, real OSM radius r=33.3 m, clockwise left-hand circulation)
with mixed traffic (55% car, 30% 2W, 5% auto, 5% bus, 5% truck) at LOW and PEAK demand
under Fixed-Time and Actuated control. Verifies GATE P:
  0 deadlocks, 0 teleports, 0 collisions, 0 safety violations, ring never stuck.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

PILOT_NET = ROOT / "network" / "roundabout_pilot" / "d2_pilot.net.xml"
PILOT_META = ROOT / "network" / "roundabout_pilot" / "d2_pilot_meta.json"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "pilot"

VTYPES = [
    ("car", 0.55, {"length": "4.5", "width": "1.8", "accel": "1.08", "decel": "4.5", "maxSpeed": "13.89", "minGap": "2.5", "tau": "1.1", "sigma": "0.45", "startupDelay": "0.50", "vClass": "passenger", "guiShape": "passenger", "color": "66,133,244"}),
    ("two_wheeler", 0.30, {"length": "2.1", "width": "0.8", "accel": "1.80", "decel": "4.5", "maxSpeed": "13.89", "minGap": "1.5", "tau": "1.1", "sigma": "0.50", "startupDelay": "0.40", "vClass": "motorcycle", "guiShape": "motorcycle", "color": "52,168,83"}),
    ("auto", 0.05, {"length": "2.8", "width": "1.3", "accel": "0.95", "decel": "4.0", "maxSpeed": "11.11", "minGap": "2.0", "tau": "1.2", "sigma": "0.50", "startupDelay": "0.55", "vClass": "passenger", "guiShape": "delivery", "color": "251,188,5"}),
    ("bus", 0.05, {"length": "10.5", "width": "2.5", "accel": "0.65", "decel": "3.5", "maxSpeed": "11.11", "minGap": "3.0", "tau": "1.3", "sigma": "0.40", "startupDelay": "0.80", "vClass": "bus", "guiShape": "bus", "color": "234,67,53"}),
    ("truck", 0.05, {"length": "8.5", "width": "2.4", "accel": "0.60", "decel": "3.5", "maxSpeed": "11.11", "minGap": "3.0", "tau": "1.3", "sigma": "0.40", "startupDelay": "0.80", "vClass": "truck", "guiShape": "truck", "color": "154,160,166"}),
]

CLOCKWISE = ("NW", "NE", "SE", "SW")


def _route_edges(orig_arm: str, turn: str) -> str:
    """Exact clockwise left-hand roundabout route from entry arm to exit arm."""
    oi = CLOCKWISE.index(orig_arm)
    steps = 1 if turn == "left" else (2 if turn == "straight" else 3)
    dest_arm = CLOCKWISE[(oi + steps) % 4]
    edges = [f"D2_{orig_arm}_to_D2", f"D2_in_{orig_arm}"]
    for s in range(steps):
        a0 = CLOCKWISE[(oi + s) % 4]
        a1 = CLOCKWISE[(oi + s + 1) % 4]
        edges.append(f"D2_ring_{a0}_{a1}")
    edges.append(f"D2_to_D2_{dest_arm}")
    return " ".join(edges)


def generate_d2_pilot_route(
    out_path: Path, seed: int, duration_s: int, nw_vph: float, se_vph: float, ne_vph: float, sw_vph: float
) -> None:
    rng = np.random.default_rng(seed)
    root = ET.Element("routes")
    for vid, _, attrs in VTYPES:
        d = {"id": vid, **attrs}
        ET.SubElement(root, "vType", d)
    vt_ids = [v[0] for v in VTYPES]
    vt_ps = [v[1] for v in VTYPES]
    vehs = []
    vid_ctr = 0
    for arm, rate in (("NW", nw_vph), ("SE", se_vph), ("NE", ne_vph), ("SW", sw_vph)):
        if rate <= 0:
            continue
        mean_headway = 3600.0 / float(rate)
        t = float(rng.exponential(mean_headway))
        while t < duration_s:
            turn = str(rng.choice(["straight", "left", "right"], p=[0.70, 0.15, 0.15]))
            vtype = str(rng.choice(vt_ids, p=vt_ps))
            vehs.append((t, vid_ctr, vtype, _route_edges(arm, turn)))
            vid_ctr += 1
            t += float(rng.exponential(mean_headway))
    vehs.sort(key=lambda x: x[0])
    for t, idx, vtype, edges in vehs:
        ve = ET.SubElement(root, "vehicle", {
            "id": f"p_{idx}", "type": vtype, "depart": f"{t:.2f}",
            "departLane": "best", "departSpeed": "max",
        })
        ET.SubElement(ve, "route", {"edges": edges})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = parse_roundabout_specs(PILOT_NET, PILOT_META)
    scenarios = [
        ("low", 250, 250, 100, 100, (16, 12)),
        ("peak", 850, 350, 220, 220, (36, 18)),
    ]
    rows = []
    for seed in (1100013, 1100027):
        for sc_name, nw, se, ne, sw, ft_g in scenarios:
            rp = OUT_DIR / f"pilot_{sc_name}_s{seed}.rou.xml"
            generate_d2_pilot_route(rp, seed, 3900, nw, se, ne, sw)
            for cname, ctrl in (
                ("fixed_time", FixedTimeRoundaboutController(specs, {"D2": ft_g})),
                ("actuated", ActuatedRoundaboutController(specs, green_extension_s=2.0, max_gap_s=3.0)),
            ):
                ti = OUT_DIR / f"ti_{sc_name}_{cname}_s{seed}.xml"
                r = run_roundabout_episode(PILOT_NET, rp, seed, ctrl, specs, warmup_s=300, total_s=3900, tripinfo_file=ti)
                r.update({"scenario": sc_name, "controller": cname})
                rows.append(r)
                print(f"  [{sc_name:4s} {cname:10s} s={seed}] wait={r['avg_waiting_time_s']:5.2f}s  maxW={r['max_waiting_time_s']:5.1f}s  tput={r['throughput_pct_of_demand']:6.2f}%  ring_occ={r['ring_occ_mean']:.3f} (max={r['ring_occ_max']:.3f}, stuck={r['ring_stuck_samples']})  tel={r['teleports']} col={r['collisions']} viol={r['safety_violations']} collapsed={r['collapsed']}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "pilot_d2_runs.csv", index=False)
    gate_p = bool(
        df["teleports"].sum() == 0
        and df["collisions"].sum() == 0
        and df["safety_violations"].sum() == 0
        and df["ring_stuck_samples"].sum() == 0
        and df["collapsed"].sum() == 0
    )
    print(f"\n=== GATE P RESULT: {'PASS' if gate_p else 'FAIL'} ===")
    print(df.groupby(["scenario", "controller"]).agg(
        wait_s=("avg_waiting_time_s", "mean"), maxw=("max_waiting_time_s", "max"),
        tput_pct=("throughput_pct_of_demand", "mean"), ring_occ=("ring_occ_mean", "mean"),
        ring_max=("ring_occ_max", "max"), tel=("teleports", "sum"), col=("collisions", "sum"),
        viol=("safety_violations", "sum"), collapsed=("collapsed", "sum"),
    ).round(3).to_string())


if __name__ == "__main__":
    main()
