"""Demand generator for the 6-roundabout Chandigarh-style network (v5, left-hand clockwise)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
META_PATH = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CLOCKWISE = ("NW", "NE", "SE", "SW")

VTYPES = [
    ("car", 0.55, {"length": "4.5", "width": "1.8", "accel": "1.08", "decel": "4.5", "maxSpeed": "13.89", "minGap": "2.5", "tau": "1.2", "sigma": "0.45", "startupDelay": "0.50", "vClass": "passenger", "guiShape": "passenger", "color": "66,133,244"}),
    ("two_wheeler", 0.30, {"length": "2.1", "width": "0.8", "accel": "1.80", "decel": "4.5", "maxSpeed": "13.89", "minGap": "1.5", "tau": "1.2", "sigma": "0.50", "startupDelay": "0.40", "vClass": "motorcycle", "guiShape": "motorcycle", "color": "52,168,83"}),
    ("auto", 0.05, {"length": "2.8", "width": "1.3", "accel": "0.95", "decel": "4.0", "maxSpeed": "11.11", "minGap": "2.0", "tau": "1.2", "sigma": "0.50", "startupDelay": "0.55", "vClass": "passenger", "guiShape": "delivery", "color": "251,188,5"}),
    ("bus", 0.05, {"length": "10.5", "width": "2.5", "accel": "0.65", "decel": "3.5", "maxSpeed": "11.11", "minGap": "3.0", "tau": "1.3", "sigma": "0.40", "startupDelay": "0.80", "vClass": "bus", "guiShape": "bus", "color": "234,67,53"}),
    ("truck", 0.05, {"length": "8.5", "width": "2.4", "accel": "0.60", "decel": "3.5", "maxSpeed": "11.11", "minGap": "3.0", "tau": "1.3", "sigma": "0.40", "startupDelay": "0.80", "vClass": "truck", "guiShape": "truck", "color": "154,160,166"}),
]

# Adjacency map: (rb, out_arm) -> (next_rb, in_arm) or None (outer stub exit)
ADJ_EXIT: dict[tuple[str, str], tuple[str, str]] = {
    ("D1", "SE"): ("D2", "NW"), ("D2", "NW"): ("D1", "SE"),
    ("D2", "SE"): ("D3", "NW"), ("D3", "NW"): ("D2", "SE"),
    ("U1", "SE"): ("U2", "NW"), ("U2", "NW"): ("U1", "SE"),
    ("U2", "SE"): ("U3", "NW"), ("U3", "NW"): ("U2", "SE"),
    ("D1", "NE"): ("U1", "SW"), ("U1", "SW"): ("D1", "NE"),
    ("D2", "NE"): ("U2", "SW"), ("U2", "SW"): ("D2", "NE"),
    ("D3", "NE"): ("U3", "SW"), ("U3", "SW"): ("D3", "NE"),
}

OUTER_STUB_EXIT: dict[tuple[str, str], str] = {
    ("D1", "NW"): "D1_to_D_NW", ("D3", "SE"): "D3_to_D_SE",
    ("U1", "NW"): "U1_to_U_NW", ("U3", "SE"): "U3_to_U_SE",
    ("D1", "SW"): "D1_to_S1_SW", ("D2", "SW"): "D2_to_S2_SW", ("D3", "SW"): "D3_to_S3_SW",
    ("U1", "NE"): "U1_to_S1_NE", ("U2", "NE"): "U2_to_S2_NE", ("U3", "NE"): "U3_to_S3_NE",
}

ENTRY_STUBS: list[tuple[str, str, str, str]] = [
    # (stub_edge, start_rb, in_arm, role)
    ("D_SE_to_D3", "D3", "SE", "art_nw"),
    ("U_SE_to_U3", "U3", "SE", "art_nw"),
    ("D_NW_to_D1", "D1", "NW", "art_se"),
    ("U_NW_to_U1", "U1", "NW", "art_se"),
    ("S1_SW_to_D1", "D1", "SW", "cross"),
    ("S2_SW_to_D2", "D2", "SW", "cross"),
    ("S3_SW_to_D3", "D3", "SW", "cross"),
    ("S1_NE_to_U1", "U1", "NE", "cross"),
    ("S2_NE_to_U2", "U2", "NE", "cross"),
    ("S3_NE_to_U3", "U3", "NE", "cross"),
]


def _trace_route(start_edge: str, start_rb: str, in_arm: str, rng: np.random.Generator, right_prob: float = 0.15) -> str:
    """Walk clockwise through 1-4 roundabouts using exact turn probabilities (70/15/15 default)."""
    rem = 1.0 - right_prob
    p_s = rem * (0.70 / 0.85)
    p_l = 1.0 - right_prob - p_s
    edges = [start_edge]
    rb, arm = start_rb, in_arm
    visited: set[str] = set()
    for hop in range(5):
        visited.add(rb)
        edges.append(f"{rb}_in_{arm}")
        # Choose turn (never turn right into already-visited roundabout!)
        turn = str(rng.choice(["straight", "left", "right"], p=[p_s, p_l, right_prob]))
        steps = 1 if turn == "left" else (2 if turn == "straight" else 3)
        oi = CLOCKWISE.index(arm)
        out_arm = CLOCKWISE[(oi + steps) % 4]
        for s in range(steps):
            a0 = CLOCKWISE[(oi + s) % 4]
            a1 = CLOCKWISE[(oi + s + 1) % 4]
            edges.append(f"{rb}_ring_{a0}_{a1}")
        nxt = ADJ_EXIT.get((rb, out_arm))
        if nxt is not None and nxt[0] not in visited and hop < 4:
            n_rb, n_arm = nxt
            edges.append(f"{rb}_to_{n_rb}")
            rb, arm = n_rb, n_arm
        elif (rb, out_arm) in OUTER_STUB_EXIT:
            edges.append(OUTER_STUB_EXIT[(rb, out_arm)])
            break
        else:
            # Find an outer exit cleanly from this roundabout if possible
            if nxt is not None:
                # Re-roll toward outer stub exit on the last hop
                for alt_steps in (1, 2, 3):
                    aa = CLOCKWISE[(oi + alt_steps) % 4]
                    if (rb, aa) in OUTER_STUB_EXIT:
                        edges = edges[:-steps]
                        for s in range(alt_steps):
                            edges.append(f"{rb}_ring_{CLOCKWISE[(oi + s) % 4]}_{CLOCKWISE[(oi + s + 1) % 4]}")
                        edges.append(OUTER_STUB_EXIT[(rb, aa)])
                        break
            break
    return " ".join(edges)


def generate_rb6_route(
    out_path: Path,
    seed: int,
    art_nw_vph: float,
    art_se_vph: float,
    cross_arm_vph: float,
    duration_s: int = 3900,
    right_prob: float = 0.15,
    surge_nw_window: tuple[float, float, float] | None = None,
    per_stub_mult: dict[str, float] | None = None,
) -> None:
    """Generate a reproducible mixed-traffic route file for the 6-roundabout network."""
    rng = np.random.default_rng(seed)
    root = ET.Element("routes")
    for vt_id, _, attrs in VTYPES:
        ET.SubElement(root, "vType", {"id": vt_id, **attrs})
    vt_ids = [v[0] for v in VTYPES]
    vt_ps = [v[1] for v in VTYPES]

    role_rate = {"art_nw": art_nw_vph, "art_se": art_se_vph, "cross": cross_arm_vph}
    vehs: list[tuple[float, int, str, str]] = []
    ctr = 0
    for stub_e, rb, arm, role in ENTRY_STUBS:
        rate = float(role_rate[role]) * float((per_stub_mult or {}).get(stub_e, 1.0))
        if rate <= 0:
            continue
        t = float(rng.exponential(3600.0 / rate))
        while t < duration_s:
            vt = str(rng.choice(vt_ids, p=vt_ps))
            rt = _trace_route(stub_e, rb, arm, rng, right_prob=right_prob)
            vehs.append((t, ctr, vt, rt))
            ctr += 1
            t += float(rng.exponential(3600.0 / rate))
        if role == "art_nw" and surge_nw_window is not None:
            t0, t1, extra_vph = surge_nw_window
            ts = t0 + float(rng.exponential(3600.0 / extra_vph))
            while ts < t1:
                vt = str(rng.choice(vt_ids, p=vt_ps))
                rt = _trace_route(stub_e, rb, arm, rng, right_prob=right_prob)
                vehs.append((ts, ctr, vt, rt))
                ctr += 1
                ts += float(rng.exponential(3600.0 / extra_vph))

    vehs.sort(key=lambda x: x[0])
    for t, idx, vt, rt in vehs:
        ve = ET.SubElement(root, "vehicle", {
            "id": f"r_{idx}", "type": vt, "depart": f"{t:.2f}",
            "departLane": "best", "departSpeed": "max",
        })
        ET.SubElement(ve, "route", {"edges": rt})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
