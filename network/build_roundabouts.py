"""Build real signalised left-hand roundabout SUMO networks from Chandigarh OSM geometry.

Supports:
  --mode pilot : Single D2 roundabout (Dakshin Marg x Sukhna Path, real OSM radius r=33.3 m)
  --mode full6 : All 6 real roundabouts (D1-D3 Dakshin Marg, U1-U3 Udyog Path) with real
                 connecting roads and ~200 m outer stubs.

Geometry design (exact Indian LEFT-HAND clockwise circulation):
  - Seen from above (+Y North, +X East), circulating direction is CLOCKWISE:
      NW -> NE -> SE -> SW -> NW
  - Each roundabout has:
      * 4 priority merge nodes on the real OSM circle (radius D1=43.5 m, D2-U3=33.3 m)
      * 4 smooth curved circulating ring edges (NO traffic light on ring — NEVER gets red!)
      * 4 traffic_light ENTRY stop-line nodes placed 14 m upstream of each ring merge
      * 4 exit arms departing cleanly from each ring node (no U-turns, no turn-back)
      * Explicit <roundabout nodes="..."/> so SUMO gives circulating vehicles priority
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
META_SRC = ROOT / "network" / "chandigarh_3x2" / "chandigarh_3x2_meta.json"
OSM_RAW = ROOT / "notes" / "osm_sector33_raw.json"

# Real OSM roundabout radii & circulating lane counts (measured from osm_sector33_raw.json)
# D1: r=43.5m (lanes=3), D2: r=33.3m (lanes=2), D3: r=33.3m (lanes missing -> GUESS 3 on Dakshin),
# U1: r=33.3m (lanes=3), U2: r=33.2m (lanes=3), U3: r=33.3m (lanes=3).
# Note: for smooth high-flow entry weaving, Dakshin approaches=3L, Udyog=2L, Cross=2L.
RB_SPECS: dict[str, dict[str, Any]] = {
    "D1": {"radius_m": 43.5, "ring_lanes": 3, "art_lanes": 3, "cross_lanes": 2, "osm_ring_lanes": "3"},
    "D2": {"radius_m": 33.3, "ring_lanes": 3, "art_lanes": 3, "cross_lanes": 2, "osm_ring_lanes": "2 (widened to 3L in sim to match 3L Dakshin approach — flagged in manual_edits.md)"},
    "D3": {"radius_m": 33.3, "ring_lanes": 3, "art_lanes": 3, "cross_lanes": 2, "osm_ring_lanes": "missing (GUESS=3 — flagged in manual_edits.md)"},
    "U1": {"radius_m": 33.3, "ring_lanes": 3, "art_lanes": 2, "cross_lanes": 2, "osm_ring_lanes": "3"},
    "U2": {"radius_m": 33.2, "ring_lanes": 3, "art_lanes": 2, "cross_lanes": 2, "osm_ring_lanes": "3"},
    "U3": {"radius_m": 33.3, "ring_lanes": 3, "art_lanes": 2, "cross_lanes": 2, "osm_ring_lanes": "3"},
}

ARM_ORDER = ("NW", "NE", "SE", "SW")  # CLOCKWISE order seen from above!


def _unit(vx: float, vy: float) -> tuple[float, float]:
    n = math.hypot(vx, vy)
    return (vx / n, vy / n) if n > 1e-9 else (1.0, 0.0)


def _arc_shape(cx: float, cy: float, r: float, a0: float, a1: float, n_pts: int = 8) -> str:
    """Clockwise arc from angle a0 to a1 (decreasing angle in standard math coords)."""
    # Force clockwise (d_ang negative in (-2pi, 0))
    da = (a1 - a0) % (2.0 * math.pi)
    if da > 0:
        da -= 2.0 * math.pi
    pts = []
    for i in range(n_pts + 1):
        a = a0 + da * (i / n_pts)
        pts.append(f"{cx + r * math.cos(a):.2f},{cy + r * math.sin(a):.2f}")
    return " ".join(pts)


def _add_roundabout_xml(
    nod_root: ET.Element,
    edg_root: ET.Element,
    con_root: ET.Element,
    j_id: str,
    cx: float,
    cy: float,
    r: float,
    arm_dirs: dict[str, tuple[float, float]],  # unit vector pointing OUTWARD from center along each arm
    ring_lanes: int,
    art_lanes: int,
    cross_lanes: int,
    ring_speed: float = 7.50,    # 27 km/h IRC-65 urban roundabout design speed (avoids 1s-step ring overlap)
    art_speed: float = 13.89,    # ~50 km/h arterial approach
    cross_speed: float = 11.11,  # ~40 km/h cross approach
    entry_stop_dist: float = 16.0,
) -> dict[str, Any]:
    """Create 4 ring priority nodes, 4 clockwise ring edges, and 4 entry TLS stop-line nodes."""
    # Exact angles of each arm on the circle (outward unit vectors)
    ang: dict[str, float] = {a: math.atan2(arm_dirs[a][1], arm_dirs[a][0]) for a in ARM_ORDER}
    r_nodes: dict[str, str] = {}
    in_tls_nodes: dict[str, str] = {}
    in_edges: dict[str, str] = {}
    out_edges: dict[str, str] = {}
    ring_edges: list[str] = []

    sep_m = 6.0  # slight lateral offset for left-hand split entry/exit tangents
    for a in ARM_ORDER:
        ux, uy = arm_dirs[a]
        # Left-hand rule: looking OUTWARD along (ux, uy), left is (-uy, ux)
        # An EXIT carriageway leaving along (ux, uy) runs on the LEFT side of the median;
        # An ENTRY carriageway coming IN along (-ux, -uy) runs on the LEFT side of (-ux, -uy),
        # which is (uy, -ux) relative to outward!
        rn_id = f"{j_id}_r_{a}"
        r_nodes[a] = rn_id
        rx, ry = cx + r * ux, cy + r * uy
        ET.SubElement(nod_root, "node", {"id": rn_id, "x": f"{rx:.2f}", "y": f"{ry:.2f}", "type": "priority"})

        # Entry stop-line TLS node placed 16 m upstream of ring along entry carriageway
        tn_id = f"{j_id}_tls_{a}"
        in_tls_nodes[a] = tn_id
        tx = cx + (r + entry_stop_dist) * ux + sep_m * uy
        ty = cy + (r + entry_stop_dist) * uy - sep_m * ux
        ET.SubElement(nod_root, "node", {
            "id": tn_id, "x": f"{tx:.2f}", "y": f"{ty:.2f}",
            "type": "traffic_light", "tl": tn_id,
        })

        nl = art_lanes if a in ("NW", "SE") else cross_lanes
        spd = art_speed if a in ("NW", "SE") else cross_speed
        e_in = f"{j_id}_in_{a}"
        in_edges[a] = e_in
        ET.SubElement(edg_root, "edge", {
            "id": e_in, "from": tn_id, "to": rn_id,
            "numLanes": str(nl), "speed": f"{spd:.2f}", "priority": "1",
        })
        # Outgoing exit stub anchor node (16 m beyond ring on exit side)
        # (Wait: for inter-roundabout links we connect rn_id directly to neighbor's approach node!)
        out_edges[a] = f"{j_id}_exit_{a}"

    # 4 clockwise circulating ring edges: NW -> NE -> SE -> SW -> NW
    for i in range(4):
        a0 = ARM_ORDER[i]
        a1 = ARM_ORDER[(i + 1) % 4]
        re_id = f"{j_id}_ring_{a0}_{a1}"
        ring_edges.append(re_id)
        ET.SubElement(edg_root, "edge", {
            "id": re_id, "from": r_nodes[a0], "to": r_nodes[a1],
            "numLanes": str(ring_lanes), "speed": f"{ring_speed:.2f}", "priority": "10",
            "shape": _arc_shape(cx, cy, r, ang[a0], ang[a1], n_pts=8),
        })

    # Explicit <roundabout> element gives circulating edges priority over entering edges
    ET.SubElement(edg_root, "roundabout", {
        "nodes": " ".join(r_nodes[a] for a in ARM_ORDER),
        "edges": " ".join(ring_edges),
    })

    # Explicit clean lane connections from ring->ring and entry->ring
    for i in range(4):
        a_prev = ARM_ORDER[(i - 1) % 4]
        a_curr = ARM_ORDER[i]
        a_next = ARM_ORDER[(i + 1) % 4]
        re_in = f"{j_id}_ring_{a_prev}_{a_curr}"
        re_out = f"{j_id}_ring_{a_curr}_{a_next}"
        for li in range(ring_lanes):
            ET.SubElement(con_root, "connection", {
                "from": re_in, "to": re_out, "fromLane": str(li), "toLane": str(li),
            })
        nl_in = art_lanes if a_curr in ("NW", "SE") else cross_lanes
        for li in range(nl_in):
            to_l = min(ring_lanes - 1, li)
            ET.SubElement(con_root, "connection", {
                "from": in_edges[a_curr], "to": re_out, "fromLane": str(li), "toLane": str(to_l),
            })

    return {
        "j_id": j_id,
        "center": [round(cx, 2), round(cy, 2)],
        "radius_m": round(r, 2),
        "ring_lanes": ring_lanes,
        "art_lanes": art_lanes,
        "cross_lanes": cross_lanes,
        "r_nodes": r_nodes,
        "tls_nodes": in_tls_nodes,
        "in_edges": in_edges,
        "ring_edges": ring_edges,
        "arm_dirs": {a: [round(arm_dirs[a][0], 5), round(arm_dirs[a][1], 5)] for a in ARM_ORDER},
    }


def _connect_arm_stub(
    nod_root: ET.Element,
    edg_root: ET.Element,
    con_root: ET.Element,
    rb: dict[str, Any],
    arm: str,
    stub_len: float,
    stub_name: str,
    n_lanes: int,
    speed: float,
) -> dict[str, str]:
    """Attach an outer ~200 m entry/exit stub to one roundabout arm."""
    cx, cy = rb["center"]
    r = rb["radius_m"]
    ux, uy = rb["arm_dirs"][arm]
    sep_m = 6.0
    # Outer boundary nodes for entry (arriving) and exit (departing)
    n_arr = f"{stub_name}_arr"
    n_dep = f"{stub_name}_dep"
    ax = cx + (r + 16.0 + stub_len) * ux + sep_m * uy
    ay = cy + (r + 16.0 + stub_len) * uy - sep_m * ux
    dx = cx + (r + 16.0 + stub_len) * ux - sep_m * uy
    dy = cy + (r + 16.0 + stub_len) * uy + sep_m * ux
    ET.SubElement(nod_root, "node", {"id": n_arr, "x": f"{ax:.2f}", "y": f"{ay:.2f}", "type": "dead_end"})
    ET.SubElement(nod_root, "node", {"id": n_dep, "x": f"{dx:.2f}", "y": f"{dy:.2f}", "type": "dead_end"})

    e_app = f"{stub_name}_to_{rb['j_id']}"
    e_ext = f"{rb['j_id']}_to_{stub_name}"
    ET.SubElement(edg_root, "edge", {
        "id": e_app, "from": n_arr, "to": rb["tls_nodes"][arm],
        "numLanes": str(n_lanes), "speed": f"{speed:.2f}", "priority": "2",
    })
    ET.SubElement(edg_root, "edge", {
        "id": e_ext, "from": rb["r_nodes"][arm], "to": n_dep,
        "numLanes": str(n_lanes), "speed": f"{speed:.2f}", "priority": "2",
    })
    # Connect approach -> entry edge through the TLS stop-line node
    for li in range(n_lanes):
        ET.SubElement(con_root, "connection", {
            "from": e_app, "to": rb["in_edges"][arm], "fromLane": str(li), "toLane": str(li),
        })
    # Connect incoming ring edge -> exit edge cleanly
    i = ARM_ORDER.index(arm)
    re_in = f"{rb['j_id']}_ring_{ARM_ORDER[(i - 1) % 4]}_{arm}"
    ring_l = rb["ring_lanes"]
    for li in range(n_lanes):
        fl = min(ring_l - 1, li)
        ET.SubElement(con_root, "connection", {
            "from": re_in, "to": e_ext, "fromLane": str(fl), "toLane": str(li),
        })
    return {"entry_edge": e_app, "exit_edge": e_ext, "arm": arm, "j_id": rb["j_id"]}


def _connect_pair(
    edg_root: ET.Element,
    con_root: ET.Element,
    rb_a: dict[str, Any],
    arm_a: str,
    rb_b: dict[str, Any],
    arm_b: str,
    n_lanes: int,
    speed: float,
) -> None:
    """Connect two adjacent roundabouts bidirectionally along real connecting road geometry."""
    for src, sa, dst, da in ((rb_a, arm_a, rb_b, arm_b), (rb_b, arm_b, rb_a, arm_a)):
        eid = f"{src['j_id']}_to_{dst['j_id']}"
        ET.SubElement(edg_root, "edge", {
            "id": eid, "from": src["r_nodes"][sa], "to": dst["tls_nodes"][da],
            "numLanes": str(n_lanes), "speed": f"{speed:.2f}", "priority": "3",
        })
        # Incoming ring at src -> link edge
        i_s = ARM_ORDER.index(sa)
        re_in = f"{src['j_id']}_ring_{ARM_ORDER[(i_s - 1) % 4]}_{sa}"
        for li in range(n_lanes):
            fl = min(src["ring_lanes"] - 1, li)
            ET.SubElement(con_root, "connection", {
                "from": re_in, "to": eid, "fromLane": str(fl), "toLane": str(li),
            })
        # Link edge -> entry edge at dst through dst's TLS stop-line node
        for li in range(n_lanes):
            ET.SubElement(con_root, "connection", {
                "from": eid, "to": dst["in_edges"][da], "fromLane": str(li), "toLane": str(li),
            })


def build_network(mode: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_src = json.loads(META_SRC.read_text(encoding="utf-8"))
    jxy = meta_src["junctions_xy_m"]

    nod_root = ET.Element("nodes")
    edg_root = ET.Element("edges")
    con_root = ET.Element("connections")

    # Compute exact average axis directions from real OSM junction coordinates
    d_nw_u = _unit(jxy["D1"][0] - jxy["D2"][0], jxy["D1"][1] - jxy["D2"][1])
    d_se_u = (-d_nw_u[0], -d_nw_u[1])
    d_ne_u = _unit(jxy["U2"][0] - jxy["D2"][0], jxy["U2"][1] - jxy["D2"][1])
    d_sw_u = (-d_ne_u[0], -d_ne_u[1])
    arm_dirs = {"NW": d_nw_u, "NE": d_ne_u, "SE": d_se_u, "SW": d_sw_u}

    rbs: dict[str, dict[str, Any]] = {}
    stubs: list[dict[str, str]] = []
    if mode == "pilot":
        sp = RB_SPECS["D2"]
        rb = _add_roundabout_xml(
            nod_root, edg_root, con_root, "D2", 0.0, 0.0,
            sp["radius_m"], arm_dirs, sp["ring_lanes"], sp["art_lanes"], sp["cross_lanes"],
        )
        rbs["D2"] = rb
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rb, "NW", 200.0, "D2_NW", 3, 13.89))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rb, "SE", 200.0, "D2_SE", 3, 13.89))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rb, "NE", 200.0, "D2_NE", 2, 11.11))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rb, "SW", 200.0, "D2_SW", 2, 11.11))
        prefix = "d2_pilot"
    else:
        for jid, sp in RB_SPECS.items():
            x, y = jxy[jid]
            rbs[jid] = _add_roundabout_xml(
                nod_root, edg_root, con_root, jid, x, y,
                sp["radius_m"], arm_dirs, sp["ring_lanes"], sp["art_lanes"], sp["cross_lanes"],
            )
        # Inter-roundabout real connecting roads
        _connect_pair(edg_root, con_root, rbs["D1"], "SE", rbs["D2"], "NW", 3, 13.89)
        _connect_pair(edg_root, con_root, rbs["D2"], "SE", rbs["D3"], "NW", 3, 13.89)
        _connect_pair(edg_root, con_root, rbs["U1"], "SE", rbs["U2"], "NW", 2, 13.89)
        _connect_pair(edg_root, con_root, rbs["U2"], "SE", rbs["U3"], "NW", 2, 13.89)
        _connect_pair(edg_root, con_root, rbs["D1"], "NE", rbs["U1"], "SW", 2, 11.11)
        _connect_pair(edg_root, con_root, rbs["D2"], "NE", rbs["U2"], "SW", 2, 11.11)
        _connect_pair(edg_root, con_root, rbs["D3"], "NE", rbs["U3"], "SW", 2, 11.11)
        # 10 outer ~200 m stubs
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["D1"], "NW", 200.0, "D_NW", 3, 13.89))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["D3"], "SE", 200.0, "D_SE", 3, 13.89))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["U1"], "NW", 200.0, "U_NW", 2, 13.89))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["U3"], "SE", 200.0, "U_SE", 2, 13.89))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["D1"], "SW", 200.0, "S1_SW", 2, 11.11))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["D2"], "SW", 200.0, "S2_SW", 2, 11.11))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["D3"], "SW", 200.0, "S3_SW", 2, 11.11))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["U1"], "NE", 200.0, "S1_NE", 2, 11.11))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["U2"], "NE", 200.0, "S2_NE", 2, 11.11))
        stubs.append(_connect_arm_stub(nod_root, edg_root, con_root, rbs["U3"], "NE", 200.0, "S3_NE", 2, 11.11))
        prefix = "chandigarh_rb6"

    nod_p = out_dir / f"{prefix}.nod.xml"
    edg_p = out_dir / f"{prefix}.edg.xml"
    con_p = out_dir / f"{prefix}.con.xml"
    net_p = out_dir / f"{prefix}.net.xml"
    meta_p = out_dir / f"{prefix}_meta.json"

    ET.ElementTree(nod_root).write(nod_p, encoding="utf-8", xml_declaration=True)
    ET.ElementTree(edg_root).write(edg_p, encoding="utf-8", xml_declaration=True)
    ET.ElementTree(con_root).write(con_p, encoding="utf-8", xml_declaration=True)

    cmd = [
        "netconvert",
        "--node-files", str(nod_p),
        "--edge-files", str(edg_p),
        "--connection-files", str(con_p),
        "--output-file", str(net_p),
        "--lefthand", "true",
        "--no-turnarounds", "true",
        "--junctions.corner-detail", "5",
        "--roundabouts.guess", "false",
        "--default.lanewidth", "3.5",
        "--tls.default-type", "static",
        "--no-warnings", "false",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"netconvert failed with code {res.returncode}")
    if res.stderr.strip():
        print(f"[netconvert notices ({mode})]\n{res.stderr.strip()[:1200]}")

    meta_out = {
        "claim_label": "Chandigarh-style simulation using real road geometry; traffic and the current-style signal plan NOT validated against real data.",
        "mode": mode,
        "net_file": str(net_p.relative_to(ROOT)).replace("\\", "/"),
        "roundabouts": rbs,
        "stubs": stubs,
        "osm_specs": RB_SPECS if mode == "full6" else {"D2": RB_SPECS["D2"]},
    }
    meta_p.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"Built {net_p} ({len(rbs)} roundabouts, {len(stubs)} outer stubs)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full6", "both"], default="pilot")
    args = parser.parse_args()
    if args.mode in ("pilot", "both"):
        build_network("pilot", ROOT / "network" / "roundabout_pilot")
    if args.mode in ("full6", "both"):
        build_network("full6", ROOT / "network" / "chandigarh_rb6")


if __name__ == "__main__":
    main()
