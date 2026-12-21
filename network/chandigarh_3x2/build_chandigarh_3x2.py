"""Build the left-hand 3x2 Chandigarh-style SUMO network from exact saved OSM coordinates.

Every roundabout and junction is modeled as a signalised 4-arm junction with realistic stop lines
and ~200 m outer approach stubs along the actual OSM road bearings.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
RAW_OSM = ROOT / "notes" / "osm_sector33_raw.json"

# Exact snapped OSM roundabout centroids (computed directly from notes/osm_sector33_raw.json)
# D1: Dakshin Marg x Sarovar Path   (RB#11, "Junciton 35" typo in OSM)
# D2: Dakshin Marg x Sukhna Path    (RB#10)
# D3: Dakshin Marg x Chandi Path    (RB#07)
# U1: Udyog Path   x Sarovar Path   (RB#16, "Junciton 28" typo in OSM)
# U2: Udyog Path   x Sukhna Path    (RB#18)
# U3: Udyog Path   x Chandi Path    (RB#17)
JUNCTION_COORDS_LL: dict[str, tuple[float, float]] = {
    "D1": (30.720546, 76.773423),
    "D2": (30.714753, 76.778468),
    "D3": (30.709098, 76.783740),
    "U1": (30.727659, 76.784812),
    "U2": (30.721973, 76.790084),
    "U3": (30.716400, 76.795460),
}

OUTER_STUB_M = 200.0
LANE_WIDTH_M = 3.5

# Lanes per direction (OSM says 3 on Dakshin Marg, 2 on Udyog Path, 2 on all cross paths!)
# See notes/manual_edits.md for every GUESS / OSM discrepancy.
LANES_DAKSHIN = 3   # OSM: 3 lanes/dir on tagged ways (untagged halves guessed = 3)
LANES_UDYOG = 2     # OSM: EVERY tagged way (12/12) says 2 lanes/dir (rings say 3 -> GUESS noted)
LANES_CROSS = 2     # OSM: 2 lanes/dir on all tagged ways (untagged halves guessed = 2)

SPEED_ARTERIAL_MPS = 13.89  # ~50 km/h (GUESS: OSM missing maxspeed on almost all ways)
SPEED_CROSS_MPS = 11.11     # ~40 km/h (GUESS: OSM missing maxspeed on almost all ways)

# 10 outer boundary arm definitions: (node_id, junction_id, unit_dir_from_junction_pair, lanes, speed_mps, road_name)
# Unit directions are derived directly from the real OSM corridor vectors between snapped junctions.
def project_ll(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Local equirectangular projection in meters (+X east, +Y north)."""
    cos0 = math.cos(math.radians(lat0))
    x = (lon - lon0) * 111320.0 * cos0
    y = (lat - lat0) * 110574.0
    return x, y


def unit_vec(p_from: tuple[float, float], p_to: tuple[float, float]) -> tuple[float, float]:
    dx, dy = p_to[0] - p_from[0], p_to[1] - p_from[1]
    d = math.hypot(dx, dy)
    return dx / d, dy / d


def build_network() -> dict:
    lats = [v[0] for v in JUNCTION_COORDS_LL.values()]
    lons = [v[1] for v in JUNCTION_COORDS_LL.values()]
    lat0 = sum(lats) / len(lats)
    lon0 = sum(lons) / len(lons)

    # Shift coordinates so min x, min y are cleanly positive (~300 m padding)
    raw_xy = {k: project_ll(la, lo, lat0, lon0) for k, (la, lo) in JUNCTION_COORDS_LL.items()}
    min_x = min(p[0] for p in raw_xy.values())
    min_y = min(p[1] for p in raw_xy.values())
    j_xy = {k: (round(p[0] - min_x + 300.0, 2), round(p[1] - min_y + 300.0, 2)) for k, p in raw_xy.items()}

    # Compute exact unit vectors along the real OSM grid axes
    ext_nodes: dict[str, tuple[float, float]] = {}
    def add_stub(stub_id: str, j_id: str, ux: float, uy: float) -> None:
        jx, jy = j_xy[j_id]
        ext_nodes[stub_id] = (round(jx + ux * OUTER_STUB_M, 2), round(jy + uy * OUTER_STUB_M, 2))

    # NW/SE arterial stubs
    u_d_nw = unit_vec(j_xy["D2"], j_xy["D1"])
    u_d_se = unit_vec(j_xy["D2"], j_xy["D3"])
    u_u_nw = unit_vec(j_xy["U2"], j_xy["U1"])
    u_u_se = unit_vec(j_xy["U2"], j_xy["U3"])
    add_stub("D_NW", "D1", *u_d_nw)
    add_stub("D_SE", "D3", *u_d_se)
    add_stub("U_NW", "U1", *u_u_nw)
    add_stub("U_SE", "U3", *u_u_se)

    # SW/NE cross-path stubs
    u_s1_sw = unit_vec(j_xy["U1"], j_xy["D1"])
    u_s1_ne = unit_vec(j_xy["D1"], j_xy["U1"])
    u_s2_sw = unit_vec(j_xy["U2"], j_xy["D2"])
    u_s2_ne = unit_vec(j_xy["D2"], j_xy["U2"])
    u_s3_sw = unit_vec(j_xy["U3"], j_xy["D3"])
    u_s3_ne = unit_vec(j_xy["D3"], j_xy["U3"])
    add_stub("S1_SW", "D1", *u_s1_sw)
    add_stub("S1_NE", "U1", *u_s1_ne)
    add_stub("S2_SW", "D2", *u_s2_sw)
    add_stub("S2_NE", "U2", *u_s2_ne)
    add_stub("S3_SW", "D3", *u_s3_sw)
    add_stub("S3_NE", "U3", *u_s3_ne)

    # Write .nod.xml
    nod_root = ET.Element("nodes")
    for j_id, (x, y) in j_xy.items():
        ET.SubElement(nod_root, "node", id=j_id, x=f"{x:.2f}", y=f"{y:.2f}", type="traffic_light", tl=j_id)
    for n_id, (x, y) in ext_nodes.items():
        ET.SubElement(nod_root, "node", id=n_id, x=f"{x:.2f}", y=f"{y:.2f}", type="priority")
    nod_path = OUT_DIR / "chandigarh_3x2.nod.xml"
    ET.indent(nod_root, space="    ")
    ET.ElementTree(nod_root).write(nod_path, encoding="utf-8", xml_declaration=True)

    # Write .edg.xml (bidirectional pairs of one-way directed edges)
    # 7 internal links + 10 outer stubs = 17 undirected segments = 34 directed edges
    segments = [
        # Dakshin Marg (NW <-> SE, 3 lanes/dir)
        ("D_NW", "D1", LANES_DAKSHIN, SPEED_ARTERIAL_MPS, "Dakshin_Marg"),
        ("D1",   "D2", LANES_DAKSHIN, SPEED_ARTERIAL_MPS, "Dakshin_Marg"),
        ("D2",   "D3", LANES_DAKSHIN, SPEED_ARTERIAL_MPS, "Dakshin_Marg"),
        ("D3", "D_SE", LANES_DAKSHIN, SPEED_ARTERIAL_MPS, "Dakshin_Marg"),
        # Udyog Path (NW <-> SE, 2 lanes/dir per OSM)
        ("U_NW", "U1", LANES_UDYOG, SPEED_ARTERIAL_MPS, "Udyog_Path"),
        ("U1",   "U2", LANES_UDYOG, SPEED_ARTERIAL_MPS, "Udyog_Path"),
        ("U2",   "U3", LANES_UDYOG, SPEED_ARTERIAL_MPS, "Udyog_Path"),
        ("U3", "U_SE", LANES_UDYOG, SPEED_ARTERIAL_MPS, "Udyog_Path"),
        # Sarovar Path (SW <-> NE, 2 lanes/dir)
        ("S1_SW", "D1", LANES_CROSS, SPEED_CROSS_MPS, "Sarovar_Path"),
        ("D1",    "U1", LANES_CROSS, SPEED_CROSS_MPS, "Sarovar_Path"),
        ("U1", "S1_NE", LANES_CROSS, SPEED_CROSS_MPS, "Sarovar_Path"),
        # Sukhna Path (SW <-> NE, 2 lanes/dir)
        ("S2_SW", "D2", LANES_CROSS, SPEED_CROSS_MPS, "Sukhna_Path"),
        ("D2",    "U2", LANES_CROSS, SPEED_CROSS_MPS, "Sukhna_Path"),
        ("U2", "S2_NE", LANES_CROSS, SPEED_CROSS_MPS, "Sukhna_Path"),
        # Chandi Path (SW <-> NE, 2 lanes/dir)
        ("S3_SW", "D3", LANES_CROSS, SPEED_CROSS_MPS, "Chandi_Path"),
        ("D3",    "U3", LANES_CROSS, SPEED_CROSS_MPS, "Chandi_Path"),
        ("U3", "S3_NE", LANES_CROSS, SPEED_CROSS_MPS, "Chandi_Path"),
    ]
    edg_root = ET.Element("edges")
    for a, b, lanes, spd, rname in segments:
        ET.SubElement(
            edg_root, "edge", id=f"{a}_to_{b}", **{"from": a, "to": b},
            numLanes=str(lanes), speed=f"{spd:.2f}", width=f"{LANE_WIDTH_M:.1f}",
            priority="3" if rname in ("Dakshin_Marg", "Udyog_Path") else "2",
            name=rname,
        )
        ET.SubElement(
            edg_root, "edge", id=f"{b}_to_{a}", **{"from": b, "to": a},
            numLanes=str(lanes), speed=f"{spd:.2f}", width=f"{LANE_WIDTH_M:.1f}",
            priority="3" if rname in ("Dakshin_Marg", "Udyog_Path") else "2",
            name=rname,
        )
    edg_path = OUT_DIR / "chandigarh_3x2.edg.xml"
    ET.indent(edg_root, space="    ")
    ET.ElementTree(edg_root).write(edg_path, encoding="utf-8", xml_declaration=True)

    # First netconvert pass (left-hand traffic, realistic stop lines, no turnarounds)
    net_path = OUT_DIR / "chandigarh_3x2.net.xml"
    cmd = [
        "netconvert",
        f"--node-files={nod_path}",
        f"--edge-files={edg_path}",
        f"--output-file={net_path}",
        "--lefthand=true",
        "--default.lanewidth=3.5",
        "--no-turnarounds=true",
        "--junctions.corner-detail=5",
        "--tls.yellow.time=4",
        "--tls.allred.time=2",
        "--tls.green.time=25",
    ]
    subprocess.run(cmd, check=True)

    # Inspect exact generated connections & build clean safe 4-phase left-hand traffic-light program
    # (P1: arterial SL, P2: arterial R, P3: cross SL, P4: cross R; 4s Y + 2s AR between each!)
    net_root = ET.parse(net_path).getroot()
    tll_root = ET.Element("tlLogics")
    tl_summary = {}

    for j_id in ("D1", "D2", "D3", "U1", "U2", "U3"):
        conns = net_root.findall(f'./connection[@tl="{j_id}"]')
        conns.sort(key=lambda c: int(c.attrib["linkIndex"]))
        n_links = len(conns)
        # Classify each link as arterial/cross and straight+left / right (left-hand traffic!)
        p1 = ["r"] * n_links  # Arterial straight + left (Dakshin/Udyog)
        p2 = ["r"] * n_links  # Arterial right turns
        p3 = ["r"] * n_links  # Cross straight + left (Sarovar/Sukhna/Chandi)
        p4 = ["r"] * n_links  # Cross right turns
        y1, y2, y3, y4 = ["r"]*n_links, ["r"]*n_links, ["r"]*n_links, ["r"]*n_links
        ar = "r" * n_links

        edge_names = {e.attrib["id"]: e.attrib.get("name", "") for e in edg_root.findall("edge")}
        link_groups = defaultdict(list)
        for c in conns:
            idx = int(c.attrib["linkIndex"])
            from_e = c.attrib["from"]
            d = c.attrib["dir"]  # s, l, r (L/R lowercase)
            is_art = edge_names.get(from_e, "") in ("Dakshin_Marg", "Udyog_Path")
            is_right = d in ("r", "R")
            if is_art and not is_right:
                p1[idx] = "G"; y1[idx] = "y"; link_groups["ART_SL"].append(idx)
            elif is_art and is_right:
                p2[idx] = "G"; y2[idx] = "y"; link_groups["ART_R"].append(idx)
            elif (not is_art) and not is_right:
                p3[idx] = "G"; y3[idx] = "y"; link_groups["CROSS_SL"].append(idx)
            else:
                p4[idx] = "G"; y4[idx] = "y"; link_groups["CROSS_R"].append(idx)

        tl = ET.SubElement(tll_root, "tlLogic", id=j_id, type="static", programID="safe_4p", offset="0")
        phases = [
            ("25", "".join(p1)), ("4", "".join(y1)), ("2", ar),
            ("10", "".join(p2)), ("4", "".join(y2)), ("2", ar),
            ("18", "".join(p3)), ("4", "".join(y3)), ("2", ar),
            ("10", "".join(p4)), ("4", "".join(y4)), ("2", ar),
        ]
        for dur, st in phases:
            ET.SubElement(tl, "phase", duration=dur, state=st)

        # Verify zero pairwise conflict (foe) inside any single phase!
        j_el = net_root.find(f'./junction[@id="{j_id}"]')
        reqs = {int(r.attrib["index"]): r.attrib["foes"] for r in j_el.findall("request")}
        for pname, pstate in (("P1", p1), ("P2", p2), ("P3", p3), ("P4", p4)):
            g_idxs = [i for i, ch in enumerate(pstate) if ch in ("G", "g")]
            for i in g_idxs:
                foes_bits = reqs[i]
                for j in g_idxs:
                    if i == j:
                        continue
                    # SUMO foes bitstring is indexed from the right (LSB = link 0)
                    if foes_bits[len(foes_bits) - 1 - j] == "1":
                        raise AssertionError(f"CONFLICT at {j_id} {pname}: link {i} vs {j}!")

        tl_summary[j_id] = {
            "n_links": n_links,
            "groups": {k: sorted(v) for k, v in sorted(link_groups.items())},
            "phases": {"P1_ART_SL": "".join(p1), "P2_ART_R": "".join(p2), "P3_CROSS_SL": "".join(p3), "P4_CROSS_R": "".join(p4)},
        }

    tll_path = OUT_DIR / "chandigarh_3x2.tll.xml"
    ET.indent(tll_root, space="    ")
    ET.ElementTree(tll_root).write(tll_path, encoding="utf-8", xml_declaration=True)

    # Second netconvert pass embedding the verified safe_4p signal program
    cmd2 = cmd + [f"--tllogic-files={tll_path}"]
    subprocess.run(cmd2, check=True)

    # Measure exact edge lengths from generated .net.xml
    net_final = ET.parse(net_path).getroot()
    edge_lens = {}
    for e in net_final.findall("edge"):
        eid = e.attrib["id"]
        if eid.startswith(":"):
            continue
        lanes = e.findall("lane")
        if lanes:
            edge_lens[eid] = round(float(lanes[0].attrib["length"]), 1)

    meta = {
        "origin_latlon": {"lat": lat0, "lon": lon0},
        "junctions_ll": JUNCTION_COORDS_LL,
        "junctions_xy_m": j_xy,
        "outer_stub_m": OUTER_STUB_M,
        "lanes": {"Dakshin_Marg": LANES_DAKSHIN, "Udyog_Path": LANES_UDYOG, "Cross_Paths": LANES_CROSS},
        "speeds_mps": {"arterial": SPEED_ARTERIAL_MPS, "cross": SPEED_CROSS_MPS},
        "edge_lengths_m": edge_lens,
        "tl_summary": tl_summary,
    }
    meta_path = OUT_DIR / "chandigarh_3x2_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Built {net_path} cleanly with 0 signal conflicts across all 6 junctions!")
    print("Internal drivable link lengths (stop-line to stop-line):")
    for k in sorted(edge_lens):
        if not any(s in k for s in ("_NW", "_SE", "_SW", "_NE")):
            print(f"  {k:12s}: {edge_lens[k]:6.1f} m")
    print("Outer stub approach lengths:")
    for k in sorted(edge_lens):
        if any(s in k for s in ("_NW", "_SE", "_SW", "_NE")):
            print(f"  {k:14s}: {edge_lens[k]:5.1f} m")
    return meta


if __name__ == "__main__":
    build_network()
