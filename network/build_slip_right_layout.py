"""Build the Item 2d Chandigarh channelized road layout (free left slip lanes + 50% longer right-turn bays)."""

import copy
import os
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_demand import build_turn_map
from envs.safe_env import check_dual_ring_trace_safety, load_config, load_dual_ring_spec, load_network_foes

# Canonical left-hand corner triples (origin_arm -> junction -> dest_arm) served by corner slip lanes.
# Orientation: W=west, E=east, N=north, S=south relative to junction J_k.
SLIP_CORNER_SPECS = [
    ("W", "N", "WN"),  # Eastbound left turn (W -> N)
    ("N", "E", "NE"),  # Southbound left turn (N -> E)
    ("E", "S", "ES"),  # Westbound left turn (E -> S)
    ("S", "W", "SW"),  # Northbound left turn (S -> W)
]


def _toml_dump_scalar(val) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return f'"{val}"'
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_dump_scalar(x) for x in val) + "]"
    if isinstance(val, dict):
        items = ", ".join(f"{k} = {_toml_dump_scalar(v)}" for k, v in val.items())
        return "{ " + items + " }"
    raise TypeError(f"Unsupported TOML scalar type: {type(val)}")


def _write_toml_dict(cfg: dict, out_path: Path) -> None:
    """Serialize nested configuration dictionary cleanly to TOML."""
    lines: list[str] = []

    def _emit_table(prefix: list[str], tbl: dict) -> None:
        scalars = [(k, v) for k, v in tbl.items() if not (isinstance(v, dict) and not _is_inline_dict(v)) and not _is_array_of_dicts(v)]
        nested = [(k, v) for k, v in tbl.items() if isinstance(v, dict) and not _is_inline_dict(v)]
        arr_dicts = [(k, v) for k, v in tbl.items() if _is_array_of_dicts(v)]
        if prefix:
            lines.append("")
            lines.append("[" + ".".join(prefix) + "]")
        for k, v in scalars:
            lines.append(f"{k} = {_toml_dump_scalar(v)}")
        for k, v in arr_dicts:
            lines.append(f"{k} = [")
            for item in v:
                lines.append("  " + _toml_dump_scalar(item) + ",")
            lines.append("]")
        for k, v in nested:
            _emit_table(prefix + [k], v)

    def _is_inline_dict(v: object) -> bool:
        return isinstance(v, dict) and (len(v) <= 4 and all(not isinstance(sv, (dict, list)) for sv in v.values())) and "straight" in v

    def _is_array_of_dicts(v: object) -> bool:
        return isinstance(v, list) and any(isinstance(x, dict) for x in v)

    _emit_table([], cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).lstrip() + "\n", encoding="utf-8")


def build_layout_network(cfg: dict) -> tuple[Path, Path, Path]:
    """Build channelized layout net.xml, tll.xml, and layout settings.toml without touching canonical files."""
    l_cfg = cfg["layout_slip_right"]
    net_cfg = cfg["network"]
    out_dir = ROOT / l_cfg["layout_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    entry_len = float(net_cfg["entry_exit_length_m"])
    spacing = float(net_cfg["junction_spacing_m"])
    cross_len = float(net_cfg["cross_road_length_m"])
    bay = float(l_cfg["slip_offset_m"])
    slip_speed = str(l_cfg["slip_speed_mps"])
    ew_speed = str(net_cfg["main_road_speed_mps"])
    ns_speed = str(net_cfg["cross_road_speed_mps"])
    j_ids = list(net_cfg["junction_ids"])

    nod_file = out_dir / "synthetic_3j_slip_right.nod.xml"
    edg_file = out_dir / "synthetic_3j_slip_right.edg.xml"
    con_file = out_dir / "synthetic_3j_slip_right.con.xml"
    tll_file = out_dir / "synthetic_3j_slip_right.tll.xml"
    net_file = ROOT / l_cfg["net_file"]
    layout_cfg_file = ROOT / l_cfg["config_file"]

    # 1. Nodes: external terminals + signalized J1..J3 + 4 perimeter slip/bay nodes around each J_k
    nodes_root = ET.Element("nodes")
    ET.SubElement(nodes_root, "node", id="W", x="0", y="0", type="priority")
    j_x: dict[str, float] = {}
    for idx, j_id in enumerate(j_ids):
        x = entry_len + idx * spacing
        j_x[j_id] = x
        ET.SubElement(nodes_root, "node", id=j_id, x=f"{x:.1f}", y="0", type="traffic_light", tl=j_id)
        ET.SubElement(nodes_root, "node", id=f"{j_id}_W", x=f"{x - bay:.1f}", y="0", type="priority")
        ET.SubElement(nodes_root, "node", id=f"{j_id}_E", x=f"{x + bay:.1f}", y="0", type="priority")
        ET.SubElement(nodes_root, "node", id=f"{j_id}_N", x=f"{x:.1f}", y=f"{bay:.1f}", type="priority")
        ET.SubElement(nodes_root, "node", id=f"{j_id}_S", x=f"{x:.1f}", y=f"{-bay:.1f}", type="priority")
        ET.SubElement(nodes_root, "node", id=f"N{idx + 1}", x=f"{x:.1f}", y=f"{cross_len:.1f}", type="priority")
        ET.SubElement(nodes_root, "node", id=f"S{idx + 1}", x=f"{x:.1f}", y=f"{-cross_len:.1f}", type="priority")
    e_x = entry_len + (len(j_ids) - 1) * spacing + entry_len
    ET.SubElement(nodes_root, "node", id="E", x=f"{e_x:.1f}", y="0", type="priority")
    n_tree = ET.ElementTree(nodes_root)
    ET.indent(n_tree, space="    ")
    n_tree.write(nod_file, encoding="utf-8", xml_declaration=True)

    # 2. Edges
    edges_root = ET.Element("edges")

    def _add_edge(eid: str, src: str, dst: str, lanes: int, spd: str, prio: int) -> None:
        ET.SubElement(
            edges_root,
            "edge",
            id=eid,
            **{"from": src},
            to=dst,
            numLanes=str(lanes),
            speed=spd,
            priority=str(prio),
        )

    # Outer main arms & inter-junction main midblocks (2 through lanes midblock)
    _add_edge("W_to_J1_W", "W", "J1_W", 2, ew_speed, 2)
    _add_edge("J1_W_to_W", "J1_W", "W", 2, ew_speed, 2)
    _add_edge("J3_E_to_E", "J3_E", "E", 2, ew_speed, 2)
    _add_edge("E_to_J3_E", "E", "J3_E", 2, ew_speed, 2)
    for j_a, j_b in zip(j_ids[:-1], j_ids[1:]):
        _add_edge(f"{j_a}_E_to_{j_b}_W", f"{j_a}_E", f"{j_b}_W", 2, ew_speed, 2)
        _add_edge(f"{j_b}_W_to_{j_a}_E", f"{j_b}_W", f"{j_a}_E", 2, ew_speed, 2)

    for idx, j_id in enumerate(j_ids):
        k = idx + 1
        # Signal approaches carry dedicated 150m right-turn bay (3 main lanes, 2 cross lanes); exits stay 2 lanes.
        _add_edge(f"{j_id}_W_to_{j_id}", f"{j_id}_W", j_id, 3, ew_speed, 3)
        _add_edge(f"{j_id}_to_{j_id}_W", j_id, f"{j_id}_W", 2, ew_speed, 3)
        _add_edge(f"{j_id}_E_to_{j_id}", f"{j_id}_E", j_id, 3, ew_speed, 3)
        _add_edge(f"{j_id}_to_{j_id}_E", j_id, f"{j_id}_E", 2, ew_speed, 3)

        _add_edge(f"{j_id}_N_to_{j_id}", f"{j_id}_N", j_id, 2, ns_speed, 2)
        _add_edge(f"{j_id}_to_{j_id}_N", j_id, f"{j_id}_N", 2, ns_speed, 2)
        _add_edge(f"{j_id}_S_to_{j_id}", f"{j_id}_S", j_id, 2, ns_speed, 2)
        _add_edge(f"{j_id}_to_{j_id}_S", j_id, f"{j_id}_S", 2, ns_speed, 2)

        # Cross outer arms (150m): 1 inbound lane widening to 2-lane bay; 2 exit lanes receiving straight + slip + right.
        _add_edge(f"N{k}_to_{j_id}_N", f"N{k}", f"{j_id}_N", 1, ns_speed, 1)
        _add_edge(f"{j_id}_N_to_N{k}", f"{j_id}_N", f"N{k}", 2, ns_speed, 2)
        _add_edge(f"S{k}_to_{j_id}_S", f"S{k}", f"{j_id}_S", 1, ns_speed, 1)
        _add_edge(f"{j_id}_S_to_S{k}", f"{j_id}_S", f"S{k}", 2, ns_speed, 2)

        # 4 uncontrolled free-left corner slip bypass edges
        for src_arm, dst_arm, tag in SLIP_CORNER_SPECS:
            _add_edge(f"SLIP_{j_id}_{tag}", f"{j_id}_{src_arm}", f"{j_id}_{dst_arm}", 1, slip_speed, 1)

    e_tree = ET.ElementTree(edges_root)
    ET.indent(e_tree, space="    ")
    e_tree.write(edg_file, encoding="utf-8", xml_declaration=True)

    # 3. Explicit lane-level connections (signalized + slip diverge/merge)
    conns_root = ET.Element("connections")

    def _add_conn(src_e: str, dst_e: str, f_lane: int, t_lane: int) -> None:
        ET.SubElement(
            conns_root,
            "connection",
            **{"from": src_e, "to": dst_e, "fromLane": str(f_lane), "toLane": str(t_lane)},
        )

    for idx, j_id in enumerate(j_ids):
        k = idx + 1
        west_prev = "W_to_J1_W" if idx == 0 else f"{j_ids[idx - 1]}_E_to_{j_id}_W"
        west_back = "J1_W_to_W" if idx == 0 else f"{j_id}_W_to_{j_ids[idx - 1]}_E"
        east_next = "J3_E_to_E" if idx == len(j_ids) - 1 else f"{j_id}_E_to_{j_ids[idx + 1]}_W"
        east_back = "E_to_J3_E" if idx == len(j_ids) - 1 else f"{j_ids[idx + 1]}_W_to_{j_id}_E"

        # Diverge nodes into slip lanes + signalized approaches (with dedicated 150m right-turn bay)
        _add_conn(west_prev, f"SLIP_{j_id}_WN", 0, 0)
        _add_conn(west_prev, f"{j_id}_W_to_{j_id}", 0, 0)
        _add_conn(west_prev, f"{j_id}_W_to_{j_id}", 1, 1)
        _add_conn(west_prev, f"{j_id}_W_to_{j_id}", 1, 2)

        _add_conn(east_back, f"SLIP_{j_id}_ES", 0, 0)
        _add_conn(east_back, f"{j_id}_E_to_{j_id}", 0, 0)
        _add_conn(east_back, f"{j_id}_E_to_{j_id}", 1, 1)
        _add_conn(east_back, f"{j_id}_E_to_{j_id}", 1, 2)

        _add_conn(f"N{k}_to_{j_id}_N", f"SLIP_{j_id}_NE", 0, 0)
        _add_conn(f"N{k}_to_{j_id}_N", f"{j_id}_N_to_{j_id}", 0, 0)
        _add_conn(f"N{k}_to_{j_id}_N", f"{j_id}_N_to_{j_id}", 0, 1)

        _add_conn(f"S{k}_to_{j_id}_S", f"SLIP_{j_id}_SW", 0, 0)
        _add_conn(f"S{k}_to_{j_id}_S", f"{j_id}_S_to_{j_id}", 0, 0)
        _add_conn(f"S{k}_to_{j_id}_S", f"{j_id}_S_to_{j_id}", 0, 1)

        # Merge nodes downstream of junction (straight exit + free-left slip curb lane)
        _add_conn(f"{j_id}_to_{j_id}_W", west_back, 0, 0)
        _add_conn(f"{j_id}_to_{j_id}_W", west_back, 1, 1)
        _add_conn(f"SLIP_{j_id}_SW", west_back, 0, 0)

        _add_conn(f"{j_id}_to_{j_id}_E", east_next, 0, 0)
        _add_conn(f"{j_id}_to_{j_id}_E", east_next, 1, 1)
        _add_conn(f"SLIP_{j_id}_NE", east_next, 0, 0)

        _add_conn(f"{j_id}_to_{j_id}_N", f"{j_id}_N_to_N{k}", 0, 0)
        _add_conn(f"{j_id}_to_{j_id}_N", f"{j_id}_N_to_N{k}", 1, 1)
        _add_conn(f"SLIP_{j_id}_WN", f"{j_id}_N_to_N{k}", 0, 0)

        _add_conn(f"{j_id}_to_{j_id}_S", f"{j_id}_S_to_S{k}", 0, 0)
        _add_conn(f"{j_id}_to_{j_id}_S", f"{j_id}_S_to_S{k}", 1, 1)
        _add_conn(f"SLIP_{j_id}_ES", f"{j_id}_S_to_S{k}", 0, 0)

        # 10 signalized connections through J_k (no left turns at signalized stop line)
        _add_conn(f"{j_id}_W_to_{j_id}", f"{j_id}_to_{j_id}_E", 0, 0)
        _add_conn(f"{j_id}_W_to_{j_id}", f"{j_id}_to_{j_id}_E", 1, 1)
        _add_conn(f"{j_id}_W_to_{j_id}", f"{j_id}_to_{j_id}_S", 2, 1)

        _add_conn(f"{j_id}_E_to_{j_id}", f"{j_id}_to_{j_id}_W", 0, 0)
        _add_conn(f"{j_id}_E_to_{j_id}", f"{j_id}_to_{j_id}_W", 1, 1)
        _add_conn(f"{j_id}_E_to_{j_id}", f"{j_id}_to_{j_id}_N", 2, 1)

        _add_conn(f"{j_id}_S_to_{j_id}", f"{j_id}_to_{j_id}_N", 0, 0)
        _add_conn(f"{j_id}_S_to_{j_id}", f"{j_id}_to_{j_id}_E", 1, 1)

        _add_conn(f"{j_id}_N_to_{j_id}", f"{j_id}_to_{j_id}_S", 0, 0)
        _add_conn(f"{j_id}_N_to_{j_id}", f"{j_id}_to_{j_id}_W", 1, 1)

    c_tree = ET.ElementTree(conns_root)
    ET.indent(c_tree, space="    ")
    c_tree.write(con_file, encoding="utf-8", xml_declaration=True)

    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise RuntimeError("SUMO_HOME must be set to run netconvert.")
    netconvert = os.path.join(sumo_home, "bin", "netconvert.exe" if os.name == "nt" else "netconvert")
    lefthand_flag = "true" if net_cfg["lefthand"] else "false"

    # First pass builds geometry + discovers exact SUMO-assigned link indices for each tl connection.
    subprocess.run(
        [
            netconvert,
            "--node-files",
            str(nod_file),
            "--edge-files",
            str(edg_file),
            "--connection-files",
            str(con_file),
            "--output-file",
            str(net_file),
            "--lefthand",
            lefthand_flag,
            "--no-turnarounds",
            "true",
        ],
        check=True,
    )

    # Parse actual controlled link indices from J1 and construct exact 10-link DualRingSpec + tll.xml.
    built_root = ET.parse(net_file).getroot()
    j1_conns = built_root.findall(f'./connection[@tl="{j_ids[0]}"]')
    mov_links: dict[str, list[int]] = {
        "EB_SL": [],
        "WB_SL": [],
        "EB_R": [],
        "WB_R": [],
        "NB_SL": [],
        "SB_SL": [],
        "NB_R": [],
        "SB_R": [],
    }
    for conn in j1_conns:
        f_edge = conn.attrib["from"]
        c_dir = conn.attrib.get("dir", "")
        idx = int(conn.attrib["linkIndex"])
        if f_edge == f"{j_ids[0]}_W_to_{j_ids[0]}":
            mov_links["EB_SL" if c_dir == "s" else "EB_R"].append(idx)
        elif f_edge == f"{j_ids[0]}_E_to_{j_ids[0]}":
            mov_links["WB_SL" if c_dir == "s" else "WB_R"].append(idx)
        elif f_edge == f"{j_ids[0]}_S_to_{j_ids[0]}":
            mov_links["NB_SL" if c_dir == "s" else "NB_R"].append(idx)
        elif f_edge == f"{j_ids[0]}_N_to_{j_ids[0]}":
            mov_links["SB_SL" if c_dir == "s" else "SB_R"].append(idx)

    for m_name, l_ids in mov_links.items():
        if not l_ids:
            raise RuntimeError(f"Missing signal connections for movement {m_name} in {net_file}")

    num_links = len(j1_conns)
    pair_defs = [
        ("P1_EW_SL", ["EB_SL", "WB_SL"]),
        ("P2_EW_R", ["EB_R", "WB_R"]),
        ("P3_EB_ALL", ["EB_SL", "EB_R"]),
        ("P4_WB_ALL", ["WB_SL", "WB_R"]),
        ("P5_NS_SL", ["NB_SL", "SB_SL"]),
        ("P6_NS_R", ["NB_R", "SB_R"]),
        ("P7_NB_ALL", ["NB_SL", "NB_R"]),
        ("P8_SB_ALL", ["SB_SL", "SB_R"]),
    ]
    phase_states = []
    for _pname, m_list in pair_defs:
        chars = ["r"] * num_links
        for m in m_list:
            for k in mov_links[m]:
                chars[k] = "G"
        phase_states.append("".join(chars))

    # Write layout settings.toml inheriting calibrated baselines/timings with updated network & dual_ring links.
    layout_cfg = copy.deepcopy(cfg)
    layout_cfg["network"]["name"] = "synthetic_3j_slip_right"
    layout_cfg["network"]["net_file"] = l_cfg["net_file"]
    layout_cfg["phases"]["states"] = phase_states
    layout_cfg["dual_ring"]["num_links"] = num_links
    for m_entry in layout_cfg["dual_ring"]["movements"]:
        m_entry["links"] = sorted(mov_links[m_entry["name"]])
    _write_toml_dict(layout_cfg, layout_cfg_file)

    # Write tll.xml using exact 10-link green states and rebuild net.xml with explicit tll.
    timings = cfg["signal_timings"]
    y_s = str(timings["yellow_time"])
    ar_s = str(timings["all_red_time"])
    min_g_s = str(timings["min_green"])
    max_g_s = str(timings["max_green"])
    all_red = "r" * num_links
    tll_root = ET.Element("tlLogics")
    for j_id in j_ids:
        tl = ET.SubElement(tll_root, "tlLogic", id=j_id, type="static", programID="0", offset="0")
        for g_state in phase_states:
            ET.SubElement(tl, "phase", duration=min_g_s, minDur=min_g_s, maxDur=max_g_s, state=g_state)
            y_state = "".join("y" if ch == "G" else "r" for ch in g_state)
            ET.SubElement(tl, "phase", duration=y_s, state=y_state)
            ET.SubElement(tl, "phase", duration=ar_s, state=all_red)
    t_tree = ET.ElementTree(tll_root)
    ET.indent(t_tree, space="    ")
    t_tree.write(tll_file, encoding="utf-8", xml_declaration=True)

    subprocess.run(
        [
            netconvert,
            "--node-files",
            str(nod_file),
            "--edge-files",
            str(edg_file),
            "--connection-files",
            str(con_file),
            "--tllogic-files",
            str(tll_file),
            "--output-file",
            str(net_file),
            "--lefthand",
            lefthand_flag,
            "--no-turnarounds",
            "true",
        ],
        check=True,
    )
    print(f"Built layout network ({num_links} controlled links/J): {net_file}")
    print(f"Movement link map: {mov_links}")
    return net_file, tll_file, layout_cfg_file


def _parse_canonical_node_seq(edge_ids: list[str]) -> list[str]:
    """Convert canonical SUMO edges ['W_to_J1', 'J1_to_N1'] into junction/terminal sequence ['W', 'J1', 'N1']."""
    nodes: list[str] = []
    for idx, eid in enumerate(edge_ids):
        src, dst = eid.split("_to_")
        if idx == 0:
            nodes.append(src)
        nodes.append(dst)
    return nodes


def translate_canonical_route_edges(edge_ids: list[str], j_ids: list[str]) -> list[str]:
    """Translate canonical route edges onto the slip-lane + extended-bay network cleanly."""
    nodes = _parse_canonical_node_seq(edge_ids)
    if len(nodes) < 3:
        raise ValueError(f"Expected >= 2 canonical edges, got: {edge_ids}")
    j_set = set(j_ids)

    def _arm_dir(j_node: str, neighbor_node: str) -> str:
        if neighbor_node.startswith("N"):
            return "N"
        if neighbor_node.startswith("S"):
            return "S"
        if neighbor_node == "W":
            return "W"
        if neighbor_node == "E":
            return "E"
        j_i = j_ids.index(j_node)
        n_i = j_ids.index(neighbor_node)
        return "W" if n_i < j_i else "E"

    slip_pairs = {("W", "N"), ("N", "E"), ("E", "S"), ("S", "W")}
    out: list[str] = []
    # Entry segment: external -> first junction approach node
    first_j = nodes[1]
    in_arm = _arm_dir(first_j, nodes[0])
    out.append(f"{nodes[0]}_to_{first_j}_{in_arm}")

    for i in range(1, len(nodes) - 1):
        prev_n, j_n, nxt_n = nodes[i - 1], nodes[i], nodes[i + 1]
        assert j_n in j_set
        d_in = _arm_dir(j_n, prev_n)
        d_out = _arm_dir(j_n, nxt_n)
        if (d_in, d_out) in slip_pairs:
            out.append(f"SLIP_{j_n}_{d_in}{d_out}")
        else:
            out.append(f"{j_n}_{d_in}_to_{j_n}")
            out.append(f"{j_n}_to_{j_n}_{d_out}")

        if nxt_n in j_set:
            d_nxt_in = _arm_dir(nxt_n, j_n)
            out.append(f"{j_n}_{d_out}_to_{nxt_n}_{d_nxt_in}")
        else:
            out.append(f"{j_n}_{d_out}_to_{nxt_n}")
    return out


def translate_route_file(src_route: Path, dst_route: Path, j_ids: list[str]) -> int:
    """Translate a canonical .rou.xml file onto the slip-lane layout network."""
    tree = ET.parse(src_route)
    root = tree.getroot()
    vehs = root.findall("vehicle")
    for veh in vehs:
        rt = veh.find("route")
        assert rt is not None
        old_edges = rt.attrib["edges"].split()
        rt.attrib["edges"] = " ".join(translate_canonical_route_edges(old_edges, j_ids))
    dst_route.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="    ")
    tree.write(dst_route, encoding="utf-8", xml_declaration=True)
    return len(vehs)


if __name__ == "__main__":
    cfg = load_config()
    build_layout_network(cfg)
