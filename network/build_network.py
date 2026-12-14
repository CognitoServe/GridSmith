"""Build the synthetic 3-junction left-hand SUMO network from config/settings.toml."""

import os
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.toml"
NETWORK_DIR = ROOT / "network"

# Controlled link layout (14 links per 4-way left-hand junction, clockwise S -> E -> N -> W):
#  0: S->W (left), 1: S->N (straight), 2: S->E (right)
#  3: E->S (left), 4..5: E->W (straight), 6: E->N (right)
#  7: N->E (left), 8: N->S (straight), 9: N->W (right)
# 10: W->N (left), 11..12: W->E (straight), 13: W->S (right)
SAFE_GREEN_STATES = [
    "rrrGGGrrrrGGGr",  # P1: Main EB_SL + WB_SL
    "rrrrrrGrrrrrrG",  # P2: Main EB_R + WB_R
    "rrrrrrrrrrGGGG",  # P3: Main EB_SL + EB_R (all eastbound)
    "rrrGGGGrrrrrrr",  # P4: Main WB_SL + WB_R (all westbound)
    "GGrrrrrGGrrrrr",  # P5: Cross NB_SL + SB_SL
    "rrGrrrrrrGrrrr",  # P6: Cross NB_R + SB_R
    "GGGrrrrrrrrrrr",  # P7: Cross NB_SL + NB_R (all northbound)
    "rrrrrrrGGGrrrr",  # P8: Cross SB_SL + SB_R (all southbound)
]


def load_config() -> dict:
    """Load project configuration from config/settings.toml."""
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def write_nodes(cfg: dict, path: Path) -> None:
    """Generate SUMO node XML for W, J1, J2, J3, E and north/south endpoints."""
    net_cfg = cfg["network"]
    entry_len = net_cfg["entry_exit_length_m"]
    spacing = net_cfg["junction_spacing_m"]
    cross_len = net_cfg["cross_road_length_m"]
    j_ids = net_cfg["junction_ids"]

    root = ET.Element("nodes")
    ET.SubElement(root, "node", id="W", x="0", y="0", type="priority")

    for idx, j_id in enumerate(j_ids):
        x = entry_len + idx * spacing
        ET.SubElement(root, "node", id=j_id, x=str(x), y="0", type="traffic_light", tl=j_id)
        ET.SubElement(root, "node", id=f"N{idx + 1}", x=str(x), y=str(cross_len), type="priority")
        ET.SubElement(root, "node", id=f"S{idx + 1}", x=str(x), y=str(-cross_len), type="priority")

    e_x = entry_len + (len(j_ids) - 1) * spacing + entry_len
    ET.SubElement(root, "node", id="E", x=str(e_x), y="0", type="priority")

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_edges(cfg: dict, path: Path) -> None:
    """Generate SUMO edges XML: 3-lane E-W arterial and 2-lane N-S cross roads."""
    net_cfg = cfg["network"]
    ew_lanes = str(net_cfg["main_road_lanes"])
    ns_lanes = str(net_cfg["cross_road_lanes"])
    ew_speed = str(net_cfg["main_road_speed_mps"])
    ns_speed = str(net_cfg["cross_road_speed_mps"])
    j_ids = net_cfg["junction_ids"]

    root = ET.Element("edges")
    chain = ["W"] + list(j_ids) + ["E"]
    for a, b in zip(chain[:-1], chain[1:]):
        ET.SubElement(
            root, "edge", id=f"{a}_to_{b}", **{"from": a}, to=b,
            numLanes=ew_lanes, speed=ew_speed, priority="2",
        )
        ET.SubElement(
            root, "edge", id=f"{b}_to_{a}", **{"from": b}, to=a,
            numLanes=ew_lanes, speed=ew_speed, priority="2",
        )

    for idx, j_id in enumerate(j_ids):
        n_id = f"N{idx + 1}"
        s_id = f"S{idx + 1}"
        for end_id in (n_id, s_id):
            ET.SubElement(
                root, "edge", id=f"{end_id}_to_{j_id}", **{"from": end_id}, to=j_id,
                numLanes=ns_lanes, speed=ns_speed, priority="1",
            )
            ET.SubElement(
                root, "edge", id=f"{j_id}_to_{end_id}", **{"from": j_id}, to=end_id,
                numLanes=ns_lanes, speed=ns_speed, priority="1",
            )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_connections(cfg: dict, path: Path) -> None:
    """Define explicit lane-to-movement connections so right turns have dedicated lanes."""
    j_ids = cfg["network"]["junction_ids"]
    chain = ["W"] + list(j_ids) + ["E"]
    root = ET.Element("connections")

    for idx, j_id in enumerate(j_ids):
        west = chain[idx]
        east = chain[idx + 2]
        north = f"N{idx + 1}"
        south = f"S{idx + 1}"

        # Eastbound (west -> j_id): lane 0 = left(N)+straight(E), lane 1 = straight(E), lane 2 = right(S)
        eb_in = f"{west}_to_{j_id}"
        ET.SubElement(root, "connection", **{"from": eb_in, "to": f"{j_id}_to_{north}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": eb_in, "to": f"{j_id}_to_{east}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": eb_in, "to": f"{j_id}_to_{east}", "fromLane": "1", "toLane": "1"})
        ET.SubElement(root, "connection", **{"from": eb_in, "to": f"{j_id}_to_{south}", "fromLane": "2", "toLane": "1"})

        # Westbound (east -> j_id): lane 0 = left(S)+straight(W), lane 1 = straight(W), lane 2 = right(N)
        wb_in = f"{east}_to_{j_id}"
        ET.SubElement(root, "connection", **{"from": wb_in, "to": f"{j_id}_to_{south}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": wb_in, "to": f"{j_id}_to_{west}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": wb_in, "to": f"{j_id}_to_{west}", "fromLane": "1", "toLane": "1"})
        ET.SubElement(root, "connection", **{"from": wb_in, "to": f"{j_id}_to_{north}", "fromLane": "2", "toLane": "1"})

        # Southbound (north -> j_id): lane 0 = left(E)+straight(S), lane 1 = right(W)
        sb_in = f"{north}_to_{j_id}"
        ET.SubElement(root, "connection", **{"from": sb_in, "to": f"{j_id}_to_{east}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": sb_in, "to": f"{j_id}_to_{south}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": sb_in, "to": f"{j_id}_to_{west}", "fromLane": "1", "toLane": "2"})

        # Northbound (south -> j_id): lane 0 = left(W)+straight(N), lane 1 = right(E)
        nb_in = f"{south}_to_{j_id}"
        ET.SubElement(root, "connection", **{"from": nb_in, "to": f"{j_id}_to_{west}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": nb_in, "to": f"{j_id}_to_{north}", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": nb_in, "to": f"{j_id}_to_{east}", "fromLane": "1", "toLane": "2"})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_tllogic(cfg: dict, path: Path) -> None:
    """Write the 8 approved dual-ring safe pairs (+ yellow + all-red) for J1, J2, J3."""
    timings = cfg["signal_timings"]
    yellow_s = str(timings["yellow_time"])
    all_red_s = str(timings["all_red_time"])
    min_green_s = str(timings["min_green"])
    max_green_s = str(timings["max_green"])
    green_states = list(cfg.get("phases", {}).get("states", SAFE_GREEN_STATES))
    ft_cfg = cfg["baselines"]["fixed_time"]
    green_durations = list(ft_cfg.get("demo_green_durations", [timings["min_green"]] * len(green_states)))
    all_red_state = "r" * len(green_states[0])

    root = ET.Element("tlLogics")
    for j_id in cfg["network"]["junction_ids"]:
        tl = ET.SubElement(root, "tlLogic", id=j_id, type="static", programID="0", offset="0")
        for idx, green_state in enumerate(green_states):
            dur = str(green_durations[idx] if idx < len(green_durations) else timings["min_green"])
            ET.SubElement(
                tl, "phase", duration=dur, minDur=min_green_s, maxDur=max_green_s, state=green_state
            )
            yellow_state = "".join("y" if ch in ("G", "g") else "r" for ch in green_state)
            ET.SubElement(tl, "phase", duration=yellow_s, state=yellow_state)
            ET.SubElement(tl, "phase", duration=all_red_s, state=all_red_state)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def run_netconvert(args: list[str]) -> None:
    """Invoke SUMO's netconvert binary."""
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise RuntimeError("SUMO_HOME must be set to run netconvert.")
    netconvert = os.path.join(sumo_home, "bin", "netconvert.exe" if os.name == "nt" else "netconvert")
    subprocess.run([netconvert, *args], check=True)


def main() -> None:
    """Build the synthetic left-hand network with safe 4-phase signal programs."""
    cfg = load_config()
    NETWORK_DIR.mkdir(parents=True, exist_ok=True)
    nod_file = NETWORK_DIR / "synthetic_3j.nod.xml"
    edg_file = NETWORK_DIR / "synthetic_3j.edg.xml"
    con_file = NETWORK_DIR / "synthetic_3j.con.xml"
    tll_file = NETWORK_DIR / "synthetic_3j.tll.xml"
    net_file = ROOT / cfg["network"]["net_file"]

    write_nodes(cfg, nod_file)
    write_edges(cfg, edg_file)
    write_connections(cfg, con_file)
    write_tllogic(cfg, tll_file)

    lefthand_flag = "true" if cfg["network"]["lefthand"] else "false"
    run_netconvert([
        "--node-files", str(nod_file),
        "--edge-files", str(edg_file),
        "--connection-files", str(con_file),
        "--tllogic-files", str(tll_file),
        "--output-file", str(net_file),
        "--lefthand", lefthand_flag,
        "--no-turnarounds", "true",
    ])
    print(f"Built network: {net_file}")


if __name__ == "__main__":
    main()
