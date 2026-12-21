"""Generate lane-based mixed-traffic routes for the Chandigarh-style 3x2 grid.

Direction assumptions are marked ASSUMPTION in config/chandigarh_3x2.toml and notes/manual_edits.md.
Vehicle mix: cars 55%, two-wheelers 30%, autos 5%, buses 5%, trucks 5% (no sublane model).
"""

from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# For each (prev_node, curr_node) entering a junction, map (straight, left, right) -> next_node
# Carefully verified for LEFT-HAND traffic geometry:
#   - Heading SE along Dakshin (D1 -> D2): left is NE (toward U2), right is SW (toward S2_SW)
#   - Heading NW along Dakshin (D3 -> D2): left is SW (toward S2_SW), right is NE (toward U2)
#   - Heading NE along Cross (D2 -> U2):   left is NW (toward U1), right is SE (toward U3)
#   - Heading SW along Cross (U2 -> D2):   left is SE (toward D3), right is NW (toward D1)
GRID_TURN_MAP: dict[tuple[str, str], dict[str, str]] = {
    # D1 (Dakshin x Sarovar)
    ("D_NW", "D1"):  {"straight": "D2", "left": "U1", "right": "S1_SW"},
    ("D2", "D1"):    {"straight": "D_NW", "left": "S1_SW", "right": "U1"},
    ("S1_SW", "D1"): {"straight": "U1", "left": "D_NW", "right": "D2"},
    ("U1", "D1"):    {"straight": "S1_SW", "left": "D2", "right": "D_NW"},
    # D2 (Dakshin x Sukhna)
    ("D1", "D2"):    {"straight": "D3", "left": "U2", "right": "S2_SW"},
    ("D3", "D2"):    {"straight": "D1", "left": "S2_SW", "right": "U2"},
    ("S2_SW", "D2"): {"straight": "U2", "left": "D1", "right": "D3"},
    ("U2", "D2"):    {"straight": "S2_SW", "left": "D3", "right": "D1"},
    # D3 (Dakshin x Chandi)
    ("D2", "D3"):    {"straight": "D_SE", "left": "U3", "right": "S3_SW"},
    ("D_SE", "D3"):  {"straight": "D2", "left": "S3_SW", "right": "U3"},
    ("S3_SW", "D3"): {"straight": "U3", "left": "D2", "right": "D_SE"},
    ("U3", "D3"):    {"straight": "S3_SW", "left": "D_SE", "right": "D2"},
    # U1 (Udyog x Sarovar)
    ("U_NW", "U1"):  {"straight": "U2", "left": "S1_NE", "right": "D1"},
    ("U2", "U1"):    {"straight": "U_NW", "left": "D1", "right": "S1_NE"},
    ("D1", "U1"):    {"straight": "S1_NE", "left": "U_NW", "right": "U2"},
    ("S1_NE", "U1"): {"straight": "D1", "left": "U2", "right": "U_NW"},
    # U2 (Udyog x Sukhna)
    ("U1", "U2"):    {"straight": "U3", "left": "S2_NE", "right": "D2"},
    ("U3", "U2"):    {"straight": "U1", "left": "D2", "right": "S2_NE"},
    ("D2", "U2"):    {"straight": "S2_NE", "left": "U1", "right": "U3"},
    ("S2_NE", "U2"): {"straight": "D2", "left": "U3", "right": "U1"},
    # U3 (Udyog x Chandi)
    ("U2", "U3"):    {"straight": "U_SE", "left": "S3_NE", "right": "D3"},
    ("U_SE", "U3"):  {"straight": "U2", "left": "D3", "right": "S3_NE"},
    ("D3", "U3"):    {"straight": "S3_NE", "left": "U2", "right": "U_SE"},
    ("S3_NE", "U3"): {"straight": "D3", "left": "U_SE", "right": "U2"},
}

INTERNAL_JUNCTIONS = {"D1", "D2", "D3", "U1", "U2", "U3"}

ENTRY_FIRST_NODE: dict[str, str] = {
    "D_NW": "D1",
    "D_SE": "D3",
    "U_NW": "U1",
    "U_SE": "U3",
    "S1_SW": "D1",
    "S1_NE": "U1",
    "S2_SW": "D2",
    "S2_NE": "U2",
    "S3_SW": "D3",
    "S3_NE": "U3",
}


def load_chd_config(config_path: Path | None = None) -> dict:
    p = config_path if config_path is not None else (ROOT / "config" / "chandigarh_3x2.toml")
    with open(p, "rb") as f:
        return tomllib.load(f)


def sample_route(
    rng: random.Random,
    origin: str,
    turn_weights: list[float],
    turn_counts: dict[str, int],
) -> list[str]:
    prev = origin
    curr = ENTRY_FIRST_NODE[origin]
    edges = [f"{prev}_to_{curr}"]
    # Walk until exiting to an outer boundary stub (at most 8 hops on a 3x2 grid with no turnarounds)
    visited = {prev, curr}
    for _ in range(10):
        if curr not in INTERNAL_JUNCTIONS:
            break
        opts = GRID_TURN_MAP[(prev, curr)]
        # Avoid re-visiting a node (prevents tiny rare 4-node loops while preserving 70/15/15 on fresh choices)
        valid_turns = [t for t in ("straight", "left", "right") if opts[t] not in visited]
        if not valid_turns:
            valid_turns = ["straight", "left", "right"]
        weights = [turn_weights[{"straight": 0, "left": 1, "right": 2}[t]] for t in valid_turns]
        chosen = rng.choices(valid_turns, weights=weights, k=1)[0]
        turn_counts[chosen] += 1
        nxt = opts[chosen]
        edges.append(f"{curr}_to_{nxt}")
        visited.add(nxt)
        prev, curr = curr, nxt
    return edges


def generate_scenario_file(
    cfg: dict,
    scenario: str,
    seed: int,
    out_path: Path,
    duration_s: int | None = None,
) -> dict:
    sc_cfg = cfg["demand"]["scenarios"][scenario]
    total_s = int(duration_s) if duration_s is not None else int(cfg["demand"]["warmup_seconds"] + cfg["demand"]["measure_seconds"])
    tp = cfg["demand"]["turn_probs"]
    turn_weights = [float(tp["straight"]), float(tp["left"]), float(tp["right"])]

    mix = cfg["demand"]["vehicle_mix"]
    vtype_names = list(mix.keys())
    vtype_shares = [float(mix[k]["share"]) for k in vtype_names]

    entries = [
        ("D_SE", float(sc_cfg["arterial_nw_vph"])),
        ("U_SE", float(sc_cfg["arterial_nw_vph"])),
        ("D_NW", float(sc_cfg["arterial_se_vph"])),
        ("U_NW", float(sc_cfg["arterial_se_vph"])),
        ("S1_SW", float(sc_cfg["cross_arm_vph"])),
        ("S1_NE", float(sc_cfg["cross_arm_vph"])),
        ("S2_SW", float(sc_cfg["cross_arm_vph"])),
        ("S2_NE", float(sc_cfg["cross_arm_vph"])),
        ("S3_SW", float(sc_cfg["cross_arm_vph"])),
        ("S3_NE", float(sc_cfg["cross_arm_vph"])),
    ]

    rng = random.Random(int(seed))
    vehicles: list[tuple[float, str, str, list[str]]] = []
    turn_counts = {"straight": 0, "left": 0, "right": 0}
    type_counts = {k: 0 for k in vtype_names}

    vid_idx = 0
    for origin, vph in entries:
        rate_s = vph / 3600.0
        t = 0.0
        while rate_s > 0.0:
            t += rng.expovariate(rate_s)
            if t >= float(total_s):
                break
            vtype = rng.choices(vtype_names, weights=vtype_shares, k=1)[0]
            edges = sample_route(rng, origin, turn_weights, turn_counts)
            vid = f"{scenario}_{vtype}_{origin}_{vid_idx:05d}"
            vehicles.append((t, vid, vtype, edges))
            type_counts[vtype] += 1
            vid_idx += 1

    vehicles.sort(key=lambda x: x[0])

    root = ET.Element("routes")
    for vt_name, spec in mix.items():
        ET.SubElement(
            root,
            "vType",
            id=vt_name,
            vClass=str(spec["vclass"]),
            guiShape=str(spec["gui_shape"]),
            length=str(spec["length"]),
            width=str(spec["width"]),
            accel=str(spec["accel"]),
            decel=str(spec["decel"]),
            maxSpeed=str(spec["max_speed"]),
            minGap=str(spec["min_gap"]),
            tau=str(spec["tau"]),
            sigma=str(spec["sigma"]),
            startupDelay=str(spec["startup_delay"]),
            color=str(spec["color"]),
        )

    for t, vid, vtype, edges in vehicles:
        veh = ET.SubElement(
            root,
            "vehicle",
            id=vid,
            type=vtype,
            depart=f"{t:.2f}",
            departLane="best",
            departSpeed="max",
        )
        ET.SubElement(veh, "route", edges=" ".join(edges))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return {
        "scenario": scenario,
        "seed": int(seed),
        "total_s": total_s,
        "total_vehicles": len(vehicles),
        "type_counts": type_counts,
        "turn_counts": turn_counts,
        "out_path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chandigarh 3x2 grid mixed-traffic routes.")
    parser.add_argument("--scenario", type=str, default="uniform")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--duration", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_chd_config()
    seed = int(args.seed) if args.seed is not None else int(cfg["demand"]["uniform_test_seed"])
    dur = int(args.duration) if args.duration is not None else (
        int(cfg["demand"]["uniform_test_seconds"]) if args.scenario == "uniform" else None
    )
    out_p = Path(args.out) if args.out else (ROOT / cfg["demand"]["output_dir"] / f"{args.scenario}_test.rou.xml")
    stats = generate_scenario_file(cfg, args.scenario, seed, out_p, duration_s=dur)
    print(f"Generated {stats['out_path']}: {stats['total_vehicles']} vehicles over {stats['total_s']} s")
    tot = max(1, stats["total_vehicles"])
    print("Vehicle mix:", {k: f"{v} ({100*v/tot:.1f}%)" for k, v in stats["type_counts"].items()})
    tt = max(1, sum(stats["turn_counts"].values()))
    print("Turns:", {k: f"{v} ({100*v/tt:.1f}%)" for k, v in stats["turn_counts"].items()})


if __name__ == "__main__":
    main()
