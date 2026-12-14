"""Generate synthetic morning, evening, and off-peak route files from config/settings.toml."""

import random
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.toml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Load configuration from config/settings.toml."""
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def build_turn_map(junction_ids: list[str]) -> dict[tuple[str, str], dict[str, str]]:
    """Map (prev_node, junction) -> {straight, left, right} next nodes for left-hand India roads."""
    chain = ["W"] + list(junction_ids) + ["E"]
    turn_map: dict[tuple[str, str], dict[str, str]] = {}

    for idx, j_id in enumerate(junction_ids):
        west = chain[idx]
        east = chain[idx + 2]
        north = f"N{idx + 1}"
        south = f"S{idx + 1}"

        turn_map[(west, j_id)] = {"straight": east, "left": north, "right": south}
        turn_map[(east, j_id)] = {"straight": west, "left": south, "right": north}
        turn_map[(north, j_id)] = {"straight": south, "left": east, "right": west}
        turn_map[(south, j_id)] = {"straight": north, "left": west, "right": east}

    return turn_map


def sample_vehicle_route(
    rng: random.Random,
    start_node: str,
    first_junction: str,
    junction_set: set[str],
    turn_map: dict[tuple[str, str], dict[str, str]],
    turn_weights: list[float],
    turn_counts: dict[str, int],
) -> list[str]:
    """Sample a connected left-hand path using configured straight/left/right probabilities."""
    edges = [f"{start_node}_to_{first_junction}"]
    prev_node = start_node
    curr_node = first_junction
    turns = ["straight", "left", "right"]

    while curr_node in junction_set:
        choice = rng.choices(turns, weights=turn_weights, k=1)[0]
        turn_counts[choice] += 1
        next_node = turn_map[(prev_node, curr_node)][choice]
        edges.append(f"{curr_node}_to_{next_node}")
        prev_node, curr_node = curr_node, next_node

    return edges


def generate_scenario_file(
    cfg: dict,
    scenario: str,
    seed: int,
    output_path: Path,
) -> tuple[int, dict[str, int]]:
    """Generate one sorted SUMO .rou.xml file for a given scenario and seed."""
    demand_cfg = cfg["demand"]
    net_cfg = cfg["network"]
    j_ids = list(net_cfg["junction_ids"])
    j_set = set(j_ids)
    total_seconds = int(demand_cfg["warmup_seconds"]) + int(demand_cfg["measure_seconds"])

    sc_cfg = demand_cfg["scenarios"][scenario]
    turn_cfg = demand_cfg["turn_probs"]
    turn_weights = [
        float(turn_cfg["straight"]),
        float(turn_cfg["left"]),
        float(turn_cfg["right"]),
    ]
    turn_map = build_turn_map(j_ids)

    entry_rates: list[tuple[str, str, float]] = [
        ("W", j_ids[0], float(sc_cfg["ew_entry_vehs_per_hour"])),
        ("E", j_ids[-1], float(sc_cfg["we_entry_vehs_per_hour"])),
    ]
    cross_rate = float(sc_cfg["cross_arm_vehs_per_hour"])
    for idx, j_id in enumerate(j_ids):
        entry_rates.append((f"N{idx + 1}", j_id, cross_rate))
        entry_rates.append((f"S{idx + 1}", j_id, cross_rate))

    rng = random.Random(seed)
    turn_counts = {"straight": 0, "left": 0, "right": 0}
    vehicles: list[tuple[float, str, list[str]]] = []

    for start_node, first_j, rate_per_hr in entry_rates:
        if rate_per_hr <= 0:
            continue
        rate_per_sec = rate_per_hr / 3600.0
        t = rng.expovariate(rate_per_sec)
        while t < total_seconds:
            route_edges = sample_vehicle_route(
                rng, start_node, first_j, j_set, turn_map, turn_weights, turn_counts
            )
            vehicles.append((round(t, 2), start_node, route_edges))
            t += rng.expovariate(rate_per_sec)

    vehicles.sort(key=lambda item: (item[0], item[1]))

    vt_cfg = demand_cfg.get("vehicle_type", {})
    sd_cfg = cfg.get("startup_delay_study", {})
    root = ET.Element("routes")
    vtype_attribs = {
        "id": "car",
        "accel": str(vt_cfg.get("accel", 1.08)),
        "decel": str(vt_cfg.get("decel", 4.5)),
        "sigma": str(vt_cfg.get("sigma", 0.45)),
        "tau": str(vt_cfg.get("tau", 1.0)),
        "minGap": str(vt_cfg.get("min_gap", 2.5)),
        "length": str(vt_cfg.get("length", 4.5)),
        "maxSpeed": str(net_cfg["main_road_speed_mps"]),
        "startupDelay": str(vt_cfg.get("startup_delay", 0.50)),
    }
    ET.SubElement(root, "vType", **vtype_attribs)
    cd_attribs = dict(vtype_attribs)
    cd_attribs["id"] = "car_cd"
    cd_attribs["accel"] = str(sd_cfg.get("countdown_front_accel", 1.30))
    cd_attribs["startupDelay"] = str(sd_cfg.get("countdown_front_startup_delay", 0.0))
    ET.SubElement(root, "vType", **cd_attribs)
    for idx, (depart_t, _arm, route_edges) in enumerate(vehicles, start=1):
        veh = ET.SubElement(
            root,
            "vehicle",
            id=f"{scenario}_s{seed}_{idx:04d}",
            type="car",
            depart=f"{depart_t:.2f}",
            departLane="best",
            departSpeed="max",
        )
        ET.SubElement(veh, "route", edges=" ".join(route_edges))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return len(vehicles), turn_counts


def generate_all(config_path: Path = CONFIG_PATH) -> list[Path]:
    """Generate route files for all configured scenarios and seeds."""
    cfg = load_config(config_path)
    demand_cfg = cfg["demand"]
    out_dir = ROOT / demand_cfg["output_dir"]
    seeds = [int(s) for s in demand_cfg["seeds"]]
    scenarios = list(demand_cfg["scenarios"].keys())

    created: list[Path] = []
    for scenario in scenarios:
        for seed in seeds:
            out_path = out_dir / f"{scenario}_seed{seed}.rou.xml"
            n_veh, turns = generate_scenario_file(cfg, scenario, seed, out_path)
            total_turns = max(1, sum(turns.values()))
            s_pct = 100.0 * turns["straight"] / total_turns
            l_pct = 100.0 * turns["left"] / total_turns
            r_pct = 100.0 * turns["right"] / total_turns
            print(
                f"Generated {out_path.name}: {n_veh} cars "
                f"(turns: {s_pct:.1f}% S / {l_pct:.1f}% L / {r_pct:.1f}% R)"
            )
            created.append(out_path)
    return created


if __name__ == "__main__":
    generate_all()
