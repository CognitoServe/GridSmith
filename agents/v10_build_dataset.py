"""v10: Build the clean, public GridSmith-Bench v1 dataset bundle for Kaggle upload.

Does NOT re-run any simulations, does NOT touch any controller/result/seed/claim,
and does NOT run the kaggle CLI or touch any credentials.

Outputs:
  - dataset_release/gridsmith-bench-v1/   (core dataset, ~43-48 MB, ready to upload)
  - dataset_release/gridsmith-bench-raw/  (optional companion metadata stub only)
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
REL = ROOT / "dataset_release" / "gridsmith-bench-v1"
RAW_STUB = ROOT / "dataset_release" / "gridsmith-bench-raw"
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"

DISCLAIMER = (
    "Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, "
    "demand levels and the \"current-style\" signal plan are assumed and NOT validated "
    "against real Chandigarh data. Not real traffic data."
)
CLAIM_LABEL_EXACT = (
    "Chandigarh-style simulation using real road geometry; traffic, demand level "
    "and the current-style signal plan NOT validated against real data."
)

REPO_URL = "https://github.com/CognitoServe/GridSmith"
LIVE_URL = "https://cognitoserve.github.io/GridSmith/"

# Exact seed split registry matching notes/seed_registry.md
SEED_SETS: list[tuple[str, str, str, list[int]]] = [
    ("v1/v2 val", "validation", "synthetic_3j validation", [501, 602, 703, 804, 905]),
    ("v1 test", "burned-test", "Original synthetic_3j test", [42, 101, 202, 303, 404]),
    ("s2b_val_5", "validation", "chandigarh_3x2 crossing validation", [710113, 712217, 714319, 716429, 718531]),
    ("v4x_r4_test_15", "burned-test", "Round 4 crossing fresh test (15x3)", [
        1810113, 1812217, 1814319, 1816429, 1818531, 1820643, 1822757, 1824863,
        1826979, 1829091, 1831203, 1833317, 1835429, 1837541, 1839657,
    ]),
    ("v4x_r4_out_10", "burned-test", "Round 4 outage/mismatch/corr-fail (10)", [
        1910113, 1912217, 1914319, 1916429, 1918531, 1920643, 1922757, 1924863, 1926979, 1929091,
    ]),
    ("v4x_r4_24h_3", "burned-test", "Round 4 crossing 24 h runs (3; executed seeds in v4x_r4_part2_fresh_test.py)", [2010113, 2020227, 2030341]),
    ("stage4_final_15", "burned-test", "chandigarh_3x2 Stage 4 hold-out (15)", [
        910113, 912217, 914319, 916429, 918531, 920643, 922757, 924863,
        926979, 929091, 931203, 933317, 935429, 937541, 939657,
    ]),
    ("v5_val_5", "validation", "Roundabout validation (5)", [1120113, 1122217, 1124319, 1126429, 1128531]),
    ("v5_r2_test_15", "burned-test", "Roundabout v5 Part 2/Gate A2 (15)", [
        1160113, 1162217, 1164319, 1166429, 1168531, 1170643, 1172757, 1174863,
        1176979, 1179091, 1181203, 1183317, 1185429, 1187541, 1189657,
    ]),
    ("v5_r3_test_15", "burned-test", "Roundabout v5 Round 3 fresh 1 h test (15x3)", [
        1510113, 1512217, 1514319, 1516429, 1518531, 1520643, 1522757, 1524863,
        1526979, 1529091, 1531203, 1533317, 1535429, 1537541, 1539657,
    ]),
    ("v5_r3_out_10", "burned-test", "Roundabout v5 Round 3 outage/mismatch (10)", [
        1610113, 1612217, 1614319, 1616429, 1618531, 1620643, 1622757, 1624863, 1626979, 1629091,
    ]),
    ("v5_r3_24h_3", "burned-test", "Roundabout v5 Round 3 fresh 24 h test (3)", [1710113, 1720227, 1730341]),
    ("v6_parity_15", "burned-test", "Round 5 dual-ring FT parity fresh test (15x3)", [
        2210113, 2212217, 2214319, 2216429, 2218531, 2220643, 2222757, 2224863,
        2226979, 2229091, 2231203, 2233317, 2235429, 2237541, 2239657,
    ]),
    ("v6_parity_10", "burned-test", "Round 5 mismatch + outage (10)", [
        2241769, 2243883, 2245997, 2248111, 2250223, 2252337, 2254449, 2256563, 2258677, 2260791,
    ]),
    ("v6_parity_24h_3", "burned-test", "Round 5 parity 24 h runs (3)", [2270113, 2272217, 2274319]),
    ("v7_val_mix_6", "validation", "E4 randomised-demand validation", [3110113, 3112217, 3114319, 3116429, 3118531, 3120643]),
    ("v7_heldout_15", "burned-test", "E4 unseen held-out demand patterns (4x15)", [
        3210113, 3212217, 3214319, 3216429, 3218531, 3220643, 3222757, 3224863,
        3226979, 3229091, 3231203, 3233317, 3235429, 3237541, 3239657,
    ]),
    ("v7_heldout_24h_3", "burned-test", "E4 unseen 24 h day (3)", [3310113, 3312217, 3314319]),
    ("v8_rb_val_extra_5", "validation", "Phase R extra roundabout validation (5)", [4110113, 4112217, 4114319, 4116429, 4118531]),
    ("v8_rb_test_15", "burned-test", "v8.1 roundabout fresh test (15x3)", [
        4210113, 4212217, 4214319, 4216429, 4218531, 4220643, 4222757, 4224863,
        4226979, 4229091, 4231203, 4233317, 4235429, 4237541, 4239657,
    ]),
    ("v8_rb_24h_3", "burned-test", "v8.1 roundabout fresh 24 h test (3)", [4310113, 4312217, 4314319]),
    ("v81_stress_test_10", "burned-test", "v8.1 roundabout stress fresh test (10)", [
        5110113, 5112217, 5114319, 5116429, 5118531, 5120643, 5122757, 5124863, 5126979, 5129091,
    ]),
    ("v9_rb_val_5", "validation", "v9 extra roundabout validation (5)", [6110113, 6112217, 6114319, 6116429, 6118531]),
    ("v9_rb_test_15", "burned-test", "v9 roundabout fresh 1 h test (15x3)", [
        6210113, 6212217, 6214319, 6216429, 6218531, 6220643, 6222757, 6224863,
        6226979, 6229091, 6231203, 6233317, 6235429, 6237541, 6239657,
    ]),
    ("v9_rb_24h_5", "burned-test", "v9 roundabout fresh 24 h test (5)", [6310113, 6312217, 6314319, 6316429, 6318531]),
    ("v9_stress_test_15", "reserved-unused", "v9 roundabout stress (unused: 1.1x-1.4x collapsed in val)", [
        6410113, 6412217, 6414319, 6416429, 6418531, 6420643, 6422757, 6424863,
        6426979, 6429091, 6431203, 6433317, 6435429, 6437541, 6439657,
    ]),
]

SEED_TO_SPLIT: dict[int, tuple[str, str]] = {}
for _set_name, _split, _purpose, _seeds in SEED_SETS:
    for _sd in _seeds:
        SEED_TO_SPLIT[_sd] = (_split, _set_name)


def sanitize_text(txt: str) -> str:
    txt = txt.replace("D:\\Traffic_Management\\", "./").replace("D:\\Traffic_Management", ".")
    txt = txt.replace("D:/Traffic_Management/", "./").replace("D:/Traffic_Management", ".")
    txt = re.sub(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", "<local-user>", txt)
    txt = re.sub(r"[A-Za-z]:/Users/[^\\/\s\"']+", "<local-user>", txt)
    txt = re.sub(r"/Users/[^/\s\"']+", "<local-user>", txt)
    txt = re.sub(r"C:\\Program Files[^\s\"']+", "<program-files>", txt)
    # Neutralise any accidental email except placeholder
    txt = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<redacted-email>", txt)
    return txt


def copy_sanitized_text(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_text(encoding="utf-8", errors="replace")
    dst.write_text(sanitize_text(raw), encoding="utf-8")


def _font(size: int, bold: bool = False):
    for p in [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _mono(size: int):
    for p in [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return _font(size, bold=True)


def build_cover(claims: dict[str, Any]) -> None:
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (11, 11, 12))
    draw = ImageDraw.Draw(img)
    for gx in range(0, W, 60):
        draw.line([(gx, 0), (gx, H)], fill=(19, 19, 22), width=1)
    for gy in range(0, H, 60):
        draw.line([(0, gy), (W, gy)], fill=(19, 19, 22), width=1)

    # Brand mark + title
    draw.rounded_rectangle([56, 48, 88, 80], radius=7, fill=(19, 19, 21), outline=(50, 50, 56), width=2)
    draw.line([(64, 64), (80, 64)], fill=(138, 138, 144), width=2)
    draw.line([(72, 56), (72, 72)], fill=(138, 138, 144), width=2)
    draw.ellipse([68, 60, 76, 68], fill=(255, 106, 26))
    draw.text((102, 49), "GridSmith-Bench v1", font=_font(24, True), fill=(242, 242, 240))
    draw.rounded_rectangle([946, 48, 1144, 82], radius=6, fill=(24, 24, 28), outline=(50, 50, 56), width=1)
    draw.text((966, 55), "SUMO BENCHMARK", font=_mono(15), fill=(161, 161, 166))

    draw.text((56, 114), "Simulated traffic signal benchmark.", font=_font(50, True), fill=(242, 242, 240))
    draw.text((56, 184), "Real Chandigarh OSM road geometry. Synthetic SUMO demand (not real counts).", font=_font(21, False), fill=(161, 161, 166))

    rb24 = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    x24 = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    r1_aud = claims["roundabout_v81_audit"]["total_phase_changes_checked"]
    r2_aud = claims["roundabout_v9_audit"]["total_phase_changes_checked"]
    e4_aud = claims["rl_study"]["by_the_numbers"]["phase_changes_raw_audited_v7_e4"]
    r3_aud = 32079  # v5 Round 3 raw TLS transition audit (matches safety_audit.csv)
    tot_m = (r1_aud + r2_aud + e4_aud + r3_aud) / 1e6

    cards = [
        (56, f"{rb24['pct_change']:.1f}%", (255, 106, 26), "Roundabouts (24 h, v8.1)", f"FT {rb24['ft_s']:.2f} s vs OAC {rb24['adaptive_s']:.2f} s"),
        (425, "0", (242, 242, 240), "Safety violations", f"{tot_m:.2f}M audited changes"),
        (794, f"{x24['pct_change']:.1f}%", (255, 106, 26), "Crossings (24 h, Safe mode)", f"FT {x24['dr_ft_s']:.2f} s vs OAC {x24['adaptive_s']:.2f} s"),
    ]
    for cx, big, col, title, sub in cards:
        draw.rounded_rectangle([cx, 256, cx + 350, 412], radius=12, fill=(19, 19, 21), outline=(35, 35, 38), width=2)
        draw.text((cx + 28, 280), big, font=_mono(46), fill=col)
        draw.text((cx + 28, 344), title, font=_font(18, True), fill=(242, 242, 240))
        draw.text((cx + 28, 374), sub, font=_font(16, False), fill=(161, 161, 166))

    # Dual roundabout motif: grey (tuned fixed-time) vs orange (GridSmith OAC)
    for px, col, lbl in [(310, (138, 138, 144), "Tuned fixed-time"), (890, (255, 106, 26), "GridSmith OAC")]:
        draw.ellipse([px - 170, 456, px + 170, 520], outline=(40, 40, 46), width=8)
        draw.ellipse([px - 150, 462, px + 150, 514], outline=col, width=2)
        draw.text((px - 68, 476), lbl, font=_font(17, True), fill=(242, 242, 240) if col[0] > 200 else (161, 161, 166))

    draw.line([(56, 548), (W - 56, 548)], fill=(35, 35, 38), width=1)
    draw.text((56, 558), CLAIM_LABEL_EXACT, font=_font(14, False), fill=(161, 161, 166))
    draw.text((56, 580), "Roundabout trip files: pre-fix v5 (results table includes v8.1)  |  data-v1.10", font=_font(14, False), fill=(255, 106, 26))
    draw.text((56, 602), "Built by Rehaan Khan | Dataset: ODbL-1.0 | Code: MIT | github.com/CognitoServe/GridSmith", font=_font(13, False), fill=(113, 113, 122))
    img.save(REL / "cover_1200x630.png", optimize=True)


def build_networks() -> None:
    nd = REL / "networks"
    for fn in [
        "chandigarh_3x2.net.xml", "chandigarh_3x2.tll.xml", "chandigarh_3x2.edg.xml",
        "chandigarh_3x2.nod.xml", "chandigarh_3x2_meta.json", "chandigarh_3x2_uniform.sumocfg",
    ]:
        copy_sanitized_text(ROOT / "network" / "chandigarh_3x2" / fn, nd / "chandigarh_3x2" / fn)
    copy_sanitized_text(ROOT / "config" / "chandigarh_3x2.toml", nd / "chandigarh_3x2" / "chandigarh_3x2.toml")

    for fn in [
        "chandigarh_rb6.net.xml", "chandigarh_rb6.con.xml", "chandigarh_rb6.edg.xml",
        "chandigarh_rb6.nod.xml", "chandigarh_rb6_meta.json",
    ]:
        copy_sanitized_text(ROOT / "network" / "chandigarh_rb6" / fn, nd / "chandigarh_rb6" / fn)
    copy_sanitized_text(ROOT / "config" / "chandigarh_rb6.toml", nd / "chandigarh_rb6" / "chandigarh_rb6.toml")

    (nd / "ATTRIBUTION.md").write_text(f"""# Network Attribution

> {DISCLAIMER}

## OpenStreetMap Source Data
- **Source:** © OpenStreetMap contributors, licensed under the **Open Database License (ODbL 1.0)** (https://opendatacommons.org/licenses/odbl/).
- **Region:** 6 connected junctions in Chandigarh, India along **Dakshin Marg** (`D1–D3`) and **Udyog Path** (`U1–U3`), crossing Sarovar Path, Sukhna Path, and Chandi Path (Sector 33 area).
- **What was derived:**
  1. `chandigarh_3x2/`: simplified 4-arm left-hand signalised crossings placed at real OSM coordinates with `200 m` outer stub approaches, `3` lanes/direction on Dakshin Marg, `2` lanes/direction on Udyog Path and cross paths, built via Eclipse SUMO `netconvert 1.29.0`.
  2. `chandigarh_rb6/`: 6 left-hand signalised roundabouts placed at the same real OSM junction coordinates using real OSM ring radii (`~33.2–43.5 m`), `3` circulating lanes, entry-only signals, and give-way priority merges (`roundabouts.guess=false`).
- **Simplifications / assumptions:** speed limits (`50 km/h` arterials, `40 km/h` cross paths), missing lane tags filled where OSM omitted them, pedestrian crossings not modelled. No real signal timing logs were extracted from OSM.
""", encoding="utf-8")


def build_demand() -> None:
    dd = REL / "demand"
    dd.mkdir(parents=True, exist_ok=True)
    for fn in ("generate_chandigarh_3x2.py", "generate_rb6.py", "generate_v7_demand.py"):
        copy_sanitized_text(ROOT / "demand" / fn, dd / fn)

    c3 = tomllib.loads((ROOT / "config" / "chandigarh_3x2.toml").read_text(encoding="utf-8"))
    rb = tomllib.loads((ROOT / "config" / "chandigarh_rb6.toml").read_text(encoding="utf-8"))
    spec = {
        "disclaimer": DISCLAIMER,
        "lane_based_only": True,
        "turn_probs": c3["demand"]["turn_probs"],
        "vehicle_mix": c3["demand"]["vehicle_mix"],
        "crossings_3x2_scenarios_vph_per_entry": c3["demand"]["scenarios"],
        "roundabouts_6_scenarios_vph_per_entry": rb["demand"]["scenarios"],
        "day_24h_profile_rb6": [
            {"hours": [0, 6], "art_nw_vph": 120, "art_se_vph": 120, "cross_vph": 40},
            {"hours": [6, 7], "art_nw_vph": 450, "art_se_vph": 260, "cross_vph": 110},
            {"hours": [7, 10], "art_nw_vph": 990, "art_se_vph": 360, "cross_vph": 198},
            {"hours": [10, 16], "art_nw_vph": 270, "art_se_vph": 270, "cross_vph": 79},
            {"hours": [16, 17], "art_nw_vph": 290, "art_se_vph": 560, "cross_vph": 120},
            {"hours": [17, 20], "art_nw_vph": 360, "art_se_vph": 990, "cross_vph": 198},
            {"hours": [20, 22], "art_nw_vph": 260, "art_se_vph": 320, "cross_vph": 90},
            {"hours": [22, 24], "art_nw_vph": 140, "art_se_vph": 140, "cross_vph": 45},
        ],
        "warmup_s_1h_runs": 300,
        "measure_s_1h_runs": 3600,
        "stress_multipliers_note": "All multipliers (0.50-0.90 crossings; 1.0x-1.5x roundabouts) are ASSUMED simulation settings.",
    }
    (dd / "demand_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    (dd / "SCENARIOS.md").write_text(f"""# Traffic Demand & Scenarios

> {DISCLAIMER}

All scenarios use **lane-based SUMO** (`--lateral-resolution 0`, no sublane filtering). Vehicle-type mix: **cars 55%, two-wheelers 30%, autos 5%, buses 5%, trucks 5%** (exact kinematics in `demand_spec.json`). Turn probabilities: **70% straight, 15% left, 15% right**.

| Network | Scenario | Arterial NW (veh/h/entry) | Arterial SE (veh/h/entry) | Cross Arm (veh/h/entry) | Assumption |
|---|---|---:|---:|---:|---|
| 4-way crossings (`3×2`) | Morning | 825 | 300 | 165 | Heavy NW (`scale = 0.75`, locked pre-AI) |
| 4-way crossings (`3×2`) | Evening | 300 | 825 | 165 | Mirror of morning |
| 4-way crossings (`3×2`) | Off-peak | 225 | 225 | 66 | 40% of peak total |
| Roundabouts (`6`) | Morning | 990 | 360 | 198 | Heavy NW (`scale = 0.90`, locked pre-tuning) |
| Roundabouts (`6`) | Evening | 360 | 990 | 198 | Mirror of morning |
| Roundabouts (`6`) | Off-peak | 270 | 270 | 79 | 40% of peak total |

- **1 h runs:** `300 s` warm-up + `3,600 s` measured (`total_s = 3,900 s`).
- **24 h runs:** `0..86,400 s` continuous simulated day (`warmup_s = 0.0`, `total_s = 86,400.0`).
- **Generators included:** `generate_chandigarh_3x2.py`, `generate_rb6.py`, `generate_v7_demand.py`.
""", encoding="utf-8")


def build_controllers(claims: dict[str, Any]) -> None:
    cd = REL / "controllers"
    cd.mkdir(parents=True, exist_ok=True)
    ft_old_rb = json.loads((ROOT / "results" / "v5_roundabouts" / "part2" / "current_style_ft_plans.json").read_text(encoding="utf-8"))
    ft_new_rb = json.loads((ROOT / "results" / "v5_roundabouts" / "round3" / "ft_retuned_30_120_plans.json").read_text(encoding="utf-8"))
    v81_rb = json.loads((ROOT / "results" / "v81_roundabouts" / "bb_opt_v81_params.json").read_text(encoding="utf-8"))
    v9_rb = json.loads((ROOT / "results" / "v9_roundabouts" / "frozen_v9_configs.json").read_text(encoding="utf-8"))
    v5_rb = json.loads((ROOT / "results" / "v5_roundabouts" / "part2b" / "bb_opt_widened_params.json").read_text(encoding="utf-8"))
    x_ft = json.loads((ROOT / "results" / "v6_round5" / "dr_ft_best_val_plans.json").read_text(encoding="utf-8"))
    x_oac = json.loads((ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json").read_text(encoding="utf-8"))

    ctrls = {
        "crossings_dr_ft.json": {
            "display_name": "Tuned fixed-time plan (crossings)",
            "internal_id": "dr_ft",
            "network": "chandigarh_3x2",
            "version": "v6-parity",
            "known_issue": "",
            "description": "Dual-ring fixed-time plan using the same concurrent lead-lag movement pairs and hard safety rules as adaptive control, tuned on validation seeds with equal budget (324 evals/scenario).",
            "params": x_ft,
        },
        "crossings_oac.json": {
            "display_name": "GridSmith OAC (crossings)",
            "internal_id": "bb_opt_coord_actuated",
            "network": "chandigarh_3x2",
            "version": "v1-capsemantics",
            "known_issue": "v1-capsemantics: pre-step elapsed>=cap check makes configured green caps effectively 1 s longer than stated (0 safety violations; est. 0.5-1.5% delay effect, not re-measured).",
            "description": "Black-box-optimised coordinated actuated dual-ring controller (not RL). Supports optA_only default recall and Safe mode (optA_m6_180, adding a 180 s low-volume backstop green).",
            "params": x_oac,
        },
        "crossings_default_actuated.json": {
            "display_name": "Default actuated (crossings, untuned reference)",
            "internal_id": "default_actuated",
            "network": "chandigarh_3x2",
            "version": "v1-capsemantics",
            "known_issue": "v1-capsemantics: pre-step elapsed>=cap check makes configured green caps effectively 1 s longer than stated.",
            "description": "Untuned actuated dual-ring reference baseline with default extension and gap settings.",
            "params": {"green_extension_s": 2.0, "max_gap_s": 3.0, "min_green_s": 8, "max_green_s": 60, "yellow_s": 4, "all_red_s": 2, "spillback_threshold": 0.80, "recall_mode": "accounting", "accounting_timeout_s": 60},
        },
        "crossings_rl_ppo_settings.json": {
            "display_name": "GridSmith-RL (crossings, experimental)",
            "internal_id": "shared_stage_d_3seed / rl_randmix",
            "network": "chandigarh_3x2",
            "version": "v1-capsemantics",
            "known_issue": "v1-capsemantics: runs atop ActuatedGridController whose configured green caps are effectively 1 s longer than stated.",
            "description": "Parameter-shared PPO policy (104-D -> 16-D) outputting cycle-level adjustments atop the 1 s actuated dual-ring kernel. Trained across 3 seeds; outperformed by GridSmith OAC.",
            "params": claims["rl_study"]["e1_formulation"]["crossings_shared_ppo"],
        },
        "roundabouts_ft_best_val.json": {
            "display_name": "Tuned fixed-time plan (roundabouts)",
            "internal_id": "ft_best_val",
            "network": "chandigarh_rb6",
            "version": "v5-best-val",
            "known_issue": "",
            "description": "Best validation fixed-time roundabout plan: current_style_ft (90 s cycle) for morning/evening and ft_retuned_30_120 (34 s cycle) for off-peak.",
            "params": {"morning": ft_old_rb["morning"], "evening": ft_old_rb["evening"], "offpeak": ft_new_rb["offpeak"]},
        },
        "roundabouts_oac_v5_defective.json": {
            "display_name": "GridSmith OAC (roundabouts, pre-fix v5 reference)",
            "internal_id": "bb_opt_widened",
            "network": "chandigarh_rb6",
            "version": "v5-pre-fix",
            "known_issue": "DEFECTIVE: pre-step elapsed>=cap added +1 s per phase (+2 s/cycle), empty-entry skipping staggered opposite pairs, off-peak search skipped cycles <55 s, and warmup drifted phase alignment.",
            "description": "Kept solely for historical reproducibility and comparison with fixed v8.1/v9. Never used for current claims.",
            "params": v5_rb,
        },
        "roundabouts_oac_v81.json": {
            "display_name": "GridSmith OAC (roundabouts, v8.1 headline)",
            "internal_id": "bb_opt_v81",
            "network": "chandigarh_rb6",
            "version": "v8.1",
            "known_issue": "",
            "description": "Fixed exact N-second green caps, optional synchronised opposite pairs, rest-in-main alignment, Rule 12 cross-road fairness guard (60 s), 0.000 s equivalence test across 30/30 val runs.",
            "params": v81_rb,
        },
        "roundabouts_oac_v9.json": {
            "display_name": "GridSmith OAC (roundabouts, v9 Round 2 — not promoted)",
            "internal_id": "bb_opt_v9",
            "network": "chandigarh_rb6",
            "version": "v9",
            "known_issue": "Did not beat v8.1 on fresh seeds (24 h: 27.02 s vs 26.95 s; morning: 41.74 s vs 39.38 s, 1/15 collapsed on seed 6216429; v8.1 also 1/15 collapsed).",
            "description": "Frozen Round 2 roundabout configs (morning: per-junction + upstream platoon lookahead; evening/off-peak: retained v8.1). Stored with SHA-256 hash.",
            "params": v9_rb,
        },
        "roundabouts_default_actuated.json": {
            "display_name": "Default actuated (roundabouts, untuned reference)",
            "internal_id": "default_actuated",
            "network": "chandigarh_rb6",
            "version": "v5-untuned",
            "known_issue": "Untuned reference only; collapsed severely without tuning (321.13 s over 24 h in v5).",
            "description": "Untuned entry-actuated roundabout controller using default extension/gap parameters.",
            "params": {"green_extension_s": 2.0, "max_gap_s": 3.0, "min_green_s": 8, "max_green_s": 60, "yellow_s": 4, "all_red_s": 2, "ring_full_threshold": 0.80, "cross_fairness_wait_s": 60.0},
        },
        "roundabouts_rl_residual_settings.json": {
            "display_name": "GridSmith-RL (roundabouts, experimental residual PPO)",
            "internal_id": "residual_ppo_3seed",
            "network": "chandigarh_rb6",
            "version": "v5-pre-fix-base",
            "known_issue": "Trained as residual policy around pre-fix v5 bb_opt_widened_params.json (before v8.1 cap/stagger fixes).",
            "description": "Parameter-shared residual PPO policy (62-D -> 12-D) across 6 roundabouts.",
            "params": claims["rl_study"]["e1_formulation"]["roundabouts_residual_widened_ppo"],
        },
    }
    rows = []
    for fname, obj in ctrls.items():
        (cd / fname).write_text(sanitize_text(json.dumps(obj, indent=2)), encoding="utf-8")
        rows.append(f"| `{fname}` | {obj['display_name']} | `{obj['network']}` | `{obj['version']}` | {obj['known_issue'] or 'None'} |")
    (cd / "INDEX.md").write_text(
        f"# Controllers\n\n> {DISCLAIMER}\n\n| File | Display Name | Network | Version | Known Issue |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )


def _split_for(seed_val: Any, default: str = "") -> str:
    try:
        si = int(float(seed_val))
    except Exception:
        return default
    if si in SEED_TO_SPLIT:
        return SEED_TO_SPLIT[si][0]
    return default


def _ctrl_meta(network: str, ctrl: str, source_tag: str) -> tuple[str, str]:
    """Return (controller_version, known_issue) honestly without inventing values."""
    cl = str(ctrl).lower()
    if network == "chandigarh_rb6":
        if "v9" in cl:
            return "v9", ""
        if "v81" in cl:
            return "v8.1", ""
        if "widened" in cl or "bb_opt_rb6" in cl or "bb_opt_coord_actuated" in cl or "residual" in cl:
            return "v5-pre-fix", "v5_roundabout_plus1s_cap_and_stagger_bug"
        if "ft" in cl:
            return "v5-ft" if source_tag != "v9" else "v5-ft (v9 eval)", ""
        if "default_actuated" in cl:
            return "v5-untuned", "untuned_reference"
        return "", ""
    # chandigarh_3x2 crossings
    if "dr_ft" in cl or "old_ft" in cl or "ft_best" in cl or "fair_coord" in cl:
        return "v6-parity" if "dr_ft" in cl else "v4-ft", ""
    if any(k in cl for k in ("bb_opt", "actuated", "shared_stage_d", "rl_randmix", "outage")):
        return "v1-capsemantics", "v1-capsemantics: caps effectively +1s (est 0.5-1.5%, not re-measured)"
    return "", ""


def build_results(claims: dict[str, Any]) -> dict[str, int]:
    rd = REL / "results"
    rd.mkdir(parents=True, exist_ok=True)
    # 1. Exact copy of claims.json (sanitized)
    copy_sanitized_text(CLAIMS_PATH, rd / "claims.json")
    (rd / "rl_study_summary.json").write_text(
        sanitize_text(json.dumps(claims["rl_study"], indent=2)), encoding="utf-8"
    )

    # 2. seed_registry.csv
    s_rows = []
    for set_name, split, purpose, seeds in SEED_SETS:
        for s in seeds:
            s_rows.append({"seed": s, "seed_set": set_name, "seed_split": split, "purpose": purpose})
    pd.DataFrame(s_rows).to_csv(rd / "seed_registry.csv", index=False)

    # 3. runs.csv (unified one row per run across benchmark CSVs)
    runs: list[dict[str, Any]] = []
    rid = 0

    def _is_missing(x: Any) -> bool:
        if x is None:
            return True
        if isinstance(x, str) and x.strip().lower() in ("", "nan", "none"):
            return True
        try:
            return bool(pd.isna(x))
        except Exception:
            return False

    def add_row(
        network: str, scenario: str, controller: str, seed: Any, test_round: str,
        demand_mult: Any, duration_s: Any, bl_s: Any, avg_w: Any, tput: Any,
        stuck: Any, tel: Any, colli: Any, collapsed: Any, viol: Any = 0,
        source_tag: str = "", seed_split_override: str = "",
    ) -> None:
        nonlocal rid
        rid += 1
        cver, kiss = _ctrl_meta(network, controller, source_tag)
        s_val = "" if _is_missing(seed) else int(float(seed))
        sp = seed_split_override or _split_for(seed, "")
        t_i = 0 if _is_missing(tel) else int(float(tel))
        c_i = 0 if _is_missing(colli) else int(float(colli))
        v_i = 0 if _is_missing(viol) else int(float(viol))
        col_b: Any = ""
        if isinstance(collapsed, bool):
            col_b = collapsed
        elif isinstance(collapsed, str) and collapsed.strip().lower() in ("true", "false"):
            col_b = collapsed.strip().lower() == "true"
        elif not _is_missing(collapsed):
            col_b = bool(int(float(collapsed)))
        bad_ev = t_i + c_i + v_i + (1 if col_b is True else 0)
        runs.append({
            "run_id": f"gsb_{rid:05d}",
            "network": network,
            "scenario": scenario,
            "controller": controller,
            "controller_version": cver,
            "seed": s_val,
            "seed_split": sp,
            "test_round": test_round,
            "demand_multiplier": "" if _is_missing(demand_mult) else demand_mult,
            "duration_s": duration_s,
            "backlog_inclusive_delay_s": "" if _is_missing(bl_s) else round(float(bl_s), 4),
            "avg_wait_s": "" if _is_missing(avg_w) else round(float(avg_w), 4),
            "throughput": "" if _is_missing(tput) else round(float(tput), 2),
            "stuck": "" if _is_missing(stuck) else int(float(stuck)),
            "teleports": t_i,
            "collisions": c_i,
            "collapsed": col_b,
            "bad_events": bad_ev,
            "known_issue": kiss,
        })

    # Stage 4 crossings (chandigarh_3x2)
    df = pd.read_csv(ROOT / "results/chandigarh_3x2/stage4/stage4_final_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_3x2", f"{r['suite']}_{r['scenario']}", r["controller"], r["seed"],
                "stage4_v4", 1.0, 3600, r["backlog_incl_delay_s"], r["avg_waiting_time_s"],
                r["throughput_per_hour"], r["unfinished_count"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "stage4")

    # Round 4 crossings (1h + 24h)
    df = pd.read_csv(ROOT / "results/v4_crossing_r4/part2_all_runs.csv")
    for _, r in df.iterrows():
        ctrl_nm = f"{r['controller']}_{r['safety_mode']}"
        add_row("chandigarh_3x2", str(r["cond"]), ctrl_nm, r["seed"],
                "r4_crossings", 1.0, 3600, r["bl_delay_s"], r["avg_waiting_time_s"],
                r["throughput_per_hour"], r["unfinished_count"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "r4")
    df = pd.read_csv(ROOT / "results/v4_crossing_r4/part2_24h_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_3x2", "24h_day", f"{r['controller']}_{r['safety_mode']}", r["seed"],
                "r4_crossings_24h", 1.0, 86400, r["bl_delay_s"], r["avg_wait_s"],
                r["veh_completed"], "", r["teleports"], r["collisions"], False, r["safety_violations"], "r4")

    # Round 5 parity crossings (1h + 24h)
    df = pd.read_csv(ROOT / "results/v6_round5/dr_ft_parity_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_3x2", str(r["tag"]), f"{r['controller']}_{r['safety_mode']}", r["seed"],
                "v6_parity", 1.0, 3600, r["bl_delay_s"], r["avg_wait_s"],
                "", "", r["teleports"], r["collisions"], r["collapsed"], r["safety_violations"], "v6")
    df = pd.read_csv(ROOT / "results/v6_round5/dr_ft_parity_24h.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_3x2", "24h_day", f"{r['controller']}_{r['safety_mode']}", r["seed"],
                "v6_parity_24h", 1.0, 86400, r["bl_delay_s"], r["avg_wait_s"],
                "", "", r["teleports"], r["collisions"], False, r["safety_violations"], "v6")

    # v7 RL E4 unseen demand (1h + 24h)
    df = pd.read_csv(ROOT / "results/v7_rl/e4_generalisation/e4_heldout_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_3x2", str(r["pattern"]), r["controller"], r["seed"],
                "v7_e4_unseen", "", 3600, r["bl_delay_s"], r["avg_wait_s"],
                r["throughput"], r["undeparted"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "v7")
    df = pd.read_csv(ROOT / "results/v7_rl/e4_generalisation/e4_heldout_24h_runs.csv")
    for _, r in df.iterrows():
        pat = "heldout_24h_unseen" if pd.isna(r["pattern"]) else str(r["pattern"])
        add_row("chandigarh_3x2", pat, r["controller"], r["seed"],
                "v7_e4_unseen_24h", "", 86400, r["bl_delay_s"], r["avg_wait_s"],
                r["throughput"], r["undeparted"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "v7")

    # v5 roundabouts (gate_a2, partC, round3 1h + 24h)
    df = pd.read_csv(ROOT / "results/v5_roundabouts/part2/gate_a2/gate_a2_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", str(r["scenario"]), r["controller"], r["seed"],
                "v5_gate_a2", 1.0, 3600, r["bl_delay_s"], r["avg_waiting_time_s"],
                r["throughput_per_hour"], r["unfinished_count"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "v5")
    df = pd.read_csv(ROOT / "results/v5_roundabouts/round3/part4_all_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", str(r["cond"]), r["controller"], r["seed"],
                "v5_round3", 1.0, 3600, r["bl_delay_s"], r["avg_waiting_time_s"],
                r["throughput_per_hour"], r["unfinished_count"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "v5")
    df = pd.read_csv(ROOT / "results/v5_roundabouts/round3/part4_24h_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", "24h_day", r["controller"], r["seed"],
                "v5_round3_24h", 1.0, 86400, r["bl_delay_s"], r["avg_wait_s"],
                r["veh_completed"], "", r["teleports"], r["collisions"], False, r["safety_violations"], "v5")

    # v8.1 roundabouts (val10, stress_val, fresh 1h, fresh 24h, fresh stress)
    df = pd.read_csv(ROOT / "results/v81_roundabouts/bb_opt_v81_10val.csv")
    for _, r in df.iterrows():
        parts = str(r["tag"]).split("_")
        add_row("chandigarh_rb6", parts[-1], "bb_opt_v81" if "ad" in parts[1] else "ft_best_val",
                r["seed"], "v81_val10", 1.0, 3600, r["bl"], r["wait"],
                "", "", r["tel"], r["collis"], r["col"], r["viol"], "v81")
    df = pd.read_csv(ROOT / "results/v81_roundabouts/stress_val_runs.csv")
    for _, r in df.iterrows():
        parts = str(r["tag"]).split("_")
        mult = float(parts[-1].replace("x", ""))
        add_row("chandigarh_rb6", f"stress_{parts[-1]}_morning", "bb_opt_v81" if "ad" in parts[1] else "ft_best_val",
                r["seed"], "v81_stress_val", mult, 3600, r["bl"], r["wait"],
                "", "", r["tel"], r["collis"], r["col"], r["viol"], "v81")
    df = pd.read_csv(ROOT / "results/v81_roundabouts/fresh_test_all_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", str(r["cond"]), r["controller"], r["seed"],
                "round1_v81", 1.0, 3600, r["bl_delay_s"], r["avg_waiting_time_s"],
                r["throughput_per_hour"], r["unfinished_count"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "v81")
    df = pd.read_csv(ROOT / "results/v81_roundabouts/fresh_test_24h_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", "24h_day", r["controller"], r["seed"],
                "round1_v81_24h", 1.0, 86400, r["bl_delay_s"], r["avg_wait_s"],
                r["veh_completed"], "", r["teleports"], r["collisions"], False, r["safety_violations"], "v81")
    df = pd.read_csv(ROOT / "results/v81_roundabouts/fresh_test_stress_runs.csv")
    for _, r in df.iterrows():
        m = re.search(r"(\d+\.\d+)x", str(r["cond"]))
        mult = float(m.group(1)) if m else ""
        add_row("chandigarh_rb6", str(r["cond"]), r["controller"], r["seed"],
                "round1_v81_stress", mult, 3600, r["bl_delay_s"], r["avg_waiting_time_s"],
                r["throughput_per_hour"], r["unfinished_count"], r["teleports"], r["collisions"],
                r["collapsed"], r["safety_violations"], "v81")

    # v9 roundabouts (step D sweep val + fresh 1h + fresh 24h)
    df = pd.read_csv(ROOT / "results/v9_roundabouts/step_d_sweep_runs.csv")
    for _, r in df.iterrows():
        parts = str(r["tag"]).split("_")
        mult = float(parts[-1].replace("x", ""))
        add_row("chandigarh_rb6", f"stress_{parts[-1]}_morning", "bb_opt_v9" if parts[1] == "ad" else "ft_best_val_v9",
                r["seed"], "v9_step_d_val", mult, 3600, r["bl"], "",
                "", "", r["tel"], r["collis"], r["col"], r["viol"], "v9")
    df = pd.read_csv(ROOT / "results/v9_roundabouts/fresh_test_1h_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", f"normal_{r['cond']}", r["ctrl"], r["seed"],
                "round2_v9", 1.0, 3600, r["bl_delay_s"], r["avg_wait_s"],
                "", "", r["teleports"], r["collisions"], r["collapsed"], r["safety_violations"], "v9")
    df = pd.read_csv(ROOT / "results/v9_roundabouts/fresh_test_24h_runs.csv")
    for _, r in df.iterrows():
        add_row("chandigarh_rb6", "24h_day", r["ctrl"], r["seed"],
                "round2_v9_24h", 1.0, 86400, r["bl_delay_s"], r["avg_wait_s"],
                "", "", r["teleports"], r["collisions"], r["collapsed"], r["safety_violations"], "v9")

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(rd / "runs.csv", index=False)

    # 4. paired_comparisons.csv (strictly from claims.json, CI blank when n < 10!)
    p_rows: list[dict[str, Any]] = []

    def add_cmp(cid: str, network: str, label: str, baseline: str, candidate: str,
                n: int, base_s: float, cand_s: float, pct: float,
                ci: list[float] | None, wins: str, bad: int, verdict: str) -> None:
        show_ci = (n >= 10 and ci is not None and len(ci) == 2)
        p_rows.append({
            "comparison_id": cid,
            "network": network,
            "label": label,
            "baseline": baseline,
            "candidate": candidate,
            "n": n,
            "baseline_mean_s": round(float(base_s), 4),
            "candidate_mean_s": round(float(cand_s), 4),
            "mean_delta_s": round(float(cand_s - base_s), 4),
            "pct_change": round(float(pct), 2),
            "ci95_lo_s": round(float(ci[0]), 4) if show_ci else "",
            "ci95_hi_s": round(float(ci[1]), 4) if show_ci else "",
            "wins": wins,
            "bad_events": bad,
            "verdict": verdict,
        })

    for i, r in enumerate(claims["crossings_table"], 1):
        m = re.search(r"n=(\d+)", r["label"])
        n = int(m.group(1)) if m else 0
        add_cmp(f"cross_{i}", "chandigarh_3x2", r["label"], "dr_ft", "bb_opt_coord_actuated",
                n, r["dr_ft_s"], r["adaptive_s"], r["pct_change"], r.get("ci95_s"), r["wins"], r["bad"], r["verdict"])

    for i, s in enumerate(claims["demand_sweep"], 1):
        add_cmp(f"cross_sweep_{i}", "chandigarh_3x2", f"Demand sweep scale={s['scale']:.2f} (morning)",
                "dr_ft", "bb_opt_coord_actuated_m6_180", 10, s["dr_ft_bl_s"], s["adaptive_m6_180_bl_s"],
                s["pct_change"], s.get("ci95_s"), s["wins"], s["bad"], s["verdict"])

    for i, r in enumerate(claims["roundabouts_table"], 1):
        m = re.search(r"n=(\d+)", r["label"])
        n = int(m.group(1)) if m else 0
        add_cmp(f"rb_r1_{i}", "chandigarh_rb6", r["label"], "ft_best_val", "bb_opt_v81",
                n, r["ft_s"], r["adaptive_s"], r["pct_change"], r.get("ci95_s"), r["wins"], r["bad"], r["verdict"])

    r2c = claims["roundabout_test_rounds"]["round2_v81_check"]
    add_cmp("rb_r2_check_v81", "chandigarh_rb6", r2c["label"], "ft_best_val_v9", "bb_opt_v81_ref",
            5, r2c["ft_s"], r2c["v81_s"], r2c["pct_change"], None, "5/5", 0, "check (not pooled)")
    r2 = claims["roundabout_test_rounds"]["rounds"][1]
    add_cmp("rb_r2_v9_24h", "chandigarh_rb6", "Round 2 (v9, 24 h, n=5)", "ft_best_val_v9", "bb_opt_v9",
            5, r2["day_24h_ft_s"], r2["day_24h_ad_s"], r2["day_24h_pct_change"], None, "5/5", 0, "equal / worse (not promoted)")
    add_cmp("rb_r2_v9_morning", "chandigarh_rb6", "Round 2 (v9, morning, n=15)", "ft_best_val_v9", "bb_opt_v9",
            15, r2["morning_ft_s"], r2["morning_ad_s"], r2["morning_pct_change"], r2["morning_ci95_s"], r2["morning_wins"], 1, r2["morning_verdict"])

    # RL E4 overall 60 x 1 h comparisons
    ov = claims["rl_study"]["e4_generalisation"]["overall_60_1h_rl_vs"]
    for ref_key in ("bb_opt_mix", "dr_ft_mix", "dr_ft_nom", "bb_opt_nom"):
        x = ov[ref_key]
        add_cmp(f"rl_e4_60_{ref_key}", "chandigarh_3x2", f"RL E4 unseen 60x1h vs {ref_key}",
                ref_key, "rl_randmix_3seed", int(x["n"]), x["ref_mean_s"], x["rl_mean_s"],
                x["pct_change"], x["ci95_s"], x["wins_rl"], int(x["bad_rl"]), x["verdict"])

    pd.DataFrame(p_rows).to_csv(rd / "paired_comparisons.csv", index=False)

    # 5. safety_audit.csv
    a_v81 = claims["roundabout_v81_audit"]
    a_v9 = claims["roundabout_v9_audit"]
    a_e4 = json.loads((ROOT / "results/v7_rl/e4_generalisation/e4_raw_safety_audit.json").read_text(encoding="utf-8"))
    a_s4 = json.loads((ROOT / "results/chandigarh_3x2/stage4/stage4_xml_audit.json").read_text(encoding="utf-8"))
    aud_rows = [
        {"batch": "v5_round3_roundabouts", "network": "chandigarh_rb6", "audit_type": "raw_tls_transitions", "runs_audited": 9, "phase_changes_audited": 32079, "safety_violations": 0, "teleports": 0, "collisions": 0, "note": "Independent raw-SUMO audit of Round 3 transition fix"},
        {"batch": "v7_e4_unseen_crossings", "network": "chandigarh_3x2", "audit_type": "raw_tls_transitions", "runs_audited": a_e4["total_runs_audited"], "phase_changes_audited": a_e4["total_phase_changes_checked"], "safety_violations": a_e4["total_safety_violations"], "teleports": a_e4["total_teleports"], "collisions": a_e4["total_collisions"], "note": "Covers 8 controllers across 4 unseen 1h patterns + 24h day"},
        {"batch": "v81_roundabouts_round1", "network": "chandigarh_rb6", "audit_type": "raw_tls_transitions", "runs_audited": a_v81["total_runs_audited"], "phase_changes_audited": a_v81["total_phase_changes_checked"], "safety_violations": a_v81["total_safety_violations"], "teleports": a_v81["total_teleports"], "collisions": a_v81["total_collisions"], "note": "Covers 135 normal 1h + 9x24h + 40 stress 1h runs"},
        {"batch": "v9_roundabouts_round2", "network": "chandigarh_rb6", "audit_type": "raw_tls_transitions", "runs_audited": a_v9["total_runs_audited"], "phase_changes_audited": a_v9["total_phase_changes_checked"], "safety_violations": a_v9["total_safety_violations"], "teleports": a_v9["total_teleports"], "collisions": a_v9["total_collisions"], "note": "Covers 135 normal 1h + 15x24h runs"},
        {"batch": "chandigarh_3x2_stage4_xml", "network": "chandigarh_3x2", "audit_type": "xml_metric_recompute", "runs_audited": a_s4["n_checked"], "phase_changes_audited": "", "safety_violations": 0, "teleports": 0, "collisions": 0, "note": f"max|d_wait|={a_s4['max_abs_d_wait_s']} s across {a_s4['n_exact_match']}/{a_s4['n_checked']} tripinfo XMLs"},
    ]
    pd.DataFrame(aud_rows).to_csv(rd / "safety_audit.csv", index=False)

    # 6. Representative trips/ subset -> compressed csv.gz
    td = rd / "trips"
    td.mkdir(parents=True, exist_ok=True)
    trip_cols = ["id", "vType", "depart", "departDelay", "arrival", "duration", "routeLength", "waitingTime", "waitingCount", "timeLoss", "departLane", "arrivalLane"]
    n_trips_files = 0

    def xml_to_csvgz(src_xml: Path, dst_gz: Path) -> None:
        nonlocal n_trips_files
        with dst_gz.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gzb:
                import io
                with io.TextIOWrapper(gzb, encoding="utf-8", newline="") as gz:
                    w = csv.writer(gz)
                    w.writerow(trip_cols)
                    for tr in ET.parse(src_xml).getroot().findall("tripinfo"):
                        w.writerow([tr.attrib.get(c, "") for c in trip_cols])
        n_trips_files += 1

    # 3 seeds x 3 scenarios x 2 controllers (crossings stage4) = 18 files
    s4_dir = ROOT / "results" / "chandigarh_3x2" / "stage4" / "tripinfo"
    for sc in ("morning", "evening", "offpeak"):
        for sd in (910113, 912217, 914319):
            for ctrl in ("fair_coordinated_ft", "bb_opt_coord_actuated"):
                src = s4_dir / f"clean_{ctrl}_{sc}_s{sd}.xml"
                if src.exists():
                    xml_to_csvgz(src, td / f"crossings_{ctrl}_{sc}_s{sd}.csv.gz")

    # 6 roundabout tripinfo files from v5 gate_a2 (seed 1160113 = same seed as replay_left/right.rbz;
    # bb_opt_coord_actuated here carries the documented pre-fix v5 defect)
    rb_dir = ROOT / "results" / "v5_roundabouts" / "part2" / "gate_a2" / "tripinfo"
    for sc in ("morning", "evening", "offpeak"):
        for ctrl, dst_ctrl in (("current_style_ft", "current_style_ft"), ("bb_opt_coord_actuated", "v5prefix_bb_opt_coord_actuated")):
            src = rb_dir / f"{ctrl}_{sc}_s1160113.xml"
            if src.exists():
                xml_to_csvgz(src, td / f"roundabouts_{dst_ctrl}_{sc}_s1160113.csv.gz")

    (td / "README.md").write_text(f"""# Per-Vehicle Trip Data (`trips/`)

> {DISCLAIMER}

This folder ships **`{n_trips_files}` compressed `csv.gz` trip tables** converted from raw SUMO `tripinfo.xml` outputs (all readable directly with `pandas.read_csv(path)`):
- **4-way crossings (`18` files):** seeds `910113, 912217, 914319` × `morning, evening, offpeak` × `fair_coordinated_ft` & `bb_opt_coord_actuated` (from Stage 4; adaptive carries `v1-capsemantics`).
- **Signalised roundabouts (`6` files):** seed `1160113` (same seed as `replays/replay_left.rbz` and `replay_right.rbz`) × `morning, evening, offpeak` × `current_style_ft` & `v5prefix_bb_opt_coord_actuated` (from `v5_gate_a2`; adaptive carries the documented pre-fix `v5` defect — `v8.1`/`v9` did not retain raw tripinfo XMLs).

We intentionally do **not** bundle the full `5,686` raw tripinfo XML files (`5,843` total `.xml` under `results/`) in the core download. See `dataset_release/gridsmith-bench-raw/` in the GitHub repo ({REPO_URL}) for the optional raw-archive stub and regeneration instructions using `demand/generate_*.py` + SUMO `1.29.0`.
""", encoding="utf-8")

    return {"runs": len(runs_df), "paired": len(p_rows), "audit": len(aud_rows), "trips_files": n_trips_files}


def build_replays() -> None:
    rp_dir = REL / "replays"
    rp_dir.mkdir(parents=True, exist_ok=True)
    for fn in [
        "hero_rb_left.rbz", "hero_rb_right.rbz", "replay_left.rbz", "replay_right.rbz",
        "x_morning_left.rbz", "x_morning_right.rbz", "x_evening_left.rbz", "x_evening_right.rbz",
        "x_offpeak_left.rbz", "x_offpeak_right.rbz",
    ]:
        shutil.copy2(ROOT / "docs" / "data" / fn, rp_dir / fn)
    for mj in ("meta.json", "x_meta.json", "hero_rb_meta.json"):
        copy_sanitized_text(ROOT / "docs" / "data" / mj, rp_dir / mj)

    (rp_dir / "FORMAT.md").write_text(f"""# Binary Replay Format (`.rbz`)

> {DISCLAIMER}

Each `.rbz` file is a **gzip-compressed little-endian binary stream** designed for compact browser replay (`10 Hz` sampling).

## File Header (`16 bytes`)
| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `uint32` | `magic` | `0x52423635` (ASCII `"56BR"`) |
| 4 | `uint16` | `hz` | Sample rate (`10`) |
| 6 | `uint16` | `total_frames` | Number of frames in stream |
| 8 | `uint32` | `reserved_0` | Reserved |
| 12 | `uint32` | `reserved_1` | Reserved |

## Frame Record (`20 bytes` header + `n_veh * 10 bytes`)
| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `uint16` | `t_ds` | Simulation time in deciseconds (`t_ds / 10.0` s) |
| 2 | `uint16` | `n_veh` | Active vehicles in frame |
| 4 | `uint16` | `cw` | Currently waiting vehicles (`speed < 0.1 m/s`) |
| 6 | `uint16` | `thru` | Completed throughput since start of clip |
| 8 | `uint16` | `stuck` | Stuck/long-wait vehicle count |
| 10 | `uint16` | `aw_ds` | Mean wait in deciseconds (`aw_ds / 10.0` s) |
| 12 | `uint32` | `tls_lo` | Packed 2-bit TLS states (entries 0..15; `0=red, 1=yellow, 2=green`) |
| 16 | `uint32` | `tls_hi` | Packed 2-bit TLS states (entries 16..23) |

## Vehicle Record (`10 bytes` each)
| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `uint16` | `veh_idx` | Stable vehicle index within replay |
| 2 | `int16` | `x10` | X position in decimetres (`x10 / 10.0` m) |
| 4 | `int16` | `y10` | Y position in decimetres (`y10 / 10.0` m) |
| 6 | `uint16` | `angle_u16` | Heading angle quantized to `[0, 65535]` |
| 8 | `uint8` | `flags` | Bits `0..2`: vehicle class (`0=car, 1=2w, 2=auto, 3=bus, 4=truck`); bit `6`: slow; bit `7`: braking/long wait |
| 9 | `uint8` | `speed_dm` | Speed quantized in decimetres/s or reserved byte |
""", encoding="utf-8")


def build_loader_and_notebook(claims: dict[str, Any]) -> None:
    ld = REL / "loader"
    ld.mkdir(parents=True, exist_ok=True)

    loader_py = '''"""Tiny pandas-only offline loader & verification helper for GridSmith-Bench v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def resolve_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    here = Path(__file__).resolve().parent
    return here.parent if (here.parent / "results" / "runs.csv").exists() else Path(".")


def load_runs(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "runs.csv")


def load_paired_comparisons(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "paired_comparisons.csv")


def load_safety_audit(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "safety_audit.csv")


def load_seed_registry(root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(resolve_root(root) / "results" / "seed_registry.csv")


def load_claims(root: str | Path | None = None) -> dict[str, Any]:
    return json.loads((resolve_root(root) / "results" / "claims.json").read_text(encoding="utf-8"))


def check_headlines(root: str | Path | None = None) -> pd.DataFrame:
    """Reproduce headline numbers from runs.csv & paired_comparisons.csv vs claims.json."""
    rp = resolve_root(root)
    runs = load_runs(rp)
    claims = load_claims(rp)
    checks: list[dict[str, Any]] = []

    def add(name: str, reproduced: float, published: float, tol: float = 0.02) -> None:
        ok = abs(reproduced - published) <= tol
        checks.append({
            "check": name,
            "reproduced": round(float(reproduced), 4),
            "published": round(float(published), 4),
            "abs_diff": round(abs(float(reproduced) - float(published)), 4),
            "match": bool(ok),
        })

    # 1. Crossings 24 h (Round 5 parity paired set: 2270113, 2272217, 2274319)
    x_ft = runs[(runs.test_round == "v6_parity_24h") & (runs.controller == "dr_ft_optA_only")]["backlog_inclusive_delay_s"].mean()
    x_ad_def = runs[(runs.test_round == "v6_parity_24h") & (runs.controller == "bb_opt_optA_only")]["backlog_inclusive_delay_s"].mean()
    x_ad_safe = runs[(runs.test_round == "v6_parity_24h") & (runs.controller == "bb_opt_optA_m6_180")]["backlog_inclusive_delay_s"].mean()
    x24_def_pub = next(r for r in claims["crossings_table"] if "optA_only default" in r["label"])
    x24_safe_pub = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    add("crossings_24h_ft_s", x_ft, x24_safe_pub["dr_ft_s"])
    add("crossings_24h_oac_default_s", x_ad_def, x24_def_pub["adaptive_s"])
    add("crossings_24h_oac_safe_s", x_ad_safe, x24_safe_pub["adaptive_s"])

    # 2. Roundabouts 24 h (Round 1 v8.1)
    rb_ft = runs[(runs.test_round == "round1_v81_24h") & (runs.controller == "ft_best_val")]["backlog_inclusive_delay_s"].mean()
    rb_ad = runs[(runs.test_round == "round1_v81_24h") & (runs.controller == "bb_opt_v81")]["backlog_inclusive_delay_s"].mean()
    rb24_pub = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    add("roundabouts_r1_24h_ft_s", rb_ft, rb24_pub["ft_s"])
    add("roundabouts_r1_24h_v81_s", rb_ad, rb24_pub["adaptive_s"])

    # 3. Roundabouts Round 2 check (v8.1 frozen on 5 fresh v9 days)
    r2_ft = runs[(runs.test_round == "round2_v9_24h") & (runs.controller == "ft_best_val_v9")]["backlog_inclusive_delay_s"].mean()
    r2_v81 = runs[(runs.test_round == "round2_v9_24h") & (runs.controller == "bb_opt_v81_ref")]["backlog_inclusive_delay_s"].mean()
    r2_pub = claims["roundabout_test_rounds"]["round2_v81_check"]
    add("roundabouts_r2_check_5d_ft_s", r2_ft, r2_pub["ft_s"])
    add("roundabouts_r2_check_5d_v81_s", r2_v81, r2_pub["v81_s"])

    # 4. Roundabouts Round 1 per-scenario (Morning / Evening / Off-peak)
    for sc, lbl_key in (("morning", "Normal Morning"), ("evening", "Normal Evening"), ("offpeak", "Normal Off-Peak")):
        pub = next(r for r in claims["roundabouts_table"] if lbl_key in r["label"])
        rep_ft = runs[(runs.test_round == "round1_v81") & (runs.scenario == f"normal_{sc}") & (runs.controller == "ft_best_val")]["backlog_inclusive_delay_s"].mean()
        rep_ad = runs[(runs.test_round == "round1_v81") & (runs.scenario == f"normal_{sc}") & (runs.controller == "bb_opt_v81")]["backlog_inclusive_delay_s"].mean()
        add(f"roundabouts_r1_{sc}_ft_s", rep_ft, pub["ft_s"])
        add(f"roundabouts_r1_{sc}_v81_s", rep_ad, pub["adaptive_s"])

    # 5. RL study E4 unseen 60 x 1 h runs
    e4 = runs[runs.test_round == "v7_e4_unseen"]
    rl_pub = claims["rl_study"]["e4_generalisation"]["overall_60_1h_rl_vs"]["bb_opt_mix"]
    rl_m = e4[e4.controller.str.startswith("rl_randmix_")]["backlog_inclusive_delay_s"].mean()
    bb_m = e4[e4.controller == "bb_opt_mix"]["backlog_inclusive_delay_s"].mean()
    add("rl_e4_60x1h_bb_opt_mix_s", bb_m, rl_pub["ref_mean_s"])
    add("rl_e4_60x1h_rl_3seed_s", rl_m, rl_pub["rl_mean_s"])

    return pd.DataFrame(checks)
'''
    (ld / "gridsmith_bench.py").write_text(loader_py, encoding="utf-8")

    burned_sets = [f"- **{sn}** (`{sp}`): {', '.join(map(str, ss))}" for sn, sp, _, ss in SEED_SETS if sp == "burned-test"]
    (ld / "RUN_YOUR_OWN_CONTROLLER.md").write_text(f"""# Run Your Own Controller

> {DISCLAIMER}

## Mandatory Hard Safety Rules (Enforced at Every 1-Second Tick)
Any controller benchmarked against GridSmith-Bench **must** enforce these rules outside the policy/optimiser:
1. **Yellow:** `4 s` before red whenever any movement turns off.
2. **All-red / intergreen clearance:** `2 s` after yellow before any conflicting movement turns green.
3. **Minimum green:** `8 s`.
4. **Maximum green:** `60 s` (forced yellow).
5. **Spillback / ring-full gate:** block release or cut past min green when the downstream exit or circulating ring segment ahead exceeds **`80%`** occupancy.
6. **No conflicting greens:**
   - *4-way crossings (left-hand traffic):* dual-ring safe pairs only; main and cross never green together; right turns never green with oncoming straight traffic.
   - *Signalised roundabouts (left-hand traffic):* signals on entries only; only one entry alone or two opposite entries (`{{NW, SE}}` or `{{NE, SW}}`) green together; circulating lanes never get a red light.
7. **Skip empty movements** unless a safety recall condition fires (default: Option A vehicle accounting, `timeout = 60 s`).

## Seed Hygiene: Register NEW Seeds
Never tune on or reuse any **burned** test seed below. Generate fresh integers, verify they are absent from `results/seed_registry.csv`, log them before running, and evaluate test seeds **once**.

### Burned Test Seeds (DO NOT REUSE)
""" + "\n".join(burned_sets) + f"""

## Minimal Integration Flow
1. Clone `{REPO_URL}` (MIT code) and install Eclipse SUMO `1.29.0`.
2. Point SUMO at `networks/chandigarh_rb6/chandigarh_rb6.net.xml` or `networks/chandigarh_3x2/chandigarh_3x2.net.xml`.
3. Generate routes for your **new** seeds using `demand/generate_rb6.py` or `demand/generate_chandigarh_3x2.py`.
4. Wrap your controller inside `envs/roundabout_env.py` or `envs/grid_3x2_env.py` (noting the documented `v1-capsemantics` caveat for crossings), keeping the independent per-tick auditor enabled.
5. Compare backlog-inclusive delay (`bl_delay_s`), teleports, collisions, collapses, and safety violations against `results/runs.csv`.
""", encoding="utf-8")

    # Build clean nbformat v4.5 quickstart.ipynb AND execute cells locally to capture real outputs!
    cells_src = [
        ("markdown", f"# GridSmith-Bench v1 — Offline Quickstart\n\n> {DISCLAIMER}\n\nThis notebook runs completely **offline** with `pandas` only. It loads `results/runs.csv`, reproduces the headline comparisons from `results/claims.json`, prints the check table, and inspects a representative `trips/` file."),
        ("code", "import sys\nfrom pathlib import Path\n\nROOT = Path.cwd().parent if (Path.cwd().parent / 'results' / 'runs.csv').exists() else Path.cwd()\nif str(ROOT / 'loader') not in sys.path:\n    sys.path.insert(0, str(ROOT / 'loader'))\n\nimport pandas as pd\nimport gridsmith_bench as gsb\n\nruns = gsb.load_runs(ROOT)\npaired = gsb.load_paired_comparisons(ROOT)\naudit = gsb.load_safety_audit(ROOT)\nseeds = gsb.load_seed_registry(ROOT)\nprint(f'runs: {len(runs)} rows | paired: {len(paired)} rows | audit: {len(audit)} rows | seeds: {len(seeds)} rows')"),
        ("code", "checks = gsb.check_headlines(ROOT)\nprint(checks.to_string(index=False))\nassert checks['match'].all(), 'Mismatch detected!'\nprint('\\nall comparisons reproduced')"),
        ("code", "print('--- Safety Audit Summary ---')\nprint(audit[['batch', 'network', 'runs_audited', 'phase_changes_audited', 'safety_violations', 'teleports', 'collisions']].to_string(index=False))"),
        ("code", "sample_trip = sorted((ROOT / 'results' / 'trips').glob('*.csv.gz'))[0]\ntdf = pd.read_csv(sample_trip)\nprint(f'Sample trip file: {sample_trip.name} ({len(tdf)} trips)')\nprint(tdf[['vType', 'duration', 'waitingTime', 'timeLoss']].describe().round(2).to_string())"),
    ]
    nb_cells = []
    ns: dict[str, Any] = {}
    import io, contextlib, os, sys
    prev_cwd = os.getcwd()
    prev_dwb = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    os.chdir(str(ld))
    try:
        for i, (ctype, src) in enumerate(cells_src):
            if ctype == "markdown":
                nb_cells.append({"cell_type": "markdown", "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)})
            else:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, f"<cell_{i}>", "exec"), ns)
                out_txt = buf.getvalue()
                nb_cells.append({
                    "cell_type": "code",
                    "id": f"c{i}",
                    "execution_count": i,
                    "metadata": {},
                    "outputs": [{"name": "stdout", "output_type": "stream", "text": out_txt.splitlines(keepends=True)}] if out_txt else [],
                    "source": src.splitlines(keepends=True),
                })
    finally:
        os.chdir(prev_cwd)
        sys.dont_write_bytecode = prev_dwb
        for pc in REL.rglob("__pycache__"):
            shutil.rmtree(pc, ignore_errors=True)
        for pyc in REL.rglob("*.pyc"):
            pyc.unlink(missing_ok=True)

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (ld / "quickstart.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")


def build_docs_and_metadata(claims: dict[str, Any], counts: dict[str, int]) -> None:
    readme = f"""# GridSmith-Bench v1

> **{DISCLAIMER}**

Author: **Rehaan Khan**.

**GridSmith-Bench** is a reproducible, offline traffic-signal-control benchmark built on real OpenStreetMap road geometry for two 6-junction Chandigarh-style corridors (`chandigarh_rb6` signalised roundabouts and `chandigarh_3x2` 4-way crossings) in Eclipse SUMO.

- **Good for:** testing new signal controllers against fair tuned fixed-time and adaptive baselines, reproducing every published comparison offline, and studying why tuned fixed-time plans are hard to beat near saturation and on roundabouts.
- **Not good for:** predicting real Chandigarh traffic, claiming real-world travel-time savings, or providing live signal timing advice.

## Headline Numbers (Simulated, Not Real Traffic)
- **4-way crossings (`24 h`, Safe mode, `v1-capsemantics`):** tuned fixed-time `63.23 s` vs GridSmith OAC `48.58 s` (**`-23.2%`**, `3 of 3 days`).
- **Signalised roundabouts (`24 h`, `v8.1` Round 1):** tuned fixed-time `29.45 s` vs GridSmith OAC `26.55 s` (**`-9.9%`**, `3 of 3 days`). Gain comes mostly from off-peak; fixed-time is level or slightly ahead at the morning peak, and evening is unconfirmed (post-test validation scan found an `80 s` fixed-time cycle ~4% better than the `90 s` plan tested).
- **Round 2 check (`5 fresh v9 days`, not pooled):** frozen `v8.1` `26.95 s` vs `30.93 s` (`-12.9%`, `5 of 5 days`). Round 2 (`v9`) scored `27.02 s` and did not beat `v8.1`.
- **Capacity limit:** both roundabout controllers collapse at **`1.1×` assumed demand** with the ring only `9.4%` full — the evidence points to the entry approaches, not the ring, as the limit (not directly measured).
- **Safety audit:** `0` safety violations across millions of raw-SUMO checked transitions (`safety_audit.csv`).

## Quick Start (pandas only, offline)
```python
import sys
sys.path.insert(0, "loader")
import gridsmith_bench as gsb

runs = gsb.load_runs(".")
print(gsb.check_headlines(".").to_string(index=False))
```
Or open `loader/quickstart.ipynb`.

## Folder Map
- `networks/` — SUMO networks, configs, and OSM attribution (`ATTRIBUTION.md`)
- `demand/` — scenario definitions, vehicle mix, and route generators
- `controllers/` — exact JSON parameter sets (including known-defective `v5` and `v1-capsemantics` flags)
- `results/` — `runs.csv` (`{counts['runs']}` rows — **evaluation set only**: validation and test runs; **excludes tuning and exploration runs**), `paired_comparisons.csv` (`{counts['paired']}` rows), `safety_audit.csv`, `seed_registry.csv`, `claims.json`, `trips/*.csv.gz` (`{counts['trips_files']}` representative files; Kaggle shows the trips files decompressed as `.csv`, while the release itself contains `.csv.gz`)
- `replays/` — `.rbz` binary replays (`FORMAT.md`)
- `loader/` — pandas-only loader, `quickstart.ipynb`, and `RUN_YOUR_OWN_CONTROLLER.md`

See `DATASET_CARD.md`, `SCHEMA.md`, `KNOWN_ISSUES.md`, `LICENSE_NOTES.md`, and `CHECKSUMS.sha256`.
"""
    (REL / "README.md").write_text(readme, encoding="utf-8")

    card = f"""# Dataset Card — GridSmith-Bench v1

> **{DISCLAIMER}**

Author: **Rehaan Khan**.

## Purpose & Motivation
Provide a transparent, reproducible, hard-safety traffic signal benchmark comparing tuned fixed-time plans, black-box-optimised adaptive control (**GridSmith OAC**), and parameter-shared PPO (**GridSmith-RL**) across realistic left-hand urban geometry.

## Collection Process
All data are generated synthetically using Eclipse SUMO `1.29.0` (`--step-length 1.0 --lateral-resolution 0 --time-to-teleport 300`). Road coordinates and roundabout radii derive from OpenStreetMap (Sector 33 / Dakshin Marg / Udyog Path, Chandigarh, India). No real traffic sensor feeds or city signal logs were collected.

## Splits & Seed Hygiene
- **`runs.csv` scope:** `runs.csv` is the **evaluation set** (`3,506` validation and test rows). It **excludes tuning and exploration runs** logged across the repository history.
- Disjoint seed sets (`validation`, `burned-test`, `reserved-unused`) recorded in `results/seed_registry.csv` matching `notes/seed_registry.md` in `{REPO_URL}`.
- Never tune on or reuse `burned-test` seeds. Register new fresh seeds when benchmarking new controllers.

## Metrics (with Units)
- `backlog_inclusive_delay_s` (`s/veh`): mean delay counting vehicles waiting outside map boundaries (prevents hiding gridlock in entry queues).
- `avg_wait_s` (`s/veh`): mean stopped time (`speed < 0.1 m/s`) of completed vehicles in the measurement window.
- `throughput` (`veh/h` or `veh` for `24 h` rows): completed vehicles in the measured window.
- `stuck` (`count`): unfinished/undeparted vehicle count where logged by the source script (blank when omitted).
- `teleports`, `collisions`, `bad_events` (`count`): safety/reliability disqualifiers.
- `collapsed` (`bool`): `True` if throughput `< 95%` of demand or pending entry backlog grew `> 25`.

## Key Results Summary
- **4-way crossings (`24 h`, Safe mode, `v1-capsemantics`):** `48.58 s` vs `63.23 s` (`-23.2%`, `3 of 3 days`).
- **Roundabouts (`24 h`, Round 1 `v8.1`):** `26.55 s` vs `29.45 s` (`-9.9%`, `3 of 3 days`).
- **Roundabouts (`24 h`, Round 2 check, `5 fresh days`, not pooled):** frozen `v8.1` `26.95 s` vs `30.93 s` (`-12.9%`, `5 of 5 days`).
- **Roundabouts (`24 h`, Round 2 `v9`, not promoted):** `27.02 s` vs `30.93 s` (`-12.6%`, `5 of 5 days`; `0.07 s` slower than `v8.1`).
- **RL study (E4 unseen `60 × 1 h`):** `rl_randmix` 3-seed mean `77.47 s` vs `bb_opt_mix` `64.81 s` (`+19.52%`, `4/60` RL wins).

## Intended Uses
- Testing adaptive, MPC, or RL traffic-signal controllers under identical hard safety rules.
- Reproducing GridSmith's published comparisons offline with `pandas`.
- Studying saturation limits and cases where tuned fixed-time matches or beats adaptive control.

## Out-of-Scope Uses
- Estimating real-world Chandigarh congestion, emissions, or travel-time savings.
- Deploying controller timings directly onto physical traffic lights.
- Evaluating pedestrian safety or lane-less two-wheeler filtering (not simulated).

## Limitations & Known Issues
See `KNOWN_ISSUES.md` (notably: synthetic demand, lane-based driving, no pedestrians, `v1-capsemantics` `+1 s` green-cap behaviour in crossings adaptive controller, historical `v5` roundabout bugs).

## Optional Raw Archive (`gridsmith-bench-raw`)
Raw tripinfo XML files (`5,686` in `results/`, `5,843` total `.xml`) are **not** bundled in this core release to keep downloads fast. See `dataset_release/gridsmith-bench-raw/` in `{REPO_URL}` for metadata and regeneration instructions.

## Versioning & Citation
- Version: `v1.10.0` (git tag `data-v1.10`).
- Repo: {REPO_URL}
- Live visual replay: {LIVE_URL}
- Cite using `CITATION.cff`.
"""
    (REL / "DATASET_CARD.md").write_text(card, encoding="utf-8")

    (REL / "SCHEMA.md").write_text("""# Data Dictionary (`SCHEMA.md`)

## `results/runs.csv` (one row per simulation run)
| Column | Type | Unit / Values | Description |
|---|---|---|---|
| `run_id` | string | unique | Synthetic row ID (`gsb_00001`…) |
| `network` | string | `chandigarh_3x2` / `chandigarh_rb6` | Network topology |
| `scenario` | string | e.g. `normal_morning`, `24h_day`, `stress_1.1x_morning` | Traffic scenario or stress test |
| `controller` | string | identifier | Controller (and safety mode suffix where applicable) |
| `controller_version` | string | e.g. `v8.1`, `v9`, `v1-capsemantics`, `v5-pre-fix` | Version tag |
| `seed` | int | seed ID | Random simulation seed |
| `seed_split` | string | `validation` / `burned-test` / `reserved-unused` | Split from `seed_registry.csv` |
| `test_round` | string | e.g. `round1_v81`, `round2_v9_24h`, `v6_parity_24h` | Evaluation batch |
| `demand_multiplier` | float/blank | multiplier | Relative demand multiplier (`1.0` nominal; blank where pattern varies) |
| `duration_s` | int | seconds | Measured duration (`3600` or `86400`) |
| `backlog_inclusive_delay_s` | float | seconds/vehicle | Mean delay including off-map pending entry queues |
| `avg_wait_s` | float/blank | seconds/vehicle | Mean stopped time (`speed < 0.1 m/s`) of completed vehicles |
| `throughput` | float/blank | veh/h (1 h) or veh (24 h) | Completed vehicles (blank if omitted in source CSV) |
| `stuck` | int/blank | vehicles | Unfinished/undeparted count (blank if omitted in source CSV) |
| `teleports` | int | count | SUMO teleport events |
| `collisions` | int | count | SUMO collision events |
| `collapsed` | bool | `True` / `False` | Throughput `<95%` or entry backlog growth `>25` |
| `bad_events` | int | count | `teleports + collisions + violations + int(collapsed)` |
| `known_issue` | string/blank | text | Known defect/caveat affecting this controller version |

## `results/paired_comparisons.csv`
| Column | Type | Description |
|---|---|---|
| `comparison_id` | string | Unique comparison identifier |
| `network` | string | `chandigarh_3x2` or `chandigarh_rb6` |
| `label` | string | Scenario/condition description |
| `baseline` | string | Reference baseline identifier |
| `candidate` | string | Compared controller identifier |
| `n` | int | Number of paired seeds/days |
| `baseline_mean_s` | float | Baseline mean `backlog_inclusive_delay_s` (s) |
| `candidate_mean_s` | float | Candidate mean `backlog_inclusive_delay_s` (s) |
| `mean_delta_s` | float | `candidate_mean_s - baseline_mean_s` (negative = faster) |
| `pct_change` | float | Percent change vs baseline |
| `ci95_lo_s` | float/blank | Lower 95% paired bootstrap CI (blank when `n < 10`) |
| `ci95_hi_s` | float/blank | Upper 95% paired bootstrap CI (blank when `n < 10`) |
| `wins` | string | Seed/day wins (`X/Y`) |
| `bad_events` | int | Disqualifying bad events on candidate |
| `verdict` | string | Strict badge verdict label |

## `results/safety_audit.csv`
`batch, network, audit_type, runs_audited, phase_changes_audited, safety_violations, teleports, collisions, note`.

## `results/seed_registry.csv`
`seed, seed_set, seed_split, purpose`.

## `results/trips/*.csv.gz`
Standard SUMO tripinfo columns: `id, vType, depart, departDelay, arrival, duration, routeLength, waitingTime, waitingCount, timeLoss, departLane, arrivalLane`.
""", encoding="utf-8")

    (REL / "KNOWN_ISSUES.md").write_text(f"""# Known Issues & Data Caveats

> {DISCLAIMER}

1. **Crossings adaptive cap semantics (`v1-capsemantics`, NOT fixed):** In `envs/grid_3x2_env.py` (`ActuatedGridController.step_all()`, line `800`), the configured green cap is checked before `elapsed` advances, making caps effectively **`1 s` longer than stated**. Safety is unaffected (`max_green = 60 s` checks `el_new >= 60`; `0 / 4,516,404` violations). All reported crossing results describe the controller as it ran; effect estimated at **`0.5–1.5%`**, not re-measured.
2. **Pre-fix `v5` roundabout adaptive controller (`roundabouts_oac_v5_defective.json`):** Had a `+1 s` pre-step `elapsed` off-by-one (`+2 s`/cycle), empty-entry pair staggering, an off-peak search floor missing cycles `< 55 s`, and warmup phase drift. Fixed in `v8.1` (`0.000 s` equivalence test across `30/30` val runs). Retained only as a historical reference row.
3. **Round 2 (`v9`) did not beat Round 1 (`v8.1`):** Tested per-junction parameters, queue-adaptive hold, and upstream platoon lookahead. On 5 fresh 24 h days `v9` scored `27.02 s` vs `v8.1` `26.95 s`; at morning peak `v9` scored `41.74 s` vs `v8.1` `39.38 s` (`1/15` collapsed on seed `6216429` for both).
4. **Initial `v9` 24 h summary window bug (fixed before release):** The first `v9` 24 h run omitted `warmup_s=0.0, total_s=86400.0`, accidentally summarizing `[00:05, 01:05]`. Recomputed over the exact same 5 deterministic days and frozen configs with `0..86400 s` (`1 h` runs untouched). `v8.1` already used the correct `0..86400 s` window.
5. **Missing optional columns & summary-only rows:** Several compact summary CSVs (`dr_ft_parity_runs.csv`, `v81/v9` 1 h/val tables, `24 h` tables) did not log `throughput` or `stuck` (or `avg_wait_s` for `v9` Step D val, or `collapsed` for the `10` `outage_10m` `bb_opt_outage_drft_fb_optA_m6_180` rows in `dr_ft_parity_runs.csv`); those cells are left blank. Additionally, the `4` demand-sweep rows (`cross_sweep_1..4`) in `paired_comparisons.csv` originate from the repo summary file `results/v6_round5/demand_sweep_summary.csv` and are not listed individually inside `runs.csv`.
6. **Simulation realism limits:** Lane-based driving only (no sublane filtering for two-wheelers/autos), no pedestrian crossing phases, synthetic demand assumptions, and collapse at `1.1×` roundabout demand while the ring is only `9.4%` full (the evidence points to the entry approaches, not the ring, as the limit — not directly measured).
7. **Historical `v7` snapshot in `rl_study_summary.json`:** `by_the_numbers` preserves the `v7` snapshot (`28,203` rows / `156` CSVs / `5,876` XMLs / `96` tests); current repo totals live in `docs/RESULTS.md` (`100,158` rows / `521` CSVs / `5,843` XMLs / `21` test files, `112` tests).
8. **Historical seed-registry note (`v4x_r4_24h_3` & `v5_r3_*`):** Early `notes/seed_registry.md` listed `v4x_r4_24h_3` as `2010113, 2012217, 2014319` and wrote `v5_r3_*` shorthand. The actual executed scripts used `2010113, 2020227, 2030341` (`agents/v4x_r4_part2_fresh_test.py`) and `1510113..1539657`, `1610113..1629091`, `1710113/1720227/1730341` (`agents/v5_r3_part4_fresh_test.py`). `results/seed_registry.csv` and the appended footnote in `notes/seed_registry.md` record those exact executed seeds.
9. **Rule-based packaging fixes in `runs.csv` (transparently logged, no numbers altered):**
   - **9 filled `pattern` values** (`v7_e4_unseen_24h` in `results/v7_rl/e4_generalisation/e4_heldout_24h_runs.csv`): rows for `rl_randmix_s3610000`, `rl_randmix_s3620000`, and `rl_randmix_s3630000` across seeds `3310113, 3312217, 3314319` (`9` rows, `gsb_02188`–`gsb_02196`) had blank `pattern` cells and were filled with `heldout_24h_unseen` (matching the other `15` rows of the same file).
   - **45 retagged `controller_version` / `known_issue` rows** (`v5_gate_a2`, `chandigarh_rb6`, `bb_opt_coord_actuated`): tagged `controller_version = "v5-pre-fix"` and `known_issue = "v5_roundabout_plus1s_cap_and_stagger_bug"` to match the other pre-fix `v5` roundabout rows.
10. **Roundabout replay controller version history:** Earlier `v5`/`v8` builds of `docs/data/replay_right.rbz` and `hero_rb_right.rbz` (and `docs/preview.gif` / `docs/preview.mp4`) used the pre-fix `v5` `bb_opt_widened` controller (`seed 1160113`, `28.38 s` vs `25.61 s` FT). They were re-exported in the pre-publication fix pass using the frozen **`v8.1`** controller (`bb_opt_v81`, same already-burned seed `1160113`). Note that the `6` roundabout `trips/roundabouts_v5prefix_*.csv.gz` files still come from `v5_gate_a2` (pre-fix `v5`, since `v8.1` did not retain raw tripinfo XMLs).
11. **Kaggle trips file display:** Kaggle shows the trips files decompressed as `.csv`; the release itself contains `.csv.gz`.
""", encoding="utf-8")

    (REL / "CHANGELOG.md").write_text(f"""# Changelog — GridSmith-Bench

## v1.10.0 (`data-v1.10`)
- Aligned release metadata, `CITATION.cff`, `DATASET_CARD.md`, `cover_1200x630.png`, carousel slide 8, and docs to `data-v1.10` (includes the `112 tests` `snapshot_note` update from `data-v1.9`; zero measured numbers changed).

## v1.9.0 (`data-v1.9`)
- Updated `snapshot_note` in `results/claims.json` and `results/rl_study_summary.json` from `106 tests` to `112 tests` (zero measured numbers changed).

## v1.8.0 (`data-v1.8`)
- Added explicit note that Kaggle shows the trips files decompressed as `.csv`, while the release itself contains `.csv.gz` (`README.md`, `KNOWN_ISSUES.md`).
- Set `dataset-metadata.json` `"isPrivate": true` and replaced the placeholder `"id"` with `"furyxskull/gridsmith-bench-v1-sumo"`.

## v1.7.0 (`data-v1.7`)
- Set `Rehaan Khan` as author across `CITATION.cff`, `DATASET_CARD.md`, `README.md`, and `cover_1200x630.png` (and root `LICENSE`, `CITATION.cff`, `README.md`, site pages, and carousel closing slide).
- Enforced strict URL-only rules for the GitHub org and Kaggle handle in `agents/v10_consistency_audit.py`.

## v1.6.0 (`data-v1.6`)
- Hedged item 6 in `KNOWN_ISSUES.md` to match the repo `1.1×` capacity wording rule (*"the evidence points to the entry approaches, not the ring, as the limit — not directly measured"*).

## v1.5.0 (`data-v1.5`)
- Hedged the `1.1×` roundabout capacity note in `README.md` to match the repo wording rule (*"evidence points to the entry approaches, not the ring, as the limit — not directly measured"*).
- Updated `KNOWN_ISSUES.md` item 7 test count (`106` -> `112` tests across `21` test files after `tests/test_claims_recompute.py` was added in `data-v1.4`) and synced `docs/RESULTS.md` (`5,843` XMLs, `21` test files / `112` tests).

## v1.4.0 (`data-v1.4`)
- Removed the 7 raw `ci95_s` arrays on `n=3` rows from public `results/claims.json` (archived in repo under `results/archived_n3_cis.json`).
- Added permanent recompute test `tests/test_claims_recompute.py` verifying every `claims.json` row against raw CSVs and `runs.csv`.

## v1.3.0 (`data-v1.3`)
- Synced `README.md`, `DATASET_CARD.md`, `CHANGELOG.md`, `CITATION.cff`, cover image, and `dataset-metadata.json` to `data-v1.3` and aligned `9.4%` roundabout ring fullness across all docs (`step_d_sweep_summary.json`).
- Clarified controller labels as optimisation-based across metadata/docs and aligned dataset scope notes to exclude tuning and exploration runs.
- Preserved neutral `unconfirmed` verdict on `paired_comparisons.csv` (`rb_r1_3`) and updated charts/docs accordingly.

## v1.2.0 (`data-v1.2`)
- Synced `results/claims.json` and `results/paired_comparisons.csv` with the updated roundabout evening verdict (`"unconfirmed: stronger baseline found after test"` — post-test validation scan found an `80 s` FT cycle ~4% better than the `90 s` plan tested).
- Switched tripinfo `.csv.gz` compression to deterministic `mtime=0` headers so identical rebuilds produce byte-identical archives.
- Updated `DATASET_CARD.md`, cover image, `CITATION.cff`, and `dataset-metadata.json` to `data-v1.2` (`README.md` tag line updated in `data-v1.3`).

## v1.1.0 (`data-v1.1`)
- Re-exported roundabout replays (`replay_left/right.rbz`, `hero_rb_left/right.rbz`) with frozen **`v8.1`** controller (`seed 1160113`, `24.50 s` vs `25.61 s` FT).
- Clarified on cover image and `KNOWN_ISSUES.md` that roundabout `trips/*.csv.gz` files are from pre-fix `v5` (`v5_gate_a2`).
- Documented `runs.csv` as the `3,506`-row evaluation set (excludes tuning and exploration runs) and logged the `9` filled `pattern` + `45` retagged `v5-pre-fix` rows.

## v1.0.0 (`data-v1`)
- Initial public benchmark release packaging verified data across repository milestones `v4`–`v9`:
  - `chandigarh_3x2` 4-way crossings (`stage4`, `r4`, `v6_parity`, `v7_e4_unseen`).
  - `chandigarh_rb6` signalised roundabouts (`v5_gate_a2`, `v5_round3`, `round1_v81`, `round2_v9`, `v9_step_d_val`).
- Included sanitized SUMO networks, demand generators, 10 versioned controller JSONs, unified `runs.csv`, `paired_comparisons.csv`, `safety_audit.csv`, `seed_registry.csv`, `{counts['trips_files']}` representative `trips/*.csv.gz` files, `10` binary `.rbz` replays, pandas-only loader + offline `quickstart.ipynb`, cover image, and Kaggle metadata.
""", encoding="utf-8")

    (REL / "CITATION.cff").write_text(f"""cff-version: 1.2.0
message: "If you use GridSmith-Bench in research or portfolio work, please cite it as below. Note: synthetic SUMO simulation, not real Chandigarh traffic data."
title: "GridSmith-Bench: Simulated Chandigarh-style traffic signal control benchmark (SUMO)"
version: 1.10.0
date-released: 2026-12-28
authors:
  - name: "Rehaan Khan"
repository-code: "{REPO_URL}"
url: "{LIVE_URL}"
license: ODbL-1.0
keywords:
  - traffic-signal-control
  - sumo
  - simulation
  - reinforcement-learning
  - benchmark
  - openstreetmap
""", encoding="utf-8")

    (REL / "LICENSE_NOTES.md").write_text(f"""# Licensing Notes (`GridSmith-Bench v1`)

## Recommended Dataset Licence: **Open Database License (`ODbL-1.0`)**
- **Why:** The network coordinate geometry, junction layouts, and roundabout radii in `networks/` derive from **OpenStreetMap** data, which is licensed under **ODbL 1.0** (`© OpenStreetMap contributors`, https://opendatacommons.org/licenses/odbl/). ODbL requires attribution and ShareAlike for derivative databases.
- **What to select on Kaggle:** Pick **Open Data Commons Open Database License (ODbL)** if shown in Kaggle's dropdown, or **Other (specified in description)** if Kaggle's UI only offers `ODC-By` / `CC` options — **do not** pick `CC0` or `CC-BY` without first confirming ODbL ShareAlike compatibility. *(Owner should verify the exact dropdown option during web upload.)*

## Component Licences
- **Derived road networks (`networks/`):** ODbL-1.0 (`© OpenStreetMap contributors`).
- **GridSmith Python code (`loader/`, `demand/generate_*.py`, GitHub repo):** **MIT License** ({REPO_URL}).
- **Traffic simulator (external tool used to generate data):** **Eclipse SUMO 1.29.0** (**EPL-2.0**).
- **3D visualiser (in GitHub repo; not bundled in dataset):** **Three.js** (**MIT License**). No third-party 3D vehicle models are bundled in this dataset (all web-demo vehicle meshes are original procedural geometry).
""", encoding="utf-8")

    metadata = {
        "title": "GridSmith-Bench",
        "subtitle": "Simulated Chandigarh-style traffic signal control benchmark (SUMO)",
        "id": "furyxskull/gridsmith-bench-v1-sumo",
        "description": (
            f"{DISCLAIMER}\n\n"
            "Release tag: data-v1.10. GridSmith-Bench packages two real-geometry 6-junction Chandigarh-style corridors "
            "(signalised roundabouts and 4-way crossings) built for Eclipse SUMO, alongside "
            "versioned fixed-time, black-box-optimised adaptive (GridSmith OAC), and RL (GridSmith-RL) "
            "controller configs, unified evaluation tables (runs.csv = 3,506 validation/test evaluation rows; "
            "excludes tuning and exploration runs), paired comparisons (roundabout evening marked "
            "unconfirmed after post-test 80 s FT scan), raw-SUMO safety audits, "
            "a representative per-vehicle trips subset (.csv.gz; Kaggle shows them decompressed as .csv), binary replays (.rbz), and a pandas-only offline quickstart notebook."
        ),
        "isPrivate": True,
        "licenses": [{"name": "ODbL-1.0"}],
        "keywords": ["traffic", "transportation", "simulation", "reinforcement-learning", "smart-cities", "sumo"],
        "resources": [
            {"path": "results/runs.csv", "description": "One row per simulation run across crossings and roundabouts (with seed split, test round, and known_issue flags)."},
            {"path": "results/paired_comparisons.csv", "description": "Reported paired comparisons from claims.json (95% bootstrap CI left blank when n < 10)."},
            {"path": "results/safety_audit.csv", "description": "Independent raw-SUMO audit summary per evaluation batch."},
            {"path": "results/seed_registry.csv", "description": "Disjoint seed sets (validation, burned-test, reserved-unused)."},
            {"path": "loader/quickstart.ipynb", "description": "Offline pandas-only notebook reproducing all headline comparisons."},
        ],
    }
    (REL / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Optional companion stub: gridsmith-bench-raw
    RAW_STUB.mkdir(parents=True, exist_ok=True)
    raw_meta = {
        "title": "GridSmith-Bench Raw",
        "subtitle": "Optional full raw SUMO tripinfo XML archive metadata (simulated)",
        "id": "<kaggle-username>/gridsmith-bench-raw",
        "isPrivate": True,
        "licenses": [{"name": "ODbL-1.0"}],
        "keywords": ["traffic", "simulation", "sumo"],
        "description": f"{DISCLAIMER}\n\nOptional companion metadata stub only. The 5,686 raw tripinfo XML files (5,843 total .xml under results/) are excluded from the core dataset to keep downloads compact.",
    }
    (RAW_STUB / "dataset-metadata.json").write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")
    (RAW_STUB / "README.md").write_text(f"""# GridSmith-Bench Raw (Optional Companion Stub)

> {DISCLAIMER}

The full project history contains **`5,686` raw SUMO `tripinfo.xml` files** (`5,843` total `.xml` under `results/`, several gigabytes uncompressed). They are **not** bundled inside the core `gridsmith-bench-v1` dataset.

To regenerate any run's raw XML locally:
1. Clone `{REPO_URL}` and install Eclipse SUMO `1.29.0`.
2. Use the networks in `gridsmith-bench-v1/networks/`, demand generators in `gridsmith-bench-v1/demand/`, and exact controller JSONs in `gridsmith-bench-v1/controllers/` with the matching `seed` from `results/runs.csv`.
""", encoding="utf-8")


def write_checksums() -> int:
    for pc in REL.rglob("__pycache__"):
        shutil.rmtree(pc, ignore_errors=True)
    for pyc in REL.rglob("*.pyc"):
        pyc.unlink(missing_ok=True)
    lines = []
    for p in sorted(REL.rglob("*")):
        if not p.is_file() or p.name == "CHECKSUMS.sha256":
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        rel = p.relative_to(REL).as_posix()
        lines.append(f"{h.hexdigest()}  {rel}")
    (REL / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main() -> None:
    if REL.exists():
        shutil.rmtree(REL)
    REL.mkdir(parents=True, exist_ok=True)
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    build_networks()
    build_demand()
    build_controllers(claims)
    counts = build_results(claims)
    build_replays()
    build_loader_and_notebook(claims)
    build_cover(claims)
    build_docs_and_metadata(claims, counts)
    n_chk = write_checksums()
    total_mb = sum(p.stat().st_size for p in REL.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Built {REL} cleanly: {total_mb:.2f} MB | {n_chk} checksummed files | counts={counts}")


if __name__ == "__main__":
    main()
