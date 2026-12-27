"""Generate v7 randomised-demand training/validation distribution & 4 held-out unseen patterns.

CLAIM LABEL: "Chandigarh-style simulation using real road geometry; traffic, demand level
and the current-style signal plan NOT validated against real data."

Never modifies demand/generate_chandigarh_3x2.py or any v1-v6 seed/route files.
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

import numpy as np

from demand.generate_chandigarh_3x2 import (
    load_chd_config,
    sample_route,
)

OUTER_ORIGINS: tuple[str, ...] = (
    "D_SE", "U_SE", "D_NW", "U_NW",
    "S1_SW", "S1_NE", "S2_SW", "S2_NE", "S3_SW", "S3_NE",
)
ARTERIAL_NW = ("D_SE", "U_SE")
ARTERIAL_SE = ("D_NW", "U_NW")
CROSS_ORIGINS = ("S1_SW", "S1_NE", "S2_SW", "S2_NE", "S3_SW", "S3_NE")

HELDOUT_PATTERNS: tuple[str, ...] = (
    "heldout_reverse_skew",
    "heldout_midday",
    "heldout_school_run",
    "heldout_event_surge",
)


def _write_routes_xml(
    cfg: dict[str, Any],
    vehicles: list[tuple[float, str, str, list[str]]],
    out_path: Path,
) -> None:
    mix = cfg["demand"]["vehicle_mix"]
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
    vehicles.sort(key=lambda x: x[0])
    for t, vid, vtype, edges in vehicles:
        veh = ET.SubElement(
            root, "vehicle", id=vid, type=vtype,
            depart=f"{t:.2f}", departLane="best", departSpeed="max",
        )
        ET.SubElement(veh, "route", edges=" ".join(edges))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def _sample_nhpp_origin(
    rng: random.Random,
    rate_fn: Callable[[float], float],
    max_vph: float,
    total_s: float,
    origin: str,
    prefix: str,
    vtype_names: list[str],
    vtype_shares: list[float],
    turn_weights: list[float],
    turn_counts: dict[str, int],
    type_counts: dict[str, int],
    vid_idx_start: int,
) -> tuple[list[tuple[float, str, str, list[str]]], int]:
    """Exact Lewis-Shedler thinning for non-homogeneous Poisson arrivals."""
    out: list[tuple[float, str, str, list[str]]] = []
    lam_max = max_vph / 3600.0
    if lam_max <= 0.0:
        return out, vid_idx_start
    t = 0.0
    vid_idx = vid_idx_start
    while True:
        t += rng.expovariate(lam_max)
        if t >= total_s:
            break
        r_now = rate_fn(t) / 3600.0
        if r_now > 0.0 and rng.random() <= min(1.0, r_now / lam_max):
            vtype = rng.choices(vtype_names, weights=vtype_shares, k=1)[0]
            edges = sample_route(rng, origin, turn_weights, turn_counts)
            out.append((t, f"{prefix}_{vtype}_{origin}_{vid_idx:05d}", vtype, edges))
            type_counts[vtype] += 1
            vid_idx += 1
    return out, vid_idx


def _shape_factor(shape: str, frac: float) -> float:
    frac = max(0.0, min(1.0, frac))
    if shape == "flat":
        return 1.0
    if shape == "ramp_up":
        return 0.65 + 0.60 * frac
    if shape == "ramp_down":
        return 1.25 - 0.60 * frac
    if shape == "bell_peak":
        return 0.60 + 0.70 * math.exp(-((frac - 0.5) / 0.25) ** 2)
    if shape == "double_pulse":
        p1 = math.exp(-((frac - 0.28) / 0.12) ** 2)
        p2 = math.exp(-((frac - 0.74) / 0.12) ** 2)
        return 0.58 + 0.68 * max(p1, p2)
    return 1.0


def generate_randmix_episode(
    cfg: dict[str, Any],
    seed: int,
    out_path: Path,
    duration_s: int = 1380,
) -> dict[str, Any]:
    """Randomised demand distribution for E4 training & validation (v7_val_mix_6)."""
    rng = random.Random(int(seed))
    g_scale = rng.uniform(0.50, 1.05)
    nw_share = rng.uniform(0.22, 0.78)
    art_total = 1125.0 * g_scale  # nominal peak morning total = 825 + 300 = 1125 vph/road
    cross_ratio = rng.uniform(0.12, 0.36)
    base_cross = art_total * 0.5 * cross_ratio

    # Random turn split (straight 0.55..0.80, right 0.10..0.28, left >= 0.08)
    st_p = rng.uniform(0.55, 0.80)
    rt_p = min(0.28, max(0.10, rng.uniform(0.10, min(0.28, 1.0 - st_p - 0.08))))
    lt_p = max(0.08, 1.0 - st_p - rt_p)
    turn_weights = [st_p, lt_p, rt_p]

    shape = rng.choice(["flat", "ramp_up", "ramp_down", "bell_peak", "double_pulse"])
    surge_enabled = rng.random() < 0.60
    surge_start = rng.uniform(0.20, 0.68) * duration_s
    surge_dur = rng.uniform(240.0, 420.0)
    surge_mult = rng.uniform(1.25, 1.55) if surge_enabled else 1.0
    surge_targets = set(rng.sample(list(OUTER_ORIGINS), k=rng.randint(2, 4))) if surge_enabled else set()

    # Cap individual outer rates so training stays physically realistic rather than instant parking lot
    base_rates: dict[str, float] = {}
    for o in OUTER_ORIGINS:
        jitter = rng.uniform(0.80, 1.20)
        if o in ARTERIAL_NW:
            r = art_total * nw_share * jitter
            base_rates[o] = min(920.0, r)
        elif o in ARTERIAL_SE:
            r = art_total * (1.0 - nw_share) * jitter
            base_rates[o] = min(920.0, r)
        else:
            r = base_cross * jitter
            base_rates[o] = min(290.0, r)

    mix = cfg["demand"]["vehicle_mix"]
    vtype_names = list(mix.keys())
    vtype_shares = [float(mix[k]["share"]) for k in vtype_names]
    turn_counts = {"straight": 0, "left": 0, "right": 0}
    type_counts = {k: 0 for k in vtype_names}
    vehicles: list[tuple[float, str, str, list[str]]] = []
    vid_idx = 0
    for o in OUTER_ORIGINS:
        bv = base_rates[o]
        is_s = o in surge_targets
        peak_m = 1.32 * (surge_mult if is_s else 1.0)
        cap_vph = min(960.0 if o not in CROSS_ORIGINS else 340.0, bv * peak_m)

        def _rfn(t: float, _bv: float = bv, _is_s: bool = is_s) -> float:
            f = _shape_factor(shape, t / max(1.0, float(duration_s)))
            sm = surge_mult if (_is_s and surge_start <= t <= surge_start + surge_dur) else 1.0
            lim = 960.0 if o not in CROSS_ORIGINS else 340.0
            return min(lim, _bv * f * sm)

        vs, vid_idx = _sample_nhpp_origin(
            rng, _rfn, cap_vph, float(duration_s), o, "rmix",
            vtype_names, vtype_shares, turn_weights, turn_counts, type_counts, vid_idx,
        )
        vehicles.extend(vs)

    _write_routes_xml(cfg, vehicles, out_path)
    return {
        "pattern": "randmix", "seed": int(seed), "duration_s": int(duration_s),
        "total_vehicles": len(vehicles), "shape": shape, "g_scale": round(g_scale, 3),
        "nw_share": round(nw_share, 3), "surge": bool(surge_enabled),
        "turn_probs": [round(x, 3) for x in turn_weights],
    }


def generate_heldout_pattern(
    cfg: dict[str, Any],
    pattern: str,
    seed: int,
    out_path: Path,
    duration_s: int = 3900,
) -> dict[str, Any]:
    """Generate one of the 4 strictly held-out unseen demand patterns (never used in train/val)."""
    assert pattern in HELDOUT_PATTERNS, f"Unknown held-out pattern: {pattern}"
    rng = random.Random(int(seed))
    mix = cfg["demand"]["vehicle_mix"]
    vtype_names = list(mix.keys())
    vtype_shares = [float(mix[k]["share"]) for k in vtype_names]
    turn_counts = {"straight": 0, "left": 0, "right": 0}
    type_counts = {k: 0 for k in vtype_names}

    if pattern == "heldout_reverse_skew":
        # Heavy Udyog SE + heavy Sarovar/Sukhna cross traffic + heavy turning share
        turn_weights = [0.55, 0.23, 0.22]
        rates = {
            "D_SE": 440.0, "D_NW": 480.0,
            "U_SE": 240.0, "U_NW": 780.0,
            "S1_SW": 245.0, "S1_NE": 215.0,
            "S2_SW": 235.0, "S2_NE": 205.0,
            "S3_SW": 120.0, "S3_NE": 130.0,
        }
        def r_mult(o: str, t: float) -> float:
            return 0.90 + 0.18 * math.sin(2.0 * math.pi * t / 2400.0)
        max_mult = 1.12
    elif pattern == "heldout_midday":
        # Moderate balanced shopping/errands with 26% right turns and oscillating waves
        turn_weights = [0.58, 0.16, 0.26]
        rates = {
            "D_SE": 460.0, "D_NW": 430.0,
            "U_SE": 410.0, "U_NW": 390.0,
            "S1_SW": 145.0, "S1_NE": 150.0,
            "S2_SW": 165.0, "S2_NE": 155.0,
            "S3_SW": 135.0, "S3_NE": 140.0,
        }
        def r_mult(o: str, t: float) -> float:
            return 1.0 + 0.24 * math.sin(2.0 * math.pi * t / 900.0)
        max_mult = 1.26
    elif pattern == "heldout_school_run":
        # Twin sharp 12-min cross + arterial bursts separated by calm troughs
        turn_weights = [0.60, 0.20, 0.20]
        rates = {
            "D_SE": 470.0, "D_NW": 460.0,
            "U_SE": 430.0, "U_NW": 420.0,
            "S1_SW": 190.0, "S1_NE": 180.0,
            "S2_SW": 210.0, "S2_NE": 195.0,
            "S3_SW": 165.0, "S3_NE": 160.0,
        }
        def r_mult(o: str, t: float) -> float:
            tm = t - 300.0  # after 5 min warmup
            if (480.0 <= tm <= 1200.0) or (2280.0 <= tm <= 3000.0):
                return 1.48 if o in CROSS_ORIGINS else 1.38
            return 0.58
        max_mult = 1.50
    else:  # heldout_event_surge
        # Stadium/event sudden 20-min exit surge from S2_NE, U_SE, D_SE with heavy turning
        turn_weights = [0.56, 0.22, 0.22]
        rates = {
            "D_SE": 460.0, "D_NW": 320.0,
            "U_SE": 450.0, "U_NW": 300.0,
            "S1_SW": 115.0, "S1_NE": 125.0,
            "S2_SW": 140.0, "S2_NE": 180.0,
            "S3_SW": 120.0, "S3_NE": 135.0,
        }
        surge_os = {"S2_NE", "U_SE", "D_SE", "S2_SW"}
        def r_mult(o: str, t: float) -> float:
            tm = t - 300.0
            if o in surge_os and 1200.0 <= tm <= 2400.0:
                return 1.65
            return 0.85
        max_mult = 1.66

    vehicles: list[tuple[float, str, str, list[str]]] = []
    vid_idx = 0
    for o in OUTER_ORIGINS:
        bv = rates[o]
        def _rfn(t: float, _o: str = o, _bv: float = bv) -> float:
            return _bv * r_mult(_o, t)
        vs, vid_idx = _sample_nhpp_origin(
            rng, _rfn, bv * max_mult, float(duration_s), o, pattern.replace("heldout_", "ho_"),
            vtype_names, vtype_shares, turn_weights, turn_counts, type_counts, vid_idx,
        )
        vehicles.extend(vs)

    _write_routes_xml(cfg, vehicles, out_path)
    return {
        "pattern": pattern, "seed": int(seed), "duration_s": int(duration_s),
        "total_vehicles": len(vehicles), "turn_probs": turn_weights,
    }


def generate_heldout_24h_unseen(
    cfg: dict[str, Any],
    seed: int,
    out_path: Path,
) -> dict[str, Any]:
    """24-hour unseen day: night quiet, school run, midday errands, reverse-skew pm, event surge."""
    rng = random.Random(int(seed))
    total_s = 24 * 3600.0
    mix = cfg["demand"]["vehicle_mix"]
    vtype_names = list(mix.keys())
    vtype_shares = [float(mix[k]["share"]) for k in vtype_names]
    turn_counts = {"straight": 0, "left": 0, "right": 0}
    type_counts = {k: 0 for k in vtype_names}
    turn_weights = [0.60, 0.19, 0.21]

    def hour_rate(o: str, hr: int) -> float:
        if 0 <= hr < 6:
            return 140.0 if o not in CROSS_ORIGINS else 50.0
        if 6 <= hr < 7:
            return 340.0 if o not in CROSS_ORIGINS else 110.0
        if 7 <= hr < 9:  # school run burst
            return (640.0 if o in ARTERIAL_NW else 420.0) if o not in CROSS_ORIGINS else 240.0
        if 9 <= hr < 11:
            return 360.0 if o not in CROSS_ORIGINS else 120.0
        if 11 <= hr < 15:  # midday errands
            return 430.0 if o not in CROSS_ORIGINS else 155.0
        if 15 <= hr < 16:
            return 460.0 if o not in CROSS_ORIGINS else 160.0
        if 16 <= hr < 19:  # reverse-skew afternoon
            if o == "U_NW":
                return 740.0
            if o in ("D_NW", "D_SE"):
                return 470.0
            if o == "U_SE":
                return 260.0
            return 215.0 if o in ("S1_SW", "S1_NE", "S2_SW", "S2_NE") else 135.0
        if 19 <= hr < 20:
            return 400.0 if o not in CROSS_ORIGINS else 140.0
        if 20 <= hr < 21:  # late evening event surge
            return 680.0 if o in ("D_SE", "U_SE") else (280.0 if o in ("S2_NE", "S2_SW") else (300.0 if o not in CROSS_ORIGINS else 100.0))
        return 190.0 if o not in CROSS_ORIGINS else 65.0

    vehicles: list[tuple[float, str, str, list[str]]] = []
    vid_idx = 0
    for o in OUTER_ORIGINS:
        peak_vph = max(hour_rate(o, h) for h in range(24))
        def _rfn(t: float, _o: str = o) -> float:
            return hour_rate(_o, min(23, int(t // 3600)))
        vs, vid_idx = _sample_nhpp_origin(
            rng, _rfn, peak_vph, total_s, o, "ho24",
            vtype_names, vtype_shares, turn_weights, turn_counts, type_counts, vid_idx,
        )
        vehicles.extend(vs)

    _write_routes_xml(cfg, vehicles, out_path)
    return {"pattern": "heldout_24h_unseen", "seed": int(seed), "duration_s": int(total_s), "total_vehicles": len(vehicles)}
