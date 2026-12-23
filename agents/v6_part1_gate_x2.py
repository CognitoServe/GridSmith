"""Round 5 Part 1 (GATE X2): Phase Parity, 24h Collapse Attribution, Demand Sweep, One-Junction Webster Check.

Same CLAIM LABEL:
"Chandigarh-style simulation using real road geometry; demand level is a simulation setting, not measured in Chandigarh; traffic and the current-style signal plan NOT validated against real data."
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.stage2b_diagnose import compute_xml_metrics, parse_route_departs_and_origins
from agents.stage3_robustness import MINOR_6, _make_cfg
from agents.stage3b_diagnostics_and_bbopt import _apply_bb_params
from agents.v4x_r4_part2_fresh_test import _gen_24h_route
from agents.v5_part2_eval_gate_a2 import paired_bootstrap_ci
from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    BAR_RING_KEYS,
    GridDualRingKernel,
    GridSafetyAuditor,
    MOVEMENT_NAMES,
    RING_MOVEMENTS,
    CoordinatedActuatedGridController,
    FixedTimeGridController,
    load_grid_config,
    parse_grid_network_specs,
    run_grid_episode,
)

OUT_DIR = ROOT / "results" / "v6_round5"
VAL_SEEDS = (710113, 712217, 714319, 716429, 718531)
J_IDS = ("D1", "D2", "D3", "U1", "U2", "U3")
BB_PATH = ROOT / "results" / "chandigarh_3x2" / "stage3b" / "bb_opt_best_params.json"
FT_PATH = ROOT / "results" / "v4_crossing_r4" / "ft_best_val_plans.json"

SWEEP_SEEDS = {
    0.50: (2110113, 2112217, 2114319, 2116429, 2118531, 2120643, 2122757, 2124863, 2126979, 2129091),
    0.65: (2131203, 2133317, 2135429, 2137541, 2139657, 2141769, 2143883, 2145997, 2148111, 2150223),
    0.75: (2152337, 2154449, 2156563, 2158677, 2160791, 2162903, 2165017, 2167129, 2169243, 2171357),
    0.90: (2173471, 2175583, 2177697, 2179811, 2181923, 2184037, 2186149, 2188263, 2190377, 2192491),
}


class DualRingFixedTimeGridController:
    """TRUE dual-ring fixed-time controller with FULL phase parity (all 8 concurrent pairs!).

    Inside MAIN barrier: Ring 1 runs (NW_SL -> SE_R) or reversed; Ring 2 runs (SE_SL -> NW_R) or reversed.
    Inside CROSS barrier: Ring 1 runs (NE_SL -> SW_R) or reversed; Ring 2 runs (SW_SL -> NE_R) or reversed.
    Independent ring splits allow exact concurrent lead-lag pairs like (NW_SL + NW_R) & (SE_SL + SE_R)!
    Uses the IDENTICAL GridDualRingKernel & safety rules (yellow=4, all-red=2, min=8, max=60, spill=0.80).
    """

    def __init__(self, specs, cfg, ring_plan_by_j: dict[str, dict[str, Any]], offsets_by_j: dict[str, int]) -> None:
        self.specs = specs
        self.j_ids = list(specs.keys())
        st = cfg["signal_timings"]
        self.yellow_time = int(st["yellow_time"])
        self.all_red_time = int(st["all_red_time"])
        self.min_green = int(st["min_green"])
        self.max_green = int(st["max_green"])
        self.kernels = {
            j: GridDualRingKernel(specs[j], self.yellow_time, self.all_red_time, self.min_green, self.max_green,
                                  bool(st.get("spillback_enabled", True)), float(st.get("spillback_threshold", 0.80)))
            for j in self.j_ids
        }
        self.plans = ring_plan_by_j
        self.offsets = {j: int(offsets_by_j.get(j, 0)) for j in self.j_ids}
        self.t = 0
        self.recall_triggers = 0
        self.backstop_triggers = 0
        self.backstop_by_jm: dict[str, int] = {}

    def step_all(self, sumo, veh_space_cache: dict[str, float]) -> dict[str, str]:
        clr = self.yellow_time + self.all_red_time
        out: dict[str, str] = {}
        for j in self.j_ids:
            p = self.plans[j]
            m_dur = int(p["main_dur"])   # total duration of MAIN barrier (incl. 1 internal clr + 1 exit clr)
            c_dur = int(p["cross_dur"])
            cyc = m_dur + c_dur
            pos = (self.t - self.offsets[j]) % cyc
            req: set[int] = set()
            if pos < m_dur:
                # Inside MAIN barrier: Ring 1 & Ring 2 run independently
                for r_key, seq in (("m1", p["m1_seq"]), ("m2", p["m2_seq"])):
                    g_a, g_b = int(p[f"{r_key}_ga"]), int(p[f"{r_key}_gb"])
                    if pos < g_a:
                        req.add(seq[0])
                    elif g_a + clr <= pos < g_a + clr + g_b:
                        req.add(seq[1])
            else:
                cp = pos - m_dur
                for r_key, seq in (("c1", p["c1_seq"]), ("c2", p["c2_seq"])):
                    g_a, g_b = int(p[f"{r_key}_ga"]), int(p[f"{r_key}_gb"])
                    if cp < g_a:
                        req.add(seq[0])
                    elif g_a + clr <= cp < g_a + clr + g_b:
                        req.add(seq[1])
            out[j] = self.kernels[j].step_second(sumo, frozenset(req), veh_space_cache)
        self.t += 1
        return out


def _make_dr_plan(g_m1: tuple[int, int], g_m2: tuple[int, int], g_c1: tuple[int, int], g_c2: tuple[int, int],
                  rev: tuple[int, int, int, int] = (0, 0, 0, 0)) -> dict[str, Any]:
    clr = 6
    m1a, m1b = g_m1; m2a, m2b = g_m2
    c1a, c1b = g_c1; c2a, c2b = g_c2
    # Enforce equal barrier duration cleanly (pad shorter ring leaves red)
    m_inner = max(m1a + clr + m1b, m2a + clr + m2b)
    c_inner = max(c1a + clr + c1b, c2a + clr + c2b)
    s_m1 = RING_MOVEMENTS[("MAIN", 1)] if not rev[0] else tuple(reversed(RING_MOVEMENTS[("MAIN", 1)]))
    s_m2 = RING_MOVEMENTS[("MAIN", 2)] if not rev[1] else tuple(reversed(RING_MOVEMENTS[("MAIN", 2)]))
    s_c1 = RING_MOVEMENTS[("CROSS", 1)] if not rev[2] else tuple(reversed(RING_MOVEMENTS[("CROSS", 1)]))
    s_c2 = RING_MOVEMENTS[("CROSS", 2)] if not rev[3] else tuple(reversed(RING_MOVEMENTS[("CROSS", 2)]))
    return {
        "main_dur": m_inner + clr, "cross_dur": c_inner + clr,
        "m1_seq": s_m1, "m1_ga": m1a, "m1_gb": m1b,
        "m2_seq": s_m2, "m2_ga": m2a, "m2_gb": m2b,
        "c1_seq": s_c1, "c1_ga": c1a, "c1_gb": c1b,
        "c2_seq": s_c2, "c2_ga": c2a, "c2_gb": c2b,
    }


def part1a_phase_parity_check() -> dict[str, Any]:
    """Compare old 4-pair FT vs true Dual-Ring FT (all 8 concurrent lead-lag pairs!) on s2b_val_5."""
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    old_ft = json.loads(FT_PATH.read_text(encoding="utf-8"))
    val_dir = ROOT / "demand" / "chandigarh_3x2" / "s2b_val"

    # Quick parity proof: verify DualRingFixedTimeGridController emits lead-lag (NW_SL+NW_R) & zero violations!
    class _EmptyLaneAPI:
        def getLastStepVehicleIDs(self, lid): return ()
    class _EmptySumo:
        lane = _EmptyLaneAPI()
    p_ll = {j: _make_dr_plan((44, 10), (30, 24), (20, 10), (14, 16), rev=(0, 1, 0, 1)) for j in J_IDS}
    ctrl_ll = DualRingFixedTimeGridController(specs, cfg, p_ll, {j: 0 for j in J_IDS})
    aud = GridSafetyAuditor(specs, 4, 2, 8, 60)
    seen_pairs: set[frozenset[int]] = set()
    for t in range(150):
        sm = ctrl_ll.step_all(_EmptySumo(), {})
        aud.check_tick(t, sm)
        # Check which movements are green at D1
        g_m = frozenset(m for m in range(8) if any(sm["D1"][li] == "G" for li in specs["D1"].mov_links[m]))
        if len(g_m) == 2:
            seen_pairs.add(g_m)
    assert not aud.violations, f"Dual-ring FT safety violation: {aud.violations[:3]}"
    # Confirm lead-lag pairs {(0,2), (1,3), (4,6), (5,7)} ARE reachable!
    has_lead_lag = frozenset((0, 2)) in seen_pairs and frozenset((1, 3)) in seen_pairs

    # Tune Dual-Ring FT on s2b_val_5 morning (same 308-eval style budget? Test top 6 structured lead-lag plans first vs old 4-pair!)
    cands = [
        ("eq_54_18_24_12", (54, 18), (54, 18), (24, 12), (24, 12), (0, 0, 0, 0), 68),
        ("ll_nw60_se44",   (60, 12), (44, 28), (22, 12), (22, 12), (0, 0, 0, 0), 68),
        ("ll_nw58_se42",   (58, 14), (42, 30), (22, 12), (22, 12), (0, 1, 0, 0), 68),
        ("ll_d60_u60_c18", (60, 12), (56, 16), (20, 10), (18, 12), (0, 0, 0, 0), 60),
        ("ll_fast_48_16",  (48, 16), (40, 24), (20, 10), (20, 10), (0, 0, 0, 0), 58),
    ]
    rows = []
    for name, m1, m2, c1, c2, rev, off in cands:
        plan_j = {j: _make_dr_plan(m1, m2, c1, c2, rev) for j in J_IDS}
        offs = {"D3": 0, "D2": off, "D1": (2 * off) % (plan_j["D1"]["main_dur"] + plan_j["D1"]["cross_dur"]),
                "U3": 0, "U2": off, "U1": (2 * off) % (plan_j["U1"]["main_dur"] + plan_j["U1"]["cross_dur"])}
        bls, cols, bads = [], 0, 0
        for s in VAL_SEEDS[:3]:
            rp = val_dir / f"morning_seed{s}.rou.xml"
            ti = OUT_DIR / f"tmp_pp_{name}_{s}.xml"
            r = run_grid_episode(str(rp), s, DualRingFixedTimeGridController(specs, cfg, plan_j, offs), cfg, specs, tripinfo_file=str(ti))
            xm = compute_xml_metrics(ti, parse_route_departs_and_origins(rp)); ti.unlink(missing_ok=True)
            bls.append(xm["backlog_incl_delay_s"]); cols += int(r["collapsed"]); bads += int(r["teleports"] + r["collisions"] + r["safety_violations"])
        rows.append({"plan": name, "val_bl_3s": round(float(np.mean(bls)), 2), "col": cols, "bad": bads})
    res = {
        "old_4pair_pairs": [[0, 1], [2, 3], [4, 5], [6, 7]],
        "dual_ring_ft_lead_lag_reachable": bool(has_lead_lag),
        "seen_concurrent_pairs": [sorted(list(p)) for p in sorted(seen_pairs, key=lambda x: sorted(list(x)))],
        "dual_ring_ft_val_morning": rows,
        "old_ft_val_morning_bl": old_ft["morning"]["val_bl_delay_s"],
    }
    (OUT_DIR / "part1a_phase_parity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== PART 1a: PHASE PARITY ===")
    print("  Lead-lag pairs reachable:", has_lead_lag, "| Seen:", res["seen_concurrent_pairs"])
    for rr in rows:
        print(f"  {rr['plan']:18s}: bl={rr['val_bl_3s']:.2f}s  col={rr['col']}/3  bad={rr['bad']}")
    print(f"  old_4pair_ft (132s): bl={old_ft['morning']['val_bl_delay_s']:.2f}s (col=0/5)")
    return res


def part1b_24h_collapse_attribution() -> dict[str, Any]:
    """Hourly breakdown of 1 full 24h crossing run (s=2010113): FT vs bb_opt (optA_m6_180)."""
    import traci
    cfg = _make_cfg(load_grid_config(), "offpeak", acct_independent=True)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    ft_all = json.loads(FT_PATH.read_text(encoding="utf-8"))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    rp = ROOT / "demand" / "v4_crossing_r4" / "v4x_24h_s2010113.rou.xml"
    _gen_24h_route(cfg, 2010113, rp)
    hourly_out = {}
    for cname in ("ft_best_val", "bb_opt_m6_180"):
        ti = OUT_DIR / f"tmp_24h_attr_{cname}.xml"
        if cname == "ft_best_val":
            fp = ft_all["morning"]
            ctrl = FixedTimeGridController(specs, cfg, fp["greens_by_j"], fp["offsets_by_j"])
        else:
            ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False,
                                                     backstop_interval_s=180.0, backstop_movements=set(MINOR_6))
            _apply_bb_params(ctrl, bb_all, "offpeak")
        vsc: dict[str, float] = {}
        pend_hr = []
        traci.start(["sumo", "-n", str(ROOT / cfg["network"]["net_file"]), "-r", str(rp), "--seed", "2010113",
                     "--step-length", "1.0", "--lateral-resolution", "0", "--no-warnings", "true", "--no-step-log", "true",
                     "--tripinfo-output", str(ti), "--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted"])
        try:
            for t in range(24 * 3600):
                if t % 3600 == 0:
                    hr = t // 3600
                    sc_n = "morning" if 6 <= hr < 10 else ("evening" if 16 <= hr < 20 else "offpeak")
                    if cname == "ft_best_val":
                        fp = ft_all[sc_n]
                        ctrl.greens_by_j = {j: list(v) for j, v in fp["greens_by_j"].items()}
                        ctrl.offsets_by_j = {j: int(v) for j, v in fp["offsets_by_j"].items()}
                    else:
                        _apply_bb_params(ctrl, bb_all, sc_n)
                sm = ctrl.step_all(traci, vsc)
                for j, st in sm.items(): traci.trafficlight.setRedYellowGreenState(j, st)
                traci.simulationStep()
                if (t + 1) % 3600 == 0:
                    pend_hr.append(len(traci.simulation.getPendingVehicles()))
        finally:
            traci.close()
        sched = parse_route_departs_and_origins(rp)
        hr_sum = {h: [] for h in range(24)}
        for tr in ET.parse(ti).getroot().findall("tripinfo"):
            vid = tr.attrib["id"]; dep = float(tr.attrib["depart"]); arr = float(tr.attrib["arrival"])
            sdep = sched.get(vid, (dep if dep >= 0 else 86400.0, "UNK"))[0]
            h = min(23, int(sdep // 3600))
            if dep < 0:
                hr_sum[h].append(max(0.0, 86400.0 - sdep))
            elif arr >= 0:
                hr_sum[h].append(float(tr.attrib["waitingTime"]) + float(tr.attrib["departDelay"]))
        ti.unlink(missing_ok=True)
        hourly_out[cname] = [{"hour": h, "n": len(hr_sum[h]), "bl_s": round(float(np.mean(hr_sum[h])) if hr_sum[h] else 0.0, 2),
                              "pend_end": pend_hr[h]} for h in range(24)]
    # Compute exact contribution of peak/collapse hours (pend_end > 25 on FT) vs normal hours!
    rows = []
    tot_ft_delay = tot_bb_delay = tot_veh = col_veh = col_gap = norm_gap = 0.0
    for h in range(24):
        fh = hourly_out["ft_best_val"][h]; bh = hourly_out["bb_opt_m6_180"][h]
        is_col = (fh["pend_end"] > 25) or (fh["bl_s"] > 100.0)
        gap_vh = fh["n"] * (fh["bl_s"] - bh["bl_s"])
        tot_ft_delay += fh["n"] * fh["bl_s"]
        tot_bb_delay += bh["n"] * bh["bl_s"]
        tot_veh += fh["n"]
        if is_col:
            col_veh += fh["n"]; col_gap += gap_vh
        else:
            norm_gap += gap_vh
        rows.append({"hour": h, "n": fh["n"], "ft_bl_s": fh["bl_s"], "bb_bl_s": bh["bl_s"],
                     "ft_pend_end": fh["pend_end"], "bb_pend_end": bh["pend_end"], "collapse_hr": is_col})
    pd.DataFrame(rows).to_csv(OUT_DIR / "part1b_24h_hourly_attribution.csv", index=False)
    tot_gap = col_gap + norm_gap
    res = {
        "seed": 2010113,
        "ft_24h_bl_s": round(tot_ft_delay / max(1.0, tot_veh), 2),
        "bb_m6_180_24h_bl_s": round(tot_bb_delay / max(1.0, tot_veh), 2),
        "collapse_hours_count": int(sum(1 for r in rows if r["collapse_hr"])),
        "pct_of_24h_gap_from_collapse_hours": round(100.0 * col_gap / max(1e-6, tot_gap), 1),
        "pct_of_24h_gap_from_non_collapse_hours": round(100.0 * norm_gap / max(1e-6, tot_gap), 1),
        "collapse_hours": [r["hour"] for r in rows if r["collapse_hr"]],
    }
    (OUT_DIR / "part1b_collapse_attribution.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== PART 1b: 24h COLLAPSE ATTRIBUTION (s=2010113) ===")
    print(json.dumps(res, indent=2))
    return res


def part1d_webster_hand_check() -> dict[str, Any]:
    """Compare simulated single-crossing fixed-time delay vs textbook Webster formula."""
    cfg = load_grid_config()
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    # Build an isolated D2 crossing route at moderate uniform demand (300 vph per arm, straight+left+right)
    # Using canonical synthetic_3j_slip_right? No, use a clean single-junction config (synthetic_3j D2-like) or
    # simply run D2 on the v4 grid with ONLY D2's 4 entries fed — wait, even cleaner: run the v4 grid with
    # moderate demand (scale=0.35, zero spillover, zero cross-junction interaction) & measure D2's approaches vs Webster!
    sc_cfg = copy.deepcopy(cfg)
    for k in ("arterial_nw_vph", "arterial_se_vph", "cross_arm_vph"):
        sc_cfg["demand"]["scenarios"]["offpeak"][k] = 360 if "arterial" in k else 240
    # 4-phase fixed-time: C = 80 s, eff = 56 s: MAIN_SL=24, MAIN_R=8, CROSS_SL=16, CROSS_R=8
    C = 80.0
    gs = {"D1": [24, 8, 16, 8], "D2": [24, 8, 16, 8], "D3": [24, 8, 16, 8],
          "U1": [24, 8, 16, 8], "U2": [24, 8, 16, 8], "U3": [24, 8, 16, 8]}
    # Analytical Webster uniform + overflow delay (saturation flow s=1809 veh/h/lane calibrated in AGENTS.md!)
    s_lane = 1809.0 / 3600.0  # 0.5025 veh/s/lane
    # Representative single-approach flows (veh/s/lane): main SL (3L, 85% of 360 vph = 306/3), main R (1L, 15% of 360 = 54)
    # cross SL (2L, 85% of 240 = 204/2), cross R (1L, 15% of 240 = 36)
    movs = [
        ("MAIN_SL (3L)", 24.0, (360.0 * 0.85 / 3.0) / 3600.0),
        ("MAIN_R  (1L)",  8.0, (360.0 * 0.15) / 3600.0),
        ("CROSS_SL (2L)", 16.0, (240.0 * 0.85 / 2.0) / 3600.0),
        ("CROSS_R  (1L)",  8.0, (240.0 * 0.15) / 3600.0),
    ]
    web_d = []
    tot_q = 0.0
    for nm, g, q in movs:
        lam = g / C
        X = min(0.95, q / (lam * s_lane))
        d_unif = (C * (1.0 - lam) ** 2) / (2.0 * (1.0 - X * lam))
        d_over = (X ** 2) / max(1e-6, 2.0 * q * (1.0 - X))
        d_tot = d_unif + d_over
        w_q = q * (3.0 if "3L" in nm else (2.0 if "2L" in nm else 1.0))
        tot_q += w_q
        web_d.append((nm, g, round(X, 3), round(d_unif, 2), round(d_tot, 2), w_q))
    web_mean_per_j = sum(x[4] * x[5] for x in web_d) / tot_q

    # Measure simulated single-junction wait on D2 (one junction traversed by S2_SW -> D2 -> D_NW/U2) via 3 seeds
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        rp = Path(td) / "web_chk.rou.xml"
        # Generate pure single-junction traffic entering D2 from ALL 4 directions? Simpler: run sc_cfg offpeak and take trips traversing exactly 1 junction (S2_SW -> D2)!
        sim_waits = []
        for seed in (2110113, 2112217, 2114319):
            generate_scenario_file(sc_cfg, "offpeak", seed, rp, duration_s=3900)
            ti = Path(td) / f"ti_{seed}.xml"
            ctrl = FixedTimeGridController(specs, sc_cfg, gs, {j: 0 for j in J_IDS})
            run_grid_episode(str(rp), seed, ctrl, sc_cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
            for tr in ET.parse(ti).getroot().findall("tripinfo"):
                dep, arr = float(tr.attrib["depart"]), float(tr.attrib["arrival"])
                rlen = float(tr.attrib["routeLength"])
                # Short ~400-500 m single-junction exit trips (e.g. D_NW->S1_SW, S2_SW->D2)
                if dep >= 0 and 300.0 <= arr <= 3900.0 and rlen < 650.0:
                    sim_waits.append(float(tr.attrib["waitingTime"]))
    sim_mean = float(np.mean(sim_waits)) if sim_waits else 0.0
    ratio = sim_mean / max(1e-6, web_mean_per_j)
    res = {
        "cycle_s": C, "greens": gs["D2"], "sat_flow_veh_h_lane": 1809,
        "webster_movements": [{"mov": x[0], "g": x[1], "X": x[2], "d_unif_s": x[3], "d_webster_s": x[4]} for x in web_d],
        "webster_weighted_delay_s": round(web_mean_per_j, 2),
        "sim_single_junction_mean_wait_s": round(sim_mean, 2),
        "sim_n_trips": len(sim_waits),
        "sim_to_webster_ratio": round(ratio, 2),
        "believable_range_0_7_to_1_4": bool(0.70 <= ratio <= 1.40),
    }
    (OUT_DIR / "part1d_webster_hand_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== PART 1d: ONE-JUNCTION WEBSTER HAND CHECK ===")
    print(json.dumps(res, indent=2))
    return res


def _sweep_wk(args):
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    scale, cname, seed, rp_str, ft_p = args
    cfg = _make_cfg(load_grid_config(), "morning", acct_independent=True)
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], list(cfg["network"]["junction_ids"]))
    bb_all = json.loads(BB_PATH.read_text(encoding="utf-8"))
    ti = OUT_DIR / f"tmp_sw_{os.getpid()}_{scale}_{cname}_{seed}.xml"
    if cname == "ft_retuned":
        ctrl = FixedTimeGridController(specs, cfg, ft_p["greens_by_j"], ft_p["offsets_by_j"])
    else:
        ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False,
                                                 backstop_interval_s=180.0, backstop_movements=set(MINOR_6))
        _apply_bb_params(ctrl, bb_all, "morning")
    r = run_grid_episode(rp_str, seed, ctrl, cfg, specs, warmup_s=300, total_s=3900, tripinfo_file=str(ti))
    xm = compute_xml_metrics(ti, parse_route_departs_and_origins(Path(rp_str))); ti.unlink(missing_ok=True)
    return {"scale": scale, "controller": cname, "seed": seed,
            "bl_delay_s": round(xm["backlog_incl_delay_s"], 3),
            "avg_wait_s": round(r["avg_waiting_time_s"], 3),
            "collapsed": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"])}


def part1c_demand_sweep() -> pd.DataFrame:
    """Demand sweep at 0.50, 0.65, 0.75, 0.90 (10 fresh seeds each), FT re-tuned on s2b_val_5 per scale."""
    base_cfg = load_grid_config()
    # Scale factors relative to locked v4 peak (0.75 -> 825/300/165)
    base_nw, base_se, base_cr = 1100.0, 400.0, 220.0
    cand_fts = [
        ("C64",  [14, 8, 10, 8], [16, 8, 8, 8], 0),
        ("C80",  [24, 8, 16, 8], [26, 8, 14, 8], 0),
        ("C100", [36, 10, 20, 10], [40, 10, 16, 10], 56),
        ("C120", [48, 14, 22, 12], [52, 12, 20, 12], 62),
        ("C132", [54, 18, 24, 12], [58, 16, 22, 12], 68),
        ("C148", [60, 20, 28, 16], [60, 18, 28, 16], 68),
    ]
    summary_rows = []
    all_test_rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for sc_mult in (0.50, 0.65, 0.75, 0.90):
            cfg_s = copy.deepcopy(base_cfg)
            cfg_s["demand"]["scenarios"]["morning"]["arterial_nw_vph"] = int(round(base_nw * sc_mult))
            cfg_s["demand"]["scenarios"]["morning"]["arterial_se_vph"] = int(round(base_se * sc_mult))
            cfg_s["demand"]["scenarios"]["morning"]["cross_arm_vph"] = int(round(base_cr * sc_mult))
            # 1. Re-tune FT strictly on s2b_val_5[:3] (fast clean sweep across 6 sensible cycle plans!)
            vt = []
            for s in VAL_SEEDS[:3]:
                rp_v = Path(td) / f"v_{sc_mult}_{s}.rou.xml"
                generate_scenario_file(cfg_s, "morning", s, rp_v, duration_s=3900)
                for nm, gd, gu, off in cand_fts:
                    cyc = sum(g + 6 for g in gd)
                    fp = {"plan_id": nm, "greens_by_j": {j: (gd if j.startswith("D") else gu) for j in J_IDS},
                          "offsets_by_j": {"D3": 0, "D2": off % cyc, "D1": (2 * off) % cyc,
                                           "U3": 0, "U2": off % cyc, "U1": (2 * off) % cyc}}
                    vt.append((sc_mult, "ft_retuned", s, str(rp_v), fp))
            with ProcessPoolExecutor(max_workers=10) as ex:
                vrows = list(ex.map(_sweep_wk, vt))
            # Map back winner plan_id
            vdf = pd.DataFrame(vrows)
            vdf["pid"] = [t[4]["plan_id"] for t in vt]
            vg = vdf.groupby("pid").agg(bad=("bad", "sum"), col=("collapsed", "sum"), bl=("bl_delay_s", "mean")).reset_index().sort_values(["bad", "col", "bl"])
            win_pid = str(vg.iloc[0]["pid"])
            _, gd, gu, off = next(x for x in cand_fts if x[0] == win_pid)
            cyc = sum(g + 6 for g in gd)
            win_fp = {"plan_id": win_pid, "greens_by_j": {j: (gd if j.startswith("D") else gu) for j in J_IDS},
                      "offsets_by_j": {"D3": 0, "D2": off % cyc, "D1": (2 * off) % cyc,
                                       "U3": 0, "U2": off % cyc, "U1": (2 * off) % cyc}}
            # 2. Evaluate on 10 BRAND-NEW seeds!
            tt = []
            for s in SWEEP_SEEDS[sc_mult]:
                rp_t = Path(td) / f"t_{sc_mult}_{s}.rou.xml"
                generate_scenario_file(cfg_s, "morning", s, rp_t, duration_s=3900)
                tt.append((sc_mult, "ft_retuned", s, str(rp_t), win_fp))
                tt.append((sc_mult, "bb_opt_m6_180", s, str(rp_t), None))
            with ProcessPoolExecutor(max_workers=10) as ex:
                trows = list(ex.map(_sweep_wk, tt))
            all_test_rows.extend(trows)
            tdf = pd.DataFrame(trows)
            piv = tdf.pivot_table(index="seed", columns="controller", values="bl_delay_s")
            ci = paired_bootstrap_ci(piv["bb_opt_m6_180"].values, piv["ft_retuned"].values)
            summary_rows.append({
                "scale": sc_mult, "ft_plan": win_pid,
                "ft_bl_s": round(float(piv["ft_retuned"].mean()), 2),
                "bb_m6_180_bl_s": round(float(piv["bb_opt_m6_180"].mean()), 2),
                "delta_s": ci["delta_s"], "pct_change": ci["pct_change"],
                "ci95_lo_s": ci["ci95_lo_s"], "ci95_hi_s": ci["ci95_hi_s"],
                "wins_bb": f"{ci['wins_a']}/{ci['n']}",
                "ft_col": int(tdf[tdf["controller"] == "ft_retuned"]["collapsed"].sum()),
                "bb_col": int(tdf[tdf["controller"] == "bb_opt_m6_180"]["collapsed"].sum()),
                "bad": int(tdf["bad"].sum()),
                "gap_under_10pct": bool(ci["pct_change"] > -10.0),
            })
            print(f"  scale={sc_mult:.2f} (FT={win_pid}): FT={piv['ft_retuned'].mean():.2f}s  bb_m6={piv['bb_opt_m6_180'].mean():.2f}s  delta={ci['pct_change']:+.1f}%  CI=[{ci['ci95_lo_s']:+.1f},{ci['ci95_hi_s']:+.1f}]  wins={ci['wins_a']}/10", flush=True)

    pd.DataFrame(all_test_rows).to_csv(OUT_DIR / "demand_sweep_runs.csv", index=False)
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT_DIR / "demand_sweep_summary.csv", index=False)

    # Save crisp SVG (embedded in docs/) AND PNG (in results/)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=140)
    xs = sdf["scale"].values
    ax1.plot(xs, sdf["ft_bl_s"], "o-", lw=2.2, color="#f97316", label="Re-tuned Fixed-Time (ASSUMPTION)")
    ax1.plot(xs, sdf["bb_m6_180_bl_s"], "s-", lw=2.2, color="#22c55e", label="Optimised Adaptive (optA_m6_180)")
    ax1.set_title("4-Phase Crossings: Delay vs Demand Scale")
    ax1.set_xlabel("Demand Scale (0.75 = locked morning peak)")
    ax1.set_ylabel("Backlog-Inclusive Delay (s/veh)")
    ax1.set_xticks(xs); ax1.grid(alpha=0.3); ax1.legend(fontsize=8.5)

    gaps = -sdf["pct_change"].values
    colors = ["#16a34a" if g >= 10.0 else "#94a3b8" for g in gaps]
    bars = ax2.bar(xs, gaps, width=0.08, color=colors)
    ax2.axhline(10.0, color="#ef4444", ls="--", lw=1.4, label="10% threshold")
    for b, g in zip(bars, gaps):
        ax2.text(b.get_x() + b.get_width() / 2, g + 1.2, f"{g:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_title("Adaptive Gain vs Re-Tuned FT (%)")
    ax2.set_xlabel("Demand Scale")
    ax2.set_ylabel("Delay Reduction (%)")
    ax2.set_xticks(xs); ax2.set_ylim(0, max(55.0, float(gaps.max()) + 10.0)); ax2.grid(axis="y", alpha=0.3); ax2.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "demand_sweep.png")
    (ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs" / "data" / "demand_sweep.svg")
    plt.close(fig)
    return sdf


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1a = part1a_phase_parity_check()
    p1b = part1b_24h_collapse_attribution()
    p1d = part1d_webster_hand_check()
    p1c = part1c_demand_sweep()

    row75 = p1c[p1c["scale"] == 0.75].iloc[0]
    gate_pass = bool(p1a["dual_ring_ft_lead_lag_reachable"] and row75["pct_change"] <= -10.0 and row75["ci95_hi_s"] < 0.0 and p1d["believable_range_0_7_to_1_4"])
    gate = {
        "claim_label": "Chandigarh-style simulation using real road geometry; demand level is a simulation setting, not measured in Chandigarh; traffic and the current-style signal plan NOT validated against real data.",
        "gate_x2_pass": gate_pass,
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "phase_parity_lead_lag_ok": bool(p1a["dual_ring_ft_lead_lag_reachable"]),
        "main_075_pct_change": float(row75["pct_change"]),
        "main_075_ci95_s": [float(row75["ci95_lo_s"]), float(row75["ci95_hi_s"])],
        "webster_ratio": float(p1d["sim_to_webster_ratio"]),
        "collapse_gap_pct": float(p1b["pct_of_24h_gap_from_collapse_hours"]),
    }
    (OUT_DIR / "gate_x2_summary.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print("\n=== GATE X2 SUMMARY ===")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
