"""Part 2 (v5): Tune (a) CURRENT-STYLE Fixed-Time (90-120s cycle, Webster splits, ASSUMPTION)
and (c) BB-Opt Coordinated Actuated (non-AI, full freedom: ext, gap, caps, cycle, offsets, cs)
strictly on v5_val_5 ([1120113..1128531]).
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
    run_roundabout_episode,
)

NET = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6.net.xml"
META = ROOT / "network" / "chandigarh_rb6" / "chandigarh_rb6_meta.json"
CFG_PATH = ROOT / "config" / "chandigarh_rb6.toml"
OUT_DIR = ROOT / "results" / "v5_roundabouts" / "part2"
VAL_DIR = ROOT / "demand" / "v5_rb6" / "val"
VAL_SEEDS = (1120113, 1122217, 1124319, 1126429, 1128531)
SCENARIOS = ("morning", "evening", "offpeak")


def compute_bl_delay(ti_path: Path, route_path: Path, warmup_s: float = 300.0, total_s: float = 3900.0) -> tuple[float, dict[str, float]]:
    sched: dict[str, tuple[float, str]] = {}
    for v in ET.parse(route_path).getroot().findall("vehicle"):
        rt = v.find("route")
        orig = rt.attrib["edges"].split()[0] if rt is not None else "UNK"
        sched[v.attrib["id"]] = (float(v.attrib["depart"]), orig)
    vals: list[float] = []
    by_o: dict[str, list[float]] = {}
    for tr in ET.parse(ti_path).getroot().findall("tripinfo"):
        vid = tr.attrib["id"]
        dep = float(tr.attrib["depart"])
        arr = float(tr.attrib["arrival"])
        sdep, orig = sched.get(vid, (dep if dep >= 0 else total_s, "UNK"))
        if dep < 0.0:
            d = max(0.0, total_s - sdep)
            vals.append(d); by_o.setdefault(orig, []).append(d)
        elif arr < 0.0:
            if sdep >= warmup_s:
                d = float(tr.attrib["waitingTime"]) + float(tr.attrib["departDelay"])
                vals.append(d); by_o.setdefault(orig, []).append(d)
        elif warmup_s <= arr <= total_s:
            d = float(tr.attrib["waitingTime"]) + float(tr.attrib["departDelay"])
            vals.append(d); by_o.setdefault(orig, []).append(d)
    return (float(np.mean(vals)) if vals else 0.0, {k: float(np.mean(v)) for k, v in by_o.items()})


def _ft_offsets(sc: str, cyc: int, step_off: int) -> dict[str, int]:
    s1 = int(step_off) % int(cyc)
    s2 = (2 * int(step_off)) % int(cyc)
    if sc == "morning":  # heavy NW: D3 -> D2 -> D1, U3 -> U2 -> U1
        return {"D3": 0, "D2": s1, "D1": s2, "U3": 0, "U2": s1, "U1": s2}
    return {"D1": 0, "D2": s1, "D3": s2, "U1": 0, "U2": s1, "U3": s2}


def _ft_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    sc, seed, cyc, gm_d, gm_u, off = task["sc"], task["seed"], task["cyc"], task["gm_d"], task["gm_u"], task["off"]
    # 2 phases -> total clearance = 2 * (4+2) = 12 s
    gc_d = max(8, min(60, cyc - 12 - gm_d))
    gc_u = max(8, min(60, cyc - 12 - gm_u))
    greens = {"D1": (gm_d, gc_d), "D2": (gm_d, gc_d), "D3": (gm_d, gc_d),
              "U1": (gm_u, gc_u), "U2": (gm_u, gc_u), "U3": (gm_u, gc_u)}
    offsets = _ft_offsets(sc, cyc, off)
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_ft_{os.getpid()}_{sc}_{seed}_{cyc}_{gm_d}_{gm_u}_{off}.xml"
    r = run_roundabout_episode(NET, rp, seed, FixedTimeRoundaboutController(specs, greens, offsets), specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {
        "sc": sc, "seed": seed, "cyc": cyc, "gm_d": gm_d, "gm_u": gm_u, "gc_d": gc_d, "gc_u": gc_u, "off": off,
        "pid": f"C{cyc}_D{gm_d}_U{gm_u}_O{off}", "bl": bl, "wait": r["avg_waiting_time_s"],
        "col": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"]),
    }


def apply_bb_rb6_params(ctrl: ActuatedRoundaboutController, p: dict[str, Any]) -> None:
    d_caps = [int(x) for x in p["d_caps"]]
    u_caps = [int(x) for x in p["u_caps"]]
    cyc = float(p["cycle_s"])
    ctrl.apply_tuner_params(
        entry_caps_by_j={"D1": d_caps, "D2": d_caps, "D3": d_caps, "U1": u_caps, "U2": u_caps, "U3": u_caps},
        ext_by_j={j: float(p["d_ext"] if j.startswith("D") else p["u_ext"]) for j in ctrl.j_ids},
        gap_by_j={j: float(p["d_gap"] if j.startswith("D") else p["u_gap"]) for j in ctrl.j_ids},
        offsets_by_j={
            "D1": 0.0, "D2": float(p["off_d2"]) % cyc, "D3": float(p["off_d3"]) % cyc,
            "U1": float(p["off_u1"]) % cyc, "U2": float(p["off_u2"]) % cyc, "U3": float(p["off_u3"]) % cyc,
        },
        cycle_s=cyc,
        coord_strength=float(p["coord_strength"]),
    )


def _sample_bb(rng: np.random.Generator, sc: str, base: dict[str, Any] | None = None, sigma: float = 0.5) -> dict[str, Any]:
    is_off = (sc == "offpeak")
    m_lo, m_hi = (16, 48) if is_off else (44, 60)
    c_lo, c_hi = (10, 30) if is_off else (14, 28)
    if base is None:
        cyc = int(rng.integers(55, 115)) if is_off else int(rng.integers(75, 115))
        return {
            "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])),
            "d_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])),
            "u_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])),
            "d_caps": [int(rng.integers(m_lo, m_hi + 1)), int(rng.integers(m_lo, m_hi + 1)),
                       int(rng.integers(c_lo, c_hi + 1)), int(rng.integers(c_lo, c_hi + 1))],
            "u_caps": [int(rng.integers(m_lo, m_hi + 1)), int(rng.integers(m_lo, m_hi + 1)),
                       int(rng.integers(c_lo, c_hi + 1)), int(rng.integers(c_lo, c_hi + 1))],
            "cycle_s": cyc,
            "coord_strength": round(float(rng.uniform(0.0, 0.85)), 3),
            "off_d2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_d3": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u1": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u2": round(float(rng.uniform(0.0, cyc)), 1),
            "off_u3": round(float(rng.uniform(0.0, cyc)), 1),
        }
    cyc = int(np.clip(base["cycle_s"] + round(rng.normal(0, 12 * sigma)), 50, 125))
    return {
        "d_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["d_ext"],
        "u_ext": float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) if rng.random() < 0.25 else base["u_ext"],
        "d_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["d_gap"],
        "u_gap": float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])) if rng.random() < 0.25 else base["u_gap"],
        "d_caps": [int(np.clip(base["d_caps"][i] + round(rng.normal(0, 8 * sigma)), m_lo if i < 2 else c_lo, m_hi if i < 2 else c_hi)) for i in range(4)],
        "u_caps": [int(np.clip(base["u_caps"][i] + round(rng.normal(0, 8 * sigma)), m_lo if i < 2 else c_lo, m_hi if i < 2 else c_hi)) for i in range(4)],
        "cycle_s": cyc,
        "coord_strength": round(float(np.clip(base["coord_strength"] + rng.normal(0, 0.2 * sigma), 0.0, 1.0)), 3),
        "off_d2": round(float((base["off_d2"] + rng.normal(0, 15 * sigma)) % cyc), 1),
        "off_d3": round(float((base["off_d3"] + rng.normal(0, 15 * sigma)) % cyc), 1),
        "off_u1": round(float((base["off_u1"] + rng.normal(0, 15 * sigma)) % cyc), 1),
        "off_u2": round(float((base["off_u2"] + rng.normal(0, 15 * sigma)) % cyc), 1),
        "off_u3": round(float((base["off_u3"] + rng.normal(0, 15 * sigma)) % cyc), 1),
    }


def _bb_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    specs = parse_roundabout_specs(NET, META)
    sc, seed, cid = task["sc"], task["seed"], task["cid"]
    ctrl = ActuatedRoundaboutController(specs)
    apply_bb_rb6_params(ctrl, task["params"])
    rp = VAL_DIR / f"{sc}_s{seed}.rou.xml"
    ti = OUT_DIR / f"tmp_bb_{os.getpid()}_{sc}_{cid}_{seed}.xml"
    r = run_roundabout_episode(NET, rp, seed, ctrl, specs, tripinfo_file=ti)
    bl, _ = compute_bl_delay(ti, rp)
    ti.unlink(missing_ok=True)
    return {"cid": cid, "sc": sc, "seed": seed, "bl": bl, "wait": r["avg_waiting_time_s"],
            "col": int(r["collapsed"]), "bad": int(r["teleports"] + r["collisions"] + r["safety_violations"])}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    for sc in SCENARIOS:
        sd = cfg["demand"]["scenarios"][sc]
        for s in VAL_SEEDS:
            rp = VAL_DIR / f"{sc}_s{s}.rou.xml"
            if not rp.exists():
                generate_rb6_route(rp, s, sd["arterial_nw_vph"], sd["arterial_se_vph"], sd["cross_arm_vph"])

    # (a) Tune CURRENT-STYLE Fixed-Time (cycle strictly in [90, 120] s, Webster-style splits, ASSUMPTION)
    print("[v5] Tuning (a) CURRENT-STYLE Fixed-Time (cycle 90-120s, ASSUMPTION) on v5_val_5...", flush=True)
    ft_tasks = []
    for sc in ("morning", "evening"):
        for cyc in (90, 102, 114):
            eff = cyc - 12
            for frac_d, frac_u in ((0.68, 0.72), (0.74, 0.72), (0.77, 0.72)):
                gm_d = max(8, min(60, int(round(eff * frac_d))))
                gm_u = max(8, min(60, int(round(eff * frac_u))))
                for off in (0, 45):
                    for s in VAL_SEEDS[:3]:
                        ft_tasks.append({"sc": sc, "seed": s, "cyc": cyc, "gm_d": gm_d, "gm_u": gm_u, "off": off})
    for cyc in (90, 102):
        eff = cyc - 12
        for frac in (0.58, 0.68):
            gm = max(8, min(60, int(round(eff * frac))))
            for off in (0, 45):
                for s in VAL_SEEDS[:3]:
                    ft_tasks.append({"sc": "offpeak", "seed": s, "cyc": cyc, "gm_d": gm, "gm_u": gm, "off": off})
    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_ft_worker, t) for t in ft_tasks]):
            rows.append(fut.result())
    fdf = pd.DataFrame(rows)
    best_ft: dict[str, Any] = {}
    for sc in SCENARIOS:
        g = fdf[fdf["sc"] == sc].groupby(["pid", "cyc", "gm_d", "gm_u", "gc_d", "gc_u", "off"]).agg(
            bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wait=("wait", "mean")
        ).reset_index().sort_values(["bad", "col", "bl"])
        # Confirm top-3 on all 5 val seeds
        ct = []
        for _, rr in g.head(3).iterrows():
            for s in VAL_SEEDS[3:]:
                ct.append({"sc": sc, "seed": s, "cyc": int(rr["cyc"]), "gm_d": int(rr["gm_d"]), "gm_u": int(rr["gm_u"]), "off": int(rr["off"])})
        with ProcessPoolExecutor(max_workers=10) as ex:
            rows_e = [fut.result() for fut in as_completed([ex.submit(_ft_worker, t) for t in ct])]
        sub_all = pd.concat([fdf[(fdf["sc"] == sc) & (fdf["pid"].isin(g.head(3)["pid"]))], pd.DataFrame(rows_e)], ignore_index=True)
        cg = sub_all.groupby(["pid", "cyc", "gm_d", "gm_u", "gc_d", "gc_u", "off"]).agg(
            bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wait=("wait", "mean")
        ).reset_index().sort_values(["bad", "col", "bl"])
        w = cg.iloc[0]
        cyc, off = int(w["cyc"]), int(w["off"])
        gm_d, gc_d, gm_u, gc_u = int(w["gm_d"]), int(w["gc_d"]), int(w["gm_u"]), int(w["gc_u"])
        best_ft[sc] = {
            "assumption": "ASSUMPTION: current-style fixed-time plan (cycle 90-120s, Webster splits, tuned on v5_val_5)",
            "plan_id": str(w["pid"]), "cycle_s": cyc, "offset_step_s": off,
            "greens_by_j": {"D1": [gm_d, gc_d], "D2": [gm_d, gc_d], "D3": [gm_d, gc_d],
                            "U1": [gm_u, gc_u], "U2": [gm_u, gc_u], "U3": [gm_u, gc_u]},
            "offsets_by_j": _ft_offsets(sc, cyc, off),
            "val_bl_s": round(float(w["bl"]), 3), "val_wait_s": round(float(w["wait"]), 3),
            "val_col": int(w["col"]), "val_bad": int(w["bad"]),
        }
        print(f"  CURRENT-STYLE FT [{sc}]: {w['pid']}  bl={w['bl']:.2f}s  wait={w['wait']:.2f}s  col={int(w['col'])}/5  bad={int(w['bad'])}", flush=True)
    (OUT_DIR / "current_style_ft_plans.json").write_text(json.dumps(best_ft, indent=2), encoding="utf-8")

    # (c) BB-Opt Coordinated Actuated (non-AI, full freedom: ext, gap, caps, cycle, offsets, cs)
    rng = np.random.default_rng(20261222)
    best_bb: dict[str, Any] = {}
    for sc in SCENARIOS:
        print(f"[v5] BB-Opt optimising '{sc}' (2 gens x 18 cands x 3 val seeds + top-4 x 5 val seeds)...", flush=True)
        elites: list[dict[str, Any]] = []
        best_sc = (999, 999, 1e9)
        best_c = None
        for gen in range(2):
            cands = [_sample_bb(rng, sc, None if (gen == 0 or not elites) else elites[k % len(elites)],
                                sigma=max(0.35, 0.85 - 0.35 * gen)) for k in range(18)]
            bt = [{"cid": gen * 100 + k, "sc": sc, "seed": s, "params": cands[k]} for k in range(18) for s in VAL_SEEDS[:3]]
            brows = []
            with ProcessPoolExecutor(max_workers=10) as ex:
                for fut in as_completed([ex.submit(_bb_worker, t) for t in bt]):
                    brows.append(fut.result())
            bdf = pd.DataFrame(brows)
            bg = bdf.groupby("cid").agg(bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")).reset_index().sort_values(["bad", "col", "bl"])
            elites = [cands[int(c) % 100] for c in list(bg.head(4)["cid"])]
            br = bg.iloc[0]
            print(f"  gen {gen}: best_3s bl={br['bl']:.2f}s  wait={br['wt']:.2f}s  col={int(br['col'])}/3  bad={int(br['bad'])}", flush=True)
            if (int(br["bad"]), int(br["col"]), float(br["bl"])) < best_sc:
                best_sc = (int(br["bad"]), int(br["col"]), float(br["bl"]))
                best_c = cands[int(br["cid"]) % 100]
        pool = [best_c] + elites[:3]
        ct = [{"cid": i, "sc": sc, "seed": s, "params": pool[i]} for i in range(len(pool)) for s in VAL_SEEDS]
        with ProcessPoolExecutor(max_workers=10) as ex:
            crows = [fut.result() for fut in as_completed([ex.submit(_bb_worker, t) for t in ct])]
        cg = pd.DataFrame(crows).groupby("cid").agg(bad=("bad", "sum"), col=("col", "sum"), bl=("bl", "mean"), wt=("wait", "mean")).reset_index().sort_values(["bad", "col", "bl"])
        win = cg.iloc[0]
        best_bb[sc] = pool[int(win["cid"])]
        best_bb[sc]["val_bl_s"] = round(float(win["bl"]), 3)
        best_bb[sc]["val_wait_s"] = round(float(win["wt"]), 3)
        best_bb[sc]["val_col"] = int(win["col"])
        best_bb[sc]["val_bad"] = int(win["bad"])
        print(f"  -> CONFIRMED BB-Opt [{sc}]: bl={win['bl']:.2f}s  wait={win['wt']:.2f}s  col={int(win['col'])}/5  bad={int(win['bad'])}", flush=True)
    (OUT_DIR / "bb_opt_rb6_params.json").write_text(json.dumps(best_bb, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
