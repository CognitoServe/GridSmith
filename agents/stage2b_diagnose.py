"""Part 1 (Stage 2b) diagnostics on existing Stage 2 eval runs & tripinfo XMLs.

Re-reports all 210 Stage 2 eval runs with:
  - backlog-inclusive delay (departDelay + waitingTime across finished, unfinished,
    AND undeparted vehicles using scheduled depart time from route XML)
  - per-approach waits (all 10 outer entry stubs)
  - detailed root-cause diagnosis of the 4 frozen Stage D v2 collapses
  - variance breakdown of the 3 retuned joint 6-junction PPO seeds
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVAL_CSV = ROOT / "results" / "chandigarh_3x2" / "stage2_full_eval_runs.csv"
EVAL_DEMAND_DIR = ROOT / "demand" / "chandigarh_3x2" / "eval"
OUT_DIR = ROOT / "results" / "chandigarh_3x2" / "stage2b"

WARMUP_S = 300.0
TOTAL_S = 3900.0


def parse_route_departs_and_origins(route_path: Path) -> dict[str, tuple[float, str]]:
    """Map vehicle id -> (scheduled_depart_s, origin_edge)."""
    out: dict[str, tuple[float, str]] = {}
    root = ET.parse(route_path).getroot()
    for v in root.findall("vehicle"):
        vid = v.attrib["id"]
        dep = float(v.attrib["depart"])
        rt = v.find("route")
        edges = rt.attrib["edges"].split() if rt is not None else []
        orig = edges[0] if edges else "UNKNOWN"
        out[vid] = (dep, orig)
    return out


def compute_xml_metrics(
    ti_path: Path,
    sched_map: dict[str, tuple[float, str]],
    warmup_s: float = WARMUP_S,
    total_s: float = TOTAL_S,
) -> dict[str, Any]:
    """Compute exact tripinfo + backlog-inclusive delay + per-approach waits from raw XML."""
    root = ET.parse(ti_path).getroot()
    fin_wait: list[float] = []
    fin_dur: list[float] = []
    fin_dd: list[float] = []
    fin_bl_wait: list[float] = []
    all_bl_wait: list[float] = []
    all_bl_wait_by_orig: dict[str, list[float]] = {}
    undep_by_orig: dict[str, int] = {}
    unfin_by_orig: dict[str, int] = {}
    maxw_by_orig: dict[str, float] = {}
    max_w = 0.0
    max_bl_w = 0.0
    n_fin = n_unfin = n_undep = n_dem = 0

    for trip in root.findall("tripinfo"):
        vid = trip.attrib["id"]
        dep = float(trip.attrib["depart"])
        arr = float(trip.attrib["arrival"])
        wt = float(trip.attrib["waitingTime"])
        dur = float(trip.attrib["duration"])
        dd = float(trip.attrib["departDelay"])
        sched_dep, orig = sched_map.get(vid, (dep if dep >= 0.0 else total_s, "UNKNOWN"))

        # Check scheduled demand window [warmup_s, total_s]
        in_dem = (warmup_s <= sched_dep <= total_s)
        if in_dem:
            n_dem += 1

        if dep < 0.0:
            # Undeparted: waited outside the network from scheduled depart until total_s
            n_undep += 1
            undep_by_orig[orig] = undep_by_orig.get(orig, 0) + 1
            bl_w = max(0.0, total_s - sched_dep)
            if in_dem or sched_dep < total_s:
                all_bl_wait.append(bl_w)
                all_bl_wait_by_orig.setdefault(orig, []).append(bl_w)
                maxw_by_orig[orig] = max(maxw_by_orig.get(orig, 0.0), bl_w)
                max_bl_w = max(max_bl_w, bl_w)
        elif arr < 0.0:
            # Unfinished: waited dd to enter + wt stopped inside up to total_s
            n_unfin += 1
            unfin_by_orig[orig] = unfin_by_orig.get(orig, 0) + 1
            bl_w = wt + dd
            max_w = max(max_w, wt)
            max_bl_w = max(max_bl_w, bl_w)
            maxw_by_orig[orig] = max(maxw_by_orig.get(orig, 0.0), bl_w)
            if dep >= warmup_s or arr < 0.0:
                # Include any unfinished vehicle that departed during measured window or remained stuck at end
                if sched_dep >= warmup_s:
                    all_bl_wait.append(bl_w)
                    all_bl_wait_by_orig.setdefault(orig, []).append(bl_w)
        elif warmup_s <= arr <= total_s:
            n_fin += 1
            bl_w = wt + dd
            fin_wait.append(wt)
            fin_dur.append(dur)
            fin_dd.append(dd)
            fin_bl_wait.append(bl_w)
            all_bl_wait.append(bl_w)
            all_bl_wait_by_orig.setdefault(orig, []).append(bl_w)
            max_w = max(max_w, wt)
            max_bl_w = max(max_bl_w, bl_w)
            maxw_by_orig[orig] = max(maxw_by_orig.get(orig, 0.0), bl_w)

    out: dict[str, Any] = {
        "xml_avg_wait_s": float(np.mean(fin_wait)) if fin_wait else 0.0,
        "xml_avg_travel_s": float(np.mean(fin_dur)) if fin_dur else 0.0,
        "xml_avg_dd_s": float(np.mean(fin_dd)) if fin_dd else 0.0,
        "xml_fin_bl_delay_s": float(np.mean(fin_bl_wait)) if fin_bl_wait else 0.0,
        "backlog_incl_delay_s": float(np.mean(all_bl_wait)) if all_bl_wait else 0.0,
        "backlog_incl_max_s": float(max_bl_w),
        "xml_max_wait_s": float(max_w),
        "xml_fin_n": n_fin,
        "xml_unfin_n": n_unfin,
        "xml_undep_n": n_undep,
        "xml_dem_n": n_dem,
        "undep_by_orig": undep_by_orig,
        "unfin_by_orig": unfin_by_orig,
        "maxw_by_orig": maxw_by_orig,
    }
    for orig, vals in sorted(all_bl_wait_by_orig.items()):
        out[f"orig_wait_{orig}"] = float(np.mean(vals))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EVAL_CSV)

    sched_cache: dict[tuple[str, int], dict[str, tuple[float, str]]] = {}
    rows: list[dict[str, Any]] = []
    orig_rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        sc = str(row["scenario"])
        seed = int(row["seed"])
        ctrl = str(row["controller"])
        ti_path = ROOT / str(row["tripinfo_xml"])
        if (sc, seed) not in sched_cache:
            rp = EVAL_DEMAND_DIR / f"{sc}_seed{seed}.rou.xml"
            sched_cache[(sc, seed)] = parse_route_departs_and_origins(rp)
        xm = compute_xml_metrics(ti_path, sched_cache[(sc, seed)])
        rec = dict(row)
        for k, v in xm.items():
            if not k.startswith("orig_wait_") and k not in ("undep_by_orig", "unfin_by_orig", "maxw_by_orig"):
                rec[k] = round(v, 4) if isinstance(v, float) else v
        rows.append(rec)

        for k, v in xm.items():
            if k.startswith("orig_wait_"):
                orig = k[len("orig_wait_"):]
                orig_rows.append({
                    "controller": ctrl,
                    "scenario": sc,
                    "seed": seed,
                    "origin": orig,
                    "avg_bl_delay_s": round(v, 3),
                    "max_bl_delay_s": round(xm["maxw_by_orig"].get(orig, 0.0), 1),
                    "undeparted": xm["undep_by_orig"].get(orig, 0),
                    "unfinished": xm["unfin_by_orig"].get(orig, 0),
                })

    rdf = pd.DataFrame(rows)
    odf = pd.DataFrame(orig_rows)
    rdf.to_csv(OUT_DIR / "stage2_recomputed_with_backlog.csv", index=False)
    odf.to_csv(OUT_DIR / "stage2_per_approach_waits.csv", index=False)

    # Summary by controller
    ctrl_sum = rdf.groupby("controller").agg(
        avg_wait_s=("xml_avg_wait_s", "mean"),
        morning_wait=("xml_avg_wait_s", lambda s: rdf.loc[s.index][rdf.loc[s.index, "scenario"] == "morning"]["xml_avg_wait_s"].mean()),
        evening_wait=("xml_avg_wait_s", lambda s: rdf.loc[s.index][rdf.loc[s.index, "scenario"] == "evening"]["xml_avg_wait_s"].mean()),
        offpeak_wait=("xml_avg_wait_s", lambda s: rdf.loc[s.index][rdf.loc[s.index, "scenario"] == "offpeak"]["xml_avg_wait_s"].mean()),
        backlog_incl_s=("backlog_incl_delay_s", "mean"),
        m_bl_s=("backlog_incl_delay_s", lambda s: rdf.loc[s.index][rdf.loc[s.index, "scenario"] == "morning"]["backlog_incl_delay_s"].mean()),
        e_bl_s=("backlog_incl_delay_s", lambda s: rdf.loc[s.index][rdf.loc[s.index, "scenario"] == "evening"]["backlog_incl_delay_s"].mean()),
        o_bl_s=("backlog_incl_delay_s", lambda s: rdf.loc[s.index][rdf.loc[s.index, "scenario"] == "offpeak"]["backlog_incl_delay_s"].mean()),
        avg_dd_s=("xml_avg_dd_s", "mean"),
        max_bl_worst=("backlog_incl_max_s", "max"),
        collapsed=("collapsed", "sum"),
        tel=("teleports", "sum"),
        col=("collisions", "sum"),
        viol=("safety_violations", "sum"),
    ).reset_index()
    ctrl_sum.to_csv(OUT_DIR / "stage2_recomputed_summary.csv", index=False)
    print("=== STAGE 2 RE-REPORTED WITH BACKLOG-INCLUSIVE DELAY ===")
    print(ctrl_sum.round(2).to_string(index=False))

    # Per-approach mean table for actuated vs frozen_v2_zeroshot vs retuned_s630000
    print("\n=== PER-APPROACH BACKLOG-INCLUSIVE DELAY (MORNING / EVENING / OFFPEAK MEAN) ===")
    key_ctrls = ["actuated_dual_ring", "frozen_stage_d_v2_zeroshot", "retuned_stage_d_s620000", "retuned_stage_d_s630000", "retuned_stage_d_s640000"]
    osub = odf[odf["controller"].isin(key_ctrls)]
    opiv = osub.pivot_table(index=["scenario", "origin"], columns="controller", values="avg_bl_delay_s", aggfunc="mean")
    print(opiv.round(1).to_string())

    # Detailed diagnosis of the 4 frozen Stage D v2 collapses
    print("\n=== 4 FROZEN STAGE D V2 COLLAPSES (ROOT-CAUSE BREAKDOWN) ===")
    fz = rdf[(rdf["controller"] == "frozen_stage_d_v2_zeroshot") & (rdf["collapsed"] == True)].sort_values(["scenario", "seed"])
    act = rdf[rdf["controller"] == "actuated_dual_ring"]
    for _, r in fz.iterrows():
        sc, seed = r["scenario"], int(r["seed"])
        ar = act[(act["scenario"] == sc) & (act["seed"] == seed)].iloc[0]
        print(f"\n  [{sc} seed={seed}]")
        print(f"    frozen_v2: wait={r['xml_avg_wait_s']:.2f}s  bl_delay={r['backlog_incl_delay_s']:.2f}s  dd={r['xml_avg_dd_s']:.2f}s  maxW={r['xml_max_wait_s']:.1f}s  tput={r['throughput_pct_of_demand']:.2f}%  pend={r['pending_start']}->{r['pending_end']}  undep={r['xml_undep_n']}  unfin={r['xml_unfin_n']}")
        print(f"    actuated : wait={ar['xml_avg_wait_s']:.2f}s  bl_delay={ar['backlog_incl_delay_s']:.2f}s  dd={ar['xml_avg_dd_s']:.2f}s  maxW={ar['xml_max_wait_s']:.1f}s  tput={ar['throughput_pct_of_demand']:.2f}%  pend={ar['pending_start']}->{ar['pending_end']}  undep={ar['xml_undep_n']}  unfin={ar['xml_unfin_n']}  collapsed={ar['collapsed']}")
        o_fz = odf[(odf["controller"] == "frozen_stage_d_v2_zeroshot") & (odf["scenario"] == sc) & (odf["seed"] == seed)]
        o_ac = odf[(odf["controller"] == "actuated_dual_ring") & (odf["scenario"] == sc) & (odf["seed"] == seed)]
        mg = o_fz.merge(o_ac, on="origin", suffixes=("_fz", "_act"))
        mg = mg[(mg["undeparted_fz"] > 0) | (mg["unfinished_fz"] > 15) | (mg["avg_bl_delay_s_fz"] > 100)]
        print("    Worst approaches:")
        print(mg[["origin", "avg_bl_delay_s_fz", "undeparted_fz", "unfinished_fz", "max_bl_delay_s_fz", "avg_bl_delay_s_act", "undeparted_act"]].sort_values("undeparted_fz", ascending=False).to_string(index=False))

    # Retuned joint variance check
    print("\n=== RETUNED JOINT 6J PPO PER-SEED SPREAD (BACKLOG-INCLUSIVE DELAY) ===")
    jt_ctrls = ["retuned_stage_d_s620000", "retuned_stage_d_s630000", "retuned_stage_d_s640000"]
    jt = rdf[rdf["controller"].isin(jt_ctrls)]
    for c in jt_ctrls:
        sub = jt[jt["controller"] == c]
        m = sub[sub["scenario"] == "morning"]["backlog_incl_delay_s"]
        e = sub[sub["scenario"] == "evening"]["backlog_incl_delay_s"]
        o = sub[sub["scenario"] == "offpeak"]["backlog_incl_delay_s"]
        print(f"  {c:26s}: wait={sub['xml_avg_wait_s'].mean():.2f}  bl={sub['backlog_incl_delay_s'].mean():.2f}  M_bl={m.mean():.2f}±{m.std(ddof=1):.2f} (max={m.max():.1f})  E_bl={e.mean():.2f}±{e.std(ddof=1):.2f} (max={e.max():.1f})  O_bl={o.mean():.2f}  col={sub['collapsed'].sum()}/30")
    seed_means_w = [jt[jt["controller"] == c]["xml_avg_wait_s"].mean() for c in jt_ctrls]
    seed_means_b = [jt[jt["controller"] == c]["backlog_incl_delay_s"].mean() for c in jt_ctrls]
    print(f"  3-seed mean ± sd (avg wait)     : {np.mean(seed_means_w):.2f} ± {np.std(seed_means_w, ddof=1):.2f} s")
    print(f"  3-seed mean ± sd (backlog-incl) : {np.mean(seed_means_b):.2f} ± {np.std(seed_means_b, ddof=1):.2f} s")


if __name__ == "__main__":
    main()
