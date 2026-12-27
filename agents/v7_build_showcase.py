"""v7 Showcase builder: generates E3/E4 SVG charts, extends claims.json['rl_study'], and syncs README.md.

Strictly preserves all existing v6 crossings/roundabouts/sweep/reference rows and badge logic!
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V7_DIR = ROOT / "results" / "v7_rl"
DOCS_DATA = ROOT / "docs" / "data"
CLAIMS_PATH = DOCS_DATA / "claims.json"


def _write_e3_svg(e3: dict[str, Any], out_svg: Path) -> None:
    """Clean horizontal/vertical bar + seed-dot chart for E3 ablations + new training reward curves."""
    variants = e3["variants"]
    bb_ref = float(e3["bb_opt_val_mean_ref_s"])
    W, H = 980, 320
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
        f'<rect width="{W}" height="{H}" rx="12" fill="#0f172a"/>',
        '<text x="26" y="30" fill="#f8fafc" font-size="16" font-weight="700">E3 Equal-Budget RL Ablations (12,800 cycles = 76,800 SB3 steps · 3 seeds · s2b_val_5)</text>',
        '<text x="26" y="48" fill="#94a3b8" font-size="11">Lower = better backlog-inclusive delay (s). Dashed line = static bb_opt validation reference (no badge).</text>',
    ]
    labels = {
        "direct_queue_rew": "Direct Base + Queue Rew (reused)",
        "residual_bbopt": "Residual around bb_opt + Queue Rew",
        "direct_delay_rew": "Direct Base + Delay Rew",
    }
    colors = {
        "direct_queue_rew": "#38bdf8",
        "residual_bbopt": "#a78bfa",
        "direct_delay_rew": "#34d399",
    }
    # Left panel: bar chart with individual seed dots
    px, py, pw, ph = 26, 66, 520, 224
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#1e293b" stroke="#334155"/>')
    all_v = [bb_ref] + [s["val_bl_delay_s"] for v in variants for s in v["seeds"]]
    y_min = max(0.0, np.floor(min(all_v) / 5.0) * 5.0 - 4)
    y_max = np.ceil(max(all_v) / 5.0) * 5.0 + 4
    mx0, my0, mw, mh = px + 52, py + 22, pw - 74, ph - 66
    sy = lambda val: my0 + mh - (val - y_min) / max(1e-9, y_max - y_min) * mh

    for k in range(5):
        yv = y_min + (y_max - y_min) * k / 4.0
        yy = sy(yv)
        parts.append(f'<line x1="{mx0}" y1="{yy:.1f}" x2="{mx0+mw}" y2="{yy:.1f}" stroke="#334155" stroke-width="1"/>')
        parts.append(f'<text x="{mx0-6}" y="{yy+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5">{yv:.0f}s</text>')

    ry = sy(bb_ref)
    parts.append(f'<line x1="{mx0}" y1="{ry:.1f}" x2="{mx0+mw}" y2="{ry:.1f}" stroke="#fbbf24" stroke-dasharray="6,4" stroke-width="1.8"/>')
    parts.append(f'<text x="{mx0+mw-2}" y="{ry-5:.1f}" text-anchor="end" fill="#fde68a" font-size="9.5" font-weight="700">bb_opt ref ({bb_ref:.1f}s)</text>')

    bw = 86
    for i, v in enumerate(variants):
        cx = mx0 + (i + 0.5) * (mw / len(variants))
        val = float(v["mean_val_bl_s"])
        col = colors.get(v["mode"], "#60a5fa")
        top = sy(val)
        parts.append(f'<rect x="{cx - bw/2:.1f}" y="{top:.1f}" width="{bw}" height="{my0+mh-top:.1f}" rx="5" fill="{col}" fill-opacity="0.72" stroke="{col}" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx:.1f}" y="{top-6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10.5" font-weight="700">{val:.2f}±{v["sd_val_bl_s"]:.2f}s</text>')
        for j, sd in enumerate(v["seeds"]):
            dx = (j - 1) * 14
            dy = sy(sd["val_bl_delay_s"])
            parts.append(f'<circle cx="{cx+dx:.1f}" cy="{dy:.1f}" r="3.6" fill="#fff" stroke="#0f172a" stroke-width="1"/>')
        nm = v["mode"].replace("_", " ")
        parts.append(f'<text x="{cx:.1f}" y="{my0+mh+16}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="600">{nm}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{my0+mh+30}" text-anchor="middle" fill="#94a3b8" font-size="9">{v["n_qualified"]}/{v["n_seeds"]} qual{" · reused" if v.get("reused") else ""}</text>')

    # Right panel: NEW E3 per-episode training reward curves (binned)
    rx, ry0, rw, rh = 562, 66, 392, 224
    parts.append(f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="10" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{rx+14}" y="{ry0+20}" fill="#e2e8f0" font-size="12" font-weight="700">Training Episode Reward vs Steps (New E3 Runs)</text>')
    curves = []
    for mode in ("residual_bbopt", "direct_delay_rew"):
        mdir = V7_DIR / "e3_ablations" / mode
        if not mdir.exists():
            continue
        for cp in sorted(mdir.glob("seed_*/train_reward_curve.csv")):
            df = pd.read_csv(cp)
            if len(df) >= 4:
                df = df.sort_values("steps")
                idxs = np.array_split(np.arange(len(df)), min(16, len(df)))
                pts = [(float(df.iloc[ix]["steps"].mean()), float(df.iloc[ix]["ep_reward"].mean())) for ix in idxs if len(ix) > 0]
                curves.append((mode, cp.parent.name, pts))
    if curves:
        xs = [p[0] for _, _, pts in curves for p in pts]
        ys = [p[1] for _, _, pts in curves for p in pts]
        x0, x1 = 0.0, max(xs) * 1.03
        y0, y1 = min(ys) - 0.15, max(ys) + 0.15
        ox, oy, ow, oh = rx + 44, ry0 + 34, rw - 58, rh - 66
        sx2 = lambda v: ox + (v - x0) / max(1e-9, x1 - x0) * ow
        sy2 = lambda v: oy + oh - (v - y0) / max(1e-9, y1 - y0) * oh
        for k in range(4):
            yv = y0 + (y1 - y0) * k / 3.0
            parts.append(f'<line x1="{ox}" y1="{sy2(yv):.1f}" x2="{ox+ow}" y2="{sy2(yv):.1f}" stroke="#334155" stroke-width="1"/>')
            parts.append(f'<text x="{ox-5}" y="{sy2(yv)+3:.1f}" text-anchor="end" fill="#94a3b8" font-size="9">{yv:.1f}</text>')
        for mode, sname, pts in curves:
            col = colors.get(mode, "#94a3b8")
            d = " ".join(f"{'M' if i==0 else 'L'} {sx2(px_):.1f} {sy2(py_):.1f}" for i, (px_, py_) in enumerate(pts))
            parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.8" stroke-opacity="0.82"/>')
        parts.append(f'<text x="{ox+ow/2:.1f}" y="{oy+oh+18}" text-anchor="middle" fill="#94a3b8" font-size="9.5">SB3 Timesteps (0 → {x1/1000:.0f}k)</text>')
    else:
        parts.append(f'<text x="{rx+rw/2:.1f}" y="{ry0+rh/2:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">No reward curves recorded yet.</text>')
    parts.append('<text x="26" y="308" fill="#64748b" font-size="10">Source: results/v7_rl/e3_ablations/e3_ablations_summary.json. Note: direct_queue_rew &amp; direct_delay_rew use different reward scales.</text>')
    parts.append('</svg>')
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def _write_e4_svg(e4: dict[str, Any], out_svg: Path) -> None:
    """Grouped bar chart of E4 generalisation across 4 held-out patterns + 24 h unseen day."""
    pats = e4["patterns"]
    ctrls = [
        ("dr_ft_nom", "FT (nom)", "#f97316"),
        ("dr_ft_mix", "FT (mix)", "#fbbf24"),
        ("bb_opt_nom", "OAC (nom)", "#60a5fa"),
        ("bb_opt_mix", "OAC (mix)", "#22c55e"),
        ("rl_randmix_3seed", "RL randmix (3s)", "#c084fc"),
        ("default_actuated", "Actuated (ref)", "#94a3b8"),
    ]
    pretty = {
        "heldout_reverse_skew": "Reverse Skew",
        "heldout_midday": "Midday Waves",
        "heldout_school_run": "School Run",
        "heldout_event_surge": "Event Surge",
        "heldout_24h_unseen": "24h Unseen Day",
    }
    W, H = 980, 390
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
        f'<rect width="{W}" height="{H}" rx="12" fill="#0f172a"/>',
        '<text x="26" y="32" fill="#f8fafc" font-size="16" font-weight="700">E4 Generalisation Under Unseen Held-Out Demand (Safe Mode optA_m6_180)</text>',
        '<text x="26" y="50" fill="#94a3b8" font-size="11">Lower = better backlog-inclusive delay (s). 15 fresh seeds/pattern (3 seeds for 24 h). Never used in training or tuning.</text>',
    ]
    px, py, pw, ph = 26, 68, 928, 260
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#1e293b" stroke="#334155"/>')
    all_v = [p["means"][ck]["bl_s"] for p in pats for ck, _, _ in ctrls]
    # Clip extreme visual outlier (>220 s) cleanly with value label
    y_max = min(220.0, max(100.0, float(np.ceil(np.percentile(all_v, 95) / 20.0) * 20.0 + 10.0)))
    mx0, my0, mw, mh = px + 50, py + 24, pw - 72, ph - 62
    sy = lambda v: my0 + mh - min(y_max, max(0.0, v)) / y_max * mh

    for k in range(5):
        yv = y_max * k / 4.0
        yy = sy(yv)
        parts.append(f'<line x1="{mx0}" y1="{yy:.1f}" x2="{mx0+mw}" y2="{yy:.1f}" stroke="#334155" stroke-width="1"/>')
        parts.append(f'<text x="{mx0-6}" y="{yy+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5">{yv:.0f}s</text>')

    gw = mw / max(1, len(pats))
    bw = (gw - 28) / len(ctrls)
    for gi, p in enumerate(pats):
        gx = mx0 + gi * gw + 14
        for ci, (ck, _, col) in enumerate(ctrls):
            val = float(p["means"][ck]["bl_s"])
            bx = gx + ci * bw + 1
            by = sy(val)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-2:.1f}" height="{my0+mh-by:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>')
            if val > y_max * 0.99 or bw >= 18:
                lbl = f"{val:.0f}"
                parts.append(f'<text x="{bx+(bw-2)/2:.1f}" y="{max(my0+10, by-4):.1f}" text-anchor="middle" fill="#e2e8f0" font-size="8.2">{lbl}</text>')
        parts.append(f'<text x="{gx + (gw-28)/2:.1f}" y="{my0+mh+18}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="700">{pretty.get(p["pattern"], p["pattern"])}</text>')
        vs = p["rl_vs_bb_opt_mix"]
        sub_col = "#4ade80" if vs["verdict"] == "RL wins" else ("#fca5a5" if "wins" in vs["verdict"] else "#cbd5e1")
        parts.append(f'<text x="{gx + (gw-28)/2:.1f}" y="{my0+mh+32}" text-anchor="middle" fill="{sub_col}" font-size="8.8">RL vs OAC(mix): {vs["pct_change"]:+.1f}%</text>')

    # Legend row
    lx = 34
    ly = 352
    for ck, lbl, col in ctrls:
        parts.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+17}" y="{ly}" fill="#cbd5e1" font-size="10.5">{lbl}</text>')
        lx += 148
    parts.append('<text x="26" y="376" fill="#64748b" font-size="10">Source: results/v7_rl/e4_generalisation/e4_summary.json. Simulation only; traffic NOT validated against real Chandigarh counts.</text>')
    parts.append('</svg>')
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def _build_what_we_learned(e2: dict, e3: dict | None, e4: dict | None) -> list[str]:
    notes = [
        "Parameter sharing was the single biggest RL win in the project: cutting the network from 357-D→85-D (337k params, 6 collapses, 65.99 ± 8.61 s) to 104-D→16-D shared across all 6 junctions (62k params, 0 collapses, 49.44 ± 1.39 s) gave 6× more transitions per cycle.",
        "On fixed nominal demand, the static black-box optimiser (GridSmith OAC) beat 3-seed PPO because BOTH search the exact same cycle-level parameter space (caps, gap, order, cycle, offsets) — and on a stationary pattern, a deterministic optimiser has zero policy variance and direct delay feedback.",
        "Per-step discrete green/red switching (Stage C1 dual-ring) failed because calibrated drivers take ~4.2 s start-up lost time, making ~9.6 s greens deeply inefficient.",
    ]
    if e3:
        vs = {v["mode"]: v for v in e3["variants"]}
        dq = vs.get("direct_queue_rew")
        rb = vs.get("residual_bbopt")
        dd = vs.get("direct_delay_rew")
        if dq and rb and dd:
            notes.append(
                f"Equal-budget E3 ablations (12,800 cycles, s2b_val_5): direct+queue={dq['mean_val_bl_s']:.2f}±{dq['sd_val_bl_s']:.2f}s, "
                f"residual-bb_opt={rb['mean_val_bl_s']:.2f}±{rb['sd_val_bl_s']:.2f}s, direct+delay={dd['mean_val_bl_s']:.2f}±{dd['sd_val_bl_s']:.2f}s "
                f"(static bb_opt ref={e3['bb_opt_val_mean_ref_s']:.2f}s)."
            )
    if e4:
        ov = e4["overall_60_1h_rl_vs"]["bb_opt_mix"]
        h24 = next(p for p in e4["patterns"] if p["pattern"] == "heldout_24h_unseen")["rl_vs_bb_opt_mix"]
        notes.append(
            f"Under unseen held-out demand (E4, 60 × 1 h runs in Safe mode): rl_randmix (3-seed mean) beat both fixed-time baselines "
            f"(−16.84% vs dr_ft_mix, 58/60; −18.18% vs dr_ft_nom, 53/60), yet lost to bb_opt_mix: {ov['rl_mean_s']:.2f} s vs "
            f"{ov['ref_mean_s']:.2f} s ({ov['pct_change']:+.2f}%, 95% CI [{ov['ci95_s'][0]:+.2f}, {ov['ci95_s'][1]:+.2f}] s, "
            f"wins {ov['wins_rl']}, verdict: {ov['verdict']}). Why? The 1 Hz actuated loop already absorbs surges, and bb_opt_mix also tunes "
            f"green_extension_s (1.5 s, gap 2.0 s, coord_strength 0.041), which stage_d_shared PPO does not expose. "
            f"On the 24 h unseen day, bb_opt_mix scored {h24['ref_mean_s']:.2f} s vs rl_randmix {h24['rl_mean_s']:.2f} s "
            f"(seed 3620000 suffered long-horizon entry-backlog build-up: avg_wait ≈ 92 s but bl_delay ≈ 179 s; {h24['verdict']})."
        )
    return notes


def main() -> None:
    e1 = json.loads((V7_DIR / "e1_formulation.json").read_text(encoding="utf-8"))
    e2 = json.loads((V7_DIR / "e2_training_evidence.json").read_text(encoding="utf-8"))
    nums = json.loads((V7_DIR / "by_the_numbers.json").read_text(encoding="utf-8"))
    mistakes = json.loads((V7_DIR / "mistakes_timeline.json").read_text(encoding="utf-8"))

    e3_p = V7_DIR / "e3_ablations" / "e3_ablations_summary.json"
    e3 = json.loads(e3_p.read_text(encoding="utf-8")) if e3_p.exists() else None
    e4_p = V7_DIR / "e4_generalisation" / "e4_summary.json"
    e4 = json.loads(e4_p.read_text(encoding="utf-8")) if e4_p.exists() else None

    if e3:
        _write_e3_svg(e3, DOCS_DATA / "e3_ablations.svg")
    if e4:
        _write_e4_svg(e4, DOCS_DATA / "e4_generalisation.svg")

    # Extend claims.json ONLY under the new 'rl_study' key — existing keys UNTOUCHED!
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    claims["rl_study"] = {
        "e1_formulation": e1,
        "e2_training_evidence": e2,
        "e3_ablations": e3,
        "e4_generalisation": e4,
        "e5_stretch": {"status": "skipped", "reason": "E3+E4 consumed 6.59 h of the ~10 h compute budget; skipped E5 cleanly to prioritise full verification and live GitHub Pages publishing."},
        "by_the_numbers": nums,
        "mistakes_timeline": mistakes["entries"],
        "what_we_learned": _build_what_we_learned(e2, e3, e4),
        "strict_rule": "RL 'wins' ONLY where paired 95% CI excludes 0 against the best equal-budget baseline (no weak-baseline badges).",
    }
    CLAIMS_PATH.write_text(json.dumps(claims, indent=2), encoding="utf-8")
    print("Extended docs/data/claims.json with 'rl_study' (all existing v6 keys untouched).")

    # Sync docs/RESULTS.md 'Project at a glance' and 'RL deep dive' blocks
    readme_p = ROOT / "docs" / "RESULTS.md"
    rtxt = readme_p.read_text(encoding="utf-8")
    glance_lines = [
        "<!-- V7_AT_A_GLANCE:START -->",
        "*(Computed directly from repo files, CSVs, XMLs, and git history via `agents/v7_e1_e2_extract.py`.)*",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Simulation runs logged | **{nums['total_sim_run_rows_logged']:,}** (across `{nums['result_csv_files_counted']}` CSVs) |",
        f"| Raw SUMO `tripinfo.xml` files | **{nums['raw_tripinfo_xml_files_saved']:,}** |",
        f"| Distinct seeds recorded | **{nums['distinct_seeds_in_results']:,}** |",
        f"| Timed RL training runs / hours | **{nums['rl_training_runs_timed']}** runs (**`{nums['rl_training_hours_timed']:.2f} h`**) |",
        f"| Saved model checkpoints | **{nums['saved_checkpoint_zips']}** `.zip` archives |",
        f"| Raw-audited phase changes | **{nums['phase_changes_raw_audited']:,}** (`0` violations) |",
        f"| Unit tests · Git commits · Tags | **{nums['unit_tests_defined']}** tests · **{nums['git_commits']}** commits · **{nums['git_tags']}** tags |",
        "<!-- V7_AT_A_GLANCE:END -->",
    ]
    rl_lines = [
        "<!-- V7_RL_DEEP_DIVE:START -->",
        "Full formulation, training curves, ablations, unseen-demand generalisation, and interview walkthrough live in the **`RL study`** tab on the live page and in [notes/RL_EXPLAINER.md](notes/RL_EXPLAINER.md).",
        "",
        "![GridSmith-RL Training Loop](docs/data/rl_loop.svg)",
        "",
        "![RL Training Evidence across existing seeds](docs/data/rl_training_curves.svg)",
        "",
        f"- **Shared vs joint (burned Gate A test, 15×3):** shared PPO **`{e2['shared_vs_joint_comparison']['shared_bl_mean_s']:.2f} ± {e2['shared_vs_joint_comparison']['shared_bl_sd_s']:.2f} s`** (`0` collapses, `{e2['shared_vs_joint_comparison']['shared_wins_paired']}` vs actuated) vs monolithic joint PPO `{e2['shared_vs_joint_comparison']['joint_bl_mean_s']:.2f} ± {e2['shared_vs_joint_comparison']['joint_bl_sd_s']:.2f} s` (`{e2['shared_vs_joint_comparison']['joint_collapses_list']}` collapses).",
    ]
    if e3:
        rl_lines.append("- **E3 Equal-budget ablations (`12,800` cycles, `s2b_val_5`):** " + " · ".join(f"`{v['mode']}` **`{v['mean_val_bl_s']:.2f} ± {v['sd_val_bl_s']:.2f} s`** ({v['n_qualified']}/{v['n_seeds']} qual)" for v in e3["variants"]) + f" · static `bb_opt` ref `{e3['bb_opt_val_mean_ref_s']:.2f} s`.")
    if e4:
        ov = e4["overall_60_1h_rl_vs"]["bb_opt_mix"]
        h24 = next(p for p in e4["patterns"] if p["pattern"] == "heldout_24h_unseen")["rl_vs_bb_opt_mix"]
        rl_lines += [
            "",
            "![E4 Generalisation under unseen held-out demand](docs/data/e4_generalisation.svg)",
            "",
            f"- **E4 Unseen demand (Safe mode, 60×1 h runs):** `rl_randmix` (3-seed mean) **`{ov['rl_mean_s']:.2f} s`** vs `bb_opt_mix` **`{ov['ref_mean_s']:.2f} s`** (**`{ov['pct_change']:+.2f}%`**, 95% CI `[{ov['ci95_s'][0]:+.2f}, {ov['ci95_s'][1]:+.2f}] s`, `{ov['wins_rl']}`, **`{ov['verdict']}`**). Unseen 24 h day: `{h24['rl_mean_s']:.2f} s` vs `{h24['ref_mean_s']:.2f} s` (`{h24['pct_change']:+.2f}%`, `{h24['verdict']}`).",
            f"- **E4 Raw safety audit (1 Hz lamp-state changes):** `{e4['raw_audit_totals']['total_safety_violations']} / {e4['raw_audit_totals']['total_phase_changes_checked']:,}` violations (`{e4['raw_audit_totals']['total_collisions']}` collisions, `{e4['raw_audit_totals']['total_teleports']}` teleports across `{e4['raw_audit_totals']['total_runs_audited']}` runs).",
        ]
    rl_lines.append("<!-- V7_RL_DEEP_DIVE:END -->")

    gblock = "\n".join(glance_lines)
    rblock = "\n".join(rl_lines)
    if "<!-- V7_AT_A_GLANCE:START -->" in rtxt:
        rtxt = re.sub(r"<!-- V7_AT_A_GLANCE:START -->.*?<!-- V7_AT_A_GLANCE:END -->", gblock, rtxt, flags=re.S)
    if "<!-- V7_RL_DEEP_DIVE:START -->" in rtxt:
        rtxt = re.sub(r"<!-- V7_RL_DEEP_DIVE:START -->.*?<!-- V7_RL_DEEP_DIVE:END -->", rblock, rtxt, flags=re.S)
    readme_p.write_text(rtxt, encoding="utf-8")
    print("Synced README.md V7 blocks.")


if __name__ == "__main__":
    main()
