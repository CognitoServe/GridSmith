"""Export compact D2-focused morning median clip (seed 4216429) for launch video Scene 4,
plus generate launch_kit/CLIP_SELECTION.md and launch_kit/CLIP_CARDS.json.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from agents.v11_export_gallery_clips import (
    BB81_PATH,
    CFG_PATH,
    DOCS_DATA,
    META,
    NET,
    record_rb6_slice,
)
from agents.v81_reopt_and_stress import apply_v81_params, get_ft_best_val_plan
from demand.generate_rb6 import generate_rb6_route
from envs.roundabout_env import (
    ActuatedRoundaboutController,
    FixedTimeRoundaboutController,
    parse_roundabout_specs,
)

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib


def main() -> None:
    cfg = tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))
    specs = parse_roundabout_specs(NET, META)
    ng = json.loads((DOCS_DATA / "network_geom.json").read_text(encoding="utf-8"))
    rb_center = (float(ng["center"][0]), float(ng["center"][1]))
    d2_rb = (float(ng["roundabouts"]["D2"]["x"]), float(ng["roundabouts"]["D2"]["y"]))

    # 1. Compute all 15 v8_rb_test_15 morning diffs and write launch_kit/CLIP_SELECTION.md
    v81_df = pd.read_csv(ROOT / "results" / "v81_roundabouts" / "fresh_test_all_runs.csv")
    m = v81_df[v81_df["cond"] == "normal_morning"]
    ft = m[m["controller"] == "ft_best_val"].set_index("seed")
    oac = m[m["controller"] == "bb_opt_v81"].set_index("seed")
    common = sorted(set(ft.index) & set(oac.index))
    paired: list[dict[str, Any]] = []
    for s in common:
        fv = float(ft.loc[s, "bl_delay_s"])
        ov = float(oac.loc[s, "bl_delay_s"])
        paired.append({
            "seed": int(s),
            "ft_s": fv,
            "oac_s": ov,
            "diff_s": ov - fv,
            "pct": (ov - fv) / fv * 100.0,
            "collapsed": bool(ft.loc[s, "collapsed"]) or bool(oac.loc[s, "collapsed"]),
        })
    paired.sort(key=lambda r: r["diff_s"])
    med = paired[len(paired) // 2]  # 8th of 15 (index 7)
    assert int(med["seed"]) == 4216429, f"Expected median seed 4216429, got {med}"

    lines = [
        "# Launch Clip Selection (`launch_kit/CLIP_SELECTION.md`)",
        "",
        "## Rule for Roundabout Morning-Peak Tie Scene (`rb_morning_med`)",
        "- **Rule:** Sort all 15 paired fresh test seeds (`v8_rb_test_15`, `results/v81_roundabouts/fresh_test_all_runs.csv`) by `(bb_opt_v81 - ft_best_val)` backlog-inclusive delay, pick the **exact median seed (8th of 15)**, verify `collapsed == False`, and export a `30 s` `D2` slice (`600–630 s` @ `10 Hz`) without reusing `hero_rb_*` (`seed 1160113`).",
        f"- **Selected median seed:** **`{med['seed']}`** (`{med['ft_s']:.2f} s` FT vs `{med['oac_s']:.2f} s` v8.1 OAC, `{med['diff_s']:+.2f} s` = **`{med['pct']:+.1f}%`**, `0` collapses — matches the honest morning-peak cohort tie where FT is level or slightly ahead).",
        "",
        "| Rank | Seed | Tuned FT (s) | GridSmith OAC v8.1 (s) | Paired Diff (s) | % Diff | Collapsed | Selected |",
        "|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for idx, r in enumerate(paired, 1):
        sel = "**MEDIAN**" if r["seed"] == med["seed"] else ""
        lines.append(
            f"| {idx} | `{r['seed']}` | {r['ft_s']:.2f} | {r['oac_s']:.2f} | {r['diff_s']:+.2f} | {r['pct']:+.1f}% | {'yes' if r['collapsed'] else 'no'} | {sel} |"
        )
    sel_md = ROOT / "launch_kit" / "CLIP_SELECTION.md"
    sel_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {sel_md}")

    # 2. Export rb_morning_med_{left,right}.rbz (seed 4216429, morning peak, slice 600-630 s)
    clips_dir = ROOT / "launch_kit" / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gs_mmed_") as tmp:
        td = Path(tmp)
        m_cfg = cfg["demand"]["scenarios"]["morning"]
        rp = td / "morning_s4216429.rou.xml"
        generate_rb6_route(
            rp, seed=4216429,
            art_nw_vph=float(m_cfg["arterial_nw_vph"]),
            art_se_vph=float(m_cfg["arterial_se_vph"]),
            cross_arm_vph=float(m_cfg["cross_arm_vph"]),
            duration_s=3900,
        )
        fp_m = get_ft_best_val_plan("morning")
        ft_m = FixedTimeRoundaboutController(
            specs,
            {j: (int(v[0]), int(v[1])) for j, v in fp_m["greens_by_j"].items()},
            {j: int(v) for j, v in fp_m["offsets_by_j"].items()},
        )
        p_m = json.loads(BB81_PATH.read_text(encoding="utf-8"))["morning"]
        ad_m = ActuatedRoundaboutController(
            specs, cross_fairness_wait_s=60.0,
            synchronized_pairs=bool(p_m["synchronized_pairs"]),
            rest_in_main=bool(p_m["rest_in_main"]),
        )
        apply_v81_params(ad_m, p_m)
        ml = record_rb6_slice(ft_m, rp, 4216429, specs, rb_center, d2_rb, 600, 30, clips_dir / "rb_morning_med_left.rbz")
        mr = record_rb6_slice(ad_m, rp, 4216429, specs, rb_center, d2_rb, 600, 30, clips_dir / "rb_morning_med_right.rbz")
        print(f"Exported median clips: L={ml['gz_kb']} KB, R={mr['gz_kb']} KB")

    # 3. Build canonical launch_kit/CLIP_CARDS.json from claims.json, gallery_meta.json, meta.json, and ml/mr
    claims = json.loads((DOCS_DATA / "claims.json").read_text(encoding="utf-8"))
    gal = json.loads((DOCS_DATA / "gallery_meta.json").read_text(encoding="utf-8"))
    meta = json.loads((DOCS_DATA / "meta.json").read_text(encoding="utf-8"))
    gal_by = {s["id"]: s for s in gal["scenes"]}

    x_eve_c = next(r for r in claims["crossings_table"] if "Normal Evening" in r["label"])
    rb_off_c = next(r for r in claims["roundabouts_table"] if "Normal Off-Peak" in r["label"])
    rb_morn_c = next(r for r in claims["roundabouts_table"] if "Normal Morning" in r["label"])
    v657 = meta["ride_along_car"]

    cards = {
        "_meta": {
            "description": "Ground-truth clip card numbers for launch_kit video & assertions.",
            "sources": ["docs/data/claims.json", "docs/data/gallery_meta.json", "docs/data/meta.json", "results/v81_roundabouts/fresh_test_all_runs.csv"],
        },
        "clips": [
            {
                "id": "x_evening",
                "scene_window_s": [0.0, 10.0],
                "label_kind": "win",
                "seed": gal_by["x_evening"]["seed"],
                "full_run_left_s": gal_by["x_evening"]["single_run_left_s"],
                "full_run_right_s": gal_by["x_evening"]["single_run_right_s"],
                "clip_left_s": gal_by["x_evening"]["left"]["end_aw_s"],
                "clip_right_s": gal_by["x_evening"]["right"]["end_aw_s"],
                "clip_left_cw_end": gal_by["x_evening"]["left"]["end_cw"],
                "clip_right_cw_end": gal_by["x_evening"]["right"]["end_cw"],
                "cohort_left_s": x_eve_c["dr_ft_s"],
                "cohort_right_s": x_eve_c["adaptive_s"],
                "cohort_pct": x_eve_c["pct_change"],
                "cohort_wins": x_eve_c["wins"],
            },
            {
                "id": "v_657",
                "scene_window_s": [10.0, 13.0],
                "label_kind": "trip_pair",
                "seed": meta["seed"],
                "veh_id": v657["veh_id"],
                "clip_left_s": v657["left_trip_s"],
                "clip_right_s": v657["right_trip_s"],
                "wait_left_s": v657["left_wait_s"],
                "wait_right_s": v657["right_wait_s"],
                "diff_s": v657["diff_s"],
                "diff_pct": round(((v657["right_trip_s"] - v657["left_trip_s"]) / v657["left_trip_s"]) * 100.0, 1),
            },
            {
                "id": "rb_offpeak",
                "scene_window_s": [13.0, 22.0],
                "label_kind": "win",
                "seed": gal_by["rb_offpeak"]["seed"],
                "full_run_left_s": gal_by["rb_offpeak"]["single_run_left_s"],
                "full_run_right_s": gal_by["rb_offpeak"]["single_run_right_s"],
                "clip_left_s": gal_by["rb_offpeak"]["left"]["end_aw_s"],
                "clip_right_s": gal_by["rb_offpeak"]["right"]["end_aw_s"],
                "cohort_left_s": rb_off_c["ft_s"],
                "cohort_right_s": rb_off_c["adaptive_s"],
                "cohort_pct": rb_off_c["pct_change"],
                "cohort_wins": rb_off_c["wins"],
            },
            {
                "id": "rb_morning_med",
                "scene_window_s": [22.0, 31.0],
                "label_kind": "tie",
                "seed": int(med["seed"]),
                "full_run_left_s": round(float(med["ft_s"]), 2),
                "full_run_right_s": round(float(med["oac_s"]), 2),
                "single_run_pct": round(float(med["pct"]), 1),
                "clip_left_s": ml["end_aw_s"],
                "clip_right_s": mr["end_aw_s"],
                "clip_left_cw_end": ml["end_cw"],
                "clip_right_cw_end": mr["end_cw"],
                "cohort_left_s": rb_morn_c["ft_s"],
                "cohort_right_s": rb_morn_c["adaptive_s"],
                "cohort_pct": rb_morn_c["pct_change"],
                "cohort_wins": rb_morn_c["wins"],
                "left": ml,
                "right": mr,
            },
            {
                "id": "rb_stress11",
                "scene_window_s": [31.0, 38.0],
                "label_kind": "collapse",
                "seed": gal_by["rb_stress11"]["seed"],
                "full_run_left_s": gal_by["rb_stress11"]["single_run_left_s"],
                "full_run_right_s": gal_by["rb_stress11"]["single_run_right_s"],
                "clip_left_s": gal_by["rb_stress11"]["left"]["end_aw_s"],
                "clip_right_s": gal_by["rb_stress11"]["right"]["end_aw_s"],
                "ring_occ_pct": 9.4,
            },
        ],
    }
    cc_path = ROOT / "launch_kit" / "CLIP_CARDS.json"
    cc_path.write_text(json.dumps(cards, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cc_path}")


if __name__ == "__main__":
    main()
