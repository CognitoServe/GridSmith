"""Re-run ONLY the 15 deterministic 24 h fresh-test days to fix missing warmup_s=0, total_s=86400 kwargs.

Does NOT touch any frozen parameter, seed, controller, or 1 h fresh-test CSV.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents.v9_step_ef_freeze_and_test import (
    DEM_DIR,
    OUT_DIR,
    SEEDS_24H_5,
    V81_PARAMS_PATH,
    _wk_24h,
)


def main() -> None:
    t0 = time.time()
    frozen = json.loads((OUT_DIR / "frozen_v9_configs.json").read_text(encoding="utf-8"))
    v81_p = json.loads(V81_PARAMS_PATH.read_text(encoding="utf-8"))
    tasks = []
    for s in SEEDS_24H_5:
        rp = str(DEM_DIR / f"v9_24h_s{s}.rou.xml")
        tasks.append({"ctrl": "ft_best_val_v9", "seed": s, "route": rp, "params_by_sc": frozen["ft_best_val_v9"]})
        tasks.append({"ctrl": "bb_opt_v9", "seed": s, "route": rp, "params_by_sc": frozen["bb_opt_v9"]})
        tasks.append({"ctrl": "bb_opt_v81_ref", "seed": s, "route": rp, "params_by_sc": v81_p})
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = [f.result() for f in as_completed([ex.submit(_wk_24h, t) for t in tasks])]
    df24 = pd.DataFrame(rows).sort_values(["ctrl", "seed"])
    df24.to_csv(OUT_DIR / "fresh_test_24h_runs.csv", index=False)

    df1 = pd.read_csv(OUT_DIR / "fresh_test_1h_runs.csv")
    d24_ft = df24[df24.ctrl == "ft_best_val_v9"].sort_values("seed")
    d24_v9 = df24[df24.ctrl == "bb_opt_v9"].sort_values("seed")
    d24_v81 = df24[df24.ctrl == "bb_opt_v81_ref"].sort_values("seed")
    wins_v9_ft = int((d24_v9["bl_delay_s"].to_numpy() < d24_ft["bl_delay_s"].to_numpy()).sum())
    wins_v9_v81 = int((d24_v9["bl_delay_s"].to_numpy() < d24_v81["bl_delay_s"].to_numpy()).sum())
    ft24_m = float(d24_ft["bl_delay_s"].mean())
    v9_24_m = float(d24_v9["bl_delay_s"].mean())
    v81_24_m = float(d24_v81["bl_delay_s"].mean())
    pct_24 = 100.0 * (v9_24_m - ft24_m) / ft24_m
    pct_v81 = 100.0 * (v81_24_m - ft24_m) / ft24_m

    summary = json.loads((OUT_DIR / "fresh_test_summary.json").read_text(encoding="utf-8"))
    summary["day_24h"] = {
        "n_days": 5,
        "bugfix_note": "Recomputed with warmup_s=0.0, total_s=86400.0 (initial run omitted those kwargs so computed hour [00:05,01:05]). Same frozen configs and same seeds; 1h runs untouched.",
        "ft_best_val_v9_s": round(ft24_m, 3),
        "bb_opt_v9_s": round(v9_24_m, 3),
        "bb_opt_v81_ref_s": round(v81_24_m, 3),
        "pct_change_vs_ft": round(pct_24, 2),
        "pct_change_v81_vs_ft": round(pct_v81, 2),
        "wins_v9_vs_ft": f"{wins_v9_ft}/5",
        "wins_v9_vs_v81": f"{wins_v9_v81}/5",
        "bad_ft": int(d24_ft["collapsed"].sum() + d24_ft["teleports"].sum() + d24_ft["collisions"].sum() + d24_ft["safety_violations"].sum()),
        "bad_v9": int(d24_v9["collapsed"].sum() + d24_v9["teleports"].sum() + d24_v9["collisions"].sum() + d24_v9["safety_violations"].sum()),
        "bad_v81": int(d24_v81["collapsed"].sum() + d24_v81["teleports"].sum() + d24_v81["collisions"].sum() + d24_v81["safety_violations"].sum()),
        "tel_ft": int(d24_ft["teleports"].sum()),
        "tel_v9": int(d24_v9["teleports"].sum()),
        "tel_v81": int(d24_v81["teleports"].sum()),
        "col_ft": int(d24_ft["collapsed"].sum()),
        "col_v9": int(d24_v9["collapsed"].sum()),
        "col_v81": int(d24_v81["collapsed"].sum()),
        "per_day_ft": [round(float(x), 3) for x in d24_ft["bl_delay_s"]],
        "per_day_v9": [round(float(x), 3) for x in d24_v9["bl_delay_s"]],
        "per_day_v81": [round(float(x), 3) for x in d24_v81["bl_delay_s"]],
    }
    (OUT_DIR / "fresh_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    audit = {
        "total_runs_audited": int(len(df1) + len(df24)),
        "total_phase_changes_checked": int(df1["phase_changes"].sum() + df24["phase_changes"].sum()),
        "total_safety_violations": int(df1["safety_violations"].sum() + df24["safety_violations"].sum()),
        "total_teleports": int(df1["teleports"].sum() + df24["teleports"].sum()),
        "total_collisions": int(df1["collisions"].sum() + df24["collisions"].sum()),
    }
    (OUT_DIR / "raw_sumo_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"FIXED 24h (n=5, 0..86400s): FT={ft24_m:.3f}s  v9={v9_24_m:.3f}s ({pct_24:+.2f}%, {wins_v9_ft}/5)  v8.1={v81_24_m:.3f}s ({pct_v81:+.2f}%)  v9_vs_v81={wins_v9_v81}/5  bad_v9={summary['day_24h']['bad_v9']}")
    print("per_day_ft :", summary["day_24h"]["per_day_ft"])
    print("per_day_v9 :", summary["day_24h"]["per_day_v9"])
    print("per_day_v81:", summary["day_24h"]["per_day_v81"])
    print(f"RAW AUDIT: {audit}")
    print(f"Done in {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
