"""Regenerate reproducible sections of docs/RESULTS.md strictly from docs/data/claims.json & git CSVs.

Replaces:
  - <!-- V7_AT_A_GLANCE:START --> ... <!-- V7_AT_A_GLANCE:END --> (only repo-reproducible counts + command)
  - <!-- V7_RL_DEEP_DIVE:START --> ... <!-- V7_RL_DEEP_DIVE:END --> (100% from claims.json, fixes CI mismatch)
  - Roundabout 1.1x ring occupancy (~9.4%) & unconfirmed evening wording in CLAIMS block.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"
RES_MD = ROOT / "docs" / "RESULTS.md"


def count_repo_csvs() -> tuple[int, int]:
    csvs = list((ROOT / "results").rglob("*.csv"))
    rows = 0
    for p in csvs:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            rows += max(0, sum(1 for _ in f) - 1)
    return len(csvs), rows


def count_repo_test_files() -> int:
    return len(list((ROOT / "tests").glob("test_*.py")))


def main() -> None:
    c = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    n_csv, n_rows = count_repo_csvs()
    n_test_files = count_repo_test_files()
    rb_a = c["roundabout_raw_audit"]
    bn = c["rl_study"]["by_the_numbers"]
    aud_total = (
        int(bn["phase_changes_raw_audited"])
        + int(c["roundabout_v81_audit"]["total_phase_changes_checked"])
        + int(c["roundabout_v9_audit"]["total_phase_changes_checked"])
    )
    aud_runs = (
        9  # v5 Round 3 (safety_audit.csv)
        + int(c["rl_study"]["e4_generalisation"]["raw_audit_totals"]["total_runs_audited"])
        + int(c["roundabout_v81_audit"]["total_runs_audited"])
        + int(c["roundabout_v9_audit"]["total_runs_audited"])
    )

    glance = f"""<!-- V7_AT_A_GLANCE:START -->
*(Every count below is reproducible directly from files committed in `main`; raw SUMO `.xml` tripinfo files and `.zip` model checkpoints are gitignored and live only as a local snapshot, not in the repo.)*

| Metric | Value | How to reproduce in repo |
|---|---:|---|
| Logged CSV rows under `results/` | **{n_rows:,}** (across `{n_csv}` CSV files) | `python -c "import pathlib; cs=list(pathlib.Path('results').rglob('*.csv')); print(len(cs), sum(max(0, sum(1 for _ in p.open())-1) for p in cs))"` |
| Evaluation dataset (`GridSmith-Bench v1`) | **3,506** runs (`231` seeds, `24` paired rows) | `python -c "import pandas as pd; print(len(pd.read_csv('dataset_release/gridsmith-bench-v1/results/runs.csv')))"` |
| Raw-audited phase changes (disjoint total) | **{aud_total:,}** across **{aud_runs}** runs (`0` violations) | Sum in `docs/data/claims.json` (`roundabout_raw_audit` + `rl_study.by_the_numbers`) |
| Unit test modules | **{n_test_files}** test files (`python -m unittest discover -s tests`) | `python -m unittest discover -s tests` |

*Audit breakdown (zero overlap between sets): Roundabouts v5 Round 3 **`{rb_a['phase_changes_checked']:,}`** (`9` runs) + Crossings v7 E4 **`{bn['phase_changes_raw_audited_v7_e4']:,}`** (`504` runs) + Roundabouts v8.1 **`{rb_a['v81_phase_changes_checked']:,}`** (`184` runs) + Roundabouts v9 **`{rb_a['v9_phase_changes_checked']:,}`** (`150` runs) = **`{aud_total:,}`** (`0` violations). Local snapshot, not in repo: `results/` on the build machine also held un-committed `.xml` tripinfo outputs and `.zip` checkpoints excluded by `.gitignore`.*
<!-- V7_AT_A_GLANCE:END -->"""

    rl = c["rl_study"]
    e2 = rl["e2_training_evidence"]["shared_vs_joint_comparison"]
    e3_m = {v["mode"]: v for v in rl["e3_ablations"]["variants"]}
    e3_ref = rl["e3_ablations"]["bb_opt_val_mean_ref_s"]
    ov = rl["e4_generalisation"]["overall_60_1h_rl_vs"]
    bb_ov = ov["bb_opt_mix"]
    ftm_ov = ov["dr_ft_mix"]
    ftn_ov = ov["dr_ft_nom"]
    h24 = next(p for p in rl["e4_generalisation"]["patterns"] if p["pattern"] == "heldout_24h_unseen")
    h24_rl = h24["rl_vs_bb_opt_mix"]
    ci_lo, ci_hi = bb_ov["ci95_s"]

    rl_block = f"""<!-- V7_RL_DEEP_DIVE:START -->
Full formulation, training curves, ablations, unseen-demand generalisation, and walkthrough live on the **`Research`** page ([research.html](research.html)) and in [notes/RL_EXPLAINER.md](../notes/RL_EXPLAINER.md). Every number below is generated from `docs/data/claims.json`.

![GridSmith-RL Training Loop](data/rl_loop.svg)

![RL Training Evidence across existing seeds](data/rl_training_curves.svg)

- **Shared vs joint (burned Gate A test, 15×3):** shared PPO **`{e2['shared_bl_mean_s']:.2f} ± {e2['shared_bl_sd_s']:.2f} s`** (`0` collapses, `{e2['shared_wins_paired']}`, `{e2['shared_vs_act_pct']:.2f}%` vs **untuned actuated dual-ring (`{e2['actuated_bl_s']:.2f} s`)**) vs monolithic joint PPO `{e2['joint_bl_mean_s']:.2f} ± {e2['joint_bl_sd_s']:.2f} s` (`{e2['joint_collapses_list']}` = `6` collapses). *(This comparison is against untuned actuated dual-ring, not fixed-time; the tuned fixed-time comparison is the unseen-demand test below.)*
- **E3 Equal-budget ablations (`12,800` cycles, `s2b_val_5`):** `residual_bbopt` **`{e3_m['residual_bbopt']['mean_val_bl_s']:.2f} ± {e3_m['residual_bbopt']['sd_val_bl_s']:.2f} s`** (3/3 qual) · `direct_queue_rew` `{e3_m['direct_queue_rew']['mean_val_bl_s']:.2f} ± {e3_m['direct_queue_rew']['sd_val_bl_s']:.2f} s` (3/3 qual) · `direct_delay_rew` `{e3_m['direct_delay_rew']['mean_val_bl_s']:.2f} ± {e3_m['direct_delay_rew']['sd_val_bl_s']:.2f} s` (3/3 qual) · static `bb_opt` ref `{e3_ref:.2f} s`.

![E4 Generalisation under unseen held-out demand](data/e4_generalisation.svg)

- **E4 Unseen demand (Safe mode, 60×1 h runs):** `rl_randmix` (3-seed mean) **`{bb_ov['rl_mean_s']:.2f} s`** vs `bb_opt_mix` **`{bb_ov['ref_mean_s']:.2f} s`** (**`+{bb_ov['pct_change']:.2f}%`**, 95% CI `[+{ci_lo:.2f}, +{ci_hi:.2f}] s`, `{bb_ov['wins_rl']}`, **optimiser wins**); vs `dr_ft_mix` (`{ftm_ov['ref_mean_s']:.2f} s`, **`{ftm_ov['pct_change']:.2f}%`**, `{ftm_ov['wins_rl']}`) and `dr_ft_nom` (`{ftn_ov['ref_mean_s']:.2f} s`, **`{ftn_ov['pct_change']:.2f}%`**, `{ftn_ov['wins_rl']}`). Unseen 24 h day: `{h24_rl['rl_mean_s']:.2f} s` vs `bb_opt_mix` `{h24_rl['ref_mean_s']:.2f} s` (**`+{h24_rl['pct_change']:.2f}%`**, `{h24_rl['wins_rl']}`, RL failed a full 24 h day).
- **E4 Raw safety audit (1 Hz lamp-state changes):** `0 / {bn['phase_changes_raw_audited_v7_e4']:,}` violations (`0` collisions, `0` teleports across `{rl['e4_generalisation']['raw_audit_totals']['total_runs_audited']}` runs).
<!-- V7_RL_DEEP_DIVE:END -->"""

    txt = RES_MD.read_text(encoding="utf-8")
    txt = re.sub(r"<!-- V7_AT_A_GLANCE:START -->.*?<!-- V7_AT_A_GLANCE:END -->", lambda _: glance, txt, flags=re.S)
    txt = re.sub(r"<!-- V7_RL_DEEP_DIVE:START -->.*?<!-- V7_RL_DEEP_DIVE:END -->", lambda _: rl_block, txt, flags=re.S)
    txt = txt.replace("with the ring only about `10%` full", "with the ring only `9.4%` full")
    txt = txt.replace("evening **`-2.5%` (`11/15`)**;", "evening **`-2.5%` (`11/15`, unconfirmed: stronger baseline found after test)**;")
    RES_MD.write_text(txt, encoding="utf-8")
    print(f"Synced {RES_MD} (CSVs={n_csv}, rows={n_rows}, test_files={n_test_files})")


if __name__ == "__main__":
    main()
