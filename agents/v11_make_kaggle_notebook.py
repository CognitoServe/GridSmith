"""Build launch_kit/gridsmith_bench_notebook.ipynb (offline pandas + matplotlib only).

Valid nbformat v4.5 notebook that works identically:
  - on Kaggle (/kaggle/input/gridsmith-bench-v1 or any subdirectory containing results/runs.csv), and
  - locally inside a copy of dataset_release/gridsmith-bench-v1/.

Reproduces headline comparisons and renders 3 simple charts with plain-language captions.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "launch_kit" / "gridsmith_bench_notebook.ipynb"


def md_cell(text: str, cid: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(code: str, cid: str) -> dict:
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def main() -> None:
    cells = [
        md_cell(
            """# GridSmith-Bench v1 — Offline Results & Charts

> **Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.**

This notebook works **completely offline** using only `pandas`, `matplotlib`, and Python's standard library.
It verifies the headline comparisons from `results/runs.csv` and `results/paired_comparisons.csv`, checks the raw-SUMO safety audit totals, and draws **3 simple charts** in plain language.

*Important note:* `results/runs.csv` is the **evaluation set** (3,506 validation and test runs); it excludes tuning and exploration runs.
""",
            "cell-00-intro",
        ),
        code_cell(
            """import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Locate dataset root whether running on Kaggle (/kaggle/input/...) or locally
def find_dataset_root() -> Path:
    candidates = [Path('.'), Path('..')]
    k_in = Path('/kaggle/input')
    if k_in.exists():
        for p in sorted(k_in.rglob('runs.csv')):
            candidates.insert(0, p.parent.parent)
    for c in candidates:
        if (c / 'results' / 'runs.csv').exists() and (c / 'results' / 'claims.json').exists():
            return c.resolve()
    raise FileNotFoundError('Could not find results/runs.csv and results/claims.json nearby.')

DATA = find_dataset_root()
print('Dataset root:', DATA)

runs = pd.read_csv(DATA / 'results' / 'runs.csv')
paired = pd.read_csv(DATA / 'results' / 'paired_comparisons.csv')
audit = pd.read_csv(DATA / 'results' / 'safety_audit.csv')
claims = json.loads((DATA / 'results' / 'claims.json').read_text(encoding='utf-8'))

print(f'Evaluation runs: {len(runs):,} | Paired rows: {len(paired)} | Networks: {sorted(runs.network.unique())}')
tls_aud = audit[audit['audit_type'] == 'raw_tls_transitions']
xml_aud = audit[audit['audit_type'] == 'xml_metric_recompute']
print(f'Raw TLS signal audit: {int(tls_aud.safety_violations.sum())} violations across {int(tls_aud.runs_audited.sum())} audited runs ({int(tls_aud.phase_changes_audited.sum()):,} changes); XML recompute checks: {int(xml_aud.runs_audited.sum())} runs')
""",
            "cell-01-load",
        ),
        md_cell(
            """## 1. Reproducing the headline comparisons from `paired_comparisons.csv`

Every row below compares GridSmith OAC (Optimised Adaptive Control, a rule-based adaptive controller tuned by black-box search — not a learned policy) against the best tuned fixed-time plan for that network.
* Crossings Safe mode adds a 180 s probe green backstop for failed detectors (costs ~16% extra delay).
* Roundabout evening is marked unconfirmed because a post-test validation scan found an 80 s fixed-time cycle ~4% better than the 90 s plan tested.
* Confidence intervals are suppressed whenever `n < 10`.
""",
            "cell-02-table-md",
        ),
        code_cell(
            """headline_ids = [
    'cross_2', 'cross_3', 'cross_4', 'cross_5',
    'rb_r1_1', 'rb_r1_2', 'rb_r1_3', 'rb_r1_4',
    'rb_r2_check_v81',
    'rl_e4_60_bb_opt_mix', 'rl_e4_60_dr_ft_mix', 'rl_e4_60_dr_ft_nom',
]
sub = paired[paired['comparison_id'].isin(headline_ids)].copy()
cols = ['comparison_id', 'label', 'n', 'baseline_mean_s', 'candidate_mean_s', 'pct_change', 'wins', 'verdict']
print(sub[cols].to_string(index=False))

# Check that paired_comparisons matches claims.json on the two 24 h headlines
x_safe = next(r for r in claims['crossings_table'] if 'optA_m6_180 max-safety' in r['label'])
rb_24 = next(r for r in claims['roundabouts_table'] if '24 h' in r['label'])
row_x = paired.set_index('comparison_id').loc['cross_2']
row_rb = paired.set_index('comparison_id').loc['rb_r1_1']
assert abs(float(row_x['candidate_mean_s']) - x_safe['adaptive_s']) < 0.01
assert abs(float(row_rb['candidate_mean_s']) - rb_24['adaptive_s']) < 0.01
print('\\nCHECK OK: 24 h headlines match claims.json exactly.')
""",
            "cell-03-table-code",
        ),
        md_cell(
            """## 2. Chart 1 — Full 24 h delay: Tuned Fixed-Time vs GridSmith OAC

Delay is **backlog-inclusive** (vehicles waiting outside the map to enter are counted). Lower is better.
""",
            "cell-04-c1-md",
        ),
        code_cell(
            """BG, SURF, TXT, MUT, FT_COL, OAC_COL, RL_COL = '#0B0B0C', '#131315', '#F2F2F0', '#A1A1A6', '#8A8A90', '#FF6A1A', '#B4B4BC'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': SURF, 'text.color': TXT, 'axes.labelcolor': TXT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.edgecolor': '#2A2A30'})

x24 = next(r for r in claims['crossings_table'] if 'optA_m6_180 max-safety' in r['label'])
rb24 = next(r for r in claims['roundabouts_table'] if '24 h' in r['label'])

labels = ['4-way crossings (24 h, Safe mode)', 'Signalised roundabouts (24 h, v8.1)']
ft_vals = [x24['dr_ft_s'], rb24['ft_s']]
oac_vals = [x24['adaptive_s'], rb24['adaptive_s']]

fig, ax = plt.subplots(figsize=(8.6, 4.4))
y = [1, 0]
h = 0.34
ax.barh([v + h/2 for v in y], ft_vals, height=h, color=FT_COL, label='Tuned fixed-time plan (assumed)')
ax.barh([v - h/2 for v in y], oac_vals, height=h, color=OAC_COL, label='GridSmith OAC')
for yi, fv, ov, pct in zip(y, ft_vals, oac_vals, [x24['pct_change'], rb24['pct_change']]):
    ax.text(fv + 1.0, yi + h/2, f'{fv:.2f} s', va='center', fontsize=10, color=MUT)
    ax.text(ov + 1.0, yi - h/2, f'{ov:.2f} s ({pct:.1f}%)', va='center', fontsize=10, fontweight='bold', color=OAC_COL)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=11)
ax.set_xlim(0, max(ft_vals) * 1.28)
ax.set_xlabel('Average backlog-inclusive delay (seconds per vehicle — lower is better)')
ax.set_title('24 h Simulated Delay: 3 days each (simulation only)', fontsize=13, fontweight='bold', pad=12)
ax.legend(frameon=False, loc='lower right')
ax.grid(axis='x', color='#232326', linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
plt.show()
print('Caption: GridSmith OAC cut 24 h delay by 23.2% on crossings (Safe mode) and 9.9% on roundabouts (v8.1).')
""",
            "cell-05-c1-code",
        ),
        md_cell(
            """## 3. Chart 2 — Where adaptive control helps on roundabouts (and where it ties)

The 9.9% daily gain on roundabouts comes mostly from **off-peak**. At the morning peak the two plans are a tie, and the evening plan is marked unconfirmed because a post-test validation scan found a stronger 80 s fixed-time cycle.
""",
            "cell-06-c2-md",
        ),
        code_cell(
            """rb_map = {r['label']: r for r in claims['roundabouts_table']}
rb_morn = next(v for k, v in rb_map.items() if 'Normal Morning' in k)
rb_eve = next(v for k, v in rb_map.items() if 'Normal Evening' in k)
rb_off = next(v for k, v in rb_map.items() if 'Normal Off-Peak' in k)

sc_labels = ['Morning peak\\n(tie, 7/15)', 'Evening peak*\\n(unconfirmed, 11/15)', 'Off-peak\\n(way better, 15/15)']
sc_ft = [rb_morn['ft_s'], rb_eve['ft_s'], rb_off['ft_s']]
sc_ad = [rb_morn['adaptive_s'], rb_eve['adaptive_s'], rb_off['adaptive_s']]
sc_pct = [rb_morn['pct_change'], rb_eve['pct_change'], rb_off['pct_change']]

fig, ax = plt.subplots(figsize=(8.6, 4.4))
x = range(len(sc_labels))
w = 0.36
ax.bar([i - w/2 for i in x], sc_ft, width=w, color=FT_COL, label='Tuned fixed-time plan')
from matplotlib.patches import Patch
oac_cols = ['#52525B', '#52525B', OAC_COL]
bars_ad = ax.bar([i + w/2 for i in x], sc_ad, width=w, color=oac_cols, edgecolor='#232326', linewidth=0.9)
bars_ad[1].set_hatch('///')
ax.legend(
    handles=[
        Patch(facecolor=FT_COL, label='Tuned fixed-time plan'),
        Patch(facecolor=OAC_COL, label='GridSmith OAC (way better)'),
        Patch(facecolor='#52525B', hatch='///', edgecolor='#232326', label='GridSmith OAC (tie / unconfirmed)'),
    ],
    frameon=False,
)
for i, fv, av, p in zip(x, sc_ft, sc_ad, sc_pct):
    txt_col = OAC_COL if i == 2 else MUT
    ax.text(i - w/2, fv + 0.8, f'{fv:.1f}s', ha='center', fontsize=9.5, color=MUT)
    ax.text(i + w/2, av + 0.8, f'{av:.1f}s\\n({p:+.1f}%)', ha='center', fontsize=9.5, fontweight='bold', color=txt_col)
ax.set_xticks(list(x))
ax.set_xticklabels(sc_labels, fontsize=10.5)
ax.set_ylim(0, max(sc_ft) * 1.25)
ax.set_ylabel('Average backlog-inclusive delay (s)')
ax.set_title('Roundabouts by Time of Day (15 fresh seeds per scenario)', fontsize=13, fontweight='bold', pad=12)
ax.grid(axis='y', color='#232326', linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
plt.show()
print('*Caption: Post-test scan found an 80 s evening fixed-time cycle ~4% better than the 90 s plan tested; marked unconfirmed, no evening win claimed.')
""",
            "cell-07-c2-code",
        ),
        md_cell(
            """## 4. Chart 3 — Crossings demand sweep & RL vs black-box optimiser

As demand approaches saturation, adaptive gains shrink (falling under 10% at 90% morning scale). On 60 unseen 1-hour crossing runs, **GridSmith-RL** beat tuned fixed-time plans (`-16.8%` and `-18.2%`) but **lost to GridSmith OAC** (`+19.5%`).
""",
            "cell-08-c3-md",
        ),
        code_cell(
            """sweep = claims['demand_sweep']
ov = claims['rl_study']['e4_generalisation']['overall_60_1h_rl_vs']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Left: Demand sweep
scales = [f\"{int(round(r['scale']*100))}%\" for r in sweep]
gaps = [abs(r['pct_change']) for r in sweep]
cols = [OAC_COL if r['verdict'] == 'way better' else '#FDBA74' for r in sweep]
ax1.bar(scales, gaps, color=cols, width=0.58)
ax1.axhline(10.0, color=MUT, linestyle='--', linewidth=1.1, label='10% threshold')
for i, g in enumerate(gaps):
    ax1.text(i, g + 0.8, f'-{g:.1f}%', ha='center', fontsize=10, fontweight='bold', color=TXT)
ax1.set_ylim(0, max(gaps) * 1.24)
ax1.set_xlabel('Morning demand scale (crossings, 10 seeds each)')
ax1.set_ylabel('Delay reduction vs tuned fixed-time (%)')
ax1.set_title('Adaptive Gain Shrinks Near Saturation', fontsize=11.5, fontweight='bold', pad=10)
ax1.legend(frameon=False, loc='upper right')
ax1.grid(axis='y', color='#232326', linewidth=0.8)
ax1.set_axisbelow(True)

# Right: RL vs Optimiser vs FT on 60 unseen 1 h crossing runs
r_labels = ['GridSmith OAC\\n(mixed)', 'GridSmith-RL\\n(experimental)', 'Tuned FT\\n(mixed)']
r_vals = [ov['bb_opt_mix']['ref_mean_s'], ov['bb_opt_mix']['rl_mean_s'], ov['dr_ft_mix']['ref_mean_s']]
r_cols = [OAC_COL, RL_COL, FT_COL]
ax2.barh([2, 1, 0], r_vals, color=r_cols, height=0.56)
for yv, rv in zip([2, 1, 0], r_vals):
    ax2.text(rv + 1.5, yv, f'{rv:.2f} s', va='center', fontsize=10, fontweight='bold', color=TXT)
ax2.set_yticks([2, 1, 0])
ax2.set_yticklabels(r_labels, fontsize=10)
ax2.set_xlim(0, max(r_vals) * 1.22)
ax2.set_xlabel('Mean backlog-inclusive delay (s, lower is better)')
ax2.set_title('60 Unseen 1 h Runs: RL vs Optimiser', fontsize=11.5, fontweight='bold', pad=10)
ax2.grid(axis='x', color='#232326', linewidth=0.8)
ax2.set_axisbelow(True)

fig.tight_layout()
plt.show()
print('Caption: In this setup, black-box search (OAC) was a very strong baseline — RL beat tuned FT but trailed OAC.')
""",
            "cell-09-c3-code",
        ),
        md_cell(
            """## Summary & Honest Limits
- **Crossings (24 h, Safe mode, 3 simulated days):** `63.23 s → 48.58 s` (`-23.2%`).
- **Roundabouts (24 h, v8.1, 3 simulated days):** `29.45 s → 26.55 s` (`-9.9%`), mostly off-peak; morning peak is a tie; evening is unconfirmed.
- **Safety audit:** `0` violations across audited raw SUMO runs (`9,568,379` signal changes in total across the 4 repo audit sets).
- **Not real Chandigarh data:** no pedestrians, no lane-less filtering, assumed demand and fixed-time plans.
- Full code, 3D viewer, and reproducible scripts: https://github.com/CognitoServe/GridSmith
""",
            "cell-10-summary",
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
