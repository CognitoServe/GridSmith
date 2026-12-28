"""Generate dark-theme v8 docs/data/per_scenario_gains.svg strictly from docs/data/claims.json.

Ensures:
  - Crossings bars use #FF6A1A for wins (dashed grey for default recall*)
  - Roundabouts bars use #FF6A1A ONLY for confirmed gains (24 h, Off-peak),
    and neutral grey #8A8A90 for Morning peak (level) AND Evening peak (unconfirmed),
    with Evening peak explicitly labelled "unconfirmed".
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"
OUT_SVG = ROOT / "docs" / "data" / "per_scenario_gains.svg"


def r1(v: float) -> str:
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def main() -> None:
    c = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    rb_rows = {
        "24h": next(r for r in c["roundabouts_table"] if "24 h" in r["label"]),
        "morn": next(r for r in c["roundabouts_table"] if "Normal Morning" in r["label"]),
        "eve": next(r for r in c["roundabouts_table"] if "Normal Evening" in r["label"]),
        "off": next(r for r in c["roundabouts_table"] if "Normal Off-Peak" in r["label"]),
    }
    x_rows = [
        ("24 h Safe mode (main)", next(r for r in c["crossings_table"] if "optA_m6_180 max-safety" in r["label"]), "main"),
        ("24 h default recall*", next(r for r in c["crossings_table"] if "optA_only default" in r["label"]), "dashed"),
        ("Morning (n=15)", next(r for r in c["crossings_table"] if "Normal Morning" in r["label"]), "win"),
        ("Evening (n=15)", next(r for r in c["crossings_table"] if "Normal Evening" in r["label"]), "win"),
        ("Off-peak (n=15)", next(r for r in c["crossings_table"] if "Normal Off-Peak" in r["label"]), "win"),
        ("Random ±25% morn (10)", next(r for r in c["crossings_table"] if "±25% Morning" in r["label"]), "win"),
        ("Random ±25% eve (10)", next(r for r in c["crossings_table"] if "±25% Evening" in r["label"]), "disq"),
    ]

    # Left panel: x0 = 330.0 (0%), scale = 3.55 px per %  -> right-hand label column starts at 352..498 (zero overlap with 0% axis or bars!)
    x0_l, sc_l = 330.0, 3.55
    rb_items = [
        ("24 h day (3 days)", f"{rb_rows['24h']['adaptive_s']:.2f} vs {rb_rows['24h']['ft_s']:.2f} s", rb_rows["24h"]["pct_change"], f"−{r1(abs(rb_rows['24h']['pct_change']))}%", "#FF6A1A", "#F2F2F0", True),
        ("Morning peak (n=15)", f"{rb_rows['morn']['adaptive_s']:.2f} vs {rb_rows['morn']['ft_s']:.2f} s · level", rb_rows["morn"]["pct_change"], f"+{r1(rb_rows['morn']['pct_change'])}% (level)", "#8A8A90", "#A1A1A6", False),
        ("Evening peak (n=15)", f"{rb_rows['eve']['adaptive_s']:.2f} vs {rb_rows['eve']['ft_s']:.2f} s · unconfirmed", rb_rows["eve"]["pct_change"], f"−{r1(abs(rb_rows['eve']['pct_change']))}% (unconf.)", "#8A8A90", "#A1A1A6", False),
        ("Off-peak (n=15)", f"{rb_rows['off']['adaptive_s']:.2f} vs {rb_rows['off']['ft_s']:.2f} s", rb_rows["off"]["pct_change"], f"−{r1(abs(rb_rows['off']['pct_change']))}%", "#FF6A1A", "#FF6A1A", False),
    ]
    left_svg = []
    for idx, (lbl, sub, pct, val_txt, bar_col, txt_col, is_main) in enumerate(rb_items):
        y = 173.5 + idx * 56.0
        w = abs(pct) * sc_l
        bx = x0_l - w if pct < 0 else x0_l
        bh = 16 if is_main else 13
        by = y - 10.0 if is_main else y - 8.5
        fw = "700" if is_main else "500"
        lc = "#F2F2F0" if is_main else "#A1A1A6"
        hatch = ' fill-opacity="0.72" stroke="#8A8A90" stroke-width="1" stroke-dasharray="3 2"' if "unconf" in val_txt or "unconfirmed" in sub else ""
        left_svg.append(f'<text x="44" y="{y:.1f}" fill="{lc}" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="12" font-weight="{fw}">{lbl}</text>')
        left_svg.append(f'<text x="44" y="{y+14.0:.1f}" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="9.5">{sub}</text>')
        left_svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bh}" rx="3" fill="{bar_col}"{hatch}/>')
        left_svg.append(f'<text x="494" y="{y+2.0:.1f}" text-anchor="end" fill="{txt_col}" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5" font-weight="600">{val_txt}</text>')

    # Right panel: x0 = 856.0 (0%), EXACT SAME scale = 3.55 px per % as left panel!
    x0_r, sc_r = 856.0, 3.55
    right_svg = []
    for idx, (lbl, row, kind) in enumerate(x_rows):
        y = 163.4 + idx * 32.0
        pct = float(row["pct_change"])
        w = abs(pct) * sc_r
        bx = x0_r - w
        is_main = kind == "main"
        bh = 16 if is_main else 13
        by = y - 10.0 if is_main else y - 8.5
        fw = "700" if is_main else "500"
        lc = "#F2F2F0" if is_main else "#A1A1A6"
        sub = f"{row['adaptive_s']:.2f} vs {row['dr_ft_s']:.2f} s"
        if is_main:
            sub += " · 3 days"
        elif kind == "dashed":
            sub += " · no 180 s probe"
        elif kind == "disq":
            sub += " · 1 collapse (vs 2 FT)"
        rect = (
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bh}" rx="3" fill="#18181B" stroke="#8A8A90" stroke-width="1.5" stroke-dasharray="4 3"/>'
            if kind == "dashed"
            else (
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bh}" rx="3" fill="#8A8A90" fill-opacity="0.72" stroke="#8A8A90" stroke-width="1" stroke-dasharray="3 2"/>'
                if kind == "disq"
                else f'<rect x="{bx:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bh}" rx="3" fill="#FF6A1A"/>'
            )
        )
        t_col = "#F2F2F0" if is_main else ("#A1A1A6" if kind in ("dashed", "disq") else "#FF6A1A")
        val_disp = f"−{r1(abs(pct))}% (disq.)" if kind == "disq" else f"−{r1(abs(pct))}%"
        right_svg.append(f'<text x="548" y="{y:.1f}" fill="{lc}" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="12" font-weight="{fw}">{lbl}</text>')
        right_svg.append(f'<text x="548" y="{y+14.0:.1f}" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="9.5">{sub}</text>')
        right_svg.append(rect)
        right_svg.append(f'<text x="1000" y="{y+2.0:.1f}" text-anchor="end" fill="{t_col}" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5" font-weight="600">{val_disp}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 480" width="1040" height="480" role="img" aria-label="Per-scenario delay change: GridSmith OAC vs tuned fixed-time plan">
<rect width="1040" height="480" rx="12" fill="#0B0B0C"/>
<text x="24" y="34" fill="#F2F2F0" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="18" font-weight="700">Delay change vs tuned fixed-time plan (backlog-inclusive, lower is better)</text>
<text x="24" y="54" fill="#A1A1A6" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="12">Both panels share the same x-scale · Orange = confirmed OAC lower delay · Grey = level, unconfirmed, or disq. · claims.json</text>
<rect x="24" y="72" width="486" height="362" rx="12" fill="#131315" stroke="#232326"/>
<text x="44" y="102" fill="#F2F2F0" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="16" font-weight="700">Signalised Roundabouts (v8.1)</text>
<text x="44" y="122" fill="#A1A1A6" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="11.5">vs ft_best_val · Round 1 fresh seeds</text>
<line x1="223.5" y1="138" x2="223.5" y2="378" stroke="#323238" stroke-width="1" stroke-dasharray="3 3"/>
<text x="223.5" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">-30%</text>
<line x1="259.0" y1="138" x2="259.0" y2="378" stroke="#323238" stroke-width="1" stroke-dasharray="3 3"/>
<text x="259.0" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">-20%</text>
<line x1="294.5" y1="138" x2="294.5" y2="378" stroke="#323238" stroke-width="1" stroke-dasharray="3 3"/>
<text x="294.5" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">-10%</text>
<line x1="330.0" y1="138" x2="330.0" y2="378" stroke="#A1A1A6" stroke-width="1.4"/>
<text x="330.0" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">0%</text>
<text x="210.0" y="414" fill="#71717A" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="10">← OAC lower delay</text>
<text x="355.0" y="414" text-anchor="end" fill="#71717A" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="10">FT ahead →</text>
{chr(10).join(left_svg)}
<rect x="528" y="72" width="488" height="362" rx="12" fill="#131315" stroke="#232326"/>
<text x="548" y="102" fill="#F2F2F0" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="16" font-weight="700">4-Way Crossings (v1-capsemantics)</text>
<text x="548" y="122" fill="#A1A1A6" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="11.5">vs dr_ft · Safe mode is the main benchmark</text>
<line x1="749.5" y1="138" x2="749.5" y2="378" stroke="#323238" stroke-width="1" stroke-dasharray="3 3"/>
<text x="749.5" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">-30%</text>
<line x1="785.0" y1="138" x2="785.0" y2="378" stroke="#323238" stroke-width="1" stroke-dasharray="3 3"/>
<text x="785.0" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">-20%</text>
<line x1="820.5" y1="138" x2="820.5" y2="378" stroke="#323238" stroke-width="1" stroke-dasharray="3 3"/>
<text x="820.5" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">-10%</text>
<line x1="856.0" y1="138" x2="856.0" y2="378" stroke="#A1A1A6" stroke-width="1.4"/>
<text x="856.0" y="394" text-anchor="middle" fill="#71717A" font-family="Geist Mono, ui-monospace, Consolas, monospace" font-size="10.5">0%</text>
<text x="736.0" y="414" fill="#71717A" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="10">← OAC lower delay</text>
<text x="881.0" y="414" text-anchor="end" fill="#71717A" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="10">FT ahead →</text>
{chr(10).join(right_svg)}
<text x="24" y="458" fill="#FF6A1A" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="11.5" font-weight="600">* Default-recall caveat:</text>
<text x="156" y="458" fill="#A1A1A6" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="11.5">Without Safe mode's 180 s probe green, correlated 10% sensor failure caused 42 teleports (Round 4) vs 0 with Safe mode.</text>
<text x="24" y="473" fill="#71717A" font-family="Inter, Geist, system-ui, -apple-system, Segoe UI, sans-serif" font-size="10.5">Simulation only — Chandigarh-style road geometry; traffic, demand level and fixed-time plans NOT validated against real data.</text>
</svg>
"""
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Regenerated {OUT_SVG}")


if __name__ == "__main__":
    main()
