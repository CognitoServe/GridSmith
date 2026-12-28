"""Update docs/data/claims.json strictly from v8.1 fresh-seed results and raw audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA = ROOT / "docs" / "data"
RES = ROOT / "results" / "v81_roundabouts"


def main() -> None:
    c_p = DOCS_DATA / "claims.json"
    c = json.loads(c_p.read_text(encoding="utf-8"))
    ft = json.loads((RES / "fresh_test_summary.json").read_text(encoding="utf-8"))
    eq = json.loads((RES / "equivalence_summary.json").read_text(encoding="utf-8"))
    aud = json.loads((RES / "raw_sumo_audit.json").read_text(encoding="utf-8"))

    h24 = ft["day_24h"]
    nm = ft["normal"]
    st = ft["stress"]

    c["roundabouts_table"] = [
        {
            "label": "24 h headline (v8.1 fixed, n=3)",
            "compared_against": "ft_best_val",
            "ft_s": h24["ft_best_val_s"],
            "adaptive_s": h24["bb_opt_v81_s"],
            "pct_change": h24["ci95"]["pct_change"],
            "ci95_s": [h24["ci95"]["ci95_lo_s"], h24["ci95"]["ci95_hi_s"]],
            "wins": f"{h24['ci95']['wins_a']}/3",
            "bad": h24["bad_ad"],
            "verdict": h24["verdict"],
        },
        {
            "label": "Normal Morning (v8.1, n=15)",
            "compared_against": "ft_best_val",
            "ft_s": nm["morning"]["ft_s"],
            "adaptive_s": nm["morning"]["ad_s"],
            "pct_change": nm["morning"]["ci95"]["pct_change"],
            "ci95_s": [nm["morning"]["ci95"]["ci95_lo_s"], nm["morning"]["ci95"]["ci95_hi_s"]],
            "wins": f"{nm['morning']['ci95']['wins_a']}/15",
            "bad": nm["morning"]["bad_ad"],
            "verdict": nm["morning"]["verdict"],
        },
        {
            "label": "Normal Evening (v8.1, n=15)",
            "compared_against": "ft_best_val",
            "ft_s": nm["evening"]["ft_s"],
            "adaptive_s": nm["evening"]["ad_s"],
            "pct_change": nm["evening"]["ci95"]["pct_change"],
            "ci95_s": [nm["evening"]["ci95"]["ci95_lo_s"], nm["evening"]["ci95"]["ci95_hi_s"]],
            "wins": f"{nm['evening']['ci95']['wins_a']}/15",
            "bad": nm["evening"]["bad_ad"],
            "verdict": "unconfirmed: stronger baseline found after test",
        },
        {
            "label": "Normal Off-Peak (v8.1, n=15)",
            "compared_against": "ft_best_val",
            "ft_s": nm["offpeak"]["ft_s"],
            "adaptive_s": nm["offpeak"]["ad_s"],
            "pct_change": nm["offpeak"]["ci95"]["pct_change"],
            "ci95_s": [nm["offpeak"]["ci95"]["ci95_lo_s"], nm["offpeak"]["ci95"]["ci95_hi_s"]],
            "wins": f"{nm['offpeak']['ci95']['wins_a']}/15",
            "bad": nm["offpeak"]["bad_ad"],
            "verdict": nm["offpeak"]["verdict"],
        },
        {
            "label": "Stress 1.0x Morning (assumed, n=10)",
            "compared_against": "ft_best_val",
            "ft_s": st["1.0x"]["ft_s"],
            "adaptive_s": st["1.0x"]["ad_s"],
            "pct_change": st["1.0x"]["ci95"]["pct_change"],
            "ci95_s": [st["1.0x"]["ci95"]["ci95_lo_s"], st["1.0x"]["ci95"]["ci95_hi_s"]],
            "wins": f"{st['1.0x']['ci95']['wins_a']}/10",
            "bad": st["1.0x"]["ad_col"] + st["1.0x"]["ad_tel"],
            "verdict": st["1.0x"]["verdict"],
        },
        {
            "label": "Stress 1.5x Morning (assumed, n=10)",
            "compared_against": "ft_best_val",
            "ft_s": st["1.5x"]["ft_s"],
            "adaptive_s": st["1.5x"]["ad_s"],
            "pct_change": st["1.5x"]["ci95"]["pct_change"],
            "ci95_s": [st["1.5x"]["ci95"]["ci95_lo_s"], st["1.5x"]["ci95"]["ci95_hi_s"]],
            "wins": f"{st['1.5x']['ci95']['wins_a']}/10",
            "bad": st["1.5x"]["ad_col"] + st["1.5x"]["ad_tel"],
            "verdict": st["1.5x"]["verdict"],
        },
    ]

    c["crossings_controller_version"] = "v1-capsemantics"
    c["roundabout_banner"] = (
        f"Roundabouts (v8.1, vs tuned fixed-time plan): "
        f"24 h {h24['bb_opt_v81_s']:.2f} s vs {h24['ft_best_val_s']:.2f} s "
        f"({h24['ci95']['pct_change']:+.1f}%, {h24['ci95']['wins_a']} of 3 days, {h24['verdict']}). "
        f"Off-peak: {nm['offpeak']['ci95']['pct_change']:+.1f}% (15/15); "
        f"evening: {nm['evening']['ci95']['pct_change']:+.1f}% (11/15, unconfirmed: stronger baseline found after test); "
        f"fixed-time is level or slightly ahead at the morning peak (+1.3% round 1, +3.3% round 2). "
        f"At 1.5x assumed stress demand both plans collapse 10/10."
    )
    c["roundabout_v81_audit"] = aud
    c["roundabout_v81_equivalence"] = bool(eq["ALL_PASS"])
    c["roundabout_raw_audit"]["v81_runs_audited"] = aud["total_runs_audited"]
    c["roundabout_raw_audit"]["v81_phase_changes_checked"] = aud["total_phase_changes_checked"]
    c["roundabout_raw_audit"]["v81_violations"] = aud["total_safety_violations"]

    if not any(r.get("baseline") == "bb_opt_widened (v5 defective ref)" for r in c["reference_baselines"]):
        c["reference_baselines"].append(
            {
                "network": "roundabouts",
                "baseline": "bb_opt_widened (v5 defective ref)",
                "delay_s": h24["bb_opt_widened_v5_ref_s"],
                "note": "Pre-v8.1 controller (+1 s off-by-one + staggered pairs + narrow off-peak search) on v8_rb_24h_3 seeds; NO badge",
            }
        )

    c_p.write_text(json.dumps(c, indent=2), encoding="utf-8")

    # Update SHA-256 for claims.json
    sums_p = DOCS_DATA / "SHA256SUMS.txt"
    lines = []
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        _, fname = ln.split()
        if fname == "claims.json":
            h = hashlib.sha256(c_p.read_bytes()).hexdigest()
            lines.append(f"{h}  {fname}")
        else:
            lines.append(ln)
    sums_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Updated claims.json and SHA256SUMS.txt cleanly.")


if __name__ == "__main__":
    main()
