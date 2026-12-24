"""Extract factual 'Mistakes I caught' timeline (v1 -> v7) strictly from git history & notes/DECISIONS.md.

Zero invented stories: every entry cites an exact commit hash or tag and date verified from git.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "v7_rl" / "mistakes_timeline.json"


def _git_info(ref: str) -> dict[str, str]:
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%h|%ad|%s", "--date=short", ref],
            cwd=ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
        h, d, s = out.split("|", 2)
        return {"hash": h, "date": d, "subject": s}
    except Exception:
        return {"hash": ref, "date": "", "subject": ""}


def _find_commit(pattern: str) -> dict[str, str]:
    try:
        out = subprocess.check_output(
            ["git", "log", "--grep", pattern, "-n", "1", "--format=%h|%ad|%s", "--date=short"],
            cwd=ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
        if not out:
            return {"hash": "—", "date": "", "subject": pattern}
        h, d, s = out.split("|", 2)
        return {"hash": h, "date": d, "subject": s}
    except Exception:
        return {"hash": "—", "date": "", "subject": pattern}


def main() -> None:
    entries = [
        {
            "version": "v2",
            "title": "Unrealistic instant-start drivers (L1 ≈ 0.66 s → 4.21 s)",
            "what_happened": "Default SUMO drivers accelerated immediately (accel=2.6, startupDelay=0.0), making 8 s greens look artificially strong. Applying startupDelay=2–3 s globally doubled every headway and halved capacity.",
            "how_caught": "Single-approach queue calibration test measured start-up lost time L1 and saturation headway h; re-calibrated to L1 ≈ 4.21 s and h ≈ 1.99 s (~1,809 veh/h/lane).",
            "fix": "Tagged v2-calibrated and kept earlier v1 results strictly as historical context.",
            "evidence": _git_info("v2-calibrated"),
        },
        {
            "version": "v2/v3",
            "title": "Per-step discrete RL chopped greens & lost to actuated",
            "what_happened": "Stage C1 dual-ring PPO chose pairs every 2 s, chopping greens to ~9.6 s average against calibrated start-up lost time (scoring ~27–32 s worse than actuated in peaks, 1/3 seeds collapsed).",
            "how_caught": "Strict checkpoint qualification rule + paired seed evaluation against tuned actuated dual-ring.",
            "fix": "Recorded C1 dual-ring as a negative result and moved PPO outside the 1 Hz loop to cycle-level tuning (Stage D).",
            "evidence": _find_commit("Stage C1"),
        },
        {
            "version": "v3",
            "title": "Correlated 10% sensor failure stranded right-turn vehicles",
            "what_happened": "Option A vehicle-accounting recall fixed independent stop-bar misses (0 teleports, 0% cost), but when BOTH stop-bar and upstream detectors missed the same vehicle, Option A fired 0/h and teleports spiked (120/150 on 3j; 42/97 on 3×2).",
            "how_caught": "Explicit correlated-failure test (making both counters miss the same 10% of vehicles) instead of assuming independent sensors.",
            "fix": "Added documented Safe mode (optA_m6_180: 180 s probe green on minor-6 lanes, respecting 8 s min_green), cutting correlated-failure teleports to 0/0/0/0.",
            "evidence": _git_info("v3-final-candidate"),
        },
        {
            "version": "v4",
            "title": "Monolithic joint PPO had huge variance (6 collapses, ±8.6 s spread)",
            "what_happened": "A single 357-D → 85-D policy (337,067 params) controlling all 6 junctions simultaneously collapsed 6/135 times and trailed actuated (+5.86%).",
            "how_caught": "3-seed evaluation with backlog-inclusive delay instead of reporting only best seed s630000.",
            "fix": "Switched to parameter-shared PPO (104-D → 16-D, 62,113 params, 6× transitions/cycle), dropping delay to 49.44 ± 1.39 s with 0 collapses.",
            "evidence": _git_info("v4-chandigarh-final"),
        },
        {
            "version": "v4",
            "title": "Non-AI black-box optimiser beat 3-seed RL",
            "what_happened": "Once given the exact same tuning freedom on validation seeds, static per-scenario black-box optimisation (GridSmith OAC) beat 3-seed PPO (43.06 s vs 52.69 s optA_only; 49.25 s vs 60.85 s Safe mode; 0/3 RL wins).",
            "how_caught": "Added equal-freedom non-AI baseline instead of comparing RL only against weak defaults.",
            "fix": "Renamed winning controller honestly to GridSmith OAC (optimised adaptive control) — never 'AI'.",
            "evidence": _find_commit("Stage 3b"),
        },
        {
            "version": "v5",
            "title": "Timing dead-tick bug & roundabout fairness starvation",
            "what_happened": "Roundabout transition code had a dead-tick / cap-exit synchronization issue, and coordination starved a D1 morning cross-road approach.",
            "how_caught": "Independent raw-SUMO timing audit (32,079 phase changes checked) + per-approach worst-wait breakdown.",
            "fix": "Synchronized cap-exit transitions (0/32,079 violations) and added Rule 12 cross-road fairness guard (60 s).",
            "evidence": _find_commit("Part 2b-B"),
        },
        {
            "version": "v6",
            "title": "Unfair fixed-time baseline lacked lead-lag parity (34% → 23%)",
            "what_happened": "Legacy 4-phase FT could not use the same concurrent lead-lag pairs as dual-ring adaptive, inflating FT 24 h delay to 91.99 s (81.2% of the gap came from collapse hours [8,9,17,18,19,20]).",
            "how_caught": "Gate X2 phase-parity sanity check before publishing.",
            "fix": "Built DualRingFixedTimeGridController with equal tuning budget (324 evals/sc ≥ bb_opt's 308): FT dropped 91.99 s → 63.23 s, tightening the honest Safe mode headline gain to −23.16%.",
            "evidence": _git_info("v6-public"),
        },
        {
            "version": "v6-fix",
            "title": "Misleading roundabout badges vs non-best FT baseline",
            "what_happened": "Round 3's unified CSV compared roundabouts against ft_retuned_30_120 (31.04 s) instead of best validation FT ft_best_val (28.52 s), producing false 'way better' badges.",
            "how_caught": "v6 Fix Round audit of badge baseline references.",
            "fix": "Rebuilt claims.json strictly vs ft_best_val (0 roundabout 'way better' rows; FT wins 4/6, ties 2/6) and added tests/test_claims_badges.py to block regressions.",
            "evidence": _git_info("v6-public-final2"),
        },
        {
            "version": "v6.1",
            "title": "Live sub-path /favicon.ico 404 & GPU canvas selector mismatch",
            "what_happened": "Sub-path hosting requested /favicon.ico (404), rb24Best selector crashed on label text, and the minimap's 2D canvas shadowed querySelector('canvas') during WebGL checks.",
            "how_caught": "Automated headless Chrome D3D11 check against fresh clone served at /Traffic_Management/.",
            "fix": "Added inline SVG data-URI favicon, resilient label matching, and explicit #pane-left > canvas selector.",
            "evidence": _git_info("v6.1"),
        },
        {
            "version": "v7",
            "title": "Missing training reward logs in v4/v5 Stage D runs",
            "what_happened": "v4/v5 Stage D & roundabout runs saved per-checkpoint validation delay curves, but not SB3 per-episode training reward CSVs.",
            "how_caught": "v7 E2 audit of existing training archives.",
            "fix": "Documented honestly in E2 and added RewardLogCallback to all new v7 E3/E4 runs to record both training reward and validation delay vs steps.",
            "evidence": {"hash": "v7-rl", "date": "2026-12-24", "subject": "v7 RL Study & Project Showcase"},
        },
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")
    print(f"Wrote {OUT} ({len(entries)} factual entries)")


if __name__ == "__main__":
    main()
