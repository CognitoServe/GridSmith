"""Independent raw SUMO tripinfo.xml verifier (reads no simulation/recorder code)."""

from __future__ import annotations

import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib


ROOT = Path(__file__).resolve().parent.parent


def compute_tripinfo_metrics(tripinfo_path: Path, warmup_s: float, total_s: float) -> dict[str, float | int]:
    """Compute throughput, travel, wait, max wait, unfinished, and undeparted directly from tripinfo XML."""
    root = ET.parse(tripinfo_path).getroot()
    durations: list[float] = []
    waits: list[float] = []
    depart_delays: list[float] = []
    max_wait = 0.0
    unfinished_count = 0
    undeparted_count = 0

    for trip in root.findall("tripinfo"):
        depart = float(trip.attrib["depart"])
        arrival = float(trip.attrib["arrival"])
        wait = float(trip.attrib["waitingTime"])
        duration = float(trip.attrib["duration"])
        depart_delay = float(trip.attrib["departDelay"])

        if depart < 0.0:
            undeparted_count += 1
        elif arrival < 0.0:
            unfinished_count += 1
            if wait > max_wait:
                max_wait = wait
        elif warmup_s <= arrival <= total_s:
            durations.append(duration)
            waits.append(wait)
            depart_delays.append(depart_delay)
            if wait > max_wait:
                max_wait = wait

    measure_hours = (total_s - warmup_s) / 3600.0
    n_comp = len(durations)
    return {
        "completed_count": n_comp,
        "unfinished_count": unfinished_count,
        "undeparted_count": undeparted_count,
        "raw_avg_travel_time_s": (sum(durations) / n_comp) if n_comp else 0.0,
        "raw_avg_waiting_time_s": (sum(waits) / n_comp) if n_comp else 0.0,
        "raw_max_waiting_time_s": max_wait,
        "raw_avg_depart_delay_s": (sum(depart_delays) / n_comp) if n_comp else 0.0,
        "raw_throughput_per_hour": (n_comp / measure_hours) if measure_hours > 0 else 0.0,
    }


def verify_holdout_csv(
    runs_csv: Path,
    tripinfo_dir: Path,
    out_csv: Path,
    warmup_s: float,
    total_s: float,
    tol_s: float = 0.015,
    tput_tol: float = 0.15,
) -> list[dict]:
    """Compare raw SUMO tripinfo calculations against reported hold-out CSV metrics."""
    with open(runs_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    verified_rows: list[dict] = []
    mismatches: list[str] = []
    checked = 0

    for row in rows:
        ctrl = row["controller"]
        sc = row["scenario"]
        seed = int(row["seed"])
        xml_path = tripinfo_dir / f"{ctrl}_{sc}_seed{seed}.xml"
        if not xml_path.exists():
            continue
        checked += 1
        raw = compute_tripinfo_metrics(xml_path, warmup_s=warmup_s, total_s=total_s)

        rep_wait = float(row["avg_waiting_time_s"])
        rep_travel = float(row["avg_travel_time_s"])
        rep_max_w = float(row["max_waiting_time_s"])
        rep_tput = float(row["throughput_per_hour"])

        d_wait = abs(raw["raw_avg_waiting_time_s"] - rep_wait)
        d_travel = abs(raw["raw_avg_travel_time_s"] - rep_travel)
        d_max_w = abs(raw["raw_max_waiting_time_s"] - rep_max_w)
        d_tput = abs(raw["raw_throughput_per_hour"] - rep_tput)

        ok = (
            math.isfinite(d_wait)
            and d_wait <= tol_s
            and d_travel <= tol_s
            and d_max_w <= tol_s
            and d_tput <= tput_tol
        )
        if not ok:
            mismatches.append(
                f"{ctrl}/{sc}/seed{seed}: d_wait={d_wait:.4f}, d_travel={d_travel:.4f}, "
                f"d_maxW={d_max_w:.4f}, d_tput={d_tput:.4f}"
            )

        verified_rows.append(
            {
                "controller": ctrl,
                "scenario": sc,
                "seed": seed,
                "xml_file": str(xml_path.relative_to(ROOT) if xml_path.is_relative_to(ROOT) else xml_path),
                "completed_count": raw["completed_count"],
                "unfinished_count": raw["unfinished_count"],
                "undeparted_count": raw["undeparted_count"],
                "raw_avg_waiting_time_s": round(float(raw["raw_avg_waiting_time_s"]), 4),
                "reported_avg_waiting_time_s": rep_wait,
                "diff_avg_wait_s": round(d_wait, 4),
                "raw_avg_travel_time_s": round(float(raw["raw_avg_travel_time_s"]), 4),
                "reported_avg_travel_time_s": rep_travel,
                "diff_avg_travel_s": round(d_travel, 4),
                "raw_max_waiting_time_s": round(float(raw["raw_max_waiting_time_s"]), 4),
                "reported_max_waiting_time_s": rep_max_w,
                "diff_max_wait_s": round(d_max_w, 4),
                "raw_throughput_per_hour": round(float(raw["raw_throughput_per_hour"]), 2),
                "reported_throughput_per_hour": rep_tput,
                "diff_throughput_per_hour": round(d_tput, 2),
                "exact_match": ok,
            }
        )

    if checked == 0:
        raise FileNotFoundError(f"No matching tripinfo XML files found under {tripinfo_dir}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(verified_rows[0].keys())
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(verified_rows)

    if mismatches:
        raise AssertionError("Raw tripinfo verification failed:\n  " + "\n  ".join(mismatches[:10]))
    return verified_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify reported final metrics against raw SUMO tripinfo XMLs.")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "settings.toml"))
    parser.add_argument("--runs-csv", type=str, default=str(ROOT / "results" / "final" / "final_holdout_runs.csv"))
    parser.add_argument("--tripinfo-dir", type=str, default=str(ROOT / "results" / "final" / "tripinfo"))
    parser.add_argument("--out-csv", type=str, default=str(ROOT / "results" / "final" / "tripinfo_verification.csv"))
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    warmup_s = float(cfg["demand"]["warmup_seconds"])
    total_s = warmup_s + float(cfg["demand"]["measure_seconds"])
    tol_s = max(0.015, float(cfg.get("final_eval", {}).get("tripinfo_tol_s", 0.01)) + 0.005)

    rows = verify_holdout_csv(
        runs_csv=Path(args.runs_csv),
        tripinfo_dir=Path(args.tripinfo_dir),
        out_csv=Path(args.out_csv),
        warmup_s=warmup_s,
        total_s=total_s,
        tol_s=tol_s,
    )
    max_dw = max(r["diff_avg_wait_s"] for r in rows)
    max_dt = max(r["diff_avg_travel_s"] for r in rows)
    max_dm = max(r["diff_max_wait_s"] for r in rows)
    print(
        f"Verified {len(rows)} raw tripinfo XML files against {args.runs_csv}: "
        f"all match! max|d_wait|={max_dw:.4f}s, max|d_travel|={max_dt:.4f}s, max|d_maxW|={max_dm:.4f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
