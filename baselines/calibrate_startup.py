"""Single-approach 22-car stopped-queue calibration for SUMO start-up lost time and headway."""

import argparse
import os
import statistics
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.safe_env import load_config

sumo_home = os.environ.get("SUMO_HOME") or r"C:\Program Files\SUMO"
os.environ["SUMO_HOME"] = sumo_home
os.environ["PATH"] = f"{sumo_home}\\bin;" + os.environ["PATH"]
if os.path.join(sumo_home, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(sumo_home, "tools"))

try:
    import libsumo as sumo_api
except ImportError:  # pragma: no cover
    import traci as sumo_api


LANE_ID = "W_to_J1_1"
LANE_LEN = 489.60


def run_single_queue_discharge(
    net_file: str,
    tau: float,
    startup_delay: float,
    accel: float,
    sigma: float,
    min_gap: float = 2.5,
    length: float = 4.5,
    max_speed: float = 13.89,
    n_cars: int = 22,
    seed: int = 500,
    countdown_front_k: int = 0,
    cd_accel: float = 1.30,
    cd_startup_delay: float = 0.0,
) -> dict:
    """Measure per-car stop-line crossing times for a stationary queue released at green onset."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rou = tmp / "cal.rou.xml"
        add = tmp / "det.add.xml"
        det_out = tmp / "det_out.xml"

        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<routes>",
            (
                f'    <vType id="car" accel="{accel}" decel="4.5" sigma="{sigma}" '
                f'tau="{tau}" minGap="{min_gap}" length="{length}" maxSpeed="{max_speed}" '
                f'startupDelay="{startup_delay}"/>'
            ),
            (
                f'    <vType id="car_cd" accel="{cd_accel}" decel="4.5" sigma="{sigma}" '
                f'tau="{tau}" minGap="{min_gap}" length="{length}" maxSpeed="{max_speed}" '
                f'startupDelay="{cd_startup_delay}"/>'
            ),
            '    <route id="eb" edges="W_to_J1 J1_to_J2"/>',
        ]
        for i in range(n_cars):
            pos = 380.0 - i * 10.0
            lines.append(
                f'    <vehicle id="c{i+1:02d}" type="car" route="eb" '
                f'depart="0.0" departLane="1" departPos="{pos:.2f}" departSpeed="0.0"/>'
            )
        lines.append("</routes>")
        rou.write_text("\n".join(lines), encoding="utf-8")
        add.write_text(
            f'<additional><inductionLoop id="stopbar" lane="{LANE_ID}" pos="{LANE_LEN - 0.05:.2f}" '
            f'period="1" file="{det_out}"/></additional>',
            encoding="utf-8",
        )

        sumo_api.start([
            "sumo",
            "-n",
            net_file,
            "-r",
            str(rou),
            "-a",
            str(add),
            "--step-length",
            "1.0",
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ])
        cross_entry: dict[str, float] = {}
        try:
            green_t = 45.0
            locked: set[str] = set()
            applied_cd = False
            for _ in range(160):
                t_now = sumo_api.simulation.getTime()
                for vid in sumo_api.vehicle.getIDList():
                    if vid not in locked:
                        sumo_api.vehicle.setLaneChangeMode(vid, 0)
                        locked.add(vid)
                if t_now < green_t:
                    sumo_api.trafficlight.setRedYellowGreenState("J1", "rrrrrrrrrrrrrr")
                else:
                    if countdown_front_k > 0 and not applied_cd:
                        lane_vehs = list(sumo_api.lane.getLastStepVehicleIDs(LANE_ID))
                        for vid in reversed(lane_vehs[-countdown_front_k:]):
                            sumo_api.vehicle.setType(vid, "car_cd")
                        applied_cd = True
                    sumo_api.trafficlight.setRedYellowGreenState("J1", "rrrGGGrrrrGGGr")

                sumo_api.simulationStep()
                for v_id, _vl, entry_t, _lt, _vt in sumo_api.inductionloop.getVehicleData("stopbar"):
                    if v_id not in cross_entry:
                        cross_entry[v_id] = float(entry_t)
        finally:
            sumo_api.close()

        times = [cross_entry[f"c{i+1:02d}"] - green_t for i in range(n_cars) if f"c{i+1:02d}" in cross_entry]
        if len(times) < 20:
            raise RuntimeError(f"Only {len(times)} queued cars cleared stop line")
        headways = [times[i] - (times[i - 1] if i > 0 else 0.0) for i in range(20)]
        h_5_20 = (times[19] - times[3]) / 16.0
        h_7_20 = (times[19] - times[5]) / 14.0
        l1_first4 = times[3] - 4.0 * h_5_20
        l1_total = times[19] - 20.0 * h_7_20
        return {
            "times_20": times[:20],
            "headways_20": headways[:20],
            "headway_5_20_s": h_5_20,
            "headway_7_20_s": h_7_20,
            "sat_flow_vphl": 3600.0 / h_7_20,
            "lost_time_first4_s": l1_first4,
            "lost_time_total_s": l1_total,
            "t10_s": times[9],
            "t20_s": times[19],
        }


def run_calibration_suite(cfg: dict | None = None, seeds: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all comparison candidates and return (summary_df, per_car_df)."""
    cfg = cfg or load_config()
    net_file = str(ROOT / cfg["network"]["net_file"])
    vt = cfg["demand"]["vehicle_type"]
    sd_cfg = cfg["startup_delay_study"]

    candidates = [
        ("old_default", "Old Default (acc=2.6, sd=0.0)", dict(tau=1.0, startup_delay=0.0, accel=2.6, sigma=0.5)),
        ("naive_sd1", "Naive sd=1.0 (acc=2.6)", dict(tau=1.0, startup_delay=1.0, accel=2.6, sigma=0.5)),
        ("naive_sd2", "Naive sd=2.0 (acc=2.6)", dict(tau=1.0, startup_delay=2.0, accel=2.6, sigma=0.5)),
        ("naive_sd3", "Naive sd=3.0 (acc=2.6)", dict(tau=1.0, startup_delay=3.0, accel=2.6, sigma=0.5)),
        ("sweep_tau1.1_sd0.5_acc1.8", "Trial (tau=1.1, sd=0.5, acc=1.8)", dict(tau=1.1, startup_delay=0.5, accel=1.8, sigma=0.5)),
        ("sweep_tau1.0_sd0.5_acc1.3", "Trial (tau=1.0, sd=0.5, acc=1.3)", dict(tau=1.0, startup_delay=0.5, accel=1.3, sigma=0.5)),
        ("sweep_tau1.0_sd0.5_acc1.15", "Trial (tau=1.0, sd=0.5, acc=1.15, sig=0.4)", dict(tau=1.0, startup_delay=0.5, accel=1.15, sigma=0.4)),
        (
            "calibrated_default",
            "Calibrated Default (No Countdown)",
            dict(
                tau=float(vt["tau"]),
                startup_delay=float(vt["startup_delay"]),
                accel=float(vt["accel"]),
                sigma=float(vt["sigma"]),
                min_gap=float(vt["min_gap"]),
                length=float(vt["length"]),
                max_speed=float(cfg["network"]["main_road_speed_mps"]),
            ),
        ),
        (
            "calibrated_countdown",
            "Calibrated Countdown (Bangkok k=5)",
            dict(
                tau=float(vt["tau"]),
                startup_delay=float(vt["startup_delay"]),
                accel=float(vt["accel"]),
                sigma=float(vt["sigma"]),
                min_gap=float(vt["min_gap"]),
                length=float(vt["length"]),
                max_speed=float(cfg["network"]["main_road_speed_mps"]),
                countdown_front_k=int(sd_cfg["countdown_front_vehicles"]),
                cd_accel=float(sd_cfg["countdown_front_accel"]),
                cd_startup_delay=float(sd_cfg["countdown_front_startup_delay"]),
            ),
        ),
    ]

    summary_rows: list[dict] = []
    per_car_rows: list[dict] = []

    for key, label, kw in candidates:
        trials = [run_single_queue_discharge(net_file=net_file, seed=500 + s, **kw) for s in range(seeds)]
        h5_vals = [t["headway_5_20_s"] for t in trials]
        h7_vals = [t["headway_7_20_s"] for t in trials]
        sf_vals = [t["sat_flow_vphl"] for t in trials]
        l4_vals = [t["lost_time_first4_s"] for t in trials]
        lt_vals = [t["lost_time_total_s"] for t in trials]
        t20_vals = [t["t20_s"] for t in trials]

        summary_rows.append(
            {
                "config_key": key,
                "label": label,
                "tau_s": kw["tau"],
                "startup_delay_s": kw["startup_delay"],
                "accel_mps2": kw["accel"],
                "sigma": kw["sigma"],
                "countdown_front_k": kw.get("countdown_front_k", 0),
                "lost_time_total_s_mean": round(statistics.mean(lt_vals), 3),
                "lost_time_total_s_std": round(statistics.stdev(lt_vals), 3),
                "lost_time_first4_s_mean": round(statistics.mean(l4_vals), 3),
                "headway_7_20_s_mean": round(statistics.mean(h7_vals), 3),
                "headway_7_20_s_std": round(statistics.stdev(h7_vals), 3),
                "headway_5_20_s_mean": round(statistics.mean(h5_vals), 3),
                "sat_flow_vphl_mean": round(statistics.mean(sf_vals), 1),
                "t20_s_mean": round(statistics.mean(t20_vals), 2),
            }
        )

        for idx in range(20):
            ts = [t["times_20"][idx] for t in trials]
            hs = [t["headways_20"][idx] for t in trials]
            per_car_rows.append(
                {
                    "config_key": key,
                    "label": label,
                    "queue_pos": idx + 1,
                    "crossing_time_s_mean": round(statistics.mean(ts), 3),
                    "headway_s_mean": round(statistics.mean(hs), 3),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(per_car_rows)


def make_calibration_chart(summary_df: pd.DataFrame, per_car_df: pd.DataFrame, out_path: Path) -> None:
    """Plot queue crossing trajectories and start-up lost time vs saturation flow."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    plot_series = [
        ("old_default", "Old Default (L1=0.7s, h=1.90s)", "#7f7f7f", "--"),
        ("naive_sd2", "Naive sd=2.0s (L1=0.9s, h=3.59s - halves cap)", "#d7191c", ":"),
        ("calibrated_default", "Calibrated Default (L1=4.2s, h=1.99s)", "#e6550d", "-"),
        ("calibrated_countdown", "Bangkok Countdown k=5 (L1=2.9s, h=2.00s)", "#1b7837", "-"),
    ]
    ax0 = axes[0]
    for key, lbl, color, ls in plot_series:
        sub = per_car_df[per_car_df["config_key"] == key].sort_values("queue_pos")
        ax0.plot(sub["queue_pos"], sub["crossing_time_s_mean"], label=lbl, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)
    ax0.set_xlabel("Queue Position (1 = Front Stopped Vehicle)")
    ax0.set_ylabel("Stop-Line Crossing Time After Green (s)")
    ax0.set_title("20-Car Queue Discharge Curve (Slope = Headway, Intercept = Lost Time)")
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.legend(fontsize=8.3, loc="upper left")

    ax1 = axes[1]
    keys = ["old_default", "naive_sd2", "calibrated_default", "calibrated_countdown"]
    short_names = ["Old\nDefault", "Naive\nsd=2.0s", "Calibrated\nDefault", "Bangkok\nCountdown"]
    sub_s = summary_df.set_index("config_key").loc[keys]
    x = list(range(len(keys)))
    w = 0.36
    l_vals = sub_s["lost_time_total_s_mean"].tolist()
    sf_vals = (sub_s["sat_flow_vphl_mean"] / 400.0).tolist()  # plot saturation flow alongside or twin axis
    ax1_r = ax1.twinx()
    b1 = ax1.bar([i - w / 2 for i in x], l_vals, w, color="#2b83ba", edgecolor="black", linewidth=0.5, label="Total Start-Up Lost Time (s)")
    b2 = ax1_r.bar([i + w / 2 for i in x], sub_s["sat_flow_vphl_mean"].tolist(), w, color="#abdda4", edgecolor="black", linewidth=0.5, label="Saturation Flow (veh/h/lane)")
    ax1.axhline(4.0, color="#2b83ba", linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.axhline(2.9, color="#1b7837", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1_r.axhline(1800.0, color="#1b7837", linestyle="--", linewidth=1.0, alpha=0.7)

    for rect, val in zip(b1, l_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.12, f"{val:.2f}s", ha="center", va="bottom", fontsize=8.5, color="#08519c")
    for rect, val in zip(b2, sub_s["sat_flow_vphl_mean"].tolist()):
        ax1_r.text(rect.get_x() + rect.get_width() / 2, val + 30, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, color="#006837")

    ax1.set_ylim(0, 6.2)
    ax1_r.set_ylim(0, 2350)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=9)
    ax1.set_ylabel("Total Start-Up Lost Time L1 (s)", color="#08519c")
    ax1_r.set_ylabel("Saturation Flow Rate (veh/h/lane)", color="#006837")
    ax1.set_title("Lost Time vs Saturation Capacity (Target: ~4.0-4.3s -> ~2.9s, ~1800/h/l)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("SUMO Single-Lane Driver Start-Up & Saturation Calibration (20 Seeds)", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate SUMO queue start-up lost time and saturation headway.")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config()
    out_dir = ROOT / cfg["startup_delay_study"].get("calibration_results_dir", "results/calibration")
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_df, per_df = run_calibration_suite(cfg, seeds=args.seeds)
    sum_df.to_csv(out_dir / "calibration_summary.csv", index=False)
    per_df.to_csv(out_dir / "calibration_per_car.csv", index=False)
    make_calibration_chart(sum_df, per_df, out_dir / "calibration_chart.png")

    print("\n=== Single-Lane 22-Car Queue Calibration Results ===")
    for r in sum_df.to_dict("records"):
        print(
            f"{r['config_key']:28s} | L1(tot)={r['lost_time_total_s_mean']:5.2f}±{r['lost_time_total_s_std']:.2f}s "
            f"(L1_1-4={r['lost_time_first4_s_mean']:4.2f}s) | h(7-20)={r['headway_7_20_s_mean']:.3f}s "
            f"({r['sat_flow_vphl_mean']:6.1f} vphl) | t20={r['t20_s_mean']:5.2f}s"
        )
    print(f"Saved calibration tables and chart to {out_dir}")


if __name__ == "__main__":
    main()
