"""Open two side-by-side sumo-gui windows for Chandigarh 3x2 grid: Actuated vs Shared AI.

Vehicles are coloured by accumulated waiting time:
  green  (<15 s) -> yellow (15-45 s) -> orange (45-90 s) -> red (>90 s)

Usage:
  .\\.venv\\Scripts\\python.exe agents/watch_grid_compare.py --scenario morning --seed 750113 --delay 120
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demand.generate_chandigarh_3x2 import generate_scenario_file
from envs.grid_3x2_env import (
    ActuatedGridController,
    CoordinatedActuatedGridController,
    load_grid_config,
    parse_grid_network_specs,
)
from envs.stage_d_shared_env import _SharedCycleTracker, _pending_by_junction, decode_shared_actions

DEFAULT_AI_MODEL = ROOT / "results" / "chandigarh_3x2" / "stage2b" / "stage_d_shared" / "seed_740000" / "best_stage_d_shared.zip"


def wait_to_rgba(wait_s: float) -> tuple[int, int, int, int]:
    """Smooth green -> yellow -> orange -> red colour map by waiting time (s)."""
    w = max(0.0, float(wait_s))
    if w < 15.0:
        t = w / 15.0
        return (int(52 + 199 * t), int(168 + 20 * t), int(83 * (1 - t)), 255)
    if w < 45.0:
        t = (w - 15.0) / 30.0
        return (251, int(188 - 60 * t), 5, 255)
    if w < 90.0:
        t = (w - 45.0) / 45.0
        return (int(251 - 17 * t), int(128 - 61 * t), int(5 + 48 * t), 255)
    return (220, 20, 20, 255)


def _run_window(
    mode: str,
    scenario: str,
    seed: int,
    delay_ms: int,
    seconds: int,
    model_path: str,
    pos_x: int,
    pos_y: int,
    win_w: int,
    win_h: int,
    gui: bool = True,
) -> None:
    # Real sumo-gui requires actual traci (NOT libsumo)
    os.environ["LIBSUMO_AS_TRACI"] = "0"
    import traci
    from stable_baselines3 import PPO

    cfg = load_grid_config()
    j_ids = list(cfg["network"]["junction_ids"])
    specs = parse_grid_network_specs(ROOT / cfg["network"]["net_file"], j_ids)

    rp_dir = ROOT / "demand" / "chandigarh_3x2" / "s2b_test"
    rp = rp_dir / f"{scenario}_seed{seed}.rou.xml"
    if not rp.exists():
        rp_dir = ROOT / "demand" / "chandigarh_3x2" / "watch"
        rp_dir.mkdir(parents=True, exist_ok=True)
        rp = rp_dir / f"{scenario}_seed{seed}.rou.xml"
        generate_scenario_file(cfg, scenario, seed, rp)

    binary = "sumo-gui" if gui else "sumo"
    cmd = [
        binary,
        "-n", str(ROOT / cfg["network"]["net_file"]),
        "-r", str(rp),
        "--seed", str(int(seed)),
        "--step-length", "1.0",
        "--lateral-resolution", "0",
        "--time-to-teleport", str(int(cfg["signal_timings"].get("time_to_teleport", 300))),
        "--no-warnings", "true",
        "--no-step-log", "true",
    ]
    if gui:
        cmd += [
            "--start",
            "--quit-on-end", "false",
            "--delay", str(int(delay_ms)),
            "--window-size", f"{win_w},{win_h}",
            "--window-pos", f"{pos_x},{pos_y}",
        ]

    label = f"{mode}_{seed}"
    traci.start(cmd, label=label)
    conn = traci.getConnection(label)
    try:
        if gui:
            # Frame the full 6-junction grid (D1..D3, U1..U3)
            xs, ys = [], []
            for j in j_ids:
                px, py = conn.junction.getPosition(j)
                xs.append(px); ys.append(py)
            pad = 220.0
            try:
                conn.gui.setBoundary("View #0", min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
            except Exception:
                pass

        vsc: dict[str, float] = {}
        if mode == "actuated":
            ctrl = ActuatedGridController(specs, cfg, green_extension_s=1.5, max_gap_s=2.5)
            model = None
            tracker = None
        else:
            ctrl = CoordinatedActuatedGridController(specs, cfg, auto_update=False)
            model = PPO.load(model_path, device="cpu")
            from envs.sensor_noise import SensorFeed
            tracker = _SharedCycleTracker(specs, SensorFeed(None))

        last_cyc = 82.0
        last_cs = 0.0
        next_dec = 300
        title = "ACTUATED DUAL-RING" if mode == "actuated" else "SHARED 6J STAGE D AI"
        print(f"[{title}] started ({scenario}, seed={seed}, delay={delay_ms} ms)", flush=True)

        for t in range(int(seconds)):
            if model is not None and tracker is not None and t >= next_dec:
                bp = ctrl._compute_plan()
                ctrl.last_base_plan = bp
                p_by_j = _pending_by_junction(conn, j_ids, tracker.orig_cache)
                obs = tracker.build_shared_obs(conn, ctrl, vsc, last_cyc, last_cs, bp, p_by_j)
                acts, _ = model.predict(obs, deterministic=True)
                dec = decode_shared_actions(acts, j_ids, bp, ctrl.min_green, ctrl.max_green)
                last_cyc = float(dec["cycle_s"])
                last_cs = float(dec["coord_strength"])
                ctrl.apply_tuner_params(
                    mov_max_greens_by_j=dec["mov_max_greens_by_j"],
                    max_gap_by_j=dec["max_gap_by_j"],
                    ring_order_by_j=dec["ring_order_by_j"],
                    offsets_by_j=dec["offsets_by_j"],
                    cycle_s=last_cyc,
                    coord_strength=last_cs,
                )
                tracker.reset_window(p_by_j)
                next_dec = t + max(15, int(round(last_cyc)))

            st_map = ctrl.step_all(conn, vsc)
            for j, st in st_map.items():
                conn.trafficlight.setRedYellowGreenState(j, st)
            conn.simulationStep()
            if tracker is not None:
                tracker.record_tick(conn, ctrl)

            # Colour every active vehicle by accumulated waiting time
            if gui:
                for vid in conn.vehicle.getIDList():
                    w = float(conn.vehicle.getWaitingTime(vid))
                    conn.vehicle.setColor(vid, wait_to_rgba(w))

            if t > 0 and t % 60 == 0:
                vids = conn.vehicle.getIDList()
                mw = max((float(conn.vehicle.getWaitingTime(v)) for v in vids), default=0.0)
                aw = (sum(float(conn.vehicle.getWaitingTime(v)) for v in vids) / len(vids)) if vids else 0.0
                pend = len(conn.simulation.getPendingVehicles())
                print(f"[{title}] t={t:4d}s | active={len(vids):3d} | pend={pend:2d} | cur_avg_wait={aw:5.1f}s | cur_max_wait={mw:5.1f}s", flush=True)
    except Exception as exc:
        print(f"[{mode}] exited: {exc}", flush=True)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="morning", choices=["morning", "evening", "offpeak"])
    parser.add_argument("--seed", type=int, default=750113)
    parser.add_argument("--delay", type=int, default=120, help="ms per sim step in sumo-gui")
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--ai-model", default=str(DEFAULT_AI_MODEL))
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--single", choices=["actuated", "ai", ""], default="")
    parser.add_argument("--pos-x", type=int, default=0)
    parser.add_argument("--pos-y", type=int, default=40)
    parser.add_argument("--win-w", type=int, default=940)
    parser.add_argument("--win-h", type=int, default=820)
    args = parser.parse_args()

    if args.single:
        _run_window(
            args.single, args.scenario, args.seed, args.delay, args.seconds,
            args.ai_model, args.pos_x, args.pos_y, args.win_w, args.win_h,
            gui=not args.no_gui,
        )
        return

    # Launch two independent side-by-side windows
    py = sys.executable
    script = str(Path(__file__).resolve())
    p_left = subprocess.Popen([
        py, script, "--single", "actuated", "--scenario", args.scenario, "--seed", str(args.seed),
        "--delay", str(args.delay), "--seconds", str(args.seconds),
        "--pos-x", "0", "--pos-y", "40", "--win-w", "940", "--win-h", "820",
    ] + (["--no-gui"] if args.no_gui else []))
    p_right = subprocess.Popen([
        py, script, "--single", "ai", "--scenario", args.scenario, "--seed", str(args.seed),
        "--delay", str(args.delay), "--seconds", str(args.seconds), "--ai-model", args.ai_model,
        "--pos-x", "950", "--pos-y", "40", "--win-w", "940", "--win-h", "820",
    ] + (["--no-gui"] if args.no_gui else []))
    print(f"Launched side-by-side windows (PIDs: actuated={p_left.pid}, ai={p_right.pid}).")
    p_left.wait()
    p_right.wait()


if __name__ == "__main__":
    main()
