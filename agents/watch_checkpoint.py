"""Watch any trained PPO checkpoint or baseline live in sumo-gui with wait-time car colors."""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.actuated_dual_ring import ActuatedDualRingController
from baselines.committed_green import CommittedGreenController
from baselines.coordinated_actuated import CoordinatedActuatedController
from baselines.coordinated_fixed_time import compute_green_wave_lags
from baselines.fixed_time import StaticScheduleController, resolve_scenario_plan
from baselines.max_pressure import MaxPressureController
from baselines.scats import ScatsController
from demand.generate_demand import generate_scenario_file
from envs.safe_env import NullObservationFunction, SafeSumoEnvironment, load_config, resolve_exp_run_dir

BASELINE_CONTROLLERS = (
    "fixed_time",
    "coordinated_fixed_time",
    "max_pressure",
    "actuated_dual_ring",
    "committed_green",
    "scats",
    "coordinated_actuated",
)


def color_for_wait_time(wait_s: float, threshold_s: float = 90.0) -> tuple[int, int, int, int]:
    """Map vehicle waiting time (s) to RGBA: green (0s) -> yellow (30s) -> orange (60s) -> crimson (90s+)."""
    w = max(0.0, float(wait_s))
    stops = (
        (0.0, (46, 204, 113)),                  # moving / 0 s wait -> green
        (threshold_s / 3.0, (241, 196, 15)),    # 30 s -> yellow
        (2.0 * threshold_s / 3.0, (230, 126, 34)),  # 60 s -> orange
        (threshold_s, (220, 20, 60)),           # >= 90 s fairness threshold -> crimson red
    )
    if w <= 0.0:
        r, g, b = stops[0][1]
        return (r, g, b, 255)
    if w >= threshold_s:
        r, g, b = stops[-1][1]
        return (r, g, b, 255)

    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t0 <= w <= t1:
            frac = (w - t0) / max(1e-6, t1 - t0)
            r = round(c0[0] + frac * (c1[0] - c0[0]))
            g = round(c0[1] + frac * (c1[1] - c0[1]))
            b = round(c0[2] + frac * (c1[2] - c0[2]))
            return (int(r), int(g), int(b), 255)
    return (220, 20, 60, 255)


def infer_exp_from_path_or_model(model_path: Path, cfg: dict, model: Optional[PPO] = None) -> str:
    """Infer the matching [training.<exp>] key from checkpoint path and/or observation dimension."""
    norm = str(model_path).lower().replace("\\", "/")
    # Match longest/most-specific experiment folder names first.
    candidates = sorted(cfg.get("training", {}).keys(), key=len, reverse=True)
    for exp_key in candidates:
        exp_dir_name = Path(cfg["training"][exp_key]["results_dir"]).name.lower()
        if f"/{exp_key}/" in norm or f"/{exp_dir_name}/" in norm or f"_{exp_key}_" in model_path.stem.lower():
            return exp_key

    if model is not None and model.observation_space is not None and len(model.observation_space.shape) == 1:
        obs_dim = int(model.observation_space.shape[0])
        if obs_dim >= 170 and "stage_d_v2" in cfg.get("training", {}):
            return "stage_d_v2"
        if obs_dim >= 150 and "stage_d" in cfg.get("training", {}):
            return "stage_d"
        if obs_dim >= 50 and "stage_b" in cfg.get("training", {}):
            return "stage_b"
        if obs_dim >= 35:
            return "exp_c"
        return "stage_a"

    return "exp_c"


def resolve_model_path(
    cfg: dict,
    controller: Optional[str],
    checkpoint: Optional[str],
    model_arg: Optional[str],
    train_seed: Optional[int] = None,
) -> tuple[Optional[str], Path]:
    """Resolve (exp_name_or_None, checkpoint_zip_path) from --controller / --checkpoint / --model."""
    if model_arg is not None:
        if controller in BASELINE_CONTROLLERS:
            raise ValueError(f"Cannot combine baseline --controller {controller} with --model.")
        m_path = Path(model_arg)
        if not m_path.is_absolute():
            m_path = ROOT / m_path
        if not m_path.exists():
            raise FileNotFoundError(f"Model file not found: {m_path}")
        explicit_exp = controller if (controller and controller in cfg["training"]) else None
        return explicit_exp, m_path

    chosen_ctrl = controller or "exp_c"
    if chosen_ctrl not in cfg["training"]:
        valid = list(BASELINE_CONTROLLERS) + list(cfg.get("training", {}).keys())
        raise ValueError(f"Unknown --controller '{chosen_ctrl}'. Choose from: {valid} or pass --model <path.zip>.")

    exp_name = chosen_ctrl
    exp_dir = resolve_exp_run_dir(cfg, exp_name, train_seed=train_seed)
    if checkpoint is not None:
        raw = str(checkpoint).strip()
        if raw.isdigit():
            ckpt_file = (
                f"stage_d_{int(raw)}_steps.zip"
                if exp_name in ("stage_d", "stage_d_v2")
                else f"ckpt_{int(raw):06d}.zip"
            )
        elif raw.endswith(".zip"):
            ckpt_file = raw
        else:
            ckpt_file = f"{raw}.zip"
        cand = Path(raw) if Path(raw).is_absolute() else (exp_dir / "checkpoints" / ckpt_file)
        if not cand.exists() and (exp_dir / ckpt_file).exists():
            cand = exp_dir / ckpt_file
        if not cand.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cand}")
        return exp_name, cand

    best_name = "best_stage_a_ppo.zip" if exp_name == "stage_a" else f"best_{exp_name}_ppo.zip"
    for candidate in (
        exp_dir / best_name,
        exp_dir / "stage_d_final.zip",
        exp_dir / "long_train_ppo.zip",
        exp_dir / "short_test_ppo.zip",
    ):
        if candidate.exists():
            return exp_name, candidate

    raise FileNotFoundError(
        f"No trained model found in {exp_dir} (checked {best_name}, long_train_ppo.zip, short_test_ppo.zip). "
        "Pass --checkpoint <name> or --model <path.zip>."
    )


def resolve_route_file(cfg: dict, scenario: str, seed: int, tmp_dir: Path) -> tuple[Path, str]:
    """Find an existing test/validation route file or generate one into tmp_dir."""
    demand_dir = ROOT / cfg["demand"]["output_dir"]
    test_path = demand_dir / f"{scenario}_seed{seed}.rou.xml"
    if test_path.exists():
        return test_path, "test demand"

    val_dir = ROOT / cfg["training"]["stage_a"]["val_demand_dir"]
    val_path = val_dir / f"{scenario}_seed{seed}.rou.xml"
    if val_path.exists():
        return val_path, "validation demand"

    gen_path = tmp_dir / f"{scenario}_seed{seed}.rou.xml"
    generate_scenario_file(cfg, scenario, seed, gen_path)
    return gen_path, "generated on-the-fly"


def paint_vehicles_by_wait(sumo, wait_metric: str = "current", threshold_s: float = 90.0) -> tuple[int, int, float]:
    """Update every active vehicle's SUMO color from wait time and return (active, halting, max_wait_s)."""
    veh_ids = sumo.vehicle.getIDList()
    halting = 0
    max_w = 0.0
    for veh_id in veh_ids:
        speed = float(sumo.vehicle.getSpeed(veh_id))
        if wait_metric == "accumulated":
            w = float(sumo.vehicle.getAccumulatedWaitingTime(veh_id))
        else:
            w = float(sumo.vehicle.getWaitingTime(veh_id))
        if speed < 0.1:
            halting += 1
        if w > max_w:
            max_w = w
        sumo.vehicle.setColor(veh_id, color_for_wait_time(w, threshold_s=threshold_s))
    return len(veh_ids), halting, max_w


def _center_corridor_camera(sumo, center_junction: str = "J2", zoom: float = 160.0) -> None:
    """Frame the 3-junction east-west corridor in sumo-gui on startup."""
    try:
        view_id = "View #0"
        x, y = sumo.junction.getPosition(center_junction)
        sumo.gui.setOffset(view_id, x, y)
        sumo.gui.setZoom(view_id, zoom)
    except Exception:
        pass


def watch(
    controller: Optional[str] = None,
    checkpoint: Optional[str] = None,
    model_path: Optional[str] = None,
    scenario: str = "morning",
    seed: int = 42,
    seconds: Optional[int] = None,
    delay_ms: int = 80,
    wait_metric: str = "current",
    max_green_override: Optional[int] = None,
    use_gui: bool = True,
    train_seed: Optional[int] = None,
) -> dict:
    """Launch SUMO/sumo-gui for a chosen controller or checkpoint with wait-time vehicle colors."""
    cfg = load_config()
    demand_cfg = cfg["demand"]
    timings = cfg["signal_timings"]
    total_seconds = int(seconds) if seconds is not None else int(demand_cfg["warmup_seconds"]) + int(demand_cfg["measure_seconds"])
    j_ids = list(cfg["network"]["junction_ids"])
    threshold_s = float(cfg["baselines"]["max_pressure"]["max_red_wait"])

    is_baseline = controller in BASELINE_CONTROLLERS and model_path is None and checkpoint is None
    exp_name = None
    resolved_model_path: Optional[Path] = None
    model: Optional[PPO] = None

    if not is_baseline:
        explicit_exp, resolved_model_path = resolve_model_path(
            cfg, controller, checkpoint, model_path, train_seed=train_seed
        )
        model = PPO.load(str(resolved_model_path), device="cpu")
        exp_name = explicit_exp or infer_exp_from_path_or_model(resolved_model_path, cfg, model=model)
        exp_cfg = cfg["training"][exp_name]
    else:
        if checkpoint is not None:
            raise ValueError(f"Cannot combine baseline --controller {controller} with --checkpoint.")
        exp_cfg = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        route_path, route_source = resolve_route_file(cfg, scenario, seed, Path(tmp_dir))

        if exp_name in ("stage_d", "stage_d_v2"):
            assert model is not None
            from envs.stage_d_env import StageDCorridorEnv

            stats = {"steps": 0, "max_wait_seen_s": 0.0, "teleports": 0, "closed_early": False}
            sumo_ref = {"sumo": None}

            def _watch_cb(_sim_step: float, _states: dict[str, str]) -> None:
                sumo = sumo_ref["sumo"]
                if sumo is None:
                    return
                if use_gui and stats["steps"] == 0:
                    _center_corridor_camera(sumo)
                _active, _halting, max_w = paint_vehicles_by_wait(
                    sumo, wait_metric=wait_metric, threshold_s=threshold_s
                )
                if max_w > stats["max_wait_seen_s"]:
                    stats["max_wait_seen_s"] = max_w
                stats["teleports"] += int(sumo.simulation.getStartingTeleportNumber())
                stats["steps"] += 1

            gui_cmd = f"--delay {int(delay_ms)}" if (use_gui and delay_ms > 0) else None
            sd_env = StageDCorridorEnv(
                route_file=route_path,
                num_seconds=total_seconds,
                sumo_seed=seed,
                step_callback=_watch_cb,
                additional_sumo_cmd=gui_cmd,
                use_gui=use_gui,
                on_start=lambda safe_e: sumo_ref.__setitem__("sumo", safe_e.sumo),
                exp_name=exp_name,
            )
            try:
                obs, _ = sd_env.reset(seed=seed)
                done = False
                while not done:
                    pred, _ = model.predict(obs, deterministic=True)
                    obs, _rw, terminated, truncated, _info = sd_env.step(pred)
                    done = bool(terminated or truncated)
            except Exception as exc:
                if (
                    "connection" in exc.__class__.__name__.lower()
                    or "closed by sumo" in str(exc).lower()
                    or "fatal" in exc.__class__.__name__.lower()
                ):
                    stats["closed_early"] = True
                    print("sumo-gui window closed by user.", flush=True)
                else:
                    raise
            finally:
                sd_env.close()
            print(
                f"Watch session ended: sim_steps={stats['steps']} | max_{wait_metric}_wait={stats['max_wait_seen_s']:.1f}s | teleports={stats['teleports']}",
                flush=True,
            )
            return stats

        extra_cmds: list[str] = []
        if use_gui and delay_ms > 0:
            extra_cmds.extend(["--delay", str(int(delay_ms))])

        env_kwargs: dict = {
            "route_file": str(route_path),
            "num_seconds": total_seconds,
            "use_gui": use_gui,
            "add_system_info": False,
            "add_per_agent_info": False,
            "sumo_warnings": False,
            "sumo_seed": seed,
        }
        if max_green_override is not None:
            env_kwargs["max_green"] = int(max_green_override)
        if extra_cmds:
            env_kwargs["additional_sumo_cmd"] = " ".join(extra_cmds)

        if is_baseline:
            env_kwargs["fixed_ts"] = False
            env_kwargs["observation_class"] = NullObservationFunction
            env_kwargs["reward_fn"] = lambda _ts: 0.0
            if controller in ("fixed_time", "coordinated_fixed_time", "scats"):
                env_kwargs["delta_time"] = 1
                env_kwargs["skip_empty_movements"] = False
            elif controller == "actuated_dual_ring":
                env_kwargs["delta_time"] = int(cfg["baselines"]["actuated_dual_ring"].get("step_seconds", 1))
                env_kwargs["skip_empty_movements"] = bool(
                    cfg["baselines"]["actuated_dual_ring"].get("skip_empty_movements", True)
                )
            elif controller == "committed_green":
                env_kwargs["delta_time"] = int(cfg["baselines"]["committed_green"].get("step_seconds", 1))
                env_kwargs["skip_empty_movements"] = bool(
                    cfg["baselines"]["committed_green"].get("skip_empty_movements", True)
                )
            elif controller == "coordinated_actuated":
                env_kwargs["delta_time"] = int(cfg["baselines"]["coordinated_actuated"].get("step_seconds", 1))
                env_kwargs["skip_empty_movements"] = bool(
                    cfg["baselines"]["actuated_dual_ring"].get("skip_empty_movements", True)
                )
            elif controller == "max_pressure":
                env_kwargs["min_green"] = int(
                    cfg["baselines"]["max_pressure"].get("min_green", cfg["signal_timings"]["min_green"])
                )
        else:
            env_kwargs["fixed_ts"] = False
            env_kwargs["delta_time"] = int(exp_cfg.get("delta_time", cfg["signal_timings"]["delta_time"]))
            env_kwargs["reward_fn"] = str(exp_cfg["reward_fn"])
            env_kwargs["fairness_threshold_s"] = float(exp_cfg.get("fairness_threshold_s", 90.0))
            env_kwargs["fairness_weight"] = float(exp_cfg.get("fairness_weight", 0.0))
            env_kwargs["switch_penalty_weight"] = float(exp_cfg.get("switch_penalty_weight", 0.0))
            env_kwargs["pressure_weight"] = float(exp_cfg.get("pressure_weight", 0.0))
            env_kwargs["neighbour_reward_weight"] = float(exp_cfg.get("neighbour_reward_weight", 0.0))
            env_kwargs["guard_max_red_wait"] = int(exp_cfg.get("guard_max_red_wait", 0))
            env_kwargs["obs_include_max_wait"] = bool(exp_cfg.get("obs_include_max_wait", False))
            env_kwargs["obs_max_wait_norm_s"] = float(exp_cfg.get("obs_max_wait_norm_s", 180.0))
            if "obs_include_neighbours" in exp_cfg:
                env_kwargs["obs_include_neighbours"] = bool(exp_cfg["obs_include_neighbours"])

        header_ctrl = controller if is_baseline else f"{exp_name} ({resolved_model_path.name})"
        print(
            f"Watching {header_ctrl} | scenario={scenario} | seed={seed} ({route_source}) | "
            f"duration={total_seconds}s | delay={delay_ms}ms | color_by={wait_metric}_wait",
            flush=True,
        )
        print(
            "Vehicle color key: Green (0s moving) -> Yellow (30s) -> Orange (60s) -> Crimson Red (>=90s wait)",
            flush=True,
        )

        stats = {"steps": 0, "teleports": 0, "max_wait_seen_s": 0.0, "closed_early": False}
        sumo_holder: dict = {"sumo": None}

        def on_step(sim_step: float, _states: dict[str, str]) -> None:
            sumo = sumo_holder["sumo"]
            if sumo is None:
                return
            stats["teleports"] += int(sumo.simulation.getStartingTeleportNumber())
            n_active, n_halting, max_w = paint_vehicles_by_wait(sumo, wait_metric=wait_metric, threshold_s=threshold_s)
            stats["max_wait_seen_s"] = max(stats["max_wait_seen_s"], max_w)
            if int(sim_step) % 60 == 0 and sim_step > 0:
                print(
                    f"  t={int(sim_step):4d}s | active={n_active:3d} | halted={n_halting:3d} | "
                    f"peak_{wait_metric}_wait={max_w:5.1f}s | teleports={stats['teleports']}",
                    flush=True,
                )

        env_kwargs["step_callback"] = on_step
        env = SafeSumoEnvironment(**env_kwargs)

        try:
            obs_dict = env.reset(seed=seed)
            sumo_holder["sumo"] = env.sumo
            if use_gui:
                _center_corridor_camera(env.sumo)

            static_ctrl: Optional[StaticScheduleController] = None
            mp_ctrl: Optional[MaxPressureController] = None
            act_ctrl: Optional[ActuatedDualRingController] = None
            scats_ctrl: Optional[ScatsController] = None
            if controller in ("fixed_time", "coordinated_fixed_time"):
                plan = resolve_scenario_plan(cfg, scenario=scenario, max_green_override=max_green_override)
                lags = compute_green_wave_lags(cfg, scenario) if controller == "coordinated_fixed_time" else None
                static_ctrl = StaticScheduleController(
                    env,
                    green_durations=plan.get("green_durations"),
                    movement_greens=plan.get("movement_greens"),
                    lags=lags,
                )
            elif controller == "scats":
                scats_ctrl = ScatsController(env, cfg)
            elif controller == "max_pressure":
                mp_ctrl = MaxPressureController(env, max_red_wait=int(cfg["baselines"]["max_pressure"]["max_red_wait"]))
            elif controller == "actuated_dual_ring":
                act_ctrl = ActuatedDualRingController(env, cfg)
            elif controller == "committed_green":
                act_ctrl = CommittedGreenController(env, cfg)
            elif controller == "coordinated_actuated":
                act_ctrl = CoordinatedActuatedController(env, cfg)

            done = {"__all__": False}
            while not done["__all__"]:
                if static_ctrl is not None:
                    actions = static_ctrl.select_actions()
                elif scats_ctrl is not None:
                    actions = scats_ctrl.select_actions()
                elif controller == "max_pressure" and mp_ctrl is not None:
                    actions = mp_ctrl.select_actions()
                elif act_ctrl is not None:
                    actions = act_ctrl.select_actions()
                else:
                    assert model is not None
                    obs_arr = np.stack([obs_dict[j] for j in j_ids], axis=0).astype(np.float32)
                    pred, _ = model.predict(obs_arr, deterministic=True)
                    actions = {j_id: int(pred[i]) for i, j_id in enumerate(j_ids)}

                obs_dict, _rews, done, _infos = env.step(actions)
                stats["steps"] += 1
        except Exception as exc:
            # Handle closing the sumo-gui window cleanly without a noisy traceback.
            if "connection" in exc.__class__.__name__.lower() or "closed by sumo" in str(exc).lower() or "fatal" in exc.__class__.__name__.lower():
                stats["closed_early"] = True
                print("sumo-gui window closed by user.", flush=True)
            else:
                raise
        finally:
            try:
                env.close()
            except Exception:
                pass

    print(
        f"Watch session ended: sim_steps={stats['steps']} | max_{wait_metric}_wait={stats['max_wait_seen_s']:.1f}s | teleports={stats['teleports']}",
        flush=True,
    )
    return stats


def main() -> None:
    """CLI entrypoint to watch any baseline or trained checkpoint in sumo-gui."""
    cfg = load_config()
    choices = list(BASELINE_CONTROLLERS) + list(cfg.get("training", {}).keys())
    parser = argparse.ArgumentParser(description="Watch any checkpoint or baseline live in sumo-gui colored by wait time.")
    parser.add_argument("--controller", "--exp", dest="controller", default=None, help=f"Controller/experiment ({choices}). Default: exp_c (unless --model is given).")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint inside results/<exp>/checkpoints (e.g. ckpt_300000 or 300000).")
    parser.add_argument("--model", default=None, help="Explicit path to a saved PPO .zip checkpoint (overrides --checkpoint).")
    parser.add_argument("--scenario", choices=["morning", "evening", "offpeak"], default="morning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=int, default=None, help="Optional shorter duration in seconds (default: full 3900s episode).")
    parser.add_argument("--delay", type=int, default=80, help="GUI delay in ms per simulation second (default: 80).")
    parser.add_argument("--wait-metric", choices=["current", "accumulated"], default="current", help="Color by current standstill wait or trip-accumulated wait.")
    parser.add_argument("--train-seed", type=int, default=None, help="Training seed sub-run for seed-subdir experiments (e.g. 1000, 2000, 3000).")
    parser.add_argument("--max-green", type=int, default=None, help="Optional max_green override for baselines.")
    parser.add_argument("--no-gui", action="store_true", help="Run headless instead of launching sumo-gui.")
    args = parser.parse_args()

    watch(
        controller=args.controller,
        checkpoint=args.checkpoint,
        model_path=args.model,
        scenario=args.scenario,
        seed=args.seed,
        seconds=args.seconds,
        delay_ms=args.delay,
        wait_metric=args.wait_metric,
        max_green_override=args.max_green,
        use_gui=not args.no_gui,
        train_seed=args.train_seed,
    )


if __name__ == "__main__":
    main()
