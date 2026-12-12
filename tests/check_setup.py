"""Phase 1 sanity check: verify SUMO_HOME, sumo-rl, stable-baselines3, and sumo-gui."""

import argparse
import os
import subprocess
import sys


def ensure_sumo_home() -> str:
    """Confirm SUMO_HOME is set before importing sumo_rl."""
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        print(
            "ERROR: SUMO_HOME is not set in this terminal.\n"
            "If you just installed SUMO, open a new terminal and try again.\n"
            "Otherwise set SUMO_HOME to your SUMO folder (e.g. C:\\Program Files\\SUMO\\)."
        )
        sys.exit(1)
    return sumo_home


def run_builtin_example(steps: int = 20) -> None:
    """Run SUMO-RL's built-in 3-junction cologne3 example for a short loop."""
    import sumo_rl

    print("1/2 Running built-in sumo-rl 'cologne3' example (20 steps)...")
    env = sumo_rl.cologne3(parallel=True, sumo_warnings=False)
    try:
        obs, _ = env.reset(seed=42)
        print(f"    Traffic light agents: {list(obs.keys())}")
        rewards = {}
        for _ in range(steps):
            actions = {agent: env.action_space(agent).sample() for agent in env.agents}
            _, rewards, _, _, _ = env.step(actions)
        print(f"    Completed {steps} steps. Last rewards: {dict(rewards)}")
    finally:
        env.close()


def run_ppo_smoke_test() -> None:
    """Run a tiny Stable-Baselines3 PPO test on SUMO-RL's single-intersection net."""
    import sumo_rl
    from stable_baselines3 import PPO

    print("2/2 Running Stable-Baselines3 PPO smoke test (32 timesteps)...")
    pkg_dir = os.path.dirname(sumo_rl.__file__)
    net_file = os.path.join(
        pkg_dir, "nets", "2way-single-intersection", "single-intersection.net.xml"
    )
    route_file = os.path.join(
        pkg_dir, "nets", "2way-single-intersection", "single-intersection-gen.rou.xml"
    )
    env = sumo_rl.SumoEnvironment(
        net_file=net_file,
        route_file=route_file,
        single_agent=True,
        num_seconds=200,
        sumo_warnings=False,
        sumo_seed=42,
    )
    try:
        model = PPO(
            "MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, verbose=0, seed=42
        )
        model.learn(total_timesteps=32)
        print("    PPO smoke test passed!")
    finally:
        env.close()


def launch_gui() -> None:
    """Open sumo-gui running the built-in cologne3 example simulation."""
    import sumolib
    import sumo_rl

    pkg_dir = os.path.dirname(sumo_rl.__file__)
    cfg_path = os.path.join(pkg_dir, "nets", "RESCO", "cologne3", "cologne3.sumocfg")
    gui_binary = sumolib.checkBinary("sumo-gui")
    print(f"Opening sumo-gui with: {cfg_path}")
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([gui_binary, "-c", cfg_path, "--start", "--delay", "150"], **kwargs)


def main() -> None:
    """Parse CLI arguments and run Phase 1 checks or launch the GUI."""
    parser = argparse.ArgumentParser(description="Verify Phase 1 SUMO + SUMO-RL setup.")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open sumo-gui on the built-in cologne3 simulation instead of headless tests.",
    )
    args = parser.parse_args()

    sumo_home = ensure_sumo_home()
    print(f"SUMO_HOME={sumo_home}")

    if args.gui:
        launch_gui()
        return

    run_builtin_example()
    run_ppo_smoke_test()
    print("All Phase 1 setup checks passed.")


if __name__ == "__main__":
    main()
