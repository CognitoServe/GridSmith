# Chandigarh AI Traffic Signals (Multi-Agent RL)

A learning and portfolio project using **SUMO**, **SUMO-RL**, and **Stable-Baselines3** to train AI traffic signal controllers that coordinate across nearby junctions.

## Phase 1: Windows Install & Setup

### 1. Install SUMO and verify `SUMO_HOME`

Open PowerShell and install Eclipse SUMO using `winget`:

```powershell
winget install --id EclipseFoundation.SUMO -e
```

Close and reopen your terminal (so Windows loads the new environment variables), then verify SUMO and `SUMO_HOME`:

```powershell
echo $env:SUMO_HOME
sumo --version
```

The installer sets `SUMO_HOME` to `C:\Program Files\SUMO\` and adds `C:\Program Files\SUMO\bin` to `PATH`. If `echo $env:SUMO_HOME` is empty in a new terminal, set it for your user account:

```powershell
[Environment]::SetEnvironmentVariable("SUMO_HOME", "C:\Program Files\SUMO\", "User")
```

Then open a new terminal window.

### 2. Create the Python virtual environment and install packages

This project uses Python 3.10+ (tested on Python 3.11.9). From the project folder (`d:\Traffic_Management`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Note: `requirements.txt` pins `pettingzoo==1.24.3` because `sumo-rl==1.4.5` is incompatible with newer `pettingzoo` releases (`1.28+`) where `pettingzoo.utils.agent_selector` changed.

## How to Run (Phase 1 Verification)

Make sure your virtual environment is active (`.\.venv\Scripts\Activate.ps1`).

### Run the built-in SUMO-RL + PPO sanity check

```powershell
python tests/check_setup.py
```

This runs:
1. SUMO-RL's built-in 3-junction `cologne3` example for 20 steps.
2. A short Stable-Baselines3 `PPO` smoke test on SUMO-RL's `2way-single-intersection` example.

### Watch the simulation live in `sumo-gui`

```powershell
python tests/check_setup.py --gui
```

This opens `sumo-gui` with the built-in `cologne3` simulation running automatically at a watchable speed (`--start --delay 150`). You can also launch `sumo-gui` directly:

```powershell
sumo-gui -c .\.venv\Lib\site-packages\sumo_rl\nets\RESCO\cologne3\cologne3.sumocfg --start --delay 150
```

## Current Files

- `AGENTS.md` — project plan, safety rules, build phases, and design decisions
- `README.md` — Windows installation and run guide
- `requirements.txt` — pinned Python dependencies for Phase 1
- `tests/check_setup.py` — Phase 1 setup test and `sumo-gui` launcher
