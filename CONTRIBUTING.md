# Contributing to GridSmith

Thanks for exploring **GridSmith**! All results in this repository come from a **Chandigarh-style SUMO simulation** (synthetic demand — **not** validated against real city counts or signal timings). Contributions are welcome as long as safety and fairness rules stay intact.

## Submitting a Custom Controller Result

1. **Clone (shallow recommended; full history is about 200 MB):**
   ```bash
   git clone --depth 1 https://github.com/CognitoServe/GridSmith.git
   cd GridSmith
   ```
2. **Implement your controller factory:**
   Expose a function `make_controller(specs, scenario)` returning an object with `.step_all(traci, vsc)` (ideally wrapping `ActuatedRoundaboutController` so all hard safety rules stay enforced).
3. **Register fresh, unused seeds** (never tune on burned test seeds!):
   - Add your new seed set to `notes/seed_registry.md`.
   - Confirm zero collisions with existing seeds using `git grep -wE`.
4. **Evaluate with `agents/eval_custom_controller.py`:**
   ```bash
   # Validation seeds (default safety check — refuses burned test seeds)
   python agents/eval_custom_controller.py --spec my_mod:make_controller --scenario morning --seeds v5_val_5,v8_rb_val_extra_5

   # Built-in reference examples
   python agents/eval_custom_controller.py --controller bb_opt_v81 --scenario offpeak --seeds v5_val_5
   python agents/eval_custom_controller.py --controller default_actuated --scenario morning --seeds v5_val_5
   ```
   *(Only pass `--allow-non-val` for a one-shot final run on your own newly registered, never-before-used test seeds.)*
5. **Non-negotiable reporting rules:**
   - **Hard safety rules:** never weaken `yellow 4 s`, `all-red 2 s`, `min green 8 s`, `max green 60 s`, `80%` spillback/ring-full gate, or no-conflicting-greens.
   - **Zero disqualifiers:** report `teleports`, `collisions`, `safety_violations`, and `collapsed` counts alongside delay.
   - **Fair baseline:** compare against a tuned fixed-time baseline on the same seeds and budget using backlog-inclusive delay.
   - **Honest statistics:** report paired 95% bootstrap CIs only when `n >= 10` (print per-seed values for `n < 10`), and disclose ties or negative results clearly.
6. **Open an issue or PR:** use the **My controller result** issue template and attach your JSON output (`--json-out`), controller JSON/code, seed list, and raw-SUMO audit result.

## Running Checks Before a PR

```bash
python -B agents/v10_consistency_audit.py
python -B agents/v6_verify_docs.py
python -B agents/v10_verify_dataset.py
python -B -m unittest discover -s tests
```

## Reporting Bugs

Use the **Bug report** issue template and include the exact command, seed, commit hash, and output.
