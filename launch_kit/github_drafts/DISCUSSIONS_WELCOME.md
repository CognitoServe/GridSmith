# GitHub Discussions — Welcome Post Draft (Not Posted)

**Title:** Welcome to GridSmith — test your own controller on this benchmark

GridSmith tests one question inside Eclipse SUMO: **does adaptive traffic-signal control beat a well-tuned fixed-time plan on real Chandigarh road geometry?**

**What you can do here:**
- Inspect side-by-side 3D replays of roundabouts and 4-way crossings: https://cognitoserve.github.io/GridSmith/
- Reproduce headline checks offline (pandas only, no SUMO needed) using `dataset_release/gridsmith-bench-v1/loader/quickstart.ipynb`.
- Plug your own controller into the same 1-second safety layer (`yellow 4 s`, `all-red 2 s`, `min green 8 s`, `max green 60 s`, `80%` spillback/ring-full gate): see `docs/USE_THIS_FOR_RESEARCH.md`.

**Please keep comparisons honest:**
- This is a synthetic simulation, **not** validated against real Chandigarh counts or timings.
- Always compare against a fairly tuned fixed-time baseline on **fresh** seeds (`n >= 10` for 95% CIs; per-seed values for smaller `n`).
- Report ties, negative results, and collapse/teleport counts just as loudly as wins.

If you test a new controller, re-tune the roundabout evening fixed-time plan, or spot a bug, open a Discussion or Issue!
