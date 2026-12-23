# Decisions Log (`OVERNIGHT RUN v6`)

| Date | Decision | Reason |
|---|---|---|
| 2026-12-24 | **Decision B / Path 1** | Phase 1a found legacy 4-pair FT lacked lead-lag parity with dual-ring adaptive. Adding full 8-pair lead-lag parity (`DualRingFixedTimeGridController`, `324` evals/sc ≥ `bb_opt` `308`) lowered FT 24 h delay from `91.99 s → 63.23 s`, but `bb_opt` (`optA_m6_180`) still won 24 h (`48.58 s`, **`−23.16%`**, `3/3` wins, CI excludes 0) and every 1 h scenario (`15/15` or `10/10`). Crossings stay the hero tab with the new parity-fixed numbers. |
| 2026-12-24 | **Claim Label updated** | Adopted exact requested wording everywhere in `claims.json`, `docs/index.html`, and `README.md`: `"Chandigarh-style simulation using real road geometry; traffic, demand level and the current-style signal plan NOT validated against real data."` |
| 2026-12-24 | **`claims.json` single source of truth** | Created `agents/v6_build_claims.py` generating `docs/data/claims.json` strictly from verified CSV/JSON files. Both `docs/index.html` Results Panel and `README.md` (`<!-- CLAIMS:START -->` block) are driven by it so text can never outrun the numbers. |
| 2026-12-24 | **Winner named `optimised adaptive control`** | Never called `"AI"` because black-box optimiser (`43.06 s` / `48.58 s` over 24 h) outperformed 3-seed PPO (`52.69 s` / `60.85 s`, `0/3` wins). |
| 2026-12-24 | **MIT `LICENSE` added** | No `LICENSE` file existed in the repo; added standard MIT license per overnight standing rule. |
| 2026-12-24 | **Existing `v6-public` tag preserved** | An earlier commit (`0528712`) already created and pushed tag `v6-public`. Following "no force-push", we leave `v6-public` untouched and create annotated tag `v6-public-final` after merging `v6-wip` into `main`. |
| 2026-12-24 | **Preview MP4 + GIF rendered from real 10 Hz replay** | Used installed `Pillow` + `ffmpeg` to render an exact 20-second side-by-side preview of real seed `2231203` (`x_morning_left.rbz` vs `x_morning_right.rbz`) with live signal heads and counters directly into `docs/preview.mp4` and `docs/preview.gif` (no synthetic animation, no heavy browser recording dependency). |
| 2026-12-24 | **Quality toggle (Low / Medium / High)** | Added in `docs/index.html` toolbar (`pixelRatio`, fog, line markings/detail) so weak laptops hold smooth frame rates while keeping RTX 3050 4 GB class laptops crisp at High. |
