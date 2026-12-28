# Launch Checklist (Manual Owner Steps)

Work through these in order **only after** `data-v1.10`, `launch_kit/`, and the live site are verified.

## 1. GitHub Repository Polish
- [ ] Open repo **Settings / About** and paste text + topics from `launch_kit/github_drafts/ABOUT_AND_TOPICS.md` (`sumo`, `traffic-signal-control`, `reinforcement-learning`, `benchmark`).
- [ ] Enable **GitHub Discussions** (Settings → General → Features → Discussions) and post the welcome note from `launch_kit/github_drafts/DISCUSSIONS_WELCOME.md`.
- [ ] Open the 4 starter issues from `launch_kit/github_drafts/STARTER_ISSUES.md` (pedestrians, real counts, another city, evening FT re-tune).
- [ ] Verify `README.md` banner, GIF, Live demo link, dataset link (once Part 5 wires `dataset_url`), and `docs/USE_THIS_FOR_RESEARCH.md` all render cleanly.

## 2. Kaggle Dataset Release (`data-v1.10`)
- [ ] Review `launch_kit/gridsmith-bench-v1.zip` (or synced `launch_kit/kaggle_upload/`, both built from `data-v1.10`; public files only, no credentials/secrets).
- [ ] Verify the uploaded private dataset matches `launch_kit/KAGGLE_FORM_TEXT.md` (title, subtitle, description, licence `ODbL-1.0`, evaluation-set note).
- [ ] Verify the Kaggle notebook (`launch_kit/gridsmith_bench_notebook.ipynb`) executes cleanly with all 3 charts visible.
- [ ] Switch dataset visibility from **Private → Public** only when you are ready (keep the disclaimer in the first line).
- [ ] Confirm the live public URL is wired into `docs/data/branding.json` (`dataset_url`) and `README.md`.

## 3. Social / Portfolio Launch Post
- [ ] Check every single number in your post against `launch_kit/FACTS_FOR_POST.md` (no forbidden claims, include all 5 mandatory honesty facts).
- [ ] Attach **one** visual format per platform:
  - **LinkedIn / carousel:** `launch_kit/gridsmith_carousel.pdf` (copy alt text from `launch_kit/ALT_TEXT.md`).
  - **X / YouTube / landscape feed (desktop and site only):** `launch_kit/gridsmith_16x9_master.mp4` (`desktop and site only`, not for narrow mobile feeds) + thumbnail `launch_kit/cover_1200x627.png`.
  - **Instagram / mobile-friendly vertical feed:** `launch_kit/gridsmith_4x5_cut.mp4` (every text element `≥ 12 px` at `390 px` width).
  - **README / quick preview:** `launch_kit/loop_5s.gif`.
- [ ] Put links (live demo, GitHub repo, Kaggle dataset) in the post or first comment as preferred, and reply honestly to any questions about real-world Chandigarh validation.

## 4. Final Sanity Check
- [ ] Open `https://cognitoserve.github.io/GridSmith/` on a phone (~390 px wide) and check Hero, Gallery, Demand Sweep, Simulation, Research, Methodology.
- [ ] Confirm `git status` is clean and no API keys/tokens were ever committed or printed.
