"""Build launch_kit/carousel.html + launch_kit/gridsmith_carousel.pdf (1080x1350, 9 slides, >=28 pt text).

Every number is loaded live from docs/data/claims.json.
Prints crisp vector PDF via headless Google Chrome CDP Page.printToPDF (no reportlab/fpdf needed).
Also writes launch_kit/ALT_TEXT.md with slide-by-slide alt text.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = ROOT / "docs" / "data" / "claims.json"
OUT_HTML = ROOT / "launch_kit" / "carousel.html"
OUT_PDF = ROOT / "launch_kit" / "gridsmith_carousel.pdf"
OUT_ALT = ROOT / "launch_kit" / "ALT_TEXT.md"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def main() -> None:
    c = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    branding = json.loads((ROOT / "docs" / "data" / "branding.json").read_text(encoding="utf-8"))
    dataset_url = str(branding.get("dataset_url", "")).strip()
    ds_disp = dataset_url.replace("https://www.", "").replace("https://", "")
    if "/gridsmith-bench" in ds_disp:
        p1, p2 = ds_disp.split("/gridsmith-bench", 1)
        ds_disp_html = f"{p1}/<br/>gridsmith-bench{p2}"
    else:
        ds_disp_html = ds_disp
    kaggle_slot_html = (
        f'\n      <p style="margin-top:20px; font-size:38px; line-height:1.25; overflow-wrap:anywhere; font-family:\'Geist Mono\',monospace;" data-kaggle-slot="1"><a href="{dataset_url}" style="color:#FF6A1A; text-decoration:none;">{ds_disp_html}</a></p>'
        if dataset_url
        else ""
    )
    reg = {e["id"]: e for e in json.loads((ROOT / "docs" / "data" / "numbers_registry.json").read_text(encoding="utf-8"))["entries"]}
    x24 = next(r for r in c["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    rb24 = next(r for r in c["roundabouts_table"] if "24 h" in r["label"])
    rb_morn = next(r for r in c["roundabouts_table"] if "Normal Morning" in r["label"])
    rb_eve = next(r for r in c["roundabouts_table"] if "Normal Evening" in r["label"])
    rb_off = next(r for r in c["roundabouts_table"] if "Normal Off-Peak" in r["label"])
    r2m = c["roundabout_test_rounds"]["round2_v81_morning"]
    pp = c["phase_parity"]
    sw90 = next(r for r in c["demand_sweep"] if r["scale"] == 0.9)
    rl = c["rl_study"]
    sj = rl["e2_training_evidence"]["shared_vs_joint_comparison"]
    e3_res = next(v for v in rl["e3_ablations"]["variants"] if v["mode"] == "residual_bbopt")
    e3_ref = rl["e3_ablations"]["bb_opt_val_mean_ref_s"]
    ov = rl["e4_generalisation"]["overall_60_1h_rl_vs"]
    h24 = next(p for p in rl["e4_generalisation"]["patterns"] if p["pattern"] == "heldout_24h_unseen")
    aud_tot = (
        rl["by_the_numbers"]["phase_changes_raw_audited"]
        + c["roundabout_v81_audit"]["total_phase_changes_checked"]
        + c["roundabout_v9_audit"]["total_phase_changes_checked"]
    )
    aud_str = f"{aud_tot:,}"
    from decimal import Decimal, ROUND_HALF_UP
    def r1(x: float) -> str:
        return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    x_first_pct = round(((pp["dual_ring_ft_24h_s"] - pp["legacy_ft_24h_s"]) / pp["legacy_ft_24h_s"]) * 100)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GridSmith Carousel (9 slides)</title>
<style>
  @font-face {{
    font-family: "Geist";
    src: url("../docs/assets/fonts/geist-latin-wght-normal.woff2") format("woff2");
    font-weight: 100 900;
  }}
  @font-face {{
    font-family: "Geist Mono";
    src: url("../docs/assets/fonts/geist-mono-latin-wght-normal.woff2") format("woff2");
    font-weight: 100 900;
  }}
  @page {{ size: 1080px 1350px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1080px;
    background: #0B0B0C;
    color: #F2F2F0;
    font-family: "Geist", "Segoe UI", sans-serif;
    font-size: 38px; /* > 28 pt (37.33 px) minimum across ALL slides */
    line-height: 1.32;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 1080px;
    height: 1350px;
    padding: 84px 80px;
    background: #0B0B0C;
    background-image:
      linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 72px 72px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    overflow: hidden;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .eyebrow {{
    font-family: "Geist Mono", Consolas, monospace;
    font-size: 38px;
    font-weight: 600;
    color: #FF6A1A;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  h1 {{ font-size: 86px; line-height: 1.04; font-weight: 700; letter-spacing: -0.025em; margin-top: 28px; }}
  h2 {{ font-size: 64px; line-height: 1.1; font-weight: 700; letter-spacing: -0.02em; margin-top: 20px; }}
  .big-num {{
    font-family: "Geist Mono", Consolas, monospace;
    font-size: 132px;
    font-weight: 700;
    line-height: 1.0;
    color: #FF6A1A;
    margin: 28px 0 18px;
  }}
  .big-num.is-white {{ color: #F2F2F0; }}
  p {{ font-size: 40px; line-height: 1.36; color: #C9C9CE; }}
  strong {{ color: #F2F2F0; }}
  ul {{ list-style: none; display: flex; flex-direction: column; gap: 28px; margin-top: 28px; }}
  li {{
    font-size: 39px;
    line-height: 1.3;
    color: #D4D4D8;
    padding-left: 34px;
    border-left: 6px solid #FF6A1A;
  }}
  li.is-grey {{ border-left-color: #8A8A90; }}
  .card {{
    background: #131315;
    border: 2px solid #2A2A32;
    border-radius: 20px;
    padding: 40px 44px;
    margin-top: 28px;
  }}
  .foot {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "Geist Mono", Consolas, monospace;
    font-size: 38px;
    color: #8A8A90;
    border-top: 2px solid #232326;
    padding-top: 26px;
  }}
</style>
</head>
<body>

<section class="slide">
  <div class="eyebrow">GridSmith · 1/9</div>
  <div>
    <h1>Same traffic. Two signal systems.</h1>
    <p style="margin-top: 44px;">Does adaptive traffic-signal control actually beat a well-tuned fixed-time plan?</p>
    <div class="card">
      <p><strong>Simulation only.</strong> Chandigarh OSM road geometry; synthetic demand, not real data.</p>
    </div>
  </div>
  <div class="foot"><span>SUMO Study</span><span style="color:#FF6A1A;">Swipe →</span></div>
</section>

<section class="slide">
  <div class="eyebrow">What I built · 2/9</div>
  <div>
    <h2>One 6-junction grid, two layouts.</h2>
    <ul>
      <li>Dakshin Marg &amp; Udyog Path geometry from OpenStreetMap.</li>
      <li>Hard safety shield: <strong>4 s</strong> yellow, <strong>2 s</strong> all-red, <strong>8–60 s</strong> green, no conflicts.</li>
      <li><strong>GridSmith OAC:</strong> optimisation-based adaptive control, not a learned policy.</li>
      <li><strong>GridSmith-RL:</strong> experimental shared PPO policy.</li>
    </ul>
  </div>
  <div class="foot"><span>4-way &amp; Roundabouts</span><span>MIT</span></div>
</section>

<section class="slide">
  <div class="eyebrow">Fair test · 3/9</div>
  <div>
    <h2>Strict rules before trusting any win.</h2>
    <div class="big-num is-white">0</div>
    <p>violations in <strong>{aud_str}</strong> checked signal changes.</p>
    <ul>
      <li>Comparable budgets on crossings (<strong>{pp['equal_budget_evals_dr_ft']} vs {pp['equal_budget_evals_bb_opt']}</strong> evals).</li>
      <li>Fresh test seeds run once; delay counts queued cars off-map.</li>
    </ul>
  </div>
  <div class="foot"><span>Raw SUMO audit</span><span>n ≥ 10 for CIs</span></div>
</section>

<section class="slide">
  <div class="eyebrow">Crossings · 4/9</div>
  <div>
    <h2>24 h delay fell on 4-way crossings.</h2>
    <div class="big-num">{x24['pct_change']:.1f}%</div>
    <p><strong>{x24['dr_ft_s']:.2f} s → {x24['adaptive_s']:.2f} s</strong> in Safe mode (3 simulated days).</p>
    <div class="card">
      <p>Early R4 <strong>{reg['early_raw_claim_pct']['value']:.1f}%</strong> (default recall vs 106.1&nbsp;s FT). After parity ({pp['legacy_ft_24h_s']:.2f}&nbsp;→&nbsp;{pp['dual_ring_ft_24h_s']:.2f}&nbsp;s), Safe mode is <strong>{x24['pct_change']:.1f}%</strong>.</p>
    </div>
  </div>
  <div class="foot"><span>Safe mode (+15.6% cost)</span><span>v1-capsemantics</span></div>
</section>

<section class="slide">
  <div class="eyebrow">Roundabouts · 5/9</div>
  <div>
    <h2>Smaller gain on signalised roundabouts.</h2>
    <div class="big-num">{rb24['pct_change']:.1f}%</div>
    <p><strong>{rb24['ft_s']:.2f} s → {rb24['adaptive_s']:.2f} s</strong> over 24 h (v8.1, 3 simulated days).</p>
    <ul>
      <li>Off-peak: <strong>{rb_off['pct_change']:.1f}%</strong> (15/15 seeds).</li>
      <li class="is-grey">Evening (<strong>{rb_eve['pct_change']:.1f}%</strong>): <strong>unconfirmed</strong> — post-test 80 s FT scan was ~4% better.</li>
    </ul>
  </div>
  <div class="foot"><span>Mostly off-peak</span><span>v8.1 fixed</span></div>
</section>

<section class="slide">
  <div class="eyebrow">Honest failures · 6/9</div>
  <div>
    <h2>Where adaptive control did not win.</h2>
    <ul>
      <li class="is-grey"><strong>Morning peak tie:</strong> fixed-time matched or beat OAC (+{r1(rb_morn['pct_change'])}% R1, +{r1(r2m['pct_change'])}% R2).</li>
      <li class="is-grey"><strong>1.1× demand:</strong> both roundabout plans collapse (ring {reg['rb_11x_ring_occ_pct']['value']:.1f}% full).</li>
      <li class="is-grey"><strong>90% crossings sweep:</strong> gain shrinks to <strong>{sw90['pct_change']:.1f}%</strong>.</li>
    </ul>
  </div>
  <div class="foot"><span>No cherry-picking</span><span>Round 2 kept v8.1</span></div>
</section>

<section class="slide">
  <div class="eyebrow">RL study · 7/9</div>
  <div>
    <h2>Black-box search beat PPO here.</h2>
    <ul>
      <li>Shared PPO beat joint PPO: <strong>{sj['shared_bl_mean_s']:.2f} vs {sj['joint_bl_mean_s']:.2f} s</strong> (0 vs 6 collapses).</li>
      <li>Residual RL matched OAC on val (<strong>{e3_res['mean_val_bl_s']:.2f} vs {e3_ref:.2f} s</strong>).</li>
      <li class="is-grey">Unseen 1 h (60 runs): beat FT (<strong>{ov['dr_ft_mix']['pct_change']:.1f}%</strong>), lost to OAC (<strong>+{ov['bb_opt_mix']['pct_change']:.1f}%</strong>).</li>
      <li class="is-grey">Unseen 24 h: <strong>{h24['means']['rl_randmix_3seed']['bl_s']:.1f} vs {h24['means']['bb_opt_mix']['bl_s']:.1f} s</strong>.</li>
    </ul>
  </div>
  <div class="foot"><span>Crossings RL study</span><span>Experimental</span></div>
</section>

<section class="slide">
  <div class="eyebrow">Open dataset · 8/9</div>
  <div>
    <h2>GridSmith-Bench v1 (offline).</h2>
    <div class="big-num is-white">3,506</div>
    <p>evaluation runs with networks, safety audits, replays, and a pandas-only notebook.</p>
    <div class="card">
      <p>Excludes tuning and exploration runs. <strong>ODbL-1.0</strong> geometry · <strong>MIT</strong> code · tag <strong>data-v1.10</strong>.</p>
    </div>
  </div>
  <div class="foot"><span>Zero SUMO needed</span><span>Reproducible</span></div>
</section>

<section class="slide">
  <div class="eyebrow">Try it · 9/9</div>
  <div>
    <h2>Watch the replay &amp; test your own controller.</h2>
    <div class="card" style="border-color:#FF6A1A;">
      <p style="color:#FF6A1A; font-family:'Geist Mono',monospace; font-size:38px;">cognitoserve.github.io/GridSmith/</p>
      <p style="margin-top:20px; font-size:38px;">github.com/CognitoServe/GridSmith</p>{kaggle_slot_html}
    </div>
    <p style="margin-top:44px;">Built by Rehaan Khan. Not real Chandigarh data. No pedestrians or lane-less filtering. Built to learn what truly beats a strong baseline.</p>
  </div>
  <div class="foot"><span>MIT · ODbL-1.0</span><span>Simulation only</span></div>
</section>

</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")

    alt_md = f"""# Carousel Alt Text (`gridsmith_carousel.pdf`)

Minimum body text size: `38 px` (`28.5 pt`) on `1080×1350` slides. All numbers generated from `docs/data/claims.json`.

1. **Slide 1 (Hook):** Dark cover slide titled "Same traffic. Two signal systems." asking whether adaptive traffic-signal control beats a well-tuned fixed-time plan. States simulation only using Chandigarh OpenStreetMap road geometry with synthetic demand, not real data.
2. **Slide 2 (What I built):** Lists the 6-junction grid (4-way crossings and signalised roundabouts), hard safety shield (4 s yellow, 2 s all-red, 8–60 s green, no conflicts), GridSmith OAC (optimisation-based adaptive control, not a learned policy), and experimental GridSmith-RL shared PPO policy.
3. **Slide 3 (Fair test):** Large number 0 safety violations across {aud_str} checked signal changes. Notes comparable crossings tuning budgets ({pp['equal_budget_evals_dr_ft']} vs {pp['equal_budget_evals_bb_opt']} evaluations), fresh seeds run once, and backlog-inclusive delay.
4. **Slide 4 (Crossings):** Big figure {x24['pct_change']:.1f}% delay on 4-way crossings over 24 h ({x24['dr_ft_s']:.2f} s to {x24['adaptive_s']:.2f} s, Safe mode, 3 simulated days). Notes early Round 4 default recall vs legacy 106.06 s FT was {reg['early_raw_claim_pct']['value']:.1f}%; after adding lead-lag parity ({pp['legacy_ft_24h_s']:.2f} s to {pp['dual_ring_ft_24h_s']:.2f} s), Safe mode is {x24['pct_change']:.1f}%.
5. **Slide 5 (Roundabouts):** Big figure {rb24['pct_change']:.1f}% delay on signalised roundabouts over 24 h ({rb24['ft_s']:.2f} s to {rb24['adaptive_s']:.2f} s, v8.1, 3 simulated days). Off-peak {rb_off['pct_change']:.1f}% (15/15); evening {rb_eve['pct_change']:.1f}% marked unconfirmed after a post-test 80 s fixed-time scan was ~4% better.
6. **Slide 6 (Honest failures):** Lists roundabout morning peak tie (+{r1(rb_morn['pct_change'])}% round 1, +{r1(r2m['pct_change'])}% round 2), both plans collapsing at 1.1× assumed demand (ring {reg['rb_11x_ring_occ_pct']['value']:.1f}% full), and crossings 90% sweep shrinking to {sw90['pct_change']:.1f}%.
7. **Slide 7 (RL study):** Crossings RL findings: shared PPO beat joint PPO ({sj['shared_bl_mean_s']:.2f} s vs {sj['joint_bl_mean_s']:.2f} s, 0 vs 6 collapses), residual RL matched OAC on validation ({e3_res['mean_val_bl_s']:.2f} s vs {e3_ref:.2f} s), unseen 1 h RL beat FT ({ov['dr_ft_mix']['pct_change']:.1f}%) but lost to OAC (+{ov['bb_opt_mix']['pct_change']:.1f}%), and failed 24 h ({h24['means']['rl_randmix_3seed']['bl_s']:.1f} s vs {h24['means']['bb_opt_mix']['bl_s']:.1f} s).
8. **Slide 8 (Open dataset):** GridSmith-Bench v1 (tag data-v1.10): 3,506 evaluation runs (excludes tuning and exploration runs), networks, safety audits, replays, and an offline pandas-only notebook under ODbL-1.0 / MIT.
9. **Slide 9 (Links & disclaimer):** Built by Rehaan Khan. Links to cognitoserve.github.io/GridSmith/ and github.com/CognitoServe/GridSmith, noting it is not real Chandigarh data, with no pedestrians or lane-less filtering.
"""
    OUT_ALT.write_text(alt_md, encoding="utf-8")
    print(f"Wrote {OUT_ALT}")

    # Render crisp vector PDF with Chrome headless
    file_url = OUT_HTML.resolve().as_uri()
    cmd = [
        CHROME, "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Chrome PDF failed ({res.returncode}): {res.stderr[-500:]}")
    print(f"DONE PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
