"""v6.2: Generate original GridSmith branding assets strictly from branding.json + claims.json.

Produces:
  - docs/banner.svg                  (original 1200x260 dark-slate header banner, 6-junction grid motif)
  - docs/pipeline.svg                (original 1120x210 architecture diagram: Detectors -> OAC -> Safety -> Signals)
  - docs/data/per_scenario_gains.svg (two-panel bar chart directly from claims.json: Crossings vs Roundabouts)
  - docs/social_preview.png          (1200x630 OpenGraph card with GridSmith branding)
  - docs/preview.mp4 + preview.gif   (20 s real Morning Peak replay with GridSmith display names)
"""

from __future__ import annotations

import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.v6_make_media import _find_ffmpeg, _font, _load_rbz, _tls_code

DOCS = ROOT / "docs"
DATA = DOCS / "data"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_banner_svg(brand: dict, claims: dict) -> Path:
    h24 = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    rb24 = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="260" viewBox="0 0 1200 260" role="img" aria-label="{_esc(brand['project'])} banner">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#020617"/>
      <stop offset="55%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <linearGradient id="accent" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#22c55e"/>
      <stop offset="50%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#f59e0b"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="260" rx="16" fill="url(#bg)"/>
  <rect x="0" y="0" width="1200" height="5" fill="url(#accent)"/>
  <!-- Original schematic 6-junction grid motif on right -->
  <g transform="translate(825, 36)" opacity="0.92">
    <line x1="25" y1="62" x2="310" y2="62" stroke="#475569" stroke-width="6" stroke-linecap="round"/>
    <line x1="25" y1="138" x2="310" y2="138" stroke="#475569" stroke-width="6" stroke-linecap="round"/>
    <line x1="78" y1="16" x2="78" y2="184" stroke="#334155" stroke-width="4" stroke-linecap="round"/>
    <line x1="168" y1="16" x2="168" y2="184" stroke="#334155" stroke-width="4" stroke-linecap="round"/>
    <line x1="258" y1="16" x2="258" y2="184" stroke="#334155" stroke-width="4" stroke-linecap="round"/>
    <!-- Nodes D1..D3, U1..U3 -->
    <circle cx="78" cy="138" r="14" fill="#0f172a" stroke="#22c55e" stroke-width="3.5"/><circle cx="78" cy="138" r="5" fill="#22c55e"/>
    <circle cx="168" cy="138" r="14" fill="#0f172a" stroke="#f59e0b" stroke-width="3.5"/><circle cx="168" cy="138" r="5" fill="#f59e0b"/>
    <circle cx="258" cy="138" r="14" fill="#0f172a" stroke="#ef4444" stroke-width="3.5"/><circle cx="258" cy="138" r="5" fill="#ef4444"/>
    <circle cx="78" cy="62" r="14" fill="#0f172a" stroke="#38bdf8" stroke-width="3.5"/><circle cx="78" cy="62" r="5" fill="#38bdf8"/>
    <circle cx="168" cy="62" r="14" fill="#0f172a" stroke="#22c55e" stroke-width="3.5"/><circle cx="168" cy="62" r="5" fill="#22c55e"/>
    <circle cx="258" cy="62" r="14" fill="#0f172a" stroke="#22c55e" stroke-width="3.5"/><circle cx="258" cy="62" r="5" fill="#22c55e"/>
    <text x="78" y="167" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11" font-weight="700">D1</text>
    <text x="168" y="167" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11" font-weight="700">D2</text>
    <text x="258" y="167" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11" font-weight="700">D3</text>
    <text x="78" y="40" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11" font-weight="700">U1</text>
    <text x="168" y="40" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11" font-weight="700">U2</text>
    <text x="258" y="40" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11" font-weight="700">U3</text>
  </g>
  <!-- Title & Honest Subtitle -->
  <text x="48" y="88" fill="#f8fafc" font-family="Segoe UI,system-ui,sans-serif" font-size="56" font-weight="800" letter-spacing="-1">{_esc(brand['project'])}</text>
  <text x="50" y="126" fill="#7dd3fc" font-family="Segoe UI,system-ui,sans-serif" font-size="20" font-weight="600">{_esc(brand['controller'])} · {_esc(brand['safe_mode'])}</text>
  <rect x="50" y="148" width="290" height="36" rx="8" fill="#14532d" stroke="#4ade80" stroke-width="1.5"/>
  <text x="195" y="172" text-anchor="middle" fill="#86efac" font-family="Segoe UI,system-ui,sans-serif" font-size="15" font-weight="700">Crossings 24 h: {h24['pct_change']:+.1f}% ({h24['wins']} wins)</text>
  <rect x="356" y="148" width="338" height="36" rx="8" fill="#78350f" stroke="#fbbf24" stroke-width="1.5"/>
  <text x="525" y="172" text-anchor="middle" fill="#fde68a" font-family="Segoe UI,system-ui,sans-serif" font-size="15" font-weight="700">Roundabouts 24 h: {rb24['pct_change']:+.1f}% (FT wins)</text>
  <rect x="48" y="206" width="1104" height="34" rx="6" fill="#0b1220" stroke="#334155" stroke-width="1"/>
  <text x="64" y="228" fill="#fde68a" font-family="Segoe UI,system-ui,sans-serif" font-size="13.5" font-weight="600">SIMULATION ONLY: {_esc(brand['claim_label'])}</text>
</svg>
"""
    out = DOCS / "banner.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def make_pipeline_svg(brand: dict) -> Path:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="215" viewBox="0 0 1120 215" role="img" aria-label="{_esc(brand['project'])} control pipeline">
  <rect width="1120" height="215" rx="14" fill="#0f172a" stroke="#334155" stroke-width="1.5"/>
  <text x="28" y="34" fill="#7dd3fc" font-family="Segoe UI,system-ui,sans-serif" font-size="15" font-weight="700">{_esc(brand['project'])} Control Pipeline (Every 1 s Simulation Tick)</text>

  <!-- Box 1: Detectors -->
  <rect x="28" y="56" width="225" height="106" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
  <text x="140" y="88" text-anchor="middle" fill="#38bdf8" font-family="Segoe UI,system-ui,sans-serif" font-size="16" font-weight="800">1. Detectors</text>
  <text x="140" y="114" text-anchor="middle" fill="#e2e8f0" font-family="Segoe UI,system-ui,sans-serif" font-size="12.5">Stop-bar presence</text>
  <text x="140" y="133" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI,system-ui,sans-serif" font-size="12">Upstream/downstream counts</text>
  <text x="140" y="150" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="11">(100 m accounting zone)</text>

  <line x1="255" y1="109" x2="294" y2="109" stroke="#7dd3fc" stroke-width="3"/>
  <polygon points="294,102 308,109 294,116" fill="#7dd3fc"/>

  <!-- Box 2: Controller -->
  <rect x="310" y="56" width="245" height="106" rx="10" fill="#14532d" stroke="#4ade80" stroke-width="2"/>
  <text x="432" y="86" text-anchor="middle" fill="#86efac" font-family="Segoe UI,system-ui,sans-serif" font-size="15.5" font-weight="800">2. {_esc(brand['controller_short'])}</text>
  <text x="432" y="112" text-anchor="middle" fill="#f0fdf4" font-family="Segoe UI,system-ui,sans-serif" font-size="12.5">Dual-ring gap-out &amp; extension</text>
  <text x="432" y="131" text-anchor="middle" fill="#dcfce7" font-family="Segoe UI,system-ui,sans-serif" font-size="12">Tuned offsets &amp; green caps</text>
  <text x="432" y="149" text-anchor="middle" fill="#bbf7d0" font-family="Segoe UI,system-ui,sans-serif" font-size="11">(non-AI; fallback to fixed-time)</text>

  <line x1="557" y1="109" x2="596" y2="109" stroke="#4ade80" stroke-width="3"/>
  <polygon points="596,102 610,109 596,116" fill="#4ade80"/>

  <!-- Box 3: Hard Safety Layer -->
  <rect x="612" y="56" width="250" height="106" rx="10" fill="#451a03" stroke="#f59e0b" stroke-width="2.2"/>
  <text x="737" y="86" text-anchor="middle" fill="#fde68a" font-family="Segoe UI,system-ui,sans-serif" font-size="15.5" font-weight="800">3. Hard Safety Layer</text>
  <text x="737" y="111" text-anchor="middle" fill="#fef3c7" font-family="Segoe UI,system-ui,sans-serif" font-size="12">4 s yellow · 2 s all-red · 8–60 s green</text>
  <text x="737" y="130" text-anchor="middle" fill="#fef3c7" font-family="Segoe UI,system-ui,sans-serif" font-size="12">80% spillback / ring-full gate</text>
  <text x="737" y="149" text-anchor="middle" fill="#fcd34d" font-family="Segoe UI,system-ui,sans-serif" font-size="11">Option A recall + {_esc(brand['safe_mode'])} (180 s)</text>

  <line x1="864" y1="109" x2="903" y2="109" stroke="#fbbf24" stroke-width="3"/>
  <polygon points="903,102 917,109 903,116" fill="#fbbf24"/>

  <!-- Box 4: Signals -->
  <rect x="919" y="56" width="173" height="106" rx="10" fill="#1e293b" stroke="#94a3b8" stroke-width="2"/>
  <text x="1005" y="88" text-anchor="middle" fill="#f8fafc" font-family="Segoe UI,system-ui,sans-serif" font-size="16" font-weight="800">4. Signals</text>
  <circle cx="977" cy="122" r="9" fill="#ef4444"/>
  <circle cx="1005" cy="122" r="9" fill="#fbbf24"/>
  <circle cx="1033" cy="122" r="9" fill="#22c55e"/>
  <text x="1005" y="150" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI,system-ui,sans-serif" font-size="11">6 junctions · 0 violations</text>

  <text x="28" y="191" fill="#94a3b8" font-family="Segoe UI,system-ui,sans-serif" font-size="12">Safety rules are enforced in code at every tick — never learned and never bypassed by any controller.</text>
</svg>
"""
    out = DOCS / "pipeline.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def make_per_scenario_gains_svg(brand: dict, claims: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=140)
    # Left: Crossings vs dr_ft (positive = delay reduction %, negative = worse)
    x_rows = claims["crossings_table"]
    x_labels = [
        r["label"].replace(" headline", "").replace(" (m6_180, n=15)", "").replace(" (m6_180, n=10)", "")
        .replace(" (optA_only default, n=3)", " (default)").replace(" (optA_m6_180 max-safety, n=3)", " (Safe mode)")
        for r in x_rows
    ]
    x_vals = [-r["pct_change"] for r in x_rows]
    x_cols = ["#16a34a" if r["verdict"] == "way better" else "#94a3b8" for r in x_rows]
    y1 = np.arange(len(x_labels))
    bars1 = ax1.barh(y1, x_vals, color=x_cols)
    ax1.axvline(10.0, color="#ef4444", ls="--", lw=1.2, label="10% 'way better' line")
    ax1.set_yticks(y1); ax1.set_yticklabels(x_labels, fontsize=8.5); ax1.invert_yaxis()
    for b, v in zip(bars1, x_vals):
        ax1.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:+.1f}%", va="center", fontsize=8, fontweight="bold")
    ax1.set_xlim(0, max(42, max(x_vals) + 8))
    ax1.set_xlabel("Delay Reduction vs Current-style fixed-time (%)")
    ax1.set_title(f"{brand['project']} — 4-Phase Crossings (vs dr_ft)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3); ax1.legend(fontsize=8, loc="lower right")

    # Right: Roundabouts vs ft_best_val (negative = FT wins!)
    rb_rows = claims["roundabouts_table"]
    rb_labels = [r["label"].replace(" (n=3)", "").replace(" (n=15)", "").replace(" (n=10)", "") for r in rb_rows]
    rb_vals = [-r["pct_change"] for r in rb_rows]
    rb_cols = ["#dc2626" if r["verdict"] == "FT wins" else "#94a3b8" for r in rb_rows]
    y2 = np.arange(len(rb_labels))
    bars2 = ax2.barh(y2, rb_vals, color=rb_cols)
    ax2.axvline(0.0, color="#0f172a", lw=1.2)
    ax2.set_yticks(y2); ax2.set_yticklabels(rb_labels, fontsize=8.5); ax2.invert_yaxis()
    for b, v in zip(bars2, rb_vals):
        ax2.text(v - 0.8, b.get_y() + b.get_height() / 2, f"{v:+.1f}%", va="center", ha="right", fontsize=8, fontweight="bold", color="#7f1d1d")
    ax2.set_xlim(min(-42, min(rb_vals) - 9), 6)
    ax2.set_xlabel("Delay Reduction vs ft_best_val (% — negative = FT wins)")
    ax2.set_title("Roundabouts: Where It Does Not Help (vs ft_best_val)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out = DATA / "per_scenario_gains.svg"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_social_preview(brand: dict, claims: dict) -> Path:
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    hero_p = ROOT / "notes" / "v61_minimap_crossings.png"
    if hero_p.exists():
        hero = Image.open(hero_p).convert("RGB")
        hw = 1140
        hh = int(hero.height * (hw / hero.width))
        hero = hero.resize((hw, hh), Image.Resampling.LANCZOS)
        crop_top = max(0, (hh - 335) // 2)
        hero = hero.crop((0, crop_top, hw, crop_top + 335))
        img.paste(hero, (30, 210))
        draw.rectangle([29, 209, 1170, 546], outline=(71, 85, 105), width=2)

    draw.rectangle([0, 0, W, 190], fill=(15, 23, 42))
    draw.text((34, 22), f"{brand['project']} — {brand['controller_short']} 3D Benchmark", font=_font(36, True), fill=(248, 250, 252))
    h24_m6 = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    rb_24 = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    f_big, f_sm = _font(25, True), _font(16, False)

    draw.rounded_rectangle([34, 86, 610, 174], radius=12, fill=(20, 83, 45), outline=(74, 222, 128), width=2)
    draw.text((52, 98), f"4-Phase Crossings (24 h): {h24_m6['pct_change']:+.1f}% Delay", font=f_big, fill=(134, 239, 172))
    draw.text((52, 136), f"{brand['fixed_time_baseline']} {h24_m6['dr_ft_s']:.1f} s vs {brand['controller_short']} {h24_m6['adaptive_s']:.1f} s", font=f_sm, fill=(240, 253, 244))

    draw.rounded_rectangle([630, 86, 1166, 174], radius=12, fill=(120, 53, 15), outline=(251, 191, 36), width=2)
    draw.text((648, 98), "Roundabouts: Where It Doesn't Help", font=_font(23, True), fill=(254, 243, 199))
    draw.text((648, 136), f"24 h: FT {rb_24['ft_s']:.1f} s vs {brand['controller_short']} {rb_24['adaptive_s']:.1f} s ({rb_24['verdict']})", font=f_sm, fill=(253, 230, 138))

    draw.rectangle([0, 560, W, H], fill=(2, 6, 23))
    draw.text((34, 574), f"SIMULATION ONLY: {brand['claim_label']}", font=_font(15, True), fill=(253, 230, 138))
    draw.text((34, 599), f"{brand['project']} · Real OSM geometry © OpenStreetMap contributors (ODbL) · Zero-CDN Three.js (MIT)", font=_font(14, False), fill=(148, 163, 184))
    out = DOCS / "social_preview.png"
    img.save(out, optimize=True)
    return out


def make_preview_video(brand: dict) -> tuple[Path, Path]:
    geom = json.loads((DATA / "x_geom.json").read_text(encoding="utf-8"))
    x_meta = json.loads((DATA / "x_meta.json").read_text(encoding="utf-8"))
    hz, nf, raw_l, fl = _load_rbz(DATA / "x_morning_left.rbz")
    _, _, raw_r, fr = _load_rbz(DATA / "x_morning_right.rbz")

    W, H = 960, 480
    half = W // 2
    xs = [r["x"] for r in geom["roundabouts"].values()]
    ys = [r["y"] for r in geom["roundabouts"].values()]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    span = max(max(xs) - min(xs), max(ys) - min(ys)) + 480.0
    scale = (min(half - 24, H - 96)) / span

    def to_px(wx: float, wy: float, ox: int) -> tuple[int, int]:
        return (int(round(ox + half * 0.5 + (wx - cx) * scale)), int(round(H * 0.5 + 10 - (wy - cy) * scale)))

    base = Image.new("RGB", (W, H), (122, 154, 96))
    bd = ImageDraw.Draw(base)
    for ox in (0, half):
        bd.rectangle([ox, 0, ox + half, 42], fill=(15, 23, 42))
        bd.rectangle([ox, H - 30, ox + half, H], fill=(2, 6, 23))
        for ln in geom["lanes"]:
            pts = [to_px(px, py, ox) for px, py in ln["pts"]]
            if len(pts) >= 2:
                bd.line(pts, fill=(51, 65, 85), width=max(2, int(round(ln["w"] * scale * 1.4))))
        for info in geom["roundabouts"].values():
            jx, jy = to_px(info["x"], info["y"], ox)
            bd.ellipse([jx - 5, jy - 5, jx + 5, jy + 5], fill=(30, 41, 59))
    bd.line([(half, 0), (half, H)], fill=(148, 163, 184), width=2)

    f_title, f_stat, f_foot = _font(14, True), _font(13, True), _font(11, False)
    vcolors = [(59, 130, 246), (16, 185, 129), (250, 204, 21), (239, 68, 68), (226, 232, 240)]
    start_f = max(0, min(nf - 801, x_meta["scenarios"]["morning"]["key_moments"]["jam_peak"] - 400))
    frame_dir = ROOT / "results" / "v6_round5" / "preview_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("*.png"):
        old.unlink()

    for k in range(200):
        fi = min(nf - 1, start_f + k * 4)
        im = base.copy()
        d = ImageDraw.Draw(im)
        for ox, raw, frames, title, tcol in (
            (0, raw_l, fl, f"LEFT: {brand['fixed_time_baseline']}", (251, 146, 60)),
            (half, raw_r, fr, f"RIGHT: {brand['controller_short']} ({brand['safe_mode']})", (74, 222, 128)),
        ):
            f = frames[fi]
            off = f["off"]
            for _ in range(f["n_veh"]):
                _, xdm, ydm, _, flags, _ = struct.unpack_from("<HhhHBB", raw, off)
                off += 10
                px, py = to_px(xdm / 10.0, ydm / 10.0, ox)
                tc = flags & 7
                col = (220, 38, 38) if (flags & 128) else ((249, 115, 22) if (flags & 64) else vcolors[min(4, tc)])
                r = 3 if tc in (3, 4) else 2
                d.rectangle([px - r, py - r, px + r, py + r], fill=col)
            for sp in geom["signal_poles"]:
                code = _tls_code(f, sp["idx"])
                sx, sy = to_px(sp["x"], sp["y"], ox)
                scol = (255, 34, 34) if code == 0 else ((255, 224, 27) if code == 1 else (34, 255, 102))
                d.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=scol)
            d.text((ox + 10, 4), title, font=f_title, fill=tcol)
            d.text((ox + 10, 23), f"AvgWait {f['aw']:4.1f}s  |  Waiting {f['cw']:3d}  |  Thru {f['thru']:3d}  |  Stuck {f['stuck']}", font=f_stat, fill=(241, 245, 249))
        sim_s = fi / hz
        d.text((10, H - 22), f"{brand['project']} · Morning Peak · Seed {x_meta['scenarios']['morning']['seed']} · 4× · t={int(sim_s//60):02d}:{int(sim_s%60):02d} · Simulation only · © OSM (ODbL)", font=f_foot, fill=(253, 230, 138))
        im.save(frame_dir / f"f_{k:03d}.png")

    ffmpeg_bin = _find_ffmpeg()
    mp4_out, gif_out = DOCS / "preview.mp4", DOCS / "preview.gif"
    subprocess.run([ffmpeg_bin, "-y", "-framerate", "10", "-i", str(frame_dir / "f_%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(mp4_out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([ffmpeg_bin, "-y", "-framerate", "10", "-i", str(frame_dir / "f_%03d.png"),
                    "-vf", "fps=8,scale=768:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer", str(gif_out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for old in frame_dir.glob("*.png"):
        old.unlink()
    frame_dir.rmdir()
    return mp4_out, gif_out


def main() -> None:
    brand = json.loads((DATA / "branding.json").read_text(encoding="utf-8"))
    claims = json.loads((DATA / "claims.json").read_text(encoding="utf-8"))
    for fn in (lambda: make_banner_svg(brand, claims), lambda: make_pipeline_svg(brand),
               lambda: make_per_scenario_gains_svg(brand, claims), lambda: make_social_preview(brand, claims)):
        p = fn()
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    mp4, gif = make_preview_video(brand)
    print(f"Wrote {mp4.relative_to(ROOT)} ({mp4.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Wrote {gif.relative_to(ROOT)} ({gif.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
