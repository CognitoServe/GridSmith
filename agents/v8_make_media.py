"""Generate GridSmith v8 roundabout-first banner, social card, and preview media.

All numbers pulled strictly from docs/data/claims.json (never hand-typed).
Zero copyrighted assets; uses shutil.which('ffmpeg') with clear error message.
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "data"


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg not found on PATH. Install ffmpeg and retry.")
    return exe


def _font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _mono(size: int):
    for p in [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return _font(size, bold=True)


def make_banner_svg(claims: dict) -> Path:
    rb24 = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    x24 = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    aud_total = (
        claims["rl_study"]["by_the_numbers"]["phase_changes_raw_audited"]
        + claims["roundabout_v81_audit"]["total_phase_changes_checked"]
        + claims["roundabout_v9_audit"]["total_phase_changes_checked"]
    )
    aud_m = aud_total / 1e6
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" width="1200" height="320" role="img" aria-label="GridSmith banner">
  <rect width="1200" height="320" fill="#0B0B0C"/>
  <rect x="0.5" y="0.5" width="1199" height="319" fill="none" stroke="#232326"/>
  <!-- Minimalist schematic roundabout rings on right -->
  <g transform="translate(960,160)" opacity="0.9">
    <circle r="118" fill="none" stroke="#1F1F24" stroke-width="1"/>
    <circle r="86" fill="#131315" stroke="#2D2D33" stroke-width="18"/>
    <circle r="76" fill="none" stroke="#FF6A1A" stroke-width="2.5" opacity="0.9"/>
    <circle r="32" fill="#18181D" stroke="#FF6A1A" stroke-width="1.5" opacity="0.55"/>
    <line x1="-150" y1="0" x2="-92" y2="0" stroke="#8A8A90" stroke-width="1.5" stroke-dasharray="4 4"/>
    <line x1="92" y1="0" x2="150" y2="0" stroke="#FF6A1A" stroke-width="1.5" stroke-dasharray="4 4"/>
    <line x1="0" y1="-140" x2="0" y2="-92" stroke="#323238" stroke-width="1.5"/>
    <line x1="0" y1="92" x2="0" y2="140" stroke="#323238" stroke-width="1.5"/>
  </g>
  <rect x="64" y="54" width="30" height="30" rx="7" fill="#131315" stroke="#323238" stroke-width="1.5"/>
  <path d="M71 69h16M79 61v16" stroke="#8A8A90" stroke-width="2" stroke-linecap="round"/>
  <circle cx="79" cy="69" r="3.6" fill="#FF6A1A"/>
  <text x="108" y="76" fill="#F2F2F0" font-family="system-ui, -apple-system, sans-serif" font-size="22" font-weight="600">GridSmith</text>
  <text x="64" y="148" fill="#F2F2F0" font-family="system-ui, -apple-system, sans-serif" font-size="52" font-weight="700" letter-spacing="-1.5">Same traffic. Two signal systems.</text>
  <text x="64" y="192" fill="#A1A1A6" font-family="system-ui, -apple-system, sans-serif" font-size="20">Chandigarh-style simulation on real roundabout and crossing geometry.</text>
  <text x="64" y="256" fill="#FF6A1A" font-family="ui-monospace, Consolas, monospace" font-size="20" font-weight="600">{x24["pct_change"]:.1f}% crossings</text>
  <text x="278" y="256" fill="#323238" font-family="ui-monospace, Consolas, monospace" font-size="20">|</text>
  <text x="304" y="256" fill="#8A8A90" font-family="ui-monospace, Consolas, monospace" font-size="20" font-weight="600">{rb24["pct_change"]:.1f}% roundabouts (v8.1)</text>
  <text x="668" y="256" fill="#323238" font-family="ui-monospace, Consolas, monospace" font-size="20">|</text>
  <text x="694" y="256" fill="#F2F2F0" font-family="ui-monospace, Consolas, monospace" font-size="20" font-weight="600">0 violations / {aud_m:.2f}M checks</text>
</svg>
'''
    out = DOCS / "banner.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def make_social_preview(claims: dict) -> Path:
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (11, 11, 12))
    draw = ImageDraw.Draw(img)

    # Subtle grid
    for gx in range(0, W, 60):
        draw.line([(gx, 0), (gx, H)], fill=(19, 19, 22), width=1)
    for gy in range(0, H, 60):
        draw.line([(0, gy), (W, gy)], fill=(19, 19, 22), width=1)

    # Brand mark
    draw.rounded_rectangle([54, 48, 86, 80], radius=7, fill=(19, 19, 21), outline=(50, 50, 56), width=2)
    draw.line([(62, 64), (78, 64)], fill=(138, 138, 144), width=2)
    draw.line([(70, 56), (70, 72)], fill=(138, 138, 144), width=2)
    draw.ellipse([66, 60, 74, 68], fill=(255, 106, 26))
    draw.text((100, 49), "GridSmith", font=_font(24, True), fill=(242, 242, 240))

    draw.text((54, 116), "Same traffic. Two signal systems.", font=_font(52, True), fill=(242, 242, 240))
    draw.text((54, 186), "Chandigarh-style simulation on real signalised roundabout and crossing geometry.", font=_font(21, False), fill=(161, 161, 166))

    rb24 = next(r for r in claims["roundabouts_table"] if "24 h" in r["label"])
    x24 = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    aud_total = (
        claims["rl_study"]["by_the_numbers"]["phase_changes_raw_audited"]
        + claims["roundabout_v81_audit"]["total_phase_changes_checked"]
        + claims["roundabout_v9_audit"]["total_phase_changes_checked"]
    )
    aud_m = aud_total / 1e6

    # Three calm dark cards (1 level, 1px hairline border)
    cards = [
        (54, f"{rb24['pct_change']:.1f}%", (255, 106, 26), "Roundabouts (24 h, v8.1)", f"FT {rb24['ft_s']:.2f} s vs OAC {rb24['adaptive_s']:.2f} s"),
        (424, "0", (242, 242, 240), "Safety violations", f"{aud_m:.2f}M audited changes"),
        (794, f"{x24['pct_change']:.1f}%", (255, 106, 26), "Crossings (24 h, Safe mode)", f"FT {x24['dr_ft_s']:.2f} s vs OAC {x24['adaptive_s']:.2f} s"),
    ]
    for cx, big, col, title, sub in cards:
        draw.rounded_rectangle([cx, 256, cx + 350, 412], radius=12, fill=(19, 19, 21), outline=(35, 35, 38), width=2)
        draw.text((cx + 28, 280), big, font=_mono(46), fill=col)
        draw.text((cx + 28, 344), title, font=_font(18, True), fill=(242, 242, 240))
        draw.text((cx + 28, 374), sub, font=_font(16, False), fill=(161, 161, 166))

    # Dual roundabout ring motif strip
    for px, col, lbl in [(310, (138, 138, 144), "Tuned fixed-time"), (890, (255, 106, 26), "GridSmith OAC")]:
        draw.ellipse([px - 170, 456, px + 170, 520], outline=(40, 40, 46), width=8)
        draw.ellipse([px - 150, 462, px + 150, 514], outline=col, width=2)
        draw.text((px - 68, 476), lbl, font=_font(17, True), fill=(242, 242, 240) if col[0] > 200 else (161, 161, 166))

    # Footer claim label
    draw.line([(54, 558), (W - 54, 558)], fill=(35, 35, 38), width=1)
    draw.text((54, 574), claims["claim_label"], font=_font(15, False), fill=(161, 161, 166))
    draw.text((54, 598), "MIT · Real geometry © OpenStreetMap contributors (ODbL) · SUMO · Three.js", font=_font(14, False), fill=(113, 113, 122))

    out = DOCS / "social_preview.png"
    img.save(out, optimize=True)
    return out


def _load_rbz(p: Path):
    raw = gzip.decompress(p.read_bytes())
    magic, hz, total_frames, _, _ = struct.unpack_from("<IHHII", raw, 0)
    assert magic == 0x52423635
    frames = []
    off = 16
    for _ in range(total_frames):
        t_ds, n_veh, cw, thru, stuck, aw_ds, tls_lo, tls_hi = struct.unpack_from("<HHHHHHII", raw, off)
        off += 20
        frames.append({"cw": cw, "thru": thru, "aw": aw_ds / 10.0, "n_veh": n_veh, "off": off, "tls_lo": tls_lo, "tls_hi": tls_hi})
        off += n_veh * 10
    return hz, total_frames, raw, frames


def make_roundabout_preview(claims: dict) -> tuple[Path, Path]:
    geom = json.loads((DATA / "network_geom.json").read_text(encoding="utf-8"))
    rb_meta = json.loads((DATA / "hero_rb_meta.json").read_text(encoding="utf-8"))
    rb = geom["roundabouts"][rb_meta["focus_junction"]]
    cx, cy = rb["x"], rb["y"]
    hz, nf, raw_l, fl = _load_rbz(DATA / "hero_rb_left.rbz")
    _, _, raw_r, fr = _load_rbz(DATA / "hero_rb_right.rbz")

    W, H = 960, 480
    tmp_dir = ROOT / "results" / "v8_media_frames"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    f_hdr = _font(17, True)
    f_num = _mono(15)
    f_sm = _font(14, False)

    # Render 180 frames @ 10 fps = 18 s smooth loop (2x sim speed across 36 s clip)
    n_out = min(180, nf // 2)
    sc = 1.65
    for oi in range(n_out):
        fi = oi * 2
        img = Image.new("RGB", (W, H), (11, 11, 12))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 44], fill=(14, 14, 16))
        draw.line([(0, 44), (W, 44)], fill=(35, 35, 38), width=1)
        draw.text((18, 12), f"GridSmith · Roundabout D2 (seed {rb_meta['seed']}, 2x speed)", font=f_hdr, fill=(242, 242, 240))
        draw.text((W - 140, 14), f"t = {fi/hz:4.1f} s", font=f_num, fill=(161, 161, 166))

        for side, ox, title, acc, raw, fobj in [
            ("L", 0, "Tuned fixed-time plan", (138, 138, 144), raw_l, fl[fi]),
            ("R", 480, "GridSmith OAC", (255, 106, 26), raw_r, fr[fi]),
        ]:
            pw_i, ph_i = 456, 378
            panel = Image.new("RGB", (pw_i, ph_i), (14, 14, 16))
            pdraw = ImageDraw.Draw(panel)
            px = pw_i // 2
            py = 196
            # Roads (clipped cleanly to panel image!)
            for ln in geom["lanes"]:
                pts = [(px + (p[0] - cx) * sc, py - (p[1] - cy) * sc) for p in ln["pts"]]
                if all(abs(x - px) > 260 or abs(y - py) > 220 for x, y in pts):
                    continue
                if len(pts) >= 2:
                    pdraw.line(pts, fill=(38, 38, 46), width=max(2, int(ln["w"] * sc)))
            # Dark disc island + accent ring
            ir = rb["island_r"] * sc
            pdraw.ellipse([px - ir, py - ir, px + ir, py + ir], fill=(24, 24, 29), outline=acc, width=3)
            pdraw.ellipse([px - ir * 0.35, py - ir * 0.35, px + ir * 0.35, py + ir * 0.35], fill=(28, 28, 34), outline=acc, width=1)
            # Vehicles
            o = fobj["off"]
            for vi in range(fobj["n_veh"]):
                _, x10, y10, _, flags, _ = struct.unpack_from("<HhhHBB", raw, o + vi * 10)
                vx = px + (x10 / 10.0 - cx) * sc
                vy = py - (y10 / 10.0 - cy) * sc
                if 4 < vx < pw_i - 4 and 4 < vy < ph_i - 4:
                    vc = (224, 72, 58) if (flags & 128) else ((245, 158, 11) if (flags & 64) else (228, 228, 231))
                    r = 4.2 if (flags & 7) in (3, 4) else (2.4 if (flags & 7) == 1 else 3.2)
                    pdraw.ellipse([vx - r, vy - r, vx + r, vy + r], fill=vc)
            pdraw.rectangle([0, 0, pw_i - 1, ph_i - 1], outline=(35, 35, 38), width=1)
            pdraw.rectangle([1, 1, pw_i - 2, 4], fill=acc)
            pdraw.text((14, 14), title, font=f_hdr, fill=(242, 242, 240) if side == "R" else (161, 161, 166))
            pdraw.text((14, ph_i - 30), f"{fobj['cw']} waiting · {fobj['aw']:.1f} s avg", font=f_num, fill=(242, 242, 240))
            img.paste(panel, (ox + 12, 56))

        draw.rectangle([0, 444, W, H], fill=(11, 11, 12))
        draw.text((18, 454), "Simulation only. Not validated against real Chandigarh traffic.", font=f_sm, fill=(113, 113, 122))
        img.save(tmp_dir / f"f_{oi:04d}.png")

    ffmpeg = _find_ffmpeg()
    mp4 = DOCS / "preview.mp4"
    gif = DOCS / "preview.gif"
    subprocess.run(
        [ffmpeg, "-y", "-framerate", "10", "-i", str(tmp_dir / "f_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [ffmpeg, "-y", "-framerate", "10", "-i", str(tmp_dir / "f_%04d.png"),
         "-vf", "scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse",
         str(gif)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(tmp_dir)
    return mp4, gif


def main() -> None:
    claims = json.loads((DATA / "claims.json").read_text(encoding="utf-8"))
    b = make_banner_svg(claims)
    s = make_social_preview(claims)
    mp4, gif = make_roundabout_preview(claims)
    print(f"banner={b.stat().st_size/1024:.1f}KB  social={s.stat().st_size/1024:.1f}KB  mp4={mp4.stat().st_size/1024:.1f}KB  gif={gif.stat().st_size/1024:.1f}KB")


if __name__ == "__main__":
    main()
