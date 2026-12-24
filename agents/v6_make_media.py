"""Generate docs/social_preview.png (1200x630), docs/preview.mp4 (20s), and docs/preview.gif from real data.

Pulls all headline numbers directly from docs/data/claims.json (never hand-typed!).
Renders exact 10 Hz replay trajectories & true signal heads from docs/data/x_morning_{left,right}.rbz.
"""

from __future__ import annotations

import gzip
import json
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
        raise FileNotFoundError(
            "ffmpeg not found on PATH. Install ffmpeg (e.g., `winget install Gyan.FFmpeg` on Windows "
            "or `brew install ffmpeg` / `apt install ffmpeg`) and reopen your terminal."
        )
    return exe


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_social_preview(claims: dict) -> Path:
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Background hero screenshot blended subtly on lower half
    hero_p = ROOT / "notes" / "v6_public_hero_morning.png"
    if hero_p.exists():
        hero = Image.open(hero_p).convert("RGB")
        hw = 1140
        hh = int(hero.height * (hw / hero.width))
        hero = hero.resize((hw, hh), Image.Resampling.LANCZOS)
        # Crop middle band showing both panes clearly
        crop_top = max(0, (hh - 335) // 2)
        hero = hero.crop((0, crop_top, hw, crop_top + 335))
        img.paste(hero, (30, 210))
        draw.rectangle([29, 209, 1170, 546], outline=(71, 85, 105), width=2)

    # Header bar
    draw.rectangle([0, 0, W, 190], fill=(15, 23, 42))
    draw.text((34, 24), "Chandigarh-Style Signal Control — 3D Side-by-Side", font=_font(38, True), fill=(248, 250, 252))

    # Headline numbers pulled strictly from claims.json
    h24_m6 = next(r for r in claims["crossings_table"] if "optA_m6_180 max-safety" in r["label"])
    rb_24 = next(r for r in claims["roundabouts_table"] if "ft_best_val" in r["label"])
    f_big = _font(26, True)
    f_sm = _font(17, False)

    # Pill 1: Crossings win
    draw.rounded_rectangle([34, 86, 610, 174], radius=12, fill=(20, 83, 45), outline=(74, 222, 128), width=2)
    draw.text((52, 98), f"4-Phase Crossings (24 h): {h24_m6['pct_change']:+.1f}% Delay", font=f_big, fill=(134, 239, 172))
    draw.text((52, 136), f"Dual-Ring FT {h24_m6['dr_ft_s']:.1f} s vs Adaptive (m6_180) {h24_m6['adaptive_s']:.1f} s · {h24_m6['wins']} wins", font=f_sm, fill=(240, 253, 244))

    # Pill 2: Roundabouts honest result
    draw.rounded_rectangle([630, 86, 1166, 174], radius=12, fill=(120, 53, 15), outline=(251, 191, 36), width=2)
    draw.text((648, 98), "Roundabouts: Where Adaptive Doesn't Help", font=_font(23, True), fill=(254, 243, 199))
    draw.text((648, 136), f"24 h: FT {rb_24['ft_s']:.1f} s vs Adaptive {rb_24['adaptive_s']:.1f} s ({rb_24['verdict']})", font=f_sm, fill=(253, 230, 138))

    # Footer claim label
    draw.rectangle([0, 560, W, H], fill=(2, 6, 23))
    draw.text((34, 574), f"CLAIM LABEL: {claims['claim_label']}", font=_font(15, True), fill=(253, 230, 138))
    draw.text((34, 599), "Simulation, not real traffic · Real OSM geometry © OpenStreetMap contributors (ODbL) · Zero-CDN Three.js (MIT)", font=_font(14, False), fill=(148, 163, 184))

    out = DOCS / "social_preview.png"
    img.save(out, optimize=True)
    return out


def _load_rbz(p: Path) -> tuple[int, int, bytes, list[dict]]:
    raw = gzip.decompress(p.read_bytes())
    magic, hz, total_frames, _, _ = struct.unpack_from("<IHHII", raw, 0)
    assert magic == 0x52423635
    frames = []
    off = 16
    for _ in range(total_frames):
        t_ds, n_veh, cw, thru, stuck, aw_ds, tls_lo, tls_hi = struct.unpack_from("<HHHHHHII", raw, off)
        off += 20
        frames.append({
            "t_ds": t_ds, "n_veh": n_veh, "cw": cw, "thru": thru, "stuck": stuck,
            "aw": aw_ds / 10.0, "tls_lo": tls_lo, "tls_hi": tls_hi, "off": off,
        })
        off += n_veh * 10
    return hz, total_frames, raw, frames


def _tls_code(fr: dict, idx: int) -> int:
    return (fr["tls_lo"] >> (idx * 2)) & 3 if idx < 16 else (fr["tls_hi"] >> ((idx - 16) * 2)) & 3


def make_preview_video(claims: dict) -> tuple[Path, Path]:
    geom = json.loads((DATA / "x_geom.json").read_text(encoding="utf-8"))
    x_meta = json.loads((DATA / "x_meta.json").read_text(encoding="utf-8"))
    hz, nf, raw_l, fl = _load_rbz(DATA / "x_morning_left.rbz")
    _, _, raw_r, fr = _load_rbz(DATA / "x_morning_right.rbz")

    # Render a brisk 20 s clip (200 frames @ 10 fps) covering peak action around jam_peak (4x sim speed -> 80 sim s)
    W, H = 960, 480
    half = W // 2
    # Compute tight world-to-pixel transform focused on the 6-junction grid
    xs = [r["x"] for r in geom["roundabouts"].values()]
    ys = [r["y"] for r in geom["roundabouts"].values()]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    span = max(max(xs) - min(xs), max(ys) - min(ys)) + 480.0
    scale = (min(half - 24, H - 96)) / span

    def to_px(wx: float, wy: float, ox: int) -> tuple[int, int]:
        return (int(round(ox + half * 0.5 + (wx - cx) * scale)), int(round(H * 0.5 + 10 - (wy - cy) * scale)))

    # Pre-render static road background for fast 200-frame compositing
    base = Image.new("RGB", (W, H), (122, 154, 96))
    bd = ImageDraw.Draw(base)
    for ox in (0, half):
        bd.rectangle([ox, 0, ox + half, 42], fill=(15, 23, 42))
        bd.rectangle([ox, H - 30, ox + half, H], fill=(2, 6, 23))
        for ln in geom["lanes"]:
            pts = [to_px(px, py, ox) for px, py in ln["pts"]]
            if len(pts) >= 2:
                bd.line(pts, fill=(51, 65, 85), width=max(2, int(round(ln["w"] * scale * 1.4))))
        for jid, info in geom["roundabouts"].items():
            jx, jy = to_px(info["x"], info["y"], ox)
            bd.ellipse([jx - 5, jy - 5, jx + 5, jy + 5], fill=(30, 41, 59))
    bd.line([(half, 0), (half, H)], fill=(148, 163, 184), width=2)

    f_title = _font(15, True)
    f_stat = _font(13, True)
    f_foot = _font(11, False)
    vcolors = [(59, 130, 246), (16, 185, 129), (250, 204, 21), (239, 68, 68), (226, 232, 240)]

    start_f = max(0, min(nf - 801, x_meta["scenarios"]["morning"]["key_moments"]["jam_peak"] - 400))
    frame_dir = ROOT / "results" / "v6_round5" / "preview_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("*.png"):
        old.unlink()

    # 200 frames @ 10 fps = 20.0 seconds (step 4 replay frames = 0.4 sim s/video frame => 80 sim s)
    for k in range(200):
        fi = min(nf - 1, start_f + k * 4)
        im = base.copy()
        d = ImageDraw.Draw(im)
        for ox, raw, frames, title, tcol in (
            (0, raw_l, fl, "LEFT: Dual-Ring FT (ASSUMPTION)", (251, 146, 60)),
            (half, raw_r, fr, "RIGHT: Optimised Adaptive (optA_m6_180)", (74, 222, 128)),
        ):
            f = frames[fi]
            # Draw vehicles
            off = f["off"]
            for _ in range(f["n_veh"]):
                _, xdm, ydm, _, flags, _ = struct.unpack_from("<HhhHBB", raw, off)
                off += 10
                px, py = to_px(xdm / 10.0, ydm / 10.0, ox)
                tc = flags & 7
                col = (220, 38, 38) if (flags & 128) else ((249, 115, 22) if (flags & 64) else vcolors[min(4, tc)])
                r = 3 if tc in (3, 4) else 2
                d.rectangle([px - r, py - r, px + r, py + r], fill=col)
            # Draw true signal lamps
            for sp in geom["signal_poles"]:
                code = _tls_code(f, sp["idx"])
                sx, sy = to_px(sp["x"], sp["y"], ox)
                scol = (255, 34, 34) if code == 0 else ((255, 224, 27) if code == 1 else (34, 255, 102))
                d.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=scol)
            # Header & live counters
            d.text((ox + 10, 4), title, font=f_title, fill=tcol)
            d.text((ox + 10, 23), f"AvgWait {f['aw']:4.1f}s  |  Waiting {f['cw']:3d}  |  Thru {f['thru']:3d}  |  Stuck {f['stuck']}", font=f_stat, fill=(241, 245, 249))
        sim_s = fi / hz
        d.text((10, H - 22), f"Morning Peak · Seed {x_meta['scenarios']['morning']['seed']} · 4× speed · t={int(sim_s//60):02d}:{int(sim_s%60):02d} · Simulation, not real traffic · © OpenStreetMap contributors", font=f_foot, fill=(253, 230, 138))
        im.save(frame_dir / f"f_{k:03d}.png")

    ffmpeg_bin = _find_ffmpeg()
    mp4_out = DOCS / "preview.mp4"
    gif_out = DOCS / "preview.gif"
    subprocess.run([
        ffmpeg_bin, "-y", "-framerate", "10", "-i", str(frame_dir / "f_%03d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(mp4_out),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # High-quality palette GIF scaled cleanly to 768x384 to stay tiny (< 2 MB)
    subprocess.run([
        ffmpeg_bin, "-y", "-framerate", "10", "-i", str(frame_dir / "f_%03d.png"),
        "-vf", "fps=8,scale=768:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer",
        str(gif_out),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Clean frame PNGs
    for old in frame_dir.glob("*.png"):
        old.unlink()
    frame_dir.rmdir()
    return mp4_out, gif_out


def main() -> None:
    claims = json.loads((DATA / "claims.json").read_text(encoding="utf-8"))
    sp = make_social_preview(claims)
    print(f"Social preview: {sp.name} ({sp.stat().st_size / 1024:.1f} KB)")
    mp4, gif = make_preview_video(claims)
    print(f"Preview MP4:    {mp4.name} ({mp4.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Preview GIF:    {gif.name} ({gif.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
