"""Slice a compact 36-second real-replay loop of D2 roundabout for the v8 Home hero.

Uses the EXISTING honest mean-gain/median seed 1160113 replay (docs/data/replay_*.rbz)
without re-running or cherry-picking any flattering frame. Also writes a static dark
roundabout fallback SVG poster (docs/assets/hero-rb-poster.svg) for WebGL fallback
and prefers-reduced-motion.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
ASSETS = ROOT / "docs" / "assets"

FOCUS_J = "D2"
START_FRAME = 5100   # 510 s into 1080 s clip (mid-run active circulation, not peak-jam edge)
N_FRAMES = 360       # 36 s @ 10 Hz loop
RADIUS_M = 195.0     # keep D2 ring + all 4 approach queues cleanly inside hero board


def slice_rbz(src_path: Path, dst_path: Path, cx: float, cy: float) -> dict:
    raw = gzip.decompress(src_path.read_bytes())
    magic, hz, total_frames = struct.unpack_from("<4sHH", raw, 0)
    assert magic == b"56BR", f"Bad magic: {magic!r}"
    off = 16
    frames_out = []
    max_veh = 0
    sum_veh = 0
    first_aw = last_aw = 0.0
    first_cw = last_cw = 0
    for fi in range(total_frames):
        t_ds, n_veh, cw, thru, stuck, aw_ds, tls_lo, tls_hi = struct.unpack_from("<HHHHHHII", raw, off)
        off += 20
        rec_start = off
        off += n_veh * 10
        if START_FRAME <= fi < START_FRAME + N_FRAMES:
            kept = bytearray()
            k_cnt = 0
            for i in range(n_veh):
                r_off = rec_start + i * 10
                vid, x10, y10, ang16, flags, spd10 = struct.unpack_from("<HhhHBB", raw, r_off)
                if math.hypot(x10 / 10.0 - cx, y10 / 10.0 - cy) <= RADIUS_M:
                    kept += raw[r_off : r_off + 10]
                    k_cnt += 1
            if fi == START_FRAME:
                first_aw, first_cw = aw_ds / 10.0, cw
            last_aw, last_cw = aw_ds / 10.0, cw
            max_veh = max(max_veh, k_cnt)
            sum_veh += k_cnt
            frames_out.append(
                struct.pack("<HHHHHHII", (fi - START_FRAME), k_cnt, cw, thru, stuck, aw_ds, tls_lo, tls_hi) + bytes(kept)
            )
    hdr = struct.pack("<4sHHII", b"56BR", hz, len(frames_out), 0, 0)
    blob = hdr + b"".join(frames_out)
    gz = gzip.compress(blob, compresslevel=9)
    dst_path.write_bytes(gz)
    return {
        "file": dst_path.name,
        "frames": len(frames_out),
        "hz": hz,
        "raw_kb": round(len(blob) / 1024, 1),
        "gz_kb": round(len(gz) / 1024, 1),
        "mean_veh_in_view": round(sum_veh / max(1, len(frames_out)), 1),
        "max_veh_in_view": max_veh,
        "start_aw_s": round(first_aw, 1),
        "end_aw_s": round(last_aw, 1),
        "start_cw": first_cw,
        "end_cw": last_cw,
    }


def make_fallback_svg(geom: dict, rb_meta: dict, left_info: dict, right_info: dict, out_path: Path) -> None:
    """Clean dark static fallback poster for D2 signalised roundabout (no green grass)."""
    rb = geom["roundabouts"][FOCUS_J]
    cx, cy = rb["x"], rb["y"]
    W, H = 960, 440
    bg, surf, bdr = "#0B0B0C", "#0E0E10", "#232326"
    fg, mut, grey, orange = "#F2F2F0", "#A1A1A6", "#8A8A90", "#FF6A1A"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Signalised roundabout comparison D2">',
        '<defs>',
        '  <clipPath id="clipL"><rect x="21" y="24" width="448" height="395" rx="9"/></clipPath>',
        '  <clipPath id="clipR"><rect x="491" y="24" width="448" height="395" rx="9"/></clipPath>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
    ]
    panels = [
        (20, "clipL", "Tuned fixed-time plan", grey, left_info, rb_meta["left"]["xml_avg_wait_s"]),
        (490, "clipR", "GridSmith OAC", orange, right_info, rb_meta["right"]["xml_avg_wait_s"]),
    ]
    for px, cid, title, acc, info, full_aw in panels:
        pw, ph = 450, 400
        lines.append(f'<rect x="{px}" y="20" width="{pw}" height="{ph}" rx="10" fill="{surf}" stroke="{bdr}"/>')
        lines.append(f'<rect x="{px+1}" y="21" width="{pw-2}" height="3" rx="1" fill="{acc}" opacity="0.85"/>')
        mx, my, sc = px + pw * 0.5, 224, 1.35
        lines.append(f'<g clip-path="url(#{cid})">')
        # Subtle grid
        for gx in range(px + 30, px + pw, 45):
            lines.append(f'<line x1="{gx}" y1="40" x2="{gx}" y2="400" stroke="#1E1E22" stroke-width="1"/>')
        for gy in range(50, 400, 45):
            lines.append(f'<line x1="{px+10}" y1="{gy}" x2="{px+pw-10}" y2="{gy}" stroke="#1E1E22" stroke-width="1"/>')
        # Roads near D2
        for ln in geom["lanes"]:
            pts = [(mx + (p[0] - cx) * sc, my - (p[1] - cy) * sc) for p in ln["pts"]]
            if all(abs(p[0] - mx) > 220 or abs(p[1] - my) > 190 for p in pts):
                continue
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            lines.append(f'<polyline points="{d}" fill="none" stroke="#222227" stroke-width="{ln["w"]*sc*1.1:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
        # Dark island disc + identity ring
        ir = rb["island_r"] * sc
        lines.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{ir+1:.1f}" fill="#151519" stroke="{acc}" stroke-width="2.2"/>')
        lines.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{ir*0.5:.1f}" fill="none" stroke="#2D2D33" stroke-width="1.2"/>')
        lines.append('</g>')
        lines.append(f'<text x="{px+20}" y="52" fill="{fg}" font-family="Geist, system-ui, sans-serif" font-size="16" font-weight="600">{title}</text>')
        lines.append(f'<text x="{px+20}" y="388" fill="{mut}" font-family="Geist Mono, monospace" font-size="13">Full clip avg wait: {full_aw:.2f} s · D2 roundabout (seed {rb_meta["seed"]})</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    geom = json.loads((DATA / "network_geom.json").read_text(encoding="utf-8"))
    rb_meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    rb = geom["roundabouts"][FOCUS_J]
    cx, cy = float(rb["x"]), float(rb["y"])

    left_info = slice_rbz(DATA / "replay_left.rbz", DATA / "hero_rb_left.rbz", cx, cy)
    right_info = slice_rbz(DATA / "replay_right.rbz", DATA / "hero_rb_right.rbz", cx, cy)
    meta_out = {
        "focus_junction": FOCUS_J,
        "center": [cx, cy],
        "radius_m": RADIUS_M,
        "seed": rb_meta["seed"],
        "source_start_frame": START_FRAME,
        "source_total_frames": rb_meta["total_frames"],
        "n_frames": N_FRAMES,
        "duration_s": round(N_FRAMES / rb_meta["hz"], 1),
        "hz": rb_meta["hz"],
        "full_clip_left_avg_wait_s": rb_meta["left"]["xml_avg_wait_s"],
        "full_clip_right_avg_wait_s": rb_meta["right"]["xml_avg_wait_s"],
        "left": left_info,
        "right": right_info,
        "total_gz_kb": round(left_info["gz_kb"] + right_info["gz_kb"], 1),
    }
    (DATA / "hero_rb_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    make_fallback_svg(geom, rb_meta, left_info, right_info, ASSETS / "hero-rb-poster.svg")
    print(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    main()
