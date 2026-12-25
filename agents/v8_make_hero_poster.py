"""Generate docs/assets/hero-poster.svg directly from REAL x_geom.json + x_morning_{left,right}.rbz frame 2699.

Zero invented dots, zero external assets — true isometric circuit-board projection of Chandigarh 3x2 grid.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "data"
OUT_SVG = DOCS / "assets" / "hero-poster.svg"
OUT_STATS = DOCS / "assets" / "hero-poster-stats.json"


def _read_frame(rbz_path: Path, target_idx: int) -> dict[str, Any]:
    raw = gzip.decompress(rbz_path.read_bytes())
    magic, hz, total_frames, _, _ = struct.unpack_from("<IHHII", raw, 0)
    assert magic == 0x52423635
    idx = min(target_idx, total_frames - 1)
    off = 16
    for i in range(total_frames):
        t_ds, n_veh, cw, thru, stuck, aw_ds, tls_lo, tls_hi = struct.unpack_from("<HHHHHHII", raw, off)
        rec_off = off + 20
        if i == idx:
            vehs = []
            vo = rec_off
            for _ in range(n_veh):
                vid, x_dm, y_dm, ang, vflags = struct.unpack_from("<HhhHH", raw, vo)
                vo += 10
                vehs.append((x_dm / 10.0, y_dm / 10.0, vflags & 0x7))
            return {
                "frame": idx, "t_s": t_ds / 10.0, "n_veh": n_veh,
                "waiting": cw, "thru": thru, "stuck": stuck, "avg_wait_s": aw_ds / 10.0,
                "tls_lo": tls_lo, "tls_hi": tls_hi, "vehs": vehs,
            }
        off = rec_off + n_veh * 10
    raise RuntimeError("Frame not found")


def _tls_code(tls_lo: int, tls_hi: int, idx: int) -> int:
    # 2 bits per signal index (0=red, 1=yellow, 2=green)
    if idx < 16:
        return (tls_lo >> (idx * 2)) & 3
    return (tls_hi >> ((idx - 16) * 2)) & 3


def main() -> None:
    geom = json.loads((DATA / "x_geom.json").read_text(encoding="utf-8"))
    x_meta = json.loads((DATA / "x_meta.json").read_text(encoding="utf-8"))
    peak_f = int(x_meta["scenarios"]["morning"]["key_moments"]["jam_peak"])
    f_left = _read_frame(DATA / "x_morning_left.rbz", peak_f)
    f_right = _read_frame(DATA / "x_morning_right.rbz", peak_f)

    # Rotate network cleanly so Dakshin & Udyog form balanced isometric diagonals
    rbs = geom["roundabouts"]
    all_x = [p[0] for l in geom["lanes"] for p in l["pts"]]
    all_y = [p[1] for l in geom["lanes"] for p in l["pts"]]
    cx = 0.5 * (min(all_x) + max(all_x))
    cy = 0.5 * (min(all_y) + max(all_y))
    span_x = max(all_x) - min(all_x)
    span_y = max(all_y) - min(all_y)
    max_s = max(span_x, span_y)

    def iso_proj(x: float, y: float, x_center: float, y_center: float, scale: float) -> tuple[float, float]:
        # Center, slight isometric foreshortening
        dx = x - x_center
        dy = y - y_center
        # Rotate 12 deg so grid looks like an intentional PCB diorama
        th = math.radians(-12.0)
        rx = dx * math.cos(th) - dy * math.sin(th)
        ry = dx * math.sin(th) + dy * math.cos(th)
        return x_center + rx * 0.0 + scale * rx, y_center - scale * ry * 0.62

    def proj_pt(x: float, y: float, ox: float, oy: float, sc: float) -> tuple[float, float]:
        dx, dy = x - cx, y - cy
        th = math.radians(-12.0)
        rx = dx * math.cos(th) - dy * math.sin(th)
        ry = dx * math.sin(th) + dy * math.cos(th)
        return ox + rx * sc, oy - ry * sc * 0.62

    W, H = 960, 460
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Isometric comparison of GridSmith real Chandigarh 3x2 road network during morning rush">',
        '<defs>',
        '  <radialGradient id="glowL" cx="50%" cy="50%" r="55%"><stop offset="0%" stop-color="#8A8A90" stop-opacity="0.16"/><stop offset="100%" stop-color="#0B0B0C" stop-opacity="0"/></radialGradient>',
        '  <radialGradient id="glowR" cx="50%" cy="50%" r="55%"><stop offset="0%" stop-color="#FF6A1A" stop-opacity="0.22"/><stop offset="100%" stop-color="#0B0B0C" stop-opacity="0"/></radialGradient>',
        '  <filter id="sigGlow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="2.4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '  <pattern id="pcbGrid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1C1C20" stroke-width="0.7"/></pattern>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#0F0F12"/>',
        f'<rect width="{W}" height="{H}" fill="url(#pcbGrid)"/>',
        f'<rect x="0" y="0" width="480" height="{H}" fill="url(#glowL)"/>',
        f'<rect x="480" y="0" width="480" height="{H}" fill="url(#glowR)"/>',
    ]

    # Render two identical real-geometry boards side by side
    for side, ox, frame, trace_col, label, accent_hdr in [
        ("left", 240.0, f_left, "#8A8A90", "TUNED FIXED-TIME PLAN", "#A1A1A6"),
        ("right", 720.0, f_right, "#FF6A1A", "GRIDSMITH OAC", "#FF6A1A"),
    ]:
        oy = 250.0
        sc = 400.0 / max_s
        # Subtle board tilt frame
        parts.append(f'<g opacity="0.96">')
        # Road edge traces
        seen_edges = set()
        for ln in geom["lanes"]:
            ek = ln["edge"]
            if ek in seen_edges:
                continue
            seen_edges.add(ek)
            pts = " ".join(f"{proj_pt(p[0], p[1], ox, oy, sc)[0]:.1f},{proj_pt(p[0], p[1], ox, oy, sc)[1]:.1f}" for p in ln["pts"])
            sw = 3.2 if ln["n"] >= 3 else 2.2
            parts.append(f'<polyline points="{pts}" fill="none" stroke="#26262B" stroke-width="{sw+2.6:.1f}" stroke-linecap="round"/>')
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{trace_col}" stroke-opacity="0.55" stroke-width="{sw:.1f}" stroke-linecap="round"/>')

        # Vehicles from REAL simulation frame
        veh_col = "#E4E4E7" if side == "left" else "#FFD3B6"
        for vx, vy, _vt in frame["vehs"]:
            px, py = proj_pt(vx, vy, ox, oy, sc)
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="{veh_col}" fill-opacity="0.92"/>')

        # Junction nodes + true signal dots
        j_list = ("D1", "D2", "D3", "U1", "U2", "U3")
        sig_colors = {0: "#EF4444", 1: "#FBBF24", 2: "#22C55E"}
        for ji, jid in enumerate(j_list):
            rb = rbs[jid]
            jx, jy = proj_pt(rb["x"], rb["y"], ox, oy, sc)
            parts.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="9.5" fill="#131315" stroke="{trace_col}" stroke-width="1.6"/>')
            # Signal state dot (real aggregated TLS bit)
            code = _tls_code(frame["tls_lo"], frame["tls_hi"], ji * 4)
            scol = sig_colors.get(code, "#8A8A90")
            parts.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="3.6" fill="{scol}" filter="url(#sigGlow)"/>')

        # Corner label
        lx = 24 if side == "left" else 504
        parts.append(f'<circle cx="{lx+5}" cy="34" r="4" fill="{trace_col}"/>')
        parts.append(f'<text x="{lx+16}" y="40" fill="{accent_hdr}" font-family="Geist Mono, monospace" font-size="14" font-weight="600" letter-spacing="0.05em">{label}</text>')
        parts.append('</g>')

    # Center hairline divider
    parts.append(f'<line x1="480" y1="0" x2="480" y2="{H}" stroke="#232326" stroke-width="1.5"/>')
    parts.append('</svg>')

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(parts), encoding="utf-8")
    stats = {
        "scenario": "morning",
        "seed": int(x_meta["scenarios"]["morning"]["seed"]),
        "frame": peak_f,
        "time_s": f_left["t_s"],
        "left": {"waiting": f_left["waiting"], "avg_wait_s": f_left["avg_wait_s"], "thru": f_left["thru"], "stuck": f_left["stuck"]},
        "right": {"waiting": f_right["waiting"], "avg_wait_s": f_right["avg_wait_s"], "thru": f_right["thru"], "stuck": f_right["stuck"]},
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size/1024:.1f} KB) and {OUT_STATS}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
