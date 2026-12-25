"""WCAG 2.1 contrast checker for GridSmith v8 design tokens and rendered DOM pairs."""

from __future__ import annotations

import sys


def _lum(hex_c: str) -> float:
    h = hex_c.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(fg: str, bg: str) -> float:
    l1, l2 = _lum(fg), _lum(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def main() -> None:
    pairs = [
        ("Primary text on bg", "#F2F2F0", "#0B0B0C", 4.5),
        ("Primary text on surface", "#F2F2F0", "#131315", 4.5),
        ("Muted text on bg", "#A1A1A6", "#0B0B0C", 4.5),
        ("Muted text on surface", "#A1A1A6", "#131315", 4.5),
        ("Fixed-time grey label on bg", "#8A8A90", "#0B0B0C", 4.5),
        ("Fixed-time grey label on surface", "#8A8A90", "#131315", 4.5),
        ("Orange accent text on bg", "#FF6A1A", "#0B0B0C", 4.5),
        ("Orange accent text on surface", "#FF6A1A", "#131315", 4.5),
        ("Primary btn text (#0B0B0C) on orange", "#0B0B0C", "#FF6A1A", 4.5),
        ("Loss badge text (#FF8A80) on dark red bg", "#FF8A80", "#2A1214", 4.5),
        ("Gain badge text (#6EE7A8) on dark green bg", "#6EE7A8", "#0F241A", 4.5),
        ("Warn badge text (#FDBA74) on dark amber bg", "#FDBA74", "#26180B", 4.5),
    ]
    fails = 0
    for name, fg, bg, req in pairs:
        r = ratio(fg, bg)
        ok = r >= req
        if not ok:
            fails += 1
        print(f"{'PASS' if ok else 'FAIL'}  {r:5.2f}:1 (req {req}:1)  {name}  [{fg} on {bg}]")
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
