"""Verify launch_kit videos (16:9 master & 4:5 cut): ffprobe specs + 10 sampled frames + contact sheets."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
LK = ROOT / "launch_kit"
OUT = LK / "_verify_frames"
TIMESTAMPS = [float(t) for t in range(0, 52, 2)]  # 26 frames: 0, 2, 4, ..., 50 s


def probe(mp4: Path) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(mp4)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(r.stdout)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    return {
        "file": mp4.name,
        "width": int(vs["width"]),
        "height": int(vs["height"]),
        "pix_fmt": vs["pix_fmt"],
        "codec": vs["codec_name"],
        "r_frame_rate": vs["r_frame_rate"],
        "nb_frames": int(vs.get("nb_frames", 0)),
        "duration_s": round(float(info["format"]["duration"]), 2),
        "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
        "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
    }


def make_contact_sheet(mp4: Path, tag: str, timestamps: list[float], thumb_w: int = 480) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    # Remove old frames for this tag so shorter cuts do not leave stale files
    for old in OUT.glob(f"{tag}_*.png"):
        old.unlink()
    imgs: list[tuple[float, Image.Image]] = []
    for i, ts in enumerate(timestamps):
        png = OUT / f"{tag}_{i:02d}_{ts:.0f}s.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", str(png)],
            capture_output=True, check=True,
        )
        im = Image.open(png).convert("RGB")
        tw = thumb_w
        th = int(round(im.height * (tw / im.width)))
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([tw - 88, th - 26, tw - 6, th - 6], fill=(11, 11, 12))
        d.text((tw - 80, th - 22), f"t = {ts:.0f} s", fill=(255, 106, 26))
        imgs.append((ts, im))
    cols = 5 if len(imgs) <= 20 else 6
    rows = (len(imgs) + cols - 1) // cols
    tw, th = imgs[0][1].size
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 10, rows * th + (rows + 1) * 10), (18, 18, 22))
    for idx, (_, im) in enumerate(imgs):
        r, c = divmod(idx, cols)
        sheet.paste(im, (10 + c * (tw + 10), 10 + r * (th + 10)))
    out_p = OUT / f"contact_{tag}.png"
    sheet.save(out_p, optimize=True)
    return out_p


def main() -> None:
    report = []
    for name, tag, exp_dur in [("gridsmith_16x9_master.mp4", "16x9", 52.0), ("gridsmith_4x5_cut.mp4", "4x5", 38.0)]:
        mp4 = LK / name
        assert mp4.exists(), f"Missing {mp4}"
        p = probe(mp4)
        assert p["codec"] == "h264", p
        assert p["pix_fmt"] == "yuv420p", p
        assert not p["has_audio"], p
        assert p["size_mb"] < 200.0, p
        assert exp_dur - 1.0 <= p["duration_s"] <= exp_dur + 1.0, p
        ts_list = [float(t) for t in range(0, int(exp_dur), 2)]
        sheet = make_contact_sheet(mp4, tag, ts_list, thumb_w=460 if tag == "16x9" else 340)
        p["contact_sheet"] = str(sheet.relative_to(ROOT))
        report.append(p)
        print(json.dumps(p))
    # Also check GIF exists and size
    gif = LK / "loop_5s.gif"
    print(json.dumps({"file": gif.name, "size_kb": round(gif.stat().st_size / 1024, 1)}))
    cov = LK / "cover_1200x627.png"
    cim = Image.open(cov)
    print(json.dumps({"file": cov.name, "size": list(cim.size), "size_kb": round(cov.stat().st_size / 1024, 1)}))


if __name__ == "__main__":
    main()
