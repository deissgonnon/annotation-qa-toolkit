"""Draw boxes on images so a person can review flagged labels quickly.

Green: box with no issue. Red: box flagged by a check (its line number is shown).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .checks import Issue
from .dataset import Dataset

OK_COLOR = (46, 204, 113)
BAD_COLOR = (231, 76, 60)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def draw_sample(ds: Dataset, stem: str, issues: list[Issue], max_side: int = 800) -> Image.Image | None:
    s = ds.samples[stem]
    if not s.image:
        return None
    try:
        im = ImageOps.exif_transpose(Image.open(s.image)).convert("RGB")
    except Exception:  # noqa: BLE001 - corrupt images are reported by the checks, not drawn
        return None
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)))
    W, H = im.size
    draw = ImageDraw.Draw(im)
    font = _font(max(11, W // 45))
    flagged_lines = {i.line for i in issues if i.line is not None}

    for b in s.boxes:
        x1, y1, x2, y2 = b.xyxy()
        if not (0 < b.w <= 1 and 0 < b.h <= 1):  # pixel coordinates or broken sizes cannot be drawn
            continue
        bad = b.line_no in flagged_lines
        color = BAD_COLOR if bad else OK_COLOR
        box = [x1 * W, y1 * H, x2 * W, y2 * H]
        draw.rectangle(box, outline=color, width=3 if bad else 2)
        name = ds.class_names[b.cls] if 0 <= b.cls < len(ds.class_names) else f"cls {b.cls}"
        tag = f"{name} (line {b.line_no})" if bad else name
        tx, ty = max(0, box[0]), max(0, box[1] - font.size - 4)
        tw = draw.textlength(tag, font=font)
        draw.rectangle([tx, ty, tx + tw + 6, ty + font.size + 4], fill=color)
        draw.text((tx + 3, ty + 1), tag, fill=(255, 255, 255), font=font)

    # Caption listing the issues for this image
    lines = [f"{i.severity.upper()} {i.check}: {i.detail}"[:110] for i in issues]
    cap_font = _font(max(11, W // 55))
    cap_h = (cap_font.size + 4) * len(lines) + 8
    canvas = Image.new("RGB", (W, H + cap_h), (25, 25, 25))
    canvas.paste(im, (0, 0))
    cd = ImageDraw.Draw(canvas)
    for k, text in enumerate(lines):
        color = BAD_COLOR if text.startswith("ERROR") else (241, 196, 15)
        cd.text((6, H + 4 + k * (cap_font.size + 4)), text, fill=color, font=cap_font)
    return canvas


def write_review_images(ds: Dataset, issues: list[Issue], out_dir: str | Path, limit: int = 100) -> list[Path]:
    """Save one annotated image per flagged sample, plus a contact sheet `review_grid.jpg`."""
    out_dir = Path(out_dir) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_sample: dict[str, list[Issue]] = defaultdict(list)
    for i in issues:
        if i.sample in ds.samples:
            by_sample[i.sample].append(i)

    written: list[Path] = []
    thumbs: list[Image.Image] = []
    for stem in sorted(by_sample)[:limit]:
        img = draw_sample(ds, stem, by_sample[stem])
        if img is None:
            continue
        path = out_dir / f"{stem.replace('/', '__')}.jpg"
        img.save(path, quality=90)
        written.append(path)
        thumbs.append(ImageOps.contain(img, (320, 320)))

    if thumbs:
        cols = min(4, len(thumbs))
        rows = (len(thumbs) + cols - 1) // cols
        grid = Image.new("RGB", (cols * 320, rows * 320), (15, 15, 15))
        for k, t in enumerate(thumbs):
            grid.paste(t, ((k % cols) * 320, (k // cols) * 320))
        grid.save(out_dir / "review_grid.jpg", quality=90)
    return written
