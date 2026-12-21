"""Quality checks. Each check yields Issue objects; severity 'error' means the label is wrong,
'warning' means it deserves a human look."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass

from .dataset import Box, Dataset


@dataclass
class Issue:
    severity: str  # "error" | "warning"
    check: str
    sample: str
    detail: str
    line: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy()
    bx1, by1, bx2, by2 = b.xyxy()
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def check_pairing(ds: Dataset):
    for s in ds.samples.values():
        if s.image and not s.label:
            yield Issue("error", "missing_label", s.stem, "image has no label file")
        elif s.label and not s.image:
            yield Issue("error", "orphan_label", s.stem, "label file has no matching image")
        elif s.label and not s.boxes and not s.bad_lines:
            yield Issue("warning", "empty_label", s.stem, "no boxes (fine if this is a background image)")


def check_format(ds: Dataset):
    for s in ds.samples.values():
        for line_no, raw in s.bad_lines:
            yield Issue("error", "malformed_line", s.stem, f"expected 'cls x y w h', got {raw.strip()!r}", line_no)


def check_classes(ds: Dataset):
    n = len(ds.class_names)
    for s in ds.samples.values():
        for b in s.boxes:
            if not 0 <= b.cls < n:
                yield Issue("error", "unknown_class", s.stem, f"class id {b.cls} not in 0..{n - 1}", b.line_no)


def check_geometry(ds: Dataset, tiny_area: float = 1e-4, edge_tol: float = 1e-3):
    for s in ds.samples.values():
        for b in s.boxes:
            if b.w <= 0 or b.h <= 0:
                yield Issue("error", "non_positive_size", s.stem, f"w={b.w}, h={b.h}", b.line_no)
                continue
            if not all(0 <= v <= 1 for v in (b.x, b.y, b.w, b.h)):
                yield Issue("error", "not_normalized", s.stem,
                            "values must be in [0, 1] (pixel coordinates?)", b.line_no)
                continue
            x1, y1, x2, y2 = b.xyxy()
            if x1 < -edge_tol or y1 < -edge_tol or x2 > 1 + edge_tol or y2 > 1 + edge_tol:
                yield Issue("error", "out_of_image", s.stem,
                            f"box extends outside the image ({x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f})", b.line_no)
            if b.area < tiny_area:
                yield Issue("warning", "tiny_box", s.stem,
                            f"area {b.area:.2e} of image - check it is a real object", b.line_no)


def check_duplicate_boxes(ds: Dataset, iou_thr: float = 0.95):
    for s in ds.samples.values():
        bs = s.boxes
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                if bs[i].cls == bs[j].cls and iou(bs[i], bs[j]) >= iou_thr:
                    yield Issue("warning", "duplicate_box", s.stem,
                                f"lines {bs[i].line_no} and {bs[j].line_no} overlap (IoU >= {iou_thr})",
                                bs[j].line_no)


def check_images(ds: Dataset):
    """Find unreadable images and exact duplicate images (same bytes)."""
    try:
        from PIL import Image
    except ImportError:  # Pillow is optional
        Image = None
    by_hash: dict[str, list[str]] = defaultdict(list)
    for s in ds.samples.values():
        if not s.image:
            continue
        data = s.image.read_bytes()
        by_hash[hashlib.md5(data).hexdigest()].append(s.stem)
        if Image is not None:
            try:
                with Image.open(s.image) as im:
                    im.verify()
            except Exception as e:  # noqa: BLE001 - any decode failure counts
                yield Issue("error", "corrupt_image", s.stem, f"cannot open image: {e.__class__.__name__}")
    for stems in by_hash.values():
        if len(stems) > 1:
            for stem in stems[1:]:
                yield Issue("warning", "duplicate_image", stem, f"same file content as {stems[0]}")


ALL_CHECKS = [check_pairing, check_format, check_classes, check_geometry, check_duplicate_boxes, check_images]


def run_checks(ds: Dataset, tiny_area: float = 1e-4, iou_thr: float = 0.95) -> list[Issue]:
    issues: list[Issue] = []
    for chk in ALL_CHECKS:
        if chk is check_geometry:
            issues.extend(chk(ds, tiny_area=tiny_area))
        elif chk is check_duplicate_boxes:
            issues.extend(chk(ds, iou_thr=iou_thr))
        else:
            issues.extend(chk(ds))
    return issues
