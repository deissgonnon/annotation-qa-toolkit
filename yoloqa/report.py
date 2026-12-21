"""Turn a dataset and its issues into statistics, charts and a Markdown/JSON report."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .checks import Issue
from .dataset import Dataset


def compute_stats(ds: Dataset) -> dict:
    per_class = Counter()
    boxes_per_image = []
    areas = []
    for s in ds.samples.values():
        if not s.image:
            continue
        boxes_per_image.append(len(s.boxes))
        for b in s.boxes:
            name = ds.class_names[b.cls] if 0 <= b.cls < len(ds.class_names) else f"unknown_{b.cls}"
            per_class[name] += 1
            if 0 < b.w <= 1 and 0 < b.h <= 1:  # skip invalid boxes so they don't distort the stats
                areas.append(b.area)
    n_img = len(boxes_per_image)
    small = sum(a < 32 * 32 / (640 * 640) for a in areas)  # "small" in COCO terms at 640 px
    return {
        "images": n_img,
        "boxes": sum(boxes_per_image),
        "images_without_boxes": sum(1 for n in boxes_per_image if n == 0),
        "mean_boxes_per_image": round(sum(boxes_per_image) / n_img, 2) if n_img else 0,
        "max_boxes_per_image": max(boxes_per_image, default=0),
        "per_class": dict(per_class.most_common()),
        "classes_never_used": [c for c in ds.class_names if per_class[c] == 0],
        "small_box_share": round(small / len(areas), 3) if areas else 0,
        "_areas": areas,
    }


def make_charts(stats: dict, out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    if stats["per_class"]:
        names = list(stats["per_class"])
        counts = list(stats["per_class"].values())
        fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(names))))
        ax.barh(names[::-1], counts[::-1], color="#3B6EA5")
        ax.set_xlabel("Boxes")
        ax.set_title("Boxes per class")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / "class_distribution.png", dpi=120)
        plt.close(fig)
        files.append("class_distribution.png")

    if stats["_areas"]:
        import math

        fig, ax = plt.subplots(figsize=(7, 3))
        ax.hist([math.sqrt(a) for a in stats["_areas"]], bins=40, color="#3B6EA5")
        ax.set_xlabel("Box size (sqrt of area, fraction of image side)")
        ax.set_ylabel("Boxes")
        ax.set_title("Box size distribution")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / "box_sizes.png", dpi=120)
        plt.close(fig)
        files.append("box_sizes.png")
    return files


def write_report(ds: Dataset, issues: list[Issue], out_dir: str | Path, charts: bool = True) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = compute_stats(ds)
    chart_files = make_charts(stats, out_dir) if charts else []

    by_check = Counter((i.severity, i.check) for i in issues)
    n_err = sum(1 for i in issues if i.severity == "error")
    n_warn = len(issues) - n_err

    public = {k: v for k, v in stats.items() if not k.startswith("_")}
    (out_dir / "report.json").write_text(
        json.dumps({"stats": public, "issues": [i.to_dict() for i in issues]}, indent=2), encoding="utf-8")

    lines = [
        "# Dataset QA report",
        "",
        f"**{public['images']} images, {public['boxes']} boxes, {len(ds.class_names)} classes** - "
        f"{n_err} errors, {n_warn} warnings.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Images without boxes | {public['images_without_boxes']} |",
        f"| Mean / max boxes per image | {public['mean_boxes_per_image']} / {public['max_boxes_per_image']} |",
        f"| Share of small boxes (<32 px at 640 px) | {public['small_box_share']:.1%} |",
        f"| Classes never used | {', '.join(public['classes_never_used']) or '-'} |",
        "",
        "## Issues by type",
        "",
        "| Severity | Check | Count |",
        "|---|---|---|",
    ]
    lines += [f"| {sev} | `{chk}` | {n} |" for (sev, chk), n in sorted(by_check.items())] or ["| - | none | 0 |"]
    lines += ["", "## Boxes per class", "", "| Class | Boxes |", "|---|---|"]
    lines += [f"| {c} | {n} |" for c, n in public["per_class"].items()]
    for f in chart_files:
        lines += ["", f"![{f}]({f})"]
    if issues:
        lines += ["", "## First 50 issues", "", "| Severity | Check | Sample | Line | Detail |", "|---|---|---|---|---|"]
        for i in issues[:50]:
            lines.append(f"| {i.severity} | `{i.check}` | {i.sample} | {i.line or ''} | {i.detail} |")
        lines += ["", "The full list is in `report.json`."]

    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
