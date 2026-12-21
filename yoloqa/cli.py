"""Command line entry point: `yoloqa DATASET_DIR --classes classes.txt`."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from .checks import run_checks
from .dataset import load_dataset, read_class_names
from .report import write_report
from .visualize import write_review_images


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yoloqa", description="Quality checks for YOLO-format datasets.")
    p.add_argument("dataset", type=Path, help="folder containing images/ and labels/")
    p.add_argument("--classes", type=Path, required=True, help="classes.txt or data.yaml")
    p.add_argument("--images", default="images", help="image sub-folder name (default: images)")
    p.add_argument("--labels", default="labels", help="label sub-folder name (default: labels)")
    p.add_argument("--out", type=Path, default=Path("qa_report"), help="output folder for the report")
    p.add_argument("--tiny-area", type=float, default=1e-4, help="warn below this normalized box area")
    p.add_argument("--iou", type=float, default=0.95, help="IoU above which same-class boxes are duplicates")
    p.add_argument("--no-charts", action="store_true", help="skip PNG charts")
    p.add_argument("--draw", action="store_true", help="save review images with flagged boxes drawn in red")
    p.add_argument("--draw-limit", type=int, default=100, help="max number of review images (default: 100)")
    p.add_argument("--fail-on-warning", action="store_true", help="exit 1 on warnings too (for CI)")
    args = p.parse_args(argv)

    names = read_class_names(args.classes)
    ds = load_dataset(args.dataset / args.images, args.dataset / args.labels, names)
    issues = run_checks(ds, tiny_area=args.tiny_area, iou_thr=args.iou)
    report = write_report(ds, issues, args.out, charts=not args.no_charts)

    if args.draw:
        drawn = write_review_images(ds, issues, args.out, limit=args.draw_limit)
        print(f"{len(drawn)} review images -> {args.out / 'review'}")

    counts = Counter(i.severity for i in issues)
    print(f"{len(ds.samples)} samples, {ds.num_boxes} boxes | "
          f"{counts['error']} errors, {counts['warning']} warnings -> {report}")
    if counts["error"] or (args.fail_on_warning and counts["warning"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
