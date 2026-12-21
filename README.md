# yoloqa: annotation quality checks for YOLO datasets

![tests](https://github.com/deissgonnon/annotation-qa-toolkit/actions/workflows/tests.yml/badge.svg)

A small command-line tool that audits a **YOLO-format object detection dataset** before training. It finds labelling mistakes, summarizes the dataset and writes a report you can share with an annotation team.

I built it while working on drone imagery (VisDrone) for my restoration and detection project [DEP-RNet](https://github.com/deissgonnon/three-restore). Bad labels quietly lower mAP, and they are much cheaper to catch before training than after.

## What it checks

| Check | Severity | Example |
|---|---|---|
| `missing_label` / `orphan_label` | error | image with no `.txt`, or `.txt` with no image |
| `malformed_line` | error | `car 0.5 0.5 0.1 0.1` (class name instead of id), wrong number of fields |
| `unknown_class` | error | class id 7 when there are only 5 classes |
| `not_normalized` | error | pixel coordinates (`1 160 120 40 30`) instead of 0-1 values |
| `out_of_image` | error | box runs past the image edge |
| `non_positive_size` | error | width or height of 0 or less |
| `corrupt_image` | error | file that cannot be decoded |
| `duplicate_box` | warning | two same-class boxes with IoU ≥ 0.95 (double-click in the labelling tool) |
| `duplicate_image` | warning | identical image files (leak risk between train and test) |
| `tiny_box` | warning | box smaller than 0.01 % of the image, often an accidental click |
| `empty_label` | warning | no boxes (fine for background images, worth confirming) |

It also reports boxes per class, classes that are never used, boxes per image and the share of small objects.

## Quick start

```bash
pip install -e .
python examples/make_demo_dataset.py demo_data        # 60 images with 11 planted mistakes
yoloqa demo_data --classes demo_data/classes.txt --out demo_report
```

```
61 samples, 230 boxes | 7 errors, 4 warnings -> demo_report/report.md
```

The tool exits with code 1 when it finds errors, so it can block a CI pipeline (`--fail-on-warning` makes warnings block too).

On your own data, the folder should look like this:

```
my_dataset/
├── images/   img_001.jpg ...   (sub-folders are fine)
└── labels/   img_001.txt ...   one "class x_center y_center width height" line per box
```

`--classes` accepts a `classes.txt` (one name per line) or a YOLO `data.yaml` (install with `pip install -e ".[yaml]"`).

## Visual review

Add `--draw` to save one image per flagged sample, with problem boxes in red (and their line number in the label file), correct boxes in green, and the issues written underneath. A contact sheet, `review/review_grid.jpg`, shows them all at once, which helps when handing a batch back to annotators.

```bash
yoloqa demo_data --classes demo_data/classes.txt --out demo_report --draw
```

![Review grid](docs/sample_report/review/review_grid.jpg)

## Sample report

The full output for the demo dataset is in [`docs/sample_report/report.md`](docs/sample_report/report.md).

![Boxes per class](docs/sample_report/class_distribution.png)
![Box sizes](docs/sample_report/box_sizes.png)

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests build the demo dataset and assert that every planted mistake is found and that clean images raise no errors.

## Ideas for next steps

- Export a CSV of issues for annotation teams working in spreadsheets
- COCO JSON support

## License

MIT
