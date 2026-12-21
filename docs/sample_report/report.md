# Dataset QA report

**60 images, 254 boxes, 5 classes** - 7 errors, 4 warnings.

## Summary

| Metric | Value |
|---|---|
| Images without boxes | 3 |
| Mean / max boxes per image | 4.23 / 8 |
| Share of small boxes (<32 px at 640 px) | 5.1% |
| Classes never used | - |

## Issues by type

| Severity | Check | Count |
|---|---|---|
| error | `corrupt_image` | 1 |
| error | `malformed_line` | 1 |
| error | `missing_label` | 1 |
| error | `not_normalized` | 1 |
| error | `orphan_label` | 1 |
| error | `out_of_image` | 1 |
| error | `unknown_class` | 1 |
| warning | `duplicate_box` | 1 |
| warning | `duplicate_image` | 1 |
| warning | `empty_label` | 1 |
| warning | `tiny_box` | 1 |

## Boxes per class

| Class | Boxes |
|---|---|
| car | 135 |
| pedestrian | 59 |
| van | 34 |
| truck | 14 |
| bicycle | 11 |
| unknown_7 | 1 |

![class_distribution.png](class_distribution.png)

![box_sizes.png](box_sizes.png)

## First 50 issues

| Severity | Check | Sample | Line | Detail |
|---|---|---|---|---|
| warning | `empty_label` | img_007 |  | no boxes (fine if this is a background image) |
| error | `missing_label` | img_008 |  | image has no label file |
| error | `orphan_label` | orphan_999 |  | label file has no matching image |
| error | `malformed_line` | img_006 | 1 | expected 'cls x y w h', got 'car 0.5 0.5 0.1 0.1' |
| error | `unknown_class` | img_001 | 1 | class id 7 not in 0..4 |
| error | `not_normalized` | img_002 | 1 | values must be in [0, 1] (pixel coordinates?) |
| error | `out_of_image` | img_003 | 1 | box extends outside the image (0.880,0.450,1.080,0.550) |
| warning | `tiny_box` | img_005 | 1 | area 2.40e-05 of image - check it is a real object |
| warning | `duplicate_box` | img_004 | 2 | lines 1 and 2 overlap (IoU >= 0.95) |
| error | `corrupt_image` | img_011 |  | cannot open image: UnidentifiedImageError |
| warning | `duplicate_image` | img_010 |  | same file content as img_009 |

The full list is in `report.json`.
