"""Create a small YOLO dataset with deliberately planted labelling mistakes, to demo yoloqa.

    python examples/make_demo_dataset.py demo_data
    yoloqa demo_data --classes demo_data/classes.txt --out demo_report
"""

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

CLASSES = ["pedestrian", "car", "van", "truck", "bicycle"]


def main(out: str = "demo_data", n: int = 60, seed: int = 0) -> None:
    rng = random.Random(seed)
    root = Path(out)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    for i in range(n):
        stem = f"img_{i:03d}"
        im = Image.new("RGB", (320, 240), (rng.randint(40, 90),) * 3)
        draw = ImageDraw.Draw(im)
        lines = []
        for _ in range(rng.randint(1, 8)):
            cls = rng.choices(range(len(CLASSES)), weights=[5, 8, 2, 1, 1])[0]
            w, h = rng.uniform(0.02, 0.25), rng.uniform(0.02, 0.25)
            x, y = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
            color = tuple(rng.randint(120, 255) for _ in range(3))
            shape = [(x - w / 2) * 320, (y - h / 2) * 240, (x + w / 2) * 320, (y + h / 2) * 240]
            (draw.ellipse if cls == 0 else draw.rectangle)(shape, fill=color)  # a solid "object"
            lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        im.save(root / "images" / f"{stem}.jpg", quality=85)
        (root / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")

    # --- planted mistakes, the kind found in real annotation work ---
    lab = root / "labels"
    (lab / "img_001.txt").write_text("7 0.5 0.5 0.1 0.1\n")                      # unknown class
    (lab / "img_002.txt").write_text("1 160 120 40 30\n")                         # pixel coordinates
    (lab / "img_003.txt").write_text("1 0.98 0.5 0.2 0.1\n")                      # runs off the right edge
    (lab / "img_004.txt").write_text("1 0.5 0.5 0.2 0.2\n1 0.501 0.5 0.2 0.2\n")  # duplicate box
    (lab / "img_005.txt").write_text("0 0.5 0.5 0.004 0.006\n")                   # tiny box
    (lab / "img_006.txt").write_text("car 0.5 0.5 0.1 0.1\n")                     # class name, not id
    (lab / "img_007.txt").write_text("")                                          # empty / background
    (lab / "img_008.txt").unlink()                                                # missing label
    (lab / "orphan_999.txt").write_text("0 0.5 0.5 0.1 0.1\n")                    # label without image
    (root / "images" / "img_009.jpg").write_bytes((root / "images" / "img_010.jpg").read_bytes())  # dup image
    (root / "images" / "img_011.jpg").write_bytes(b"not really a jpeg")          # corrupt image
    print(f"Demo dataset written to {root.resolve()}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["demo_data"]))
