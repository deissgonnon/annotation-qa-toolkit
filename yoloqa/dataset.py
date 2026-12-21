"""Load a YOLO-format dataset (images/ + labels/) into simple Python objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Box:
    """One bounding box: class id plus normalized centre x, centre y, width, height."""

    cls: int
    x: float
    y: float
    w: float
    h: float
    line_no: int

    @property
    def area(self) -> float:
        return self.w * self.h

    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x - self.w / 2, self.y - self.h / 2, self.x + self.w / 2, self.y + self.h / 2)


@dataclass
class Sample:
    stem: str
    image: Path | None = None
    label: Path | None = None
    boxes: list[Box] = field(default_factory=list)
    bad_lines: list[tuple[int, str]] = field(default_factory=list)  # (line number, raw text)


@dataclass
class Dataset:
    root: Path
    class_names: list[str]
    samples: dict[str, Sample]

    @property
    def num_boxes(self) -> int:
        return sum(len(s.boxes) for s in self.samples.values())


def _parse_label_file(path: Path) -> tuple[list[Box], list[tuple[int, str]]]:
    boxes: list[Box] = []
    bad: list[tuple[int, str]] = []
    for i, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            bad.append((i, raw))
            continue
        try:
            cls_f = float(parts[0])
            x, y, w, h = (float(p) for p in parts[1:])
        except ValueError:
            bad.append((i, raw))
            continue
        if not cls_f.is_integer():
            bad.append((i, raw))
            continue
        boxes.append(Box(int(cls_f), x, y, w, h, i))
    return boxes, bad


def load_dataset(images_dir: str | Path, labels_dir: str | Path, class_names: list[str]) -> Dataset:
    """Pair every image with its label file by file stem (sub-folders are supported)."""
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    samples: dict[str, Sample] = {}

    for p in sorted(images_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            key = str(p.relative_to(images_dir).with_suffix(""))
            samples.setdefault(key, Sample(stem=key)).image = p

    for p in sorted(labels_dir.rglob("*.txt")):
        key = str(p.relative_to(labels_dir).with_suffix(""))
        s = samples.setdefault(key, Sample(stem=key))
        s.label = p
        s.boxes, s.bad_lines = _parse_label_file(p)

    return Dataset(root=images_dir.parent, class_names=class_names, samples=samples)


def read_class_names(path: str | Path) -> list[str]:
    """Read class names from a .txt file (one per line) or a YOLO data.yaml `names:` list."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        import yaml  # optional dependency, only needed for yaml input

        names = yaml.safe_load(text)["names"]
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        return list(names)
    return [ln.strip() for ln in text.splitlines() if ln.strip()]
