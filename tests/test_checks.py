import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from make_demo_dataset import CLASSES, main as make_demo  # noqa: E402
from yoloqa import load_dataset, run_checks  # noqa: E402
from yoloqa.checks import iou  # noqa: E402
from yoloqa.cli import main as cli_main  # noqa: E402
from yoloqa.dataset import Box  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    make_demo(str(root), n=30)
    ds = load_dataset(root / "images", root / "labels", CLASSES)
    return root, ds, run_checks(ds)


def found(issues, check):
    return {i.sample for i in issues if i.check == check}


def test_every_planted_mistake_is_found(demo):
    _, _, issues = demo
    assert found(issues, "unknown_class") == {"img_001"}
    assert found(issues, "not_normalized") == {"img_002"}
    assert found(issues, "out_of_image") == {"img_003"}
    assert found(issues, "duplicate_box") == {"img_004"}
    assert "img_005" in found(issues, "tiny_box")
    assert found(issues, "malformed_line") == {"img_006"}
    assert found(issues, "empty_label") == {"img_007"}
    assert found(issues, "missing_label") == {"img_008"}
    assert found(issues, "orphan_label") == {"orphan_999"}
    assert found(issues, "duplicate_image") == {"img_010"} or found(issues, "duplicate_image") == {"img_009"}
    assert found(issues, "corrupt_image") == {"img_011"}


def test_clean_images_have_no_errors(demo):
    _, _, issues = demo
    planted = {f"img_{i:03d}" for i in range(1, 12)} | {"orphan_999"}
    stray = [i for i in issues if i.severity == "error" and i.sample not in planted]
    assert stray == []


def test_iou():
    a = Box(0, 0.5, 0.5, 0.2, 0.2, 1)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(0, 0.9, 0.9, 0.1, 0.1, 2)) == 0.0
    half = Box(0, 0.6, 0.5, 0.2, 0.2, 3)  # shifted by half a width
    assert iou(a, half) == pytest.approx(1 / 3)


def test_cli_writes_report_and_fails_on_errors(demo, tmp_path):
    root, _, _ = demo
    out = tmp_path / "report"
    code = cli_main([str(root), "--classes", str(root / "classes.txt"), "--out", str(out)])
    assert code == 1
    assert (out / "report.md").exists() and (out / "class_distribution.png").exists()
    data = json.loads((out / "report.json").read_text())
    assert data["stats"]["images"] == 30
    assert Counter(i["check"] for i in data["issues"])["unknown_class"] == 1


def test_cli_passes_on_clean_dataset(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    from PIL import Image

    Image.new("RGB", (64, 64)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.3 0.3\n")
    (tmp_path / "classes.txt").write_text("thing\n")
    assert cli_main([str(tmp_path), "--classes", str(tmp_path / "classes.txt"),
                     "--out", str(tmp_path / "r"), "--no-charts"]) == 0


def test_draw_writes_review_images(demo, tmp_path):
    root, _, _ = demo
    out = tmp_path / "r"
    cli_main([str(root), "--classes", str(root / "classes.txt"), "--out", str(out), "--no-charts", "--draw"])
    review = out / "review"
    assert (review / "review_grid.jpg").exists()
    assert (review / "img_004.jpg").exists()          # duplicate box is drawn
    assert not (review / "img_011.jpg").exists()      # corrupt image cannot be drawn
    assert not (review / "img_020.jpg").exists()      # clean images are not written
