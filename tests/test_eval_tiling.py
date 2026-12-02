import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_tiling as et  # noqa: E402

from demo.config import DETECTOR_CLASSES  # noqa: E402
from demo.service import PCBInspector  # noqa: E402
from tests.test_service import FakeDetector, settings  # noqa: E402


def test_match_same_class_counts_and_marks_found():
    gt = np.array([[0, 0, 20, 20], [100, 100, 120, 120]], float)
    pr = np.array([[1, 1, 21, 21], [100, 100, 120, 120]], float)
    k, found = et.match_same_class(gt, ["Short", "Spur"], pr, ["Short", "Short"])
    assert k == 1 and found.tolist() == [True, False]      # cung vi tri nhung khac lop: khong khop


def test_evaluate_reports_small_and_large_recall(tmp_path):
    images = tmp_path / "images" / "val"
    labels = tmp_path / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    cv2.imwrite(str(images / "01_a.png"), np.full((600, 800, 3), 80, np.uint8))
    # hai nhan: mot box nho (20 px, lop 3) va mot box lon (80 px, lop 4), toa do chuan hoa
    (labels / "01_a.txt").write_text(f"3 {110/800} {110/600} {20/800} {20/600}\n4 {400/800} {300/600} {80/800} {80/600}\n", encoding="utf-8")
    det = FakeDetector([(100, 100, 120, 120)], [0.9], [3])           # chi tim thay box nho
    insp = PCBInspector(settings(tmp_path), detector=det)
    r = et.evaluate(insp, [(images / "01_a.png", DETECTOR_CLASSES)], "fast", 0.25, 0.7, 1024)
    assert (r["gt"], r["pred"], r["tp"]) == (2, 1, 1)
    assert r["R_small"] == 1.0 and r["n_small"] == 1 and r["R_large"] == 0.0 and r["n_large"] == 1


def test_test_split_needs_flag():
    assert et.main(["--split", "test"]) == 2
