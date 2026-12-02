"""tools/inference.py: chay hang loat voi detector gia (khong can trong so)."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inference  # noqa: E402
from demo.service import PCBInspector  # noqa: E402
from tests.test_service import FakeDetector, settings  # noqa: E402


def test_inference_writes_images_and_csv(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    (src / "sub").mkdir(parents=True)
    img = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    cv2.imwrite(str(src / "a.jpg"), img)
    cv2.imwrite(str(src / "sub" / "b.png"), img)
    (src / "ghi_chu.txt").write_text("khong phai anh")
    det = FakeDetector(xyxy=[[100, 100, 140, 140]], conf=[0.9], cls=[3])
    insp = PCBInspector(settings(tmp_path), detector=det)
    done, total = inference.run(src, out, 0.25, None, None, inspector=insp)
    assert done == 2 and total == 2
    assert (out / "a.jpg").is_file() and (out / "sub" / "b.jpg").is_file()
    rows = list(csv.DictReader(open(out / "detections.csv", encoding="utf-8")))
    assert len(rows) == 2 and {r["label"] for r in rows} == {"Short"}


def test_inference_empty_dir_exits(tmp_path):
    (tmp_path / "in").mkdir()
    with pytest.raises(SystemExit):
        inference.run(tmp_path / "in", tmp_path / "out", None, None, None, inspector=object())
