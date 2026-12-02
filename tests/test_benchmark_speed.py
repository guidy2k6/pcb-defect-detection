"""Test cho tools/benchmark_speed.py bang mo hinh gia (khong can trong so, khong can GPU)."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_speed as bs  # noqa: E402

from demo.service import PCBInspector  # noqa: E402
from tests.test_service import FakeClassifier, FakeDetector, settings, synthetic_pair  # noqa: E402


def test_percentile_and_summarise():
    assert bs.percentile([1.0], 95) == 1.0
    assert bs.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    st = bs.summarise({"inference": [10.0, 20.0, 30.0], "x": []})
    assert set(st) == {"inference"} and st["inference"]["median_ms"] == 20.0 and st["inference"]["max_ms"] == 30.0 and st["inference"]["n"] == 3


def test_find_images_pairs_and_skips_copies(tmp_path):
    for n in ("08_short_01.jpg", "08_spur_02.jpg", "12_missing_hole_01.jpg", "12_missing_hole_01 - Copy.jpg", "template_08.jpg.JPG"):
        (tmp_path / n).write_bytes(b"x")
    defects, pairs = bs.find_images(tmp_path)
    assert len(defects) == 3 and len(pairs) == 2 and all(t.name == "template_08.jpg.JPG" for _, t in pairs)


def test_bench_yolo_and_xor_rows_and_csv(tmp_path):
    tpl, dfc, (cx, cy) = synthetic_pair(tmp_path)
    det = FakeDetector([(cx - 30, cy - 30, cx + 30, cy + 30)], [0.8], [4], ref_w=1400)
    insp = PCBInspector(settings(tmp_path), detector=det, classifier=FakeClassifier())
    rows = bs.bench_method(insp, "yolo_fast", [(Path(dfc), None)], repeats=3, warmup=1)
    steps = {r["step"] for r in rows if r["image"] == "ALL"}
    assert {"decode", "preprocess", "inference", "postprocess", "render", "total"} <= steps
    assert all(r["n"] == 3 for r in rows)
    rows += bs.bench_method(insp, "xor_route", [(Path(dfc), Path(tpl))], repeats=2, warmup=0)
    assert any(r["method"] == "xor_route" and r["step"] == "align_xor" for r in rows)
    out = tmp_path / "speed.csv"
    bs.write_csv(out, [{"device": "cpu", **r} for r in rows])
    read = list(csv.DictReader(open(out, encoding="utf-8")))
    assert read[0].keys() == set(bs.FIELDS) or list(read[0].keys()) == bs.FIELDS
    table = bs.markdown_table([{"device": "cpu", **r} for r in rows])
    assert "yolo_fast" in table and "xor_route" in table


def test_warmup_runs_not_counted(tmp_path):
    tpl, dfc, _ = synthetic_pair(tmp_path)
    det = FakeDetector()
    insp = PCBInspector(settings(tmp_path), detector=det)
    bs.bench_method(insp, "yolo_fast", [(Path(dfc), None)], repeats=2, warmup=3)
    assert len(det.sources) == 5


def test_make_speed_table(tmp_path):
    import make_speed_table as mt
    rows = []
    for m, steps in (("yolo_fast", ("decode", "inference", "total")), ("xor_route", ("align_xor", "classify", "total"))):
        for st in steps:
            rows.append({"device": "cuda:0", "method": m, "image": "ALL", "step": st, "n": 10, "median_ms": 12.5, "mean_ms": 13.0,
                         "p95_ms": 20.0, "min_ms": 10.0, "max_ms": 25.0})
    csv_path = tmp_path / "speed.csv"
    bs.write_csv(csv_path, rows)
    (tmp_path / "speed_env.json").write_text('{"gpu": "RTX 3050", "cpu": "Intel_X"}', encoding="utf-8")
    paper, slide = tmp_path / "p.tex", tmp_path / "s.tex"
    assert mt.main(["--csv", str(csv_path), "--paper", str(paper), "--slide", str(slide)]) == 0
    t = paper.read_text(encoding="utf-8")
    assert "YOLO, chế độ Nhanh" in t and "căn chỉnh+XOR" in t and "RTX 3050" in t and "Intel\\_X" in t
    assert "p95" in slide.read_text(encoding="utf-8")
    assert mt.main(["--csv", str(tmp_path / "none.csv")]) == 2
