"""Tests cho demo bản 2: chế độ Nhanh/Chính xác (cắt ô + NMS), cảnh báo độ mờ, FP16, warm-up, thời gian từng bước.
Chỉ cần numpy, OpenCV, pytest; mô hình là hàng giả."""
import cv2
import numpy as np
import pytest

from demo.config import Settings
from demo.service import (Detection, PCBInspector, blur_score, merge_tile_detections, nms_numpy, shrink_area, tile_origins)
from tests.test_service import FakeClassifier, FakeDetector, settings, write_png


def textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)  # nhiều chi tiết nhỏ -> độ nét cao


# ----------------------------------------------------------------------------------------------------------- helpers
def test_tile_origins_cover_axis_and_touch_edge():
    assert tile_origins(800, 1024, 0.25) == [0]
    assert tile_origins(1536, 1024, 0.25) == [0, 512]
    xs = tile_origins(3000, 1024, 0.25)
    assert xs[0] == 0 and xs[-1] == 3000 - 1024
    assert all(b - a <= 1024 * 0.75 + 1 for a, b in zip(xs, xs[1:]))  # hai ô liền kề luôn chồng lấp >= 25%


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 300, 360, 360]], float)
    assert nms_numpy(boxes, np.array([0.6, 0.9, 0.5]), 0.5) == [1, 2]


def test_merge_is_per_class():
    a = Detection("Short", 0.9, (0, 0, 50, 50))
    b = Detection("Spur", 0.8, (2, 2, 52, 52))      # cùng vị trí nhưng khác lớp: giữ cả hai
    c = Detection("Short", 0.6, (1, 1, 51, 51))     # trùng với a: bị loại
    out = merge_tile_detections([a, b, c], 0.5)
    assert [(d.label, d.score) for d in out] == [("Short", 0.9), ("Spur", 0.8)]


def test_shrink_area_ratio_and_noop():
    img = np.zeros((2000, 3000, 3), np.uint8)
    small, r = shrink_area(img, 1024)
    assert max(small.shape[:2]) == 1024 and r == pytest.approx(1024 / 3000, rel=1e-3)
    same, r1 = shrink_area(img[:500, :800], 1024)
    assert r1 == 1.0 and same.shape[:2] == (500, 800)


def test_blur_score_orders_sharp_over_blurred():
    sharp = textured(1200, 1600)
    s0, s2, s5 = (blur_score(sharp), blur_score(cv2.GaussianBlur(sharp, (0, 0), 2)), blur_score(cv2.GaussianBlur(sharp, (0, 0), 5)))
    assert s0 > s2 > s5 and s0 > 100 > s5


# ------------------------------------------------------------------------------------------------------ fast mode
def test_fast_mode_shrinks_input_and_maps_boxes_back(tmp_path):
    img = textured(2000, 3000)
    path = write_png(tmp_path / "big.png", img)
    det = FakeDetector([(100, 100, 150, 150)], [0.9], [1], ref_w=3000)  # box viết theo ảnh 3000 px rộng
    a = PCBInspector(settings(tmp_path), detector=det).detect(path, mode="fast")
    assert max(det.sources[0].shape[:2]) == 1024                      # mô hình nhận ảnh đã thu nhỏ
    assert a.detections[0].box == pytest.approx((100, 100, 150, 150), abs=1.0)  # box trả về toạ độ ảnh gốc
    assert a.params["mode"] == "fast"
    for key in ("decode", "preprocess", "inference", "postprocess", "render", "total"):
        assert key in a.timings_ms and a.timings_ms[key] >= 0


# ------------------------------------------------------------------------------------------------- accurate mode
def test_accurate_mode_tiles_drop_cut_boxes_and_merge(tmp_path):
    img = textured(2000, 3000)                       # -> thu về 1536x1024 -> 2 ô theo x (0 và 512), 1 ô theo y
    path = write_png(tmp_path / "big.png", img)
    # hai box trong toạ độ ô: một box nằm giữa ô; một box chạm mép phải ô (bị cắt)
    det = FakeDetector([(300, 400, 340, 440), (1000, 100, 1024, 150)], [0.9, 0.8], [3, 4])
    a = PCBInspector(settings(tmp_path), detector=det).detect(path, mode="accurate")
    assert a.params["mode"] == "accurate" and a.params["tiles"] == 2
    assert len(det.sources) == 2 and all(s.shape[:2] == (1024, 1024) for s in det.sources)
    # ô 1 (x0=0): box giữa giữ, box chạm mép phải bị loại (không phải mép ảnh); ô 2 (x0=512): box chạm mép phải ảnh, giữ
    labels = sorted(d.label for d in a.detections)
    assert labels == ["Short", "Short", "Spur"]
    ratio = 1536 / 3000
    xs = sorted(round(d.box[0] * ratio) for d in a.detections if d.label == "Short")
    assert xs == [300, 812]                          # 300 và 300+512 trong toạ độ ảnh đã thu về
    assert any("thử nghiệm" in n for n in a.notes)


def test_accurate_mode_small_image_is_single_tile(tmp_path):
    path = write_png(tmp_path / "s.png", textured(600, 800))
    det = FakeDetector([(100, 100, 140, 140)], [0.7], [0])
    a = PCBInspector(settings(tmp_path), detector=det).detect(path, mode="accurate")
    assert a.params["tiles"] == 1 and len(a.detections) == 1


# --------------------------------------------------------------------------------------------------- blur warning
def test_blur_warning_in_notes(tmp_path):
    sharp = textured(1200, 1600)
    det = FakeDetector()
    insp = PCBInspector(settings(tmp_path), detector=det)
    ok = insp.detect(write_png(tmp_path / "sharp.png", sharp))
    assert not any("mờ" in n for n in ok.notes) and ok.params["blur_score"] > 100
    soft = insp.detect(write_png(tmp_path / "soft.png", cv2.GaussianBlur(sharp, (0, 0), 2.5)))
    assert any("mờ" in n for n in soft.notes)
    bad = insp.detect(write_png(tmp_path / "bad.png", cv2.GaussianBlur(sharp, (0, 0), 6)))
    assert any("mờ nặng" in n for n in bad.notes)


# --------------------------------------------------------------------------------------------------- FP16 / warm-up
def test_half_only_on_gpu_and_dropped_on_oom_fallback(tmp_path):
    path = write_png(tmp_path / "b.png", textured(600, 800))
    cpu = FakeDetector()
    PCBInspector(settings(tmp_path), detector=cpu).detect(path)
    assert "half" not in cpu.kwargs[0]
    s = settings(tmp_path)
    s.device = "0"
    gpu = FakeDetector()
    PCBInspector(s, detector=gpu).detect(path)
    assert gpu.kwargs[0].get("half") is True
    oom = FakeDetector(fail_on_gpu=True)
    insp = PCBInspector(s, detector=oom)
    insp.detect(path)
    assert insp.fell_back_to_cpu and "half" not in oom.kwargs[-1] and oom.devices[-1] == "cpu"
    s2 = settings(tmp_path)
    s2.device, s2.half = "0", False
    nohalf = FakeDetector()
    PCBInspector(s2, detector=nohalf).detect(path)
    assert "half" not in nohalf.kwargs[0]


def test_warmup_runs_detector_and_classifier(tmp_path):
    det = FakeDetector()
    out = PCBInspector(settings(tmp_path), detector=det, classifier=FakeClassifier()).warmup()
    # warmup chạy 3 hình dạng ảnh giả (vuông, 4:3, 2:1) để cuDNN khởi tạo đủ cho ảnh PKU thật
    assert len(det.sources) == 3 and "detector_ms" in out and "classifier_ms" in out


def test_settings_env(monkeypatch):
    monkeypatch.setenv("PCB_HALF", "0")
    monkeypatch.setenv("PCB_MODE", "accurate")
    monkeypatch.setenv("PCB_MODE_X", "1")
    s = Settings.from_env()
    assert s.half is False and s.mode == "accurate"
    monkeypatch.setenv("PCB_MODE", "bogus")
    assert Settings.from_env().mode == "fast"


def test_half_deprecation_filter():
    import logging
    from demo.service import _HalfDeprecation
    f = _HalfDeprecation()
    mk = lambda m: logging.LogRecord("ultralytics", logging.WARNING, "x", 1, m, None, None)
    assert not f.filter(mk("'half' is deprecated and will be removed in the future. Use 'quantize' instead."))
    assert f.filter(mk("another warning"))