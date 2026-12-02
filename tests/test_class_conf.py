"""Ngưỡng tin cậy theo lớp của demo (demo/service.py: load_class_thresholds, apply_class_conf)."""
import json
from types import SimpleNamespace

from demo.config import REPO, Settings
from demo.service import PCBInspector, apply_class_conf, load_class_thresholds
from tests.test_service import FakeDetector, plain_image, settings  # noqa: F401 (fixture)

THR = {"Missing Hole": 0.25, "Mouse Bite": 0.5, "Short": 0.25, "Spur": 0.4}


def det(label, score):
    return SimpleNamespace(label=label, score=score, box=(0, 0, 1, 1))


def test_apply_class_conf_uses_per_class_floor():
    dets = [det("Mouse Bite", 0.45), det("Mouse Bite", 0.55), det("Short", 0.3), det("Spur", 0.39)]
    kept = apply_class_conf(dets, 0.25, THR)
    assert [(d.label, d.score) for d in kept] == [("Mouse Bite", 0.55), ("Short", 0.3)]


def test_slider_is_a_common_floor_and_unknown_class_uses_it():
    dets = [det("Short", 0.3), det("Short", 0.6), det("Other", 0.3)]
    assert [d.score for d in apply_class_conf(dets, 0.5, THR)] == [0.6]
    assert len(apply_class_conf(dets, 0.25, THR)) == 3  # lớp không có trong file: chỉ áp thanh trượt


def test_no_thresholds_keeps_everything():
    dets = [det("Mouse Bite", 0.3)]
    assert apply_class_conf(dets, 0.25, {}) is dets


def test_load_class_thresholds(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"per_class": THR}), encoding="utf-8")
    assert load_class_thresholds(p) == THR
    assert load_class_thresholds(None) == {}
    assert load_class_thresholds(tmp_path / "missing.json") == {}
    p.write_text("không phải json", encoding="utf-8")
    assert load_class_thresholds(p) == {}


def test_repo_thresholds_file_is_valid():
    t = load_class_thresholds(REPO / "configs" / "thresholds_final_aug.json")
    assert set(t) == {"Missing Hole", "Mouse Bite", "Open Circuit", "Short", "Spur", "Spurious Copper"}
    assert all(0 < v < 1 for v in t.values())


def test_detect_applies_class_thresholds(tmp_path, plain_image):
    s = settings(tmp_path)
    s.class_thresholds_path = REPO / "configs" / "thresholds_final_aug.json"
    # lớp 1 = Mouse Bite (ngưỡng 0,5): 0,45 bị loại; lớp 3 = Short (ngưỡng 0,25): 0,3 được giữ
    fake = FakeDetector([(380, 280, 420, 320), (50, 50, 90, 80)], [0.45, 0.3], [1, 3])
    a = PCBInspector(s, detector=fake).detect(plain_image, conf=0.25)
    assert [d.label for d in a.detections] == ["Short"]
    assert a.params["class_conf"]["Mouse Bite"] == 0.5
    s.class_thresholds_path = None  # tắt: trở về một ngưỡng chung
    a = PCBInspector(s, detector=fake).detect(plain_image, conf=0.25)
    assert {d.label for d in a.detections} == {"Mouse Bite", "Short"}
    assert a.params["class_conf"] is None
