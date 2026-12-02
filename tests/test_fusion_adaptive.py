"""Bộ lọc XOR thích nghi (tuỳ chọn): box phải nổi hẳn so với nền XOR quanh nó."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fusion import density_evidence, keep_flags, keep_flags_adaptive  # noqa: E402

from tests.test_service import FakeClassifier, FakeDetector, PCBInspector, settings, synthetic_pair  # noqa: E402


def test_clean_mask_keeps_real_change_and_drops_empty_box():
    mask = np.zeros((300, 300), np.uint8)
    mask[100:120, 100:120] = 1
    valid = np.ones_like(mask)
    boxes = [[95, 95, 125, 125], [200, 200, 230, 230]]
    n, v = np.array([int(mask[87:133, 87:133].sum()), 0]), np.ones(2)
    d_in, d_ring = density_evidence(boxes, mask, valid, pad=8, ring=40)
    assert d_in[0] > 0 and d_in[1] == 0 and d_ring[1] == 0
    assert keep_flags_adaptive(n, v, d_in, d_ring, min_px=10).tolist() == [True, False]


def test_noisy_mask_drops_box_that_does_not_stand_out():
    rng = np.random.default_rng(0)
    mask = (rng.random((400, 400)) < 0.3).astype(np.uint8)  # nền nhiễu đều ~30 %
    mask[200:240, 200:240] = 1  # vùng đổi thật: đặc hơn hẳn nền
    valid = np.ones_like(mask)
    boxes = [[60, 60, 100, 100], [205, 205, 235, 235]]  # (nhiễu thuần, vùng đổi thật)
    n, v = np.array([600, 900]), np.ones(2)
    assert keep_flags(n, v, 10).tolist() == [True, True]  # bản cũ giữ cả hai
    d_in, d_ring = density_evidence(boxes, mask, valid, pad=8, ring=40)
    assert keep_flags_adaptive(n, v, d_in, d_ring, min_px=10, ratio=2.0).tolist() == [False, True]


def test_unverifiable_box_is_still_kept():
    mask = np.zeros((100, 100), np.uint8)
    d_in, d_ring = density_evidence([[10, 10, 30, 30]], mask, np.zeros_like(mask))
    assert keep_flags_adaptive([0], [0.0], d_in, d_ring, min_px=10).tolist() == [True]


def test_box_outside_image_gives_zero_density():
    mask = np.ones((50, 50), np.uint8)
    d_in, d_ring = density_evidence([[80, 80, 90, 90]], mask, mask)
    assert d_in[0] == 0 and d_ring[0] == 0


def test_demo_adaptive_keeps_defect_drops_unchanged_and_reports_density(tmp_path):
    tpl, dfc, (cx, cy) = synthetic_pair(tmp_path)
    s = settings(tmp_path)
    s.xor_adaptive = True
    det = FakeDetector([(cx - 30, cy - 30, cx + 30, cy + 30), (50, 50, 120, 120)], [0.8, 0.5], [4, 1], ref_w=1400)
    a = PCBInspector(s, detector=det, classifier=FakeClassifier()).fusion_check(dfc, tpl)
    assert [d.label for d in a.detections] == ["Spur"] and a.params["removed"] == 1
    assert a.params["xor_adaptive"] is True and 0 <= a.params["xor_change_density"] < 0.2
    assert any("Mật độ điểm thay đổi XOR" in n for n in a.notes)


def test_totals_adaptive_compares_rules():
    from eval_fusion_adaptive import totals_adaptive  # noqa: E402
    gt, gt_cls = np.array([[100, 100, 120, 120]], np.float32), np.array(["short"])
    rec = {"gt": gt, "gt_cls": gt_cls,
           "pr": np.array([[100, 100, 120, 120], [10, 10, 30, 30]], np.float32), "pr_cls": np.array(["short", "short"]),
           "n_px": np.array([400, 300]), "v_frac": np.ones(2),
           "d_in": np.array([0.9, 0.3]), "d_ring": np.array([0.05, 0.3])}  # box thứ hai nằm giữa nền nhiễu
    assert totals_adaptive([rec], 0, 0.5).tolist() == [1, 1, 0]              # YOLO thuần: 1 TP, 1 FP
    assert totals_adaptive([rec], 10, 0.5).tolist() == [1, 1, 0]             # lọc hiện tại: giữ cả hai (nhiễu)
    assert totals_adaptive([rec], 10, 0.5, ratio=3.0).tolist() == [1, 0, 0]  # thích nghi: loại box nhiễu
