"""So sanh bo loc XOR hien tai voi bo loc THICH NGHI (box phai noi han so voi nen XOR quanh no).

Khong ghi de configs/fusion*.json va khong dong vao results/fusion_test.csv: ket qua nam rieng o results/fusion_adaptive/.
Chon `ratio` tren VAL; test chi chay khi them --allow-test (test da duoc dung nhieu lan, xem bao cao muc 10.2).

    python tools/eval_fusion_adaptive.py --dataset PCB_DATASET --weights models/best.pt --split val --device 0
    python tools/eval_fusion_adaptive.py --dataset PCB_DATASET --weights models/best.pt --split test --allow-test --ratio-only 3 --device 0

Mac dinh dung configs/thresholds_final_aug.json va configs/fusion_final_aug.json (mo hinh pcb_final_aug); doi bang
--thresholds / --fusion-config neu dung pcb_v8s_board. Luu y: val gan nhu khong co box thua (xem train_params.md), nen val
co the khong phan biet duoc hai bo loc; neu vay, ket qua chi mang tinh tham khao va bo loc thich nghi giu o che do tuy chon.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baseline_xor import IMAGE_EXTENSIONS
from crop_utils import class_folder
from eval_pipeline import read_gt
from fusion import box_to_aligned, change_mask, density_evidence, evidence, keep_flags, keep_flags_adaptive, match_cls, prf
from pipeline import XOR_PARAMS, xor_detect

REPO = Path(__file__).resolve().parents[1]
RATIOS = (1.5, 2.0, 3.0, 4.0, 6.0)


def totals_adaptive(records, min_px, min_valid, ratio=None):
    """Cong tp/fp/fn cua moi anh. ratio=None: bo loc hien tai (khong thich nghi); ratio=None va min_px=0: YOLO thuan."""
    tot = np.zeros(3, int)
    for r in records:
        if not len(r["pr"]):
            tot += match_cls(r["gt"], r["gt_cls"], r["pr"], r["pr_cls"])
            continue
        if ratio is None:
            keep = keep_flags(r["n_px"], r["v_frac"], min_px, min_valid)
        else:
            keep = keep_flags_adaptive(r["n_px"], r["v_frac"], r["d_in"], r["d_ring"], min_px, min_valid, ratio)
        tot += match_cls(r["gt"], r["gt_cls"], r["pr"][keep], r["pr_cls"][keep])
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=REPO / "configs" / "board_split.json")
    ap.add_argument("--thresholds", type=Path, default=REPO / "configs" / "thresholds_final_aug.json")
    ap.add_argument("--fusion-config", type=Path, default=REPO / "configs" / "fusion_final_aug.json")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true", help="bat buoc de chay tren test")
    ap.add_argument("--ratio-only", type=float, help="chi danh gia mot gia tri ratio (dung cho test, sau khi da chon tren val)")
    ap.add_argument("--ring", type=int, default=40, help="be rong (px) vong nen quanh box")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "fusion_adaptive")
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        raise SystemExit("Test da duoc dung nhieu lan; chay lai can --allow-test (va nen dung --ratio-only da chon tren val).")

    cfg = json.loads(a.fusion_config.read_text(encoding="utf-8"))
    min_px, pad, min_valid = cfg["min_px"], cfg["pad"], cfg["min_valid"]

    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    names = {int(k): class_folder(v) for k, v in model.names.items()}
    thr_cfg = json.loads(a.thresholds.read_text(encoding="utf-8"))["per_class"]
    thr = np.array([thr_cfg[model.names[i]] for i in sorted(model.names)])

    boards = {str(b) for b in json.loads(a.manifest.read_text(encoding="utf-8"))[a.split]}
    templates = {p.stem: p for p in (a.dataset / "PCB_USED").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    xmls = {p.stem.casefold(): p for p in (a.dataset / "Annotations").rglob("*.xml")}
    images = sorted(p for p in (a.dataset / "images").rglob("*")
                    if p.suffix.lower() in IMAGE_EXTENSIONS and p.stem.split("_", 1)[0] in boards)
    if a.limit:
        images = images[:a.limit]
    if not images:
        raise SystemExit(f"Khong co anh cua cac bo {sorted(boards)} trong {a.dataset / 'images'}")

    records, failed = [], []
    for k, img in enumerate(images):
        gt, gt_names, _ = read_gt(xmls[img.stem.casefold()])
        res = model.predict(source=str(img), imgsz=a.imgsz, conf=float(thr.min()), device=a.device, verbose=False, batch=1)[0]
        xyxy = res.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        cls = res.boxes.cls.cpu().numpy().astype(int)
        conf = res.boxes.conf.cpu().numpy()
        ok = conf >= thr[cls]
        xyxy, cls = xyxy[ok], cls[ok]
        n_px, v_frac = np.zeros(len(xyxy), int), np.zeros(len(xyxy))  # mac dinh: khong xac minh -> giu
        d_in, d_ring = np.zeros(len(xyxy)), np.zeros(len(xyxy))
        try:
            r = xor_detect(templates[img.stem.split("_", 1)[0]], img)
            mask = change_mask(r["xor_raw"], r["valid"], XOR_PARAMS["close"])
            al = box_to_aligned(xyxy, r["H"])
            n_px, v_frac = evidence(al, mask, r["valid"], pad)
            d_in, d_ring = density_evidence(al, mask, r["valid"], pad, a.ring)
        except Exception as e:  # can chinh that bai
            failed.append((img.name, str(e)))
        records.append({"gt": gt, "gt_cls": np.array(gt_names), "pr": xyxy, "pr_cls": np.array([names[c] for c in cls]),
                        "n_px": n_px, "v_frac": v_frac, "d_in": d_in, "d_ring": d_ring})
        if (k + 1) % 10 == 0:
            print(f"{k + 1}/{len(images)}", flush=True)

    rows = [("YOLO thuan", None, totals_adaptive(records, 0, min_valid)),
            (f"loc hien tai (min_px={min_px})", None, totals_adaptive(records, min_px, min_valid))]
    for ratio in ((a.ratio_only,) if a.ratio_only else RATIOS):
        rows.append((f"thich nghi ratio={ratio}", ratio, totals_adaptive(records, min_px, min_valid, ratio)))
    print(f"\nTap {a.split}: {len(images)} anh, can chinh that bai: {len(failed)}")
    print(f"{'phuong phap':<30}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F1':>8}")
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f"{a.split}_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "tp", "fp", "fn", "P", "R", "F1"])
        for label, _, t in rows:
            p, rc, f1 = prf(*t)
            print(f"{label:<30}{t[0]:>6}{t[1]:>6}{t[2]:>6}{p:>8.3f}{rc:>8.3f}{f1:>8.3f}")
            w.writerow([label, *t.tolist(), f"{p:.4f}", f"{rc:.4f}", f"{f1:.4f}"])
    print(f"\nKet qua: {a.out / (a.split + '_sweep.csv')} (khong ghi de configs/ va results/fusion_*.csv)")


if __name__ == "__main__":
    main()
