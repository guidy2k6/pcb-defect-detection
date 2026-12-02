"""So che do Nhanh (toan anh) voi che do Chinh xac (cat o + NMS) cua demo tren cung tap anh, cung nguong conf.

  python tools/eval_tiling.py --data configs/data_board.yaml --weights models/best.pt --split val --device 0
  python tools/eval_tiling.py ... --tile-long 1280 1536 2048        # quet do phan giai cat o (chon tren VAL)

Cach tinh giong tools/eval_fusion.py: khop cung lop, IoU >= 0,5, tham lam theo IoU; P, R, F1 gop moi box.
Them recall theo nhom kich thuoc box (nho = canh dai nhat duoi 30 px o anh goc) de tra loi: "loi nho co bi bo sot nhieu o che do Nhanh khong, va cat o co cuu duoc khong?".
Che do Chinh xac chi duoc giu trong demo neu bang nay cho thay no hon ro (recall box nho cao hon ma khong tang box thua); mac dinh chay tren val.
Test chi chay khi co --allow-test (test da duoc dung nhieu lan, xem configs/train_params.md).
Ket qua: results/tiling_<split>.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SMALL_PX = 60  # mac dinh; canh dai nhat cua box duoi nguong nay (pixel anh goc) la box nho. Chon bang cach xem phan vi in ra (--small-px)
FIELDS = ["mode", "tile_long", "split", "images", "gt", "pred", "tp", "P", "R", "F1", "R_small", "n_small", "R_large", "n_large", "ms_per_image"]


def gt_boxes(img_path: Path, names: dict, shape) -> tuple[np.ndarray, list[str]]:
    """Nhan YOLO (chuan hoa) -> box xyxy pixel va ten lop."""
    from yolo_utils import read_labels
    h, w = shape[:2]
    rows = read_labels(img_path)
    boxes = np.asarray([[(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h] for _, xc, yc, bw, bh in rows], float).reshape(-1, 4)
    return boxes, [names[c] for c, *_ in rows]


def match_same_class(gt, gt_cls, pr, pr_cls, thr=0.5):
    """Tra ve (so TP, mang bool GT nao duoc tim thay). Khop cung lop, tham lam theo IoU giam dan."""
    from demo.service import _iou
    cand = sorted(((_iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pr) if gt_cls[i] == pr_cls[j]), reverse=True)
    used_g, used_p = set(), set()
    for v, i, j in cand:
        if v < thr:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
    found = np.zeros(len(gt), bool)
    found[list(used_g)] = True
    return len(used_g), found


def evaluate(inspector, items, mode: str, conf: float, iou_nms: float, imgsz: int, small_px: float = SMALL_PX):
    """items: [(duong dan anh, ten lop theo id)]. Tra ve dict ket qua."""
    from demo.service import load_image
    tp = pred = gt_n = 0
    small_f, small_n, large_f, large_n, ms = 0, 0, 0, 0, []
    for path, names in items:
        bgr = load_image(path, 1000, 16)
        t = time.perf_counter()
        dets = inspector._yolo_detections(bgr, conf, imgsz, iou_nms, mode)
        ms.append((time.perf_counter() - t) * 1e3)
        gt, gt_cls = gt_boxes(path, names, bgr.shape)
        pr = np.asarray([d.box for d in dets], float).reshape(-1, 4)
        k, found = match_same_class(gt, gt_cls, pr, [d.label for d in dets])
        tp += k
        pred += len(dets)
        gt_n += len(gt)
        longest = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) if len(gt) else np.zeros(0)
        small = longest < small_px
        small_f += int(found[small].sum())
        small_n += int(small.sum())
        large_f += int(found[~small].sum())
        large_n += int((~small).sum())
    p, r = tp / max(pred, 1), tp / max(gt_n, 1)
    return {"images": len(items), "gt": gt_n, "pred": pred, "tp": tp, "P": p, "R": r, "F1": 2 * p * r / max(p + r, 1e-9),
            "R_small": small_f / max(small_n, 1), "n_small": small_n, "R_large": large_f / max(large_n, 1), "n_large": large_n,
            "ms_per_image": float(np.mean(ms)) if ms else 0.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "configs" / "data_board.yaml")
    ap.add_argument("--weights", type=Path, default=REPO / "models" / "best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true", help="bat buoc de chay tren test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.70)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--tile-long", type=int, nargs="+", default=[1536])
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--small-px", type=float, default=SMALL_PX, help="box co canh dai nhat duoi nguong nay (px anh goc) tinh la box nho")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        print("Test da duoc dung nhieu lan; chon che do tren val. Them --allow-test neu that su can.", file=sys.stderr)
        return 2

    from demo.config import Settings
    from demo.service import ModelError, PCBInspector
    from yolo_utils import load_split

    names, images = load_split(a.data, a.split)
    if a.limit:
        images = images[:a.limit]
    items = [(p, names) for p in images]
    s = Settings.from_env()
    s.det_weights, s.device = a.weights, a.device
    insp = PCBInspector(s)
    try:
        _ = insp.detector
    except ModelError as exc:
        print(exc, file=sys.stderr)
        return 3
    insp.warmup()
    from demo.service import load_image
    sizes = np.concatenate([np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) for b, _ in
                            (gt_boxes(p, names, load_image(p, 1000, 16).shape) for p in images)] or [np.zeros(0)])
    if len(sizes):
        q = np.percentile(sizes, [0, 10, 25, 50, 75, 100])
        print("Canh dai nhat cua box nhan (px anh goc): min %.0f | p10 %.0f | p25 %.0f | trung vi %.0f | p75 %.0f | max %.0f  (nguong nho = %.0f)" % (*q, a.small_px))
    rows = []
    for mode, longs in (("fast", [0]), ("accurate", a.tile_long)):
        for tl in longs:
            if mode == "accurate":
                s.tile_long = tl
            print(f"{mode} tile_long={tl or '-'} ...", flush=True)
            rows.append({"mode": mode, "tile_long": tl, "split": a.split, **evaluate(insp, items, mode, a.conf, a.iou, a.imgsz, a.small_px)})
    out = a.out or REPO / "results" / f"tiling_{a.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nDa ghi {out}")
    for r in rows:
        print(f"{r['mode']:9s} tile_long={r['tile_long']:<5} P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f} | R(nho, n={r['n_small']}) {r['R_small']:.3f} "
              f"R(lon, n={r['n_large']}) {r['R_large']:.3f} | {r['ms_per_image']:.0f} ms/anh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
