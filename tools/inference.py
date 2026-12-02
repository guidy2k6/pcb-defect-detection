"""Suy luan hang loat: moi anh trong --data_dir -> anh co khung trong --save_dir va mot file detections.csv.

Dung lai PCBInspector cua demo (cung tien xu ly, cung nguong, cung ket qua voi demo/app.py), khong can Gradio.
Chay tu thu muc goc repo:
    python tools/inference.py --data_dir input --save_dir output --conf 0.25
    python tools/inference.py --data_dir input --save_dir output --weights models/best.pt --device cpu
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.config import IMAGE_EXTENSIONS, Settings  # noqa: E402
from demo.service import InputError, ModelError, PCBInspector  # noqa: E402


def list_images(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def run(data_dir: Path, save_dir: Path, conf: float | None, weights: Path | None, device: str | None,
        inspector: PCBInspector | None = None) -> tuple[int, int]:
    """Tra ve (so anh xu ly duoc, tong so box). Anh loi (hong, qua nho...) bi bo qua va in ra stderr."""
    images = list_images(data_dir)
    if not images:
        raise SystemExit(f"Khong co anh nao ({', '.join(IMAGE_EXTENSIONS)}) trong {data_dir}")
    if inspector is None:
        s = Settings.from_env()
        if weights:
            s.det_weights = weights
        if device:
            s.device = device
        inspector = PCBInspector(s)
    save_dir.mkdir(parents=True, exist_ok=True)
    done = total = 0
    with open(save_dir / "detections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "score", "x1", "y1", "x2", "y2"])
        for p in images:
            rel = p.relative_to(data_dir)
            try:
                a = inspector.detect(p, conf=conf)
            except InputError as exc:
                print(f"[bo qua] {rel}: {exc}", file=sys.stderr)
                continue
            out = save_dir / rel.with_suffix(".jpg")
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), cv2.cvtColor(a.annotated, cv2.COLOR_RGB2BGR))
            for d in a.detections:
                w.writerow([str(rel), d.label, f"{d.score:.4f}", *(f"{v:.1f}" for v in d.box)])
            done += 1
            total += len(a.detections)
            print(f"{rel}: {len(a.detections)} loi")
    return done, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, type=Path, help="thu muc anh dau vao (tim de quy)")
    ap.add_argument("--save_dir", required=True, type=Path, help="thu muc ghi anh ket qua va detections.csv")
    ap.add_argument("--conf", type=float, default=None, help="nguong tin cay (mac dinh: PCB_CONF hoac 0.25)")
    ap.add_argument("--weights", type=Path, default=None, help="trong so detector (mac dinh: models/best.pt)")
    ap.add_argument("--device", default=None, help="auto | cpu | 0 (mac dinh: PCB_DEVICE hoac auto)")
    a = ap.parse_args(argv)
    if not a.data_dir.is_dir():
        raise SystemExit(f"Khong thay thu muc {a.data_dir}")
    try:
        done, total = run(a.data_dir, a.save_dir, a.conf, a.weights, a.device)
    except ModelError as exc:
        raise SystemExit(str(exc))
    print(f"Xong: {done} anh, {total} loi -> {a.save_dir}")


if __name__ == "__main__":
    main()
