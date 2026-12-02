"""Tao demo/samples/: moi lop loi mot anh thuong (bo test 08/12) + anh xoay, nghieng, mo de trinh dien demo.

  python tools/make_demo_samples.py --dataset PCB_DATASET        # du 6 lop (khuyen dung)
  python tools/make_demo_samples.py                              # chi dung demo/examples (thieu Mouse Bite va Spur)

Anh bien the lam tu mot anh goc (mac dinh lop `short`) bang tools/perturb.py, cung phep bien doi voi bo test chiu nhieu,
ap dung o do phan giai goc roi luu JPEG. Khong chon anh tu train/val de demo khong tinh diem tren anh da huan luyen.
Ghi demo/samples/samples.csv (tep, anh nguon, bien doi, lop ky vong). Anh mau `template_<bo>` cua cac bo test duoc dung chung voi demo/examples.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import perturb  # noqa: E402

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
VARIANTS = {"rot15": "xoay 15 độ", "tilt15": "nghiêng (phối cảnh) 15%", "blur_s3": "mờ Gaussian σ=3", "blur_s5": "mờ Gaussian σ=5", "motion15": "mờ chuyển động 15 px"}
NAME = re.compile(r"^(\d+)_(.+?)_(\d+)(?: .*)?$")  # 08_open_circuit_04  (bo qua duoi ' - Copy')
EXT = (".jpg", ".jpeg", ".png")


def test_boards(manifest: Path) -> list[str]:
    return list(json.loads(manifest.read_text(encoding="utf-8"))["test"])


def scan(directory: Path, boards: list[str]) -> dict[str, Path]:
    """{lop: duong dan anh dau tien (theo ten) cua cac bo test}. Bo qua ban sao ('Copy') va thu muc rotation cua bo goc."""
    found: dict[str, Path] = {}
    for p in sorted(directory.rglob("*")):
        if p.suffix.lower() not in EXT or "copy" in p.stem.lower() or "rotation" in [x.lower() for x in p.parts]:
            continue
        m = NAME.match(p.stem)
        if m and m.group(1) in boards and m.group(2).lower() in CLASSES:
            found.setdefault(m.group(2).lower(), p)
    return found


def read(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Khong doc duoc {path}")
    return img


def write_jpg(path: Path, img: np.ndarray, quality: int) -> None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    buf.tofile(str(path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, help="thu muc PCB_DATASET (images/<lop>/<bo>_<lop>_<so>.jpg)")
    ap.add_argument("--examples", type=Path, default=REPO / "demo" / "examples")
    ap.add_argument("--manifest", type=Path, default=REPO / "configs" / "board_split.json")
    ap.add_argument("--out", type=Path, default=REPO / "demo" / "samples")
    ap.add_argument("--base-class", default="short", choices=CLASSES, help="lop dung lam anh goc cho cac ban xoay, nghieng, mo")
    ap.add_argument("--quality", type=int, default=88)
    a = ap.parse_args(argv)

    boards = test_boards(a.manifest)
    sources = scan(a.examples, boards) if a.examples.is_dir() else {}
    if a.dataset:
        sources = {**sources, **scan(a.dataset, boards)}  # dataset day du ghi de ban trong examples
    if not sources:
        print("Khong tim thay anh cua bo test (08, 12).", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cls in CLASSES:
        if cls not in sources:
            continue
        src = sources[cls]
        img = read(src)
        name = f"{src.stem.split('_')[0]}_{cls}.jpg"
        write_jpg(a.out / name, img, a.quality)
        rows.append([name, src.name, "clean", "ảnh thường", cls])
    base_cls = a.base_class if a.base_class in sources else next(iter(sources))
    src = sources[base_cls]
    img = read(src)
    h, w = img.shape[:2]
    dummy = np.array([[w * 0.45, h * 0.45, w * 0.55, h * 0.55]], float)  # perturb.apply can it nhat mot box de tinh do khit
    for key, desc in VARIANTS.items():
        out_img, *_ = perturb.apply(key, img, dummy)
        name = f"{src.stem.split('_')[0]}_{base_cls}_{key}.jpg"
        write_jpg(a.out / name, out_img, a.quality)
        rows.append([name, src.name, key, desc, base_cls])

    with open(a.out / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["file", "source", "perturbation", "description", "expected_class"])
        wr.writerows(rows)
    missing = [c for c in CLASSES if c not in sources]
    print(f"Da tao {len(rows)} anh trong {a.out}")
    if missing:
        print("THIEU lop (chay lai voi --dataset PCB_DATASET): " + ", ".join(missing), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
