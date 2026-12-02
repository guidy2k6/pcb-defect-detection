"""Do toc do tung buoc cua demo tren may nhom, ghi results/speed.csv va results/speed_env.json.

Do dung PCBInspector cua demo (cung duong chay voi giao dien), nen so do la thoi gian that cua demo, khong phai chi so
`ms_per_image` cua tools/eval.py (so do la trung binh cua Ultralytics val, batch 8, khong gom doc anh va ve ket qua).

Cac phuong phap:
  yolo_fast      toan anh mot lan (imgsz 1024): doc anh, thu nho INTER_AREA, suy luan, NMS, ve ket qua
  yolo_accurate  cat o chong lap + NMS theo lop
  xor_route      can chinh SIFT + XOR + phan loai (duong theo bai bao [1]); can anh mau cung bo
  fusion         YOLO + loc XOR; can anh mau cung bo

Chay (tu thu muc goc repo), GPU roi CPU:
  python tools/benchmark_speed.py --devices 0 cpu --repeats 10
Chi mot thiet bi / it lan de thu nhanh:
  python tools/benchmark_speed.py --devices cpu --repeats 3 --methods yolo_fast

Lan chay dau tien cua moi (thiet bi, phuong phap) la khoi dong (`--warmup`, mac dinh 3 lan) va khong tinh vao ket qua.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

METHODS = ("yolo_fast", "yolo_accurate", "xor_route", "fusion")
FIELDS = ["device", "method", "image", "step", "n", "median_ms", "mean_ms", "p95_ms", "min_ms", "max_ms"]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def percentile(values: list[float], q: float) -> float:
    """Phan vi theo noi suy tuyen tinh (q trong [0, 100])."""
    v = sorted(values)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def summarise(samples: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """{buoc: [ms, ...]} -> {buoc: {n, median_ms, mean_ms, p95_ms, min_ms, max_ms}}."""
    return {step: {"n": len(v), "median_ms": statistics.median(v), "mean_ms": statistics.fmean(v), "p95_ms": percentile(v, 95),
                   "min_ms": min(v), "max_ms": max(v)} for step, v in samples.items() if v}


def find_images(directory: Path) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """Anh loi (moi anh tru template_*) va cap (anh loi, anh mau cung bo). Ten nhu demo/examples: 08_short_01.jpg, template_08.jpg(.JPG)."""
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXT and "copy" not in p.stem.lower())
    templates = {p.stem.split("_", 1)[1].split(".")[0]: p for p in files if p.stem.lower().startswith("template_")}
    defects = [p for p in files if not p.stem.lower().startswith("template_")]
    pairs = [(d, templates[d.stem.split("_", 1)[0]]) for d in defects if d.stem.split("_", 1)[0] in templates]
    return defects, pairs


def run_once(inspector, method: str, defect: Path, template: Path | None):
    """Chay mot lan va tra ve dict {buoc: ms}. Cac buoc lay tu Analysis.timings_ms cua demo."""
    if method == "yolo_fast":
        a = inspector.detect(defect, mode="fast")
    elif method == "yolo_accurate":
        a = inspector.detect(defect, mode="accurate")
    elif method == "xor_route":
        a = inspector.xor_inspect(defect, template)
    elif method == "fusion":
        a = inspector.fusion_check(defect, template)
    else:
        raise ValueError(method)
    return dict(a.timings_ms)


def bench_method(inspector, method: str, items, repeats: int, warmup: int, clock=time.perf_counter) -> list[dict]:
    """items: [(defect, template|None)]. Tra ve cac dong CSV (tung anh va gop tat ca anh = 'ALL')."""
    rows, pooled = [], {}
    for defect, template in items:
        for _ in range(warmup):
            run_once(inspector, method, defect, template)
        samples: dict[str, list[float]] = {}
        for _ in range(repeats):
            for step, ms in run_once(inspector, method, defect, template).items():
                samples.setdefault(step, []).append(float(ms))
                pooled.setdefault(step, []).append(float(ms))
        for step, st in summarise(samples).items():
            rows.append({"method": method, "image": defect.name, "step": step, **st})
    for step, st in summarise(pooled).items():
        rows.append({"method": method, "image": "ALL", "step": step, **st})
    return rows


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            out = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=10).stdout.split("\n")
            names = [x.strip() for x in out if x.strip() and x.strip().lower() != "name"]
            if names:
                return names[0]
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def environment(devices, settings, det_sha) -> dict:
    env = {"date": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(), "os": platform.platform(),
           "cpu": cpu_name(), "devices": list(devices), "imgsz": settings.imgsz, "tile_long": settings.tile_long, "conf": settings.default_conf,
           "fp16_on_gpu": settings.half, "detector_sha256_12": det_sha}
    for pkg in ("torch", "ultralytics", "cv2", "numpy"):
        try:
            env[pkg] = __import__(pkg).__version__
        except Exception:  # noqa: BLE001
            env[pkg] = None
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    try:
        env["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        env["git_commit"] = None
    return env


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.2f}" if isinstance(r[k], float) else r[k]) for k in FIELDS})


def markdown_table(rows: list[dict]) -> str:
    """Bang 'ALL' (gop moi anh) de dan vao bao cao: moi dong mot (thiet bi, phuong phap), cot = tung buoc (trung vi, ms) va tong."""
    out = ["| Thiet bi | Phuong phap | Tung buoc (trung vi, ms) | Tong trung vi | Tong p95 |", "|---|---|---|---:|---:|"]
    keys = sorted({(r["device"], r["method"]) for r in rows})
    for dev, m in keys:
        sub = [r for r in rows if r["device"] == dev and r["method"] == m and r["image"] == "ALL"]
        steps = ", ".join(f"{r['step']} {r['median_ms']:.0f}" for r in sub if r["step"] != "total")
        tot = next((r for r in sub if r["step"] == "total"), None)
        if tot:
            out.append(f"| {dev} | {m} | {steps} | {tot['median_ms']:.0f} | {tot['p95_ms']:.0f} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det-weights", type=Path, default=REPO / "models" / "best.pt")
    ap.add_argument("--cls-weights", type=Path, default=REPO / "models" / "best_cls.pt")
    ap.add_argument("--images", type=Path, default=REPO / "demo" / "examples", help="thu muc anh (kieu demo/examples)")
    ap.add_argument("--devices", nargs="+", default=["auto"], help="vd: 0 cpu (GPU truoc, CPU sau)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-images", type=int, default=0, help="gioi han so anh (0 = tat ca)")
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "speed.csv")
    a = ap.parse_args(argv)

    from demo.config import Settings
    from demo.service import ModelError, PCBInspector

    defects, pairs = find_images(a.images)
    if a.max_images:
        defects, pairs = defects[:a.max_images], pairs[:a.max_images]
    if not defects:
        print(f"Khong co anh trong {a.images}", file=sys.stderr)
        return 2

    rows, devices_done, det_sha, settings = [], [], None, None
    for dev in a.devices:
        s = Settings.from_env()
        s.det_weights, s.cls_weights, s.device, s.half = a.det_weights, a.cls_weights, dev, not a.no_half
        insp = PCBInspector(s)
        settings = s
        if dev != "cpu" and insp.device == "cpu":
            print(f"[bo qua] thiet bi {dev}: khong co CUDA", file=sys.stderr)
            continue
        label = "cpu" if insp.device == "cpu" else f"cuda:{insp.device}"
        try:
            _ = insp.detector
            det_sha = insp.info()["detector"]["sha256_12"]
        except ModelError as exc:
            print(f"Loi mo hinh: {exc}", file=sys.stderr)
            return 3
        for m in a.methods:
            items = [(d, None) for d in defects] if m.startswith("yolo") else pairs
            if not items:
                print(f"[bo qua] {m}: khong co cap (anh loi, template_<bo>) trong {a.images}", file=sys.stderr)
                continue
            if m in ("xor_route",) and not insp.has_classifier():
                print(f"[bo qua] {m}: khong co {a.cls_weights}", file=sys.stderr)
                continue
            print(f"[{label}] {m}: {len(items)} anh x {a.repeats} lan (+{a.warmup} khoi dong moi anh)", flush=True)
            for r in bench_method(insp, m, items, a.repeats, a.warmup):
                rows.append({"device": label, **r})
        devices_done.append(label)

    if not rows:
        print("Khong do duoc gi.", file=sys.stderr)
        return 4
    write_csv(a.out, rows)
    env_path = a.out.with_name("speed_env.json")
    env_path.write_text(json.dumps(environment(devices_done, settings, det_sha), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDa ghi {a.out} va {env_path}\n")
    print(markdown_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
