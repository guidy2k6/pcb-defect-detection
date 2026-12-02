"""Runtime configuration for the demo.

Every value can be set with an environment variable (PCB_*) and is overridable from the command line in demo/app.py.
Nothing here imports torch or ultralytics, so it is cheap to import and easy to test.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Class ids in the YOLO label files follow alphabetical order. These are the names the detector weights must carry.
DETECTOR_CLASSES = {0: "Missing Hole", 1: "Mouse Bite", 2: "Open Circuit", 3: "Short", 4: "Spur", 5: "Spurious Copper"}
# Names that older detector weights carried before tools/fix_class_names.py patched them (a known permutation bug).
STALE_DETECTOR_CLASSES = {0: "Mouse Bite", 1: "Spur", 2: "Missing Hole", 3: "Short", 4: "Open Circuit", 5: "Spurious Copper"}
CLASS_DISPLAY = tuple(DETECTOR_CLASSES.values())

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    det_weights: Path = REPO / "models" / "best.pt"
    cls_weights: Path = REPO / "models" / "best_cls.pt"
    device: str = "auto"  # auto | cpu | 0 | cuda:0
    imgsz: int = 1024  # the size the detector was trained and evaluated at
    # Ngưỡng tin cậy riêng từng lớp (chọn trên val bằng tools/select_thresholds.py). Phải khớp với trọng số đang dùng:
    # configs/thresholds_final_aug.json cho pcb_final_aug, configs/thresholds.json cho pcb_v8s_board. None = một ngưỡng chung.
    class_thresholds_path: Path | None = REPO / "configs" / "thresholds.json"
    # TUỲ CHỌN, mặc định tắt (bộ lọc đã đo trong báo cáo là bản không thích nghi): chỉ giữ box nổi hẳn so với nền XOR quanh nó.
    xor_adaptive: bool = False
    xor_adaptive_ratio: float = 3.0
    xor_adaptive_ring: int = 40
    default_conf: float = 0.25  # chọn trên val: recall cao nhất, tổng box sai + bỏ sót thấp nhất (báo cáo mục 6.5)
    iou_nms: float = 0.70
    half: bool = True  # FP16 on GPU (ignored on CPU). Tắt bằng PCB_HALF=0 nếu kết quả khác bản FP32.
    warmup: bool = True  # chạy một ảnh giả lúc khởi động để lần phân tích đầu không phải trả giá khởi tạo CUDA
    mode: str = "fast"  # fast = toàn ảnh một lần; accurate = cắt ô có chồng lấp rồi NMS
    tile_long: int = 1536  # chế độ accurate: thu ảnh về cạnh dài này rồi cắt ô (fast ≈ cạnh dài 1024)
    tile_size: int = 1024  # cạnh ô cắt, cũng là imgsz khi suy luận từng ô
    tile_overlap: float = 0.25  # tỉ lệ chồng lấp giữa hai ô liền kề, phải lớn hơn lỗi lớn nhất (khoảng 100 px)
    tile_batch: int = 4  # số ô đưa vào mô hình mỗi lần (giữ thấp cho GPU 6 GB)
    blur_warn: float = 100.0  # phương sai Laplacian (ảnh thu về cạnh dài 1024) dưới mức này: cảnh báo mờ
    blur_bad: float = 30.0  # dưới mức này: mờ nặng
    max_upload_mb: int = 30
    min_side_px: int = 256
    max_display_side: int = 1600  # annotated images are downscaled to this for the browser
    results_dir: Path = REPO / "results"
    examples_dir: Path = REPO / "demo" / "examples"
    samples_dir: Path = REPO / "demo" / "samples"  # ảnh trình diễn: thường, xoay, nghiêng, mờ (tools/make_demo_samples.py)
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False
    auth: tuple[str, str] | None = None  # (user, password)
    title: str = "Kiểm tra lỗi bảng mạch in (PCB)"

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.det_weights = Path(_env("PCB_DET_WEIGHTS", str(s.det_weights)))
        s.cls_weights = Path(_env("PCB_CLS_WEIGHTS", str(s.cls_weights)))
        s.device = _env("PCB_DEVICE", s.device)
        s.imgsz = _env_int("PCB_IMGSZ", s.imgsz)
        s.default_conf = _env_float("PCB_CONF", s.default_conf)
        s.xor_adaptive = _env("PCB_XOR_ADAPTIVE", "0") in ("1", "true", "True")
        s.xor_adaptive_ratio = _env_float("PCB_XOR_RATIO", s.xor_adaptive_ratio)
        s.xor_adaptive_ring = _env_int("PCB_XOR_RING", s.xor_adaptive_ring)
        ct = _env("PCB_CLASS_THRESHOLDS")
        if ct is not None:
            s.class_thresholds_path = None if ct.lower() in ("off", "none", "0") else Path(ct)
        s.half = _env("PCB_HALF", "1") not in ("0", "false", "False")
        s.warmup = _env("PCB_WARMUP", "1") not in ("0", "false", "False")
        s.mode = _env("PCB_MODE", s.mode) if _env("PCB_MODE", s.mode) in ("fast", "accurate") else s.mode
        s.tile_long = _env_int("PCB_TILE_LONG", s.tile_long)
        s.blur_warn = _env_float("PCB_BLUR_WARN", s.blur_warn)
        s.blur_bad = _env_float("PCB_BLUR_BAD", s.blur_bad)
        s.max_upload_mb = _env_int("PCB_MAX_UPLOAD_MB", s.max_upload_mb)
        s.host = _env("PCB_HOST", s.host)
        s.port = _env_int("PCB_PORT", s.port)
        s.share = _env("PCB_SHARE", "0") in ("1", "true", "True")
        credentials = _env("PCB_AUTH")  # "user:password"
        if credentials and ":" in credentials:
            user, _, password = credentials.partition(":")
            s.auth = (user, password)
        return s
