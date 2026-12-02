"""Doc results/speed.csv (+ speed_env.json) va sinh bang LaTeX cho bao cao va slide.

  python tools/make_speed_table.py
Dau ra: reports/paper/bang_tocdo.tex (day du tung buoc) va reports/slide/bang_tocdo.tex (gon: tong trung vi, p95).
Neu chua co results/speed.csv thi bao loi, khong tao bang (bao cao/slide se in dong chu do nhac chay tools/benchmark_speed.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEP_VI = {"decode": "đọc ảnh", "preprocess": "tiền xử lý", "inference": "suy luận", "postprocess": "hậu xử lý", "render": "vẽ",
           "blur_check": "độ nét", "yolo": "YOLO", "align_xor": "căn chỉnh+XOR", "classify": "phân loại", "xor_classify": "XOR+phân loại",
           "xor_verify": "xác minh XOR"}
METHOD_VI = {"yolo_fast": "YOLO, chế độ Nhanh", "yolo_accurate": "YOLO, chế độ Chính xác", "xor_route": "SIFT + XOR + phân loại",
             "fusion": "YOLO + lọc XOR"}


def tex(s: str) -> str:
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n", "median_ms", "mean_ms", "p95_ms", "min_ms", "max_ms"):
            r[k] = float(r[k])
    return [r for r in rows if r["image"] == "ALL"]


def env_line(env: dict) -> str:
    bits = []
    if env.get("gpu"):
        bits.append(f"GPU {env['gpu']}")
    if env.get("cpu"):
        bits.append(f"CPU {env['cpu']}")
    if env.get("torch"):
        bits.append(f"torch {env['torch']}")
    return tex(", ".join(bits))


def build(rows: list[dict], env: dict, compact: bool) -> str:
    keys = []
    for r in rows:
        k = (r["device"], r["method"])
        if k not in keys:
            keys.append(k)
    n_runs = max((r["n"] for r in rows), default=0)
    body = []
    for dev, m in keys:
        sub = [r for r in rows if (r["device"], r["method"]) == (dev, m)]
        tot = next((r for r in sub if r["step"] == "total"), None)
        if tot is None:
            continue
        steps = "; ".join(f"{STEP_VI.get(r['step'], r['step'])} {r['median_ms']:.0f}" for r in sub if r["step"] not in ("total", "tiles"))
        label = tex(METHOD_VI.get(m, m))
        if compact:
            body.append(f"{tex(dev)} & {label} & {tot['median_ms']:.0f} & {tot['p95_ms']:.0f} \\\\")
        else:
            body.append(f"{tex(dev)} & {label} & {steps} & {tot['median_ms']:.0f} & {tot['p95_ms']:.0f} \\\\")
    if compact:
        spec, head = "ll|rr", r"\textbf{Thiết bị} & \textbf{Phương pháp} & \textbf{Tổng, trung vị (ms)} & \textbf{p95 (ms)} \\ \midrule"
    else:
        spec = "ll>{\\raggedright\\arraybackslash}p{5.2cm}|rr"
        head = r"\textbf{Thiết bị} & \textbf{Phương pháp} & \textbf{Từng bước, trung vị (ms)} & \textbf{Tổng (ms)} & \textbf{p95 (ms)} \\ \midrule"
    cap = (f"Thời gian xử lý một ảnh của demo (\\texttt{{results/speed.csv}}, gộp mọi ảnh, {int(n_runs)} lần đo mỗi bước, đã khởi động). "
           f"{env_line(env)}.")
    if compact:  # slide: không caption dài (môi trường GPU/CPU ghi ở chú thích dưới bảng), chữ nhỏ, hàng sát
        cap_note = f"\\par\\vspace{{2pt}}{{\\tiny \\texttt{{results/speed.csv}}, trung vị {int(n_runs)} lần đo mỗi bước, đã khởi động. {env_line(env)}.}}"
        lines = ["\\begin{center}", "\\scriptsize", "\\renewcommand{\\arraystretch}{1.05}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head, *body, "\\bottomrule", "\\end{tabular}", cap_note, "\\end{center}"]
        return "\n".join(lines) + "\n"
    lines = ["\\begin{table}[H]", "\\centering", "\\small", f"\\caption{{{cap}}}\\label{{tab:tocdo}}",
             f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head, *body, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=REPO / "results" / "speed.csv")
    ap.add_argument("--paper", type=Path, default=REPO / "reports" / "paper" / "bang_tocdo.tex")
    ap.add_argument("--slide", type=Path, default=REPO / "reports" / "slide" / "bang_tocdo.tex")
    a = ap.parse_args(argv)
    if not a.csv.is_file():
        print(f"Chưa có {a.csv}: chạy python tools/benchmark_speed.py trước.", file=sys.stderr)
        return 2
    rows = load(a.csv)
    env_path = a.csv.with_name("speed_env.json")
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.is_file() else {}
    for path, compact in ((a.paper, False), (a.slide, True)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(build(rows, env, compact), encoding="utf-8")
        print("Đã ghi", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())