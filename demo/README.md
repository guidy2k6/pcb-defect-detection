# Demo: PCB defect inspection

Gradio app with three analyses and a model card.

| Tab | Input | Method |
|---|---|---|
| 1. Phát hiện nhanh | one image | YOLOv8s detector (imgsz 1024) |
| 2. Đối chiếu ảnh mẫu | image + defect-free image of the same board | SIFT alignment, XOR, crop classifier (the paper's route) |
| 3. Đối chiếu hai hướng | image + template | both of the above, boxes matched at IoU ≥ 0.1 (green: both, blue: YOLO only, orange: XOR only) |
| Thông tin mô hình | - | weight file hashes, versions, measured test results, known limits |

Every analysis returns the annotated image, a summary, a per-region table, close-up crops, and a CSV and JSON download (the JSON records
parameters, timings, device and weight hashes).

## Run
```bash
pip install -r requirements.txt
python demo/app.py                    # http://127.0.0.1:7860
python demo/app.py --device cpu       # recommended on a laptop GPU with 6 GB or less
python demo/app.py --host 0.0.0.0 --auth team:secret
```
Weights go in `models/`: `best.pt` (detector, required) and `best_cls.pt` (classifier, needed for tabs 2 and 3). Both must have been
patched with `tools/fix_class_names.py` (see `configs/train_params.md`, entry 03/11/2026).

| Setting | Flag | Environment variable | Default |
|---|---|---|---|
| detector weights | `--det-weights` | `PCB_DET_WEIGHTS` | `models/best.pt` |
| classifier weights | `--cls-weights` | `PCB_CLS_WEIGHTS` | `models/best_cls.pt` |
| device | `--device` | `PCB_DEVICE` | `auto` |
| default confidence | `--conf` | `PCB_CONF` | 0.25 (best recall on val, see report section 6.5) |
| per-class confidence | `--class-thresholds` | `PCB_CLASS_THRESHOLDS` | `configs/thresholds.json`, matching the shipped `models/best.pt` = `pcb_v8s_board` (`off` = one common threshold) |
| adaptive XOR filter (tab 4, experimental) | `--xor-adaptive` | `PCB_XOR_ADAPTIVE`, `PCB_XOR_RATIO` (3.0), `PCB_XOR_RING` (40) | off |
| host / port | `--host` `--port` | `PCB_HOST` `PCB_PORT` | `127.0.0.1` / `7860` |
| basic auth | `--auth user:pass` | `PCB_AUTH` | off |
| upload limit | - | `PCB_MAX_UPLOAD_MB` | 30 |

**Per-class thresholds.** The numbers in the report use a confidence threshold chosen per class on val (see `configs/thresholds.json` for `pcb_v8s_board` and `configs/thresholds_final_aug.json` for `pcb_final_aug`). The demo applies the same file: a box is kept if its score is at least `max(slider, class threshold)`, so the slider is a common floor (the default 0.25 gives exactly the per-class values; raising it tightens every class). The file **must match the weights in use**: `configs/thresholds_final_aug.json` for `pcb_final_aug`, `configs/thresholds.json` for `pcb_v8s_board` (pass it with `--class-thresholds`, or `off`). If you replace `models/best.pt` with the `pcb_final_aug` weights, also pass `--class-thresholds configs/thresholds_final_aug.json`.

**Adaptive XOR filter (experimental, off by default).** The filter evaluated in the report keeps a box when the aligned change mask has at least `min_px` changed pixels inside it. On blurred, tilted or differently lit photos the mask is noisy everywhere, so almost every box passes. With `--xor-adaptive` a box must also stand out: its change density must be at least `ratio` times the density in a ring around it. This rule has been unit-tested on synthetic boards but **not tuned or measured on real data**; compare it with `python tools/eval_fusion_adaptive.py --dataset PCB_DATASET --weights models/best.pt --split val` before relying on it. Tab 4 always shows the overall change density of the mask as information.

## Modes, speed and image quality (tab 1)
- **Nhanh**: image shrunk to long side 1024 with `INTER_AREA` (the same way val/test images are loaded when evaluating), one pass.
- **Chính xác**: image shrunk to long side `PCB_TILE_LONG` (1536), cut into 1024 px tiles with 25 % overlap, boxes touching an inner tile edge dropped, merged by per-class NMS. Measured on val (`tools/eval_tiling.py`): **worse** than Nhanh (F1 0.81–0.91 vs 0.972) and 2–4x slower, so it is kept only as an experiment.
- FP16 on GPU (`PCB_HALF=0` / `--no-half` to disable), a dummy-image warm-up at start (`--no-warmup` to skip), per-step timings shown under each result.
- **Blur warning**: variance of the Laplacian of the image shrunk to long side 1024. Sharp board photos give about 230; Gaussian σ=2 about 35–70, σ=5 about 4–12 (measured on 4 photos of 2 boards). Below `PCB_BLUR_WARN` (100) a notice is shown, below `PCB_BLUR_BAD` (30) a strong one. Texture dependent: a warning, not a quality metric.
- `demo/samples/` (made by `tools/make_demo_samples.py`) holds a normal image per class plus rotated, tilted and blurred variants; they appear as clickable examples and pair with the templates in `demo/examples/`.

## Safeguards
- **Class-name guard.** Detector weights that still carry the old permuted names are refused with the command that fixes them.
- **Classifier self-check.** On start the demo classifies the reference crops in `demo/assets/canary/` and shows a red banner if most are wrong
  (an unpatched `best_cls.pt` does this, and a names check cannot see it). Create the crops once with
  `python tools/make_canary.py --split val` and commit them (12 small PNGs).
- **Input validation.** Type, size, decodability and minimum size are checked; non-ASCII file names are handled.
- **GPU out-of-memory** falls back to CPU once and says so in the result.
- **Alignment failures** (wrong template, no common features, implausible homography) give a message instead of a stack trace.
- Binding to a non-local host without `--auth` logs a warning.

## Example images
Put a few test-board images in `demo/examples/` named like the dataset (`08_short_01.jpg`) plus `template_08.jpg` (the board's file from
`PCB_USED`). They appear as clickable examples; defects pair automatically with the template of the same board number.

## Tests
```bash
python -m pytest -q tests      # fake models: needs numpy, opencv, pytest, pyyaml (gradio optional); no weights, no GPU
```
Covers input validation, name guards, sorting and exports, OOM fallback, the template route on a synthetic board, the cross-check and the
classifier self-check.

## Docker (CPU)
See the header of `Dockerfile`. Weights are mounted, not baked into the image.

## Limits
Research and teaching tool, not a production inspection system. Measured results and known limits are on the *Thông tin mô hình* tab.
The cross-check rule (tab 3) is illustrative and has not been evaluated as a method of its own. Tab 4 (YOLO + XOR filter, `tools/fusion.py`) is the evaluated fusion: results are in `results/fusion_test.csv` and the model-info tab.