![Python](https://img.shields.io/badge/Python-3.14.6-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white)
![VS Code](https://img.shields.io/badge/VS%20Code-Editor-007ACC?logo=visualstudiocode&logoColor=white)

# PCB-Defect-Detection

Đồ án môn Thị giác máy tính (nhóm 39): phát hiện lỗi trên bảng mạch in (PCB) bằng YOLOv8s, kết hợp đối chiếu với ảnh mẫu không lỗi (căn chỉnh SIFT + XOR) để loại bớt box dương tính giả.

## Cơ sở

Dự án dựa trên bài báo [A PCB Dataset for Defects Detection and Classification](https://arxiv.org/abs/1901.08204) (Huang và Wei, arXiv:1901.08204; [bản trên Hugging Face](https://huggingface.co/papers/1901.08204)). Chúng tôi dùng bộ dữ liệu của bài báo và làm theo hướng đối chiếu ảnh mẫu (SIFT, XOR, phân loại vùng lỗi), đồng thời thêm hướng phát hiện trực tiếp bằng YOLOv8s, chia dữ liệu theo bo mạch, kiểm tra độ bền (xoay, nghiêng, mờ, tối) và kết hợp hai hướng (fusion). Xin cảm ơn các tác giả đã công bố dữ liệu và phương pháp.

## Dữ liệu

Nguồn: bộ **PKU Market PCB** do Huang và Wei (Đại học Bắc Kinh, Thâm Quyến) công bố cùng bài báo trên. Bộ gốc gồm 1386 ảnh: 693 ảnh đúng hướng và 693 ảnh đã xoay (không dùng). Link tải (Baidu Netdisk): [https://pan.baidu.com/s/1eAxDF4txpgMInxbmNDX0Zw](https://pan.baidu.com/s/1eAxDF4txpgMInxbmNDX0Zw), mã trích xuất `a6rh`. Điều kiện sử dụng và giấy phép xem ở nguồn gốc.

Thư mục sau khi giải nén gồm `images/` và `Annotations/` (mỗi thư mục có một thư mục con cho mỗi loại lỗi), `PCB_USED/` (10 ảnh mẫu không lỗi, mỗi bo một ảnh) và `rotation/`.

Thống kê phần dùng trong đồ án (`results/data_audit.csv`): **693 ảnh, 2953 box, 10 bo, 6 lớp**.

### Chia tập (theo bo)

Ảnh của cùng một bo không bao giờ nằm ở hai tập khác nhau, để val và test là các bo mà mô hình chưa từng thấy. Chia 6/2/2 theo bo (`configs/board_split.json`):

| Tập | Bo | Số ảnh | Số box |
|---|---|---:|---:|
| train | 01, 04, 05, 06, 09, 10 | 453 | 1749 |
| val | 07, 11 | 120 | 603 |
| test | 08, 12 | 120 | 601 |

Mọi lớp đều có mặt ở cả ba tập. Chia ngẫu nhiên theo ảnh (`pcb_v8n_random`, `pcb_v8s`) chỉ dùng để so sánh, vì cùng một bo xuất hiện ở cả train và val.

## Tính năng

- Phát hiện lỗi PCB bằng YOLOv8s, chia train/val/test theo bo
- Sáu lớp lỗi, khung bao và độ tin cậy cho từng lỗi
- Hướng đối chiếu ảnh mẫu theo bài báo: căn chỉnh SIFT, XOR, khoanh vùng, phân loại vùng lỗi
- Kết hợp hai hướng (YOLO + XOR) để loại box sai
- Đánh giá độ bền với ảnh xoay, nghiêng, mờ, tối
- Demo Gradio và công cụ suy luận dòng lệnh (`tools/inference.py`)

## Các lớp lỗi

| Mã | Lớp |
|---:|---|
| 0 | Missing Hole |
| 1 | Mouse Bite |
| 2 | Open Circuit |
| 3 | Short |
| 4 | Spur |
| 5 | Spurious Copper |

## Cài đặt

Môi trường đã ghi lại: Python 3.14.6, PyTorch 2.14.1+cu126, Ultralytics 8.4.194 (RTX 3050 6 GB). `requirements.txt` ghim hai phiên bản này và liệt kê các thư viện còn lại; đây không phải kết quả `pip freeze` đầy đủ vì danh sách gói của máy huấn luyện không còn.

```bash
git clone https://github.com/guidy2k6/pcb-defect-detection.git
cd pcb-defect-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt   # chỉ cần khi chạy kiểm thử (pytest)
```

Bản PyTorch được ghim dùng CUDA 12.6. Với máy chỉ có CPU hoặc CUDA khác, hãy cài bản PyTorch phù hợp rồi sửa `requirements.txt`. Kiểm thử không cần GPU và không cần trọng số:

```bash
python -m pytest
```

## Huấn luyện và đánh giá

Tải và giải nén bộ dữ liệu. `data/io/divide_data.py` cần thư mục nguồn có `images/` và `Annotations/`, mỗi thư mục có một thư mục con cho mỗi loại lỗi. Tên ảnh phải bắt đầu bằng mã bo, ví dụ `01_...jpg`.

Tạo bộ dữ liệu train/val/test theo bo từ bản chia đã lưu trong repo:

```bash
python data/io/divide_data.py \
	--source PCB_DATASET \
	--output dataset/pcb_boards_yolo \
	--config configs/data_board.yaml \
	--manifest configs/board_split.json
```

Tạo các bản nhiễu (xoay, làm mờ) của từng tập train, val và test. Mặc định 20% ảnh mỗi tập giữ nguyên, phần còn lại được xoay và làm mờ ngẫu nhiên, box YOLO được biến đổi tương ứng. Các tập vẫn tách biệt: train để huấn luyện, val để chọn mô hình, test chỉ dùng cho đánh giá cuối:

```bash
python data/io/make_robust_testset.py \
	--data configs/data_board.yaml \
	--out dataset/pcb_robust
```

Kết quả nằm trong `images/<tập>/` và `labels/<tập>/`. Dùng `--split train`, `--split val` hoặc `--split test` để chỉ tạo một tập. Ảnh xoay được mở rộng khung để giữ nguyên toàn ảnh; có thể đổi góc xoay và độ mờ bằng `--angle-min`, `--angle-max`, `--blur-sigma-min` và `--blur-sigma-max`.

Huấn luyện YOLOv8s trên bản chia theo bo (Ultralytics tự tải `yolov8s.pt` nếu chưa có):

```bash
python tools/train.py \
	--name pcb_v8s_board \
	--model yolov8s.pt \
	--data configs/data_board.yaml \
	--imgsz 1024 \
	--batch 8 \
	--epochs 100 \
	--patience 30 \
	--workers 0 \
	--seed 0 \
	--device 0
```

Mô hình cuối `pcb_final_aug` huấn luyện thêm với `--aug configs/aug_robust.yaml` (cần `albumentations`, đã có trong `requirements.txt`). Trọng số nằm ở `runs/detect/<tên>/weights/`; tham số mỗi lần chạy được ghi nối vào `configs/train_params.md`.

Đánh giá trên val trong lúc phát triển:

```bash
python tools/eval.py \
	--weights runs/detect/pcb_v8s_board/weights/best.pt \
	--data configs/data_board.yaml \
	--split val \
	--name pcb_v8s_board \
	--imgsz 1024 \
	--batch 8 \
	--device 0
```

Chỉ số theo lớp và biểu đồ được ghi trong `results/pcb_v8s_board_val/`. Tập test chỉ nên dùng để báo cáo cuối. Script từ chối ghi đè `results/test_metrics.csv`; chỉ thêm `--split test --force` khi chủ ý chạy lại.

## Đánh giá độ bền

Kết quả độ bền trong `results/robustness.csv` được tạo bởi `tools/perturb.py` và `tools/eval_robustness.py`. Các script đọc tập val hoặc test gốc, tạo các biến thể nhiễu cố định (xoay, nghiêng, làm mờ, mờ chuyển động, giảm sáng), biến đổi box YOLO tương ứng và đánh giá mô hình đã huấn luyện trên từng biến thể. Các script mang tính xác định và không dùng bộ dữ liệu ngẫu nhiên do `make_robust_testset.py` tạo ra.

Dùng val để chọn mô hình:

```bash
python tools/eval_robustness.py \
	--data configs/data_board.yaml \
	--split val \
	--model pcb_v8s_board=runs/detect/pcb_v8s_board/weights/best.pt \
	--model pcb_final_aug=runs/detect/pcb_final_aug/weights/best.pt
```

Sau khi đã chọn và cố định mô hình, chạy đánh giá test một lần để lấy số liệu độ bền cuối:

```bash
python tools/eval_robustness.py \
	--data configs/data_board.yaml \
	--split test \
	--model pcb_final_aug=runs/detect/pcb_final_aug/weights/best.pt
```

Kết quả của mỗi mô hình, tập và mức nhiễu được thêm vào hoặc thay thế trong `results/robustness.csv`. Dùng `tools/plot_robustness.py --split val` hoặc `--split test` để tạo hình và bảng LaTeX tương ứng. Với xoay và nghiêng góc bất kỳ, hộp bao có thể lớn hơn box gốc; cột `label_tightness` ghi lại hiệu ứng này và cần tính đến khi diễn giải mAP50.

## Lưu trọng số

Không đưa tệp `.pt` lên GitHub (đã nằm trong `.gitignore`). Trọng số được nộp kèm dự án (gói nộp hoặc bản chia sẻ của nhóm); chép các tệp vào thư mục `models/`. Demo và `tools/inference.py` đọc `models/best.pt` (và `models/best_cls.pt` cho hướng đối chiếu ảnh mẫu), hoặc đường dẫn khác qua `--weights` / `--det-weights`.

## Trọng số trong `models/`

Các tệp `.pt` không nằm trong git. Nguồn gốc từng tệp (đọc từ siêu dữ liệu huấn luyện trong checkpoint):

| Tệp | Run | Ghi chú |
|---|---|---|
| `models/best.pt` | `pcb_final_aug` | YOLOv8s huấn luyện với `--aug configs/aug_robust.yaml`; mô hình cuối của báo cáo, demo dùng với `configs/thresholds_final_aug.json` |
| `models/best_cls.pt` | `pcb_cls_board` | bộ phân loại vùng lỗi (hướng SIFT + XOR) |
| `models/best_640.pt` | `pcb_best_640` | YOLOv8s imgsz 640, chỉ để so sánh |
| `models/best_v8n.pt` | `pcb_v8n_board` | YOLOv8n, chỉ để so sánh |

## Chạy thử (suy luận)

Đặt ảnh cần kiểm tra vào `input/`, rồi chạy:

```bash
python tools/inference.py --data_dir input --save_dir output --conf 0.25
```

Với mỗi ảnh, script ghi ảnh có khung vào `output/` và một tệp `output/detections.csv` (ảnh, lớp, điểm, toạ độ x1 y1 x2 y2). Thêm `--weights <đường dẫn .pt>` để chọn trọng số khác và `--device cpu` khi máy không có GPU NVIDIA. Script dùng chung `PCBInspector` với demo nên kết quả giống demo.

Demo web Gradio (đặt `best.pt` vào `models/`):

```bash
python demo/app.py
```

Tab đầu nhận một ảnh bo lỗi và phát hiện bằng YOLOv8s. Nếu tải thêm ảnh mẫu không lỗi **của đúng bo đó**, demo chạy được đường SIFT + XOR (cần `models/best_cls.pt`) và đường kết hợp. Chi tiết các tab, cấu hình và biến môi trường: `demo/README.md`. Có sẵn `Dockerfile` cho bản demo chạy CPU.

## Một số kết quả

Kết quả val dưới đây lấy từ `results/summary.csv`. Bản chia theo bo giữ các bo tách biệt giữa train, val và test; bản chia ngẫu nhiên chỉ để so sánh.

| Run | Chia | P | R | mAP50 | mAP50-95 | ms/ảnh |
|---|---|---:|---:|---:|---:|---:|
| `pcb_v8n_random` | Ngẫu nhiên | 0.9702 | 0.9333 | 0.9668 | 0.5293 | 13.60 |
| `pcb_v8s` | Ngẫu nhiên | 0.9728 | 0.9473 | 0.9672 | 0.5437 | 24.90 |
| `pcb_v8n_board` | Theo bo | 0.9728 | 0.9165 | 0.9722 | 0.5195 | 13.33 |
| `pcb_v8s_board` | Theo bo | 0.9752 | 0.9582 | 0.9782 | 0.5507 | 24.19 |
| `pcb_final_aug` | Theo bo | 0.9676 | 0.9646 | 0.9749 | 0.5300 | 24.08 |

Mô hình cuối là `pcb_final_aug` (`yolov8s`, 1024, huấn luyện với `--aug configs/aug_robust.yaml`). Nó được chọn trên val bằng quy tắc viết sau khi đã xem kết quả độ bền trên val (xem `configs/train_params.md`). Mỗi mô hình đọc tập test một lần để báo cáo; tập test (120 ảnh, 601 đối tượng) đã được dùng thêm cho phân tích lỗi trên `pcb_v8s_board`, nên không còn là tập "chưa từng nhìn".

Trên test, `pcb_final_aug` đạt P 0.8502, R 0.9305, mAP50 0.9730, mAP50-95 0.5127, 25.70 ms/ảnh (`results/test_metrics.csv`; theo lớp: `results/pcb_final_aug_test/metrics_per_class.csv`). `pcb_v8s_board` đạt P 0.8543, R 0.9336, mAP50 0.9720, mAP50-95 0.5162 trên cùng tập (`results/test_metrics_pcb_v8s_board.csv`; đã chạy lại một lần với `--force` để sửa tên lớp). Hai mô hình không khác nhau đáng kể. Trên val, mAP50-95 giảm từ 0.551 xuống 0.530, chủ yếu ở lớp Missing Hole. Trên test, Missing Hole có precision 0.254 (recall 0.990) nên kéo P chung xuống; các lớp còn lại có P từ 0.942 đến 0.988. Lưu ý: một seed, chỉ hai bo test.

![Ma trận nhầm lẫn chuẩn hoá trên test (chia theo bo)](results/pcb_final_aug_test/confusion_matrix_normalized.png)

## Kết hợp YOLO + XOR

Mô hình một giai đoạn nhầm các chi tiết cố định của bo thành lỗi khi gặp bo chưa thấy (xem mục 6 của báo cáo). `tools/fusion.py` chỉ giữ box YOLO nếu mặt nạ thay đổi XOR (đã căn chỉnh) có ít nhất `min_px` điểm ảnh nằm trong box; box không kiểm chứng được (ví dụ sát biên phép warp) được giữ lại. Chọn `min_px` trên val, rồi chạy test:

```bash
python tools/eval_fusion.py --dataset PCB_DATASET --weights models/best.pt --split val --sweep --device 0
python tools/eval_fusion.py --dataset PCB_DATASET --weights models/best.pt --split test --device 0
```

Bước quét ghi `configs/fusion.json` và `results/fusion_val_sweep.csv`; bước test ghi `results/fusion_test.csv` (YOLO đơn so với YOLO + XOR, P/R gộp ở IoU 0.5, ghép theo lớp). Cần ảnh bo không lỗi trong `PCB_USED/`.

Với `pcb_v8s_board` (ngưỡng conf theo lớp), bộ lọc loại 348 trong 368 box thừa mà không mất box đúng nào: P 0.609 → 0.966, R 0.953 → 0.953, F1 0.743 → 0.960 (`results/fusion_test.csv`).

Với `pcb_final_aug` (`min_px` = 10 đặt tay vì quét trên val cho kết quả như nhau với `min_px` từ 0 đến 100; `configs/fusion_final_aug.json`, `results/fusion_final_aug/fusion_test.csv`): chỉ YOLO có TP 580, FP 436, FN 21, P 0.571, R 0.965, F1 0.717; YOLO + XOR có FP 18, P 0.970, R 0.965, F1 0.968. Bộ lọc loại 418 trong 436 box thừa mà không mất box đúng nào (Missing Hole FP 360 → 0, Short 63 → 5). Quét trên val không cho thấy tác dụng (chỉ có 16 box thừa), và việc chạy fusion cho mô hình này được quyết định sau khi đã thấy precision thấp của Missing Hole trên test.

## Công cụ cho giai đoạn cuối kỳ

```bash
# Demo (tab 1 có hai chế độ: Nhanh = cả ảnh ở 1024, Chính xác = cắt ô chồng lấp + NMS). FP16 trên GPU, khởi động nóng khi mở.
python demo/app.py --mode fast            # có thêm --no-half, --no-warmup, --device cpu

# Đo thời gian từng bước của demo trên CHÍNH máy này -> results/speed.csv + results/speed_env.json (chạy GPU rồi CPU)
python tools/benchmark_speed.py --devices 0 cpu --repeats 10
python tools/make_speed_table.py          # ghi reports/paper/bang_tocdo.tex và reports/slide/bang_tocdo.tex

# Cắt ô có tốt hơn chế độ nhanh không? Chọn trên val; test cần --allow-test (test đã được dùng nhiều lần)
python tools/eval_tiling.py --split val --device 0 --tile-long 1280 1536 2048

# Ảnh mẫu cho demo (ảnh thường theo lớp + xoay / nghiêng / mờ) từ hai bo test 08 và 12
python tools/make_demo_samples.py --dataset PCB_DATASET
```

Trên val, chế độ cắt ô kém chế độ nhanh (F1 0.81–0.91 so với 0.972, chậm hơn 2–4 lần; `results/tiling_val.csv`), nên chế độ nhanh là chế độ được dùng và báo cáo.

## Lời cảm ơn

Cảm ơn các tác giả bài báo gốc đã công bố bộ dữ liệu và phương pháp. Bài làm theo bài báo ở các điểm chính và có điều chỉnh để khảo sát thêm hướng phát hiện trực tiếp, độ bền và kết hợp hai hướng. Bạn đọc nên xem bài báo gốc để biết chi tiết.
