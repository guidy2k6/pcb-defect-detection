# Demo PCB (Gradio) chạy trên CPU. Trọng số KHÔNG nằm trong ảnh Docker: gắn từ ngoài vào.
#
# Dựng ảnh (chạy ở thư mục gốc repo):
#   docker build -t pcb-demo .
#
# Chạy với trọng số trong thư mục models/ của máy (best.pt, best_cls.pt):
#   docker run --rm -p 7860:7860 -v "$(pwd)/models:/app/models:ro" pcb-demo
#   (PowerShell: -v "${PWD}/models:/app/models:ro")
#
# Mở http://localhost:7860. Thêm xác thực: -e PCB_AUTH=user:pass
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PCB_DEVICE=cpu \
    PCB_HOST=0.0.0.0 \
    PCB_PORT=7860

WORKDIR /app

# requirements.txt ghim PyTorch CUDA 12.6 cho máy huấn luyện; ảnh CPU dùng bản CPU và OpenCV headless.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && grep -v -E '^(--extra-index-url|torch==|opencv-python)' requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt opencv-python-headless

COPY configs ./configs
COPY results ./results
COPY demo ./demo
COPY tools ./tools

EXPOSE 7860
CMD ["python", "demo/app.py", "--device", "cpu", "--host", "0.0.0.0"]
