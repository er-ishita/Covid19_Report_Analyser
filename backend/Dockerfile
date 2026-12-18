# CPU-only image keeps the deploy small; swap in CUDA if you deploy to a GPU box.
FROM python:3.11-slim

WORKDIR /app

# Install PyTorch (CPU wheel first, then the app deps).
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir \
    fastapi "uvicorn[standard]" python-multipart Pillow numpy

COPY . .

ENV CNN_WEIGHTS_PATH=/app/weights/ResNet_CNN_weights.pth
ENV VIT_WEIGHTS_PATH=/app/weights/ViT_weights.pth

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
