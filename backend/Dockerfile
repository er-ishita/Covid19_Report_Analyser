# CPU-only image keeps the deploy small; swap in CUDA if you deploy to a GPU box.
FROM python:3.11-slim

WORKDIR /app

# Install PyTorch (CPU wheel first, then the app deps).
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir \
    fastapi "uvicorn[standard]" python-multipart Pillow numpy

# The build context may be either the repo root (app lands in /app/backend/app)
# or the backend/ dir (app lands in /app/app). The CMD handles both.
COPY . .

# Weight files are downloaded at startup (see app/weights.py) from these URLs,
# so the Docker image stays small. Override via the render.yaml / env vars.
ENV CNN_WEIGHTS_PATH=/app/weights/ResNet_CNN_weights.pth
ENV VIT_WEIGHTS_PATH=/app/weights/ViT_weights.pth
ENV CNN_WEIGHTS_URL=https://drive.google.com/file/d/1uQpDRe3bBrfgzEfrOfHGVRnRXQGs2z9N/view?usp=drive_link
ENV VIT_WEIGHTS_URL=https://drive.google.com/file/d/1jt2cQIBK6niAOIGoPV8BztsqHBYpFcB0/view?usp=drive_link

EXPOSE 8000

# Render (and similar hosts) inject $PORT; default to 8000 for local runs.
CMD ["sh", "-c", "if [ -d /app/backend ]; then cd /app/backend; fi; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
