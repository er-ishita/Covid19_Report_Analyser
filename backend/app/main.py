"""FastAPI backend for the COVID-19 Chest X-Ray Classification & Explainability demo.

Endpoints
---------
GET  /api/health          -> service + model status
POST /api/predict         -> classify an uploaded chest X-ray (multipart form)

Run locally:
    pip install -r requirements.txt
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Weight paths can be overridden with the env vars CNN_WEIGHTS_PATH / VIT_WEIGHTS_PATH.
If a weight file is missing and CNN_WEIGHTS_URL / VIT_WEIGHTS_URL is set, the
backend downloads it at startup (supports direct URLs and Google Drive links).
"""

import base64
import io
import os
import threading
from contextlib import asynccontextmanager

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .models import (
    CLASS_NAMES,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResNetCNN,
    ViT,
)
from .saliency import GradCAM, attention_rollout, overlay_heatmap
from .weights import ensure_weight

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # backend/
CNN_WEIGHTS_PATH = os.environ.get(
    "CNN_WEIGHTS_PATH", os.path.join(BASE_DIR, "..", "outputs", "ResNet_CNN_weights.pth")
)
VIT_WEIGHTS_PATH = os.environ.get(
    "VIT_WEIGHTS_PATH", os.path.join(BASE_DIR, "..", "outputs", "ViT_weights.pth")
)
CNN_WEIGHTS_URL = os.environ.get("CNN_WEIGHTS_URL", "")
VIT_WEIGHTS_URL = os.environ.get("VIT_WEIGHTS_URL", "")

app = FastAPI(
    title="COVID-19 Report Analyser API",
    version="1.0.0",
)

_load_state = {"ready": False, "error": None}


def _warmup():
    """Download (if needed) and load the models in a background thread so the
    HTTP server starts answering immediately instead of blocking on the first
    health check."""
    try:
        _load_models()
        _load_state["ready"] = True
    except Exception as exc:  # noqa: BLE001 - report via /api/health
        _load_state["error"] = str(exc)


@app.on_event("startup")
def _start_warmup():
    threading.Thread(target=_warmup, daemon=True).start()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _preprocess(img_pil):
    """Equivalent of torchvision ToTensor + Normalize, without the dependency."""
    img = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=t.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=t.dtype).view(3, 1, 1)
    return (t - mean) / std

_models = {}
_lock = threading.Lock()


def _load_models():
    with _lock:
        if _models:
            return _models

        cnn = ResNetCNN(3)
        vit = ViT(3, img_size=IMG_SIZE, patch_size=16, embed_dim=256, depth=8, heads=8)

        cnn_ok = ensure_weight(CNN_WEIGHTS_PATH, CNN_WEIGHTS_URL)
        vit_ok = ensure_weight(VIT_WEIGHTS_PATH, VIT_WEIGHTS_URL)
        if not cnn_ok and not vit_ok:
            raise RuntimeError(
                f"No model weights found at '{CNN_WEIGHTS_PATH}' or '{VIT_WEIGHTS_PATH}'. "
                "Provide the files locally, or set CNN_WEIGHTS_URL / VIT_WEIGHTS_URL "
                "so the backend can download them."
            )

        if cnn_ok:
            cnn.load_state_dict(torch.load(CNN_WEIGHTS_PATH, map_location="cpu"))
        if vit_ok:
            vit.load_state_dict(torch.load(VIT_WEIGHTS_PATH, map_location="cpu"))

        cnn.eval().to(DEVICE)
        vit.eval().to(DEVICE)
        _models["cnn"] = cnn
        _models["vit"] = vit
        return _models


def _softmax(logits):
    probs = F.softmax(logits, dim=1)[0].detach().cpu().tolist()
    return [
        {"class": name, "prob": round(float(p), 6)}
        for name, p in sorted(zip(CLASS_NAMES, probs), key=lambda t: -t[1])
    ]


def _to_data_url(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _predict_one(model, tensor, kind, img_pil):
    """kind: 'cnn' (GradCAM) or 'vit' (attention rollout)."""
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
    probs = _softmax(logits)
    prediction = probs[0]["class"]
    confidence = probs[0]["prob"]

    saliency = None
    try:
        if kind == "cnn":
            cam_extractor = GradCAM(model, model.layer4)
            x = tensor.clone().requires_grad_(True)
            heatmap = cam_extractor(x, logits.argmax(1).item())
            cam_extractor.remove()
            saliency = overlay_heatmap(img_pil, heatmap)
        else:
            heatmap = attention_rollout(model, tensor)
            saliency = overlay_heatmap(img_pil, heatmap)
    except Exception:
        # Saliency is best-effort; never fail the whole request because of it.
        saliency = None

    return {
        "prediction": prediction,
        "confidence": round(float(confidence), 6),
        "probabilities": probs,
        "saliency": saliency,
    }


@app.get("/")
def root():
    return {
        "service": "COVID-19 Report Analyser API",
        "message": "This is the inference API. The web dashboard runs separately.",
        "endpoints": {
            "health": "/api/health",
            "predict": "/api/predict",
            "docs": "/docs",
        },
    }


@app.get("/api/health")
def health():
    if _load_state["ready"]:
        return {"status": "ok", "device": str(DEVICE), "models": list(_models.keys())}
    if _load_state["error"]:
        return {
            "status": "degraded",
            "device": str(DEVICE),
            "models": [],
            "error": _load_state["error"],
        }
    return {"status": "loading", "device": str(DEVICE), "models": []}


@app.post("/api/predict")
def predict(file: UploadFile = File(...), model: str = Form("both")):
    if model not in ("both", "cnn", "vit"):
        raise HTTPException(status_code=400, detail="model must be one of: both, cnn, vit")

    try:
        img_pil = Image.open(file.file).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image. Use a JPG or PNG.")

    tensor = _preprocess(img_pil).unsqueeze(0).to(DEVICE)

    try:
        _load_models()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    preview = img_pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    result = {"image": _to_data_url(preview), "models": {}}
    if model in ("both", "cnn"):
        result["models"]["ResNet-CNN"] = _predict_one(_models["cnn"], tensor, "cnn", preview)
    if model in ("both", "vit"):
        result["models"]["ViT"] = _predict_one(_models["vit"], tensor, "vit", preview)

    return result
