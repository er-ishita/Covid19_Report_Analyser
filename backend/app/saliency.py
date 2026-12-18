"""Saliency extraction and heatmap overlay utilities (no matplotlib needed)."""

import io
import base64

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .models import IMG_SIZE


def _jet(x):
    """Cheap approximation of the 'jet' colormap for a [0, 1] array."""
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)  # (..., 3)


def _normalise(a):
    a = a - a.min()
    if a.max() > 0:
        a = a / a.max()
    return a


def _to_base64_png(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def overlay_heatmap(img_pil, heatmap, alpha=0.5):
    """Composite a [0,1] heatmap over an RGB PIL image; return a PNG data URL."""
    img = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    img_np = np.asarray(img).astype(np.float32) / 255.0
    h = np.asarray(Image.fromarray(
        (_normalise(heatmap) * 255).astype(np.uint8)
    ).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)).astype(np.float32) / 255.0

    colored = _jet(h)
    out = (1.0 - alpha) * img_np + alpha * colored
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return _to_base64_png(Image.fromarray(out))


class GradCAM:
    """GradCAM for the ResNet-CNN — hooks the last conv stage (layer4)."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._hooks = [
            target_layer.register_forward_hook(
                lambda m, i, o: setattr(self, "activations", o.detach())
            ),
            target_layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, "gradients", go[0].detach())
            ),
        ]

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)
        return cam.squeeze().detach().cpu().numpy()

    def remove(self):
        for h in self._hooks:
            h.remove()


def attention_rollout(vit_model, x):
    """Attention rollout (Abnar & Zuidema) — returns a [0,1] saliency map."""
    with torch.no_grad():
        vit_model(x)

    rollout = None
    for blk in vit_model.blocks:
        attn_w = blk.last_attn_weights[0]          # (heads, N+1, N+1)
        attn_w = attn_w.mean(0).cpu().float().numpy()
        n = attn_w.shape[0]
        attn_w = attn_w + np.eye(n)
        attn_w = attn_w / attn_w.sum(axis=-1, keepdims=True)
        rollout = attn_w if rollout is None else attn_w @ rollout

    cls_attn = rollout[0, 1:]
    side = vit_model.n_patches_side
    cls_attn = cls_attn.reshape(side, side)
    sal = np.asarray(Image.fromarray(
        (cls_attn / (cls_attn.max() + 1e-8) * 255).astype(np.uint8)
    ).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)).astype(np.float32) / 255.0
    return sal
