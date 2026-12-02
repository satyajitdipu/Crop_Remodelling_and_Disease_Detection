"""Grad-CAM heatmaps and SHAP reasons for predictions."""
import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


def grad_cam(model, pool_layer, inputs, class_index=None):
    """Return (probabilities, heatmap) for one image tensor of shape 1xCxHxW.

    pool_layer is the module that receives the last convolutional feature map.
    The heatmap is an HxW array from 0 to 1.
    """
    saved = {}

    def keep(_module, args):
        saved["maps"] = args[0]
        if args[0].requires_grad:
            args[0].retain_grad()

    handle = pool_layer.register_forward_pre_hook(keep)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(inputs.clone().requires_grad_(True))
            if class_index is None:
                class_index = int(logits.argmax(dim=1))
            logits[0, class_index].backward()
    finally:
        handle.remove()

    maps, grads = saved["maps"], saved["maps"].grad
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * maps).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=inputs.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    probabilities = torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
    model.zero_grad(set_to_none=True)
    return probabilities, cam


def overlay(image, cam):
    """Blend a heatmap over a PIL image and return a data URI."""
    base = image.convert("RGB")
    base.thumbnail((480, 480))
    heat = Image.fromarray(np.uint8(cam * 255)).resize(base.size, Image.BILINEAR)
    heat = np.asarray(heat) / 255.0
    colour = colormaps["inferno"](heat)[..., :3] * 255
    alpha = (0.6 * heat)[..., None]
    mixed = np.asarray(base) * (1 - alpha) + colour * alpha
    buffer = io.BytesIO()
    Image.fromarray(np.uint8(mixed)).save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


class CropExplainer:
    """Lists the inputs that pushed a tree model towards or away from a crop."""

    def __init__(self, model):
        self.model = model
        self._explainer = None

    def reasons(self, row, crop, names, count=3):
        if self._explainer is None:
            import shap  # slow import, so only when first needed
            self._explainer = shap.TreeExplainer(self.model)
        index = list(self.model.classes_).index(crop)
        values = self._explainer.shap_values(row, check_additivity=False)[index][0]
        order = np.argsort(-np.abs(values))[:count]
        return [{"name": names[i], "value": float(row[0][i]), "supports": bool(values[i] > 0),
                 "points": abs(float(values[i])) * 100} for i in order]
