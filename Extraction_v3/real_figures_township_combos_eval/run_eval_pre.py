"""eval_real_figures.py with a test-time image preprocessing step in front of the detector.

    python real_figures_township_combos_eval/run_eval_pre.py <tag> <checkpoint.pth> <pre>

<pre> is one of PREPROCESS below. Predictions are mapped back to the original
image size, so scoring is unchanged. Outputs go to <this folder>/<tag>/.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
tag, checkpoint, pre = sys.argv[1], sys.argv[2], sys.argv[3]


def _clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _unsharp(rgb, amount=3.0, sigma=2.0):
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return cv2.addWeighted(rgb, 1 + amount, blur, -amount, 0)


def _upscale_small(rgb, target=800):
    h, w = rgb.shape[:2]
    if max(h, w) >= 600:
        return rgb
    f = target / max(h, w)
    return cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_CUBIC)


PREPROCESS = {
    'none': lambda x: x,
    'upscale': _upscale_small,
    'clahe': _clahe,
    'unsharp': _unsharp,
    'clahe_upscale': lambda x: _upscale_small(_clahe(x)),
    'unsharp_upscale': lambda x: _unsharp(_upscale_small(x)),
    'clahe_unsharp_upscale': lambda x: _unsharp(_upscale_small(_clahe(x))),
}


class Preprocessed:
    """Wraps the detector: preprocess, predict, map masks/boxes back to the input size."""

    def __init__(self, model, fn):
        self.model, self.fn = model, fn

    def predict(self, image, **kw):
        rgb = np.array(image.convert('RGB'))
        h, w = rgb.shape[:2]
        proc = self.fn(rgb)
        det = self.model.predict(Image.fromarray(proc), **kw)
        ph, pw = proc.shape[:2]
        if (ph, pw) != (h, w) and len(det):
            if det.mask is not None:
                det.mask = np.stack([
                    cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    for m in det.mask])
            det.xyxy = det.xyxy * np.array([w / pw, h / ph, w / pw, h / ph], dtype=det.xyxy.dtype)
        return det


out = os.path.join(HERE, tag)
root = os.path.join(out, "real_figures")
os.makedirs(root, exist_ok=True)
for name in ("images", "gt", "manifest.json"):
    link = os.path.join(root, name)
    if not os.path.lexists(link):
        os.symlink(os.path.join(V3, "real_figures", name), link)
link = os.path.join(out, "rule_based_summary.json")
if not os.path.lexists(link):
    os.symlink(os.path.join(V3, "rule_based_summary.json"), link)

sys.path.insert(0, V3)
import eval_real_figures as erf

_load = erf.load_model
erf.load_model = lambda *a, **k: Preprocessed(_load(*a, **k), PREPROCESS[pre])
erf.V3_DIR = out
sys.argv = ["eval_real_figures.py", "--root", root, "--checkpoint", checkpoint]
erf.main()
