"""
A harder copy of the 80 real figures: each is rotated and stretched so that it is
no longer north-up at the correct aspect, as an unregistered figure would be.

The figures in real_figures/ are the warped output of manual registration, which
hands shape matching the orientation and aspect for free. Here each figure gets a
random rotation in [-10, 10] degrees and an x-stretch in [0.90, 1.12] (the
TWD97 vs. degree-grid aspect difference in Taiwan is about 9%), fixed by seed.
Ground-truth masks are warped with the same map, and the stored transform is
composed with it, so scoring is unchanged.

Run (gis env): python georef_perturb.py   -> real_figures_rot/
"""

import os
import json
import shutil

import cv2
import numpy as np
from PIL import Image
from rasterio.transform import Affine

V3_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(V3_DIR, "real_figures")
DST = os.path.join(V3_DIR, "real_figures_rot")


def unpack(z, key, H, W):
    return [np.unpackbits(np.asarray(p, dtype=np.uint8), count=H * W).reshape(H, W) for p in z[key]]


def main():
    for d in ("images", "gt", "georef"):
        os.makedirs(os.path.join(DST, d), exist_ok=True)
    man = json.load(open(os.path.join(SRC, "manifest.json"), encoding="utf-8"))
    tfs = json.load(open(os.path.join(SRC, "georef", "transforms.json")))
    rng = np.random.default_rng(20261108)
    out_tf, params = {}, {}
    for e in man["images"]:
        stem = e["image"][:-4]
        rgb = np.array(Image.open(os.path.join(SRC, "images", e["image"])).convert("RGB"))
        H, W = rgb.shape[:2]
        deg, asp = float(rng.uniform(-10, 10)), float(rng.uniform(0.90, 1.12))
        t = np.deg2rad(deg)
        L = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([asp, 1.0])
        corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float) @ L.T
        lo, hi = corners.min(0), corners.max(0)
        W2, H2 = (hi - lo).round().astype(int) + 1
        M = np.hstack([L, -lo[:, None]])                   # p' = L p - lo
        warp = lambda a, flag, fill: cv2.warpAffine(a, M, (int(W2), int(H2)), flags=flag, borderValue=fill)
        Image.fromarray(warp(rgb, cv2.INTER_LINEAR, (255, 255, 255))).save(os.path.join(DST, "images", e["image"]))
        z = np.load(os.path.join(SRC, "gt", stem + ".npz"), allow_pickle=True)
        cm = [warp(m, cv2.INTER_NEAREST, 0).astype(bool) for m in unpack(z, "county_masks", H, W)]
        np.savez_compressed(os.path.join(DST, "gt", stem + ".npz"), H=int(H2), W=int(W2),
                            county_names=z["county_names"],
                            county_masks=np.array([np.packbits(m) for m in cm], dtype=object),
                            ignore_county=z["ignore_county"], allow_pickle=True)
        Li = np.linalg.inv(L)
        c = Li @ (lo - 0.5) + 0.5                          # OpenCV pixel centres vs rasterio corners
        back = Affine(Li[0, 0], Li[0, 1], c[0], Li[1, 0], Li[1, 1], c[1])  # p' -> p
        out_tf[stem] = list(Affine(*tfs[stem]) * back)[:6]
        params[stem] = {"deg": round(deg, 2), "aspect": round(asp, 3)}
        e.update(W=int(W2), H=int(H2))
    json.dump(man, open(os.path.join(DST, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(out_tf, open(os.path.join(DST, "georef", "transforms.json"), "w"), indent=0)
    json.dump(params, open(os.path.join(DST, "georef", "perturbation.json"), "w"), indent=1)
    shutil.copy(os.path.join(SRC, "georef", "county_names.json"), os.path.join(DST, "georef", "county_names.json"))
    print(f"{len(params)} figures -> {DST}")


if __name__ == "__main__":
    main()
