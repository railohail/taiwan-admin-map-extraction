"""
Real unregistered figures: the original images in GIS_GEN/no-letter-images_plus
that the hand registration of real_figures/ started from.

Each original is matched to its warped, registered version (SIFT + RANSAC
affine), so the existing ground truth carries over without new annotation: the
masks are pulled back into the original's pixel grid and the stored transform is
composed with the match. Several of the 80 are crops of one original; each is
matched separately and kept only if the match is clean.

QA images for a by-eye check go to real_figures_raw/qa/: the original with the
county shapefile drawn through the composed transform (it must sit on the
printed boundaries) and, beside it, the transferred ground truth.

Run (gis env): python georef_raw.py   -> real_figures_raw/
"""

import os
import re
import csv
import json
import shutil

import cv2
import numpy as np
import geopandas as gpd
from PIL import Image
from rasterio.transform import Affine

from real_figures_gt import COUNTY_SHP, rasterise

V3_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(V3_DIR, "real_figures")
RAW = "/home/railohail/GIS_GEN/no-letter-images_plus"
DST = os.path.join(V3_DIR, "real_figures_raw")
MIN_INLIERS = 25
MAX_RESIDUAL = 2.0     # median inlier residual, warped-image pixels


def unpack(z, key, H, W):
    return [np.unpackbits(np.asarray(p, dtype=np.uint8), count=H * W).reshape(H, W) for p in z[key]]


def match(raw, warped):
    """raw -> warped affine (OpenCV pixel centres), inlier count, median residual."""
    sift = cv2.SIFT_create(nfeatures=6000)
    g1, g2 = (cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in (raw, warped))
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0, float("inf")
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None, len(good), float("inf")
    a = np.float32([k1[m.queryIdx].pt for m in good])
    b = np.float32([k2[m.trainIdx].pt for m in good])
    A, inl = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000)
    if A is None:
        return None, 0, float("inf")
    inl = inl.ravel().astype(bool)
    res = np.linalg.norm(a[inl] @ A[:, :2].T + A[:, 2] - b[inl], axis=1)
    return A, int(inl.sum()), float(np.median(res))


def outline(img, masks, colour, width):
    for m in masks:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, colour, width)
    return img


def main():
    for d in ("images", "gt", "georef", "qa"):
        os.makedirs(os.path.join(DST, d), exist_ok=True)
    man = json.load(open(os.path.join(SRC, "manifest.json"), encoding="utf-8"))
    tfs = json.load(open(os.path.join(SRC, "georef", "transforms.json")))
    gdf = gpd.read_file(COUNTY_SHP)
    kept, out_tf, rows = [], {}, []
    for e in man["images"]:
        stem = e["image"][:-4]
        base = re.match(r"(data_\d+_\d+)", stem)
        path = os.path.join(RAW, base.group(1) + ".jpg") if base else ""
        if not os.path.exists(path):
            continue
        raw = np.array(Image.open(path).convert("RGB"))
        warped = np.array(Image.open(os.path.join(SRC, "images", e["image"])).convert("RGB"))
        A, n, res = match(raw, warped)
        ok = A is not None and n >= MIN_INLIERS and res <= MAX_RESIDUAL
        rows.append({"image": e["image"], "raw": os.path.basename(path), "inliers": n,
                     "median_residual_px": round(res, 2), "kept": ok})
        print(f"{stem:32s} inliers={n:4d} residual={res:.2f}px {'ok' if ok else 'DROPPED'}", flush=True)
        if not ok:
            continue
        H, W = raw.shape[:2]
        Hw, Ww = warped.shape[:2]
        z = np.load(os.path.join(SRC, "gt", stem + ".npz"), allow_pickle=True)
        pull = lambda m: cv2.warpAffine(m, A, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
        cm = [pull(m) for m in unpack(z, "county_masks", Hw, Ww)]
        np.savez_compressed(os.path.join(DST, "gt", stem + ".npz"), H=H, W=W, county_names=z["county_names"],
                            county_masks=np.array([np.packbits(m) for m in cm], dtype=object),
                            ignore_county=z["ignore_county"], allow_pickle=True)
        c = A[:, 2] - A[:, :2] @ np.array([0.5, 0.5]) + 0.5      # OpenCV centres vs rasterio corners
        tf = Affine(*tfs[stem]) * Affine(A[0, 0], A[0, 1], c[0], A[1, 0], A[1, 1], c[1])
        out_tf[stem] = list(tf)[:6]
        Image.fromarray(raw).save(os.path.join(DST, "images", e["image"]))
        shp = rasterise(gdf, "COUNTYNAME", tf, H, W)
        left = outline(raw.copy(), shp.values(), (214, 0, 110), 2)
        right = outline((raw * .5 + 127).astype(np.uint8), cm, (0, 150, 70), 3)
        Image.fromarray(np.hstack([left, np.full((H, 12, 3), 255, np.uint8), right])).save(
            os.path.join(DST, "qa", e["image"]))
        kept.append(dict(e, W=int(W), H=int(H)))
    json.dump(dict(man, images=kept), open(os.path.join(DST, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(out_tf, open(os.path.join(DST, "georef", "transforms.json"), "w"), indent=0)
    shutil.copy(os.path.join(SRC, "georef", "county_names.json"), os.path.join(DST, "georef", "county_names.json"))
    with open(os.path.join(DST, "match.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} figures have an original; {len(kept)} matched cleanly -> {DST}/qa/")


if __name__ == "__main__":
    main()
