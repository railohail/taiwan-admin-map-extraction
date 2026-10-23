"""
Paper figure for Section 6.11: the same county recovered alone and lost in
combination, on two published figures.

Row 1  a figure of one county          (detector recovers it)
Row 2  a figure of four counties under one fill, no lines between them
       (detector labels the merged shape as a single county)
Columns: published figure | ground truth from georeferencing | detector output.

Run:  conda activate plus && python make_real_figure.py
"""
import os, sys, json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")
from Extraction_v3.eval_real_figures import load_gt, detector_masks
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, collect_detections, DATASET_DIR, TOWNSHIP_DBF)
from Extraction_v3.rule_based_baseline import PLUS_CHECKPOINT
from extract_township_mask_and_fit_shapefile import load_model

V3 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(V3, "real_figures")
OUT = "/home/railohail/VLM_Extraction_Example/paper/figures/fig5_real_figures.png"
ROWS = ["data_3081_23982", "data_0820_39475"]
PALETTE = {"桃園市": (86, 140, 214), "新北市": (240, 150, 70), "臺北市": (120, 190, 110),
           "基隆市": (190, 120, 200)}
OTHER = [(214, 80, 80), (150, 150, 60), (90, 180, 190), (200, 130, 130)]
FONT = "/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf"
CELL_W = 1000


def colour(name, extra):
    if name in PALETTE:
        return PALETTE[name]
    if name not in extra:
        extra[name] = OTHER[len(extra) % len(OTHER)]
    return extra[name]


def render(rgb, masks, wrong, extra, scale):
    base = (0.35 * rgb + 0.65 * 255).astype(np.uint8)          # faded figure for context
    for n, m in masks.items():
        c = np.array(colour(n, extra), dtype=np.float32)
        base[m] = (0.30 * base[m] + 0.70 * c).astype(np.uint8)
    big = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for n, m in masks.items():
        mb = cv2.resize(m.astype(np.uint8), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cs, -1, (30, 30, 30), 3)
    pil = Image.fromarray(big); d = ImageDraw.Draw(pil); f = ImageFont.truetype(FONT, 40)
    for n, m in masks.items():
        if m.sum() < 0.01 * m.size:
            continue
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        w = d.textlength(n, font=f)
        d.text((x * scale - w / 2, y * scale - 26), n, font=f,
               fill=(190, 0, 0) if n in wrong else (0, 0, 0), stroke_width=5, stroke_fill=(255, 255, 255))
    return pil


def main():
    class_names, n_c = build_class_names(DATASET_DIR)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    model = load_model("joint", PLUS_CHECKPOINT, len(class_names))
    f_head, f_tag = ImageFont.truetype(FONT, 44), ImageFont.truetype(FONT, 40)
    rows = []
    for stem in ROWS:
        rgb = np.array(Image.open(os.path.join(ROOT, "images", stem + ".png")).convert("RGB"))
        H, W, gt_c, _, ign_c, _ = load_gt(os.path.join(ROOT, "gt", stem + ".npz"))
        dets = collect_detections(model.predict(Image.fromarray(rgb), threshold=0.2), class_names, n_c)
        pred, _ = detector_masks(dets, t2c, H, W)
        pred = {n: m for n, m in pred.items() if n not in ign_c and m.any()}
        print(stem, "gt:", list(gt_c), "pred:", {n: round(float(m.sum()) / (H * W), 3) for n, m in pred.items()})
        scale = CELL_W / W
        extra = {}
        fig = Image.fromarray(cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        rows.append([fig, render(rgb, gt_c, set(), extra, scale),
                     render(rgb, pred, set(pred) - set(gt_c), extra, scale)])
    pad, head = 24, 70
    hs = [r[0].height for r in rows]
    sheet = Image.new("RGB", (3 * CELL_W + 4 * pad, head + sum(hs) + pad * (len(rows) + 1)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, t in enumerate(["Published figure", "Ground truth (from georeferencing)", "Detector output"]):
        d.text((pad + j * (CELL_W + pad) + CELL_W / 2 - d.textlength(t, font=f_head) / 2, 10), t,
               font=f_head, fill=(0, 0, 0))
    y = head + pad
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            sheet.paste(im, (pad + j * (CELL_W + pad), y))
            d.rectangle([pad + j * (CELL_W + pad), y, pad + j * (CELL_W + pad) + CELL_W - 1, y + im.height - 1],
                        outline=(150, 150, 150), width=2)
        d.text((pad + 10, y + 6), "(a)" if i == 0 else "(b)", font=f_tag, fill=(0, 0, 0),
               stroke_width=5, stroke_fill=(255, 255, 255))
        y += r[0].height + pad
    sheet.save(OUT, dpi=(300, 300))
    print("->", OUT, sheet.size)


if __name__ == "__main__":
    main()
