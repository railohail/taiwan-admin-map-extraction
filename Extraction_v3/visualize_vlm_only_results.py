"""
Visualise VLM-only baseline results (GPT or Gemini) as side-by-side panels:
    original map | VLM predicted counties | ground-truth counties

Reads the raw responses saved by gpt_only_baseline.py / gemini_only_baseline.py
(<raw_dir>/<idx>.txt, where idx maps to the idx-th image of the COCO valid set,
the same ordering both baselines use) and rasterises the polygons with the SAME
polygons_to_mask used by the scorer, so what you see is exactly what was scored.

Safe to run while a baseline is still in flight: it only renders the raw files
that exist and parse.

Run:
  python visualize_vlm_only_results.py --raw_dir gpt_only_raw --out_dir gpt_only_viz
  python visualize_vlm_only_results.py --raw_dir gemini_only_raw --out_dir gemini_only_viz
"""

import os
import re
import sys
import json
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.gemini_only_baseline import polygons_to_mask
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.gt_county_masks import (
    load_ground_truth_county_masks_fixed as load_ground_truth_county_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    clean_json_text,
    NON_COUNTY_CLASS_NAMES,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
)

CJK_FONT = "/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf"

# 22 visually distinct colours, one per county (stable across images).
# All saturated/dark enough to stay visible at overlay alpha on light map scans
# (no pale pastels — a cream mask over a cream map is invisible).
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 195, 0), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (0, 190, 190), (240, 50, 230),
    (160, 210, 0), (230, 110, 130), (0, 128, 128), (140, 100, 255),
    (170, 110, 40), (200, 60, 0), (128, 0, 0), (0, 170, 100),
    (128, 128, 0), (255, 140, 160), (0, 0, 160), (120, 120, 120),
    (90, 60, 220), (255, 105, 180),
]


def overlay_masks(image_rgb, masks, colors, alpha=0.55):
    """Blend {name: bool mask} onto the image, outline each region, and label
    it at its centroid."""
    out = image_rgb.astype(np.float32).copy()
    for name, mask in masks.items():
        c = np.array(colors[name], dtype=np.float32)
        out[mask] = (1 - alpha) * out[mask] + alpha * c
    out = out.astype(np.uint8)
    for name, mask in masks.items():
        dark = tuple(int(v * 0.55) for v in colors[name])
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, dark, 3)
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(CJK_FONT, max(14, image_rgb.shape[0] // 45))
    for name, mask in masks.items():
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        bbox = draw.textbbox((cx, cy), name, font=font, anchor="mm")
        draw.rectangle([bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1],
                       fill=(255, 255, 255, 230))
        draw.text((cx, cy), name, font=font, anchor="mm", fill=(0, 0, 0))
    return np.array(img)


def panel(image_rgb, pred, gt, colors, title_pred, mean_iou, panel_width=760):
    """original | prediction | ground truth, with header strip."""
    H, W = image_rgb.shape[:2]
    scale = panel_width / W
    size = (panel_width, int(H * scale))

    def rescale(arr):
        return np.array(Image.fromarray(arr).resize(size, Image.BILINEAR))

    panels = [
        ("Input map", rescale(image_rgb)),
        (f"{title_pred}  (mean IoU {mean_iou:.3f})", rescale(overlay_masks(image_rgb, pred, colors))),
        ("Ground truth", rescale(overlay_masks(image_rgb, gt, colors))),
    ]
    header_h = 40
    canvas = Image.new("RGB", (size[0] * 3 + 4 * 2, size[1] + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(CJK_FONT, 22)
    for k, (title, arr) in enumerate(panels):
        x = k * (size[0] + 2)
        canvas.paste(Image.fromarray(arr), (x, header_h))
        draw.text((x + size[0] // 2, header_h // 2), title, font=font, anchor="mm", fill=(0, 0, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser(description="Visualise VLM-only baseline predictions vs GT")
    ap.add_argument("--raw_dir", type=str, default="gpt_only_raw")
    ap.add_argument("--out_dir", type=str, default="gpt_only_viz")
    ap.add_argument("--label", type=str, default=None,
                    help="Panel title for the prediction column (default: from raw_dir name)")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="0 = all available raw files")
    args = ap.parse_args()

    label = args.label or ("GPT prediction" if "gpt" in args.raw_dir else "Gemini prediction")
    os.makedirs(args.out_dir, exist_ok=True)

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]]

    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(sorted(county_set))}

    raw_files = sorted(f for f in os.listdir(args.raw_dir) if re.fullmatch(r"\d+\.txt", f))
    if args.limit:
        raw_files = raw_files[: args.limit]

    n_done, ious = 0, []
    for rf in raw_files:
        idx = int(rf[:-4])
        if idx >= len(file_names):
            continue
        fname = file_names[idx]
        raw = open(os.path.join(args.raw_dir, rf), encoding="utf-8").read()
        if raw.startswith("API_ERROR"):
            print(f"  [{idx:03d}] {fname}  API error in raw file -> skipped")
            continue
        try:
            regions = json.loads(clean_json_text(raw)).get("regions", [])
        except Exception:
            regions = []

        image_rgb = np.array(Image.open(os.path.join(valid_dir, fname)).convert("RGB"))
        H, W = image_rgb.shape[:2]
        pred = polygons_to_mask(regions, H, W)
        pred = {n: m for n, m in pred.items() if n in county_set}
        gt, _ = load_ground_truth_county_masks(coco_ann_path, fname, county_set, township_to_county, H, W)
        gt = {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES}

        s = score_level(pred, gt, H, W, args.iou_thr)
        canvas = panel(image_rgb, pred, gt, colors, label, s["mean_iou"])
        out_path = os.path.join(args.out_dir, f"{idx:03d}_{os.path.splitext(fname)[0]}.png")
        canvas.save(out_path)
        n_done += 1
        if s["n_gt"]:
            ious.append(s["mean_iou"])
        print(f"  [{idx:03d}] {fname}  n_pred={s['n_pred']} n_gt={s['n_gt']} "
              f"IoU={s['mean_iou']:.3f} -> {out_path}")

    if ious:
        print(f"\n{label}: {n_done} images rendered, running mean IoU {np.mean(ious):.3f}")
    print(f"Panels -> {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
