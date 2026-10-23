"""
Set-of-marks VLM-only baseline (county level).

The VLM-only baseline in the paper asks the model to emit polygon coordinates.
That conflates two abilities -- knowing where a region is, and being able to
express a boundary as numbers -- so a reviewer can fairly object that the poor
result reflects an unsuited output format rather than a perceptual limit.

This baseline removes the coordinate-writing burden. The map is overlaid with a
numbered grid (set-of-marks prompting), and the model is asked only to name the
county occupying each numbered cell. Region masks are reconstructed from the
cell assignments, then scored with the identical scorer used everywhere else.
The mask resolution is bounded by the grid, so this baseline cannot exceed the
accuracy a perfect cell labelling would give; that ceiling is reported alongside
the measured result, so the comparison stays honest in both directions.

Run:
  python som_county_baseline.py --limit 2                   # smoke test
  python som_county_baseline.py --limit 98 --grid 16
"""

import os
import sys
import csv
import json
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.gemini_only_baseline import county_name_list
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)

V3_DIR = os.path.dirname(os.path.abspath(__file__))
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def load_font(size):
    for p in (CJK_FONT, "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(p, size=size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def overlay_grid(rgb, g):
    """Draw a g x g numbered grid; cell k is at (row k//g, col k%g), 0-indexed."""
    im = Image.fromarray(rgb.copy())
    d = ImageDraw.Draw(im, "RGBA")
    H, W = rgb.shape[:2]
    ch, cw = H / g, W / g
    font = load_font(max(11, int(min(ch, cw) * 0.34)))
    for r in range(g):
        for c in range(g):
            x0, y0 = c * cw, r * ch
            d.rectangle([x0, y0, x0 + cw, y0 + ch], outline=(0, 0, 0, 130), width=1)
            label = str(r * g + c)
            tx, ty = x0 + 2, y0 + 1
            # halo so the number stays readable over any cartographic fill
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                d.text((tx + dx, ty + dy), label, fill=(255, 255, 255, 235), font=font)
            d.text((tx, ty), label, fill=(200, 0, 0, 255), font=font)
    return np.array(im.convert("RGB"))


def build_prompt(counties, g):
    return f"""This image is a map of part of Taiwan, overlaid with a {g}x{g} grid.
Each cell is labelled with a red number from 0 to {g * g - 1}, numbered left to
right, then top to bottom.

For EVERY numbered cell, decide which Taiwanese county or city (縣/市) the land
in that cell belongs to. Use the printed place names, boundaries, and colours.

Return ONLY JSON:
{{"cells": [{{"id": <cell number>, "name": "<county name in Chinese>"}}]}}

Rules:
- Use exactly these names: {', '.join(sorted(counties))}
- OMIT cells that are sea, legend, inset map, blank margin, or outside Taiwan.
- Do not guess: omit a cell rather than assign an arbitrary county.
- Every cell id must appear at most once."""


def cells_to_masks(cells, H, W, g, counties):
    ch, cw = H / g, W / g
    masks = {}
    for c in cells:
        try:
            k = int(c["id"])
            name = str(c["name"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if name not in counties or not (0 <= k < g * g):
            continue
        r, col = divmod(k, g)
        y0, y1 = int(round(r * ch)), int(round((r + 1) * ch))
        x0, x1 = int(round(col * cw)), int(round((col + 1) * cw))
        m = masks.setdefault(name, np.zeros((H, W), dtype=bool))
        m[y0:y1, x0:x1] = True
    return masks


def quantise(mask, g):
    """Best mask this grid could express: a cell is on iff mostly covered."""
    H, W = mask.shape
    ch, cw = H / g, W / g
    out = np.zeros((H, W), dtype=bool)
    for r in range(g):
        for c in range(g):
            y0, y1 = int(round(r * ch)), int(round((r + 1) * ch))
            x0, x1 = int(round(c * cw)), int(round((c + 1) * cw))
            blk = mask[y0:y1, x0:x1]
            if blk.size and blk.mean() >= 0.5:
                out[y0:y1, x0:x1] = True
    return out


def main():
    ap = argparse.ArgumentParser(description="Set-of-marks VLM-only county baseline")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--backend", default=None,
                    help="provider name for vlm_provider (else PIPE_VLM env var)")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_csv", default=os.path.join(V3_DIR, "som_county_per_image.csv"))
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "som_county_summary.json"))
    ap.add_argument("--raw_dir", default=os.path.join(V3_DIR, "som_county_raw"))
    ap.add_argument("--save_overlays", action="store_true")
    args = ap.parse_args()

    from Extraction_v3 import vlm_provider
    vlm = vlm_provider.get_vlm(args.backend)

    os.makedirs(args.raw_dir, exist_ok=True)
    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    counties = set(county_name_list()) & county_set or county_set
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    prompt = build_prompt(counties, args.grid)

    files = [im["file_name"] for im in json.load(open(coco_ann))["images"]][: args.limit]
    print(f"[setup] {vlm.model_id}; {len(files)} images; {args.grid}x{args.grid} grid; "
          f"prompt {len(prompt)} chars", flush=True)

    rows, acc, ceil = [], {"iou": [], "rec": [], "prec": [], "fp": []}, []
    n_err = 0
    for i, fn in enumerate(files):
        path = os.path.join(valid_dir, fn)
        if not os.path.exists(path):
            continue
        rgb = np.array(Image.open(path).convert("RGB"))
        H, W = rgb.shape[:2]
        marked = overlay_grid(rgb, args.grid)
        if args.save_overlays:
            Image.fromarray(marked).save(os.path.join(args.raw_dir, f"{i:03d}_grid.png"))

        try:
            # module-level helper: absorbs the retryable transport/overload
            # failures that would otherwise drop an image from the matched set
            raw = vlm_provider.generate([prompt, marked], name=args.backend)
        except Exception as e:
            n_err += 1
            print(f"  [{i+1}/{len(files)}] {fn}  {type(e).__name__} -> skipped", flush=True)
            continue
        with open(os.path.join(args.raw_dir, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write(raw)
        try:
            cells = json.loads(raw[raw.find("{"): raw.rfind("}") + 1]).get("cells", [])
        except Exception:
            n_err += 1
            print(f"  [{i+1}/{len(files)}] {fn}  unparsable -> skipped", flush=True)
            continue

        pred = cells_to_masks(cells, H, W, args.grid, counties)
        gt, _ = load_ground_truth_county_masks(coco_ann, fn, county_set, t2c, H, W)
        gt = {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES}
        s = score_level(pred, gt, H, W, args.iou_thr)
        # ceiling: what this grid could achieve if every cell were labelled right
        q = score_level({n: quantise(m, args.grid) for n, m in gt.items()},
                        gt, H, W, args.iou_thr)

        rows.append({"image": fn, "n_gt": s["n_gt"], "n_pred": s["n_pred"],
                     "n_cells": len(cells),
                     "mean_iou": s["mean_iou"], "recall": s["recall@iou"],
                     "precision": s["precision@iou"], "fp": s["fp_count"],
                     "top1": int(s["top1_correct"]), "grid_ceiling_iou": q["mean_iou"]})
        acc["fp"].append(s["fp_count"])
        if s["n_gt"]:
            acc["iou"].append(s["mean_iou"]); acc["rec"].append(s["recall@iou"])
            ceil.append(q["mean_iou"])
        if s["n_pred"]:
            acc["prec"].append(s["precision@iou"])
        print(f"  [{i+1}/{len(files)}] {fn}  cells={len(cells)} "
              f"IoU={s['mean_iou']:.3f} (ceiling {q['mean_iou']:.3f})", flush=True)

    m = lambda x: float(np.mean(x)) if x else float("nan")
    summary = {"model": vlm.model_id, "grid": args.grid, "n_images": len(rows),
               "n_errors": n_err,
               "mean_iou": m(acc["iou"]), "recall@iou": m(acc["rec"]),
               "precision@iou": m(acc["prec"]), "fp_per_image": m(acc["fp"]),
               "grid_ceiling_iou": m(ceil)}
    json.dump(summary, open(args.out_json, "w"), indent=2, ensure_ascii=False)
    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    print("\n" + "=" * 62)
    print(f"SET-OF-MARKS VLM-ONLY ({len(rows)} images, {n_err} errors)")
    print(f"  mean IoU {summary['mean_iou']:.3f}   "
          f"grid ceiling {summary['grid_ceiling_iou']:.3f}")
    print(f"  recall {summary['recall@iou']:.3f}  precision {summary['precision@iou']:.3f}"
          f"  FP {summary['fp_per_image']:.2f}")
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
