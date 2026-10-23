"""
Re-score the Claude-only baselines OFFLINE from their saved raw responses.

Why this exists: the first 100-image runs were launched before the coordinate
convention was pinned down, so their summary JSONs decoded Claude's polygons on
the 1000x1000 normalised grid. Claude Opus 4.8 actually emits pixel coordinates
(see the note in claude_only_baseline.py). Re-scoring is free -- every raw
response is on disk -- so no API calls are repeated.

It also reports BOTH decodings, so the size of the artifact is documented rather
than hidden.

Run:
  python rescore_claude.py --level county
  python rescore_claude.py --level township
"""

import os
import sys
import csv
import json
import argparse

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.gemini_only_baseline import polygons_to_mask
from Extraction_v3.coord_decode import decode_regions as decode_auto
from Extraction_v3.claude_only_baseline import polygons_to_mask_pixel, FOUNDRY_MODEL
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    load_ground_truth_county_masks,
    clean_json_text,
    resize_for_gemini,
    NON_COUNTY_CLASS_NAMES,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
    GEMINI_MAX_DIM,
)


def main():
    ap = argparse.ArgumentParser(description="Offline re-score of the Claude VLM-only baselines")
    ap.add_argument("--level", choices=["county", "township"], default="county")
    ap.add_argument("--raw_dir", type=str, default=None)
    ap.add_argument("--out_csv", type=str, default=None)
    ap.add_argument("--out_json", type=str, default=None)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    level = args.level
    raw_dir = args.raw_dir or f"claude_{'only' if level == 'county' else 'township'}_raw"
    out_csv = args.out_csv or f"claude_{level}_per_image_pixel.csv"
    out_json = args.out_json or f"claude_{level}_summary_pixel.json"

    class_names, n_counties = build_class_names(DATASET_DIR)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    if level == "county":
        name_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
        township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    else:
        name_set = set(class_names[n_counties:])

    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]][: args.limit]

    rows = []
    acc = {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    norm_iou = []  # the superseded normalised-grid decoding, for the record
    modes = {}
    n_missing = n_unparsable = 0

    for i, fname in enumerate(file_names):
        raw_path = os.path.join(raw_dir, f"{i:03d}.txt")
        img_path = os.path.join(valid_dir, fname)
        if not os.path.exists(raw_path) or not os.path.exists(img_path):
            n_missing += 1
            continue
        raw = open(raw_path, encoding="utf-8").read()
        if raw.startswith("API_ERROR"):
            n_missing += 1
            continue
        try:
            regions = json.loads(clean_json_text(raw)).get("regions", [])
        except Exception:
            n_unparsable += 1
            regions = []

        image_rgb = np.array(Image.open(img_path).convert("RGB"))
        H, W = image_rgb.shape[:2]
        sent, _ = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)

        if level == "county":
            gt, _ = load_ground_truth_county_masks(
                coco_ann_path, fname, name_set, township_to_county, H, W)
            gt = {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES}
        else:
            gt, _ = load_ground_truth_township_masks(coco_ann_path, fname, name_set, H, W)

        decoded, mode = decode_auto(regions, H, W, sent.shape[:2], mode="auto")
        pred = {n: m for n, m in decoded.items() if n in name_set}
        s = score_level(pred, gt, H, W, args.iou_thr)
        modes[mode] = modes.get(mode, 0) + 1

        pred_n = {n: m for n, m in polygons_to_mask(regions, H, W).items() if n in name_set}
        s_n = score_level(pred_n, gt, H, W, args.iou_thr)

        rows.append({"image": fname, "n_gt": s["n_gt"], "n_pred": s["n_pred"],
                     "mean_iou": s["mean_iou"], "recall": s["recall@iou"],
                     "precision": s["precision@iou"], "fp": s["fp_count"],
                     "top1": int(s["top1_correct"]),
                     "coord_mode": mode,
                     "mean_iou_normgrid": s_n["mean_iou"]})
        if s["n_gt"]:
            acc["iou"].append(s["mean_iou"]); acc["recall"].append(s["recall@iou"])
            acc["top1"].append(int(s["top1_correct"])); acc["pooled"].extend(s["per_gt_iou"].values())
            norm_iou.append(s_n["mean_iou"])
        if s["n_pred"]:
            acc["prec"].append(s["precision@iou"])
        acc["fp"].append(s["fp_count"])
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(file_names)}] running mean IoU={np.mean(acc['iou']):.3f}", flush=True)

    def m(x):
        return float(np.mean(x)) if x else float("nan")

    def sd(x):
        return float(np.std(x)) if x else float("nan")

    summary = {
        "method": f"claude_only_{level}", "model": FOUNDRY_MODEL,
        "coord_decoding": "auto (ground-truth-free per-response detection)",
        "coord_mode_counts": modes,
        "n_images": len(rows), "n_missing_or_api_error": n_missing,
        "n_unparsable": n_unparsable,
        level: {
            "macro_mean_iou": m(acc["iou"]), "macro_iou_std": sd(acc["iou"]),
            "micro_mean_iou": m(acc["pooled"]),
            "recall@iou": m(acc["recall"]), "precision@iou": m(acc["prec"]),
            "top1_accuracy": m(acc["top1"]),
            "avg_false_positives_per_image": m(acc["fp"]),
        },
        "superseded_normalised_grid_decoding": {"macro_mean_iou": m(norm_iou)},
    }
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    d = summary[level]
    print("\n" + "=" * 60)
    print(f"CLAUDE-ONLY ({level}, auto decoding {modes})  {len(rows)} images")
    print(f"  mean IoU (macro/micro): {d['macro_mean_iou']:.3f} / {d['micro_mean_iou']:.3f}"
          f"  (std {d['macro_iou_std']:.3f})")
    print(f"  recall@{args.iou_thr}: {d['recall@iou']:.3f}  precision@{args.iou_thr}: {d['precision@iou']:.3f}")
    print(f"  top-1 acc: {d['top1_accuracy']:.3f}   FP/image: {d['avg_false_positives_per_image']:.2f}")
    print(f"  [superseded normalised-grid decoding: {m(norm_iou):.3f}]")
    print(f"\nSummary -> {out_json}")


if __name__ == "__main__":
    main()
