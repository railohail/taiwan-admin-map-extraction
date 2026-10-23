"""
Re-score a VLM-only baseline (GPT or Gemini) offline from its saved raw
responses, using the FIXED ground-truth loader (gt_county_masks.py — spatial
disambiguation of township names that exist in multiple counties).

Produces the same per-image CSV and summary JSON as the original baseline
scripts, so the numbers are drop-in replacements. No API calls.

Run (after the live baseline run has finished):
  python rescore_vlm_only.py --raw_dir gpt_only_raw \
      --out_csv gpt_only_per_image.csv --out_json gpt_only_summary.json --tag gpt
  python rescore_vlm_only.py --raw_dir gemini_only_raw \
      --out_csv gemini_only_per_image.csv --out_json gemini_only_summary.json --tag gemini
"""

import os
import re
import sys
import csv
import json
import argparse

import numpy as np

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.gemini_only_baseline import polygons_to_mask
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.gt_county_masks import load_ground_truth_county_masks_fixed
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    clean_json_text,
    NON_COUNTY_CLASS_NAMES,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
)


def main():
    ap = argparse.ArgumentParser(description="Offline re-score of a VLM-only baseline with fixed GT")
    ap.add_argument("--raw_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--tag", type=str, default="vlm", help="method tag for the summary JSON")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    args = ap.parse_args()

    from PIL import Image

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]]

    raw_files = sorted(f for f in os.listdir(args.raw_dir) if re.fullmatch(r"\d+\.txt", f))
    print(f"[setup] {len(raw_files)} raw responses in {args.raw_dir}")

    rows, acc = [], {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    n_api_errors = 0
    for rf in raw_files:
        idx = int(rf[:-4])
        if idx >= len(file_names):
            continue
        fname = file_names[idx]
        raw = open(os.path.join(args.raw_dir, rf), encoding="utf-8").read()
        if raw.startswith("API_ERROR"):
            n_api_errors += 1
            continue
        try:
            regions = json.loads(clean_json_text(raw)).get("regions", [])
        except Exception:
            regions = []  # parse failure IS scored as zero, same as the live scripts

        with Image.open(os.path.join(valid_dir, fname)) as im:
            W, H = im.size
        pred = polygons_to_mask(regions, H, W)
        pred = {n: m for n, m in pred.items() if n in county_set}
        gt, _ = load_ground_truth_county_masks_fixed(
            coco_ann_path, fname, county_set, township_to_county, H, W)
        gt = {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES}

        s = score_level(pred, gt, H, W, args.iou_thr)
        rows.append({"image": fname, "n_gt": s["n_gt"], "n_pred": s["n_pred"],
                     "mean_iou": s["mean_iou"], "recall": s["recall@iou"],
                     "precision": s["precision@iou"], "fp": s["fp_count"],
                     "top1": int(s["top1_correct"])})
        if s["n_gt"]:
            acc["iou"].append(s["mean_iou"]); acc["recall"].append(s["recall@iou"])
            acc["top1"].append(int(s["top1_correct"])); acc["pooled"].extend(s["per_gt_iou"].values())
        if s["n_pred"]:
            acc["prec"].append(s["precision@iou"])
        acc["fp"].append(s["fp_count"])
        print(f"  [{idx:03d}] {fname}  n_pred={s['n_pred']} IoU={s['mean_iou']:.3f}")

    def m(x):
        return float(np.mean(x)) if x else float("nan")

    def sd(x):
        return float(np.std(x)) if x else float("nan")

    summary = {
        "method": f"{args.tag}_only_county_rescored_fixed_gt",
        "n_images": len(rows), "n_api_errors": n_api_errors,
        "county": {
            "macro_mean_iou": m(acc["iou"]), "macro_iou_std": sd(acc["iou"]),
            "micro_mean_iou": m(acc["pooled"]),
            "recall@iou": m(acc["recall"]), "precision@iou": m(acc["prec"]),
            "top1_accuracy": m(acc["top1"]),
            "avg_false_positives_per_image": m(acc["fp"]),
        },
    }
    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    c = summary["county"]
    print("\n" + "=" * 56)
    print(f"{args.tag.upper()}-ONLY rescored (fixed GT)  {len(rows)} images  [{n_api_errors} API errors]")
    print(f"  mean IoU (macro/micro): {c['macro_mean_iou']:.3f} / {c['micro_mean_iou']:.3f}  (std {c['macro_iou_std']:.3f})")
    print(f"  recall@{args.iou_thr}: {c['recall@iou']:.3f}  precision@{args.iou_thr}: {c['precision@iou']:.3f}")
    print(f"  top-1 acc: {c['top1_accuracy']:.3f}   FP/image: {c['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
