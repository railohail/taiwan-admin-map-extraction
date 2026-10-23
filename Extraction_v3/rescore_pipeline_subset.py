"""
Re-score the saved full-pipeline masks on an arbitrary image subset.

Needed because `run_full_pipeline_batch.py` writes only IoU and FP to its
per-image CSV -- recall/precision exist solely as aggregates over whatever set
that run covered. Adding the Gemini township baseline shrank the matched
township set from 98 to 83 images, so the pipeline's recall/precision had to be
recomputed on the smaller set rather than carried over (mixing them would break
the matched-images rule).

Reads the final masks the pipeline already wrote to disk
(`s2/masks_counties_filled`, `s2/masks_townships_filled`) -- no API calls, no
detector inference.

Run:
  python rescore_pipeline_subset.py --images_from claude_township_per_image_pixel.csv \
      --intersect gemini_township_per_image.csv gpt_township_per_image.csv \
                  eval_plus_matched100_fixedgt_per_image.csv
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

from Extraction_v3.run_full_pipeline_batch import load_masks_dir, V3_DIR

BATCH_ROOT = os.path.join(V3_DIR, "results_v3", "batch_pipeline")
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
)


def safe_name_map(names):
    """The pipeline writes <name>.png; recover name from stem where possible."""
    return {n: n for n in names}


def main():
    ap = argparse.ArgumentParser(description="Re-score saved pipeline masks on an image subset")
    ap.add_argument("--images_from", required=True,
                    help="CSV whose 'image' column seeds the subset")
    ap.add_argument("--intersect", nargs="*", default=[],
                    help="further CSVs to intersect with (matched-images rule)")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_json", default="pipeline_subset_summary.json")
    ap.add_argument("--out_csv", default=None,
                    help="also write per-image scores here (needed for paired bootstrap CIs)")
    ap.add_argument("--batch_root", default=BATCH_ROOT,
                    help="pipeline output root (per-backend: results_v3/batch_pipeline_<vlm>)")
    args = ap.parse_args()
    globals()["BATCH_ROOT"] = args.batch_root
    print(f"[setup] batch root: {BATCH_ROOT}")

    def images(f):
        return {r["image"] for r in csv.DictReader(open(f))}

    keep = images(args.images_from)
    for f in args.intersect:
        keep &= images(f)
    keep = sorted(keep)
    print(f"[setup] matched subset: {len(keep)} images")

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    name_map = safe_name_map(county_set | township_set)

    acc = {lvl: {"iou": [], "rec": [], "prec": [], "fp": []} for lvl in ("county", "township")}
    per_image = []
    n_used = n_skipped = 0

    for fname in keep:
        stem = os.path.splitext(fname)[0]
        s2 = os.path.join(BATCH_ROOT, stem, "s2")
        cty_dir = os.path.join(s2, "masks_counties_filled")
        twn_dir = os.path.join(s2, "masks_townships_filled")
        img_path = os.path.join(valid_dir, fname)
        if not os.path.isdir(cty_dir) or not os.path.exists(img_path):
            n_skipped += 1
            continue

        H, W = np.array(Image.open(img_path).convert("RGB")).shape[:2]
        pred_c = {n: m for n, m in load_masks_dir(cty_dir, name_map).items() if n in county_set}
        pred_t = {n: m for n, m in load_masks_dir(twn_dir, name_map).items() if n in township_set}

        gt_c, _ = load_ground_truth_county_masks(
            coco_ann_path, fname, county_set, township_to_county, H, W)
        gt_c = {n: m for n, m in gt_c.items() if n not in NON_COUNTY_CLASS_NAMES}
        gt_t, _ = load_ground_truth_township_masks(coco_ann_path, fname, township_set, H, W)

        row = {"image": fname}
        for lvl, pred, gt in (("county", pred_c, gt_c), ("township", pred_t, gt_t)):
            s = score_level(pred, gt, H, W, args.iou_thr)
            acc[lvl]["fp"].append(s["fp_count"])
            if s["n_gt"]:
                acc[lvl]["iou"].append(s["mean_iou"]); acc[lvl]["rec"].append(s["recall@iou"])
            if s["n_pred"]:
                acc[lvl]["prec"].append(s["precision@iou"])
            p = "cty" if lvl == "county" else "twn"
            row.update({
                f"{p}_n_gt": s["n_gt"], f"{p}_n_pred": s["n_pred"],
                f"{p}_mean_iou": s["mean_iou"] if s["n_gt"] else "",
                f"{p}_recall": s["recall@iou"] if s["n_gt"] else "",
                f"{p}_precision": s["precision@iou"] if s["n_pred"] else "",
                f"{p}_fp": s["fp_count"],
            })
        per_image.append(row)
        n_used += 1
        if n_used % 20 == 0:
            print(f"  {n_used}/{len(keep)}", flush=True)

    m = lambda x: float(np.mean(x)) if x else float("nan")
    summary = {"method": "full_pipeline_final", "n_images": n_used, "n_skipped": n_skipped,
               "subset_source": args.images_from, "intersected_with": args.intersect}
    for lvl in ("county", "township"):
        summary[lvl] = {"mean_iou": m(acc[lvl]["iou"]), "recall@iou": m(acc[lvl]["rec"]),
                        "precision@iou": m(acc[lvl]["prec"]),
                        "avg_false_positives_per_image": m(acc[lvl]["fp"])}
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    if args.out_csv and per_image:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
            w.writeheader()
            w.writerows(per_image)
        print(f"Per-image -> {args.out_csv}")

    print("\n" + "=" * 56)
    print(f"FULL PIPELINE re-scored on {n_used} matched images ({n_skipped} skipped)")
    for lvl in ("county", "township"):
        d = summary[lvl]
        print(f"  {lvl:9s} IoU {d['mean_iou']:.3f}  rec {d['recall@iou']:.3f}  "
              f"prec {d['precision@iou']:.3f}  FP {d['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
