"""
Batch evaluation over the FULL Taiwan validation set.

Runs the joint RF-DETR detector on every image in the held-out `valid` split and
scores the predicted county/township masks against the COCO ground truth.

Reports, per level (county + township), both per-image and aggregated:
  - IoU vs ground truth (mean over GT regions; misses count as 0)
  - recall@IoU and precision@IoU
  - top-class accuracy: is the single largest predicted region the same as the
    largest GT region, and is the top-K largest GT regions recovered
  - false positives: predicted regions whose class is absent from the GT
    (over-predictions)

This evaluates the DETECTOR stage (no Gemini calls -> free, full-set). The same
scorer (score_level) can grade VLM-refined masks later by loading masks from a
results dir instead of running the detector.

Run:
  cd /home/railohail/VLM_Extraction_Example/Extraction_v3
  python eval_pipeline_full_valid.py                 # full valid set
  python eval_pipeline_full_valid.py --limit 20      # quick smoke test
"""

import os
import sys
import csv
import json
import argparse

import numpy as np
from PIL import Image

# The pipeline modules import each other as `Extraction_v3.<module>`, so the
# parent dir must be importable; sub2sup paths are needed for the detector helper.
sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

# Reuse the pipeline's own helpers so conventions match exactly.
# (Importing these pins CUDA_VISIBLE_DEVICES=1 and loads the .env.)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    collect_detections,
    aggregate_per_county,
    denoise_county_dict,
    load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES,
    DATASET_DIR,
    CHECKPOINT,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
    build_per_township_masks,
    denoise_components_only,
)
from extract_township_mask_and_fit_shapefile import load_model, iou


def _nonempty(masks):
    return {n: m for n, m in masks.items() if m is not None and m.any()}


def score_level(pred_masks, gt_masks, H, W, iou_thr=0.5, topk=3):
    """Score one level (county or township) for one image.

    pred_masks / gt_masks: {name: bool[H,W]}.
    """
    pred_masks = _nonempty(pred_masks)
    gt_masks = _nonempty(gt_masks)
    gt_names = list(gt_masks)
    pred_names = list(pred_masks)
    zeros = np.zeros((H, W), dtype=bool)

    # Per-GT-region IoU (a missed region contributes IoU 0).
    per_gt_iou = {n: iou(pred_masks.get(n, zeros), gt_masks[n]) for n in gt_names}
    iou_vals = list(per_gt_iou.values())
    mean_iou = float(np.mean(iou_vals)) if iou_vals else float("nan")

    n_detected = sum(1 for v in iou_vals if v >= iou_thr)
    recall = n_detected / len(gt_names) if gt_names else float("nan")

    # Precision@IoU: a predicted region "matches" if its same-named GT region
    # overlaps it at >= threshold.
    matched_pred = sum(
        1 for n in pred_names if n in gt_masks and iou(pred_masks[n], gt_masks[n]) >= iou_thr
    )
    precision = matched_pred / len(pred_names) if pred_names else float("nan")

    # False positives: predicted classes that are not present in the GT at all.
    fp_names = [n for n in pred_names if n not in gt_masks]
    fp_count = len(fp_names)

    # Top-class accuracy by area.
    def top_by_area(masks, k):
        return [n for n, _ in sorted(
            ((n, int(m.sum())) for n, m in masks.items()),
            key=lambda kv: kv[1], reverse=True)[:k]]

    gt_top = top_by_area(gt_masks, topk)
    pred_top1 = top_by_area(pred_masks, 1)
    top1_correct = bool(gt_top and pred_top1 and gt_top[0] == pred_top1[0])
    # Top-K GT regions recovered at IoU threshold.
    topk_recall = (
        sum(1 for n in gt_top if per_gt_iou.get(n, 0.0) >= iou_thr) / len(gt_top)
        if gt_top else float("nan")
    )

    return {
        "n_gt": len(gt_names),
        "n_pred": len(pred_names),
        "mean_iou": mean_iou,
        "recall@iou": recall,
        "precision@iou": precision,
        "fp_count": fp_count,
        "fp_names": fp_names,
        "top1_correct": top1_correct,
        f"top{topk}_recall": topk_recall,
        "per_gt_iou": per_gt_iou,
    }


def main():
    ap = argparse.ArgumentParser(description="Batch detector eval over full Taiwan valid set")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images (0 = all)")
    ap.add_argument("--threshold", type=float, default=0.2, help="detector confidence threshold")
    ap.add_argument("--iou_thr", type=float, default=0.5, help="IoU threshold for recall/precision")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--checkpoint", type=str, default=CHECKPOINT,
                    help="detector checkpoint to evaluate (default = original colored-only)")
    ap.add_argument("--out_csv", type=str, default="eval_full_valid_per_image.csv")
    ap.add_argument("--out_json", type=str, default="eval_full_valid_summary.json")
    ap.add_argument("--images_from", type=str, default=None,
                    help="CSV whose 'image' column restricts evaluation to a subset "
                         "(for matched-subset comparisons against the VLM rows)")
    ap.add_argument("--out_region_csv", type=str, default=None,
                    help="also write one row per ground-truth region (name, level, "
                         "area fraction, IoU) for stratified / per-county analysis")
    args = ap.parse_args()

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")

    print(f"[setup] {len(class_names)} classes ({n_counties} counties); loading model...")
    print(f"[setup] checkpoint: {args.checkpoint}")
    model = load_model("joint", args.checkpoint, len(class_names))

    with open(coco_ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    file_names = [im["file_name"] for im in coco["images"]]
    if args.images_from:
        with open(args.images_from) as f:
            keep = {r["image"] for r in csv.DictReader(f)}
        file_names = [n for n in file_names if n in keep]
        print(f"[setup] restricted to {len(file_names)} images from {args.images_from}")
    if args.limit:
        file_names = file_names[: args.limit]
    print(f"[setup] evaluating {len(file_names)} validation images")

    rows = []
    region_rows = []
    viol_fracs = []
    cty_acc = {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "topk": [], "pooled_iou": []}
    twn_acc = {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "topk": [], "pooled_iou": []}

    for i, fname in enumerate(file_names):
        img_path = os.path.join(valid_dir, fname)
        if not os.path.exists(img_path):
            continue
        image = Image.open(img_path).convert("RGB")
        image_rgb = np.array(image)
        H, W = image_rgb.shape[:2]

        detections = model.predict(image, threshold=args.threshold)
        dets = collect_detections(detections, class_names, n_counties)
        kept = {d["index"] for d in dets}  # detector-only: keep everything

        # Predicted county masks.
        per_county, _ = aggregate_per_county(dets, kept, township_to_county, H, W)
        pred_cty = {n: info["mask"] for n, info in per_county.items()
                    if n not in NON_COUNTY_CLASS_NAMES}
        pred_cty, _ = denoise_county_dict(pred_cty, "cty_pred")

        # Predicted township masks.
        pred_twn = build_per_township_masks(dets, kept)
        pred_twn, _ = denoise_components_only(pred_twn, "twn_pred")

        # Ground truth.
        gt_cty, _ = load_ground_truth_county_masks(
            coco_ann_path, fname, county_set, township_to_county, H, W)
        gt_cty = {n: m for n, m in gt_cty.items() if n not in NON_COUNTY_CLASS_NAMES}
        gt_twn, _ = load_ground_truth_township_masks(coco_ann_path, fname, township_set, H, W)

        cty = score_level(pred_cty, gt_cty, H, W, args.iou_thr, args.topk)
        twn = score_level(pred_twn, gt_twn, H, W, args.iou_thr, args.topk)

        # Hierarchical containment, ground-truth-free: the fraction of each
        # predicted township's area lying outside its predicted parent county.
        # This is the detector-only baseline for the same quantity the paper
        # reports after refinement.
        img_viol = []
        for tname, tmask in pred_twn.items():
            if not tmask.any():
                continue
            parents = township_to_county.get(tname)
            if not parents:
                continue
            parent = parents[0] if isinstance(parents, (list, tuple)) else parents
            cmask = pred_cty.get(parent)
            if cmask is None:
                continue
            img_viol.append(float(np.logical_and(tmask, ~cmask).sum()) / float(tmask.sum()))
        img_viol_mean = float(np.mean(img_viol)) if img_viol else float("nan")
        if img_viol:
            viol_fracs.append(img_viol_mean)

        # Per-region records: lets IoU be stratified by region size and pooled
        # per administrative unit, instead of only reported as a global mean.
        if args.out_region_csv:
            for level, res, gt in (("county", cty, gt_cty), ("township", twn, gt_twn)):
                for rname, riou in res["per_gt_iou"].items():
                    gm = gt.get(rname)
                    area = int(gm.sum()) if gm is not None else 0
                    region_rows.append({
                        "image": fname, "level": level, "region": rname,
                        "gt_area_px": area, "gt_area_frac": area / float(H * W),
                        "iou": riou,
                        "parent_county": (township_to_county.get(rname) or [""])[0]
                        if level == "township" else rname,
                    })

        rows.append({
            "image": fname,
            "cty_n_gt": cty["n_gt"], "cty_n_pred": cty["n_pred"],
            "cty_mean_iou": cty["mean_iou"], "cty_recall": cty["recall@iou"],
            "cty_precision": cty["precision@iou"], "cty_fp": cty["fp_count"],
            "cty_top1": int(cty["top1_correct"]), f"cty_top{args.topk}_recall": cty[f"top{args.topk}_recall"],
            "twn_n_gt": twn["n_gt"], "twn_n_pred": twn["n_pred"],
            "twn_mean_iou": twn["mean_iou"], "twn_recall": twn["recall@iou"],
            "twn_precision": twn["precision@iou"], "twn_fp": twn["fp_count"],
            "twn_top1": int(twn["top1_correct"]), f"twn_top{args.topk}_recall": twn[f"top{args.topk}_recall"],
            "containment_violation": img_viol_mean,
        })

        for acc, res in ((cty_acc, cty), (twn_acc, twn)):
            if res["n_gt"]:
                acc["iou"].append(res["mean_iou"])
                acc["recall"].append(res["recall@iou"])
                acc["top1"].append(int(res["top1_correct"]))
                acc["topk"].append(res[f"top{args.topk}_recall"])
                acc["pooled_iou"].extend(res["per_gt_iou"].values())
            if res["n_pred"]:
                acc["prec"].append(res["precision@iou"])
            acc["fp"].append(res["fp_count"])

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(file_names)}] {fname}  "
                  f"cty IoU={cty['mean_iou']:.3f} twn IoU={twn['mean_iou']:.3f}")

    def nanmean(x):
        return float(np.mean(x)) if x else float("nan")

    def summarize(acc):
        return {
            "macro_mean_iou": nanmean(acc["iou"]),         # mean over images
            "micro_mean_iou": nanmean(acc["pooled_iou"]),  # mean over all GT regions
            "recall@iou": nanmean(acc["recall"]),
            "precision@iou": nanmean(acc["prec"]),
            "top1_accuracy": nanmean(acc["top1"]),
            f"top{args.topk}_recall": nanmean(acc["topk"]),
            "avg_false_positives_per_image": nanmean(acc["fp"]),
            "total_false_positives": int(np.sum(acc["fp"])) if acc["fp"] else 0,
        }

    summary = {
        "config": {
            "n_images": len(rows), "threshold": args.threshold,
            "iou_thr": args.iou_thr, "topk": args.topk,
            "checkpoint": args.checkpoint, "dataset_dir": DATASET_DIR,
            "stage": "detector_only",
        },
        "county": summarize(cty_acc),
        "township": summarize(twn_acc),
        "containment_violation_mean": nanmean(viol_fracs),
        "containment_violation_n_images": len(viol_fracs),
    }

    # Write outputs.
    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    if args.out_region_csv and region_rows:
        with open(args.out_region_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
            w.writeheader()
            w.writerows(region_rows)

    print("\n" + "=" * 64)
    print(f"DETECTOR-ONLY EVAL  ({len(rows)} images, IoU thr={args.iou_thr})")
    print("=" * 64)
    for level in ("county", "township"):
        s = summary[level]
        print(f"\n[{level}]")
        print(f"  mean IoU (macro/micro): {s['macro_mean_iou']:.3f} / {s['micro_mean_iou']:.3f}")
        print(f"  recall@{args.iou_thr}: {s['recall@iou']:.3f}   precision@{args.iou_thr}: {s['precision@iou']:.3f}")
        print(f"  top-1 class acc: {s['top1_accuracy']:.3f}   top-{args.topk} recall: {s[f'top{args.topk}_recall']:.3f}")
        print(f"  false positives: {s['avg_false_positives_per_image']:.2f}/image ({s['total_false_positives']} total)")
    print(f"\ncontainment violation (township area outside parent county): "
          f"{summary['containment_violation_mean']:.4f} "
          f"over {summary['containment_violation_n_images']} images")
    print(f"\nPer-image CSV -> {args.out_csv}")
    print(f"Summary JSON  -> {args.out_json}")
    if args.out_region_csv and region_rows:
        print(f"Per-region CSV -> {args.out_region_csv} ({len(region_rows)} regions)")


if __name__ == "__main__":
    main()
