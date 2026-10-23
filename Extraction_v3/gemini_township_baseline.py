"""
Gemini-only baseline, TOWNSHIP level — the Gemini counterpart of
gpt_township_baseline.py. Imports the prompt builder from the GPT version so
the only difference between the township VLM-only rows is the model/API.

Quota note: ~1 Gemini call per image, from the same 250/day free-tier quota as
the pipeline — run only when no pipeline batch is in flight.

Run:
  python gemini_township_baseline.py --limit 2      # smoke test
  python gemini_township_baseline.py --limit 100
"""

import os
import sys
import csv
import json
import argparse

import numpy as np
from PIL import Image
from dotenv import load_dotenv

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.gemini_only_baseline import polygons_to_mask, gemini_call
from Extraction_v3.gpt_township_baseline import build_township_prompt
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
    GEMINI_MODEL,
)

load_dotenv("/home/railohail/VLM_Extraction_Example/Extraction_v3/.env", override=False)


def main():
    ap = argparse.ArgumentParser(description="Gemini-only township baseline")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_csv", type=str, default="gemini_township_per_image.csv")
    ap.add_argument("--out_json", type=str, default="gemini_township_summary.json")
    ap.add_argument("--raw_dir", type=str, default="gemini_township_raw")
    ap.add_argument("--only", type=str, default=None,
                    help="text file of image filenames (one per line) to run; used "
                         "to retry the images whose first attempt hit an API error, "
                         "keeping their original --limit indices so raw responses "
                         "land in the same slots")
    args = ap.parse_args()

    api_key = os.environ.get("API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError("Missing API_KEY in Extraction_v3/.env")
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    g_model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"temperature": 0, "response_mime_type": "application/json"},
    )

    os.makedirs(args.raw_dir, exist_ok=True)
    class_names, n_counties = build_class_names(DATASET_DIR)
    township_set = set(class_names[n_counties:])
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    prompt = build_township_prompt(township_set, township_to_county)

    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]][: args.limit]
    if args.only:
        with open(args.only) as f:
            wanted = {ln.strip() for ln in f if ln.strip()}
        # keep the original index so raw/<idx>.txt stays aligned with the first run
        file_names = [(i, n) for i, n in enumerate(file_names) if n in wanted]
        print(f"[setup] retrying {len(file_names)} of {args.limit} images "
              f"from {args.only}", flush=True)
    else:
        file_names = list(enumerate(file_names))
    print(f"[setup] {len(township_set)} townships; Gemini model {GEMINI_MODEL}; "
          f"{len(file_names)} images; prompt {len(prompt)} chars", flush=True)

    rows, acc = [], {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    n_api_errors = 0
    for i, fname in file_names:
        path = os.path.join(valid_dir, fname)
        if not os.path.exists(path):
            continue
        image_rgb = np.array(Image.open(path).convert("RGB"))
        H, W = image_rgb.shape[:2]

        regions, raw, ok = gemini_call(g_model, image_rgb, prompt)
        with open(os.path.join(args.raw_dir, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write(raw)
        if not ok:
            n_api_errors += 1
            print(f"  [{i+1}/{len(file_names)}] {fname}  API error -> skipped", flush=True)
            continue

        pred = polygons_to_mask(regions, H, W)
        pred = {n: m for n, m in pred.items() if n in township_set}
        gt, _ = load_ground_truth_township_masks(coco_ann_path, fname, township_set, H, W)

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
        print(f"  [{i+1}/{len(file_names)}] {fname}  n_pred={s['n_pred']} n_gt={s['n_gt']} "
              f"IoU={s['mean_iou']:.3f}", flush=True)

    def m(x):
        return float(np.mean(x)) if x else float("nan")

    def sd(x):
        return float(np.std(x)) if x else float("nan")
    summary = {
        "method": "gemini_only_township", "model": GEMINI_MODEL,
        "n_images": len(rows), "n_api_errors": n_api_errors,
        "township": {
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

    t = summary["township"]
    print("\n" + "=" * 56)
    print(f"GEMINI-ONLY (township)  {len(rows)} images  [{n_api_errors} API errors]")
    print(f"  mean IoU (macro/micro): {t['macro_mean_iou']:.3f} / {t['micro_mean_iou']:.3f}")
    print(f"  recall@{args.iou_thr}: {t['recall@iou']:.3f}  precision@{args.iou_thr}: {t['precision@iou']:.3f}")
    print(f"  top-1 acc: {t['top1_accuracy']:.3f}   FP/image: {t['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
