"""
Claude-only baseline, TOWNSHIP level — the township counterpart of
claude_only_baseline.py, matching gpt_township_baseline.py.

Same images (COCO valid order), same rasteriser (polygons_to_mask), same scorer
(score_level), same GT loader (load_ground_truth_township_masks), and the SAME
prompt builder as the GPT township baseline (imported, not re-written), so the
only difference between the township VLM-only rows is the model/API.

Note: township names are keyed by bare name, so same-named townships in
different counties (中正區 etc.) merge in both GT and predictions — identical
treatment to the detector/pipeline scoring (known limitation, footnoted in the
paper).

Run:
  python claude_township_baseline.py --limit 2      # smoke test
  python claude_township_baseline.py --limit 100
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

from Extraction_v3.gpt_township_baseline import build_township_prompt
from Extraction_v3.claude_only_baseline import (
    build_foundry_client, claude_call, decode_regions, FOUNDRY_MODEL, MODEL_PRESETS,
)
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    resize_for_gemini,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
    GEMINI_MAX_DIM,
)

load_dotenv("/home/railohail/VLM_Extraction_Example/.env", override=False)

# Townships need far more polygons per image than counties, so give thinking +
# output more room than the county baseline's 16k.
TOWNSHIP_MAX_TOKENS = 32000


def main():
    ap = argparse.ArgumentParser(description="Claude-only township baseline (Anthropic Foundry)")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--model", type=str, default=FOUNDRY_MODEL, choices=sorted(MODEL_PRESETS))
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_csv", type=str, default="claude_township_per_image.csv")
    ap.add_argument("--out_json", type=str, default="claude_township_summary.json")
    ap.add_argument("--raw_dir", type=str, default="claude_township_raw")
    args = ap.parse_args()

    client = build_foundry_client(args.model)

    os.makedirs(args.raw_dir, exist_ok=True)
    class_names, n_counties = build_class_names(DATASET_DIR)
    township_set = set(class_names[n_counties:])
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    prompt = build_township_prompt(township_set, township_to_county)

    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]][: args.limit]
    print(f"[setup] {len(township_set)} townships; Foundry model {args.model}; "
          f"{len(file_names)} images; prompt {len(prompt)} chars")

    rows, acc = [], {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    n_api_errors = 0
    for i, fname in enumerate(file_names):
        path = os.path.join(valid_dir, fname)
        if not os.path.exists(path):
            continue
        image_rgb = np.array(Image.open(path).convert("RGB"))
        H, W = image_rgb.shape[:2]

        regions, raw, ok = claude_call(client, image_rgb, prompt, max_tokens=TOWNSHIP_MAX_TOKENS, model=args.model)
        with open(os.path.join(args.raw_dir, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write(raw)
        if not ok:
            n_api_errors += 1
            print(f"  [{i+1}/{len(file_names)}] {fname}  API error -> skipped", flush=True)
            continue

        sent, _ = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)
        pred = decode_regions(regions, H, W, sent.shape[:2])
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
        "method": "claude_only_township", "model": args.model,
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
    print(f"CLAUDE-ONLY (township)  {len(rows)} images  [{n_api_errors} API errors]")
    print(f"  mean IoU (macro/micro): {t['macro_mean_iou']:.3f} / {t['micro_mean_iou']:.3f}")
    print(f"  recall@{args.iou_thr}: {t['recall@iou']:.3f}  precision@{args.iou_thr}: {t['precision@iou']:.3f}")
    print(f"  top-1 acc: {t['top1_accuracy']:.3f}   FP/image: {t['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
