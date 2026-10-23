"""
GPT-only baseline (county level) — the Azure OpenAI counterpart of
gemini_only_baseline.py.

Deliberately imports the prompt, polygon rasterisation, and scorer FROM the
Gemini baseline, so the ONLY difference between the two VLM-only rows is the
model/API. Same images, same prompt, same scoring.

Run:
  python gpt_only_baseline.py --limit 2      # smoke test
  python gpt_only_baseline.py --limit 100    # matched baseline run
"""

import os
import sys
import csv
import io
import json
import base64
import argparse

import numpy as np
from PIL import Image
from dotenv import load_dotenv

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

# Identical prompt / rasterisation / scoring as the Gemini baseline.
from Extraction_v3.gemini_only_baseline import (
    county_name_list,
    build_prompt,
    polygons_to_mask,
)
from Extraction_v3.eval_pipeline_full_valid import score_level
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

# The Azure key lives in the repo-root .env (AZURE_API_KEY).
load_dotenv("/home/railohail/VLM_Extraction_Example/.env", override=False)

AZURE_ENDPOINT = "https://railohail-2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-5.6-sol"
AZURE_API_VERSION = "2024-12-01-preview"


def image_to_data_url(image_array):
    buf = io.BytesIO()
    Image.fromarray(image_array).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def gpt_call(client, image_rgb, prompt, retries=3):
    """Returns (regions, raw_text, ok). ok=False -> API failure (skipped, not scored)."""
    resized, _ = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)
    content = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "Map image:"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(resized)}},
    ]
    last_err = None
    for _ in range(retries):
        try:
            completion = client.chat.completions.create(
                model=AZURE_DEPLOYMENT,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                max_completion_tokens=16384,
                timeout=180,
            )
            raw = completion.choices[0].message.content or ""
            try:
                data = json.loads(clean_json_text(raw))
                return data.get("regions", []), raw, True
            except Exception as e:
                return [], f"PARSE_ERROR: {e}\n{raw}", True
        except Exception as e:
            last_err = e
    return [], f"API_ERROR: {last_err}", False


def main():
    ap = argparse.ArgumentParser(description="GPT-only county baseline (Azure OpenAI)")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_csv", type=str, default="gpt_only_per_image.csv")
    ap.add_argument("--out_json", type=str, default="gpt_only_summary.json")
    ap.add_argument("--raw_dir", type=str, default="gpt_only_raw")
    args = ap.parse_args()

    api_key = os.environ.get("AZURE_API_KEY")
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError("Missing AZURE_API_KEY in /home/railohail/VLM_Extraction_Example/.env")
    from openai import AzureOpenAI
    client = AzureOpenAI(
        api_version=AZURE_API_VERSION,
        azure_endpoint=AZURE_ENDPOINT,
        api_key=api_key,
    )

    os.makedirs(args.raw_dir, exist_ok=True)
    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    counties = county_name_list()
    prompt = build_prompt(counties)

    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]][: args.limit]
    print(f"[setup] {len(counties)} counties; Azure model {AZURE_DEPLOYMENT}; {len(file_names)} images")

    rows, acc = [], {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    n_api_errors = 0
    for i, fname in enumerate(file_names):
        path = os.path.join(valid_dir, fname)
        if not os.path.exists(path):
            continue
        image_rgb = np.array(Image.open(path).convert("RGB"))
        H, W = image_rgb.shape[:2]

        regions, raw, ok = gpt_call(client, image_rgb, prompt)
        with open(os.path.join(args.raw_dir, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write(raw)
        if not ok:
            n_api_errors += 1
            print(f"  [{i+1}/{len(file_names)}] {fname}  API error -> skipped")
            continue

        pred = polygons_to_mask(regions, H, W)
        pred = {n: m for n, m in pred.items() if n in county_set}
        gt, _ = load_ground_truth_county_masks(coco_ann_path, fname, county_set, township_to_county, H, W)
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
        print(f"  [{i+1}/{len(file_names)}] {fname}  n_pred={s['n_pred']} IoU={s['mean_iou']:.3f}")

    def m(x):
        return float(np.mean(x)) if x else float("nan")
    summary = {
        "method": "gpt_only_county", "model": AZURE_DEPLOYMENT,
        "n_images": len(rows), "n_api_errors": n_api_errors,
        "county": {
            "macro_mean_iou": m(acc["iou"]), "micro_mean_iou": m(acc["pooled"]),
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
    print(f"GPT-ONLY (county)  {len(rows)} images  [{n_api_errors} API errors]")
    print(f"  mean IoU (macro/micro): {c['macro_mean_iou']:.3f} / {c['micro_mean_iou']:.3f}")
    print(f"  recall@{args.iou_thr}: {c['recall@iou']:.3f}  precision@{args.iou_thr}: {c['precision@iou']:.3f}")
    print(f"  top-1 acc: {c['top1_accuracy']:.3f}   FP/image: {c['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
