"""
Gemini-only baseline (county level).

Fair comparison to our detector: the SAME scorer (score_level, IoU vs GT) is used;
only the mask producer differs. Here Gemini is given the raw map + the list of
22 county names and asked to return a polygon for each county it sees. We
rasterize those polygons and score them against the COCO ground truth.

This is the "VLM-only" row of the main comparison. It is expected to score low —
that is the point (VLMs cannot trace administrative boundaries precisely).

Cost: one Gemini call per image. Smoke-test with --limit 2 first.

Run:
  python gemini_only_baseline.py --limit 2          # smoke test
  python gemini_only_baseline.py --limit 30 --out_json gemini_only_summary.json
"""

import os
import sys
import csv
import json
import argparse

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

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
    GEMINI_MODEL,
    GEMINI_MAX_DIM,
)

COORD_SCALE = 1000  # we ask Gemini for coordinates normalised to [0, COORD_SCALE]


def county_name_list():
    """(chinese, english) for the 22 real counties, from the dataset hierarchy."""
    hier = json.load(open(os.path.join(DATASET_DIR, "hierarchy_info.json")))
    out = []
    for c in hier["categories_l0"]:
        if c["name"] in NON_COUNTY_CLASS_NAMES:
            continue
        out.append((c["name"], c.get("english", "")))
    return out


def build_prompt(counties):
    listing = "\n".join(f"  - {zh}  ({en})" for zh, en in counties)
    return f"""
**ROLE**
You are analysing a Taiwan administrative map image.

**TASK**
Below is the list of Taiwan counties. For every county that is VISIBLE in this
map, trace its outline as a polygon. Use the visible shapes, colours, and printed
labels. Only include counties that actually appear in the map.

**COUNTIES**
{listing}

**COORDINATES**
Image coordinates are normalised to a {COORD_SCALE}x{COORD_SCALE} grid, origin at
the top-left corner, x to the right, y downward.

**OUTPUT**
Strict JSON, no commentary, no code fences:
{{
  "regions": [
    {{"name": "<county name in Traditional Chinese, exactly as listed>",
      "polygon": [[x, y], [x, y], ...]}}
  ]
}}
""".strip()


def polygons_to_mask(regions, H, W):
    """regions: list of {name, polygon}. Returns {name: bool[H,W]}."""
    masks = {}
    for r in regions:
        name = r.get("name")
        poly = r.get("polygon")
        if not name or not isinstance(poly, list) or len(poly) < 3:
            continue
        pts = []
        for p in poly:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                x = float(p[0]) / COORD_SCALE * W
                y = float(p[1]) / COORD_SCALE * H
                pts.append([x, y])
        if len(pts) < 3:
            continue
        if name not in masks:
            masks[name] = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(masks[name], [np.array(pts, dtype=np.int32)], 1)
    return {n: m.astype(bool) for n, m in masks.items() if m.any()}


def gemini_call(g_model, image_rgb, prompt, retries=3):
    """Returns (regions, raw_text, ok). ok=False means the API call itself failed
    (e.g. timeout) — those images are skipped, not scored as zero. A parse failure
    (ok=True, empty regions) IS scored as zero (Gemini produced unusable output)."""
    resized, _ = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)
    img = Image.fromarray(resized)
    last_err = None
    for _ in range(retries):
        try:
            resp = g_model.generate_content(
                [prompt, "Map image:", img],
                request_options={"timeout": 180},
            )
            raw = resp.text or ""
            try:
                data = json.loads(clean_json_text(raw))
                return data.get("regions", []), raw, True
            except Exception as e:
                return [], f"PARSE_ERROR: {e}\n{raw}", True
        except Exception as e:
            last_err = e
    return [], f"API_ERROR: {last_err}", False


def main():
    ap = argparse.ArgumentParser(description="Gemini-only county baseline")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_csv", type=str, default="gemini_only_per_image.csv")
    ap.add_argument("--out_json", type=str, default="gemini_only_summary.json")
    ap.add_argument("--raw_dir", type=str, default="gemini_only_raw")
    args = ap.parse_args()

    os.makedirs(args.raw_dir, exist_ok=True)
    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    counties = county_name_list()
    prompt = build_prompt(counties)

    api_key = os.environ.get("API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError("Missing API_KEY in .env")
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    g_model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"temperature": 0, "response_mime_type": "application/json"},
    )

    coco = json.load(open(coco_ann_path))
    file_names = [im["file_name"] for im in coco["images"]][: args.limit]
    print(f"[setup] {len(counties)} counties; Gemini model {GEMINI_MODEL}; {len(file_names)} images")

    rows, acc = [], {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    n_api_errors = 0
    for i, fname in enumerate(file_names):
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
            print(f"  [{i+1}/{len(file_names)}] {fname}  API error -> skipped")
            continue
        pred = polygons_to_mask(regions, H, W)
        pred = {n: m for n, m in pred.items() if n in county_set}  # keep valid county names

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
        "method": "gemini_only_county", "model": GEMINI_MODEL,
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
    print(f"GEMINI-ONLY (county)  {len(rows)} images")
    print(f"  mean IoU (macro/micro): {c['macro_mean_iou']:.3f} / {c['micro_mean_iou']:.3f}")
    print(f"  recall@{args.iou_thr}: {c['recall@iou']:.3f}  precision@{args.iou_thr}: {c['precision@iou']:.3f}")
    print(f"  top-1 acc: {c['top1_accuracy']:.3f}   FP/image: {c['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
