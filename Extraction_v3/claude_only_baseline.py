"""
Claude-only baseline (county level) — the Anthropic Foundry counterpart of
gemini_only_baseline.py and gpt_only_baseline.py.

Deliberately imports the prompt, polygon rasterisation, and scorer FROM the
Gemini baseline, so the ONLY difference between the three VLM-only rows is the
model/API. Same images, same prompt, same content ordering, same scoring.

Model: claude-opus-4-8 via AnthropicFoundry (Azure). Adaptive thinking is left
ON (the model's recommended default) so the comparison is model-default vs
model-default against Gemini and GPT, both of which reason internally by
default. Note Opus 4.8 runs WITHOUT thinking if the parameter is omitted, so it
is set explicitly.

Run:
  python claude_only_baseline.py --limit 2      # smoke test
  python claude_only_baseline.py --limit 100    # matched baseline run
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

# The Foundry key lives in the repo-root .env (FOUNDRY_API_KEY).
load_dotenv("/home/railohail/VLM_Extraction_Example/.env", override=False)

FOUNDRY_ENDPOINT = "https://ncu-ai.services.ai.azure.com/anthropic/"
FABLE_ENDPOINT = "https://panda-mrx7iixq-eastus2.services.ai.azure.com/anthropic/"
FOUNDRY_MODEL = "claude-opus-4-8"  # default kept so earlier runs stay reproducible
CLAUDE_MAX_TOKENS = 16000  # thinking + response share this budget

# Each Anthropic model is served from a different Foundry deployment with its own
# key. claude-opus-4-8 is a *legacy* model in Anthropic's current lineup;
# claude-fable-5 is the flagship. Both are benchmarked so the generational
# effect is visible rather than confounded with the cross-vendor comparison.
MODEL_PRESETS = {
    "claude-opus-4-8": (FOUNDRY_ENDPOINT, "FOUNDRY_API_KEY"),
    "claude-sonnet-5": (FOUNDRY_ENDPOINT, "FOUNDRY_API_KEY"),
    "claude-fable-5":  (FABLE_ENDPOINT,   "FOUNDRY_FABLE_API_KEY"),
    # 2026-10: the three deployments above were withdrawn. Fable 5.1 on the NCU
    # resource replaces Fable 5 as the reported Anthropic flagship.
    "claude-fable-5-1": ("https://ncuchohsin-aifoundry.services.ai.azure.com/anthropic/",
                         "NCU_FOUNDRY_API_KEY"),
}

# ---------------------------------------------------------------------------
# Coordinate convention
# ---------------------------------------------------------------------------
# All three models get the identical prompt, which asks for coordinates on a
# 1000x1000 normalised grid. Gemini and GPT comply (measured over their saved
# responses: mean max-coordinate / 1000 = 0.96 and 0.97). Claude Opus 4.8 does
# NOT -- it emits coordinates in the sent image's PIXEL space (mean
# max-coordinate / image-dimension = 1.00), which matches Anthropic's documented
# behaviour that Opus 4.7+ returns coordinates mapping 1:1 to image pixels.
#
# Decoding Claude's output on the 1000-grid compresses every polygon toward the
# top-left and would measure coordinate-convention compliance rather than
# boundary-tracing ability (county mean IoU 0.045 vs 0.244 on the same
# responses). We therefore decode Claude in pixel space. The convention is fixed
# ONCE PER MODEL from the aggregate statistic above -- it is never chosen per
# image, and the prompt/scorer/images stay identical across the three models.
CLAUDE_COORDS_ARE_PIXELS = True


def polygons_to_mask_pixel(regions, H, W, sent_hw=None):
    """Rasterise polygons whose coordinates are pixels of the *sent* image.

    Mirrors gemini_only_baseline.polygons_to_mask, but scales from the sent
    (possibly resized) image's pixel space to the original H x W instead of
    dividing by COORD_SCALE.
    """
    import cv2
    sh, sw = sent_hw if sent_hw else (H, W)
    sx, sy = W / float(sw), H / float(sh)
    masks = {}
    for r in regions:
        name = r.get("name")
        poly = r.get("polygon")
        if not name or not isinstance(poly, list) or len(poly) < 3:
            continue
        pts = [[float(p[0]) * sx, float(p[1]) * sy]
               for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 3:
            continue
        if name not in masks:
            masks[name] = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(masks[name], [np.array(pts, dtype=np.int32)], 1)
    return {n: m.astype(bool) for n, m in masks.items() if m.any()}


def decode_regions(regions, H, W, sent_hw=None):
    """Rasterise Claude's regions under the convention Claude actually uses."""
    if CLAUDE_COORDS_ARE_PIXELS:
        return polygons_to_mask_pixel(regions, H, W, sent_hw)
    return polygons_to_mask(regions, H, W)


def build_foundry_client(model=FOUNDRY_MODEL):
    if model not in MODEL_PRESETS:
        raise ValueError(f"Unknown model {model!r}; expected one of {sorted(MODEL_PRESETS)}")
    endpoint, key_var = MODEL_PRESETS[model]
    api_key = os.environ.get(key_var)
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError(
            f"Missing {key_var} in /home/railohail/VLM_Extraction_Example/.env "
            f"(required for {model})"
        )
    from anthropic import AnthropicFoundry
    return AnthropicFoundry(api_key=api_key, base_url=endpoint, timeout=600.0)


def image_to_block(image_array):
    buf = io.BytesIO()
    Image.fromarray(image_array).save(buf, format="PNG")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(buf.getvalue()).decode("ascii"),
        },
    }


def claude_call(client, image_rgb, prompt, retries=3, max_tokens=CLAUDE_MAX_TOKENS,
                model=FOUNDRY_MODEL):
    """Returns (regions, raw_text, ok). ok=False -> API failure (skipped, not scored).

    Mirrors gemini_call/gpt_call: same [prompt, "Map image:", image] ordering, same
    clean_json_text parse, same treatment of a parse failure (scored as zero).
    """
    resized, _ = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)
    content = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "Map image:"},
        image_to_block(resized),
    ]
    last_err = None
    for _ in range(retries):
        try:
            # Streaming avoids HTTP timeouts on long thinking+output turns.
            # `adaptive` is valid on both Opus 4.8 and Fable 5 (where thinking is
            # always on); `disabled` would 400 on Fable 5.
            with client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                thinking={"type": "adaptive"},
                messages=[{"role": "user", "content": content}],
            ) as stream:
                message = stream.get_final_message()
            # Fable 5's safety classifiers can decline a request: HTTP 200 with
            # stop_reason "refusal" and empty/partial content. Treat it as
            # unusable output (scored zero), the same as a parse failure -- not
            # as an API error, which would silently drop the image.
            if message.stop_reason == "refusal":
                cat = getattr(getattr(message, "stop_details", None), "category", None)
                return [], f"REFUSAL: category={cat}", True
            raw = "".join(b.text for b in message.content if b.type == "text")
            try:
                data = json.loads(clean_json_text(raw))
                return data.get("regions", []), raw, True
            except Exception as e:
                return [], f"PARSE_ERROR: {e}\n{raw}", True
        except Exception as e:
            last_err = e
    return [], f"API_ERROR: {last_err}", False


def main():
    ap = argparse.ArgumentParser(description="Claude-only county baseline (Anthropic Foundry)")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--model", type=str, default=FOUNDRY_MODEL, choices=sorted(MODEL_PRESETS))
    ap.add_argument("--out_csv", type=str, default="claude_only_per_image.csv")
    ap.add_argument("--out_json", type=str, default="claude_only_summary.json")
    ap.add_argument("--raw_dir", type=str, default="claude_only_raw")
    args = ap.parse_args()

    client = build_foundry_client(args.model)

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
    print(f"[setup] {len(counties)} counties; Foundry model {args.model}; {len(file_names)} images")

    rows, acc = [], {"iou": [], "recall": [], "prec": [], "fp": [], "top1": [], "pooled": []}
    n_api_errors = 0
    for i, fname in enumerate(file_names):
        path = os.path.join(valid_dir, fname)
        if not os.path.exists(path):
            continue
        image_rgb = np.array(Image.open(path).convert("RGB"))
        H, W = image_rgb.shape[:2]

        regions, raw, ok = claude_call(client, image_rgb, prompt, model=args.model)
        with open(os.path.join(args.raw_dir, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write(raw)
        if not ok:
            n_api_errors += 1
            print(f"  [{i+1}/{len(file_names)}] {fname}  API error -> skipped", flush=True)
            continue

        sent, _ = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)
        pred = decode_regions(regions, H, W, sent.shape[:2])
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
        print(f"  [{i+1}/{len(file_names)}] {fname}  n_pred={s['n_pred']} IoU={s['mean_iou']:.3f}", flush=True)

    def m(x):
        return float(np.mean(x)) if x else float("nan")

    def sd(x):
        return float(np.std(x)) if x else float("nan")
    summary = {
        "method": "claude_only_county", "model": args.model,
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
    print(f"CLAUDE-ONLY (county)  {len(rows)} images  [{n_api_errors} API errors]")
    print(f"  mean IoU (macro/micro): {c['macro_mean_iou']:.3f} / {c['micro_mean_iou']:.3f}")
    print(f"  recall@{args.iou_thr}: {c['recall@iou']:.3f}  precision@{args.iou_thr}: {c['precision@iou']:.3f}")
    print(f"  top-1 acc: {c['top1_accuracy']:.3f}   FP/image: {c['avg_false_positives_per_image']:.2f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
