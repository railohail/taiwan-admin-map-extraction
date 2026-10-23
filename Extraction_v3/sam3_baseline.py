"""
SAM3 proposal baseline -- the same-class comparison the review asked for.

The reviewer point is that a segmentation foundation model adapted to maps
(MapSAM / MapSAM2 / SAM-family) is the most direct competitor and cannot be left
to future work. SAM3 is promptable but has no notion of Taiwanese administrative
units: it proposes regions, it cannot name them. Any such baseline is therefore
"proposals + a naming mechanism", and its accuracy is bounded by the proposals.

So we measure the bound directly. Each SAM3 proposal is assigned the ground-truth
county it overlaps most -- an ORACLE namer, better than any VLM or OCR could be
-- and proposals sharing a county are merged. The resulting score is the ceiling
of *any* SAM3-proposal-plus-namer pipeline on this data. If that ceiling sits
below our detector, no naming mechanism can close the gap and the comparison is
settled without spending API budget on the naming step.

We additionally report a naming-free measure of raw proposal quality: for each
ground-truth region, the best IoU achieved by any single proposal.

Env: needs the `sub2sup` conda env (SAM3 deps live there).

Run:
  python sam3_baseline.py --limit 3            # smoke
  python sam3_baseline.py --images_from eval_plus_matched100_fixedgt_per_image.csv
"""

import os
import sys
import csv
import json
import argparse

sys.path.insert(0, "/home/railohail/side_project/sam3")
sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

import numpy as np
import torch
from PIL import Image

from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)

V3_DIR = os.path.dirname(os.path.abspath(__file__))
VALID = os.path.join(DATASET_DIR, "valid")


def sam3_proposals(proc, image, prompts, min_area_frac=0.0005):
    """Union of proposals over several text prompts, de-duplicated by IoU."""
    W, H = image.size
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = proc.set_image(image)
        for p in prompts:
            proc.reset_all_prompts(state)
            state = proc.set_text_prompt(state=state, prompt=p)
            m = state.get("masks")
            if m is None or m.shape[0] == 0:
                continue
            arr = (m.float().cpu().numpy() > 0)
            if arr.ndim == 4:
                arr = arr[:, 0]
            sc = state.get("scores")
            sv = sc.float().cpu().numpy() if sc is not None else np.ones(len(arr))
            for k in range(arr.shape[0]):
                mask = arr[k]
                if mask.mean() < min_area_frac:
                    continue
                out.append((float(sv[k]), mask))
    out.sort(key=lambda t: -t[0])
    kept = []
    for s, m in out:
        dup = False
        for _, k in kept:
            inter = np.logical_and(m, k).sum()
            union = np.logical_or(m, k).sum()
            if union and inter / union > 0.85:
                dup = True
                break
        if not dup:
            kept.append((s, m))
    return [m for _, m in kept]


def oracle_name(proposals, gt):
    """Assign each proposal the GT region it overlaps most; merge by name.

    This is the most generous namer possible -- it uses the answer key -- so the
    result upper-bounds any real naming mechanism (VLM, OCR, template matching).
    """
    named = {}
    for m in proposals:
        best, best_ov = None, 0
        for name, g in gt.items():
            ov = int(np.logical_and(m, g).sum())
            if ov > best_ov:
                best, best_ov = name, ov
        if best is None:
            continue
        named[best] = np.logical_or(named[best], m) if best in named else m.copy()
    return named


def best_possible_iou(proposals, gt):
    """Naming-free proposal quality: best IoU any single proposal achieves per GT."""
    out = {}
    for name, g in gt.items():
        best = 0.0
        for m in proposals:
            inter = np.logical_and(m, g).sum()
            union = np.logical_or(m, g).sum()
            if union:
                best = max(best, inter / union)
        out[name] = float(best)
    return out


def main():
    ap = argparse.ArgumentParser(description="SAM3 proposal baseline with oracle naming")
    ap.add_argument("--images_from", default="eval_plus_matched100_fixedgt_per_image.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--prompts", default="region on a map|map|coloured area|land area")
    ap.add_argument("--level", default="county", choices=["county", "township"])
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "sam3_baseline_summary.json"))
    ap.add_argument("--out_csv", default=os.path.join(V3_DIR, "sam3_baseline_per_image.csv"))
    args = ap.parse_args()

    import sam3
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    coco = os.path.join(VALID, COCO_ANN_FILENAME)

    with open(os.path.join(V3_DIR, args.images_from)) as f:
        keep = [r["image"] for r in csv.DictReader(f)]
    with open(coco, encoding="utf-8") as f:
        order = [im["file_name"] for im in json.load(f)["images"]]
    files = [n for n in order if n in set(keep)]
    if args.limit:
        files = files[: args.limit]

    print(f"[setup] SAM3 image model; {len(files)} images; level={args.level}; "
          f"thr={args.threshold}", flush=True)
    model = build_sam3_image_model()
    proc = Sam3Processor(model, confidence_threshold=args.threshold)
    prompts = [p.strip() for p in args.prompts.split("|") if p.strip()]

    rows, acc = [], {"iou": [], "rec": [], "prec": [], "fp": [], "bp": [], "npro": []}
    for i, fn in enumerate(files):
        path = os.path.join(VALID, fn)
        if not os.path.exists(path):
            continue
        image = Image.open(path).convert("RGB")
        W, H = image.size
        props = sam3_proposals(proc, image, prompts)

        if args.level == "county":
            gt, _ = load_ground_truth_county_masks(coco, fn, county_set, t2c, H, W)
            gt = {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES}
        else:
            gt, _ = load_ground_truth_township_masks(coco, fn, township_set, H, W)
        gt = {n: m for n, m in gt.items() if m.any()}
        if not gt:
            continue

        named = oracle_name(props, gt)
        s = score_level(named, gt, H, W, args.iou_thr)
        bp = best_possible_iou(props, gt)
        bpm = float(np.mean(list(bp.values()))) if bp else float("nan")

        acc["npro"].append(len(props))
        acc["fp"].append(s["fp_count"])
        acc["bp"].append(bpm)
        if s["n_gt"]:
            acc["iou"].append(s["mean_iou"]); acc["rec"].append(s["recall@iou"])
        if s["n_pred"]:
            acc["prec"].append(s["precision@iou"])
        rows.append({"image": fn, "n_proposals": len(props), "n_gt": s["n_gt"],
                     "mean_iou_oracle": s["mean_iou"], "recall": s["recall@iou"],
                     "precision": s["precision@iou"], "fp": s["fp_count"],
                     "best_possible_iou": bpm})
        if (i + 1) % 10 == 0 or args.limit:
            print(f"  [{i+1}/{len(files)}] {fn}  props={len(props)} "
                  f"oracleIoU={s['mean_iou']:.3f} bestIoU={bpm:.3f}", flush=True)

    m = lambda x: float(np.mean(x)) if x else float("nan")
    summary = {"level": args.level, "n_images": len(rows), "threshold": args.threshold,
               "prompts": prompts,
               "proposals_per_image": m(acc["npro"]),
               "mean_iou_oracle_naming": m(acc["iou"]),
               "recall@iou": m(acc["rec"]), "precision@iou": m(acc["prec"]),
               "fp_per_image": m(acc["fp"]),
               "best_possible_iou": m(acc["bp"])}
    json.dump(summary, open(args.out_json, "w"), indent=2, ensure_ascii=False)
    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    print("\n" + "=" * 66)
    print(f"SAM3 PROPOSALS + ORACLE NAMING ({len(rows)} images, {args.level})")
    print("=" * 66)
    print(f"  proposals / image      : {summary['proposals_per_image']:.1f}")
    print(f"  mean IoU (oracle namer): {summary['mean_iou_oracle_naming']:.3f}   <- CEILING")
    print(f"  recall / precision     : {summary['recall@iou']:.3f} / {summary['precision@iou']:.3f}")
    print(f"  FP per image           : {summary['fp_per_image']:.2f}")
    print(f"  best-possible IoU      : {summary['best_possible_iou']:.3f}  "
          f"(naming-free proposal quality)")
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
