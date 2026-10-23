"""
Domain-gap test: the detector and the rule-based refinement on REAL published
map figures, scored against shapefile ground truth obtained from the figures'
georeferencing (see real_figures_gt.py).

Every earlier number in the paper is in-domain: generated maps from held-out
base map editions. These figures come from the literature. None is a training
base map; they carry legends, thematic overlays, insets, hatching, and partial
views, and many show a single county on a blank page.

Methods (both free, no API calls):
  detector    the joint RF-DETR detector alone, as in eval_pipeline_full_valid.py
  rule        detector + the rule-based refinement of rule_based_baseline.py,
              with the hyperparameters already tuned on the in-domain dev set
              (rule_based_summary.json). Nothing is tuned on these figures.

Scoring is the paper's `score_level`, with one addition: units the ground truth
marks "ignore" (too small or too ambiguous to say whether the figure draws
them) are removed from the predictions first, so they are neither ground truth
nor false positives.

Besides IoU this reports what the retrieval application needs: which counties a
figure shows (presence precision / recall / F1) and how much of the figure each
one occupies (absolute error of the area share, and whether the largest county
is identified).

Run (detector env):
  conda activate plus && python eval_real_figures.py
"""

import os
import sys
import csv
import json
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.run_full_pipeline_batch import containment_violation
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, collect_detections,
    aggregate_per_county, denoise_county_dict, NON_COUNTY_CLASS_NAMES,
    DATASET_DIR, TOWNSHIP_DBF,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    build_per_township_masks, denoise_components_only, find_overlap_components,
)
from Extraction_v3.extract_counties_townships_gap_fill_gemini import estimate_visible_map_mask
from Extraction_v3.rule_based_baseline import (
    rule_filter, resolve_overlaps_rule, fill_gaps_rule,
    PLUS_CHECKPOINT, PRIORS, OVERLAP_MIN_PIXELS,
)
from extract_township_mask_and_fit_shapefile import load_model

V3_DIR = os.path.dirname(os.path.abspath(__file__))


def load_gt(path):
    z = np.load(path, allow_pickle=True)
    H, W = int(z["H"]), int(z["W"])
    un = lambda p: np.unpackbits(np.asarray(p, dtype=np.uint8), count=H * W).reshape(H, W).astype(bool)
    return (H, W,
            {n: un(m) for n, m in zip(z["county_names"], z["county_masks"])},
            {n: un(m) for n, m in zip(z["town_names"], z["town_masks"])},
            set(z["ignore_county"].tolist()), set(z["ignore_town"].tolist()))


def detector_masks(dets, t2c, H, W):
    kept = {d["index"] for d in dets}
    per_county, _ = aggregate_per_county(dets, kept, t2c, H, W)
    cty = {n: i["mask"] for n, i in per_county.items() if n not in NON_COUNTY_CLASS_NAMES}
    cty, _ = denoise_county_dict(cty, "cty")
    twn = build_per_township_masks(dets, kept)
    twn, _ = denoise_components_only(twn, "twn")
    return cty, twn


def rule_masks(dets, visible, t2c, priors, cfg, H, W):
    """Same sequence as rule_based_baseline.run(), for one image."""
    parent_of = lambda t: (t2c.get(t) or [None])[0] if t2c.get(t) else None
    dets = [d for d in dets if d["confidence"] >= cfg["base_thr"]]
    kept = rule_filter(dets, visible, priors, cfg["conf_thr"], cfg["bg_frac"], cfg["area_k"])
    per_county, _ = aggregate_per_county(dets, kept, t2c, H, W)
    cty = {n: i["mask"] for n, i in per_county.items() if n not in NON_COUNTY_CLASS_NAMES}
    cty, _ = denoise_county_dict(cty, "cty")
    twn = build_per_township_masks(dets, kept)
    twn, _ = denoise_components_only(twn, "twn")
    conf = {}
    for d in dets:
        if d["index"] in kept:
            conf[d["name"]] = max(conf.get(d["name"], 0.0), d["confidence"])
    comps = find_overlap_components(cty, OVERLAP_MIN_PIXELS)
    if comps:
        cty = resolve_overlaps_rule(cty, comps, conf, cfg["overlap_rule"])
    comps = find_overlap_components(twn, OVERLAP_MIN_PIXELS)
    if comps:
        twn = resolve_overlaps_rule(twn, comps, conf, cfg["overlap_rule"])
    cty, _, _ = fill_gaps_rule(cty, visible, priors, "county", max_gap_frac=cfg["max_gap_frac"])
    twn, _, _ = fill_gaps_rule(twn, visible, priors, "township", parent_of=parent_of,
                               parent_masks=cty, max_gap_frac=cfg["max_gap_frac"])
    return cty, twn


def application_metrics(pred, gt, H, W):
    """What retrieval needs: which counties, and how much of the figure each takes."""
    P, G = set(n for n, m in pred.items() if m.any()), set(gt)
    tp = len(P & G)
    prec = tp / len(P) if P else float("nan")
    rec = tp / len(G) if G else float("nan")
    f1 = 2 * tp / (len(P) + len(G)) if (P or G) else float("nan")
    share = lambda d, n: float(d[n].sum()) / (H * W) if n in d else 0.0
    mae = float(np.mean([abs(share(pred, n) - share(gt, n)) for n in G])) if G else float("nan")
    top = lambda d: max(d, key=lambda n: d[n].sum()) if d else None
    return {"presence_precision": prec, "presence_recall": rec, "presence_f1": f1,
            "share_mae": mae, "top1": float(top(pred) == top(gt)) if G else float("nan"),
            "exact_set": float(P == G) if G else float("nan")}


def overlay(rgb, masks, gt, font):
    vis = rgb.copy()
    rng = np.random.default_rng(0)
    for n, m in masks.items():
        col = np.array([(hash(n) >> s) % 200 + 30 for s in (0, 8, 16)], dtype=np.float32)
        vis[m] = (0.45 * vis[m] + 0.55 * col).astype(np.uint8)
    for n, m in gt.items():
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, (0, 0, 0), 2)
    pil = Image.fromarray(vis)
    dr = ImageDraw.Draw(pil)
    for n, m in masks.items():
        ys, xs = np.nonzero(m)
        if len(xs):
            dr.text((int(xs.mean()) - 18, int(ys.mean()) - 7), n,
                    fill=(0, 0, 0) if n in gt else (200, 0, 0), font=font,
                    stroke_width=2, stroke_fill=(255, 255, 255))
    return pil


def cluster_ci(vals, groups, B, rng):
    """Mean and percentile 95% CI, resampling SOURCES (figures from one source
    are near-duplicates of each other, so images are not independent)."""
    v = np.array(vals, dtype=float)
    ok = ~np.isnan(v)
    v, g = v[ok], np.array(groups)[ok]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    labels = sorted(set(g))
    sums = np.array([v[g == l].sum() for l in labels])
    sizes = np.array([(g == l).sum() for l in labels])
    idx = rng.integers(0, len(labels), size=(B, len(labels)))
    boots = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), int(len(v)), len(labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--root", default=os.path.join(V3_DIR, "real_figures"))
    ap.add_argument("--checkpoint", default=PLUS_CHECKPOINT)
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    manifest = json.load(open(os.path.join(args.root, "manifest.json"), encoding="utf-8"))["images"]
    cfg = json.load(open(os.path.join(V3_DIR, "rule_based_summary.json")))["config"]
    priors = json.load(open(PRIORS))
    class_names, n_counties = build_class_names(DATASET_DIR)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    print(f"[setup] detector: {args.checkpoint}")
    print(f"[setup] rule config (tuned in-domain, not on these figures): {cfg}")
    model = load_model("joint", args.checkpoint, len(class_names))
    os.makedirs(os.path.join(args.root, "pred"), exist_ok=True)
    try:
        font = ImageFont.truetype("/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    rows, regions = [], []
    for i, e in enumerate(manifest):
        stem = e["image"][:-4]
        rgb = np.array(Image.open(os.path.join(args.root, "images", e["image"])).convert("RGB"))
        H, W, gt_c, gt_t, ign_c, ign_t = load_gt(os.path.join(args.root, "gt", stem + ".npz"))
        dets = collect_detections(model.predict(Image.fromarray(rgb), threshold=args.threshold),
                                  class_names, n_counties)
        seed = np.zeros((H, W), dtype=bool)
        for d in dets:
            seed |= d["mask"]
        visible = estimate_visible_map_mask(rgb, seed_mask=seed)

        row = {"image": e["image"], "source": e["source"], "n_gt_county": len(gt_c),
               "n_gt_township": len(gt_t), "n_det": len(dets)}
        panels = [Image.fromarray(rgb)]
        for method, (cty, twn) in (("det", detector_masks(dets, t2c, H, W)),
                                   ("rule", rule_masks(dets, visible, t2c, priors, cfg, H, W))):
            viol, nv = containment_violation(twn, cty, t2c)
            cty_s = {n: m for n, m in cty.items() if n not in ign_c}
            twn_s = {n: m for n, m in twn.items() if n not in ign_t}
            sc = score_level(cty_s, gt_c, H, W, 0.5)
            st = score_level(twn_s, gt_t, H, W, 0.5)
            app = application_metrics(cty_s, gt_c, H, W)
            row.update({
                f"{method}_cty_iou": sc["mean_iou"] if sc["n_gt"] else "",
                f"{method}_cty_recall": sc["recall@iou"] if sc["n_gt"] else "",
                f"{method}_cty_precision": sc["precision@iou"] if sc["n_pred"] else "",
                f"{method}_cty_fp": sc["fp_count"],
                f"{method}_twn_iou": st["mean_iou"] if st["n_gt"] else "",
                f"{method}_twn_recall": st["recall@iou"] if st["n_gt"] else "",
                f"{method}_twn_precision": st["precision@iou"] if st["n_pred"] else "",
                f"{method}_twn_fp": st["fp_count"],
                f"{method}_containment": viol if nv else "",
                **{f"{method}_{k}": ("" if v != v else v) for k, v in app.items()},
            })
            if method == "det":
                for lvl, res, gt in (("county", sc, gt_c), ("township", st, gt_t)):
                    for n, v in res["per_gt_iou"].items():
                        regions.append({"image": e["image"], "level": lvl, "region": n,
                                        "gt_area_frac": float(gt[n].sum()) / (H * W), "iou": v})
            panels.append(overlay(rgb, cty_s, gt_c, font))
        rows.append(row)
        strip = Image.new("RGB", (W * 3 + 8, H), (255, 255, 255))
        for k, p in enumerate(panels):
            strip.paste(p, (k * (W + 4), 0))
        strip.save(os.path.join(args.root, "pred", stem + ".png"))
        print(f"  [{i+1:2d}/{len(manifest)}] {stem:28s} gt={len(gt_c)}c/{len(gt_t)}t  "
              f"det cty IoU={row['det_cty_iou'] if row['det_cty_iou']=='' else round(row['det_cty_iou'],3)} "
              f"fp={row['det_cty_fp']}  rule IoU="
              f"{row['rule_cty_iou'] if row['rule_cty_iou']=='' else round(row['rule_cty_iou'],3)} "
              f"fp={row['rule_cty_fp']}", flush=True)

    with open(os.path.join(V3_DIR, "real_figures_per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(V3_DIR, "real_figures_per_region.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(regions[0]))
        w.writeheader()
        w.writerows(regions)

    groups = [r["source"] for r in rows]
    num = lambda k: [float(r[k]) if r[k] != "" else float("nan") for r in rows]
    metrics = ["cty_iou", "cty_recall", "cty_precision", "cty_fp", "presence_precision",
               "presence_recall", "presence_f1", "exact_set", "top1", "share_mae",
               "twn_iou", "twn_recall", "twn_precision", "twn_fp", "containment"]
    summary = {"n_images": len(rows), "n_sources": len(set(groups)),
               "checkpoint": args.checkpoint, "rule_config": cfg, "methods": {}}
    print("\n" + "=" * 96)
    print(f"REAL FIGURES  ({len(rows)} figures from {len(set(groups))} sources; "
          f"95% CI resamples sources, B={args.B})")
    print("=" * 96)
    print(f"  {'metric':22s} {'detector':>28s}   {'detector + rules':>28s}   n")
    for m in metrics:
        line = f"  {m:22s}"
        for method in ("det", "rule"):
            mean, lo, hi, n, g = cluster_ci(num(f"{method}_{m}"), groups, args.B, rng)
            summary["methods"].setdefault(method, {})[m] = {"mean": mean, "ci95": [lo, hi], "n": n}
            line += f" {mean:10.3f} [{lo:6.3f},{hi:6.3f}]  "
        print(line + f" {n}")
    # paired difference rule - detector, resampling sources
    print("\n  paired difference (rules - detector):")
    summary["rule_minus_det"] = {}
    for m in ("cty_iou", "cty_fp", "presence_f1", "share_mae", "twn_iou", "twn_fp"):
        d = [a - b for a, b in zip(num(f"rule_{m}"), num(f"det_{m}"))]
        mean, lo, hi, n, _ = cluster_ci(d, groups, args.B, rng)
        sig = not (lo <= 0 <= hi)
        summary["rule_minus_det"][m] = {"diff": mean, "ci95": [lo, hi], "significant": sig}
        print(f"    {m:14s} {mean:+.3f} [{lo:+.3f},{hi:+.3f}] {'*' if sig else 'n.s.'}")

    with open(os.path.join(V3_DIR, "real_figures_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n-> real_figures_per_image.csv, real_figures_per_region.csv, real_figures_summary.json")


if __name__ == "__main__":
    main()
