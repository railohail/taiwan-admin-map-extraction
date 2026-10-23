"""
Deterministic containment enforcement as a post-hoc projection, evaluated on
the masks the pipeline already wrote. No API calls, no detector inference.

`containment_by_stage.py` shows the refinement pipeline REGRESSES hierarchical
containment (0.22% -> 1.71% violation), because overlap resolution runs
independently at the county and township levels. This script asks whether that
regression can be removed deterministically, and what it costs in accuracy.

Three projections, each of which makes containment exact by construction:

  clip        T_r  <- T_r  AND  C_parent(r)          (shrink the child)
  expand      C_c  <- C_c  OR  union(T_r : parent(r)=c)   (grow the parent)
  expand_clip expand, then clip -- idempotent w.r.t. containment, but also
              removes child area whose parent is absent from the prediction

`expand` is the deterministic analogue of the paper's operation (4): the county
boundary is redrawn so that it contains every township sub-piece. `clip` is its
dual. Both are scored against ground truth at both levels, with a paired
bootstrap against the unprojected pipeline.

Run:
  python containment_projection.py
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

from Extraction_v3.run_full_pipeline_batch import load_masks_dir, containment_violation
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)

V3_DIR = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["none", "clip", "expand", "expand_clip"]


def parent_of(name, t2c):
    p = t2c.get(name)
    if not p:
        return None
    return p[0] if isinstance(p, (list, tuple)) else p


def project(cty, twn, t2c, mode):
    """Return (county_masks, township_masks) with containment enforced."""
    c = {k: v.copy() for k, v in cty.items()}
    t = {k: v.copy() for k, v in twn.items()}
    if mode in ("expand", "expand_clip"):
        for tname, tm in t.items():
            p = parent_of(tname, t2c)
            if p is None or p not in c:
                continue
            c[p] = np.logical_or(c[p], tm)
    if mode in ("clip", "expand_clip"):
        for tname in list(t):
            p = parent_of(tname, t2c)
            if p is None or p not in c:
                continue
            t[tname] = np.logical_and(t[tname], c[p])
    return c, t


def main():
    ap = argparse.ArgumentParser(description="Post-hoc containment projection")
    ap.add_argument("--batch_root", default=os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable"))
    ap.add_argument("--images_from", default="eval_plus_matched100_fixedgt_per_image.csv")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "containment_projection.json"))
    ap.add_argument("--out_csv", default=os.path.join(V3_DIR, "containment_projection_per_image.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    name_map = {n: n for n in county_set | township_set}
    coco_ann = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")

    with open(os.path.join(V3_DIR, args.images_from)) as f:
        wanted = {r["image"] for r in csv.DictReader(f)}

    per_image = []
    for stem in sorted(os.listdir(args.batch_root)):
        img = stem + ".png"
        if img not in wanted:
            continue
        cdir = os.path.join(args.batch_root, stem, "s2", "masks_counties_filled")
        tdir = os.path.join(args.batch_root, stem, "s2", "masks_townships_filled")
        ipath = os.path.join(valid_dir, img)
        if not os.path.isdir(cdir) or not os.path.exists(ipath):
            continue
        H, W = np.array(Image.open(ipath).convert("RGB")).shape[:2]
        cty0 = {n: m for n, m in load_masks_dir(cdir, name_map).items() if n in county_set}
        twn0 = {n: m for n, m in load_masks_dir(tdir, name_map).items() if n in township_set}

        gt_c, _ = load_ground_truth_county_masks(coco_ann, img, county_set, t2c, H, W)
        gt_c = {n: m for n, m in gt_c.items() if n not in NON_COUNTY_CLASS_NAMES}
        gt_t, _ = load_ground_truth_township_masks(coco_ann, img, township_set, H, W)

        row = {"image": img}
        for v in VARIANTS:
            c, t = project(cty0, twn0, t2c, v)
            viol, _ = containment_violation(t, c, t2c)
            sc = score_level(c, gt_c, H, W, args.iou_thr)
            st = score_level(t, gt_t, H, W, args.iou_thr)
            row[f"{v}_viol"] = viol
            for p, s in (("cty", sc), ("twn", st)):
                row[f"{v}_{p}_iou"] = s["mean_iou"] if s["n_gt"] else ""
                row[f"{v}_{p}_rec"] = s["recall@iou"] if s["n_gt"] else ""
                row[f"{v}_{p}_prec"] = s["precision@iou"] if s["n_pred"] else ""
                row[f"{v}_{p}_fp"] = s["fp_count"]
        per_image.append(row)
        if len(per_image) % 20 == 0:
            print(f"  {len(per_image)} images", flush=True)

    def col(v, key):
        a = []
        for r in per_image:
            x = r.get(f"{v}_{key}", "")
            a.append(float(x) if x not in ("", None) else np.nan)
        return np.array(a)

    def boot(x, y):
        ok = ~(np.isnan(x) | np.isnan(y))
        x, y = x[ok], y[ok]
        idx = rng.integers(0, len(x), size=(args.B, len(x)))
        d = x[idx].mean(axis=1) - y[idx].mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return float(x.mean() - y.mean()), float(lo), float(hi), not (lo <= 0 <= hi)

    print("\n" + "=" * 86)
    print(f"POST-HOC CONTAINMENT PROJECTION  ({len(per_image)} images)")
    print("=" * 86)
    print(f"{'variant':<13}{'violation':>11}{'cty IoU':>10}{'twn IoU':>10}"
          f"{'cty rec':>10}{'twn rec':>10}{'cty FP':>9}{'twn FP':>9}")
    out = {"n_images": len(per_image), "variants": {}}
    for v in VARIANTS:
        vals = {k: float(np.nanmean(col(v, k))) for k in
                ("viol", "cty_iou", "twn_iou", "cty_rec", "twn_rec", "cty_fp", "twn_fp")}
        out["variants"][v] = vals
        print(f"{v:<13}{vals['viol']:>11.4f}{vals['cty_iou']:>10.3f}{vals['twn_iou']:>10.3f}"
              f"{vals['cty_rec']:>10.3f}{vals['twn_rec']:>10.3f}"
              f"{vals['cty_fp']:>9.2f}{vals['twn_fp']:>9.2f}")

    print("\nPaired bootstrap vs the unprojected pipeline ('none'):")
    for v in VARIANTS[1:]:
        print(f"\n  [{v}]")
        for key, label in (("viol", "containment violation"), ("cty_iou", "county IoU"),
                           ("twn_iou", "township IoU"), ("cty_rec", "county recall"),
                           ("twn_rec", "township recall")):
            d, lo, hi, sig = boot(col(v, key), col("none", key))
            out["variants"][v][f"delta_{key}"] = {"diff": d, "ci95": [lo, hi], "significant": sig}
            print(f"    {label:<22} {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                  f"{'  *' if sig else '  n.s.'}")

    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    if per_image:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
            w.writeheader()
            w.writerows(per_image)
    print(f"\n-> {args.out_json}\n-> {args.out_csv}")


if __name__ == "__main__":
    main()
