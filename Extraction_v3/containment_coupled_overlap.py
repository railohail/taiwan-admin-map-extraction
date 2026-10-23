"""
Would coupling the two overlap-resolution levels have fixed containment?

`containment_by_stage.py` attributes the containment regression entirely to
overlap resolution, which the pipeline runs independently at the county and
township levels: the township resolver is never shown the county resolver's
output, so a contested component can be awarded to county A while the township
that claims it belongs to county B.

The obvious design fix is to couple them -- resolve counties first, then
constrain the township decision so that the winning township's parent county
actually owns those pixels. This script tests that offline, with no API calls:
the saved decisions and masks are enough to re-derive the components and re-apply
a *constrained* version of each decision.

For each contested township component:
  * recompute the component (find_overlap_components is deterministic)
  * take the VLM's original choice
  * if that township's parent county owns the component at the county level,
    keep it
  * otherwise re-assign to the highest-ranked candidate whose parent county does
    own it; if no candidate qualifies, keep the original choice

Then measure containment and IoU, against the pipeline as actually run.

Run:
  python containment_coupled_overlap.py
"""

import os
import sys
import csv
import json
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.run_full_pipeline_batch import load_masks_dir, containment_violation
from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    find_overlap_components, apply_overlap_decisions, load_ground_truth_township_masks,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)

V3_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH = os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable")
VALID = os.path.join(DATASET_DIR, "valid")
OVERLAP_MIN_PIXELS = 200


def parent_of(t, t2c):
    p = t2c.get(t)
    if not p:
        return None
    return p[0] if isinstance(p, (list, tuple)) else p


def main():
    ap = argparse.ArgumentParser(description="Coupled vs independent overlap resolution")
    ap.add_argument("--batch_root", default=BATCH)
    ap.add_argument("--images_from", default="eval_plus_matched100_fixedgt_per_image.csv")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "containment_coupled.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    name_map = {n: n for n in county_set | township_set}
    coco = os.path.join(VALID, COCO_ANN_FILENAME)

    with open(os.path.join(V3_DIR, args.images_from)) as f:
        wanted = {r["image"] for r in csv.DictReader(f)}

    v_indep, v_coup, iou_indep, iou_coup = [], [], [], []
    n_comp = n_changed = n_unfixable = 0

    for stem in sorted(os.listdir(args.batch_root)):
        img = stem + ".png"
        if img not in wanted:
            continue
        s1 = os.path.join(args.batch_root, stem, "s1")
        meta_p = os.path.join(s1, "meta.json")
        cpost_d = os.path.join(s1, "masks", "counties_post")
        tpre_d = os.path.join(s1, "masks", "townships_pre")
        tpost_d = os.path.join(s1, "masks", "townships_post")
        if not (os.path.exists(meta_p) and os.path.isdir(cpost_d) and os.path.isdir(tpre_d)):
            continue
        meta = json.load(open(meta_p))
        ipath = os.path.join(VALID, img)
        if not os.path.exists(ipath):
            continue
        H, W = np.array(Image.open(ipath).convert("RGB")).shape[:2]

        cty = {n: m for n, m in load_masks_dir(cpost_d, name_map).items() if n in county_set}
        twn_pre = {n: m for n, m in load_masks_dir(tpre_d, name_map).items() if n in township_set}
        twn_post = {n: m for n, m in load_masks_dir(tpost_d, name_map).items() if n in township_set}
        if not cty or not twn_pre:
            continue

        # Do NOT try to re-apply the saved decisions: the masks written to disk are
        # post-denoise, so recomputed component ids do not line up with the ids in
        # meta.json, and unmatched components would silently fall back to
        # candidates[0]. Instead, start from the pipeline's ACTUAL output and read
        # each component's winner off it, then move only the violating components.
        comps = find_overlap_components(twn_pre, OVERLAP_MIN_PIXELS)
        twn_coupled = {n: m.copy() for n, m in twn_post.items()}

        for c in comps:
            comp = c["mask"]
            # who actually owns this component in the pipeline's output?
            owner, best = None, 0
            for cand in c["candidates"]:
                m = twn_post.get(cand)
                if m is None:
                    continue
                ov = int(np.logical_and(comp, m).sum())
                if ov > best:
                    owner, best = cand, ov
            if owner is None:
                continue
            n_comp += 1
            p = parent_of(owner, t2c)
            if p in cty and np.logical_and(comp, cty[p]).any():
                continue  # consistent with the county level already
            alt = None
            for cand in c["candidates"]:
                pc = parent_of(cand, t2c)
                if cand != owner and pc in cty and np.logical_and(comp, cty[pc]).any():
                    alt = cand
                    break
            if alt is None:
                n_unfixable += 1
                continue
            # move exactly this component from the inconsistent owner to the
            # candidate whose parent county does own it
            twn_coupled[owner] = np.logical_and(twn_coupled[owner], ~comp)
            base = twn_coupled.get(alt)
            twn_coupled[alt] = np.logical_or(base, comp) if base is not None else comp.copy()
            n_changed += 1

        gt_t, _ = load_ground_truth_township_masks(coco, img, township_set, H, W)
        gt_c, _ = load_ground_truth_county_masks(coco, img, county_set, t2c, H, W)
        gt_c = {n: m for n, m in gt_c.items() if n not in NON_COUNTY_CLASS_NAMES}

        for masks, va, ia in ((twn_post, v_indep, iou_indep), (twn_coupled, v_coup, iou_coup)):
            v, cnt = containment_violation(masks, cty, t2c)
            if cnt:
                va.append(v)
            s = score_level(masks, gt_t, H, W, 0.5)
            if s["n_gt"]:
                ia.append(s["mean_iou"])

    def boot(x, y):
        x, y = np.array(x), np.array(y)
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        idx = rng.integers(0, n, size=(args.B, n))
        d = x[idx].mean(axis=1) - y[idx].mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return float(x.mean() - y.mean()), float(lo), float(hi), not (lo <= 0 <= hi)

    print("=" * 74)
    print(f"COUPLED vs INDEPENDENT OVERLAP RESOLUTION  ({len(v_indep)} images)")
    print("=" * 74)
    print(f"  contested township components   : {n_comp}")
    print(f"  re-assigned by the constraint   : {n_changed} "
          f"({100*n_changed/max(1,n_comp):.1f}%)")
    print(f"  no candidate satisfied it       : {n_unfixable} "
          f"({100*n_unfixable/max(1,n_comp):.1f}%)")
    print()
    print(f"  containment violation, as run   : {np.mean(v_indep):.4f}")
    print(f"  containment violation, coupled  : {np.mean(v_coup):.4f}")
    d, lo, hi, sig = boot(v_coup, v_indep)
    print(f"    delta {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]{'  *' if sig else '  n.s.'}")
    print()
    print(f"  township IoU, as run            : {np.mean(iou_indep):.4f}")
    print(f"  township IoU, coupled           : {np.mean(iou_coup):.4f}")
    d2, lo2, hi2, sig2 = boot(iou_coup, iou_indep)
    print(f"    delta {d2:+.4f}  95% CI [{lo2:+.4f}, {hi2:+.4f}]{'  *' if sig2 else '  n.s.'}")

    json.dump({"n_images": len(v_indep), "n_components": n_comp,
               "n_reassigned": n_changed, "n_unfixable": n_unfixable,
               "violation_as_run": float(np.mean(v_indep)),
               "violation_coupled": float(np.mean(v_coup)),
               "violation_delta": {"diff": d, "ci95": [lo, hi], "significant": sig},
               "township_iou_as_run": float(np.mean(iou_indep)),
               "township_iou_coupled": float(np.mean(iou_coup)),
               "township_iou_delta": {"diff": d2, "ci95": [lo2, hi2], "significant": sig2}},
              open(args.out_json, "w"), indent=2)
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
