"""
Locate the pipeline stage at which hierarchical containment degrades.

`containment_analysis.py` establishes that the full pipeline's containment
violation (1.71%) is significantly WORSE than the detector's (0.22%). This
script attributes that regression to a stage by recomputing the same
ground-truth-free metric on every mask snapshot the pipeline wrote:

    detector-only            (re-derived by det98_containment_per_image.csv)
    s1/masks/{counties,townships}_pre    detector + VLM filtering
    s1/masks/{counties,townships}_post   + overlap resolution
    s2/masks_{counties,townships}_filled + hierarchy-guided gap filling

Overlap resolution is the prime suspect: the method runs it independently at
the county and township levels, so a contested component can be awarded to
county A while the township that claims those pixels belongs to county B.

No API calls, no inference.

Run:
  python containment_by_stage.py
"""

import os
import csv
import json
import argparse

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.run_full_pipeline_batch import load_masks_dir, containment_violation
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF,
)

STAGES = [
    ("filter",  "s1/masks/counties_pre",       "s1/masks/townships_pre"),
    ("overlap", "s1/masks/counties_post",      "s1/masks/townships_post"),
    ("gapfill", "s2/masks_counties_filled",    "s2/masks_townships_filled"),
]


def main():
    ap = argparse.ArgumentParser(description="Containment violation per pipeline stage")
    ap.add_argument("--batch_root", default=os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable"))
    ap.add_argument("--detector_csv", default="det98_containment_per_image.csv")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "containment_by_stage.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    name_map = {n: n for n in county_set | township_set}

    with open(os.path.join(V3_DIR, args.detector_csv)) as f:
        det = {r["image"]: float(r["containment_violation"]) for r in csv.DictReader(f)
               if r.get("containment_violation") not in ("", None)}

    stems = sorted(d for d in os.listdir(args.batch_root)
                   if os.path.isdir(os.path.join(args.batch_root, d)))
    per_stage = {s: [] for s, _, _ in STAGES}
    det_vals, used = [], []

    for stem in stems:
        img = stem + ".png"
        if img not in det:
            continue
        vals = {}
        ok = True
        for sname, cdir, tdir in STAGES:
            cpath = os.path.join(args.batch_root, stem, *cdir.split("/"))
            tpath = os.path.join(args.batch_root, stem, *tdir.split("/"))
            if not os.path.isdir(cpath) or not os.path.isdir(tpath):
                ok = False
                break
            c = {n: m for n, m in load_masks_dir(cpath, name_map).items() if n in county_set}
            t = {n: m for n, m in load_masks_dir(tpath, name_map).items() if n in township_set}
            v, cnt = containment_violation(t, c, t2c)
            vals[sname] = v if cnt else np.nan
        if not ok:
            continue
        for s in vals:
            per_stage[s].append(vals[s])
        det_vals.append(det[img])
        used.append(img)

    det_arr = np.array(det_vals)
    print("=" * 76)
    print(f"CONTAINMENT VIOLATION BY STAGE  ({len(used)} images; lower is better)")
    print("=" * 76)
    print(f"  {'detector-only':<26s} {np.nanmean(det_arr):.4f}"
          f"   ({100*(1-np.nanmean(det_arr)):.2f}% contained)")

    out = {"n_images": len(used), "detector_only": float(np.nanmean(det_arr)), "stages": {}}
    prev = det_arr
    prev_name = "detector-only"
    for sname, _, _ in STAGES:
        a = np.array(per_stage[sname], dtype=float)
        m = float(np.nanmean(a))
        # paired bootstrap vs the previous stage: which step moves the metric?
        ok = ~(np.isnan(a) | np.isnan(prev))
        x, y = a[ok], prev[ok]
        idx = rng.integers(0, len(x), size=(args.B, len(x)))
        diffs = x[idx].mean(axis=1) - y[idx].mean(axis=1)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        sig = not (lo <= 0 <= hi)
        print(f"  {'+ ' + sname:<26s} {m:.4f}   ({100*(1-m):.2f}% contained)"
              f"   delta vs {prev_name}: {x.mean()-y.mean():+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]{'  *' if sig else '  n.s.'}")
        out["stages"][sname] = {
            "violation": m, "delta_vs_prev": float(x.mean() - y.mean()),
            "ci95": [float(lo), float(hi)], "significant": sig, "prev": prev_name,
        }
        prev, prev_name = a, sname

    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    # per-image values, so cluster_bootstrap.py can resample these by edition
    # without reloading the masks
    per_image_csv = args.out_json.replace(".json", "_per_image.csv")
    with open(per_image_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "detector"] + [s for s, _, _ in STAGES])
        for i, img in enumerate(used):
            w.writerow([img, det_vals[i]] + [per_stage[s][i] for s, _, _ in STAGES])
    print("\n  * = 95% CI of the paired delta excludes zero")
    print(f"-> {per_image_csv}")
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
