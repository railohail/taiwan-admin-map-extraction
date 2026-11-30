"""
Composition analysis of Section 6.11: counties that occur in the published
figures both as the sole subject and as one of several. For each such county,
detector IoU averaged over its solitary instances and over its combined ones,
then averaged over counties; recall at IoU >= 0.5 over the instances; and the
combined instances that still fill at least a fifth of the figure.

Reads real_figures_per_region.csv and real_figures_per_image.csv
(eval_real_figures.py). Run: python real_figures_composition.py [--dir DIR]
"""

import os
import csv
import json
import argparse
from collections import defaultdict

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dir", default=V3_DIR)
    args = ap.parse_args()
    n_gt = {r["image"]: int(r["n_gt_county"]) for r in csv.DictReader(open(os.path.join(args.dir, "real_figures_per_image.csv")))}
    alone, combined = defaultdict(list), defaultdict(list)
    rows = [r for r in csv.DictReader(open(os.path.join(args.dir, "real_figures_per_region.csv"), encoding="utf-8"))
            if r["level"] == "county"]
    for r in rows:
        (alone if n_gt[r["image"]] == 1 else combined)[r["region"]].append(float(r["iou"]))
    both = sorted(set(alone) & set(combined))
    # combined instances of those counties that still fill at least a fifth of the figure
    big = [float(r["iou"]) for r in rows
           if n_gt[r["image"]] > 1 and r["region"] in both and float(r["gt_area_frac"]) >= 0.2]
    a = [v for c in both for v in alone[c]]
    b = [v for c in both for v in combined[c]]
    out = {"counties": both, "n_counties": len(both),
           "iou_alone": float(np.mean([np.mean(alone[c]) for c in both])),
           "iou_combined": float(np.mean([np.mean(combined[c]) for c in both])),
           "recall_alone": float(np.mean([v >= 0.5 for v in a])), "recall_combined": float(np.mean([v >= 0.5 for v in b])),
           "combined_fifth_iou": float(np.mean(big)) if big else float("nan"), "n_combined_fifth": len(big),
           "per_county": {c: [round(float(np.mean(alone[c])), 2), round(float(np.mean(combined[c])), 2)] for c in both}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(args.dir, "real_figures_composition.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
