"""
Descriptive statistics of the VLM refinement stage, mined from the per-image
meta.json files the pipeline already wrote. No API calls, no inference.

Answers several reviewer questions the paper currently leaves open:
  * how often each stage actually fires (filter removals, overlap components,
    gap fills), and how many VLM calls that costs per image;
  * the distribution of typed rejection reasons for county gaps
    (ocean / inset_map / off_map / legend / other), which the method section
    describes but never quantifies;
  * how many townships gap-filling instantiates that the detector never
    proposed -- the hierarchy-guided recovery the method claims as novel;
  * per-stage JSON parse failures.

Run:
  python pipeline_stats.py                                  # adopted backend
  python pipeline_stats.py --batch_root results_v3/batch_pipeline_gpt
"""

import os
import json
import argparse
from collections import Counter

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))


def summarise(batch_root):
    stems = sorted(d for d in os.listdir(batch_root)
                   if os.path.isdir(os.path.join(batch_root, d)))

    n_img = 0
    calls = []                       # VLM calls per image
    removed = []                     # detections dropped by the filter
    n_dets = []
    cty_components, twn_components = [], []
    cty_gaps, twn_gaps = [], []
    cty_reasons, twn_reasons = Counter(), Counter()
    new_townships = []
    parse_fail = Counter()
    stage_missing = Counter()

    for stem in stems:
        s1p = os.path.join(batch_root, stem, "s1", "meta.json")
        s2p = os.path.join(batch_root, stem, "s2", "meta.json")
        if not os.path.exists(s1p):
            stage_missing["s1"] += 1
            continue
        s1 = json.load(open(s1p))
        n_img += 1
        c = 0

        f = s1.get("gemini_filter", {})
        if f.get("called"):
            c += 1
            removed.append(f.get("n_removed", 0))
            n_dets.append(f.get("n_detections", 0))
            if f.get("json_error"):
                parse_fail["filter"] += 1

        for key, comp_acc in (("county_overlap", cty_components),
                              ("township_overlap", twn_components)):
            ov = s1.get(key, {})
            comps = ov.get("components", [])
            comp_acc.append(len(comps))
            meta = ov.get("resolve_meta", {})
            if meta.get("called"):
                c += 1
                if (meta.get("parse") or {}).get("error"):
                    parse_fail[key] += 1

        if not os.path.exists(s2p):
            stage_missing["s2"] += 1
            calls.append(c)
            continue
        s2 = json.load(open(s2p))

        for key, gap_acc, reasons in (("county_gap_fill", cty_gaps, cty_reasons),
                                      ("township_gap_fill", twn_gaps, twn_reasons)):
            g = s2.get(key, {})
            gap_acc.append(len(g.get("gap_components", [])))
            gm = g.get("gemini", {})
            if gm.get("called"):
                c += 1
                if (gm.get("parse") or {}).get("error"):
                    parse_fail[key] += 1
            for sk in g.get("skipped_fills", []):
                r = sk.get("reject_reason")
                if r:
                    reasons[r] += 1
            # a fill that was applied is, implicitly, "accepted"
            reasons["(accepted)"] += len(g.get("applied_fills", []))

        new_townships.append(len(s2.get("township_gap_fill", {})
                                 .get("created_new_township_masks", [])))
        calls.append(c)

    def stat(x, unit=""):
        if not x:
            return "n/a"
        a = np.array(x, dtype=float)
        return (f"mean {a.mean():.2f}{unit}  median {np.median(a):.0f}  "
                f"total {int(a.sum())}  (max {int(a.max())})")

    print("=" * 74)
    print(f"REFINEMENT-STAGE STATISTICS  ({n_img} images)")
    print(f"root: {batch_root}")
    print("=" * 74)

    print(f"\nVLM calls per image        : {stat(calls)}")
    print(f"Detections shown to filter : {stat(n_dets)}")
    print(f"Detections removed by filter: {stat(removed)}")
    if removed and n_dets:
        print(f"  -> filter removal rate   : "
              f"{100 * np.sum(removed) / max(1, np.sum(n_dets)):.1f}% of detections")

    print(f"\nContested components, county   : {stat(cty_components)}")
    print(f"Contested components, township : {stat(twn_components)}")
    print(f"Gap components, county         : {stat(cty_gaps)}")
    print(f"Gap components, township       : {stat(twn_gaps)}")
    print(f"New townships instantiated by gap fill : {stat(new_townships)}")
    n_with = sum(1 for v in new_townships if v > 0)
    if new_townships:
        print(f"  -> images where >=1 township was recovered: "
              f"{n_with}/{len(new_townships)} ({100 * n_with / len(new_townships):.0f}%)")

    for label, reasons in (("COUNTY", cty_reasons), ("TOWNSHIP", twn_reasons)):
        tot = sum(reasons.values())
        print(f"\nGap decisions, {label} (n={tot}):")
        for r, k in reasons.most_common():
            print(f"    {r:14s} {k:5d}   {100 * k / max(1, tot):5.1f}%")

    print(f"\nJSON parse failures: {dict(parse_fail) or 'none'}")
    print(f"Missing stage dirs : {dict(stage_missing) or 'none'}")

    return {
        "n_images": n_img,
        "vlm_calls_per_image_mean": float(np.mean(calls)) if calls else None,
        "vlm_calls_total": int(np.sum(calls)) if calls else 0,
        "filter_removed_total": int(np.sum(removed)) if removed else 0,
        "filter_detections_total": int(np.sum(n_dets)) if n_dets else 0,
        "county_gap_reasons": dict(cty_reasons),
        "township_gap_reasons": dict(twn_reasons),
        "new_townships_total": int(np.sum(new_townships)) if new_townships else 0,
        "new_townships_mean": float(np.mean(new_townships)) if new_townships else None,
        "parse_failures": dict(parse_fail),
    }


def main():
    ap = argparse.ArgumentParser(description="Descriptive stats of the VLM refinement stage")
    ap.add_argument("--batch_root",
                    default=os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable"))
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "pipeline_stats.json"))
    args = ap.parse_args()
    out = summarise(args.batch_root)
    out["batch_root"] = args.batch_root
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
