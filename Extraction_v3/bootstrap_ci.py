"""
Paired bootstrap confidence intervals for the comparisons reported in the paper.

Motivation (reviewer point): the matched subsets are small (n=98 county, n=95
township) yet the paper draws qualitative conclusions from differences as small
as 0.013 IoU ("the structural gain costs some recall") and 0.004 IoU (backend
selection). Those need an interval, not a point estimate.

Images are clustered by source edition (windowed crops of one sheet); see
cluster_bootstrap.py for the edition-level re-verification of every interval.

Method: image-level paired bootstrap. Both systems are scored on the SAME
images, so we resample images with replacement (B times), recompute each
system's mean and the paired difference on each resample, and report the
percentile 95% CI of the difference. A two-sided bootstrap p-value is the
fraction of resamples whose difference falls on the other side of zero
(doubled, floored at 1/B).

Inputs are the per-image CSVs already written by the eval harnesses; no API
calls and no detector inference.

Run:
  python bootstrap_ci.py                      # all comparisons, B=10000
  python bootstrap_ci.py --B 1000 --seed 0
"""

import os
import csv
import json
import argparse

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))

# --- per-image score sources -------------------------------------------------
# Each entry: (csv filename, {canonical metric -> column name})
DETECTOR = ("eval_plus_matched100_fixedgt_per_image.csv", {
    "cty_iou": "cty_mean_iou", "cty_recall": "cty_recall",
    "cty_precision": "cty_precision", "cty_fp": "cty_fp",
    "twn_iou": "twn_mean_iou", "twn_recall": "twn_recall",
    "twn_precision": "twn_precision", "twn_fp": "twn_fp",
})
PIPELINE_98 = ("pipeline_fable_matched98_per_image.csv", {
    "cty_iou": "cty_mean_iou", "cty_recall": "cty_recall",
    "cty_precision": "cty_precision", "cty_fp": "cty_fp",
    "twn_iou": "twn_mean_iou", "twn_recall": "twn_recall",
    "twn_precision": "twn_precision", "twn_fp": "twn_fp",
})
PIPELINE_83 = ("pipeline_fable_matched83_per_image.csv", PIPELINE_98[1])
# township-level matched subset after retrying Gemini's API failures (Table 5)
PIPELINE_95 = ("pipeline_fable_matched95_per_image.csv", PIPELINE_98[1])

# full pipeline under each refinement backend (Table 7)
BACKENDS = {
    "Gemini 3.1 Pro": "pipeline_batch_per_image.csv",
    "Claude Opus 4.8": "pipeline_batch_claude_per_image.csv",
    "GPT-5.6 Sol": "pipeline_batch_gpt_per_image.csv",
    "Claude Fable 5.1": "pipeline_batch_fable_per_image.csv",
}
BACKEND_COLS = {"cty_iou": "final_cty_iou", "twn_iou": "final_twn_iou",
                "cty_fp": "final_cty_fp", "twn_fp": "final_twn_fp"}


def load(fname, colmap):
    """-> {image: {metric: float}}; blank cells become NaN."""
    path = os.path.join(V3_DIR, fname)
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            vals = {}
            for metric, col in colmap.items():
                raw = r.get(col, "")
                vals[metric] = float(raw) if raw not in ("", None) else np.nan
            out[r["image"]] = vals
    return out


def paired_bootstrap(a, b, B, rng):
    """a, b: 1-D arrays aligned by image. Returns dict for mean(a)-mean(b)."""
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    n = len(a)
    if n == 0:
        return None
    idx = rng.integers(0, n, size=(B, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    obs = float(a.mean() - b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided bootstrap p: mass on the far side of zero from the observation
    frac = float((diffs <= 0).mean() if obs > 0 else (diffs >= 0).mean())
    p = min(1.0, max(2 * frac, 1.0 / B))
    return {"n": n, "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "p": p, "significant": not (lo <= 0.0 <= hi)}


def compare(label, A, B_, metrics, B, rng, results, restrict=None):
    """A, B_ are {image: {metric: v}} dicts; compares on their shared images.

    `restrict` further limits the comparison to a set of image names, which the
    backend table needs: county metrics are matched on 98 images and township
    metrics on 95, so a single per-image CSV feeds two different subsets.
    """
    shared = sorted(set(A) & set(B_))
    if restrict is not None:
        shared = [i for i in shared if i in restrict]
    for m in metrics:
        a = np.array([A[i][m] for i in shared])
        b = np.array([B_[i][m] for i in shared])
        r = paired_bootstrap(a, b, B, rng)
        if r is None:
            continue
        r.update({"comparison": label, "metric": m})
        results.append(r)


def fmt(r):
    star = "  *" if r["significant"] else "  n.s."
    return (f"  {r['metric']:14s} {r['mean_a']:.3f} vs {r['mean_b']:.3f}   "
            f"delta {r['diff']:+.4f}  95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
            f"p={r['p']:.3f}{star}")


def main():
    ap = argparse.ArgumentParser(description="Paired bootstrap CIs for the paper's comparisons")
    ap.add_argument("--B", type=int, default=10000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "bootstrap_ci.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    results = []

    det = load(*DETECTOR)
    pipe98 = load(*PIPELINE_98)
    pipe95 = load(*PIPELINE_95)

    print("=" * 78)
    print(f"PAIRED BOOTSTRAP  (B={args.B}, seed={args.seed}, image-level resampling)")
    print("=" * 78)

    print("\n[1] Full pipeline - detector-only, COUNTY level (n=98)")
    compare("pipeline_vs_detector_county", pipe98, det,
            ["cty_iou", "cty_recall", "cty_precision", "cty_fp"], args.B, rng, results)
    for r in results[-4:]:
        print(fmt(r))

    print("\n[2] Full pipeline - detector-only, TOWNSHIP level (n=95)")
    before = len(results)
    compare("pipeline_vs_detector_township", pipe95, det,
            ["twn_iou", "twn_recall", "twn_precision", "twn_fp"], args.B, rng, results)
    for r in results[before:]:
        print(fmt(r))

    print("\n[3] Refinement backends, pairwise vs the adopted backend (Claude Fable 5.1)")
    print("    county metrics on the 98-image subset, township on the 95-image subset")
    bk = {k: load(v, BACKEND_COLS) for k, v in BACKENDS.items() if
          os.path.exists(os.path.join(V3_DIR, v))}
    sub98, sub95 = set(pipe98), set(load(*PIPELINE_95))
    ours = bk.get("Claude Fable 5.1")
    if ours:
        for name, tbl in bk.items():
            if name == "Claude Fable 5.1":
                continue
            before = len(results)
            compare(f"fable_vs_{name}", ours, tbl, ["cty_iou", "cty_fp"],
                    args.B, rng, results, restrict=sub98)
            compare(f"fable_vs_{name}", ours, tbl, ["twn_iou", "twn_fp"],
                    args.B, rng, results, restrict=sub95)
            print(f"\n  Claude Fable 5.1 vs {name}")
            for r in results[before:]:
                print(fmt(r))

    with open(args.out_json, "w") as f:
        json.dump({"B": args.B, "seed": args.seed, "results": results}, f, indent=2)
    print(f"\n\nResults -> {args.out_json}")
    print("* = 95% CI excludes zero;  n.s. = interval contains zero")


if __name__ == "__main__":
    main()
