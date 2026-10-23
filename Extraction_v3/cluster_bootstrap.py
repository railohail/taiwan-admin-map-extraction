"""
Edition-clustered bootstrap for every paired comparison the paper reports.

Why this exists: the 98-image matched subset is not 98 independent samples.
80 of its images are windowed crops of five source map sheets (16 windows
each, plus the sheet's own single-county crop); the remaining images are one
window each from ~20 further sheets. `bootstrap_ci.py` and the containment
scripts resample IMAGES, which treats sixteen crops of one sheet as sixteen
independent observations and understates every interval.

This script recomputes each comparison two ways on the same per-image CSVs:

  image    -- resample images with replacement (what the paper reported)
  cluster  -- resample SOURCE EDITIONS with replacement, keeping every image
              of a drawn edition (a cluster bootstrap; Field & Welsh 2007)

and prints them side by side, flagging any comparison whose verdict
(CI excludes zero or not) changes. Point estimates are unaffected.

Editions are identified from the image stem: `hier_10001-1_...` and
`hier_combined_10001-1_...` are the same TIF and share a cluster.

No API calls, no inference. Inputs are the per-image CSVs already on disk
(run containment_by_stage.py once first; it now writes its per-image CSV).

Run:
  python cluster_bootstrap.py
  python cluster_bootstrap.py --B 10000 --seed 0
"""

import os
import re
import csv
import json
import argparse
import collections

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))


# --- edition (cluster) id ----------------------------------------------------
def edition_of(image):
    """'hier_combined_10001-1_modified_noise_clean_win0_xy_95.png' -> '10001-1'."""
    s = re.sub(r"\.(png|jpg)$", "", image)
    s = re.sub(r"^hier_(combined_)?", "", s)
    s = re.sub(r"_modified_noise.*$", "", s)
    return s


# --- loading -----------------------------------------------------------------
def load(fname, colmap=None):
    """-> {image: {metric: float}}; blank cells NaN. colmap None keeps all columns."""
    out = {}
    with open(os.path.join(V3_DIR, fname)) as f:
        for r in csv.DictReader(f):
            cols = colmap or {k: k for k in r if k != "image"}
            vals = {}
            for metric, col in cols.items():
                raw = r.get(col, "")
                try:
                    vals[metric] = float(raw) if raw not in ("", None) else np.nan
                except ValueError:
                    vals[metric] = np.nan
            out[r["image"]] = vals
    return out


STD = {"cty_iou": "cty_mean_iou", "cty_recall": "cty_recall",
       "cty_precision": "cty_precision", "cty_fp": "cty_fp",
       "twn_iou": "twn_mean_iou", "twn_recall": "twn_recall",
       "twn_precision": "twn_precision", "twn_fp": "twn_fp"}
BACKEND_COLS = {"cty_iou": "final_cty_iou", "twn_iou": "final_twn_iou",
                "cty_fp": "final_cty_fp", "twn_fp": "final_twn_fp"}
BACKENDS = {
    "Gemini 3.1 Pro": "pipeline_batch_per_image.csv",
    "Claude Opus 4.8": "pipeline_batch_claude_per_image.csv",
    "GPT-5.6 Sol": "pipeline_batch_gpt_per_image.csv",
    "Claude Fable 5.1": "pipeline_batch_fable_per_image.csv",
}


# --- bootstrap ---------------------------------------------------------------
def _ci(diffs, obs, B):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    frac = float((diffs <= 0).mean() if obs > 0 else (diffs >= 0).mean())
    p = min(1.0, max(2 * frac, 1.0 / B))
    return {"ci_lo": float(lo), "ci_hi": float(hi), "p": p,
            "significant": not (lo <= 0.0 <= hi)}


def image_bootstrap(a, b, B, rng):
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return _ci(diffs, float(a.mean() - b.mean()), B)


def cluster_bootstrap(a, b, groups, B, rng):
    """Resample clusters with replacement; the statistic is the mean over all
    images of the drawn clusters (so a 16-image sheet keeps its weight)."""
    d = a - b
    labels = sorted(set(groups))
    members = [np.flatnonzero(np.array(groups) == g) for g in labels]
    sizes = np.array([len(m) for m in members])
    sums = np.array([d[m].sum() for m in members])
    G = len(labels)
    idx = rng.integers(0, G, size=(B, G))
    diffs = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return _ci(diffs, float(d.mean()), B)


def compare(label, A, B_, metrics, B, rng, results, restrict=None):
    shared = sorted(set(A) & set(B_))
    if restrict is not None:
        shared = [i for i in shared if i in restrict]
    for m in metrics:
        a = np.array([A[i][m] for i in shared], dtype=float)
        b = np.array([B_[i][m] for i in shared], dtype=float)
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        imgs = [i for i, k in zip(shared, ok) if k]
        if len(a) == 0:
            continue
        groups = [edition_of(i) for i in imgs]
        r = {"comparison": label, "metric": m, "n": int(len(a)),
             "n_clusters": len(set(groups)),
             "mean_a": float(a.mean()), "mean_b": float(b.mean()),
             "diff": float(a.mean() - b.mean()),
             "image": image_bootstrap(a, b, B, rng),
             "cluster": cluster_bootstrap(a, b, groups, B, rng)}
        r["verdict_changes"] = r["image"]["significant"] != r["cluster"]["significant"]
        results.append(r)


def fmt(r):
    i, c = r["image"], r["cluster"]
    flag = "  <-- verdict changes" if r["verdict_changes"] else ""
    return (f"  {r['metric']:12s} {r['mean_a']:.3f} vs {r['mean_b']:.3f}  "
            f"d={r['diff']:+.4f}   image [{i['ci_lo']:+.4f},{i['ci_hi']:+.4f}]"
            f"{'*' if i['significant'] else ' '}   "
            f"cluster [{c['ci_lo']:+.4f},{c['ci_hi']:+.4f}]"
            f"{'*' if c['significant'] else ' '}  (n={r['n']}, "
            f"editions={r['n_clusters']}){flag}")


def section(title, results, start):
    print(f"\n{title}")
    for r in results[start:]:
        print(fmt(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "cluster_bootstrap.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    results = []

    det = load("eval_plus_matched100_fixedgt_per_image.csv", STD)
    pipe98 = load("pipeline_fable_matched98_per_image.csv", STD)
    pipe95 = load("pipeline_fable_matched95_per_image.csv", STD)
    rule = load("rule_based_per_image.csv", STD)
    sub98, sub95 = set(pipe98), set(pipe95)

    # cluster structure of the evaluation subset
    cnt = collections.Counter(edition_of(i) for i in sub98)
    print("=" * 100)
    print(f"EDITION-CLUSTERED BOOTSTRAP  (B={args.B}, seed={args.seed})")
    print("=" * 100)
    print(f"98-image county subset: {len(cnt)} source editions; images per edition: "
          f"{sorted(cnt.values(), reverse=True)}")
    big = sum(v for v in cnt.values() if v > 1)
    print(f"  {big} of {sum(cnt.values())} images come from the "
          f"{sum(1 for v in cnt.values() if v > 1)} multi-window editions")

    s = len(results)
    compare("pipeline_vs_detector_county", pipe98, det,
            ["cty_iou", "cty_recall", "cty_precision", "cty_fp"], args.B, rng, results)
    section("[1] Full pipeline vs detector-only, COUNTY (n=98)  [Table 4, Sec 6.3]", results, s)

    s = len(results)
    compare("pipeline_vs_detector_township", pipe95, det,
            ["twn_iou", "twn_recall", "twn_precision", "twn_fp"], args.B, rng, results)
    section("[2] Full pipeline vs detector-only, TOWNSHIP (n=95)  [Table 5, Sec 6.3]", results, s)

    s = len(results)
    compare("rule_vs_detector", rule, det, ["cty_iou", "cty_fp"], args.B, rng, results, restrict=sub98)
    compare("rule_vs_detector", rule, det, ["twn_iou", "twn_fp"], args.B, rng, results, restrict=sub95)
    compare("pipeline_vs_rule", pipe98, rule, ["cty_iou", "cty_fp"], args.B, rng, results, restrict=sub98)
    compare("pipeline_vs_rule", pipe95, rule, ["twn_iou", "twn_fp"], args.B, rng, results, restrict=sub95)
    section("[3] Rule-based control  [Sec 6.6]  (county on 98, township on 95)", results, s)

    s = len(results)
    bk = {k: load(v, BACKEND_COLS) for k, v in BACKENDS.items()
          if os.path.exists(os.path.join(V3_DIR, v))}
    ours = bk["Claude Fable 5.1"]
    for name, tbl in bk.items():
        if name == "Claude Fable 5.1":
            continue
        compare(f"fable_vs_{name}", ours, tbl, ["cty_iou", "cty_fp"], args.B, rng, results, restrict=sub98)
        compare(f"fable_vs_{name}", ours, tbl, ["twn_iou", "twn_fp"], args.B, rng, results, restrict=sub95)
    section("[4] Refinement backends vs Claude Fable 5  [Table 10, Sec 6.9]", results, s)

    s = len(results)
    stage = load("containment_by_stage_per_image.csv")
    proj = load("containment_projection_per_image.csv")
    pairs = [("filter", "detector"), ("overlap", "filter"), ("gapfill", "overlap"), ("gapfill", "detector")]
    for new, old in pairs:
        A = {i: {"viol": v[new]} for i, v in stage.items()}
        Bd = {i: {"viol": v[old]} for i, v in stage.items()}
        compare(f"containment_{new}_vs_{old}", A, Bd, ["viol"], args.B, rng, results)
    A = {i: {"viol": v["expand_viol"], "cty_iou": v["expand_cty_iou"], "twn_iou": v["expand_twn_iou"]}
         for i, v in proj.items()}
    Bd = {i: {"viol": v["none_viol"], "cty_iou": v["none_cty_iou"], "twn_iou": v["none_twn_iou"]}
          for i, v in proj.items()}
    compare("projection_expand_vs_none", A, Bd, ["viol", "cty_iou"], args.B, rng, results)
    A = {i: {"twn_iou": v["clip_twn_iou"]} for i, v in proj.items()}
    compare("projection_clip_vs_none", A, Bd, ["twn_iou"], args.B, rng, results)
    section("[5] Containment by stage and projection  [Table 9, Sec 6.8]", results, s)

    s = len(results)
    som = load("som_county_per_image.csv")
    poly = load("fable_county_per_image_peraxis.csv")
    A = {i: {"cty_iou": v["mean_iou"]} for i, v in som.items()}
    Bd = {i: {"cty_iou": v["mean_iou"]} for i, v in poly.items()}
    # Table 7 is on the 81 parseable images that also lie in the 98-image subset
    compare("som_vs_polygon", A, Bd, ["cty_iou"], args.B, rng, results, restrict=sub98)
    section("[6] Set-of-marks vs polygon protocol, Claude Fable 5  [Table 7, Sec 6.5]", results, s)

    changed = [r for r in results if r["verdict_changes"]]
    print("\n" + "=" * 100)
    print(f"{len(results)} comparisons; verdict changes under cluster resampling: {len(changed)}")
    for r in changed:
        print(f"  {r['comparison']} / {r['metric']}: image "
              f"{'sig' if r['image']['significant'] else 'n.s.'} -> cluster "
              f"{'sig' if r['cluster']['significant'] else 'n.s.'}")
    print("* = 95% CI excludes zero")

    with open(args.out_json, "w") as f:
        json.dump({"B": args.B, "seed": args.seed,
                   "editions_in_98_subset": dict(cnt), "results": results}, f, indent=2)
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
