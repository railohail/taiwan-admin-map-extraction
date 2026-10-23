"""
Containment analysis: is the paper's headline "98.3% of township area lies
inside the parent county" actually evidence for the containment contribution?

Compares the ground-truth-free containment-violation metric between
  (a) detector-only  -- det98_containment_per_image.csv, and
  (b) the full VLM refinement pipeline -- pipeline_batch_fable_per_image.csv
on the same images, with a paired bootstrap CI, and then tests the mechanism
that would explain any regression: the county gap-filler rejects most gaps
(ocean / legend / inset_map) while the township gap-filler accepts most of
them, so townships grow into area their parent county never claims.

No API calls, no inference -- reads scores and meta.json already on disk.

Run:
  python containment_analysis.py
"""

import os
import csv
import json
import argparse

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(os.path.join(V3_DIR, path)) as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def fnum(row, key):
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def main():
    ap = argparse.ArgumentParser(description="Containment: detector-only vs full pipeline")
    ap.add_argument("--detector_csv", default="det98_containment_per_image.csv")
    ap.add_argument("--pipeline_csv", default="pipeline_batch_fable_per_image.csv")
    ap.add_argument("--batch_root", default=os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable"))
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "containment_analysis.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    det = read_csv(args.detector_csv)
    pipe = read_csv(args.pipeline_csv)
    shared = sorted(set(det) & set(pipe))

    d = np.array([fnum(det[i], "containment_violation") for i in shared])
    p = np.array([fnum(pipe[i], "containment_viol_final") for i in shared])
    pre = np.array([fnum(pipe[i], "containment_viol_pre") for i in shared])
    ok = ~(np.isnan(d) | np.isnan(p))
    d, p, pre, imgs = d[ok], p[ok], pre[ok], [s for s, k in zip(shared, ok) if k]
    n = len(d)

    idx = rng.integers(0, n, size=(args.B, n))
    diffs = p[idx].mean(axis=1) - d[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    obs = float(p.mean() - d.mean())

    print("=" * 74)
    print(f"CONTAINMENT VIOLATION  (township area outside parent county; lower better)")
    print(f"n = {n} images, paired, B = {args.B}")
    print("=" * 74)
    print(f"  detector-only        : {d.mean():.4f}   ({100*(1-d.mean()):.2f}% contained)")
    print(f"  + filter (pre)       : {pre.mean():.4f}")
    print(f"  full pipeline (final): {p.mean():.4f}   ({100*(1-p.mean()):.2f}% contained)")
    print(f"\n  pipeline - detector  : {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"  -> the refinement {'INCREASES' if obs > 0 else 'reduces'} violation"
          f"{' significantly' if not (lo <= 0 <= hi) else ' (n.s.)'}")
    print(f"  images where pipeline is worse: {int((p > d).sum())}/{n}")

    # --- mechanism: township fills accepted vs county fills accepted ---------
    acc_t, acc_c, viol = [], [], []
    for img in imgs:
        s2 = os.path.join(args.batch_root, os.path.splitext(img)[0], "s2", "meta.json")
        if not os.path.exists(s2):
            continue
        m = json.load(open(s2))
        nt = len(m.get("township_gap_fill", {}).get("applied_fills", []))
        nc = len(m.get("county_gap_fill", {}).get("applied_fills", []))
        acc_t.append(nt)
        acc_c.append(nc)
        viol.append(float(pipe[img]["containment_viol_final"]))
    acc_t, acc_c, viol = np.array(acc_t), np.array(acc_c), np.array(viol)

    print("\n" + "-" * 74)
    print("MECHANISM: asymmetric gap acceptance between the two levels")
    print("-" * 74)
    print(f"  township gap fills applied : {acc_t.sum():4d} total, mean {acc_t.mean():.2f}/image")
    print(f"  county   gap fills applied : {acc_c.sum():4d} total, mean {acc_c.mean():.2f}/image")
    if acc_t.std() > 0 and viol.std() > 0:
        r = float(np.corrcoef(acc_t, viol)[0, 1])
        print(f"\n  corr(township fills applied, final violation) = {r:+.3f}")
    none_t = viol[acc_t == 0]
    some_t = viol[acc_t > 0]
    if len(none_t) and len(some_t):
        print(f"  mean violation, images with NO township fill  : {none_t.mean():.4f}  (n={len(none_t)})")
        print(f"  mean violation, images WITH township fill(s)  : {some_t.mean():.4f}  (n={len(some_t)})")

    out = {
        "n_images": n,
        "detector_only_violation": float(d.mean()),
        "filter_stage_violation": float(pre.mean()),
        "full_pipeline_violation": float(p.mean()),
        "diff_pipeline_minus_detector": obs,
        "ci95": [float(lo), float(hi)],
        "significant": not (lo <= 0 <= hi),
        "n_images_pipeline_worse": int((p > d).sum()),
        "township_fills_total": int(acc_t.sum()),
        "county_fills_total": int(acc_c.sum()),
        "corr_township_fills_vs_violation":
            float(np.corrcoef(acc_t, viol)[0, 1]) if acc_t.std() > 0 else None,
        "violation_no_township_fill": float(none_t.mean()) if len(none_t) else None,
        "violation_with_township_fill": float(some_t.mean()) if len(some_t) else None,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
