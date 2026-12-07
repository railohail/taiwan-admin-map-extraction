"""Paired comparison of methods on the 80 real figures, with a bootstrap that
resamples whole sources (figures from one paper move together).

    python ablation_compare.py NAME=CSV[:prefix] NAME=CSV[:prefix] ...

prefix is the column prefix: 'det' (detector, default) or 'reb' (rebuild CSV).
Prints the mean of each method, then every method minus the first one with a
95 % interval. Missing IoU values count as 0 and missing FP as 0.
"""
import csv
import sys

import numpy as np

METRICS = ("cty_iou", "twn_iou", "cty_fp", "twn_fp")
N_BOOT = 10000


def load(spec):
    name, rest = spec.split("=", 1)
    path, _, prefix = rest.partition(":")
    prefix = prefix or "det"
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals = []
            for m in METRICS:
                v = r.get(f"{prefix}_{m}", "")
                vals.append(float(v) if v not in ("", "nan") else 0.0)
            rows[r["image"]] = (r["source"], vals)
    return name, rows


def main():
    methods = [load(s) for s in sys.argv[1:]]
    images = sorted(set.intersection(*(set(r) for _, r in methods)))
    for name, rows in methods:
        if len(rows) != len(images):
            print(f"warning: {name} has {len(rows)} figures, {len(images)} shared")
    sources = sorted({methods[0][1][i][0] for i in images})
    by_source = {s: [k for k, i in enumerate(images) if methods[0][1][i][0] == s] for s in sources}
    data = np.array([[rows[i][1] for i in images] for _, rows in methods])  # M x N x 4

    print(f"{len(images)} figures, {len(sources)} sources\n")
    print(f"{'method':<28}" + "".join(f"{m:>12}" for m in METRICS))
    for (name, _), d in zip(methods, data):
        print(f"{name:<28}" + "".join(f"{v:>12.3f}" for v in d.mean(0)))

    rng = np.random.default_rng(0)
    idx_lists = [np.array(by_source[s]) for s in sources]
    boots = [np.concatenate([idx_lists[j] for j in rng.integers(0, len(sources), len(sources))])
             for _ in range(N_BOOT)]
    base_name = methods[0][0]
    print(f"\npaired difference vs {base_name} (95 % source-clustered bootstrap)")
    for (name, _), d in zip(methods[1:], data[1:]):
        diff = d - data[0]
        bs = np.array([diff[b].mean(0) for b in boots])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        cells = "".join(f"{m:>9} {diff.mean(0)[k]:+.3f} [{lo[k]:+.3f}, {hi[k]:+.3f}]"
                        for k, m in enumerate(METRICS))
        print(f"{name:<28}{cells}")


if __name__ == "__main__":
    main()
