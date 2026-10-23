"""
Area-proportional retrieval, evaluated on the held-out set with exact ground truth.

The paper's motivation is retrieval -- given a queried county, return the map
figures that show it, ordered by how much of the figure it occupies -- but no
experiment evaluated it. This does, without any hand annotation: the COCO
polygons give the true area of every county in every held-out image, so
relevance is measured rather than estimated.

  query      one of the counties present in the held-out set
  items      the held-out images
  relevance  the true fraction of the image occupied by that county (0 if absent)

Arms:
  keyword   the status quo, and deliberately generous: an ORACLE metadata
            baseline. Each base map sheet is titled for the county it depicts
            (臺中縣行政區域圖), so we credit the baseline with knowing that
            county exactly, and it returns every image from sheets whose title
            county matches the query. It is an upper bound on what title/keyword
            retrieval can do, and it fails in the two ways the paper predicts:
            it cannot order within the matching set, and it never returns the
            other counties a sheet also depicts.
  detector  detector-only predicted county area / image area
  pipeline  detector + VLM refinement, read from s2/masks_counties_filled.
            This is the pre-projection configuration, matching every other
            "full pipeline" row in the paper; the containment projection is
            applied only in containment_projection.py, which scores it in
            memory and does not write masks back.
  vlm       VLM-only, polygons decoded from the saved raw responses

Metrics (averaged over queries with at least `--min_relevant` relevant images):
  nDCG@k    graded gains = true area fraction
  Spearman  rank correlation over the full ranking
  MAP       binary relevance (county present at all), for a threshold-free view

No API calls. Detector arm needs the checkpoint; everything else reads from disk.

Run:
  python retrieval_heldout.py --collection matched98
  python retrieval_heldout.py --collection all476 --arms keyword,detector
"""

import os
import re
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

from Extraction_v3.retrieval_pilot import ndcg_at_k, spearman
from Extraction_v3.run_full_pipeline_batch import load_masks_dir
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)

V3_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH = os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable")
VALID = os.path.join(DATASET_DIR, "valid")
PLUS_CKPT = ("/home/railohail/sub2sup_plus/"
             "output_seg2xl_joint_full_taiwan_plus_finetune/checkpoint_best_ema.pth")


def base_edition(fname):
    """Collapse a windowed/augmented image name back to its source map sheet."""
    s = re.sub(r"\.png$", "", fname)
    s = re.sub(r"^hier_", "", s)
    s = re.sub(r"_win\d+.*$", "", s)
    s = re.sub(r"_modified.*$", "", s)
    s = re.sub(r"^combined_", "", s)
    return s


def load_gt(path, images=None):
    """{county: {image: area_frac}} plus the set of images seen."""
    gt = defaultdict(dict)
    seen = set()
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["level"] != "county":
                continue
            img = r["image"]
            if images is not None and img not in images:
                continue
            seen.add(img)
            gt[r["region"]][img] = float(r["gt_area_frac"])
    return gt, seen


def keyword_oracle(gt, images, mode="title", tau=0.05):
    """Text-based retrieval baselines, both given oracle metadata.

    mode="title": the sheet's metadata names the ONE county it is titled for
        (臺中縣行政區域圖), taken as its largest county by true area. This models
        map-sheet titling.
    mode="mentions": the metadata names EVERY county occupying more than `tau` of
        the sheet. This models a paper whose text mentions each region it
        substantively covers, and is the stronger baseline -- it fixes the main
        objection to the title variant, namely that real text is not restricted
        to a single place name.

    Both are oracles: no real metadata is this accurate. Neither can order within
    the set it returns, because every match scores identically -- which is the
    limitation the paper attributes to text-based retrieval, and is independent
    of how many counties the metadata names.
    """
    by_edition = defaultdict(lambda: defaultdict(float))
    n_imgs = defaultdict(int)
    for cty, per_img in gt.items():
        for img, a in per_img.items():
            by_edition[base_edition(img)][cty] += a
    for img in images:
        n_imgs[base_edition(img)] += 1

    meta = {}
    for ed, d in by_edition.items():
        if not d:
            continue
        if mode == "title":
            meta[ed] = {max(d, key=d.get)}
        else:
            # mean area share of each county across the sheet's images
            k = max(1, n_imgs.get(ed, 1))
            meta[ed] = {c for c, a in d.items() if a / k > tau} or {max(d, key=d.get)}

    scores = defaultdict(dict)
    for cty in gt:
        for img in images:
            scores[cty][img] = 1.0 if cty in meta.get(base_edition(img), ()) else 0.0
    return scores, meta


def pipeline_scores(images, county_set):
    """Predicted county area / image area, from the saved final masks."""
    name_map = {n: n for n in county_set}
    out = defaultdict(dict)
    for img in images:
        stem = os.path.splitext(img)[0]
        d = os.path.join(BATCH, stem, "s2", "masks_counties_filled")
        if not os.path.isdir(d):
            continue
        with Image.open(os.path.join(VALID, img)) as im:
            W, H = im.size
        for n, m in load_masks_dir(d, name_map).items():
            if n in county_set:
                out[n][img] = float(m.sum()) / float(H * W)
    return out


def detector_scores(images, county_set, checkpoint, threshold=0.2):
    from Extraction_v3.extract_counties_with_gemini_filter import (
        collect_detections, aggregate_per_county, denoise_county_dict,
    )
    from extract_township_mask_and_fit_shapefile import load_model
    class_names, n_counties = build_class_names(DATASET_DIR)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    model = load_model("joint", checkpoint, len(class_names))
    out = defaultdict(dict)
    for i, img in enumerate(images):
        p = os.path.join(VALID, img)
        if not os.path.exists(p):
            continue
        rgb = np.array(Image.open(p).convert("RGB"))
        H, W = rgb.shape[:2]
        dets = collect_detections(model.predict(Image.fromarray(rgb), threshold=threshold),
                                  class_names, n_counties)
        per_county, _ = aggregate_per_county(dets, {d["index"] for d in dets}, t2c, H, W)
        m = {n: v["mask"] for n, v in per_county.items() if n not in NON_COUNTY_CLASS_NAMES}
        m, _ = denoise_county_dict(m, "cty")
        for n, mm in m.items():
            if n in county_set:
                out[n][img] = float(mm.sum()) / float(H * W)
        if (i + 1) % 50 == 0:
            print(f"    detector {i+1}/{len(images)}", flush=True)
    return out


def vlm_scores(images, county_set, raw_dir="fable_only_raw"):
    from Extraction_v3.coord_decode import decode_regions as decode_auto
    from Extraction_v3.gemini_only_baseline import clean_json_text
    from Extraction_v3.rescore_claude import resize_for_gemini, GEMINI_MAX_DIM
    coco = json.load(open(os.path.join(VALID, COCO_ANN_FILENAME)))
    order = [im["file_name"] for im in coco["images"]]
    out = defaultdict(dict)
    for img in images:
        if img not in order:
            continue
        p = os.path.join(V3_DIR, raw_dir, f"{order.index(img):03d}.txt")
        if not os.path.exists(p):
            continue
        raw = open(p, encoding="utf-8").read()
        try:
            regions = json.loads(clean_json_text(raw)).get("regions", [])
        except Exception:
            continue
        rgb = np.array(Image.open(os.path.join(VALID, img)).convert("RGB"))
        H, W = rgb.shape[:2]
        sent, _ = resize_for_gemini(rgb, GEMINI_MAX_DIM)
        dec, _ = decode_auto(regions, H, W, sent.shape[:2], mode="auto")
        for n, m in dec.items():
            if n in county_set:
                out[n][img] = float(m.sum()) / float(H * W)
    return out


def average_precision(ranked_rel):
    hits, s = 0, 0.0
    for i, r in enumerate(ranked_rel):
        if r > 0:
            hits += 1
            s += hits / (i + 1)
    return s / hits if hits else None


def evaluate(gt, runs, images, k, min_relevant):
    """Returns (summary, per_query) -- per_query keeps the aligned per-query
    scores each arm obtained, so arms can be compared by a paired bootstrap over
    queries rather than by their means alone."""
    queries = [c for c, per_img in gt.items()
               if sum(1 for i in images if per_img.get(i, 0.0) > 0) >= min_relevant]
    res, per_query = {}, {}
    for name, sc in runs.items():
        nd, sp, ap = [], [], []
        for cty in queries:
            gains = [gt[cty].get(i, 0.0) for i in images]
            s = [sc.get(cty, {}).get(i, 0.0) for i in images]
            order = sorted(range(len(images)), key=lambda j: -s[j])
            nd.append(ndcg_at_k([gains[j] for j in order], gains, k))
            sp.append(spearman(s, gains))
            ap.append(average_precision([gains[j] for j in order]))
        m = lambda v: float(np.mean([x for x in v if x is not None])) if any(
            x is not None for x in v) else None
        res[name] = {"queries": len(queries), f"nDCG@{k}": m(nd),
                     "spearman": m(sp), "MAP": m(ap)}
        per_query[name] = {f"nDCG@{k}": nd, "spearman": sp, "MAP": ap}
    return res, per_query, queries


def paired_bootstrap_queries(per_query, a, b, metric, B=10000, seed=0):
    """Resample QUERIES (the unit of replication here) and compare two arms."""
    rng = np.random.default_rng(seed)
    x = np.array([v if v is not None else np.nan for v in per_query[a][metric]])
    y = np.array([v if v is not None else np.nan for v in per_query[b][metric]])
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None
    idx = rng.integers(0, len(x), size=(B, len(x)))
    d = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(x.mean() - y.mean()), "ci95": [float(lo), float(hi)],
            "significant": not (lo <= 0 <= hi), "n_queries": int(len(x))}


def main():
    ap = argparse.ArgumentParser(description="Retrieval on the held-out set, exact GT")
    ap.add_argument("--region_csv", default=os.path.join(V3_DIR, "eval_plus_476_per_region.csv"))
    ap.add_argument("--collection", default="matched98", choices=["matched98", "all476"])
    ap.add_argument("--subset_csv", default=os.path.join(
        V3_DIR, "eval_plus_matched100_fixedgt_per_image.csv"))
    ap.add_argument("--arms", default="keyword,vlm,detector,pipeline")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--tau", type=float, default=0.05,
                    help="area share above which the mentions-oracle names a county")
    ap.add_argument("--min_relevant", type=int, default=3)
    ap.add_argument("--checkpoint", default=PLUS_CKPT)
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "retrieval_heldout.json"))
    args = ap.parse_args()

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)

    keep = None
    if args.collection == "matched98":
        with open(args.subset_csv) as f:
            keep = {r["image"] for r in csv.DictReader(f)}
        if os.path.isdir(BATCH):
            have = {d + ".png" for d in os.listdir(BATCH)}
            keep &= have
    gt, images = load_gt(args.region_csv, keep)
    images = sorted(images)
    n_ed = len({base_edition(i) for i in images})
    print(f"[setup] collection: {len(images)} images from {n_ed} base editions; "
          f"{len(gt)} candidate query counties")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    runs = {}
    if "keyword" in arms:
        runs["keyword (title)"], m1 = keyword_oracle(gt, images, "title")
        runs["keyword (mentions)"], m2 = keyword_oracle(gt, images, "mentions", args.tau)
        avg = lambda m: sum(len(v) for v in m.values()) / max(1, len(m))
        print(f"[keyword] title: {avg(m1):.1f} counties/sheet; "
              f"mentions(tau={args.tau}): {avg(m2):.1f} counties/sheet")
    if "vlm" in arms:
        runs["VLM-only"] = vlm_scores(images, county_set)
        print(f"[vlm] scored {sum(len(v) for v in runs['VLM-only'].values())} pairs")
    if "detector" in arms:
        print("[detector] running detector ...")
        runs["detector-only"] = detector_scores(images, county_set, args.checkpoint)
    if "pipeline" in arms:
        runs["pipeline (ours)"] = pipeline_scores(images, county_set)
        print(f"[pipeline] scored {sum(len(v) for v in runs['pipeline (ours)'].values())} pairs")

    res, per_query, queries = evaluate(gt, runs, images, args.k, args.min_relevant)
    ndcg = f"nDCG@{args.k}"
    print("\n" + "=" * 72)
    print(f"AREA-PROPORTIONAL RETRIEVAL  ({len(images)} images, exact ground truth)")
    print("=" * 72)
    print(f"{'arm':<20}{'queries':>9}{ndcg:>10}{'Spearman':>11}{'MAP':>9}")
    for n, d in res.items():
        f = lambda v: (f"{v:.3f}" if v is not None else "n/a")
        print(f"{n:<20}{d['queries']:>9}{f(d[ndcg]):>10}{f(d['spearman']):>11}{f(d['MAP']):>9}")

    cmps = {}
    names = list(runs)
    base = "keyword (mentions)" if "keyword (mentions)" in names else names[0]
    print(f"\nPaired bootstrap over queries (n={len(queries)}), {ndcg}:")
    for n in names:
        if n == base:
            continue
        c = paired_bootstrap_queries(per_query, n, base, ndcg)
        if c:
            cmps[f"{n} vs {base}"] = c
            print(f"  {n:<18} {c['diff']:+.3f}  95% CI [{c['ci95'][0]:+.3f}, "
                  f"{c['ci95'][1]:+.3f}]{'  *' if c['significant'] else '  n.s.'}")
    if "detector-only" in names and "pipeline (ours)" in names:
        c = paired_bootstrap_queries(per_query, "pipeline (ours)", "detector-only", ndcg)
        if c:
            cmps["pipeline vs detector-only"] = c
            print(f"  {'pipeline vs detector':<18} {c['diff']:+.3f}  95% CI "
                  f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
                  f"{'  *' if c['significant'] else '  n.s.'}")

    json.dump({"collection": args.collection, "n_images": len(images),
               "n_base_editions": n_ed, "k": args.k,
               "min_relevant": args.min_relevant, "queries": queries,
               "results": res, "comparisons": cmps},
              open(args.out_json, "w"), indent=2, ensure_ascii=False)
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
