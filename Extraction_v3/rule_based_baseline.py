"""
Rule-based (non-VLM) refinement baseline.

The paper currently compares VLM-only, detector-only, and detector+VLM. The
missing control is detector + *conventional* post-processing: if standard
heuristics plus the shapefile hierarchy recover most of the gain, then the
credit belongs to the hierarchy lookup and the geometry, not to VLM reasoning.

This baseline runs the SAME pipeline scaffolding as the VLM version -- same
detector, same connected-component overlap finder, same visible-map estimator,
same gap finder, same denoising, same scorer -- and replaces only the three
*decision* functions:

  (1) filtering        confidence threshold, background-overlap rejection, and a
                       shapefile area-consistency test (a detection whose area
                       disagrees with the area its administrative unit should
                       occupy, given the image's estimated scale, is dropped)
  (2) overlap          each contested component goes to the candidate with the
                       highest detector confidence, breaking ties by centroid
                       distance; --overlap_rule centroid|confidence|watershed
  (3) gap filling      each gap goes to the adjacent unit with the largest
                       dilated contact area, restricted to shapefile-adjacent
                       units; oversized gaps are rejected as non-administrative
                       (the rule-based stand-in for the VLM's ocean/legend/
                       inset_map rejection)

It therefore has access to exactly the same external knowledge as the VLM stage
(the MOI shapefile hierarchy, adjacency, and areas) and differs only in that its
decisions are deterministic rather than reasoned.

Hyperparameters are tuned on a DEV set disjoint from the evaluation subset
(--tune), so the reported numbers are not selected on the images they score.

Run:
  python rule_based_baseline.py --tune --dev_exclude eval_plus_matched100_fixedgt_per_image.csv
  python rule_based_baseline.py --images_from eval_plus_matched100_fixedgt_per_image.csv
"""

import os
import sys
import csv
import json
import argparse
import itertools

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.run_full_pipeline_batch import containment_violation
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
    collect_detections, aggregate_per_county, denoise_county_dict,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks, build_per_township_masks,
    denoise_components_only, find_overlap_components, apply_overlap_decisions,
)
from Extraction_v3.extract_counties_townships_gap_fill_gemini import (
    estimate_visible_map_mask, find_gap_components,
)
from extract_township_mask_and_fit_shapefile import load_model

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PLUS_CHECKPOINT = ("/home/railohail/sub2sup_plus/"
                   "output_seg2xl_joint_full_taiwan_plus_finetune/checkpoint_best_ema.pth")
PRIORS = os.path.join(V3_DIR, "shapefile_priors.json")

# geometry constants copied from the VLM stages so the two are comparable
OVERLAP_MIN_PIXELS = 200
COUNTY_GAP_MIN_PIXELS, COUNTY_GAP_DILATE, COUNTY_GAP_OPEN = 1500, 40, 2
TOWNSHIP_GAP_MIN_PIXELS, TOWNSHIP_GAP_DILATE, TOWNSHIP_GAP_OPEN = 400, 25, 2


# ----------------------------------------------------------------- rules ----
def rule_filter(dets, visible, priors, conf_thr, bg_frac, area_ratio_k):
    """Return the set of detection indices to KEEP.

    Three conventional tests, in order of increasing use of external knowledge:
      confidence  -- drop low-scoring detections outright;
      background  -- drop detections lying mostly off the visible map;
      area prior  -- estimate the image's scale as the median of
                     (predicted area / shapefile area) over detections, then
                     drop any detection whose own ratio departs from that
                     estimate by more than a factor of `area_ratio_k`.
    """
    keep = set()
    survivors = []
    for d in dets:
        if d["confidence"] < conf_thr:
            continue
        m = d["mask"]
        a = int(m.sum())
        if a == 0:
            continue
        if visible is not None and float((m & ~visible).sum()) / a > bg_frac:
            continue
        survivors.append(d)

    if not survivors or not area_ratio_k:
        return {d["index"] for d in survivors}

    # scale = px per unit shapefile area, estimated robustly across detections
    ratios = {}
    for d in survivors:
        prior = _prior_area(d, priors)
        if prior:
            ratios[d["index"]] = float(d["mask"].sum()) / prior
    if len(ratios) >= 3:
        scale = float(np.median(list(ratios.values())))
        for d in survivors:
            r = ratios.get(d["index"])
            if r is not None and scale > 0:
                f = r / scale
                if f > area_ratio_k or f < 1.0 / area_ratio_k:
                    continue
            keep.add(d["index"])
    else:
        keep = {d["index"] for d in survivors}
    return keep


def _prior_area(d, priors):
    if d["kind"] == "county":
        return priors["county_area"].get(d["name"])
    if d["name"] in priors.get("township_name_ambiguous", []):
        return None  # prior unreliable for names shared across counties
    return priors["township_area_by_name"].get(d["name"])


def resolve_overlaps_rule(masks, components, conf_by_name, rule):
    """Deterministic replacement for the VLM's overlap arbitration."""
    decisions = {}
    for c in components:
        cands = c["candidates"]
        comp = c["mask"]
        if rule == "confidence":
            decisions[c["id"]] = max(cands, key=lambda n: (conf_by_name.get(n, 0.0),
                                                           int(masks[n].sum())))
        elif rule == "centroid":
            cy, cx = c["centroid_xy"][1], c["centroid_xy"][0]
            best, bestd = None, None
            for n in cands:
                ys, xs = np.nonzero(masks[n] & ~comp)
                if len(ys) == 0:
                    ys, xs = np.nonzero(masks[n])
                if len(ys) == 0:
                    continue
                dist = (ys.mean() - cy) ** 2 + (xs.mean() - cx) ** 2
                if bestd is None or dist < bestd:
                    best, bestd = n, dist
            decisions[c["id"]] = best or cands[0]
        else:  # watershed: nearest uncontested seed pixel wins the component
            best, bestd = None, None
            for n in cands:
                seed = masks[n] & ~comp
                if not seed.any():
                    continue
                dt = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3)
                dist = float(dt[comp].mean())
                if bestd is None or dist < bestd:
                    best, bestd = n, dist
            decisions[c["id"]] = best or cands[0]
    return apply_overlap_decisions(masks, components, decisions)[0]


def fill_gaps_rule(masks, visible, priors, level, parent_of=None, parent_masks=None,
                   max_gap_frac=0.05):
    """Assign each gap to its largest-contact shapefile-adjacent neighbour.

    Gaps larger than `max_gap_frac` of the visible map are rejected: they are
    overwhelmingly ocean, legend panels, or inset maps rather than unclaimed
    administrative area. This is the rule-based stand-in for the VLM's typed
    rejection, and it is the only place the baseline can refuse a gap.
    """
    if not masks:
        return masks, 0, 0
    min_px = COUNTY_GAP_MIN_PIXELS if level == "county" else TOWNSHIP_GAP_MIN_PIXELS
    dil = COUNTY_GAP_DILATE if level == "county" else TOWNSHIP_GAP_DILATE
    opn = COUNTY_GAP_OPEN if level == "county" else TOWNSHIP_GAP_OPEN
    comps, _ = find_gap_components(visible, masks, min_px, None, dil, opn)
    if not comps:
        return masks, 0, 0

    adj = (priors["county_adjacency"] if level == "county"
           else priors["township_adjacency_by_name"])
    vis_area = max(1, int(visible.sum()))
    out = {n: m.copy() for n, m in masks.items()}
    n_fill = n_reject = 0

    for c in comps:
        if c["area"] / vis_area > max_gap_frac:
            n_reject += 1
            continue
        cands = list(c["candidates"])
        # hierarchy constraint: a township gap may only go to a township of the
        # county that contains it, mirroring the VLM stage's candidate expansion
        if level == "township" and parent_masks:
            ov = {cn: int((cm & c["mask"]).sum()) for cn, cm in parent_masks.items()
                  if (cm & c["mask"]).any()}
            if ov:
                dom = max(ov, key=ov.get)
                inside = [n for n in cands if parent_of and parent_of(n) == dom]
                if inside:
                    cands = inside
        # adjacency constraint: prefer neighbours the shapefile says are adjacent
        touching = [n for n in cands if adj.get(n)]
        pool = cands
        if len(cands) > 1:
            nbr_ok = [n for n in cands
                      if any(o in adj.get(n, []) for o in cands if o != n)]
            pool = nbr_ok or touching or cands
        if not pool:
            n_reject += 1
            continue
        winner = max(pool, key=lambda n: c["candidate_neighbor_px"].get(n, 0))
        out[winner] = np.logical_or(out[winner], c["mask"])
        n_fill += 1
    return out, n_fill, n_reject


# ------------------------------------------------------------- evaluation ---
def _pack(m):
    return np.packbits(m)


def _unpack(p, H, W):
    return np.unpackbits(p, count=H * W).reshape(H, W).astype(bool)


def build_cache(model, file_names, valid_dir, coco_ann, class_names, n_counties,
                county_set, township_set, t2c, base_thr):
    """Run the detector and the ground-truth loaders ONCE per image.

    Tuning sweeps only the rule hyperparameters, so detector inference and GT
    rasterisation are pure overhead if repeated per grid point. Masks are stored
    bit-packed (8x smaller) and unpacked on demand.
    """
    cache = []
    for i, fname in enumerate(file_names):
        ipath = os.path.join(valid_dir, fname)
        if not os.path.exists(ipath):
            continue
        rgb = np.array(Image.open(ipath).convert("RGB"))
        H, W = rgb.shape[:2]
        dets = collect_detections(model.predict(Image.fromarray(rgb), threshold=base_thr),
                                  class_names, n_counties)
        seed = np.zeros((H, W), dtype=bool)
        for d in dets:
            seed |= d["mask"]
        visible = estimate_visible_map_mask(rgb, seed_mask=seed)
        gt_c, _ = load_ground_truth_county_masks(coco_ann, fname, county_set, t2c, H, W)
        gt_c = {n: m for n, m in gt_c.items() if n not in NON_COUNTY_CLASS_NAMES}
        gt_t, _ = load_ground_truth_township_masks(coco_ann, fname, township_set, H, W)
        cache.append({
            "image": fname, "H": H, "W": W,
            "dets": [{k: (_pack(v) if k == "mask" else v) for k, v in d.items()}
                     for d in dets],
            "visible": _pack(visible),
            "gt_c": {n: _pack(m) for n, m in gt_c.items()},
            "gt_t": {n: _pack(m) for n, m in gt_t.items()},
        })
        if (i + 1) % 20 == 0:
            print(f"  cached {i+1}/{len(file_names)}", flush=True)
    return cache


def run(cache, t2c, priors, cfg, collect_rows=False):
    parent_of = lambda t: (t2c.get(t) or [None])[0] if t2c.get(t) else None
    acc = {lvl: {"iou": [], "rec": [], "prec": [], "fp": []} for lvl in ("county", "township")}
    viol, rows = [], []
    fills = rejects = 0

    for entry in cache:
        fname, H, W = entry["image"], entry["H"], entry["W"]
        dets = [{k: (_unpack(v, H, W) if k == "mask" else v) for k, v in d.items()}
                for d in entry["dets"]]
        dets = [d for d in dets if d["confidence"] >= cfg["base_thr"]]
        visible = _unpack(entry["visible"], H, W)

        kept = rule_filter(dets, visible, priors, cfg["conf_thr"],
                           cfg["bg_frac"], cfg["area_k"])

        per_county, _ = aggregate_per_county(dets, kept, t2c, H, W)
        cty = {n: i["mask"] for n, i in per_county.items() if n not in NON_COUNTY_CLASS_NAMES}
        cty, _ = denoise_county_dict(cty, "cty")
        twn = build_per_township_masks(dets, kept)
        twn, _ = denoise_components_only(twn, "twn")

        conf = {}
        for d in dets:
            if d["index"] in kept:
                conf[d["name"]] = max(conf.get(d["name"], 0.0), d["confidence"])

        for name, masks in (("county", cty), ("township", twn)):
            comps = find_overlap_components(masks, OVERLAP_MIN_PIXELS)
            if comps:
                r = resolve_overlaps_rule(masks, comps, conf, cfg["overlap_rule"])
                if name == "county":
                    cty = r
                else:
                    twn = r

        cty, f1, r1 = fill_gaps_rule(cty, visible, priors, "county",
                                     max_gap_frac=cfg["max_gap_frac"])
        twn, f2, r2 = fill_gaps_rule(twn, visible, priors, "township",
                                     parent_of=parent_of, parent_masks=cty,
                                     max_gap_frac=cfg["max_gap_frac"])
        fills += f1 + f2
        rejects += r1 + r2

        if cfg.get("containment_projection"):
            for tname, tm in twn.items():
                p = parent_of(tname)
                if p and p in cty:
                    cty[p] = np.logical_or(cty[p], tm)

        gt_c = {n: _unpack(m, H, W) for n, m in entry["gt_c"].items()}
        gt_t = {n: _unpack(m, H, W) for n, m in entry["gt_t"].items()}

        sc = score_level(cty, gt_c, H, W, 0.5)
        st = score_level(twn, gt_t, H, W, 0.5)
        v, nv = containment_violation(twn, cty, t2c)
        if nv:
            viol.append(v)
        for lvl, s in (("county", sc), ("township", st)):
            acc[lvl]["fp"].append(s["fp_count"])
            if s["n_gt"]:
                acc[lvl]["iou"].append(s["mean_iou"])
                acc[lvl]["rec"].append(s["recall@iou"])
            if s["n_pred"]:
                acc[lvl]["prec"].append(s["precision@iou"])
        if collect_rows:
            rows.append({"image": fname,
                         "cty_mean_iou": sc["mean_iou"] if sc["n_gt"] else "",
                         "cty_recall": sc["recall@iou"] if sc["n_gt"] else "",
                         "cty_precision": sc["precision@iou"] if sc["n_pred"] else "",
                         "cty_fp": sc["fp_count"],
                         "twn_mean_iou": st["mean_iou"] if st["n_gt"] else "",
                         "twn_recall": st["recall@iou"] if st["n_gt"] else "",
                         "twn_precision": st["precision@iou"] if st["n_pred"] else "",
                         "twn_fp": st["fp_count"],
                         "containment_violation": v if nv else ""})

    m = lambda x: float(np.mean(x)) if x else float("nan")
    res = {lvl: {"mean_iou": m(acc[lvl]["iou"]), "recall": m(acc[lvl]["rec"]),
                 "precision": m(acc[lvl]["prec"]), "fp_per_img": m(acc[lvl]["fp"])}
           for lvl in ("county", "township")}
    res["containment_violation"] = m(viol)
    res["gaps_filled"] = fills
    res["gaps_rejected"] = rejects
    res["n_images"] = len(acc["county"]["fp"])
    return res, rows


def main():
    ap = argparse.ArgumentParser(description="Rule-based (non-VLM) refinement baseline")
    ap.add_argument("--checkpoint", default=PLUS_CHECKPOINT)
    ap.add_argument("--images_from", default="eval_plus_matched100_fixedgt_per_image.csv")
    ap.add_argument("--tune", action="store_true",
                    help="grid-search on a DEV set disjoint from --images_from")
    ap.add_argument("--dev_size", type=int, default=60)
    ap.add_argument("--base_thr", type=float, default=0.2)
    ap.add_argument("--conf_thr", type=float, default=0.30)
    ap.add_argument("--bg_frac", type=float, default=0.60)
    ap.add_argument("--area_k", type=float, default=8.0)
    ap.add_argument("--max_gap_frac", type=float, default=0.05)
    ap.add_argument("--overlap_rule", default="confidence",
                    choices=["confidence", "centroid", "watershed"])
    ap.add_argument("--containment_projection", action="store_true")
    ap.add_argument("--out_json", default=os.path.join(V3_DIR, "rule_based_summary.json"))
    ap.add_argument("--out_csv", default=os.path.join(V3_DIR, "rule_based_per_image.csv"))
    ap.add_argument("--tune_json", default=os.path.join(V3_DIR, "rule_based_tuning.json"))
    args = ap.parse_args()

    priors = json.load(open(PRIORS))
    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")

    with open(coco_ann, encoding="utf-8") as f:
        all_names = [im["file_name"] for im in json.load(f)["images"]]
    with open(os.path.join(V3_DIR, args.images_from)) as f:
        eval_set = {r["image"] for r in csv.DictReader(f)}

    print(f"[setup] loading detector: {args.checkpoint}")
    model = load_model("joint", args.checkpoint, len(class_names))

    cfg = {"base_thr": args.base_thr, "conf_thr": args.conf_thr, "bg_frac": args.bg_frac,
           "area_k": args.area_k, "max_gap_frac": args.max_gap_frac,
           "overlap_rule": args.overlap_rule,
           "containment_projection": args.containment_projection}

    if args.tune:
        dev = [n for n in all_names if n not in eval_set][:args.dev_size]
        print(f"[tune] dev set: {len(dev)} images, disjoint from {args.images_from}")
        dev_cache = build_cache(model, dev, valid_dir, coco_ann, class_names,
                                n_counties, county_set, township_set, t2c, args.base_thr)
        grid = list(itertools.product([0.20, 0.30, 0.40], [0.50, 0.70],
                                      [4.0, 8.0, 0.0],
                                      ["confidence", "centroid", "watershed"]))
        best, trials = None, []
        for conf_thr, bg_frac, area_k, rule in grid:
            c = dict(cfg, conf_thr=conf_thr, bg_frac=bg_frac, area_k=area_k,
                     overlap_rule=rule)
            r, _ = run(dev_cache, t2c, priors, c)
            obj = r["county"]["mean_iou"] + r["township"]["mean_iou"]
            trials.append({"cfg": {k: c[k] for k in
                                   ("conf_thr", "bg_frac", "area_k", "overlap_rule")},
                           "county_iou": r["county"]["mean_iou"],
                           "township_iou": r["township"]["mean_iou"], "objective": obj})
            print(f"  conf={conf_thr} bg={bg_frac} areaK={area_k} {rule:11s} -> "
                  f"cty {r['county']['mean_iou']:.3f} twn {r['township']['mean_iou']:.3f}")
            if best is None or obj > best[0]:
                best = (obj, c)
        cfg = best[1]
        json.dump({"dev_size": len(dev), "trials": trials,
                   "selected": {k: cfg[k] for k in
                                ("conf_thr", "bg_frac", "area_k", "overlap_rule")}},
                  open(args.tune_json, "w"), indent=2)
        print(f"\n[tune] selected: conf={cfg['conf_thr']} bg={cfg['bg_frac']} "
              f"areaK={cfg['area_k']} rule={cfg['overlap_rule']}  -> {args.tune_json}")

    files = [n for n in all_names if n in eval_set]
    print(f"\n[eval] {len(files)} images")
    eval_cache = build_cache(model, files, valid_dir, coco_ann, class_names,
                             n_counties, county_set, township_set, t2c, args.base_thr)
    res, rows = run(eval_cache, t2c, priors, cfg, collect_rows=True)
    res["config"] = cfg
    res["checkpoint"] = args.checkpoint
    res["images_from"] = args.images_from
    json.dump(res, open(args.out_json, "w"), indent=2, ensure_ascii=False)
    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("\n" + "=" * 68)
    print(f"RULE-BASED BASELINE ({res['n_images']} images)")
    print("=" * 68)
    for lvl in ("county", "township"):
        d = res[lvl]
        print(f"  {lvl:9s} IoU {d['mean_iou']:.3f}  rec {d['recall']:.3f}  "
              f"prec {d['precision']:.3f}  FP {d['fp_per_img']:.2f}")
    print(f"  containment violation: {res['containment_violation']:.4f}")
    print(f"  gaps filled/rejected : {res['gaps_filled']}/{res['gaps_rejected']}")
    print(f"\n-> {args.out_json}\n-> {args.out_csv}")


if __name__ == "__main__":
    main()
