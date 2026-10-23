"""
Area-proportional retrieval pilot: does the pipeline's area score rank map
figures better than the alternatives?

This is the experiment the paper's motivation promises and its results section
never delivers. Query = a county. Ranked items = the figures in the pilot
collection. Relevance = the fraction of the figure's map area that the county
actually occupies (human-annotated, see retrieval_annotate.py).

Three ranking arms:
  keyword   the status quo: rank by whether the figure's paper text mentions the
            county. Binary, so it cannot order the figures that do mention it --
            which is exactly the limitation the paper argues against.
  vlm       ask a VLM directly, per figure, what fraction each county occupies.
  pipeline  our extraction: run the detector over the figure, take each county's
            predicted mask area as a fraction of the estimated visible map area.

Metrics, averaged over queries:
  nDCG@10   graded relevance, gains = annotated area fraction. Rewards putting
            the figures where the county is prominent at the top.
  Spearman  rank correlation over the full ranking of figures for that query.

Run:
  # 1. produce the pipeline's scores (detector only; no API cost)
  python retrieval_pilot.py predict --figures_dir <dir> --out pipeline_scores.csv
  # 2. produce the VLM's scores (costs one call per figure)
  python retrieval_pilot.py predict_vlm --figures_dir <dir> --out vlm_scores.csv
  # 3. score every arm against the annotations
  python retrieval_pilot.py score --annotations retrieval_pilot/annotations.csv \\
      --figures_csv retrieval_pilot/figures.csv \\
      --run pipeline=pipeline_scores.csv --run vlm=vlm_scores.csv
"""

import os
import sys
import csv
import json
import argparse
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PLUS_CHECKPOINT = ("/home/railohail/sub2sup_plus/"
                   "output_seg2xl_joint_full_taiwan_plus_finetune/checkpoint_best_ema.pth")


# ------------------------------------------------------------------ metrics --
def dcg(gains):
    return float(sum(g / np.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked_gains, all_gains, k=10):
    ideal = sorted(all_gains, reverse=True)[:k]
    if not any(ideal):
        return None
    return dcg(ranked_gains[:k]) / dcg(ideal)


def spearman(x, y):
    """Rank correlation with average ranks for ties."""
    def rank(v):
        order = np.argsort(np.asarray(v, dtype=float), kind="mergesort")
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        # average ranks within tie groups
        v = np.asarray(v, dtype=float)
        for val in np.unique(v):
            m = v == val
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    if len(x) < 3:
        return None
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------------- scoring --
def load_annotations(path):
    gt = defaultdict(dict)  # county -> figure -> area_frac
    figures = set()
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fig, cty, a = r["figure"].strip(), r["county"].strip(), r.get("area_frac", "")
            if not fig or not cty:
                continue
            figures.add(fig)
            try:
                v = float(a) if a not in ("", None) else 0.0
            except ValueError:
                v = 0.0
            gt[cty][fig] = v
    return gt, sorted(figures)


def load_scores(path):
    s = defaultdict(dict)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                s[r["county"].strip()][r["figure"].strip()] = float(r["score"])
            except (ValueError, KeyError):
                continue
    return s


def keyword_scores(figures_csv, counties, figures):
    """Binary: does the figure's paper text mention the county name?"""
    text = {}
    if figures_csv and os.path.exists(figures_csv):
        with open(figures_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                text[r["figure"].strip()] = " ".join(
                    (r.get(k) or "") for k in ("paper_title", "caption", "paper_text"))
    s = defaultdict(dict)
    for c in counties:
        # also match the name without the 縣/市 suffix, as papers often write it that way
        stem = c[:-1] if c[-1] in "縣市" else c
        for fig in figures:
            t = text.get(fig, "")
            s[c][fig] = 1.0 if (c in t or (stem and stem in t)) else 0.0
    return s, bool(text)


def evaluate(gt, runs, figures, k=10, min_relevant=2):
    out = {}
    for name, scores in runs.items():
        nd, sp, used = [], [], 0
        for cty, per_fig in gt.items():
            gains = [per_fig.get(f, 0.0) for f in figures]
            if sum(1 for g in gains if g > 0) < min_relevant:
                continue  # too few relevant figures for this query to be informative
            sc = [scores.get(cty, {}).get(f, 0.0) for f in figures]
            order = sorted(range(len(figures)), key=lambda i: -sc[i])
            v = ndcg_at_k([gains[i] for i in order], gains, k)
            if v is not None:
                nd.append(v)
            r = spearman(sc, gains)
            if r is not None:
                sp.append(r)
            used += 1
        out[name] = {
            "queries_scored": used,
            f"nDCG@{k}": float(np.mean(nd)) if nd else None,
            "spearman": float(np.mean(sp)) if sp else None,
        }
    return out


# ---------------------------------------------------------------- predictors --
def predict_pipeline(figures_dir, out_csv, checkpoint, threshold, projection):
    """County area fractions from the detector, over the estimated visible map."""
    import numpy as np
    from PIL import Image
    from Extraction_v3.extract_counties_with_gemini_filter import (
        build_class_names, build_township_to_county_map, collect_detections,
        aggregate_per_county, denoise_county_dict,
        NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF,
    )
    from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
        build_per_township_masks, denoise_components_only,
    )
    from Extraction_v3.extract_counties_townships_gap_fill_gemini import (
        estimate_visible_map_mask,
    )
    from extract_township_mask_and_fit_shapefile import load_model

    class_names, n_counties = build_class_names(DATASET_DIR)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    model = load_model("joint", checkpoint, len(class_names))
    figures = sorted(f for f in os.listdir(figures_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg")))

    rows = []
    for i, fn in enumerate(figures):
        rgb = np.array(Image.open(os.path.join(figures_dir, fn)).convert("RGB"))
        H, W = rgb.shape[:2]
        dets = collect_detections(model.predict(Image.fromarray(rgb), threshold=threshold),
                                  class_names, n_counties)
        kept = {d["index"] for d in dets}
        per_county, _ = aggregate_per_county(dets, kept, t2c, H, W)
        cty = {n: v["mask"] for n, v in per_county.items() if n not in NON_COUNTY_CLASS_NAMES}
        cty, _ = denoise_county_dict(cty, "cty")
        if projection:
            twn = build_per_township_masks(dets, kept)
            twn, _ = denoise_components_only(twn, "twn")
            for tn, tm in twn.items():
                p = (t2c.get(tn) or [None])[0]
                if p and p in cty:
                    cty[p] = np.logical_or(cty[p], tm)
        seed = np.zeros((H, W), dtype=bool)
        for d in dets:
            seed |= d["mask"]
        visible = estimate_visible_map_mask(rgb, seed_mask=seed)
        denom = max(1, int(visible.sum()))
        for name, m in cty.items():
            rows.append({"figure": fn, "county": name,
                         "score": float(m.sum()) / denom})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(figures)}", flush=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "county", "score"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} (figure, county) scores -> {out_csv}")


VLM_PROMPT = """You are shown a map figure taken from an academic paper about Taiwan.

List every Taiwanese county or city (縣/市) whose territory is visible in the map,
and estimate what fraction of the map's area each one covers.

Return ONLY JSON:
{"regions": [{"name": "<county name in Chinese>", "area_fraction": <0..1>}]}

Rules:
- Use official county/city names (e.g. 臺北市, 新北市, 南投縣).
- area_fraction is the share of the MAP AREA, not the whole image; exclude
  legends, inset panels, and blank margins.
- The fractions should sum to approximately 1.
- If no Taiwanese administrative area is shown, return {"regions": []}."""


def predict_vlm(figures_dir, out_csv, backend):
    from PIL import Image
    from Extraction_v3.vlm_provider import get_vlm
    if backend:
        os.environ["VLM_BACKEND"] = backend
    vlm = get_vlm()
    figures = sorted(f for f in os.listdir(figures_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg")))
    rows, n_err = [], 0
    for i, fn in enumerate(figures):
        rgb = np.array(Image.open(os.path.join(figures_dir, fn)).convert("RGB"))
        try:
            raw = vlm.generate(VLM_PROMPT, rgb)
            txt = raw[raw.find("{"): raw.rfind("}") + 1]
            for r in json.loads(txt).get("regions", []):
                rows.append({"figure": fn, "county": str(r.get("name", "")).strip(),
                             "score": float(r.get("area_fraction", 0.0))})
        except Exception as e:
            n_err += 1
            print(f"  [{i+1}/{len(figures)}] {fn}: {type(e).__name__}", flush=True)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(figures)}", flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "county", "score"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} scores from {vlm.model_id} ({n_err} errors) -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Area-proportional retrieval pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="pipeline (detector) area scores")
    p.add_argument("--figures_dir", required=True)
    p.add_argument("--out", default=os.path.join(V3_DIR, "retrieval_pilot", "pipeline_scores.csv"))
    p.add_argument("--checkpoint", default=PLUS_CHECKPOINT)
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--no_projection", action="store_true")

    v = sub.add_parser("predict_vlm", help="VLM-direct area scores")
    v.add_argument("--figures_dir", required=True)
    v.add_argument("--out", default=os.path.join(V3_DIR, "retrieval_pilot", "vlm_scores.csv"))
    v.add_argument("--backend", default=None)

    s = sub.add_parser("score", help="evaluate every arm against the annotations")
    s.add_argument("--annotations", required=True)
    s.add_argument("--figures_csv", default=None)
    s.add_argument("--run", action="append", default=[], metavar="NAME=CSV")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--out_json", default=os.path.join(V3_DIR, "retrieval_pilot", "results.json"))

    args = ap.parse_args()

    if args.cmd == "predict":
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        predict_pipeline(args.figures_dir, args.out, args.checkpoint,
                         args.threshold, not args.no_projection)
        return
    if args.cmd == "predict_vlm":
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        predict_vlm(args.figures_dir, args.out, args.backend)
        return

    gt, figures = load_annotations(args.annotations)
    if not gt:
        raise SystemExit("no annotations parsed -- has area_frac been filled in?")
    runs = {}
    kw, has_text = keyword_scores(args.figures_csv, list(gt), figures)
    runs["keyword"] = kw
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name] = load_scores(path)

    res = evaluate(gt, runs, figures, args.k)
    n_rel = sum(1 for c in gt for f in gt[c] if gt[c][f] > 0)
    print("=" * 66)
    print(f"RETRIEVAL PILOT  ({len(figures)} figures, {len(gt)} candidate queries, "
          f"{n_rel} relevant pairs)")
    if not has_text:
        print("NOTE: figures.csv has no paper text, so the keyword arm is all-zero")
        print("      and its numbers are a floor, not a fair baseline.")
    print("=" * 66)
    print(f"{'arm':<12}{'queries':>9}{'nDCG@' + str(args.k):>11}{'Spearman':>11}")
    for name, d in res.items():
        nd = f"{d['nDCG@' + str(args.k)]:.3f}" if d[f"nDCG@{args.k}"] is not None else "n/a"
        sp = f"{d['spearman']:+.3f}" if d["spearman"] is not None else "n/a"
        print(f"{name:<12}{d['queries_scored']:>9}{nd:>11}{sp:>11}")
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    json.dump({"n_figures": len(figures), "results": res},
              open(args.out_json, "w"), indent=2, ensure_ascii=False)
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
