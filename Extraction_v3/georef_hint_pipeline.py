"""
Stages 2 and 4 of detector -> alignment -> VLM (needs rasterio -> `gis` env).

candidates  aligns up to four county sets taken from the detector: rule-filtered,
            all detected, largest county, township-vote parents. Each set is tried
            against the program's map body and the detector's union mask, keeping
            the lower chamfer cost. Renders the overlays the VLM will judge.
score       applies the VLM's choice, re-aligning once if it revised the counties.

--v3 is --v2 with Gemini 4 Argon's blind list added, up to six alignment options
(A-F) and the detector as option G, so all three VLMs choose from the same set.
Output goes to hint3/.

--v2 adds the blind county lists of Opus 5.5 and Astra as candidates, shuffles the
options per figure so position carries no meaning, and offers the raw detector
masks as the last option instead of the rule-filtered ones. Output goes to hint2/.

The township-vote threshold (15%) and the fallback to detector masks were fixed
before any score was seen. Nothing here is tuned on these figures, but the idea
came from looking at them, so a win is a hypothesis for a held-out set.

Run: python georef_hint_pipeline.py candidates
     python georef_hint_pipeline.py score --tag _opus55
     (add --v2 to either)
"""

import os
import csv
import json
import zlib
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import Affine
import geopandas as gpd

import georef_shape_match as G
from real_figures_gt import COUNTY_SHP, map_body, rasterise

V3_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = G.ROOT
OUT = os.path.join(ROOT, "georef", "hint")
OUT2 = os.path.join(ROOT, "georef", "hint2")
OUT3 = os.path.join(ROOT, "georef", "hint3")
LONG = 768


def inputs(e):
    stem = e["image"][:-4]
    rgb = np.array(Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB"))
    H, W, gt, ign = G.load_gt(os.path.join(ROOT, "gt", stem + ".npz"))
    body, ink = map_body(rgb)
    closed = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    z = np.load(os.path.join(OUT, stem + ".npz"), allow_pickle=True)
    un = lambda p: np.unpackbits(np.asarray(p, dtype=np.uint8), count=H * W).reshape(H, W).astype(bool)
    union = un(z["union"])
    rule = {n: un(m) for n, m in zip(z["rule_names"], z["rule_masks"])}
    det = {n: un(m) for n, m in zip(z["det_names"], z["det_masks"])}
    return dict(stem=stem, rgb=rgb, H=H, W=W, gt=gt, ign=ign, ink=ink, closed=closed, union=union, rule=rule, det=det,
                hint=json.load(open(os.path.join(OUT, stem + ".json"), encoding="utf-8")))


def cost_of(parts, sol, ink):
    """Mean distance from the aligned outline to the printed ink, in pixels."""
    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    H, W = ink.shape
    p = np.vstack(parts)
    x, y = ~G.to_affine(sol) * (p[:, 0], p[:, 1])
    ok = (x >= 0) & (y >= 0) & (x < W - 1) & (y < H - 1)
    return float("inf") if ok.mean() < .5 else float(dist[y[ok].astype(int), x[ok].astype(int)].mean() + 30 * (1 - ok.mean()))


def align(gdf, names, d):
    """Best alignment of `names` over the two body sources -> (sol, cost)."""
    parts = G.outline_parts(gdf, names)
    best = (None, float("inf"))
    for mask in (G.largest_component(d["closed"]), G.largest_component(d["union"])):
        if not mask.any():
            continue
        sol = G.match(parts, mask, d["ink"])
        if sol is not None:
            c = cost_of(parts, sol, d["ink"])
            if c < best[1]:
                best = (sol, c)
    return best


def affine(sol):
    return G.to_affine(sol)


def predict(gdf, names, sol, d):
    m = rasterise(gdf[gdf.COUNTYNAME.isin(names)], "COUNTYNAME", affine(sol), d["H"], d["W"])
    return {n: v & d["closed"] for n, v in m.items()}


def label(pil, text, xy, color):
    font = ImageFont.truetype("/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf", 16)
    ImageDraw.Draw(pil).text(xy, text, fill=color, font=font, stroke_width=2, stroke_fill="white")


def overlay(d, masks, fill):
    k = LONG / max(d["H"], d["W"])
    size = (int(d["W"] * k), int(d["H"] * k))
    base = cv2.resize(d["rgb"], size, interpolation=cv2.INTER_CUBIC)
    vis = (base * .6 + 255 * .4).astype(np.uint8)
    spots = []
    for i, (n, m) in enumerate(masks.items()):
        up = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        if not up.any():
            continue
        if fill:
            vis[up > 0] = (vis[up > 0] * .6 + np.array((0, 90, 210)) * .4).astype(np.uint8)
        cs, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, (214, 0, 110), 2)
        ys, xs = np.nonzero(up)
        spots.append((n, int(xs.mean()) - 24, int(ys.mean()) + i * 22 - 10))
    pil = Image.fromarray(vis)
    for n, x, y in spots:
        label(pil, n, (max(x, 2), max(y, 2)), (150, 0, 80))
    return pil


def candidates(args, manifest, gdf):
    os.makedirs(os.path.join(OUT, "overlay"), exist_ok=True)
    valid = set(gdf.COUNTYNAME)
    for i, e in enumerate(manifest):
        d = inputs(e)
        h = d["hint"]
        cty = {n: v for n, v in h["counties"].items() if n in valid}
        total = sum(h["vote"].values()) or 1.0
        sets = [[n for n in h["rule"] if n in valid], list(cty)]
        sets.append(sorted(cty, key=lambda n: -cty[n]["area"])[:1])
        sets.append([n for n, v in h["vote"].items() if v / total >= .15 and n in valid])
        seen, cand = set(), {}
        for names in sets:
            key = tuple(sorted(names))
            if not names or key in seen or len(cand) >= 4:
                continue
            seen.add(key)
            sol, cost = align(gdf, names, d)
            if sol is None:
                continue
            L = "ABCD"[len(cand)]
            pred = predict(gdf, names, sol, d)
            overlay(d, pred, False).save(os.path.join(OUT, "overlay", f"{d['stem']}_{L}.png"))
            r = G.score(pred, d["gt"], d["ign"], d["H"], d["W"])
            cand[L] = {"counties": names, "sol": list(sol), "cost": round(cost, 2), "iou": r.get("cty_iou")}
        if d["rule"]:
            overlay(d, d["rule"], True).save(os.path.join(OUT, "overlay", f"{d['stem']}_E.png"))
        json.dump(cand, open(os.path.join(OUT, d["stem"] + ".cand.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[{i+1:2d}/{len(manifest)}] {d['stem']} " + " ".join(
            f"{L}:{'/'.join(c['counties'])[:18]}={c['iou'] if c['iou'] is None else round(c['iou'], 2)}" for L, c in cand.items()), flush=True)
    print("CANDIDATES DONE")


def blind_names(stem, tag, valid):
    r = json.load(open(os.path.join(ROOT, "georef", "names" + tag, stem + ".json"), encoding="utf-8"))
    return [n for n in r.get("counties", []) if n in valid]


def candidates_v2(args, manifest, gdf):
    work = OUT3 if args.v3 else OUT2
    cap, letters, det = (6, "ABCDEF", "G") if args.v3 else (5, "ABCDE", "F")
    os.makedirs(os.path.join(work, "overlay"), exist_ok=True)
    valid = set(gdf.COUNTYNAME)
    for i, e in enumerate(manifest):
        d = inputs(e)
        h = d["hint"]
        cty = {n: v for n, v in h["counties"].items() if n in valid}
        total = sum(h["vote"].values()) or 1.0
        sets = [("opus", blind_names(d["stem"], "", valid)), ("astra", blind_names(d["stem"], "_astra", valid))]
        if args.v3:
            sets.append(("argon", blind_names(d["stem"], "_argon", valid)))
        sets += [                ("rule", [n for n in h["rule"] if n in valid]), ("detector", list(cty)),
                ("largest", sorted(cty, key=lambda n: -cty[n]["area"])[:1]),
                ("vote", [n for n, v in h["vote"].items() if v / total >= .15 and n in valid])]
        seen, found = set(), []
        for src, names in sets:
            key = tuple(sorted(names))
            if not names or key in seen or len(found) >= cap:
                continue
            seen.add(key)
            sol, cost = align(gdf, names, d)
            if sol is not None:
                found.append((src, names, sol, cost))
        order = np.random.default_rng(zlib.crc32(d["stem"].encode())).permutation(len(found))
        cand = {}
        for L, k in zip(letters, order):
            src, names, sol, cost = found[k]
            pred = predict(gdf, names, sol, d)
            overlay(d, pred, False).save(os.path.join(work, "overlay", f"{d['stem']}_{L}.png"))
            r = G.score(pred, d["gt"], d["ign"], d["H"], d["W"])
            cand[L] = {"src": src, "counties": names, "sol": list(sol), "cost": round(cost, 2), "iou": r.get("cty_iou")}
        if d["det"]:
            overlay(d, d["det"], True).save(os.path.join(work, "overlay", f"{d['stem']}_{det}.png"))
        json.dump(cand, open(os.path.join(work, d["stem"] + ".cand.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[{i+1:2d}/{len(manifest)}] {d['stem']} " + " ".join(
            f"{L}:{c['src']}={c['iou'] if c['iou'] is None else round(c['iou'], 2)}" for L, c in cand.items()), flush=True)
    print("CANDIDATES DONE")


def score(args, manifest, gdf):
    work = OUT3 if args.v3 else OUT2 if args.v2 else OUT
    valid = set(gdf.COUNTYNAME)
    prior = {r["image"]: r for r in csv.DictReader(open(os.path.join(ROOT, "georef", "shape_match_per_image.csv"), encoding="utf-8"))}
    astra = {r["image"]: r for r in csv.DictReader(open(os.path.join(ROOT, "georef", "shape_match_per_image_astra.csv"), encoding="utf-8"))}
    rows = []
    for e in manifest:
        d = inputs(e)
        fallback, fb = (d["det"], "G") if args.v3 else (d["det"], "F") if args.v2 else (d["rule"], "E")
        cand = json.load(open(os.path.join(work, d["stem"] + ".cand.json"), encoding="utf-8"))
        ch = json.load(open(os.path.join(work, f"choice{args.tag}", d["stem"] + ".json"), encoding="utf-8"))
        c = str(ch.get("choice", "")).strip()
        src = c
        if c in cand:
            pred = predict(gdf, cand[c]["counties"], cand[c]["sol"], d)
        elif c.lower() == "revise" and [n for n in ch.get("counties", []) if n in valid]:
            names = [n for n in ch["counties"] if n in valid]
            sol, _ = align(gdf, names, d)
            pred = predict(gdf, names, sol, d) if sol else fallback
            src = "revise"
        else:
            pred, src = fallback, fb
        r = G.score(pred, d["gt"], d["ign"], d["H"], d["W"])
        E = G.score(fallback, d["gt"], d["ign"], d["H"], d["W"])
        # option scores recomputed against the current ground truth, not read from the cache
        opt = [G.score(predict(gdf, v["counties"], v["sol"], d), d["gt"], d["ign"], d["H"], d["W"]).get("cty_iou")
               for v in cand.values()]
        ious = [v for v in opt if v is not None] + ([E["cty_iou"]] if "cty_iou" in E else [])
        srcname = cand[c].get("src", c) if c in cand else src
        row = {"image": e["image"], "source": e["source"], "n_gt": len(d["gt"]), "choice": src, "picked": srcname,
               "rule_iou": E.get("cty_iou", ""), "best_option_iou": max(ious) if ious else "",
               "prior_opus": prior[e["image"]]["vlm_cty_iou"], "prior_astra": astra[e["image"]]["vlm_cty_iou"],
               "det_iou": prior[e["image"]]["det_cty_iou"], **{f"hint_{k}": v for k, v in r.items()},
               **{f"rule_{k}": v for k, v in E.items() if k != "cty_iou"}}
        rows.append(row)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(work, f"hint_per_image{args.tag}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(0)
    num = lambda v: float(v) if v not in ("", None) else float("nan")
    sub = [r for r in rows if r["n_gt"] > 0]
    print(f"\n{args.tag} picked:", {k: sum(r['picked'] == k for r in rows) for k in sorted({r['picked'] for r in rows})})
    for label_, test in (("all", lambda n: n > 0), ("1", lambda n: n == 1), ("2-3", lambda n: 2 <= n <= 3), ("4+", lambda n: n >= 4)):
        s = [r for r in sub if test(r["n_gt"])]
        g = [r["source"] for r in s]
        print(f"== {label_} n={len(s)}")
        for k in ("det_iou", "rule_iou", "prior_opus", "prior_astra", "hint_cty_iou", "best_option_iou"):
            m, lo, hi, n = G.cluster_ci([num(r[k]) for r in s], g, rng)
            print(f"  {k:16s} {m:.3f} [{lo:.3f},{hi:.3f}] n={n}")
        for base in ("det_iou", "rule_iou", "prior_opus", "prior_astra"):
            m, lo, hi, _ = G.cluster_ci([num(r["hint_cty_iou"]) - num(r[base]) for r in s], g, rng)
            print(f"  hint - {base:12s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
    g = [r["source"] for r in sub]
    for k in ("presence_f1", "share_mae", "top1", "exact_set"):
        print(f"  {k:12s} hint {G.cluster_ci([num(r['hint_'+k]) for r in sub], g, rng)[:3]}  rule {G.cluster_ci([num(r['rule_'+k]) for r in sub], g, rng)[:3]}")
    print("  fp/image n=80: hint", np.mean([r["hint_cty_fp"] for r in rows]), "rule", np.mean([r["rule_cty_fp"] for r in rows]))
    print("  hint<0.2:", sum(num(r["hint_cty_iou"]) < .2 for r in sub))
    print("SCORE DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("stage", choices=["candidates", "score"])
    ap.add_argument("--tag", default="_opus55")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--v3", action="store_true")
    args = ap.parse_args()
    args.v2 = args.v2 or args.v3
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    if args.limit:
        manifest = manifest[:args.limit]
    gdf = gpd.read_file(COUNTY_SHP)
    build = candidates_v2 if args.v2 else candidates
    (build if args.stage == "candidates" else score)(args, manifest, gdf)


if __name__ == "__main__":
    main()
