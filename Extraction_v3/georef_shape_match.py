"""
Shape-based georeferencing: align shapefile outlines to a figure's drawn outline,
then read the county masks off the shapefile. No printed coordinates are needed.

Given a set of county names, the union of their outlines is searched over scale
and translation against the figure (IoU with the map body, then chamfer distance
to the printed ink). Three sets are compared:
  hand     the hand transform and true counties: scorer sanity check, must be ~1
  oracle   true counties, estimated transform: best case for shape matching
  vlm      counties named by Opus 5.5 (georef_name_counties.py), estimated transform

This flatters the method. The figures are the hand-warped versions, already
north-up with the right aspect ratio, so rotation and aspect are not searched; a
raw figure would need both. Treat the numbers as an upper bound. Scored as in
eval_real_figures.py (mean IoU over GT with misses = 0, ignored units removed).

GEOREF_ROOT points every georef_* script at another copy of the figures (for
example the perturbed set of georef_perturb.py). GEOREF_SEARCH=rt also searches
rotation and x/y aspect, for figures that are not already north-up at the right
aspect; the default searches scale and translation only, as reported above.

Run (needs rasterio/geopandas):
  /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py
"""

import os
import csv
import json
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image
from rasterio.transform import Affine
from scipy.signal import fftconvolve
import geopandas as gpd
from shapely.geometry import MultiPolygon

from real_figures_gt import COUNTY_SHP, map_body, rasterise

V3_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(V3_DIR, "real_figures")
ROOT = os.environ.get("GEOREF_ROOT", DEFAULT_ROOT)
OUT = os.path.join(ROOT, "georef")
SEARCH = os.environ.get("GEOREF_SEARCH", "st")
ANGLES = np.arange(-12, 12.1, 3.0)
ASPECTS = np.array([0.88, 0.94, 1.0, 1.06, 1.12])


def outline_parts(gdf, names):
    """Polygon exteriors of the named counties, without far-off specks (Pratas)."""
    geom = gdf[gdf.COUNTYNAME.isin(names)].geometry.union_all()
    parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    big = max(p.area for p in parts)
    return [np.array(p.exterior.coords) for p in parts if p.area >= 0.02 * big]


def render(parts, s, pad=2):
    """Filled silhouette at s px/degree -> (mask, lon0, lat1)."""
    all_pts = np.vstack(parts)
    lon0, lat1 = all_pts[:, 0].min(), all_pts[:, 1].max()
    w = int((all_pts[:, 0].max() - lon0) * s) + 2 * pad + 1
    h = int((lat1 - all_pts[:, 1].min()) * s) + 2 * pad + 1
    m = np.zeros((h, w), dtype=np.uint8)
    for p in parts:
        q = np.stack([(p[:, 0] - lon0) * s + pad, (lat1 - p[:, 1]) * s + pad], 1)
        cv2.fillPoly(m, [q.astype(np.int32)], 1)
    return m, lon0 - pad / s, lat1 + pad / s


def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    return lab == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())


def to_affine(sol):
    """Pixel -> lon/lat Affine from either solution form."""
    if len(sol) == 3:
        return Affine(1 / sol[0], 0, sol[1], 0, -1 / sol[0], sol[2])
    return Affine(*sol)


def match(parts, body, ink):
    return match_rt(parts, body, ink) if SEARCH == "rt" else match_st(parts, body, ink)


def linear(s, deg, aspect):
    """lon/lat -> pixel linear part: scale, x-stretch, rotation, y pointing down."""
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return s * R @ np.diag([aspect, 1.0]) @ np.diag([1.0, -1.0])


def render_linear(parts, A, pad=2):
    """Filled silhouette under linear map A -> (mask, offset); pixel = A @ lonlat - offset."""
    pts = [p @ A.T for p in parts]
    allp = np.vstack(pts)
    off = allp.min(0) - pad
    w, h = (allp.max(0) - off + pad + 1).astype(int)
    m = np.zeros((h, w), dtype=np.uint8)
    for q in pts:
        cv2.fillPoly(m, [(q - off).astype(np.int32)], 1)
    return m, off


def match_rt(parts, body, ink):
    """Like match_st, also searching rotation and aspect -> 6-term Affine (pixel -> lon/lat)."""
    H, W = body.shape
    f = 256 / max(H, W)
    small = cv2.resize(body.astype(np.uint8), (int(W * f) or 1, int(H * f) or 1),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    ys, xs = np.nonzero(small > 0.5)
    if len(xs) < 20:
        return None
    pts = np.vstack(parts)
    fit = max((xs.max() - xs.min()) / np.ptp(pts[:, 0]), (ys.max() - ys.min()) / np.ptp(pts[:, 1]))
    A_sum = small.sum()
    coarse = []
    for deg in ANGLES:
        for asp in ASPECTS:
            for s in fit * np.exp(np.linspace(np.log(0.45), np.log(1.6), 24)):
                L = linear(s, deg, asp)
                t, off = render_linear(parts, L)
                B = float(t.sum())
                ov = fftconvolve(small, t[::-1, ::-1].astype(np.float32), mode="full")
                iou = ov / np.maximum(A_sum + B - ov, 1)
                y, x = np.unravel_index(iou.argmax(), iou.shape)
                shift = np.array([x - t.shape[1] + 1, y - t.shape[0] + 1]) - off
                coarse.append((float(iou[y, x]), s / f, deg, asp, shift / f))
    coarse.sort(key=lambda c: -c[0])

    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    sub_pts = pts[::max(1, len(pts) // 1500)]
    best = (np.inf, None)
    r = int(5 / f) + 1
    steps = range(-r, r + 1, max(1, r // 6))
    centre = pts.mean(0)
    for _, s0, d0, a0, t0 in coarse[:8]:
        A0 = linear(s0, d0, a0)
        for s in s0 * np.array([0.97, 1.0, 1.03]):
            for deg in d0 + np.array([-1.5, 0, 1.5]):
                for asp in a0 * np.array([0.98, 1.0, 1.02]):
                    A = linear(s, deg, asp)
                    t1 = t0 + (A0 - A) @ centre      # keep the outline's centre in place
                    base = sub_pts @ A.T + t1
                    for dx in steps:
                        for dy in steps:
                            x, y = base[:, 0] + dx, base[:, 1] + dy
                            ok = (x >= 0) & (y >= 0) & (x < W - 1) & (y < H - 1)
                            if ok.mean() < 0.5:
                                continue
                            cost = dist[y[ok].astype(int), x[ok].astype(int)].mean() + 30 * (1 - ok.mean())
                            if cost < best[0]:
                                best = (cost, (A, t1 + np.array([dx, dy])))
    if best[1] is None:
        return None
    A, t = best[1]
    Ai = np.linalg.inv(A)
    c = -Ai @ t
    return (float(Ai[0, 0]), float(Ai[0, 1]), float(c[0]), float(Ai[1, 0]), float(Ai[1, 1]), float(c[1]))


def match_st(parts, body, ink):
    """-> (s, lon_at_x0, lat_at_y0) in full-resolution pixels, or None."""
    H, W = body.shape
    f = 256 / max(H, W)
    small = cv2.resize(body.astype(np.uint8), (int(W * f) or 1, int(H * f) or 1),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    ys, xs = np.nonzero(small > 0.5)
    if len(xs) < 20:
        return None
    pts = np.vstack(parts)
    fit = max((xs.max() - xs.min()) / np.ptp(pts[:, 0]), (ys.max() - ys.min()) / np.ptp(pts[:, 1]))
    A = small.sum()
    coarse = []
    for s in fit * np.exp(np.linspace(np.log(0.45), np.log(1.6), 44)):
        t, lon0, lat1 = render(parts, s)
        B = float(t.sum())
        ov = fftconvolve(small, t[::-1, ::-1].astype(np.float32), mode="full")
        iou = ov / np.maximum(A + B - ov, 1)
        y, x = np.unravel_index(iou.argmax(), iou.shape)
        coarse.append((float(iou[y, x]), s, x - t.shape[1] + 1, y - t.shape[0] + 1, lon0, lat1))
    coarse.sort(key=lambda c: -c[0])

    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    best = (np.inf, None)
    for _, s_small, ox, oy, lon0, lat1 in coarse[:6]:
        s0 = s_small / f
        for s in s0 * np.linspace(0.95, 1.05, 11):
            pix = [np.stack([(p[:, 0] - lon0) * s, (lat1 - p[:, 1]) * s], 1) for p in parts]
            pix = np.vstack(pix)[::max(1, sum(map(len, parts)) // 1500)]
            r = int(5 / f) + 1
            for dx in range(-r, r + 1, max(1, r // 6)):
                for dy in range(-r, r + 1, max(1, r // 6)):
                    x = pix[:, 0] + ox / f + dx
                    y = pix[:, 1] + oy / f + dy
                    ok = (x >= 0) & (y >= 0) & (x < W - 1) & (y < H - 1)
                    if ok.mean() < 0.5:
                        continue
                    cost = dist[y[ok].astype(int), x[ok].astype(int)].mean() + 30 * (1 - ok.mean())
                    if cost < best[0]:
                        best = (cost, (s, lon0 - (ox / f + dx) / s, lat1 + (oy / f + dy) / s))
    return best[1]


def disp_px(tf_est, tf_hand, body):
    """Median pixel shift of the figure's body under the estimated transform."""
    ys, xs = np.nonzero(body)
    idx = np.linspace(0, len(xs) - 1, min(4000, len(xs))).astype(int)
    px, py = xs[idx] + .5, ys[idx] + .5
    lon, lat = tf_hand * (px, py)
    x, y = ~tf_est * (lon, lat)
    return float(np.median(np.hypot(x - px, y - py)))


def load_gt(path):
    z = np.load(path, allow_pickle=True)
    H, W = int(z["H"]), int(z["W"])
    un = lambda p: np.unpackbits(np.asarray(p, dtype=np.uint8), count=H * W).reshape(H, W).astype(bool)
    return H, W, {n: un(m) for n, m in zip(z["county_names"], z["county_masks"])}, set(z["ignore_county"].tolist())


def score(pred, gt, ign, H, W):
    pred = {n: m for n, m in pred.items() if n not in ign and m.any()}
    r = {"cty_fp": len(set(pred) - set(gt))}
    if not gt:
        return r
    iou = [float((pred[n] & gt[n]).sum()) / max((pred[n] | gt[n]).sum(), 1) if n in pred else 0.0 for n in gt]
    P, G = set(pred), set(gt)
    share = lambda d, n: float(d[n].sum()) / (H * W) if n in d else 0.0
    top = lambda d: max(d, key=lambda n: d[n].sum()) if d else None
    r.update(cty_iou=float(np.mean(iou)), cty_recall=float(np.mean([v >= .5 for v in iou])),
             presence_f1=2 * len(P & G) / (len(P) + len(G)),
             share_mae=float(np.mean([abs(share(pred, n) - share(gt, n)) for n in G])),
             top1=float(top(pred) == top(gt)), exact_set=float(P == G))
    return r


def cluster_ci(v, g, rng, B=10000):
    v, g = np.array(v, float), np.array(g)
    ok = ~np.isnan(v)
    v, g = v[ok], g[ok]
    labels = sorted(set(g))
    sums = np.array([v[g == l].sum() for l in labels])
    sizes = np.array([(g == l).sum() for l in labels])
    idx = rng.integers(0, len(labels), size=(B, len(labels)))
    b = sums[idx].sum(1) / sizes[idx].sum(1)
    return float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5])), int(len(v))


def one_image(job):
    i, e = job
    args, tfs, gdf, det, N = CTX
    stem = e["image"][:-4]
    rgb = np.array(Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB"))
    H, W, gt, ign = load_gt(os.path.join(ROOT, "gt", stem + ".npz"))
    hand = Affine(*tfs[stem])
    body, ink = map_body(rgb)
    body_closed = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE,
                                   np.ones((9, 9), np.uint8)).astype(bool)
    main_body = largest_component(body_closed)
    diag = float(np.hypot(H, W))
    names_path = os.path.join(OUT, "names" + args.tag, stem + ".json")
    vlm_names = json.load(open(names_path, encoding="utf-8")).get("counties", []) if os.path.exists(names_path) else []
    vlm_names = [n for n in vlm_names if n in set(gdf.COUNTYNAME)]
    row = {"image": e["image"], "source": e["source"], "n_gt": len(gt),
           "det_cty_iou": det.get(e["image"], {}).get("det_cty_iou", ""), "vlm_names": "/".join(vlm_names)}
    for mode, names in (("hand", list(gt)), ("oracle", list(gt)), ("vlm", vlm_names)):
        est = hand
        if mode != "hand":
            sol = match(outline_parts(gdf, names), main_body, ink) if names else None
            est = to_affine(sol) if sol else None
        if est is None:
            row[f"{mode}_failed"] = 1
            row.update({f"{mode}_{k}": (0.0 if k != "cty_fp" else 0) for k in
                        ("cty_iou", "cty_recall", "presence_f1", "top1", "exact_set", "cty_fp")} if gt else {})
            row[f"{mode}_share_mae"] = float(np.mean(list(e["counties"].values()))) if gt else ""
            row[f"{mode}_disp_frac"] = ""
            continue
        m = rasterise(gdf[gdf.COUNTYNAME.isin(names)], "COUNTYNAME", est, H, W)
        pred = {n: v & body_closed for n, v in m.items()}
        for k, v in score(pred, gt, ign, H, W).items():
            row[f"{mode}_{k}"] = v
        row[f"{mode}_disp_frac"] = disp_px(est, hand, main_body) / diag
    print(f"[{i+1:2d}/{N}] {stem:28s} n={len(gt)} hand={row.get('hand_cty_iou', float('nan')):.3f} "
          f"oracle={row.get('oracle_cty_iou', float('nan')):.3f} vlm={row.get('vlm_cty_iou', float('nan')):.3f} "
          f"det={row['det_cty_iou'][:5]} disp={row.get('oracle_disp_frac', '')}", flush=True)

    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="", help="naming run to use, e.g. _astra")
    ap.add_argument("--suffix", default="", help="extra suffix for the output files")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    if args.limit:
        manifest = manifest[:args.limit]
    tfs = json.load(open(os.path.join(OUT, "transforms.json")))
    gdf = gpd.read_file(COUNTY_SHP)
    det = ({r["image"]: r for r in csv.DictReader(open(os.path.join(V3_DIR, "real_figures_per_image.csv")))}
           if ROOT == DEFAULT_ROOT else {})

    global CTX
    CTX = (args, tfs, gdf, det, len(manifest))
    jobs = list(enumerate(manifest))
    if args.workers > 1:
        with Pool(args.workers) as pool:
            rows = pool.map(one_image, jobs, chunksize=1)
    else:
        rows = [one_image(j) for j in jobs]

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(OUT, f"shape_match_per_image{args.tag}{args.suffix}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(0)
    num = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else float("nan")
    bins = {"all": lambda n: n > 0, "1": lambda n: n == 1, "2-3": lambda n: 2 <= n <= 3, "4+": lambda n: n >= 4}
    summary = {}
    for label, test in bins.items():
        sub = [r for r in rows if test(r["n_gt"])]
        g = [r["source"] for r in sub]
        summary[label] = {"n": len(sub)}
        print(f"\n== {label} (n={len(sub)}, {len(set(g))} sources)")
        for k in ("det_cty_iou", "hand_cty_iou", "oracle_cty_iou", "vlm_cty_iou"):
            mean, lo, hi, n = cluster_ci([num(r, k) for r in sub], g, rng)
            summary[label][k] = [mean, lo, hi, n]
            print(f"  {k:16s} {mean:.3f} [{lo:.3f},{hi:.3f}] n={n}")
        d = [num(r, "vlm_cty_iou") - num(r, "det_cty_iou") for r in sub]
        mean, lo, hi, n = cluster_ci(d, g, rng)
        summary[label]["vlm_minus_det"] = [mean, lo, hi, n]
        print(f"  vlm - det        {mean:+.3f} [{lo:+.3f},{hi:+.3f}]")
        for mode in ("oracle", "vlm"):
            v = np.array([num(r, f"{mode}_disp_frac") for r in sub], float)
            v = v[~np.isnan(v)]
            summary[label][f"{mode}_disp"] = {"median": float(np.median(v)), "le_2pct": float((v <= .02).mean()), "n": len(v)}
            print(f"  {mode} shift: median {np.median(v)*100:.1f}% of diagonal; within 2%: {(v <= .02).mean():.2f}")
    json.dump(summary, open(os.path.join(OUT, f"shape_match_summary{args.tag}{args.suffix}.json"), "w"), indent=2)
    print("MATCH DONE")


if __name__ == "__main__":
    main()
