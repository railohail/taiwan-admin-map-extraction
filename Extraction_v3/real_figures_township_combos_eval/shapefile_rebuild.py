"""Rebuild clean county / township masks from the detector's township pieces,
using the official township shapefile. No training involved.

Idea
  1. Every confidently detected township tells us roughly where that township
     is in the picture. Matching detected centroids to the shapefile centroids
     gives one affine map (shapefile lon/lat -> image pixels), fitted robustly
     so a few wrong detections do not matter.
  2. Each detected township is replaced by its true shapefile outline drawn
     through that map. Detections that disagree with the map are discarded.
  3. Gaps: a township that was not detected is added only if its outline falls
     on drawn map area and touches a township already accepted (so undrawn
     parts of a county stay empty).
  4. A county is the union of its accepted townships, never the full county.

    python real_figures_township_combos_eval/shapefile_rebuild.py <checkpoint.pth> <out_dir> [image stems...]
"""
import csv
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import shapefile  # pyshp
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
sys.path.insert(0, V3)
import eval_real_figures as erf
from Extraction_v3.eval_pipeline_full_valid import score_level

TOWN_SHP = '/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.shp'
HIERARCHY = '/home/railohail/GIS_GEN/yolo_township_combos/hierarchy.json'
FONT = '/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf'

TOWN_CONF = 0.30          # township detections used as pieces
MIN_PIECES = 4            # need at least this many agreeing townships to trust the map
ACCEPT_IOU = 0.20         # a detection is kept if its true outline overlaps it this much
FILL_BODY_COVER = 0.90    # an undetected township needs this share of its outline on drawn map
FILL_MIN_INSIDE = 0.90    # ...and this share inside the image
FILL_SURROUNDED = 0.50    # ...and this share of its border lying against accepted townships
# Quality gate: the rebuild replaces the detector output only when the pieces
# agree on one map position. Otherwise the detector output is kept untouched.
GATE_MIN_AGREE = 0.70     # share of detected pieces that fit the map
GATE_MIN_PIECE_IOU = 0.45 # mean overlap between redrawn outlines and their detections


# --------------------------------------------------------------------------- shapefile

def _ring_centroid(ring):
    x, y = ring[:, 0], ring[:, 1]
    a = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = a.sum() / 2.0
    if abs(area) < 1e-12:
        return ring.mean(axis=0), 0.0
    cx = ((x[:-1] + x[1:]) * a).sum() / (6 * area)
    cy = ((y[:-1] + y[1:]) * a).sum() / (6 * area)
    return np.array([cx, cy]), abs(area)


def load_townships():
    """TOWNID -> {name, county, rings (lon/lat arrays), centroid of the main body}."""
    sf = shapefile.Reader(TOWN_SHP, encoding='utf-8')
    fields = [f[0] for f in sf.fields[1:]]
    towns = {}
    for sr in sf.iterShapeRecords():
        rec = dict(zip(fields, sr.record))
        pts = np.asarray(sr.shape.points, dtype=np.float64)
        parts = list(sr.shape.parts) + [len(pts)]
        rings = [pts[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]
        cents = [_ring_centroid(r) for r in rings]
        main = max(range(len(rings)), key=lambda i: cents[i][1])
        towns[rec['TOWNID']] = {
            'name': rec['TOWNNAME'], 'county': rec['COUNTYNAME'], 'county_id': rec['COUNTYID'],
            'rings': rings, 'centroid': cents[main][0], 'main_area': cents[main][1],
        }
    return towns


def project_mask(town, M, H, W):
    """Rasterise a township's shapefile outline through the 2x3 affine M."""
    polys = []
    for ring in town['rings']:
        p = ring @ M[:, :2].T + M[:, 2]
        polys.append(np.round(p).astype(np.int32))
    full = np.zeros((H, W), np.uint8)
    cv2.fillPoly(full, polys, 1)                     # even-odd: holes stay empty
    main = max(town['rings'], key=len) @ M[:, :2].T + M[:, 2]
    x0, y0 = main.min(axis=0)
    x1, y1 = main.max(axis=0)
    box = max(1e-6, (x1 - x0) * (y1 - y0))
    ix = max(0.0, min(x1, W) - max(x0, 0)) * max(0.0, min(y1, H) - max(y0, 0))
    return full.astype(bool), ix / box               # mask, share of bbox inside the image


# --------------------------------------------------------------------------- image helpers

def map_body(rgb, seed):
    """Drawn map area: everything not reachable from the page border through blank paper.

    Works for filled maps (the fill is not blank) and for line maps (the white
    inside of a closed outline cannot be reached from the border)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = cv2.dilate((gray < 245).astype(np.uint8), np.ones((3, 3), np.uint8))
    H, W = gray.shape
    free = (ink == 0).astype(np.uint8)
    flood = np.zeros((H + 2, W + 2), np.uint8)
    canvas = free.copy()
    for x in range(W):
        for y in (0, H - 1):
            if canvas[y, x] == 1:
                cv2.floodFill(canvas, flood, (x, y), 2)
    for y in range(H):
        for x in (0, W - 1):
            if canvas[y, x] == 1:
                cv2.floodFill(canvas, flood, (x, y), 2)
    return canvas != 2


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def iou(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


# --------------------------------------------------------------------------- rebuild

def rebuild(rgb, dets, towns, class_to_townid, n_counties):
    """Returns (info dict, {townid: mask}) or (info, None) if the map could not be fitted."""
    H, W = rgb.shape[:2]
    best = {}
    for d in dets:
        if d['kind'] != 'township' or d['confidence'] < TOWN_CONF or not d['mask'].any():
            continue
        tid = class_to_townid.get(d['class_id'] - n_counties)
        if tid and (tid not in best or d['confidence'] > best[tid]['confidence']):
            best[tid] = d
    info = {'pieces': len(best), 'inliers': 0, 'accepted': 0, 'rejected': 0, 'filled': 0,
            'agree': '', 'piece_iou': '', 'gate': 'too few pieces'}
    if len(best) < MIN_PIECES:
        return info, None

    ids = list(best)
    src = np.array([towns[t]['centroid'] for t in ids])
    dst = np.array([centroid(best[t]['mask']) for t in ids])
    origin = src.mean(axis=0)
    M, inl = cv2.estimateAffine2D((src - origin).astype(np.float32), dst.astype(np.float32),
                                  method=cv2.RANSAC, ransacReprojThreshold=0.04 * max(H, W),
                                  maxIters=5000, confidence=0.995)
    if M is None or inl is None or int(inl.sum()) < MIN_PIECES:
        return info, None
    M = M.astype(np.float64)
    M[:, 2] -= M[:, :2] @ origin                       # fold the centring back in
    if abs(np.linalg.det(M[:, :2])) < 1e-9 or M[1, 1] > 0:   # north must point up
        return info, None
    info['inliers'] = int(inl.sum())

    accepted = {}
    for t in ids:
        mask, _ = project_mask(towns[t], M, H, W)
        if mask.any() and iou(mask, best[t]['mask']) >= ACCEPT_IOU:
            accepted[t] = mask
    info['accepted'] = len(accepted)
    info['rejected'] = len(ids) - len(accepted)
    if len(accepted) < MIN_PIECES:
        return info, None

    # Refit on the agreed pieces only (least squares), then redraw.
    ids2 = list(accepted)
    src2 = np.array([towns[t]['centroid'] for t in ids2])
    dst2 = np.array([centroid(best[t]['mask']) for t in ids2])
    A = np.hstack([src2 - origin, np.ones((len(ids2), 1))])
    sol, *_ = np.linalg.lstsq(A, dst2, rcond=None)
    M2 = sol.T.copy()
    M2[:, 2] -= M2[:, :2] @ origin
    redrawn = {t: project_mask(towns[t], M2, H, W)[0] for t in ids2}
    if np.mean([iou(redrawn[t], best[t]['mask']) for t in ids2]) >= \
            np.mean([iou(accepted[t], best[t]['mask']) for t in ids2]):
        M, accepted = M2, redrawn

    info['agree'] = round(len(accepted) / len(ids), 3)
    info['piece_iou'] = round(float(np.mean([iou(accepted[t], best[t]['mask']) for t in ids2])), 3)
    if info['agree'] < GATE_MIN_AGREE or info['piece_iou'] < GATE_MIN_PIECE_IOU:
        info['gate'] = 'failed'
        return info, None
    info['gate'] = 'passed'

    # Cautious gap filling: undetected townships on drawn map, touching what we have.
    seed = np.zeros((H, W), bool)
    for d in dets:
        seed |= d['mask']
    body = map_body(rgb, seed)
    cand = {}
    for t, town in towns.items():
        if t in accepted:
            continue
        mask, inside = project_mask(town, M, H, W)
        area = int(mask.sum())
        if area < 30 or inside < FILL_MIN_INSIDE:
            continue
        if (mask & body).sum() / area >= FILL_BODY_COVER:
            cand[t] = mask
    # Only real gaps are filled: the candidate's border must mostly lie against
    # townships we already have. A township hanging off the edge of the accepted
    # area is left out, so a partly drawn county is not completed by guesswork.
    union = np.any(list(accepted.values()), axis=0)
    k = np.ones((5, 5), np.uint8)
    changed = True
    while changed and cand:
        changed = False
        near = cv2.dilate(union.astype(np.uint8), k).astype(bool)
        for t in list(cand):
            m = cand[t].astype(np.uint8)
            band = (cv2.dilate(m, k) - cv2.erode(m, k)).astype(bool)
            if band.any() and (band & near).sum() / band.sum() >= FILL_SURROUNDED:
                accepted[t] = cand.pop(t)
                union |= accepted[t]
                info['filled'] += 1
                changed = True
    info['affine'] = M.round(4).tolist()
    return info, accepted


# --------------------------------------------------------------------------- drawing

def colour(name):
    h = hashlib.md5(name.encode('utf-8')).digest()
    return np.array([60 + h[0] % 170, 60 + h[1] % 170, 60 + h[2] % 170], np.float32)


def paint(rgb, masks, title, font, gt=None, label=True, S=3):
    H, W = rgb.shape[:2]
    big = cv2.resize(rgb, (W * S, H * S), interpolation=cv2.INTER_CUBIC)
    vis = big.astype(np.float32)
    labels = []
    for name, m in sorted(masks.items(), key=lambda kv: -kv[1].sum()):
        mm = cv2.resize(m.astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST).astype(bool)
        col = colour(name)
        vis[mm] = 0.45 * vis[mm] + 0.55 * col
        cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tmp = vis.astype(np.uint8)
        cv2.drawContours(tmp, cs, -1, tuple(int(c * 0.6) for c in col), 2)
        vis = tmp.astype(np.float32)
        if mm.any():
            ys, xs = np.nonzero(mm)
            labels.append((int(xs.mean()), int(ys.mean()), name, int(mm.sum())))
    tmp = vis.astype(np.uint8)
    if gt:
        for m in gt.values():
            mm = cv2.resize(m.astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tmp, cs, -1, (0, 0, 0), 2)
    pil = Image.fromarray(tmp)
    dr = ImageDraw.Draw(pil)
    if label:
        for x, y, n, a in labels:
            if a >= 0.012 * W * H * S * S:
                dr.text((x - 30, y - 14), n, fill=(0, 0, 0), font=font, stroke_width=3, stroke_fill=(255, 255, 255))
    bar = Image.new('RGB', (W * S, 34), (255, 255, 255))
    ImageDraw.Draw(bar).text((8, 4), title, fill=(0, 0, 0), font=font)
    return np.vstack([np.array(bar), np.array(pil)])


def by_name(masks_by_id, towns, key):
    out = {}
    for t, m in masks_by_id.items():
        n = towns[t][key]
        out[n] = out[n] | m if n in out else m.copy()
    return out


def main():
    checkpoint, out = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    os.makedirs(out, exist_ok=True)
    towns = load_townships()
    hier = json.load(open(HIERARCHY, encoding='utf-8'))
    class_to_townid = {v['class_id']: k for k, v in hier['townships'].items()}
    class_names, n_counties = erf.build_class_names(erf.DATASET_DIR)
    t2c = erf.build_township_to_county_map(erf.TOWNSHIP_DBF)
    model = erf.load_model('joint', checkpoint, len(class_names))
    font = ImageFont.truetype(FONT, 22)
    manifest = json.load(open(os.path.join(V3, 'real_figures', 'manifest.json'), encoding='utf-8'))['images']
    rows = []
    for e in manifest:
        stem = e['image'][:-4]
        if only and stem not in only:
            continue
        rgb = np.array(Image.open(os.path.join(V3, 'real_figures', 'images', e['image'])).convert('RGB'))
        H, W, gt_c, gt_t, ign_c, ign_t = erf.load_gt(os.path.join(V3, 'real_figures', 'gt', stem + '.npz'))
        dets = erf.collect_detections(model.predict(Image.fromarray(rgb), threshold=0.2), class_names, n_counties)
        det_c, det_t = erf.detector_masks(dets, t2c, H, W)
        info, rebuilt = rebuild(rgb, dets, towns, class_to_townid, n_counties)
        if rebuilt is None:                       # could not fit: keep the detector output
            new_c, new_t, used = det_c, det_t, False
        else:
            new_c, new_t, used = by_name(rebuilt, towns, 'county'), by_name(rebuilt, towns, 'name'), True
        sc = lambda m, g, ig: score_level({n: x for n, x in m.items() if n not in ig}, g, H, W, 0.5)
        a_c, a_t, b_c, b_t = sc(det_c, gt_c, ign_c), sc(det_t, gt_t, ign_t), sc(new_c, gt_c, ign_c), sc(new_t, gt_t, ign_t)
        rows.append({'image': e['image'], 'source': e['source'], 'rebuilt': int(used), **{k: v for k, v in info.items() if k != 'affine'},
                     'det_cty_iou': a_c['mean_iou'], 'reb_cty_iou': b_c['mean_iou'],
                     'det_twn_iou': a_t['mean_iou'], 'reb_twn_iou': b_t['mean_iou'],
                     'det_cty_fp': a_c['fp_count'], 'reb_cty_fp': b_c['fp_count'],
                     'det_twn_fp': a_t['fp_count'], 'reb_twn_fp': b_t['fp_count']})
        raw_t = {}
        for d in dets:
            if d['kind'] == 'township' and d['confidence'] >= TOWN_CONF:
                raw_t[f"{d['name']}#{d['index']}"] = d['mask']
        panels = [paint(rgb, raw_t, f'Detected township pieces ({len(raw_t)})', font, label=False),
                  paint(rgb, new_t, f"Rebuilt townships ({len(new_t)}; {info['accepted']} detected + {info['filled']} filled, {info['rejected']} rejected)" if used else 'Rebuild not possible: detector output kept', font, label=False),
                  paint(rgb, {n: m for n, m in new_c.items()}, f"Rebuilt counties (black = ground truth)   IoU {a_c['mean_iou']:.2f} -> {b_c['mean_iou']:.2f}", font, gt=gt_c)]
        Image.fromarray(np.vstack(panels)).save(os.path.join(out, stem + '.png'))
        print(f"{stem:28s} rebuilt={int(used)} pieces={info['pieces']:2d} accepted={info['accepted']:2d} filled={info['filled']:2d} | "
              f"county IoU {a_c['mean_iou']:.2f}->{b_c['mean_iou']:.2f}  township IoU {a_t['mean_iou']:.2f}->{b_t['mean_iou']:.2f}  "
              f"cty FP {a_c['fp_count']}->{b_c['fp_count']} twn FP {a_t['fp_count']}->{b_t['fp_count']}", flush=True)
    with open(os.path.join(out, 'rebuild_per_image.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
