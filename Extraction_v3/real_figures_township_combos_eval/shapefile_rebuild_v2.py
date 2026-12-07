"""Rebuild with enforced geography: competing map hypotheses, checked against the drawn shape.

v1 (shapefile_rebuild.py) trusts whichever group of detected townships is
largest. When the detector hallucinates a whole wrong layout (e.g. the
four-county north group inside a Taoyuan outline), the wrong group can be the
largest one. v2 enforces two things the detector does not know:

  * one map, north up: all townships must fit a single placement of the real
    shapefile (so "the township south of X cannot be Taipei" follows for free);
  * the map must explain the drawing: the townships that land on drawn map
    area, placed by that hypothesis, must reproduce the figure's silhouette.

Several placements are proposed (each from a different consistent group of
detected townships) and the one that best reproduces the silhouette wins. If
none reaches MIN_SILHOUETTE_IOU, v1's gated rebuild is used, and if that also
declines, the detector output is kept.

    python real_figures_township_combos_eval/shapefile_rebuild_v2.py <checkpoint.pth> <out_dir> [stems...]
"""
import csv
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shapefile_rebuild as v1
from shapefile_rebuild import erf, score_level, V3

MIN_SILHOUETTE_IOU = 0.80
MIN_SUPPORT_PIECE_IOU = 0.30   # the supporting detections must overlap their redrawn outlines
COVER, INSIDE = 0.80, 0.85
MAX_HYPOTHESES = 40


def main_body(rgb):
    body = v1.map_body(rgb, None).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(body)
    if n <= 1:
        return body.astype(bool)
    return lab == (1 + int(st[1:, 4].argmax()))


def plausible(M):
    A = M[:, :2]
    if A[0, 0] <= 0 or A[1, 1] >= 0:                       # east right, north up
        return False
    sx, sy = np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1])
    if sy < 1e-9 or not (0.6 <= sx / (sy * 0.91) <= 1.6):  # 0.91 = cos(latitude of Taiwan)
        return False
    return abs(math.degrees(math.atan2(A[1, 0], A[0, 0]))) <= 35


def propose(src, dst, H, W):
    """Placements proposed by every PAIR of detected townships.

    Two points fix a north-up similarity (scale, small rotation, shift) once
    longitude is shrunk by cos(latitude). Each placement is rated by how many
    other detected townships it puts in the right spot; the best few with
    different supporters are kept, so a minority group that is geographically
    right still gets a hearing against a larger hallucinated one."""
    C = 0.91
    n = len(src)
    zs = src[:, 0] * C - 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    thr = 0.05 * max(H, W)
    cands = []
    for i in range(n):
        for j in range(i + 1, n):
            ds = zs[j] - zs[i]
            if abs(ds) < 1e-6 or abs(zd[j] - zd[i]) < 0.04 * max(H, W):
                continue
            a = (zd[j] - zd[i]) / ds
            if a.real <= 0 or abs(math.degrees(math.atan2(a.imag, a.real))) > 35:
                continue
            b = zd[i] - a * zs[i]
            inl = np.nonzero(np.abs(a * zs + b - zd) <= thr)[0]
            if len(inl) >= 2:
                cands.append((len(inl), frozenset(inl.tolist()), a, b))
    cands.sort(key=lambda c: -c[0])
    out, kept = [], []
    for cnt, inl, a, b in cands:
        if any(len(inl & k) / len(inl | k) > 0.5 for k in kept):
            continue
        kept.append(inl)
        idx = np.array(sorted(inl))
        M = np.array([[a.real * C, a.imag, b.real], [a.imag * C, -a.real, b.imag]])
        A = np.hstack([src[idx], np.ones((len(idx), 1))])          # refine on its supporters
        sol, *_ = np.linalg.lstsq(A, dst[idx], rcond=None)
        M2 = sol.T
        out.append((M2 if len(idx) >= 4 and plausible(M2) else M, idx))
        if len(out) >= MAX_HYPOTHESES:
            break
    return out


def explain(M, towns, body, H, W):
    """Townships that land on drawn map area under placement M, and how well they reproduce it."""
    chosen = {}
    for t, town in towns.items():
        c = M[:, :2] @ town['centroid'] + M[:, 2]
        if not (-0.3 * W <= c[0] <= 1.3 * W and -0.3 * H <= c[1] <= 1.3 * H):
            continue
        mask, inside = v1.project_mask(town, M, H, W)
        area = int(mask.sum())
        if area >= 30 and inside >= INSIDE and (mask & body).sum() / area >= COVER:
            chosen[t] = mask
    if not chosen:
        return 0.0, {}
    union = np.any(list(chosen.values()), axis=0)
    return v1.iou(union, body), chosen


def rebuild_v2(rgb, dets, towns, class_to_townid, n_counties):
    H, W = rgb.shape[:2]
    best = {}
    for d in dets:
        if d['kind'] != 'township' or d['confidence'] < v1.TOWN_CONF or not d['mask'].any():
            continue
        tid = class_to_townid.get(d['class_id'] - n_counties)
        if tid and (tid not in best or d['confidence'] > best[tid]['confidence']):
            best[tid] = d
    info = {'pieces': len(best), 'hypotheses': 0, 'silhouette_iou': '', 'method': 'detector'}
    if len(best) >= 3:
        ids = list(best)
        src = np.array([towns[t]['centroid'] for t in ids])
        dst = np.array([v1.centroid(best[t]['mask']) for t in ids])
        body = main_body(rgb)
        scored = []
        for M, inl in propose(src, dst, H, W):
            s, chosen = explain(M, towns, body, H, W)
            sup = [ids[i] for i in inl]
            agree = float(np.mean([v1.iou(v1.project_mask(towns[t], M, H, W)[0], best[t]['mask']) for t in sup]))
            if agree >= MIN_SUPPORT_PIECE_IOU and all(t in chosen for t in sup):
                scored.append((s, len(inl), chosen, sup))
        info['hypotheses'] = len(scored)
        if scored:
            s, n_inl, chosen, support = max(scored, key=lambda x: x[0])
            info['silhouette_iou'] = round(float(s), 3)
            info['all_scores'] = sorted([(round(float(a), 3), b) for a, b, _, _ in scored], reverse=True)[:4]
            if s >= MIN_SILHOUETTE_IOU:
                info.update(method='silhouette', support=n_inl, townships=len(chosen))
                return info, chosen
    i1, r1 = v1.rebuild(rgb, dets, towns, class_to_townid, n_counties)
    if r1 is not None:
        info.update(method='pieces (v1 gate)', townships=len(r1))
        return info, r1
    return info, None


def main():
    checkpoint, out = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    os.makedirs(out, exist_ok=True)
    towns = v1.load_townships()
    hier = json.load(open(v1.HIERARCHY, encoding='utf-8'))
    c2t = {v['class_id']: k for k, v in hier['townships'].items()}
    class_names, n_counties = erf.build_class_names(erf.DATASET_DIR)
    t2c = erf.build_township_to_county_map(erf.TOWNSHIP_DBF)
    model = erf.load_model('joint', checkpoint, len(class_names))
    font = ImageFont.truetype(v1.FONT, 22)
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
        info, rebuilt = rebuild_v2(rgb, dets, towns, c2t, n_counties)
        if rebuilt is None:
            new_c, new_t = det_c, det_t
        else:
            new_c, new_t = v1.by_name(rebuilt, towns, 'county'), v1.by_name(rebuilt, towns, 'name')
        sc = lambda m, g, ig: score_level({n: x for n, x in m.items() if n not in ig}, g, H, W, 0.5)
        a_c, a_t, b_c, b_t = sc(det_c, gt_c, ign_c), sc(det_t, gt_t, ign_t), sc(new_c, gt_c, ign_c), sc(new_t, gt_t, ign_t)
        rows.append({'image': e['image'], 'source': e['source'], 'method': info['method'], 'pieces': info['pieces'],
                     'hypotheses': info['hypotheses'], 'silhouette_iou': info['silhouette_iou'],
                     'det_cty_iou': a_c['mean_iou'], 'reb_cty_iou': b_c['mean_iou'],
                     'det_twn_iou': a_t['mean_iou'], 'reb_twn_iou': b_t['mean_iou'],
                     'det_cty_fp': a_c['fp_count'], 'reb_cty_fp': b_c['fp_count'],
                     'det_twn_fp': a_t['fp_count'], 'reb_twn_fp': b_t['fp_count']})
        raw_t = {f"{d['name']}#{d['index']}": d['mask'] for d in dets if d['kind'] == 'township' and d['confidence'] >= v1.TOWN_CONF}
        panels = [v1.paint(rgb, raw_t, f'Detected township pieces ({len(raw_t)})', font, label=False),
                  v1.paint(rgb, new_t, f"Final townships ({len(new_t)}) - method: {info['method']}"
                           + (f", silhouette match {info['silhouette_iou']}" if info['silhouette_iou'] != '' else ''), font, label=False),
                  v1.paint(rgb, new_c, f"Final counties (black = ground truth)   IoU {a_c['mean_iou']:.2f} -> {b_c['mean_iou']:.2f}", font, gt=gt_c)]
        Image.fromarray(np.vstack(panels)).save(os.path.join(out, stem + '.png'))
        print(f"{stem:28s} {info['method']:17s} hyp={info['hypotheses']} scores={info.get('all_scores', '')} | "
              f"county {a_c['mean_iou']:.2f}->{b_c['mean_iou']:.2f} township {a_t['mean_iou']:.2f}->{b_t['mean_iou']:.2f} "
              f"FP c {a_c['fp_count']}->{b_c['fp_count']} t {a_t['fp_count']}->{b_t['fp_count']}", flush=True)
    with open(os.path.join(out, 'rebuild_per_image.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
