"""Outline-first rebuild.

Interior ink (choropleth colours, dots, village lines, hatching) is what leads
the detector astray on real figures. So before anything else:

  1. PREPROCESS  Extract the outer contour of the drawn map and throw the
                 interior away: the figure becomes a clean silhouette, the kind
                 of image the detector handles best.
  2. DETECT      Run the detector on that silhouette (as a solid shape and as
                 an outline). It now has to decide from the outline alone.
  3. ENFORCE     Fit ONE north-up placement of the real township shapefile to
                 those detections (same gate as shapefile_rebuild.py), then keep
                 exactly the townships that land on the silhouette. The result
                 must reproduce the silhouette, otherwise it is rejected.
  4. FALL BACK   If the outline route is rejected: the gated rebuild on the
                 original image, and if that declines too, the raw detector.

    python real_figures_township_combos_eval/shapefile_rebuild_v3.py <checkpoint.pth> <out_dir> [stems...]
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shapefile_rebuild as v1
import shapefile_rebuild_v2 as v2
from shapefile_rebuild import erf, score_level, V3

MIN_SILHOUETTE_IOU = 0.80     # the rebuilt townships must reproduce the outline this well
CANVAS, MARGIN = 800, 0.10    # silhouette is redrawn at training-like size and framing


def drawn_body(rgb, tol=18):
    """Drawn map area with figure frames removed.

    Same idea as map_body() in real_figures_gt.py, without the georeferenced sea
    seed (not available at inference): ink is anything that differs from the page
    colour; long THIN straight runs (frame lines, legend-box sides that sit on
    the frame) are deleted unless they belong to a thick block; then everything
    the page can reach from the image border is background."""
    H, W = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int32)
    q = border // 8
    keys, counts = np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2], return_counts=True)
    k = keys[counts.argmax()]
    bg = np.array([(k // 1024) * 8 + 4, ((k // 32) % 32) * 8 + 4, (k % 32) * 8 + 4])
    ink = (np.abs(rgb.astype(np.int32) - bg).max(axis=2) > tol).astype(np.uint8)
    frame = np.zeros_like(ink)
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    for frac in (0.75, 0.30):                       # full frame, then shorter box sides
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(int(frac * W), 3), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(int(frac * H), 3)))
        runs = (cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)) & (1 - thick)
        if frac < 0.75:                             # short runs only count when perfectly straight box sides
            n, lab, st, _ = cv2.connectedComponentsWithStats(runs)
            keep = np.zeros_like(runs)
            for i in range(1, n):
                w_, h_ = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
                if min(w_, h_) <= 4:
                    keep[lab == i] = 1
            runs = keep
        frame |= runs
    frame = cv2.dilate(frame, np.ones((3, 3), np.uint8))
    ink = ink & (1 - frame)
    sealed = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    free = (1 - sealed).astype(np.uint8)
    _, lab = cv2.connectedComponents(free, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    background = np.isin(lab, edge[edge != 0]) | frame.astype(bool)
    return ~background


def silhouette(rgb):
    """Largest drawn region with frames and boxes removed, holes filled: the figure's outer contour."""
    body = drawn_body(rgb).astype(np.uint8)
    # Lines hanging off the map (legend-box sides, scale bars, leader lines) are
    # thin; the map is not. Open with a kernel wider than any line, keep the
    # largest piece, then grow it back inside the original body so the coastline
    # keeps its detail.
    k = max(5, int(0.025 * min(body.shape)) | 1)
    core = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core)
    filled = np.zeros_like(body)
    if n > 1:
        main = (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
        main = cv2.dilate(main, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & body
        cs, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 1, -1)
    return filled.astype(bool)


def render(sil, style):
    """Clean silhouette image (blob or contour) and the map from its pixels back to the figure."""
    ys, xs = np.nonzero(sil)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = sil[y0:y1, x0:x1].astype(np.uint8)
    f = CANVAS * (1 - 2 * MARGIN) / max(crop.shape)
    w, h = max(2, round(crop.shape[1] * f)), max(2, round(crop.shape[0] * f))
    big = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    big = (cv2.GaussianBlur(big.astype(np.float32), (0, 0), max(1.0, f * 0.6)) > 0.5).astype(np.uint8)  # de-staircase
    m = round(CANVAS * MARGIN)
    canvas = np.full((h + 2 * m, w + 2 * m, 3), 255, np.uint8)
    region = canvas[m:m + h, m:m + w]
    if style == 'blob':
        region[big > 0] = 0
    else:
        cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(region, cs, -1, (0, 0, 0), 3, cv2.LINE_AA)
    return canvas, (x0, y0, x1, y1, m, w, h)


def to_figure(mask, back, shape):
    x0, y0, x1, y1, m, w, h = back
    out = np.zeros(shape, bool)
    part = mask[m:m + h, m:m + w].astype(np.uint8)
    out[y0:y1, x0:x1] = cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def outline_route(model, rgb, towns, c2t, class_names, n_counties):
    """Returns (info, {townid: mask}) or (info, None)."""
    H, W = rgb.shape[:2]
    sil = silhouette(rgb)
    info = {'silhouette_share': round(float(sil.mean()), 3), 'outline_style': '', 'outline_iou': '', 'outline_gate': '',
            'pieces_iou': ''}
    if sil.mean() < 0.03 or sil.mean() > 0.92:       # no usable outline (e.g. a framed full-page map)
        info['outline_gate'] = 'no usable outline'
        return info, None, sil
    white = np.full((H, W, 3), 255, np.uint8)
    white[sil] = 0                                    # stand-in image for the gap-filling body test
    best = None
    for style in ('blob', 'contour'):
        img, back = render(sil, style)
        dets = erf.collect_detections(model.predict(Image.fromarray(img), threshold=0.2), class_names, n_counties)
        for d in dets:
            d['mask'] = to_figure(d['mask'], back, (H, W))
        i1, r1 = v1.rebuild(white, dets, towns, c2t, n_counties)
        if r1 is None:
            cand = (0.0, style, i1.get('gate', ''), None, dets)
        else:
            M = np.array(i1['affine'], dtype=np.float64)
            s, chosen = v2.explain(M, towns, sil, H, W)
            cand = (float(s), style, i1.get('gate', ''), chosen, dets)
        if best is None or cand[0] > best[0]:
            best = cand
    s, style, gate, chosen, dets = best
    info.update(outline_style=style, outline_iou=round(s, 3), outline_gate=gate)
    if chosen and s >= MIN_SILHOUETTE_IOU:
        return info, chosen, sil
    return info, None, sil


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
        info, outline, sil = outline_route(model, rgb, towns, c2t, class_names, n_counties)
        i1, pieces = v1.rebuild(rgb, dets, towns, c2t, n_counties)
        # Both routes obey the same geography; keep whichever reproduces the outline better.
        usable = info['outline_gate'] != 'no usable outline'
        match = lambda r: v1.iou(np.any(list(r.values()), axis=0), sil) if (r and usable) else 0.0
        info['pieces_iou'] = round(float(match(pieces)), 3) if pieces else ''
        if outline is not None and (pieces is None or match(outline) >= match(pieces)):
            rebuilt, method = outline, 'outline first'
        elif pieces is not None:
            rebuilt, method = pieces, 'pieces (gated)'
        else:
            rebuilt, method = None, 'detector'
        if rebuilt is None:
            new_c, new_t = det_c, det_t
        else:
            new_c, new_t = v1.by_name(rebuilt, towns, 'county'), v1.by_name(rebuilt, towns, 'name')
        sc = lambda m, g, ig: score_level({n: x for n, x in m.items() if n not in ig}, g, H, W, 0.5)
        a_c, a_t, b_c, b_t = sc(det_c, gt_c, ign_c), sc(det_t, gt_t, ign_t), sc(new_c, gt_c, ign_c), sc(new_t, gt_t, ign_t)
        rows.append({'image': e['image'], 'source': e['source'], 'method': method, **info,
                     'det_cty_iou': a_c['mean_iou'], 'reb_cty_iou': b_c['mean_iou'],
                     'det_twn_iou': a_t['mean_iou'], 'reb_twn_iou': b_t['mean_iou'],
                     'det_cty_fp': a_c['fp_count'], 'reb_cty_fp': b_c['fp_count'],
                     'det_twn_fp': a_t['fp_count'], 'reb_twn_fp': b_t['fp_count']})
        silimg = np.full((H, W, 3), 255, np.uint8)
        silimg[sil] = (170, 170, 170)
        cs, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(silimg, cs, -1, (0, 0, 0), 2)
        panels = [v1.paint(rgb, {}, 'Original figure', font, label=False),
                  v1.paint(silimg, {}, f"Step 1: outline only, interior ignored  ->  {info['outline_gate'] or '-'}"
                           + (f", match {info['outline_iou']}" if info['outline_iou'] != '' else ''), font, label=False),
                  v1.paint(rgb, new_t, f"Final townships ({len(new_t)}) - method: {method}", font, label=False),
                  v1.paint(rgb, new_c, f"Final counties (black = ground truth)   IoU {a_c['mean_iou']:.2f} -> {b_c['mean_iou']:.2f}", font, gt=gt_c)]
        Image.fromarray(np.vstack(panels)).save(os.path.join(out, stem + '.png'))
        print(f"{stem:28s} {method:15s} outline[{info['outline_style']:7s} gate={info['outline_gate']:17s} match={info['outline_iou']}] | "
              f"county {a_c['mean_iou']:.2f}->{b_c['mean_iou']:.2f} township {a_t['mean_iou']:.2f}->{b_t['mean_iou']:.2f} "
              f"FP c {a_c['fp_count']}->{b_c['fp_count']} t {a_t['fp_count']}->{b_t['fp_count']}", flush=True)
    with open(os.path.join(out, 'rebuild_per_image.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
