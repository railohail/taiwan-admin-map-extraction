"""Draw every confident detection of the joint detector on each real figure,
with nothing dropped by the clean-up step.

    python real_figures_township_combos_eval/visualize_all_detections.py <checkpoint.pth> <out_dir>

Per figure: top panel = county detections (confidence >= 0.5, name + confidence),
bottom panel = township detections (confidence >= 0.3). Also writes
detections.csv (one row per detection) and contact sheets.
"""
import csv
import hashlib
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
sys.path.insert(0, V3)
import eval_real_figures as erf

COUNTY_MIN, TOWN_MIN, TARGET_W = 0.5, 0.3, 1275
FONT = '/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf'


def colour(name):
    h = hashlib.md5(name.encode('utf-8')).digest()
    return np.array([60 + h[0] % 170, 60 + h[1] % 170, 60 + h[2] % 170], np.float32)


def render(rgb, dets, kind, min_conf, title, font):
    H, W = rgb.shape[:2]
    S = max(1, round(TARGET_W / W)) if W < TARGET_W else 1
    big = cv2.resize(rgb, (W * S, H * S), interpolation=cv2.INTER_CUBIC) if S > 1 else rgb.copy()
    vis = big.astype(np.float32)
    sel = sorted([d for d in dets if d['kind'] == kind and d['confidence'] >= min_conf],
                 key=lambda d: -d['mask'].sum())
    labels = []
    for d in sel:
        m = cv2.resize(d['mask'].astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST).astype(bool)
        col = colour(d['name'])
        vis[m] = 0.45 * vis[m] + 0.55 * col
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tmp = vis.astype(np.uint8)
        cv2.drawContours(tmp, cs, -1, tuple(int(c * 0.6) for c in col), 2)
        vis = tmp.astype(np.float32)
        ys, xs = np.nonzero(m)
        if len(xs):
            labels.append((int(xs.mean()), int(ys.mean()), d['name'], d['confidence'], int(m.sum())))
    pil = Image.fromarray(vis.astype(np.uint8))
    dr = ImageDraw.Draw(pil)
    if kind == 'county':
        for x, y, n, c, a in labels:
            if a >= 0.012 * W * H * S * S:
                dr.text((x - 45, y - 14), f"{n} {c:.2f}", fill=(0, 0, 0), font=font,
                        stroke_width=3, stroke_fill=(255, 255, 255))
    bar = Image.new('RGB', (W * S, 34), (255, 255, 255))
    ImageDraw.Draw(bar).text((8, 4), f"{title}: {len(sel)}", fill=(0, 0, 0), font=font)
    return np.vstack([np.array(bar), np.array(pil)]), sel


def main():
    checkpoint, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    class_names, n_counties = erf.build_class_names(erf.DATASET_DIR)
    model = erf.load_model('joint', checkpoint, len(class_names))
    font = ImageFont.truetype(FONT, 22)
    img_dir = os.path.join(V3, 'real_figures', 'images')
    rows, thumbs = [], []
    for name in sorted(os.listdir(img_dir)):
        if not name.endswith('.png'):
            continue
        stem = name[:-4]
        rgb = np.array(Image.open(os.path.join(img_dir, name)).convert('RGB'))
        H, W, gt_c, gt_t, ign_c, ign_t = erf.load_gt(os.path.join(V3, 'real_figures', 'gt', stem + '.npz'))
        dets = erf.collect_detections(model.predict(Image.fromarray(rgb), threshold=0.2), class_names, n_counties)
        cty, csel = render(rgb, dets, 'county', COUNTY_MIN, f'County detections, confidence >= {COUNTY_MIN}', font)
        twn, tsel = render(rgb, dets, 'township', TOWN_MIN, f'Township detections, confidence >= {TOWN_MIN}', font)
        panel = np.vstack([cty, twn])
        Image.fromarray(panel).save(os.path.join(out, stem + '.png'))
        found = {}
        for d in csel:
            found.setdefault(d['name'], []).append(d)
        for cname, ds in found.items():
            m = np.any([d['mask'] for d in ds], axis=0)
            iou = (m & gt_c[cname]).sum() / (m | gt_c[cname]).sum() if cname in gt_c else ''
            rows.append({'image': name, 'county': cname, 'confidence': round(max(d['confidence'] for d in ds), 3),
                         'pixels': int(m.sum()),
                         'ground_truth': 'drawn' if cname in gt_c else 'ignored' if cname in ign_c else 'not in figure',
                         'iou': '' if iou == '' else round(float(iou), 3)})
        for cname in gt_c:
            if cname not in found:
                rows.append({'image': name, 'county': cname, 'confidence': '', 'pixels': 0,
                             'ground_truth': 'drawn (missed)', 'iou': 0.0})
        t = cv2.resize(panel, (420, int(420 * panel.shape[0] / panel.shape[1])), interpolation=cv2.INTER_AREA)
        thumbs.append((stem, t))
        print(f"{stem:28s} counties {sorted(found)}  townships {len(tsel)}", flush=True)
    with open(os.path.join(out, 'detections.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    small = ImageFont.truetype(FONT, 14)
    per = 12
    for s in range(0, len(thumbs), per):
        chunk = thumbs[s:s + per]
        hmax = max(t.shape[0] for _, t in chunk) + 22
        cells = []
        for stem, t in chunk:
            cell = Image.new('RGB', (420, hmax), (235, 235, 235))
            cell.paste(Image.fromarray(t), (0, 22)); ImageDraw.Draw(cell).text((4, 2), stem, fill=(0, 0, 0), font=small)
            cells.append(np.array(cell))
        while len(cells) % 4:
            cells.append(np.full((hmax, 420, 3), 235, np.uint8))
        sheet = np.vstack([np.hstack(cells[r:r + 4]) for r in range(0, len(cells), 4)])
        Image.fromarray(sheet).save(os.path.join(out, f'_sheet_{s // per + 1:02d}.png'))


if __name__ == '__main__':
    main()
