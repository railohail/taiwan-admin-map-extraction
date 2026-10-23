"""
Render the paper's qualitative figures to publication quality.

Replaces the debug screenshots the draft currently carries. The originals had
four problems a reviewer flagged: panel titles clipped at the top edge, an
in-image title naming the wrong refinement backend ("Gemini" where the reported
backend is Claude Fable 5), black-on-white debug label boxes, and inconsistent
crops between panels of the same figure.

This renders from the masks the pipeline already wrote, so the panels are
guaranteed to correspond to the reported configuration rather than to whichever
run happened to be on disk when the screenshot was taken.

Conventions: one stable colour per administrative unit across every panel of a
figure; translucent fill plus a solid outline; region names set in Noto Sans TC
with a light halo instead of a filled box; a common crop computed over every
panel of the figure; and a panel letter badge that LaTeX captions refer to as
(a), (b), (c).

Run:
  python make_paper_figures.py --all
  python make_paper_figures.py --figure failure
"""

import os
import sys
import json
import argparse
import colorsys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.run_full_pipeline_batch import load_masks_dir
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)

V3_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = "/home/railohail/VLM_Extraction_Example/paper/figures"
BATCH = os.path.join(V3_DIR, "results_v3", "batch_pipeline_fable")
VALID = os.path.join(DATASET_DIR, "valid")
FONT_PATH = "/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf"
PLUS_CKPT = ("/home/railohail/sub2sup_plus/"
             "output_seg2xl_joint_full_taiwan_plus_finetune/checkpoint_best_ema.pth")
_MODEL = None

FILL_ALPHA = 0.42
OUTLINE_PX = 3
PAD = 14


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size=size)
    except (OSError, IOError):
        return ImageFont.load_default()


def colour_for(name, palette={}):
    """Stable, well-separated colour per administrative unit."""
    if name not in palette:
        h = (abs(hash(name)) % 997) / 997.0
        r, g, b = colorsys.hls_to_rgb(h, 0.58, 0.72)
        palette[name] = (int(r * 255), int(g * 255), int(b * 255))
    return palette[name]


def label_anchor(mask):
    """Point deepest inside the region, so labels never straddle a boundary."""
    m = mask.astype(np.uint8)
    if m.sum() == 0:
        return None
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(dt.argmax()), dt.shape)
    return int(x), int(y)


def draw_halo_text(draw, xy, text, fnt, fill=(15, 15, 15), halo=(255, 255, 255), w=3):
    x, y = xy
    for dx in range(-w, w + 1):
        for dy in range(-w, w + 1):
            if dx * dx + dy * dy <= w * w:
                draw.text((x + dx, y + dy), text, font=fnt, fill=halo)
    draw.text((x, y), text, font=fnt, fill=fill)


def render_panel(rgb, masks, crop, letter=None, label_pt=26, min_frac=0.004):
    """One panel: crop first, then fill/outline/label, so no label is cut off."""
    x0, y0, x1, y1 = crop
    rgb = rgb[y0:y1, x0:x1]
    masks = {n: m[y0:y1, x0:x1] for n, m in masks.items()}
    H, W = rgb.shape[:2]

    overlay = rgb.astype(np.float32)
    for name, m in masks.items():
        if not m.any():
            continue
        c = np.array(colour_for(name), dtype=np.float32)
        overlay[m] = (1 - FILL_ALPHA) * overlay[m] + FILL_ALPHA * c
    out = overlay.astype(np.uint8)

    for name, m in masks.items():
        if not m.any():
            continue
        c = colour_for(name)
        dark = tuple(int(v * 0.55) for v in c)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, dark[::-1], OUTLINE_PX)

    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    fnt = font(label_pt)
    area_total = float(H * W)
    for name, m in masks.items():
        # skip regions whose visible sliver is too small to label legibly
        if not m.any() or m.sum() / area_total < min_frac:
            continue
        p = label_anchor(m)
        if p is None:
            continue
        tb = d.textbbox((0, 0), name, font=fnt)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        # clamp inside the panel so no label is clipped at an edge
        tx = min(max(4, p[0] - tw // 2), W - tw - 4)
        ty = min(max(4, p[1] - th // 2), H - th - 6)
        draw_halo_text(d, (tx - tb[0], ty - tb[1]), name, fnt)

    if letter:
        d = ImageDraw.Draw(im)
        lf = font(max(30, label_pt + 8))
        pad = 10
        box = d.textbbox((0, 0), letter, font=lf)
        bw, bh = box[2] - box[0], box[3] - box[1]
        d.rectangle([8, 8, 8 + bw + 2 * pad, 8 + bh + 2 * pad],
                    fill=(255, 255, 255), outline=(40, 40, 40), width=2)
        d.text((8 + pad - box[0], 8 + pad - box[1]), letter, font=lf, fill=(20, 20, 20))
    return im


def common_crop(mask_sets, H, W, pad=PAD):
    """Union bbox over every panel, so all panels share one framing."""
    acc = np.zeros((H, W), dtype=bool)
    for ms in mask_sets:
        for m in ms.values():
            acc |= m
    if not acc.any():
        return (0, 0, W, H)
    ys, xs = np.nonzero(acc)
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(W, int(xs.max()) + pad), min(H, int(ys.max()) + pad))


def hstack(panels, gap=10, bg=(255, 255, 255)):
    h = max(p.height for p in panels)
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    sheet = Image.new("RGB", (w, h), bg)
    x = 0
    for p in panels:
        sheet.paste(p, (x, (h - p.height) // 2))
        x += p.width + gap
    return sheet


def grid2x2(panels, gap=10, bg=(255, 255, 255)):
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    sheet = Image.new("RGB", (2 * w + gap, 2 * h + gap), bg)
    for i, p in enumerate(panels[:4]):
        r, c = divmod(i, 2)
        sheet.paste(p, (c * (w + gap) + (w - p.width) // 2,
                        r * (h + gap) + (h - p.height) // 2))
    return sheet


# ------------------------------------------------------------------ context --
def context():
    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    return {
        "county_set": county_set, "township_set": township_set, "t2c": t2c,
        "coco": os.path.join(VALID, COCO_ANN_FILENAME),
        "name_map": {n: n for n in county_set | township_set},
    }


def load_image(stem):
    p = os.path.join(VALID, stem + ".png")
    return np.array(Image.open(p).convert("RGB"))


def masks_of(stem, rel, ctx, level):
    d = os.path.join(BATCH, stem, *rel.split("/"))
    allowed = ctx["township_set"] if level == "township" else ctx["county_set"]
    return {n: m for n, m in load_masks_dir(d, ctx["name_map"]).items() if n in allowed}


def gt_of(stem, ctx, level, H, W):
    fn = stem + ".png"
    if level == "township":
        gt, _ = load_ground_truth_township_masks(ctx["coco"], fn, ctx["township_set"], H, W)
        return gt
    gt, _ = load_ground_truth_county_masks(ctx["coco"], fn, ctx["county_set"],
                                           ctx["t2c"], H, W)
    return {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES}


# ------------------------------------------------------------------ figures --
def fig_before_after_gt(stem, ctx, level, out_name, label_pt=26):
    """(a) before gap filling  (b) after  (c) ground truth."""
    rgb = load_image(stem)
    H, W = rgb.shape[:2]
    if level == "township":
        before = masks_of(stem, "s1/masks/townships_post", ctx, level)
        after = masks_of(stem, "s2/masks_townships_filled", ctx, level)
    else:
        before = masks_of(stem, "s1/masks/counties_post", ctx, level)
        after = masks_of(stem, "s2/masks_counties_filled", ctx, level)
    gt = gt_of(stem, ctx, level, H, W)
    crop = common_crop([before, after, gt], H, W)
    panels = [render_panel(rgb, before, crop, "(a)", label_pt),
              render_panel(rgb, after, crop, "(b)", label_pt),
              render_panel(rgb, gt, crop, "(c)", label_pt)]
    sheet = hstack(panels)
    path = os.path.join(FIG_DIR, out_name)
    sheet.save(path, dpi=(300, 300))
    print(f"  {out_name}: {sheet.width}x{sheet.height}  "
          f"[{len(before)} before / {len(after)} after / {len(gt)} gt]")
    return path


def fig_qualitative_two_rows(stem_top, stem_bot, ctx, out_name):
    """Two independent 3-panel rows, letters (a)-(f), each row sharing a crop."""
    rows = []
    for k, stem in enumerate((stem_top, stem_bot)):
        rgb = load_image(stem)
        H, W = rgb.shape[:2]
        before = masks_of(stem, "s1/masks/townships_post", ctx, "township")
        after = masks_of(stem, "s2/masks_townships_filled", ctx, "township")
        gt = gt_of(stem, ctx, "township", H, W)
        crop = common_crop([before, after, gt], H, W)
        letters = ["(a)", "(b)", "(c)"] if k == 0 else ["(d)", "(e)", "(f)"]
        rows.append(hstack([render_panel(rgb, before, crop, letters[0], 24),
                            render_panel(rgb, after, crop, letters[1], 24),
                            render_panel(rgb, gt, crop, letters[2], 24)]))
    w = max(r.width for r in rows)
    sheet = Image.new("RGB", (w, sum(r.height for r in rows) + 14), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, ((w - r.width) // 2, y))
        y += r.height + 14
    path = os.path.join(FIG_DIR, out_name)
    sheet.save(path, dpi=(300, 300))
    print(f"  {out_name}: {sheet.width}x{sheet.height}")
    return path


def fig_vlm_vs_pipeline(stem, ctx, out_name, raw_dir="fable_only_raw", label_pt=26):
    """2x2: (a) input  (b) VLM-only polygons  (c) full pipeline  (d) ground truth.

    The VLM panel is rasterised from the model's saved raw response through the
    same per-axis coordinate decoding used for the reported table, so the picture
    and the number describe the same prediction.
    """
    import re
    from Extraction_v3.coord_decode import decode_regions as decode_auto
    from Extraction_v3.gemini_only_baseline import clean_json_text
    from Extraction_v3.rescore_claude import resize_for_gemini, GEMINI_MAX_DIM

    fname = stem + ".png"
    coco = json.load(open(ctx["coco"]))
    file_names = [im["file_name"] for im in coco["images"]]
    if fname not in file_names:
        raise SystemExit(f"{fname} not in the held-out split")
    idx = file_names.index(fname)
    raw_path = os.path.join(V3_DIR, raw_dir, f"{idx:03d}.txt")
    if not os.path.exists(raw_path):
        raise SystemExit(f"no saved VLM response at {raw_path}")

    rgb = load_image(stem)
    H, W = rgb.shape[:2]
    raw = open(raw_path, encoding="utf-8").read()
    try:
        regions = json.loads(clean_json_text(raw)).get("regions", [])
    except Exception:
        regions = []
    sent, _ = resize_for_gemini(rgb, GEMINI_MAX_DIM)
    decoded, mode = decode_auto(regions, H, W, sent.shape[:2], mode="auto")
    vlm = {n: m for n, m in decoded.items() if n in ctx["county_set"]}

    pipe = masks_of(stem, "s2/masks_counties_filled", ctx, "county")
    gt = gt_of(stem, ctx, "county", H, W)

    # The VLM's polygons can sprawl far outside the map, so frame on the map
    # itself (pipeline + ground truth) and let the VLM panel overflow visibly.
    crop = common_crop([pipe, gt], H, W, pad=20)
    panels = [render_panel(rgb, {}, crop, "(a)", label_pt),
              render_panel(rgb, vlm, crop, "(b)", label_pt),
              render_panel(rgb, pipe, crop, "(c)", label_pt),
              render_panel(rgb, gt, crop, "(d)", label_pt)]
    sheet = grid2x2(panels)
    path = os.path.join(FIG_DIR, out_name)
    sheet.save(path, dpi=(300, 300))
    print(f"  {out_name}: {sheet.width}x{sheet.height}  "
          f"[VLM {len(vlm)} regions, coord mode {mode}; pipeline {len(pipe)}; gt {len(gt)}]")
    return path


def detector_masks(stem, ctx, level, threshold=0.2):
    """Raw detector output for one image -- the pipeline saves only post-filter
    snapshots, but Figure 1 has to show what the refinement actually starts from
    (overlapping claims and unclaimed gaps included)."""
    from Extraction_v3.extract_counties_with_gemini_filter import (
        collect_detections, aggregate_per_county, denoise_county_dict,
    )
    from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
        build_per_township_masks, denoise_components_only,
    )
    from extract_township_mask_and_fit_shapefile import load_model
    global _MODEL
    class_names, n_counties = build_class_names(DATASET_DIR)
    if "_MODEL" not in globals() or _MODEL is None:
        _MODEL = load_model("joint", PLUS_CKPT, len(class_names))
    rgb = load_image(stem)
    H, W = rgb.shape[:2]
    dets = collect_detections(_MODEL.predict(Image.fromarray(rgb), threshold=threshold),
                              class_names, n_counties)
    kept = {d["index"] for d in dets}
    if level == "county":
        per_county, _ = aggregate_per_county(dets, kept, ctx["t2c"], H, W)
        m = {n: v["mask"] for n, v in per_county.items() if n not in NON_COUNTY_CLASS_NAMES}
        return denoise_county_dict(m, "cty")[0]
    m = build_per_township_masks(dets, kept)
    return denoise_components_only(m, "twn")[0]


def captioned_grid(panels, captions, cols=3, gap=12, cap_h=52, bg=(255, 255, 255)):
    """Grid of panels, each with its stage name beneath and an arrow to the next."""
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols - 1) * gap,
                              rows * (h + cap_h) + (rows - 1) * gap), bg)
    d = ImageDraw.Draw(sheet)
    fnt = font(30)
    for i, (p, cap) in enumerate(zip(panels, captions)):
        r, c = divmod(i, cols)
        x = c * (w + gap)
        y = r * (h + cap_h + gap)
        sheet.paste(p, (x + (w - p.width) // 2, y))
        box = d.textbbox((0, 0), cap, font=fnt)
        d.text((x + (w - (box[2] - box[0])) // 2 - box[0],
                y + h + (cap_h - (box[3] - box[1])) // 2 - box[1]),
               cap, font=fnt, fill=(20, 20, 20))
        if c < cols - 1 and i < len(panels) - 1:
            ax, ay = x + w + gap // 2, y + h // 2
            d.line([(ax - 9, ay), (ax + 9, ay)], fill=(70, 70, 70), width=4)
            d.polygon([(ax + 11, ay), (ax + 1, ay - 8), (ax + 1, ay + 8)], fill=(70, 70, 70))
    return sheet


def fig_pipeline_overview(stem, ctx, out_name, level="township", label_pt=None):
    """Figure 1: the method as a visual sequence over one real map."""
    rgb = load_image(stem)
    H, W = rgb.shape[:2]
    raw = detector_masks(stem, ctx, level)
    filt = masks_of(stem, f"s1/masks/{level}s_pre", ctx, level)
    over = masks_of(stem, f"s1/masks/{level}s_post", ctx, level)
    if level == "township":
        gap = masks_of(stem, "s2/masks_townships_filled", ctx, level)
        parents = masks_of(stem, "s2/masks_counties_filled", ctx, "county")
    else:
        gap = masks_of(stem, "s2/masks_counties_filled", ctx, level)
        parents = gap
    gt = gt_of(stem, ctx, level, H, W)

    stages = [({}, "(a) input map"), (raw, "(b) detector"), (filt, "(c) + filter"),
              (over, "(d) + overlap resolution"), (gap, "(e) + gap filling"),
              (gt, "(f) ground truth")]
    crop = common_crop([m for m, _ in stages if m] + [gt], H, W, pad=10)
    # At six panels across, region names are too small to set legibly, so the
    # stage strip below carries the labelling instead (min_frac > 1 = none drawn).
    panels = [render_panel(rgb, m, crop, None, label_pt or 20,
                           min_frac=2.0 if label_pt is None else 0.004)
              for m, _ in stages]
    sheet = captioned_grid(panels, [t for _, t in stages], cols=3)
    path = os.path.join(FIG_DIR, out_name)
    sheet.save(path, dpi=(300, 300))
    print(f"  {out_name}: {sheet.width}x{sheet.height}  "
          f"[raw {len(raw)} -> filter {len(filt)} -> overlap {len(over)} -> "
          f"gap {len(gap)}; gt {len(gt)}]")
    return path


def main():
    ap = argparse.ArgumentParser(description="Render the paper's qualitative figures")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--figure", default=None,
                    choices=["failure", "qualitative", "county", "vlmgap", "pipeline"])
    ap.add_argument("--pipeline_stem", default="hier_10006_001_1_modified_noise_clean")
    ap.add_argument("--failure_stem", default="hier_Hsinchu_CityMap_modified_noise_clean")
    ap.add_argument("--qual_top", default="hier_10006_001_1_modified_noise_clean")
    ap.add_argument("--qual_bottom", default="hier_10007_101_1_modified_noise_clean")
    ap.add_argument("--vlmgap_stem", default="hier_10017-2_modified_noise_clean")
    args = ap.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    ctx = context()
    print(f"rendering into {FIG_DIR}")

    if args.all or args.figure == "failure":
        fig_before_after_gt(args.failure_stem, ctx, "township",
                            "fig3_failure_township.png", label_pt=24)
    if args.all or args.figure == "qualitative":
        fig_qualitative_two_rows(args.qual_top, args.qual_bottom, ctx,
                                 "fig2_qualitative_township.png")
    if args.all or args.figure == "county":
        fig_before_after_gt(args.qual_top, ctx, "county",
                            "fig2b_qualitative_county.png", label_pt=30)
    if args.all or args.figure == "vlmgap":
        fig_vlm_vs_pipeline(args.vlmgap_stem, ctx, "fig4_vlm_vs_pipeline.png")
    if args.all or args.figure == "pipeline":
        fig_pipeline_overview(args.pipeline_stem, ctx, "fig1_pipeline_overview.png")


if __name__ == "__main__":
    main()
