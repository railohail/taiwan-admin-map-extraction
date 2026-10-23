"""
Refine a Taiwan map down to the COUNTY level with Gemini doing two jobs:

  1. FILTER  - read the visible map text, drop detections whose name clearly
               disagrees with the labels (same as extract_counties_with_gemini_filter.py).
  2. REFINE  - per surviving county, send the cropped raw image plus the
               county's township sub-pieces to Gemini and ask it to redraw the
               county boundary, anchored to visible borders + the township
               structure. One Gemini call per county.

Pipeline:
    [1] run model
    [2] Gemini filter (raw image + all detection bboxes)
    [3] aggregate per county (county_detection ∪ townships via DBF)
    [4] Gemini refine (per-county crop + township overlay) -- THIS SCRIPT'S NEW STEP
    [5] denoise + drop NON_COUNTY_CLASS_NAMES
    [6] compare with COCO ground truth
    [7] save 3-panel comparison + per-county masks + meta
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
import json
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv

SUB2SUP = "/home/railohail/sub2sup_plus"
sys.path.insert(0, os.path.join(SUB2SUP, "src"))
sys.path.insert(0, os.path.join(SUB2SUP, "scripts"))

from rfdetr.datasets.coco_hierarchy import load_joint_categories
from extract_township_mask_and_fit_shapefile import (
    load_model,
    load_dbf_records,
    iou,
    mask_bbox,
)

# Reuse orchestration helpers from the filter-only script (same dir).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    prepare_output_dir,
    build_township_to_county_map,
    collect_detections,
    color_for_label,
    draw_detection_overlay,
    resize_for_gemini,
    clean_json_text,
    filter_detections_with_gemini,
    aggregate_per_county,
    _load_cjk_font,
    render_counties_only,
    denoise_county_dict,
    load_ground_truth_county_masks,
    compose_three_panel,
    safe_filename,
)

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ============== FIXED CONFIG ==============
IMAGE_PATH    = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan/valid/hier_combined_N_Changhua_County106_modified_noise_clean_win1_y_80_x_50.png"
DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
CHECKPOINT    = "/home/railohail/sub2sup_plus/output_seg2xl_joint_full_taiwan/checkpoint_best_total.pth"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_filter_refine_output"
PRESERVE_EXISTING_OUTPUT = True
THRESHOLD     = 0.2
GEMINI_MODEL  = "gemini-3.1-pro-preview"
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"

# --- refinement-specific config ---
REFINE_CROP_PADDING = 80
REFINE_GEMINI_MAX_DIM = 1600       # downscale crop before sending to Gemini
COORD_SCALE = 1024                 # normalized coord space Gemini works in
DETR_DILATE_PX = 30                # how far the refined polygon may stray
MAX_REFINED_TO_SEED_AREA_RATIO = 1.6
MIN_REFINED_TO_SEED_IOU = 0.40
CLIP_REFINED_TO_VISIBLE_MAP = True
VISIBLE_MAP_GUARD_DILATE_PX = 32
BACKGROUND_RGB_MIN = 245
BACKGROUND_CHROMA_MAX = 12
TOWNSHIP_OVERLAY_ALPHA = 0.45
SAVE_PER_COUNTY_DEBUG = True

# --- denoise / display (same as filter-only script) ---
GEMINI_MAX_DIM = 2048
COUNTY_FILL_ALPHA = 0.40
COUNTY_OUTLINE_PX = 4
CJK_FONT_PATH = "/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf"
LABEL_FONT_SIZE = 28
COMPARISON_MAX_PANEL_WIDTH = 1600
COMPARISON_TITLE_FONT_SIZE = 36
NOISE_MIN_COMPONENT_PIXELS = 800
NOISE_MIN_COMPONENT_FRACTION_OF_LARGEST = 0.05
NOISE_DROP_EMPTY_COUNTIES = True
NOISE_MIN_COUNTY_PIXELS = 5000
NOISE_MIN_COUNTY_FRACTION_OF_LARGEST = 0.03
NON_COUNTY_CLASS_NAMES = {"noise"}
# ===========================================


# ---------- mask-cleanup helpers (adapted from test_gemini_refine.py) ----------

def fill_holes(mask):
    mask_u8 = mask.astype(np.uint8)
    padded = np.pad(mask_u8, 1, mode="constant", constant_values=0)
    flood = padded.copy()
    flood_canvas = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_canvas, (0, 0), 2)
    holes = flood[1:-1, 1:-1] == 0
    return mask | holes


def clean_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return fill_holes(closed.astype(bool))


def estimate_visible_map_mask(image_rgb, seed_mask=None):
    """True wherever the crop is part of the printed map (not blank page/sea)."""
    rgb = image_rgb.astype(np.int16)
    bright = np.min(rgb, axis=2) >= BACKGROUND_RGB_MIN
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    low_chroma = chroma <= BACKGROUND_CHROMA_MAX

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    edge_context = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1
    ) > 0

    visible = ~(bright & low_chroma & ~edge_context)
    visible = cv2.morphologyEx(
        visible.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    ).astype(bool)

    if seed_mask is not None:
        k = VISIBLE_MAP_GUARD_DILATE_PX * 2 + 1
        seed_context = cv2.dilate(
            seed_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
            iterations=1,
        ).astype(bool)
        visible |= seed_context
    return visible


def guard_refined_mask(refined_mask, seed_mask, visible_map_mask=None):
    """Constrain Gemini's polygon to a sensible neighborhood; fall back if it's wild."""
    seed_clean = clean_mask(seed_mask)
    k = DETR_DILATE_PX * 2 + 1
    allowed = cv2.dilate(
        seed_clean.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    ).astype(bool)
    if CLIP_REFINED_TO_VISIBLE_MAP and visible_map_mask is not None:
        allowed &= visible_map_mask
    clipped = clean_mask(refined_mask & allowed)

    refined_area = float(clipped.sum())
    seed_area = max(1.0, float(seed_clean.sum()))
    area_ratio = refined_area / seed_area
    refined_iou = iou(seed_clean, clipped)
    used_fallback = (
        refined_area == 0
        or area_ratio > MAX_REFINED_TO_SEED_AREA_RATIO
        or refined_iou < MIN_REFINED_TO_SEED_IOU
    )
    if used_fallback:
        clipped = seed_clean
        area_ratio = 1.0
        refined_iou = 1.0

    return clipped, {
        "used_fallback": bool(used_fallback),
        "detr_dilate_px": DETR_DILATE_PX,
        "max_area_ratio": MAX_REFINED_TO_SEED_AREA_RATIO,
        "min_iou": MIN_REFINED_TO_SEED_IOU,
        "final_area_ratio": area_ratio,
        "final_iou_vs_seed": refined_iou,
    }


def overlay_mask(img, mask, color_rgb, alpha=0.45):
    out = img.copy()
    out[mask] = (
        alpha * np.array(color_rgb, dtype=np.float32) +
        (1.0 - alpha) * out[mask].astype(np.float32)
    ).astype(np.uint8)
    return out


def parse_gemini_polygons(raw):
    text = clean_json_text(raw)
    try:
        data = json.loads(text)
        polys = data.get("refined_polygon", [])
        normalized = []
        for poly in polys or []:
            # Gemini occasionally over-nests the array.
            while (isinstance(poly, list) and len(poly) == 1
                   and isinstance(poly[0], list) and poly[0]
                   and isinstance(poly[0][0], list)):
                poly = poly[0]
            pts = []
            for pt in poly if isinstance(poly, list) else []:
                if (isinstance(pt, (list, tuple)) and len(pt) >= 2
                        and isinstance(pt[0], (int, float))
                        and isinstance(pt[1], (int, float))):
                    pts.append([float(pt[0]), float(pt[1])])
            if len(pts) >= 3:
                normalized.append(pts)
        return normalized, {"method": "json", "repaired": False}
    except json.JSONDecodeError as exc:
        pairs = [
            [float(x), float(y)]
            for x, y in re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
        ]
        if len(pairs) >= 3:
            return [pairs], {"method": "fallback_pairs", "repaired": True,
                             "json_error": str(exc)}
        raise ValueError(f"Could not parse Gemini polygon JSON: {exc}") from exc


# ---------- per-county Gemini refinement ----------

def gather_township_pieces_for_county(county_name, components, dets):
    """Look up the actual township detection masks contributing to this county."""
    pieces = []  # [{"name", "mask", "confidence", "detection_index"}]
    for comp in components:
        if not comp["kind"].startswith("township_via_dbf"):
            continue
        try:
            d = next(x for x in dets if x["index"] == comp["detection_index"])
        except StopIteration:
            continue
        pieces.append({
            "name": d["name"],
            "mask": d["mask"],
            "confidence": d["confidence"],
            "detection_index": d["index"],
        })
    return pieces


def build_township_overlay_image(crop_rgb, township_pieces, crop_offset, font):
    """Per-township translucent fill + outline + label, drawn on the crop."""
    out = crop_rgb.copy()
    cy0, cx0 = crop_offset
    H_crop, W_crop = crop_rgb.shape[:2]

    for piece in township_pieces:
        full_mask = piece["mask"]
        local = full_mask[cy0:cy0 + H_crop, cx0:cx0 + W_crop]
        if not local.any():
            continue
        color_bgr = color_for_label(piece["name"])
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        out = overlay_mask(out, local, color_rgb, alpha=TOWNSHIP_OVERLAY_ALPHA)
        bgr_view = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        contours, _ = cv2.findContours(local.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr_view, contours, -1, color_bgr, 2)
        out = cv2.cvtColor(bgr_view, cv2.COLOR_BGR2RGB)

    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    for piece in township_pieces:
        full_mask = piece["mask"]
        local = full_mask[cy0:cy0 + H_crop, cx0:cx0 + W_crop]
        if not local.any():
            continue
        contours, _ = cv2.findContours(local.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        biggest = max(contours, key=cv2.contourArea)
        M = cv2.moments(biggest)
        if M["m00"] <= 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        bbox = draw.textbbox((0, 0), piece["name"], font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0 = cx - tw // 2 - 4
        y0 = cy - th // 2 - 3
        x1 = cx + tw // 2 + 4
        y1 = cy + th // 2 + 3
        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
        draw.text((cx - tw // 2 - bbox[0], cy - th // 2 - bbox[1]),
                  piece["name"], fill=(255, 255, 255), font=font)
    return np.array(pil)


def build_edge_reference(image_rgb, seed_mask):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 45, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out = np.full((*edges.shape, 3), 255, dtype=np.uint8)
    out[edges > 0] = (0, 0, 0)
    contours, _ = cv2.findContours(seed_mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 0, 0), 2)
    return out


def refine_one_county(image_rgb, county_name, county_mask, township_pieces,
                      g_model, debug_dir=None):
    """Run a single Gemini call to refine this county's outline. Returns (refined_mask, info)."""
    H, W = image_rgb.shape[:2]
    if not county_mask.any():
        return county_mask, {"skipped": True, "reason": "empty_seed"}

    bx1, by1, bx2, by2 = mask_bbox(county_mask)
    cx1 = max(0, bx1 - REFINE_CROP_PADDING)
    cy1 = max(0, by1 - REFINE_CROP_PADDING)
    cx2 = min(W, bx2 + REFINE_CROP_PADDING)
    cy2 = min(H, by2 + REFINE_CROP_PADDING)
    crop_w, crop_h = cx2 - cx1, cy2 - cy1

    crop_rgb = image_rgb[cy1:cy2, cx1:cx2].copy()
    crop_seed = county_mask[cy1:cy2, cx1:cx2].copy()
    crop_visible = estimate_visible_map_mask(crop_rgb, crop_seed)

    # Build the three Gemini inputs (clean / county-seed / township sub-pieces).
    seed_overlay = overlay_mask(crop_rgb, crop_seed, (255, 70, 70), alpha=0.30)
    seed_contours, _ = cv2.findContours(crop_seed.astype(np.uint8),
                                        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bgr_view = cv2.cvtColor(seed_overlay, cv2.COLOR_RGB2BGR)
    cv2.drawContours(bgr_view, seed_contours, -1, (0, 0, 255), 3)
    seed_overlay = cv2.cvtColor(bgr_view, cv2.COLOR_BGR2RGB)

    label_font = _load_cjk_font(LABEL_FONT_SIZE - 4)
    township_overlay = build_township_overlay_image(
        crop_rgb, township_pieces, crop_offset=(cy1, cx1), font=label_font,
    )
    edge_ref = build_edge_reference(crop_rgb, crop_seed)

    # Down-scale the visuals before sending to Gemini.
    raw_send,    _ = resize_for_gemini(crop_rgb,         REFINE_GEMINI_MAX_DIM)
    seed_send,   _ = resize_for_gemini(seed_overlay,     REFINE_GEMINI_MAX_DIM)
    town_send,   _ = resize_for_gemini(township_overlay, REFINE_GEMINI_MAX_DIM)
    edge_send,   _ = resize_for_gemini(edge_ref,         REFINE_GEMINI_MAX_DIM)

    if debug_dir is not None:
        os.makedirs(debug_dir, exist_ok=True)
        Image.fromarray(crop_rgb).save(os.path.join(debug_dir, "01_crop_clean.png"))
        Image.fromarray(seed_overlay).save(os.path.join(debug_dir, "02_seed_overlay.png"))
        Image.fromarray(township_overlay).save(os.path.join(debug_dir, "03_township_overlay.png"))
        Image.fromarray(edge_ref).save(os.path.join(debug_dir, "04_edge_reference.png"))

    township_table = [
        {"name": p["name"], "confidence": round(p["confidence"], 3),
         "detection_index": p["detection_index"]}
        for p in township_pieces
    ]
    seed_area = int(crop_seed.sum())

    prompt_text = f"""
**GOAL**
Refine the boundary of one Taiwan COUNTY region inside this map crop.

**Target county**: {county_name}
**Crop dimensions**: {crop_w}px wide x {crop_h}px tall.

**INPUTS**
- Image 1 (clean map): the original map crop.
- Image 2 (county seed): Image 1 with the current full county mask drawn
  translucent red, with a red boundary contour. The seed is a UNION of model
  detections (one county-level + N township-level) and is approximate.
- Image 3 (township sub-pieces): Image 1 with each constituent township painted
  in a DIFFERENT translucent color and labeled with its name. Treat these as
  strong evidence about the county outline — the county MUST contain all of
  these township sub-pieces.
- Image 4 (edge reference): black = visual edges from Image 1, red = current
  seed boundary.

**Township composition of {county_name}**
{json.dumps(township_table, ensure_ascii=False)}
Seed mask area: {seed_area}px (in crop coords).

**AUTHORITY**
The clean map (Image 1) and the township sub-pieces (Image 3) are ground truth.
The red seed in Image 2 is approximate and may be off by tens of pixels.
Whenever the seed disagrees with a clearly visible boundary in Image 1, follow
the map.

**INSTRUCTIONS**
1. Identify the actual visible boundary of the county on Image 1: county
   outlines, coastlines, large rivers, county-color blocks, county-name text
   fences, the union envelope of the township sub-pieces.
2. Move the boundary as far as needed to land on real visible evidence; do not
   stay near the seed for its own sake.
3. The refined polygon MUST contain every township sub-piece from Image 3.
   Include any small gaps between adjacent townships that are still inside the
   same county.
4. Cut the polygon back where it crosses a clearly visible county border,
   coastline, large road/river, or strong color/texture boundary.
5. Do NOT expand into plain background, page margin, sea, or off-map areas.
6. Smooth obvious mask noise, but preserve real boundary wiggles you see in
   Image 1.
7. Return ONE solid outer polygon with no holes, OR a multi-polygon list only
   if the county truly has disjoint parts (e.g. offshore islands).
8. Use a dense vertex sampling: 100-250 points per polygon, more for long or
   wiggly borders. Don't down-sample to a coarse outline.

**OUTPUT**
Pixel coordinates normalized to a {COORD_SCALE} x {COORD_SCALE} scale relative
to the crop's TOP-LEFT.
Strict JSON, no commentary, no code fences:
{{ "refined_polygon": [ [[x1,y1],[x2,y2],...], ... ] }}
""".strip()

    # Call Gemini.
    api_key = os.environ.get("API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError("Missing API_KEY in .env")

    resp = g_model.generate_content([
        prompt_text,
        "Image 1 (clean map):",         Image.fromarray(raw_send),
        "Image 2 (county seed):",       Image.fromarray(seed_send),
        "Image 3 (township sub-pieces):", Image.fromarray(town_send),
        "Image 4 (edge reference):",    Image.fromarray(edge_send),
    ])
    raw = resp.text or ""
    if debug_dir is not None:
        with open(os.path.join(debug_dir, "gemini_raw_response.txt"), "w", encoding="utf-8") as f:
            f.write(raw)

    try:
        polys, parse_meta = parse_gemini_polygons(raw)
    except Exception as exc:
        return county_mask, {"skipped": True, "reason": f"parse_failed: {exc}",
                             "raw_head": raw[:200]}

    # Rasterize back to crop, then place into full image.
    refined_crop = np.zeros((crop_h, crop_w), dtype=np.uint8)
    contours_to_fill = []
    for poly in polys:
        pts = []
        for p in poly:
            if not (isinstance(p, (list, tuple)) and len(p) >= 2):
                continue
            x = int(round(p[0] / COORD_SCALE * crop_w))
            y = int(round(p[1] / COORD_SCALE * crop_h))
            pts.append([x, y])
        if len(pts) >= 3:
            contours_to_fill.append(np.array(pts, dtype=np.int32))
    if contours_to_fill:
        cv2.fillPoly(refined_crop, contours_to_fill, 1)
    refined_crop = refined_crop.astype(bool)

    # Apply guards in crop coordinates.
    refined_crop_guarded, guard_stats = guard_refined_mask(refined_crop, crop_seed, crop_visible)

    # Place back into full image space.
    refined_full = np.zeros((H, W), dtype=bool)
    refined_full[cy1:cy2, cx1:cx2] = refined_crop_guarded

    info = {
        "skipped": False,
        "n_polygons": len(polys),
        "parse": parse_meta,
        "crop_xyxy": [cx1, cy1, cx2, cy2],
        "n_township_pieces": len(township_pieces),
        "guard": guard_stats,
        "iou_seed_vs_refined": float(iou(county_mask, refined_full)),
    }
    return refined_full, info


def refine_all_counties_with_gemini(image_rgb, per_county, dets, output_dir):
    """Loop over per-county masks and refine each with Gemini."""
    if not per_county:
        return per_county, {"called": False, "reason": "no_counties"}

    api_key = os.environ.get("API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError("Missing API_KEY in .env")
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    g_model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"temperature": 0, "response_mime_type": "application/json"},
    )

    refined = {}
    per_county_meta = {}
    debug_root = os.path.join(output_dir, "refine_debug") if SAVE_PER_COUNTY_DEBUG else None
    if debug_root:
        os.makedirs(debug_root, exist_ok=True)

    for county_name, info in per_county.items():
        if county_name in NON_COUNTY_CLASS_NAMES:
            refined[county_name] = info  # carry through; main() drops these later anyway
            per_county_meta[county_name] = {"skipped": True, "reason": "non_county_class"}
            continue
        township_pieces = gather_township_pieces_for_county(
            county_name, info["components"], dets,
        )
        county_dir = (os.path.join(debug_root, safe_filename(county_name))
                      if debug_root else None)
        print(f"    [refine] {county_name} (seed area={int(info['mask'].sum())}px, "
              f"townships={len(township_pieces)})...")
        refined_mask, refine_info = refine_one_county(
            image_rgb, county_name, info["mask"], township_pieces,
            g_model, debug_dir=county_dir,
        )
        refined[county_name] = {
            "mask": refined_mask,
            "components": info["components"],
        }
        per_county_meta[county_name] = refine_info
        if not refine_info.get("skipped"):
            g = refine_info["guard"]
            print(f"      polys={refine_info['n_polygons']}  "
                  f"guard.fallback={g['used_fallback']}  "
                  f"area_ratio={g['final_area_ratio']:.2f}  "
                  f"iou_vs_seed={g['final_iou_vs_seed']:.2f}  "
                  f"iou_seed_vs_refined={refine_info['iou_seed_vs_refined']:.2f}")
        else:
            print(f"      skipped: {refine_info.get('reason')}")

    return refined, {"called": True, "model": GEMINI_MODEL,
                     "n_counties_seen": len(per_county),
                     "per_county": per_county_meta}


# -------------------------- main --------------------------

def main():
    output_dir = prepare_output_dir(OUTPUT_DIR, PRESERVE_EXISTING_OUTPUT)
    print(f"[0] Output dir: {output_dir}")

    print("[1] Building class names...")
    class_names, n_counties = build_class_names(DATASET_DIR)
    print(f"    {len(class_names)} classes ({n_counties} counties + {len(class_names) - n_counties} townships)")

    print("[2] Loading model...")
    model = load_model("joint", CHECKPOINT, len(class_names))

    print(f"[3] Loading image: {Path(IMAGE_PATH).name}")
    image = Image.open(IMAGE_PATH).convert("RGB")
    image_rgb = np.array(image)
    H, W = image_rgb.shape[:2]
    print(f"    Shape: {H}x{W}")
    Image.fromarray(image_rgb).save(os.path.join(output_dir, "01_raw_image.png"))

    print(f"[4] Running prediction (threshold={THRESHOLD})...")
    detections = model.predict(image, threshold=THRESHOLD)
    dets = collect_detections(detections, class_names, n_counties)
    n_county_d = sum(1 for d in dets if d["kind"] == "county")
    n_town_d   = sum(1 for d in dets if d["kind"] == "township")
    print(f"    {len(dets)} detections ({n_county_d} county / {n_town_d} township)")

    print("[5] Loading shapefile DBF (township -> county map)...")
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    print(f"    {len(township_to_county)} townships indexed")

    print("[6] Asking Gemini to FILTER detections from the raw image...")
    remove_set, gemini_filter_meta = filter_detections_with_gemini(image_rgb, dets, output_dir)
    print(f"    Gemini flagged {len(remove_set)} detections to remove")
    for r in gemini_filter_meta.get("removals", [])[:20]:
        try:
            d = next(x for x in dets if x["index"] == r["index"])
            print(f"      remove #{r['index']} ({d['kind']}:{d['name']}) -- {r.get('reason','')}")
        except StopIteration:
            print(f"      remove #{r['index']} (unknown index) -- {r.get('reason','')}")
    kept_indices = {d["index"] for d in dets} - remove_set
    kept_dets = [d for d in dets if d["index"] in kept_indices]
    print(f"    {len(kept_dets)} detections kept")
    Image.fromarray(draw_detection_overlay(image_rgb, kept_dets, color_by_kind=True)).save(
        os.path.join(output_dir, "03_kept_detections.png"))

    print("[7] Aggregating to per-county masks (county det + township masks via DBF)...")
    per_county, unmapped = aggregate_per_county(dets, kept_indices, township_to_county, H, W)
    print(f"    {len(per_county)} counties built")
    if unmapped:
        print(f"    {len(unmapped)} unmapped townships:")
        for u in unmapped[:10]:
            print(f"      #{u['detection_index']}  {u['name']}  ({u['reason']})")

    # Save the pre-refine view so we can compare before/after.
    pre_refine_view, _ = render_counties_only(image_rgb, per_county)
    Image.fromarray(pre_refine_view).save(os.path.join(output_dir, "04a_counties_pre_refine.png"))

    print("[8] Asking Gemini to REFINE each county's boundary (one call per county)...")
    refined_per_county, refine_meta = refine_all_counties_with_gemini(
        image_rgb, per_county, dets, output_dir,
    )

    print("[9] Loading ground-truth county masks...")
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    county_set = set(class_names[:n_counties])
    gt_county_masks, gt_status = load_ground_truth_county_masks(
        coco_ann_path, Path(IMAGE_PATH).name, county_set, township_to_county, H, W,
    )
    print(f"    GT status: {gt_status}; {len(gt_county_masks)} counties")

    print("[10] Denoising + dropping NON_COUNTY_CLASS_NAMES on refined and GT...")
    excluded_pred = sorted(set(refined_per_county.keys()) & NON_COUNTY_CLASS_NAMES)
    excluded_gt   = sorted(set(gt_county_masks.keys()) & NON_COUNTY_CLASS_NAMES)
    if excluded_pred: print(f"    excluding from predicted: {excluded_pred}")
    if excluded_gt:   print(f"    excluding from GT: {excluded_gt}")

    pred_masks_only = {n: info["mask"] for n, info in refined_per_county.items()
                       if n not in NON_COUNTY_CLASS_NAMES}
    gt_county_masks = {n: m for n, m in gt_county_masks.items()
                       if n not in NON_COUNTY_CLASS_NAMES}
    pred_clean, pred_clean_stats = denoise_county_dict(pred_masks_only, "predicted_refined")
    gt_clean, gt_clean_stats     = denoise_county_dict(gt_county_masks, "ground_truth")

    refined_per_county = {
        n: {"mask": pred_clean[n], "components": refined_per_county[n]["components"]}
        for n in pred_clean
    }
    gt_county_masks = gt_clean

    print("[11] Rendering county-only views...")
    final_view, _ = render_counties_only(image_rgb, refined_per_county)
    Image.fromarray(final_view).save(os.path.join(output_dir, "04_counties_refined.png"))

    gt_per_county = {n: {"mask": m, "components": []} for n, m in gt_county_masks.items()}
    gt_view, _ = render_counties_only(image_rgb, gt_per_county)
    Image.fromarray(gt_view).save(os.path.join(output_dir, "05_ground_truth.png"))

    masks_dir = os.path.join(output_dir, "county_masks")
    os.makedirs(masks_dir, exist_ok=True)
    for county_name, info in refined_per_county.items():
        Image.fromarray((info["mask"].astype(np.uint8) * 255)).save(
            os.path.join(masks_dir, f"{safe_filename(county_name)}.png"))

    print("[12] Composing 3-panel comparison (raw / refined / GT)...")
    comparison = compose_three_panel(
        image_rgb, final_view, gt_view,
        titles=("Raw image", "Gemini filter + refine", "Ground truth"),
    )
    Image.fromarray(comparison).save(os.path.join(output_dir, "06_comparison.png"))

    # IoU report.
    iou_per_county = {}
    common = sorted(set(refined_per_county.keys()) & set(gt_county_masks.keys()))
    for name in common:
        iou_per_county[name] = float(iou(refined_per_county[name]["mask"], gt_county_masks[name]))
    only_pred = sorted(set(refined_per_county.keys()) - set(gt_county_masks.keys()))
    only_gt   = sorted(set(gt_county_masks.keys()) - set(refined_per_county.keys()))
    if iou_per_county:
        mean_iou = float(np.mean(list(iou_per_county.values())))
        print(f"\n    Mean IoU over {len(iou_per_county)} matched counties: {mean_iou:.3f}")
        for name in common:
            print(f"      {name}: IoU={iou_per_county[name]:.3f}")
    if only_pred: print(f"    Predicted-only counties: {only_pred}")
    if only_gt:   print(f"    GT-only counties: {only_gt}")

    meta = {
        "image_path": IMAGE_PATH,
        "output_dir": output_dir,
        "image_shape_hw": [H, W],
        "threshold": THRESHOLD,
        "n_detections_total": len(dets),
        "n_detections_county": n_county_d,
        "n_detections_township": n_town_d,
        "gemini_filter": gemini_filter_meta,
        "gemini_refine": refine_meta,
        "n_kept_after_filter": len(kept_dets),
        "counties": {
            name: {
                "area_px": int(info["mask"].sum()),
                "components": info["components"],
            }
            for name, info in refined_per_county.items()
        },
        "unmapped_townships": unmapped,
        "ground_truth": {
            "status": gt_status,
            "n_counties": len(gt_county_masks),
            "iou_per_county": iou_per_county,
            "mean_iou": (float(np.mean(list(iou_per_county.values())))
                         if iou_per_county else None),
            "predicted_only_counties": only_pred,
            "gt_only_counties": only_gt,
        },
        "denoise": {
            "min_component_pixels": NOISE_MIN_COMPONENT_PIXELS,
            "min_component_fraction_of_largest": NOISE_MIN_COMPONENT_FRACTION_OF_LARGEST,
            "min_county_pixels": NOISE_MIN_COUNTY_PIXELS,
            "min_county_fraction_of_largest": NOISE_MIN_COUNTY_FRACTION_OF_LARGEST,
            "non_county_class_names": sorted(NON_COUNTY_CLASS_NAMES),
            "excluded_predicted": excluded_pred,
            "excluded_ground_truth": excluded_gt,
            "predicted": pred_clean_stats,
            "ground_truth": gt_clean_stats,
        },
        "outputs": {
            "raw_image": "01_raw_image.png",
            "all_detections_overlay": "02_all_detections.png",
            "kept_detections_overlay": "03_kept_detections.png",
            "counties_pre_refine": "04a_counties_pre_refine.png",
            "counties_refined": "04_counties_refined.png",
            "ground_truth": "05_ground_truth.png",
            "comparison": "06_comparison.png",
            "county_masks_dir": "county_masks",
            "refine_debug_dir": "refine_debug" if SAVE_PER_COUNTY_DEBUG else None,
            "gemini_filter_raw": "gemini_filter_raw_response.txt",
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
