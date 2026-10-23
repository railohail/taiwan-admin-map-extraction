"""
Fill MISSING county pixels by asking Gemini to label gap regions.

Mirror of extract_townships_gap_fill.py but at COUNTY level.

The tricky bit: for townships, gaps were trivially "inside a county but no
township claims it" -- counties bound the territory. For counties there's no
outer prediction, so the "should be SOME county" region is approximated by:

    enclosing = visible_map_mask  (where the printed Taiwan map content lives,
                                   excluding page margins / blank sea)

Gap pixels = enclosing AND NOT county_union, with candidate counties =
neighbouring county masks (those whose mask, dilated by NEIGHBOR_DILATE_PX,
touches the gap). Gaps with no nearby county are skipped.

Inputs (from a previous run of extract_counties_with_gemini_overlap_resolve.py):
  - <INPUT_DIR>/masks/counties_post/<county>.png       binary, 0/255
  - <INPUT_DIR>/masks/townships_post/<township>.png    binary, 0/255  (for context only)
  - <INPUT_DIR>/01_raw_image.png                       the raw map
  - <INPUT_DIR>/05b_counties_post_resolve.png          county visualization
  - <INPUT_DIR>/08b_townships_post_resolve.png         township visualization (optional, sent as context)

Pipeline:
  [1] load binary county masks + reference PNGs
  [2] estimate visible-map mask from the raw image (page/sea -> False)
  [3] compute gap pixels + connected components (skip tiny/huge)
  [4] candidates = neighbouring county masks
  [5] Gemini decides each gap's owner
  [6] OR the gap into the chosen county
  [7] render before/after/GT comparison + save updated masks + meta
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

from extract_township_mask_and_fit_shapefile import iou

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Extraction_v3.extract_counties_with_gemini_filter import (
    prepare_output_dir,
    color_for_label,
    resize_for_gemini,
    clean_json_text,
    _load_cjk_font,
    render_counties_only,
    safe_filename,
    compose_three_panel,
    load_ground_truth_county_masks,
    build_class_names,
    build_township_to_county_map,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    render_masks_panel,
    render_overlap_components_panel,
    render_masks_for_comparison,
    iou_report,
    denoise_components_only,
)

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ============== FIXED CONFIG ==============
INPUT_DIR     = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_overlap_resolve_output"
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_gap_fill_output"
PRESERVE_EXISTING_OUTPUT = True

DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"

# --- gap finding ---
GAP_MIN_PIXELS        = 1500   # counties are big -> skip the small jaggies, keep meaningful blanks
GAP_MAX_PIXELS        = None   # set to an int to ignore enormous gaps (whole missing county)
NEIGHBOR_DILATE_PX    = 40     # how far away a county can be to qualify as a candidate
GAP_OPEN_KERNEL_PX    = 2      # morphological OPEN before CC: kills speckle AND breaks thin
                               # bridges so two adjacent county gaps stay separate
                               # (px=2 -> 5x5 ellipse, validated strategy C)

# --- visible-map mask (treats background page / sea as "not enclosing") ---
BACKGROUND_RGB_MIN          = 245   # min RGB value at which a pixel is "bright"
BACKGROUND_CHROMA_MAX       = 12    # max R/G/B span at which a pixel is near-grey
VISIBLE_MAP_SEED_DILATE_PX  = 32    # always treat near-county pixels as visible map territory

# --- Gemini ---
GEMINI_MODEL          = "gemini-3.1-pro-preview"
GEMINI_MAX_DIM        = 2048

# --- display ---
LABEL_FONT_SIZE          = 28
OVERLAP_LABEL_FONT_SIZE  = 28
NON_COUNTY_CLASS_NAMES   = {"noise"}

# Where to find inputs inside INPUT_DIR:
COUNTY_MASKS_SUBDIR    = "masks/counties_post"
TOWNSHIP_MASKS_SUBDIR  = "masks/townships_post"
RAW_IMAGE_NAME         = "01_raw_image.png"
COUNTIES_PNG_NAME      = "05b_counties_post_resolve.png"
TOWNSHIPS_PNG_NAME     = "08b_townships_post_resolve.png"
# ===========================================


# -------------------- IO --------------------

def load_binary_masks_from_dir(dir_path):
    masks = {}
    if not os.path.isdir(dir_path):
        print(f"  [warn] masks dir not found: {dir_path}")
        return masks
    for fn in sorted(os.listdir(dir_path)):
        if not fn.lower().endswith(".png"):
            continue
        name = os.path.splitext(fn)[0]
        img = cv2.imread(os.path.join(dir_path, fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        masks[name] = (img > 127)
    return masks


# -------------------- visible-map mask --------------------

def estimate_visible_map_mask(image_rgb, seed_mask=None):
    """True wherever the printed Taiwan map content lives (not blank page/sea).

    Pure background = bright AND low-chroma AND no nearby edge.
    Anything else (including ocean if it has color/text/markings, label fences,
    etc.) is treated as map content. The county union (passed in as seed_mask)
    is always counted as visible map territory.
    """
    rgb = image_rgb.astype(np.int16)
    bright = np.min(rgb, axis=2) >= BACKGROUND_RGB_MIN
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    low_chroma = chroma <= BACKGROUND_CHROMA_MAX

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    edge_context = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    ) > 0

    visible = ~(bright & low_chroma & ~edge_context)
    visible = cv2.morphologyEx(
        visible.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    ).astype(bool)

    if seed_mask is not None and seed_mask.any():
        k = VISIBLE_MAP_SEED_DILATE_PX * 2 + 1
        seed_context = cv2.dilate(
            seed_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        ).astype(bool)
        visible |= seed_context
    return visible


# -------------------- gap detection --------------------

def find_county_gap_components(visible_mask, county_masks,
                               min_pixels, max_pixels,
                               neighbor_dilate_px, open_kernel_px):
    H, W = visible_mask.shape

    county_union = np.zeros((H, W), dtype=bool)
    for m in county_masks.values():
        county_union |= m

    gap = visible_mask & ~county_union
    if not gap.any():
        return [], county_union, visible_mask

    if open_kernel_px > 0:
        k = open_kernel_px * 2 + 1
        gap = cv2.morphologyEx(
            gap.astype(np.uint8), cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        ).astype(bool) & visible_mask

    n_labels, labels = cv2.connectedComponents(gap.astype(np.uint8))

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (neighbor_dilate_px * 2 + 1, neighbor_dilate_px * 2 + 1),
    )
    dilated = {n: cv2.dilate(m.astype(np.uint8), kernel).astype(bool)
               for n, m in county_masks.items()}

    components = []
    next_id = 1
    for cid in range(1, n_labels):
        comp = labels == cid
        area = int(comp.sum())
        if area < min_pixels:
            continue
        if max_pixels is not None and area > max_pixels:
            continue

        cand_with_px = sorted(
            ((n, int((d & comp).sum())) for n, d in dilated.items() if (d & comp).any()),
            key=lambda kv: kv[1], reverse=True,
        )
        if not cand_with_px:
            continue
        candidate_names = [n for n, _ in cand_with_px]
        candidate_neighbor_px = {n: a for n, a in cand_with_px}

        ys, xs = np.nonzero(comp)
        components.append({
            "id": next_id,
            "mask": comp,
            "candidates": candidate_names,
            "candidate_neighbor_px": candidate_neighbor_px,
            "area": area,
            "centroid_xy": [int(xs.mean()), int(ys.mean())],
            "bbox_xyxy": [int(xs.min()), int(ys.min()),
                          int(xs.max()), int(ys.max())],
        })
        next_id += 1

    return components, county_union, visible_mask


# -------------------- Gemini call --------------------

VALID_REJECT_REASONS = {"ocean", "inset_map", "off_map", "legend", "other"}


def parse_gap_decisions(raw):
    text = clean_json_text(raw)
    decisions = {}
    reject_reasons = {}
    parse_meta = {"method": "json", "n_decisions": 0}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        pattern = re.compile(
            r'"id"\s*:\s*(\d+)\s*,\s*"chosen"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|null)',
            re.DOTALL,
        )
        for m in pattern.finditer(text):
            decisions[int(m.group(1))] = m.group(2)
        parse_meta = {"method": "regex_fallback",
                      "json_error": str(exc),
                      "n_decisions": len(decisions)}
        return decisions, reject_reasons, parse_meta

    items = data.get("decisions") if isinstance(data, dict) else None
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            try:
                cid = int(it.get("id"))
            except (TypeError, ValueError):
                continue
            chosen = it.get("chosen")
            if isinstance(chosen, str) and chosen:
                decisions[cid] = chosen
            else:
                decisions[cid] = None
                rr = it.get("reject_reason")
                if isinstance(rr, str) and rr:
                    reject_reasons[cid] = rr if rr in VALID_REJECT_REASONS else f"other:{rr}"
    parse_meta["n_decisions"] = len(decisions)
    return decisions, reject_reasons, parse_meta


def resolve_county_gaps_with_gemini(raw_image, counties_panel, townships_panel,
                                    gap_components, output_dir):
    if not gap_components:
        return {}, {"called": False, "reason": "no_gaps", "n_components": 0}

    overlap_font = _load_cjk_font(OVERLAP_LABEL_FONT_SIZE)
    gaps_panel = render_overlap_components_panel(raw_image, gap_components, overlap_font)
    Image.fromarray(gaps_panel).save(os.path.join(output_dir, "02_gaps_numbered.png"))

    raw_send,       _ = resize_for_gemini(raw_image,       GEMINI_MAX_DIM)
    counties_send,  _ = resize_for_gemini(counties_panel,  GEMINI_MAX_DIM)
    townships_send, _ = resize_for_gemini(townships_panel, GEMINI_MAX_DIM)
    gaps_send,      _ = resize_for_gemini(gaps_panel,      GEMINI_MAX_DIM)

    gap_table = [
        {"id": c["id"], "candidates": c["candidates"],
         "candidate_neighbor_px": c["candidate_neighbor_px"],
         "area_px": c["area"], "centroid_xy_px": c["centroid_xy"],
         "bbox_xyxy_px": c["bbox_xyxy"]}
        for c in gap_components
    ]

    prompt_text = f"""
**ROLE**
You are filling MISSING county pixels on a Taiwan administrative map.
Some places that should belong to a county are currently BLANK (no county
mask claims them). Your job is to decide which existing neighbouring county
each blank patch belongs to.

**INPUTS**
- Image 1: the raw map (place-name text + visible administrative boundaries).
- Image 2: COUNTIES post-resolve. Each county is filled with a translucent
  color so you can see what is currently claimed. Pixels with no fill at all
  are the BLANK spots we need to fill.
- Image 3: TOWNSHIPS post-resolve (context). Townships are filled with
  translucent colors. A blank-county region that has townships inside it is
  almost certainly part of the same county that those townships belong to.
- Image 4: GAPS PANEL. Each blank region is outlined in yellow/black and
  tagged "#<id>".
- A JSON list of gaps with their candidate counties and how strongly each
  candidate touches the gap ("candidate_neighbor_px": higher means that
  county's existing mask already wraps more of the gap).

**WHEN TO REJECT (set chosen=null, fill in reject_reason)**
Filling a non-administrative blank is a WORSE error than leaving it blank.
Reject (set "chosen" to null and provide "reject_reason") whenever the gap is
NOT actually county territory:
  - "ocean"      = open water / sea (uniform blue, no county labels, no streets,
                   no land features inside). Tiny coastal slivers attached to a
                   labeled coastal county are fine to fill, but big blue water
                   bodies are NOT.
  - "inset_map"  = a smaller-scale map drawn inside the main image (often
                   outlined as a separate box / different zoom). These duplicate
                   real territory and MUST NOT be assigned to a county.
  - "off_map"    = mainland China shown for reference, or any non-Taiwan land.
  - "legend"     = legend boxes, scale bars, north arrow, title block, color key.
  - "other"      = any region with no plausible administrative meaning, or
                   where you genuinely cannot decide.

When in doubt between filling and rejecting, prefer reject.

**WHEN TO FILL**
For each remaining gap, decide which ONE county from its "candidates" list
should swallow that blank patch. Use, in order:
  1. Visible TEXT LABELS printed on the raw map at/around the gap (county
     names, district names, large place-name characters).
  2. Township labels visible inside the blank patch (Image 3): if a labeled
     township sits inside the gap, the gap belongs to that township's county.
  3. Basic Taiwan administrative geography (which counties border each other,
     where each one sits geographically).
  4. Visible map evidence: rivers, coastlines, color blocks, label fences.
  5. "candidate_neighbor_px" is a hint, NOT a rule. Higher usually wins, but
     visible text/geography overrides it.

**CONSTRAINT**
The "chosen" value MUST be either:
  - one of the strings from that gap's "candidates" list, OR
  - null (when rejecting OR when you can't decide)
"reject_reason" is REQUIRED when chosen is null, and MUST be one of:
  "ocean", "inset_map", "off_map", "legend", "other".

**OUTPUT (strict JSON, no commentary, no code fences)**
{{
  "decisions": [
    {{"id": <int>, "chosen": "<name>", "reason": "<short, grounded>"}},
    {{"id": <int>, "chosen": null, "reject_reason": "ocean", "reason": "<short>"}},
    ...
  ]
}}

**GAPS**
{json.dumps(gap_table, ensure_ascii=False, indent=2)}
""".strip()

    api_key = os.environ.get("API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or "YOUR_API_KEY" in api_key:
        raise ValueError("Missing API_KEY in .env")
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    g_model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"temperature": 0, "response_mime_type": "application/json"},
    )
    resp = g_model.generate_content([
        prompt_text,
        "Image 1 (raw map):",                Image.fromarray(raw_send),
        "Image 2 (counties post-resolve):",  Image.fromarray(counties_send),
        "Image 3 (townships post-resolve):", Image.fromarray(townships_send),
        "Image 4 (gaps panel):",             Image.fromarray(gaps_send),
    ])
    raw = resp.text or ""
    with open(os.path.join(output_dir, "gemini_gap_fill_raw_response.txt"),
              "w", encoding="utf-8") as f:
        f.write(raw)

    decisions, reject_reasons, parse_meta = parse_gap_decisions(raw)
    return decisions, reject_reasons, {
        "called": True, "model": GEMINI_MODEL,
        "n_components": len(gap_components),
        "parse": parse_meta,
        "decisions": decisions,
        "reject_reasons": reject_reasons,
    }


def apply_gap_decisions(county_masks, gap_components, decisions, reject_reasons):
    updated = {n: m.copy() for n, m in county_masks.items()}
    applied = []
    skipped = []
    for c in gap_components:
        cid = c["id"]
        chosen = decisions.get(cid)
        if not chosen or chosen not in updated:
            skipped.append({
                "id": cid,
                "chosen": chosen,
                "reject_reason": reject_reasons.get(cid),
                "candidates": c["candidates"],
                "area": c["area"],
            })
            continue
        updated[chosen] |= c["mask"]
        applied.append({"id": cid, "chosen": chosen, "area": c["area"]})
    return updated, applied, skipped


# -------------------- main --------------------

def main():
    output_dir = prepare_output_dir(OUTPUT_DIR, PRESERVE_EXISTING_OUTPUT)
    print(f"[0] Output dir: {output_dir}")

    print(f"[1] Loading inputs from: {INPUT_DIR}")
    county_masks_dir   = os.path.join(INPUT_DIR, COUNTY_MASKS_SUBDIR)
    township_masks_dir = os.path.join(INPUT_DIR, TOWNSHIP_MASKS_SUBDIR)
    raw_path           = os.path.join(INPUT_DIR, RAW_IMAGE_NAME)
    counties_png_path  = os.path.join(INPUT_DIR, COUNTIES_PNG_NAME)
    townships_png_path = os.path.join(INPUT_DIR, TOWNSHIPS_PNG_NAME)

    county_masks_raw   = load_binary_masks_from_dir(county_masks_dir)
    township_masks     = load_binary_masks_from_dir(township_masks_dir)
    county_masks       = {n: m for n, m in county_masks_raw.items()
                          if n not in NON_COUNTY_CLASS_NAMES}
    print(f"    counties: {len(county_masks)} (excluded {sorted(NON_COUNTY_CLASS_NAMES)})")
    print(f"    townships: {len(township_masks)}")

    raw_image = cv2.cvtColor(cv2.imread(raw_path), cv2.COLOR_BGR2RGB)
    counties_panel = cv2.cvtColor(cv2.imread(counties_png_path), cv2.COLOR_BGR2RGB)
    townships_panel = cv2.cvtColor(cv2.imread(townships_png_path), cv2.COLOR_BGR2RGB)
    H, W = raw_image.shape[:2]
    print(f"    raw image: {H}x{W}")

    county_union_pre = np.zeros((H, W), dtype=bool)
    for m in county_masks.values():
        county_union_pre |= m

    print("[2] Estimating visible-map mask...")
    visible = estimate_visible_map_mask(raw_image, seed_mask=county_union_pre)
    Image.fromarray(visible.astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_visible_map_mask.png"))
    print(f"    visible map covers {int(visible.sum())}px / {H * W}px "
          f"({visible.sum() / (H * W) * 100:.1f}%)")

    print("[3] Finding county gap components (visible-but-no-county)...")
    gap_components, _, _ = find_county_gap_components(
        visible, county_masks,
        min_pixels=GAP_MIN_PIXELS, max_pixels=GAP_MAX_PIXELS,
        neighbor_dilate_px=NEIGHBOR_DILATE_PX, open_kernel_px=GAP_OPEN_KERNEL_PX,
    )
    print(f"    {len(gap_components)} gap region(s) "
          f">= {GAP_MIN_PIXELS}px with at least one neighbouring county")
    for c in gap_components:
        print(f"      #{c['id']}  area={c['area']}  candidates={c['candidates'][:4]}"
              f"{'...' if len(c['candidates']) > 4 else ''}")

    gap_union = visible & ~county_union_pre
    Image.fromarray(gap_union.astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_gap_union_full.png"))

    print("[4] Asking Gemini to fill each gap...")
    decisions, reject_reasons, gemini_meta = resolve_county_gaps_with_gemini(
        raw_image, counties_panel, townships_panel,
        gap_components, output_dir,
    )
    for cid in sorted(decisions):
        chosen = decisions[cid]
        if chosen is None:
            rr = reject_reasons.get(cid, "no_reason")
            print(f"      #{cid} -> (null, reject_reason={rr})")
        else:
            print(f"      #{cid} -> {chosen}")

    print("[5] Applying gap fills...")
    county_masks_post, applied, skipped = apply_gap_decisions(
        county_masks, gap_components, decisions, reject_reasons,
    )
    n_rejected = sum(1 for s in skipped if s.get("reject_reason"))
    print(f"    applied {len(applied)} fills, "
          f"rejected {n_rejected} (ocean/inset/off_map/legend/other), "
          f"unparsed {len(skipped) - n_rejected}")
    for s in skipped[:10]:
        print(f"      skip #{s['id']} area={s['area']} "
              f"chosen={s['chosen']!r} reject_reason={s.get('reject_reason')!r} "
              f"candidates={s['candidates'][:3]}")

    print("[6] Denoising (component-only on both pre and post)...")
    county_pre_clean,  _ = denoise_components_only(county_masks,      "county_pre")
    county_post_clean, _ = denoise_components_only(county_masks_post, "county_post")

    print("[7] Rendering panels + comparison...")
    pre_view  = render_masks_for_comparison(raw_image, county_pre_clean)
    post_view = render_masks_for_comparison(raw_image, county_post_clean)
    Image.fromarray(pre_view).save( os.path.join(output_dir, "03a_counties_before_fill.png"))
    Image.fromarray(post_view).save(os.path.join(output_dir, "03b_counties_after_fill.png"))

    print("[8] Loading county ground truth + computing IoU report...")
    upstream_meta_path = os.path.join(INPUT_DIR, "meta.json")
    image_filename = None
    if os.path.exists(upstream_meta_path):
        with open(upstream_meta_path) as f:
            up = json.load(f)
        image_filename = os.path.basename(up.get("image_path", ""))
    if not image_filename:
        print("    [warn] could not derive image filename; skipping GT IoU")
        gt_county_masks, gt_status = {}, "missing_upstream_meta"
    else:
        class_names, n_counties = build_class_names(DATASET_DIR)
        county_set = set(class_names[:n_counties])
        township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
        coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
        gt_county_masks, gt_status = load_ground_truth_county_masks(
            coco_ann_path, image_filename, county_set, township_to_county, H, W,
        )
        gt_county_masks = {n: m for n, m in gt_county_masks.items()
                           if n not in NON_COUNTY_CLASS_NAMES}
    print(f"    GT status: {gt_status}; {len(gt_county_masks)} counties")

    if gt_county_masks:
        gt_view = render_masks_for_comparison(raw_image, gt_county_masks)
        Image.fromarray(gt_view).save(os.path.join(output_dir, "03c_counties_gt.png"))
        Image.fromarray(compose_three_panel(
            pre_view, post_view, gt_view,
            titles=("Counties: before gap-fill",
                    "Counties: after Gemini gap-fill",
                    "Counties: ground truth"),
        )).save(os.path.join(output_dir, "04_comparison_counties.png"))

        county_iou = iou_report(county_pre_clean, county_post_clean,
                                gt_county_masks, "counties gap-fill")
    else:
        county_iou = None

    masks_out = os.path.join(output_dir, "masks_counties_filled")
    os.makedirs(masks_out, exist_ok=True)
    for name, m in county_masks_post.items():
        Image.fromarray((m.astype(np.uint8) * 255)).save(
            os.path.join(masks_out, f"{safe_filename(name)}.png"))

    meta = {
        "input_dir": INPUT_DIR,
        "output_dir": output_dir,
        "image_shape_hw": [H, W],
        "image_filename": image_filename,
        "config": {
            "GAP_MIN_PIXELS": GAP_MIN_PIXELS,
            "GAP_MAX_PIXELS": GAP_MAX_PIXELS,
            "NEIGHBOR_DILATE_PX": NEIGHBOR_DILATE_PX,
            "GAP_OPEN_KERNEL_PX": GAP_OPEN_KERNEL_PX,
            "BACKGROUND_RGB_MIN": BACKGROUND_RGB_MIN,
            "BACKGROUND_CHROMA_MAX": BACKGROUND_CHROMA_MAX,
            "VISIBLE_MAP_SEED_DILATE_PX": VISIBLE_MAP_SEED_DILATE_PX,
            "GEMINI_MODEL": GEMINI_MODEL,
            "NON_COUNTY_CLASS_NAMES": sorted(NON_COUNTY_CLASS_NAMES),
        },
        "gap_components": [
            {"id": c["id"], "candidates": c["candidates"],
             "candidate_neighbor_px": c["candidate_neighbor_px"],
             "area": c["area"], "centroid_xy": c["centroid_xy"],
             "bbox_xyxy": c["bbox_xyxy"]}
            for c in gap_components
        ],
        "gemini_gap_fill": gemini_meta,
        "applied_fills": applied,
        "skipped_fills": skipped,
        "ground_truth_status": gt_status,
        "county_iou_vs_gt": county_iou,
        "outputs": {
            "visible_map_mask":   "01_visible_map_mask.png",
            "gap_union_full":     "01_gap_union_full.png",
            "gaps_numbered":      "02_gaps_numbered.png",
            "counties_before":    "03a_counties_before_fill.png",
            "counties_after":     "03b_counties_after_fill.png",
            "counties_gt":        "03c_counties_gt.png" if gt_county_masks else None,
            "comparison":         "04_comparison_counties.png" if gt_county_masks else None,
            "raw_response":       "gemini_gap_fill_raw_response.txt",
            "masks_filled_dir":   "masks_counties_filled",
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
