"""
Fill in MISSING township pixels by asking Gemini to label gap regions.

Why:
  After overlap resolution, every pixel inside a county should belong to one
  township. In practice, lots of pixels inside a county are NOT covered by any
  township mask (the model missed them). Those are "gaps". Each gap is almost
  always part of a township that already exists nearby - the model just stopped
  short. So we don't need to draw new boundaries, we just need to decide:
  "which neighbouring township owns this blank patch?"

Inputs (from a previous run of extract_counties_with_gemini_overlap_resolve.py):
  - <INPUT_DIR>/masks/counties_post/<county>.png       binary, 0/255
  - <INPUT_DIR>/masks/townships_post/<township>.png    binary, 0/255
  - <INPUT_DIR>/01_raw_image.png                       the raw map
  - <INPUT_DIR>/05b_counties_post_resolve.png          county visualization
  - <INPUT_DIR>/08b_townships_post_resolve.png         township visualization

Pipeline:
  [1] load binary masks + the 3 reference PNGs
  [2] union of all county masks vs union of all township masks -> raw gap pixels
  [3] connected components on those gap pixels (skip tiny / huge ones)
  [4] for each gap, candidate townships = those whose mask, dilated by
      NEIGHBOR_DILATE_PX, touches the gap
  [5] send Gemini 4 images (raw / counties / townships / gaps-numbered) +
      a JSON list of gaps and their candidates
  [6] apply: union the gap pixels into the chosen township mask
  [7] save updated township masks + a new "townships_after_fill" panel +
      a 3-panel comparison (before-fill / after-fill / GT) + meta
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
# Reuse the township GT loader from the overlap-resolve script.
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
    render_masks_panel,
    render_overlap_components_panel,
    render_masks_for_comparison,
    iou_report,
    denoise_components_only,
)

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ============== FIXED CONFIG ==============
# Where the previous overlap-resolve run wrote its outputs:
INPUT_DIR     = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_overlap_resolve_output"
# Where this script writes its outputs (own sibling directory):
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/township_gap_fill_output"
PRESERVE_EXISTING_OUTPUT = True

# These point at the same dataset / shapefile as the upstream script, used
# only to compute the ground-truth IoU comparison.
DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"

# --- gap finding ---
GAP_MIN_PIXELS        = 400    # ignore tiny holes (model jaggies)
GAP_MAX_PIXELS        = None   # set an int to skip huge gaps (whole missing township); None = unlimited
NEIGHBOR_DILATE_PX    = 25     # candidate townships = those whose mask, dilated by this, touches the gap
GAP_OPEN_KERNEL_PX    = 2      # morphological OPEN before CC: kills speckle AND breaks thin
                               # bridges so two adjacent township gaps stay separate
                               # (px=2 -> 5x5 ellipse, validated strategy C)
# If True, augment candidates with ALL townships of the county containing the
# gap (looked up via the shapefile DBF). Lets Gemini pick a township that has
# no detected mask at all, when the visible map label clearly identifies it.
EXPAND_CANDIDATES_WITH_COUNTY_TOWNSHIPS = True
# Cap on extended candidates per gap. The largest Taiwan county is 新北市 with
# 29 townships, so 40 is enough to never truncate. Set 0 to disable the cap.
MAX_EXTRA_CANDIDATES_PER_GAP = 40

# --- Gemini ---
GEMINI_MODEL          = "gemini-3.1-pro-preview"
GEMINI_MAX_DIM        = 2048

# --- display ---
LABEL_FONT_SIZE          = 28
OVERLAP_LABEL_FONT_SIZE  = 28
NON_COUNTY_CLASS_NAMES   = {"noise"}

# Where to find the inputs inside INPUT_DIR:
COUNTY_MASKS_SUBDIR    = "masks/counties_post"
TOWNSHIP_MASKS_SUBDIR  = "masks/townships_post"
RAW_IMAGE_NAME         = "01_raw_image.png"
COUNTIES_PNG_NAME      = "05b_counties_post_resolve.png"
TOWNSHIPS_PNG_NAME     = "08b_townships_post_resolve.png"
# ===========================================


# -------------------- IO --------------------

def load_binary_masks_from_dir(dir_path):
    """Read every <name>.png in dir as bool mask. Returns {name: bool[H,W]}."""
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


# -------------------- gap detection --------------------

def find_gap_components(county_union, township_masks, min_pixels, max_pixels,
                       neighbor_dilate_px, open_kernel_px):
    """Gap pixels = inside any county but not in any township.

    Returns [{id, mask, candidates (neighboring township names), area,
              centroid_xy, bbox_xyxy, county_overlap_areas (per-county px count)}].
    """
    H, W = county_union.shape

    township_union = np.zeros((H, W), dtype=bool)
    for m in township_masks.values():
        township_union |= m

    gap = county_union & ~township_union
    if not gap.any():
        return [], township_union

    if open_kernel_px > 0:
        k = open_kernel_px * 2 + 1
        gap = cv2.morphologyEx(
            gap.astype(np.uint8), cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        ).astype(bool) & county_union

    n_labels, labels = cv2.connectedComponents(gap.astype(np.uint8))

    # Precompute dilated township masks for candidate lookup.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (neighbor_dilate_px * 2 + 1, neighbor_dilate_px * 2 + 1),
    )
    dilated_townships = {
        n: cv2.dilate(m.astype(np.uint8), kernel).astype(bool)
        for n, m in township_masks.items()
    }

    components = []
    next_id = 1
    for cid in range(1, n_labels):
        comp = labels == cid
        area = int(comp.sum())
        if area < min_pixels:
            continue
        if max_pixels is not None and area > max_pixels:
            continue

        candidates = sorted(
            (n, int((dt & comp).sum()))
            for n, dt in dilated_townships.items()
            if (dt & comp).any()
        )
        # Rank candidates by how much of the gap their dilated mask touches.
        candidates.sort(key=lambda kv: kv[1], reverse=True)
        candidate_names = [n for n, _ in candidates]
        candidate_neighbor_px = {n: a for n, a in candidates}

        if not candidate_names:
            # Gap has no nearby townships at all -- skip; user can rerun with
            # bigger NEIGHBOR_DILATE_PX or accept it as truly orphan.
            continue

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

    return components, township_union


# -------------------- candidate expansion via containing county --------------------

def expand_candidates_via_containing_county(components, county_masks,
                                            county_to_townships, max_extra):
    """For each gap, find the county containing it (max mask overlap) and add
    that county's full township list (minus already-in-candidates) as
    'extended_candidates'. Sets:
        c["containing_county"]        - name or None
        c["containing_county_overlap_px"]
        c["extended_candidates"]      - sorted list of township names
        c["all_candidates"]           - candidates + extended_candidates (dedup)
    """
    for c in components:
        comp = c["mask"]
        overlap = {cn: int((cm & comp).sum())
                   for cn, cm in county_masks.items()
                   if (cm & comp).any()}
        if not overlap:
            c["containing_county"] = None
            c["containing_county_overlap_px"] = 0
            c["extended_candidates"] = []
            c["all_candidates"] = list(c["candidates"])
            continue
        dom = max(overlap, key=overlap.get)
        c["containing_county"] = dom
        c["containing_county_overlap_px"] = overlap[dom]

        already = set(c["candidates"])
        extras = [t for t in county_to_townships.get(dom, []) if t not in already]
        if max_extra and len(extras) > max_extra:
            extras = sorted(extras)[:max_extra]
        c["extended_candidates"] = sorted(extras)
        c["all_candidates"] = list(c["candidates"]) + c["extended_candidates"]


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
            cid = int(m.group(1))
            decisions[cid] = m.group(2)  # may be None for null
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


def resolve_gaps_with_gemini(raw_image_rgb, counties_panel_rgb, townships_panel_rgb,
                             gap_components, township_masks, output_dir):
    if not gap_components:
        return {}, {"called": False, "reason": "no_gaps", "n_components": 0}

    overlap_font = _load_cjk_font(OVERLAP_LABEL_FONT_SIZE)
    gaps_panel = render_overlap_components_panel(raw_image_rgb, gap_components, overlap_font)
    Image.fromarray(gaps_panel).save(os.path.join(output_dir, "02_gaps_numbered.png"))

    raw_send,       _ = resize_for_gemini(raw_image_rgb,       GEMINI_MAX_DIM)
    counties_send,  _ = resize_for_gemini(counties_panel_rgb,  GEMINI_MAX_DIM)
    townships_send, _ = resize_for_gemini(townships_panel_rgb, GEMINI_MAX_DIM)
    gaps_send,      _ = resize_for_gemini(gaps_panel,          GEMINI_MAX_DIM)

    gap_table = [
        {
            "id": c["id"],
            "neighbor_candidates": c["candidates"],
            "neighbor_candidate_px": c["candidate_neighbor_px"],
            "extended_candidates_in_same_county": c.get("extended_candidates", []),
            "containing_county": c.get("containing_county"),
            "area_px": c["area"],
            "centroid_xy_px": c["centroid_xy"],
            "bbox_xyxy_px": c["bbox_xyxy"],
        }
        for c in gap_components
    ]

    prompt_text = f"""
**ROLE**
You are filling MISSING township pixels on a Taiwan administrative map.
Some places that should be a township are currently blank. Your job is to
decide which township each blank patch belongs to.

**INPUTS**
- Image 1: the raw map (ground-truth visuals; place-name text is here).
- Image 2: COUNTIES post-resolve. Each county is filled with a translucent
  color so you can see which county owns which area.
- Image 3: TOWNSHIPS post-resolve. Townships are filled with translucent
  colors and labeled. Many spots inside a county are BLANK (no township
  filled). Those blanks are the targets to fill.
- Image 4: GAPS PANEL. Each blank region inside a county is outlined in
  yellow/black and tagged "#<id>".
- A JSON list of gaps with TWO candidate pools per gap:
  - "neighbor_candidates": townships whose detected mask already touches the
    gap. "neighbor_candidate_px" tells you how strongly each one touches it.
  - "extended_candidates_in_same_county": every other township of the county
    that contains the gap (from a Taiwan shapefile). These have NO detected
    mask nearby for this image, but they ARE valid townships of the
    "containing_county". Use them when a visible label inside the blank
    clearly identifies one of them.

**TASK**
For each gap, pick ONE township by name. Use, in priority order:
  1. Visible TEXT LABELS inside or right next to the blank patch on the raw
     map (Image 1). The printed label is the single strongest signal. If a
     label clearly names a township, pick that township even if it's only in
     "extended_candidates_in_same_county" (i.e. has no detected mask nearby).
  2. Basic Taiwan administrative geography: which townships are inside
     "containing_county", which border each other, which sits on which side
     of a river / road / coastline.
  3. Visible map evidence: rivers, coastlines, color-block boundaries, road
     lines, county borders.
  4. "neighbor_candidate_px" is a hint, NOT a rule. Higher usually wins among
     neighbor_candidates, but visible text/geography overrides it AND can
     promote an extended candidate over any neighbor.

**WHEN TO REJECT (set chosen=null, fill in reject_reason)**
Filling a non-administrative blank is a WORSE error than leaving it blank.
Reject (chosen=null + reject_reason) whenever the gap is NOT actually
township territory:
  - "ocean"      = open water / sea
  - "inset_map"  = a smaller-scale map inside the main image
  - "off_map"    = non-Taiwan land shown for reference
  - "legend"     = legend boxes, scale bars, north arrow, title block
  - "other"      = genuinely undecidable or no plausible meaning

**CONSTRAINT**
The "chosen" value MUST be one of:
  - a name from this gap's "neighbor_candidates" list, OR
  - a name from this gap's "extended_candidates_in_same_county" list, OR
  - null (when rejecting)
"reject_reason" is REQUIRED when chosen is null and MUST be one of:
  "ocean", "inset_map", "off_map", "legend", "other".

**OUTPUT (strict JSON, no commentary, no code fences)**
{{
  "decisions": [
    {{"id": <int>, "chosen": "<name>", "from": "neighbor|extended", "reason": "<short>"}},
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


def apply_gap_decisions(township_masks, gap_components, decisions, reject_reasons):
    """For each gap, OR its pixels into the decided township.
    `chosen` may be:
      - an existing township name (in township_masks)        -> OR into existing
      - an extended-candidate township name (not in masks)   -> create new mask
      - None / a name not in either pool                     -> skip
    """
    updated = {n: m.copy() for n, m in township_masks.items()}
    applied = []
    skipped = []
    created_new = []
    for c in gap_components:
        cid = c["id"]
        chosen = decisions.get(cid)
        allowed_pool = set(c["candidates"]) | set(c.get("extended_candidates", []))
        if not chosen:
            skipped.append({"id": cid, "chosen": None,
                            "reject_reason": reject_reasons.get(cid),
                            "area": c["area"],
                            "candidates": c["candidates"],
                            "extended_candidates": c.get("extended_candidates", [])})
            continue
        if chosen not in allowed_pool:
            skipped.append({"id": cid, "chosen": chosen,
                            "reject_reason": "out_of_pool",
                            "area": c["area"],
                            "candidates": c["candidates"],
                            "extended_candidates": c.get("extended_candidates", [])})
            continue
        if chosen not in updated:
            updated[chosen] = np.zeros_like(c["mask"], dtype=bool)
            created_new.append(chosen)
        updated[chosen] |= c["mask"]
        applied.append({
            "id": cid, "chosen": chosen, "area": c["area"],
            "from": "neighbor" if chosen in c["candidates"] else "extended",
            "containing_county": c.get("containing_county"),
        })
    return updated, applied, skipped, created_new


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

    county_masks   = load_binary_masks_from_dir(county_masks_dir)
    township_masks_pre = load_binary_masks_from_dir(township_masks_dir)
    print(f"    counties:  {len(county_masks)} masks ({sorted(county_masks)[:6]}{'...' if len(county_masks) > 6 else ''})")
    print(f"    townships: {len(township_masks_pre)} masks")

    raw_image = cv2.cvtColor(cv2.imread(raw_path), cv2.COLOR_BGR2RGB)
    counties_panel = cv2.cvtColor(cv2.imread(counties_png_path), cv2.COLOR_BGR2RGB)
    townships_panel = cv2.cvtColor(cv2.imread(townships_png_path), cv2.COLOR_BGR2RGB)
    H, W = raw_image.shape[:2]
    print(f"    raw image: {H}x{W}")

    # Drop "noise" / non-county classes from county union.
    county_masks_filtered = {n: m for n, m in county_masks.items()
                             if n not in NON_COUNTY_CLASS_NAMES}
    county_union = np.zeros((H, W), dtype=bool)
    for m in county_masks_filtered.values():
        county_union |= m

    print(f"[2] Finding gap components (inside-county-but-no-township)...")
    gap_components, township_union_pre = find_gap_components(
        county_union, township_masks_pre,
        min_pixels=GAP_MIN_PIXELS,
        max_pixels=GAP_MAX_PIXELS,
        neighbor_dilate_px=NEIGHBOR_DILATE_PX,
        open_kernel_px=GAP_OPEN_KERNEL_PX,
    )

    if EXPAND_CANDIDATES_WITH_COUNTY_TOWNSHIPS:
        township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
        county_to_townships = {}
        for town, counties in township_to_county.items():
            for cn in counties:
                county_to_townships.setdefault(cn, set()).add(town)
        county_to_townships = {k: sorted(v) for k, v in county_to_townships.items()}
        expand_candidates_via_containing_county(
            gap_components, county_masks, county_to_townships,
            max_extra=MAX_EXTRA_CANDIDATES_PER_GAP,
        )
    else:
        for c in gap_components:
            c["containing_county"] = None
            c["containing_county_overlap_px"] = 0
            c["extended_candidates"] = []
            c["all_candidates"] = list(c["candidates"])

    print(f"    {len(gap_components)} gap region(s) >= {GAP_MIN_PIXELS}px")
    for c in gap_components:
        nbr = c["candidates"][:4]
        ext = c.get("extended_candidates", [])[:4]
        print(f"      #{c['id']}  area={c['area']}  county={c.get('containing_county')}  "
              f"neighbor={nbr}{'...' if len(c['candidates']) > 4 else ''}  "
              f"extended(+{len(c.get('extended_candidates', []))})={ext}{'...' if len(c.get('extended_candidates', [])) > 4 else ''}")

    # Save quick stats image.
    Image.fromarray(township_union_pre.astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_township_union_pre.png"))
    gap_only_full = county_union & ~township_union_pre
    Image.fromarray(gap_only_full.astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_gap_union_full.png"))

    print("[3] Asking Gemini to fill each gap...")
    decisions, reject_reasons, gemini_meta = resolve_gaps_with_gemini(
        raw_image, counties_panel, townships_panel,
        gap_components, township_masks_pre, output_dir,
    )
    for cid in sorted(decisions):
        chosen = decisions[cid]
        if chosen is None:
            rr = reject_reasons.get(cid, "no_reason")
            print(f"      #{cid} -> (null, reject_reason={rr})")
        else:
            print(f"      #{cid} -> {chosen}")

    print("[4] Applying gap fills...")
    township_masks_post, applied, skipped, created_new = apply_gap_decisions(
        township_masks_pre, gap_components, decisions, reject_reasons,
    )
    n_extended = sum(1 for a in applied if a.get("from") == "extended")
    n_rejected = sum(1 for s in skipped if s.get("reject_reason"))
    n_out_of_pool = sum(1 for s in skipped if s.get("reject_reason") == "out_of_pool")
    print(f"    applied {len(applied)} ({n_extended} from extended pool / new mask), "
          f"rejected {n_rejected - n_out_of_pool} (ocean/inset/...), "
          f"out_of_pool {n_out_of_pool}")
    if created_new:
        print(f"    created NEW township masks: {created_new}")
    for s in skipped[:10]:
        print(f"      skip #{s['id']} area={s['area']} chosen={s['chosen']!r} "
              f"reject_reason={s.get('reject_reason')!r}")

    # Stage-1 denoise on both so small dust doesn't differ between pre and post.
    print("[5] Denoising (component-only on both pre and post)...")
    township_pre_clean,  _ = denoise_components_only(township_masks_pre,  "township_pre")
    township_post_clean, _ = denoise_components_only(township_masks_post, "township_post")

    print("[6] Rendering panels + comparison...")
    pre_view  = render_masks_for_comparison(raw_image, township_pre_clean)
    post_view = render_masks_for_comparison(raw_image, township_post_clean)
    Image.fromarray(pre_view).save( os.path.join(output_dir, "03a_townships_before_fill.png"))
    Image.fromarray(post_view).save(os.path.join(output_dir, "03b_townships_after_fill.png"))

    # Ground truth (so we can see if filling improves IoU).
    print("[7] Loading township ground truth + computing IoU report...")
    # We need the original image filename to find the GT image_id in COCO.
    # The cleanest source is the upstream meta.json's "image_path".
    upstream_meta_path = os.path.join(INPUT_DIR, "meta.json")
    image_filename = None
    if os.path.exists(upstream_meta_path):
        with open(upstream_meta_path) as f:
            up = json.load(f)
        image_filename = os.path.basename(up.get("image_path", ""))
    if not image_filename:
        print("    [warn] could not derive image filename from upstream meta.json; skipping GT IoU")
        gt_township_masks, gt_status = {}, "missing_upstream_meta"
    else:
        class_names, n_counties = build_class_names(DATASET_DIR)
        township_set = set(class_names[n_counties:])
        coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
        gt_township_masks, gt_status = load_ground_truth_township_masks(
            coco_ann_path, image_filename, township_set, H, W,
        )
    print(f"    GT status: {gt_status}; {len(gt_township_masks)} townships")

    if gt_township_masks:
        gt_view = render_masks_for_comparison(raw_image, gt_township_masks)
        Image.fromarray(gt_view).save(os.path.join(output_dir, "03c_townships_gt.png"))
        Image.fromarray(compose_three_panel(
            pre_view, post_view, gt_view,
            titles=("Townships: before gap-fill",
                    "Townships: after Gemini gap-fill",
                    "Townships: ground truth"),
        )).save(os.path.join(output_dir, "04_comparison_townships.png"))

        township_iou = iou_report(township_pre_clean, township_post_clean,
                                  gt_township_masks, "townships gap-fill")
    else:
        township_iou = None

    # Save updated township masks.
    masks_out = os.path.join(output_dir, "masks_townships_filled")
    os.makedirs(masks_out, exist_ok=True)
    for name, m in township_masks_post.items():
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
            "GEMINI_MODEL": GEMINI_MODEL,
            "NON_COUNTY_CLASS_NAMES": sorted(NON_COUNTY_CLASS_NAMES),
        },
        "gap_components": [
            {"id": c["id"],
             "candidates": c["candidates"],
             "candidate_neighbor_px": c["candidate_neighbor_px"],
             "extended_candidates": c.get("extended_candidates", []),
             "containing_county": c.get("containing_county"),
             "containing_county_overlap_px": c.get("containing_county_overlap_px"),
             "area": c["area"], "centroid_xy": c["centroid_xy"],
             "bbox_xyxy": c["bbox_xyxy"]}
            for c in gap_components
        ],
        "gemini_gap_fill": gemini_meta,
        "applied_fills": applied,
        "skipped_fills": skipped,
        "created_new_township_masks": created_new,
        "ground_truth_status": gt_status if 'gt_status' in dir() else None,
        "township_iou_vs_gt": township_iou,
        "outputs": {
            "township_union_pre": "01_township_union_pre.png",
            "gap_union_full":     "01_gap_union_full.png",
            "gaps_numbered":      "02_gaps_numbered.png",
            "townships_before":   "03a_townships_before_fill.png",
            "townships_after":    "03b_townships_after_fill.png",
            "townships_gt":       "03c_townships_gt.png" if gt_township_masks else None,
            "comparison":         "04_comparison_townships.png" if gt_township_masks else None,
            "raw_response":       "gemini_gap_fill_raw_response.txt",
            "masks_filled_dir":   "masks_townships_filled",
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
