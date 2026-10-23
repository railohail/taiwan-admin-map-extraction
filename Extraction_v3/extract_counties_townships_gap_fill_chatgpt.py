"""
Combined COUNTY + TOWNSHIP gap-fill, ChatGPT (Azure OpenAI) variant.

This merges Extraction_v1/extract_counties_gap_fill.py and
Extraction_v1/extract_townships_gap_fill.py into one ChatGPT-backed pipeline.

Order of operations:
  PHASE A - COUNTY gap fill
    1. Estimate the visible-map region (drop blank page / sea).
    2. Find blank patches inside the visible-map region not claimed by any
       county. Skip tiny / huge ones. Candidate counties = those whose mask,
       dilated by COUNTY_GAP_NEIGHBOR_DILATE_PX, touches the gap.
    3. Ask ChatGPT which county owns each blank patch (or reject it).
    4. Union the gap pixels into the chosen county mask.

  PHASE B - TOWNSHIP gap fill (uses PHASE A's filled county union as the
            enclosing region, so newly-claimed county pixels become legitimate
            township-gap territory)
    5. Find blank patches inside the *updated* county union not claimed by any
       township. Skip tiny / huge ones. Neighbor candidates from dilated
       township masks; extended candidates from the shapefile-DBF township list
       of the containing county (so ChatGPT can pick a township that has no
       detected mask at all).
    6. Ask ChatGPT which township owns each blank patch (or reject it).
    7. Union the gap pixels into the chosen township mask (creating a new mask
       if it's an extended-pool pick).

Inputs (from a previous run of
extract_counties_with_chatgpt_overlap_resolve.py):
  - <INPUT_DIR>/masks/counties_post/<county>.png       binary, 0/255
  - <INPUT_DIR>/masks/townships_post/<township>.png    binary, 0/255
  - <INPUT_DIR>/01_raw_image.png                       the raw map
  - <INPUT_DIR>/05b_counties_post_resolve.png          county visualization
  - <INPUT_DIR>/08b_townships_post_resolve.png         township visualization
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

SUB2SUP = "/home/railohail/sub2sup_plus"
sys.path.insert(0, os.path.join(SUB2SUP, "src"))
sys.path.insert(0, os.path.join(SUB2SUP, "scripts"))

from extract_township_mask_and_fit_shapefile import iou  # noqa: F401

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from Extraction_v3.extract_counties_with_gemini_filter import (
    prepare_output_dir,
    resize_for_gemini as resize_for_vlm,
    clean_json_text,
    _load_cjk_font,
    safe_filename,
    compose_three_panel,
    load_ground_truth_county_masks,
    build_class_names,
    build_township_to_county_map,
)
from Extraction_v3.extract_counties_with_chatgpt_overlap_resolve import (
    load_ground_truth_township_masks,
    render_overlap_components_panel,
    render_masks_for_comparison,
    iou_report,
    denoise_components_only,
)
from Extraction_v3.extract_counties_with_chatgpt_filter_and_refine import (
    image_to_data_url,
    _build_client,
)

_LOCAL_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env.chatgpt")
load_dotenv(_LOCAL_ENV, override=True)

# ============== FIXED CONFIG ==============
INPUT_DIR     = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_overlap_resolve_output_chatgpt"
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_township_gap_fill_output_chatgpt"
PRESERVE_EXISTING_OUTPUT = True

DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"

# --- PHASE A: county gap finding ---
COUNTY_GAP_MIN_PIXELS         = 1500   # counties are big -> skip jaggies
COUNTY_GAP_MAX_PIXELS         = None
COUNTY_GAP_NEIGHBOR_DILATE_PX = 40
COUNTY_GAP_OPEN_KERNEL_PX     = 2      # morphological OPEN before CC: breaks thin
                                       # bridges so adjacent county gaps stay separate
                                       # (px=2 -> 5x5 ellipse, validated strategy C)

# --- visible-map mask (treats background page / sea as not enclosing) ---
BACKGROUND_RGB_MIN          = 245
BACKGROUND_CHROMA_MAX       = 12
VISIBLE_MAP_SEED_DILATE_PX  = 32

# --- PHASE B: township gap finding ---
TOWNSHIP_GAP_MIN_PIXELS         = 400
TOWNSHIP_GAP_MAX_PIXELS         = None
TOWNSHIP_GAP_NEIGHBOR_DILATE_PX = 25
TOWNSHIP_GAP_OPEN_KERNEL_PX   = 2      # morphological OPEN before CC: breaks thin
                                       # bridges so adjacent township gaps stay separate
                                       # (px=2 -> 5x5 ellipse, validated strategy C)
# If True, augment township candidates with ALL townships of the county
# containing the gap (DBF lookup). Lets ChatGPT pick a township that has
# no detected mask at all when the visible label clearly names it.
EXPAND_CANDIDATES_WITH_COUNTY_TOWNSHIPS = True
MAX_EXTRA_CANDIDATES_PER_GAP = 40

# --- ChatGPT ---
CHATGPT_ENDPOINT   = "https://railohail-2.openai.azure.com/openai/v1"
CHATGPT_DEPLOYMENT = "gpt-chat-latest"
VLM_MAX_DIM        = 2048

# --- display ---
LABEL_FONT_SIZE         = 28
OVERLAP_LABEL_FONT_SIZE = 28
NON_COUNTY_CLASS_NAMES  = {"noise"}

# Where to find inputs inside INPUT_DIR:
COUNTY_MASKS_SUBDIR    = "masks/counties_post"
TOWNSHIP_MASKS_SUBDIR  = "masks/townships_post"
RAW_IMAGE_NAME         = "01_raw_image.png"
COUNTIES_PNG_NAME      = "05b_counties_post_resolve.png"
TOWNSHIPS_PNG_NAME     = "08b_townships_post_resolve.png"

VALID_REJECT_REASONS = {"ocean", "inset_map", "off_map", "legend", "other"}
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
    """True wherever printed map content lives (not blank page/sea)."""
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


# -------------------- gap detection (shared) --------------------

def find_gap_components(enclosing_mask, child_masks,
                       min_pixels, max_pixels,
                       neighbor_dilate_px, open_kernel_px):
    """Gap pixels = enclosing_mask AND NOT union(child_masks). Returns connected
    components with candidate children (those whose dilated mask touches the gap),
    ranked by how much of the gap their dilated mask covers."""
    H, W = enclosing_mask.shape

    child_union = np.zeros((H, W), dtype=bool)
    for m in child_masks.values():
        child_union |= m

    gap = enclosing_mask & ~child_union
    if not gap.any():
        return [], child_union

    if open_kernel_px > 0:
        k = open_kernel_px * 2 + 1
        gap = cv2.morphologyEx(
            gap.astype(np.uint8), cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        ).astype(bool) & enclosing_mask

    n_labels, labels = cv2.connectedComponents(gap.astype(np.uint8))

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (neighbor_dilate_px * 2 + 1, neighbor_dilate_px * 2 + 1),
    )
    dilated = {n: cv2.dilate(m.astype(np.uint8), kernel).astype(bool)
               for n, m in child_masks.items()}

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

    return components, child_union


def expand_candidates_via_containing_county(components, county_masks,
                                            county_to_townships, max_extra):
    """Township-phase only: add the containing county's full township list as
    extended_candidates."""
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


# -------------------- ChatGPT response parsing --------------------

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
            decisions[cid] = m.group(2)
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


# -------------------- PHASE A: county gap fill --------------------

def resolve_county_gaps_with_chatgpt(raw_image, counties_panel, townships_panel,
                                     gap_components, output_dir, client):
    if not gap_components:
        return {}, {}, {"called": False, "reason": "no_gaps", "n_components": 0}

    overlap_font = _load_cjk_font(OVERLAP_LABEL_FONT_SIZE)
    gaps_panel = render_overlap_components_panel(raw_image, gap_components, overlap_font)
    Image.fromarray(gaps_panel).save(os.path.join(output_dir, "02a_county_gaps_numbered.png"))

    raw_send,       _ = resize_for_vlm(raw_image,       VLM_MAX_DIM)
    counties_send,  _ = resize_for_vlm(counties_panel,  VLM_MAX_DIM)
    townships_send, _ = resize_for_vlm(townships_panel, VLM_MAX_DIM)
    gaps_send,      _ = resize_for_vlm(gaps_panel,      VLM_MAX_DIM)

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

    user_content = [
        {"type": "text", "text": prompt_text},
        {"type": "text", "text": "Image 1 (raw map):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(raw_send)}},
        {"type": "text", "text": "Image 2 (counties post-resolve):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(counties_send)}},
        {"type": "text", "text": "Image 3 (townships post-resolve):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(townships_send)}},
        {"type": "text", "text": "Image 4 (gaps panel):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(gaps_send)}},
    ]

    completion = client.chat.completions.create(
        model=CHATGPT_DEPLOYMENT,
        messages=[{"role": "user", "content": user_content}],
        response_format={"type": "json_object"},
    )
    raw = completion.choices[0].message.content or ""
    with open(os.path.join(output_dir, "chatgpt_county_gap_fill_raw_response.txt"),
              "w", encoding="utf-8") as f:
        f.write(raw)

    decisions, reject_reasons, parse_meta = parse_gap_decisions(raw)
    return decisions, reject_reasons, {
        "called": True,
        "endpoint": CHATGPT_ENDPOINT,
        "deployment": CHATGPT_DEPLOYMENT,
        "n_components": len(gap_components),
        "parse": parse_meta,
        "decisions": decisions,
        "reject_reasons": reject_reasons,
    }


def apply_county_gap_decisions(county_masks, gap_components, decisions, reject_reasons):
    updated = {n: m.copy() for n, m in county_masks.items()}
    applied = []
    skipped = []
    for c in gap_components:
        cid = c["id"]
        chosen = decisions.get(cid)
        if not chosen or chosen not in updated:
            skipped.append({
                "id": cid, "chosen": chosen,
                "reject_reason": reject_reasons.get(cid),
                "candidates": c["candidates"], "area": c["area"],
            })
            continue
        updated[chosen] |= c["mask"]
        applied.append({"id": cid, "chosen": chosen, "area": c["area"]})
    return updated, applied, skipped


# -------------------- PHASE B: township gap fill --------------------

def resolve_township_gaps_with_chatgpt(raw_image, counties_panel, townships_panel,
                                       gap_components, output_dir, client):
    if not gap_components:
        return {}, {}, {"called": False, "reason": "no_gaps", "n_components": 0}

    overlap_font = _load_cjk_font(OVERLAP_LABEL_FONT_SIZE)
    gaps_panel = render_overlap_components_panel(raw_image, gap_components, overlap_font)
    Image.fromarray(gaps_panel).save(os.path.join(output_dir, "02b_township_gaps_numbered.png"))

    raw_send,       _ = resize_for_vlm(raw_image,       VLM_MAX_DIM)
    counties_send,  _ = resize_for_vlm(counties_panel,  VLM_MAX_DIM)
    townships_send, _ = resize_for_vlm(townships_panel, VLM_MAX_DIM)
    gaps_send,      _ = resize_for_vlm(gaps_panel,      VLM_MAX_DIM)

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
- Image 2: COUNTIES post-fill. Each county is filled with a translucent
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

    user_content = [
        {"type": "text", "text": prompt_text},
        {"type": "text", "text": "Image 1 (raw map):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(raw_send)}},
        {"type": "text", "text": "Image 2 (counties post-fill):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(counties_send)}},
        {"type": "text", "text": "Image 3 (townships post-resolve):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(townships_send)}},
        {"type": "text", "text": "Image 4 (gaps panel):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(gaps_send)}},
    ]

    completion = client.chat.completions.create(
        model=CHATGPT_DEPLOYMENT,
        messages=[{"role": "user", "content": user_content}],
        response_format={"type": "json_object"},
    )
    raw = completion.choices[0].message.content or ""
    with open(os.path.join(output_dir, "chatgpt_township_gap_fill_raw_response.txt"),
              "w", encoding="utf-8") as f:
        f.write(raw)

    decisions, reject_reasons, parse_meta = parse_gap_decisions(raw)
    return decisions, reject_reasons, {
        "called": True,
        "endpoint": CHATGPT_ENDPOINT,
        "deployment": CHATGPT_DEPLOYMENT,
        "n_components": len(gap_components),
        "parse": parse_meta,
        "decisions": decisions,
        "reject_reasons": reject_reasons,
    }


def apply_township_gap_decisions(township_masks, gap_components, decisions, reject_reasons):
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

    # ---- load inputs ----
    print(f"[1] Loading inputs from: {INPUT_DIR}")
    county_masks_dir   = os.path.join(INPUT_DIR, COUNTY_MASKS_SUBDIR)
    township_masks_dir = os.path.join(INPUT_DIR, TOWNSHIP_MASKS_SUBDIR)
    raw_path           = os.path.join(INPUT_DIR, RAW_IMAGE_NAME)
    counties_png_path  = os.path.join(INPUT_DIR, COUNTIES_PNG_NAME)
    townships_png_path = os.path.join(INPUT_DIR, TOWNSHIPS_PNG_NAME)

    county_masks_raw    = load_binary_masks_from_dir(county_masks_dir)
    township_masks_init = load_binary_masks_from_dir(township_masks_dir)
    county_masks_pre    = {n: m for n, m in county_masks_raw.items()
                           if n not in NON_COUNTY_CLASS_NAMES}
    print(f"    counties: {len(county_masks_pre)} (excluded {sorted(NON_COUNTY_CLASS_NAMES)})")
    print(f"    townships: {len(township_masks_init)}")

    raw_image = cv2.cvtColor(cv2.imread(raw_path), cv2.COLOR_BGR2RGB)
    counties_panel = cv2.cvtColor(cv2.imread(counties_png_path), cv2.COLOR_BGR2RGB)
    townships_panel = cv2.cvtColor(cv2.imread(townships_png_path), cv2.COLOR_BGR2RGB)
    H, W = raw_image.shape[:2]
    print(f"    raw image: {H}x{W}")

    client = _build_client()

    # ================== PHASE A: COUNTY GAP FILL ==================
    print("\n========== PHASE A: COUNTY GAP FILL ==========")

    county_union_pre = np.zeros((H, W), dtype=bool)
    for m in county_masks_pre.values():
        county_union_pre |= m

    print("[A1] Estimating visible-map mask...")
    visible = estimate_visible_map_mask(raw_image, seed_mask=county_union_pre)
    Image.fromarray(visible.astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_visible_map_mask.png"))
    print(f"     visible map covers {int(visible.sum())}px / {H * W}px "
          f"({visible.sum() / (H * W) * 100:.1f}%)")

    print("[A2] Finding county gap components (visible-but-no-county)...")
    county_gap_components, _ = find_gap_components(
        visible, county_masks_pre,
        min_pixels=COUNTY_GAP_MIN_PIXELS, max_pixels=COUNTY_GAP_MAX_PIXELS,
        neighbor_dilate_px=COUNTY_GAP_NEIGHBOR_DILATE_PX,
        open_kernel_px=COUNTY_GAP_OPEN_KERNEL_PX,
    )
    print(f"     {len(county_gap_components)} county gap region(s) "
          f">= {COUNTY_GAP_MIN_PIXELS}px")
    for c in county_gap_components:
        print(f"       #{c['id']}  area={c['area']}  candidates={c['candidates'][:4]}"
              f"{'...' if len(c['candidates']) > 4 else ''}")

    Image.fromarray((visible & ~county_union_pre).astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_county_gap_union.png"))

    print("[A3] Asking ChatGPT to fill each county gap...")
    county_decisions, county_reject_reasons, county_chatgpt_meta = (
        resolve_county_gaps_with_chatgpt(
            raw_image, counties_panel, townships_panel,
            county_gap_components, output_dir, client,
        )
    )
    for cid in sorted(county_decisions):
        chosen = county_decisions[cid]
        if chosen is None:
            rr = county_reject_reasons.get(cid, "no_reason")
            print(f"       #{cid} -> (null, reject_reason={rr})")
        else:
            print(f"       #{cid} -> {chosen}")

    print("[A4] Applying county gap fills...")
    county_masks_post, county_applied, county_skipped = apply_county_gap_decisions(
        county_masks_pre, county_gap_components, county_decisions, county_reject_reasons,
    )
    n_rejected_c = sum(1 for s in county_skipped if s.get("reject_reason"))
    print(f"     applied {len(county_applied)} fills, "
          f"rejected {n_rejected_c} (ocean/inset/off_map/legend/other), "
          f"unparsed {len(county_skipped) - n_rejected_c}")
    for s in county_skipped[:10]:
        print(f"       skip #{s['id']} area={s['area']} "
              f"chosen={s['chosen']!r} reject_reason={s.get('reject_reason')!r}")

    # ================== PHASE B: TOWNSHIP GAP FILL ==================
    print("\n========== PHASE B: TOWNSHIP GAP FILL ==========")

    # Enclosing region uses the POST-fill county union (newly-claimed county
    # pixels are now legitimate township-gap territory).
    county_union_post = np.zeros((H, W), dtype=bool)
    for m in county_masks_post.values():
        county_union_post |= m

    print("[B1] Finding township gap components (inside-county-but-no-township)...")
    township_gap_components, township_union_pre = find_gap_components(
        county_union_post, township_masks_init,
        min_pixels=TOWNSHIP_GAP_MIN_PIXELS, max_pixels=TOWNSHIP_GAP_MAX_PIXELS,
        neighbor_dilate_px=TOWNSHIP_GAP_NEIGHBOR_DILATE_PX,
        open_kernel_px=TOWNSHIP_GAP_OPEN_KERNEL_PX,
    )

    if EXPAND_CANDIDATES_WITH_COUNTY_TOWNSHIPS:
        township_to_county_lookup = build_township_to_county_map(TOWNSHIP_DBF)
        county_to_townships = {}
        for town, counties in township_to_county_lookup.items():
            for cn in counties:
                county_to_townships.setdefault(cn, set()).add(town)
        county_to_townships = {k: sorted(v) for k, v in county_to_townships.items()}
        # Use POST-fill county masks so newly-claimed pixels can be mapped to
        # the right containing county.
        expand_candidates_via_containing_county(
            township_gap_components, county_masks_post, county_to_townships,
            max_extra=MAX_EXTRA_CANDIDATES_PER_GAP,
        )
    else:
        for c in township_gap_components:
            c["containing_county"] = None
            c["containing_county_overlap_px"] = 0
            c["extended_candidates"] = []
            c["all_candidates"] = list(c["candidates"])

    print(f"     {len(township_gap_components)} township gap region(s) "
          f">= {TOWNSHIP_GAP_MIN_PIXELS}px")
    for c in township_gap_components:
        nbr = c["candidates"][:4]
        ext = c.get("extended_candidates", [])[:4]
        print(f"       #{c['id']}  area={c['area']}  county={c.get('containing_county')}  "
              f"neighbor={nbr}{'...' if len(c['candidates']) > 4 else ''}  "
              f"extended(+{len(c.get('extended_candidates', []))})={ext}"
              f"{'...' if len(c.get('extended_candidates', [])) > 4 else ''}")

    Image.fromarray(township_union_pre.astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_township_union_pre.png"))
    Image.fromarray((county_union_post & ~township_union_pre).astype(np.uint8) * 255).save(
        os.path.join(output_dir, "01_township_gap_union.png"))

    # Re-render a counties panel from the POST-fill county masks so the
    # township phase sees an updated visual.
    counties_panel_post = render_masks_for_comparison(raw_image, county_masks_post)

    print("[B2] Asking ChatGPT to fill each township gap...")
    township_decisions, township_reject_reasons, township_chatgpt_meta = (
        resolve_township_gaps_with_chatgpt(
            raw_image, counties_panel_post, townships_panel,
            township_gap_components, output_dir, client,
        )
    )
    for cid in sorted(township_decisions):
        chosen = township_decisions[cid]
        if chosen is None:
            rr = township_reject_reasons.get(cid, "no_reason")
            print(f"       #{cid} -> (null, reject_reason={rr})")
        else:
            print(f"       #{cid} -> {chosen}")

    print("[B3] Applying township gap fills...")
    township_masks_post, township_applied, township_skipped, created_new = (
        apply_township_gap_decisions(
            township_masks_init, township_gap_components,
            township_decisions, township_reject_reasons,
        )
    )
    n_extended = sum(1 for a in township_applied if a.get("from") == "extended")
    n_rejected_t = sum(1 for s in township_skipped if s.get("reject_reason"))
    n_out_of_pool = sum(1 for s in township_skipped if s.get("reject_reason") == "out_of_pool")
    print(f"     applied {len(township_applied)} ({n_extended} from extended pool / new mask), "
          f"rejected {n_rejected_t - n_out_of_pool} (ocean/inset/...), "
          f"out_of_pool {n_out_of_pool}")
    if created_new:
        print(f"     created NEW township masks: {created_new}")
    for s in township_skipped[:10]:
        print(f"       skip #{s['id']} area={s['area']} chosen={s['chosen']!r} "
              f"reject_reason={s.get('reject_reason')!r}")

    # ================== Denoise + render ==================
    print("\n[C1] Denoising (component-only on both pre and post, both levels)...")
    county_pre_clean,    _ = denoise_components_only(county_masks_pre,     "county_pre")
    county_post_clean,   _ = denoise_components_only(county_masks_post,    "county_post")
    township_pre_clean,  _ = denoise_components_only(township_masks_init,  "township_pre")
    township_post_clean, _ = denoise_components_only(township_masks_post,  "township_post")

    print("[C2] Rendering county panels...")
    c_pre_view  = render_masks_for_comparison(raw_image, county_pre_clean)
    c_post_view = render_masks_for_comparison(raw_image, county_post_clean)
    Image.fromarray(c_pre_view).save( os.path.join(output_dir, "03a_counties_before_fill.png"))
    Image.fromarray(c_post_view).save(os.path.join(output_dir, "03b_counties_after_fill.png"))

    print("[C3] Rendering township panels...")
    t_pre_view  = render_masks_for_comparison(raw_image, township_pre_clean)
    t_post_view = render_masks_for_comparison(raw_image, township_post_clean)
    Image.fromarray(t_pre_view).save( os.path.join(output_dir, "05a_townships_before_fill.png"))
    Image.fromarray(t_post_view).save(os.path.join(output_dir, "05b_townships_after_fill.png"))

    # ================== Ground truth IoU ==================
    print("\n[D] Loading ground truth + IoU report...")
    upstream_meta_path = os.path.join(INPUT_DIR, "meta.json")
    image_filename = None
    if os.path.exists(upstream_meta_path):
        with open(upstream_meta_path) as f:
            up = json.load(f)
        image_filename = os.path.basename(up.get("image_path", ""))

    gt_county_masks, gt_county_status = {}, "missing_upstream_meta"
    gt_township_masks, gt_township_status = {}, "missing_upstream_meta"
    county_iou_report = None
    township_iou_report = None

    if image_filename:
        class_names, n_counties = build_class_names(DATASET_DIR)
        county_set   = set(class_names[:n_counties])
        township_set = set(class_names[n_counties:])
        coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)

        township_to_county_for_gt = build_township_to_county_map(TOWNSHIP_DBF)
        gt_county_masks, gt_county_status = load_ground_truth_county_masks(
            coco_ann_path, image_filename, county_set, township_to_county_for_gt, H, W,
        )
        gt_county_masks = {n: m for n, m in gt_county_masks.items()
                           if n not in NON_COUNTY_CLASS_NAMES}
        gt_township_masks, gt_township_status = load_ground_truth_township_masks(
            coco_ann_path, image_filename, township_set, H, W,
        )
    else:
        print("    [warn] could not derive image filename from upstream meta.json; skipping GT IoU")

    print(f"    GT counties:  {gt_county_status} ({len(gt_county_masks)})")
    print(f"    GT townships: {gt_township_status} ({len(gt_township_masks)})")

    if gt_county_masks:
        c_gt_view = render_masks_for_comparison(raw_image, gt_county_masks)
        Image.fromarray(c_gt_view).save(os.path.join(output_dir, "03c_counties_gt.png"))
        Image.fromarray(compose_three_panel(
            c_pre_view, c_post_view, c_gt_view,
            titles=("Counties: before gap-fill",
                    "Counties: after ChatGPT gap-fill",
                    "Counties: ground truth"),
        )).save(os.path.join(output_dir, "04_comparison_counties.png"))
        county_iou_report = iou_report(county_pre_clean, county_post_clean,
                                       gt_county_masks, "counties gap-fill")

    if gt_township_masks:
        t_gt_view = render_masks_for_comparison(raw_image, gt_township_masks)
        Image.fromarray(t_gt_view).save(os.path.join(output_dir, "05c_townships_gt.png"))
        Image.fromarray(compose_three_panel(
            t_pre_view, t_post_view, t_gt_view,
            titles=("Townships: before gap-fill",
                    "Townships: after ChatGPT gap-fill",
                    "Townships: ground truth"),
        )).save(os.path.join(output_dir, "06_comparison_townships.png"))
        township_iou_report = iou_report(township_pre_clean, township_post_clean,
                                         gt_township_masks, "townships gap-fill")

    # ================== Save updated masks ==================
    counties_out = os.path.join(output_dir, "masks_counties_filled")
    townships_out = os.path.join(output_dir, "masks_townships_filled")
    os.makedirs(counties_out, exist_ok=True)
    os.makedirs(townships_out, exist_ok=True)
    for name, m in county_masks_post.items():
        Image.fromarray((m.astype(np.uint8) * 255)).save(
            os.path.join(counties_out, f"{safe_filename(name)}.png"))
    for name, m in township_masks_post.items():
        Image.fromarray((m.astype(np.uint8) * 255)).save(
            os.path.join(townships_out, f"{safe_filename(name)}.png"))

    # ================== Meta ==================
    meta = {
        "input_dir": INPUT_DIR,
        "output_dir": output_dir,
        "image_shape_hw": [H, W],
        "image_filename": image_filename,
        "config": {
            "COUNTY_GAP_MIN_PIXELS": COUNTY_GAP_MIN_PIXELS,
            "COUNTY_GAP_MAX_PIXELS": COUNTY_GAP_MAX_PIXELS,
            "COUNTY_GAP_NEIGHBOR_DILATE_PX": COUNTY_GAP_NEIGHBOR_DILATE_PX,
            "COUNTY_GAP_OPEN_KERNEL_PX": COUNTY_GAP_OPEN_KERNEL_PX,
            "BACKGROUND_RGB_MIN": BACKGROUND_RGB_MIN,
            "BACKGROUND_CHROMA_MAX": BACKGROUND_CHROMA_MAX,
            "VISIBLE_MAP_SEED_DILATE_PX": VISIBLE_MAP_SEED_DILATE_PX,
            "TOWNSHIP_GAP_MIN_PIXELS": TOWNSHIP_GAP_MIN_PIXELS,
            "TOWNSHIP_GAP_MAX_PIXELS": TOWNSHIP_GAP_MAX_PIXELS,
            "TOWNSHIP_GAP_NEIGHBOR_DILATE_PX": TOWNSHIP_GAP_NEIGHBOR_DILATE_PX,
            "TOWNSHIP_GAP_OPEN_KERNEL_PX": TOWNSHIP_GAP_OPEN_KERNEL_PX,
            "EXPAND_CANDIDATES_WITH_COUNTY_TOWNSHIPS": EXPAND_CANDIDATES_WITH_COUNTY_TOWNSHIPS,
            "MAX_EXTRA_CANDIDATES_PER_GAP": MAX_EXTRA_CANDIDATES_PER_GAP,
            "CHATGPT_ENDPOINT": CHATGPT_ENDPOINT,
            "CHATGPT_DEPLOYMENT": CHATGPT_DEPLOYMENT,
            "NON_COUNTY_CLASS_NAMES": sorted(NON_COUNTY_CLASS_NAMES),
        },
        "county_gap_fill": {
            "gap_components": [
                {"id": c["id"], "candidates": c["candidates"],
                 "candidate_neighbor_px": c["candidate_neighbor_px"],
                 "area": c["area"], "centroid_xy": c["centroid_xy"],
                 "bbox_xyxy": c["bbox_xyxy"]}
                for c in county_gap_components
            ],
            "chatgpt": county_chatgpt_meta,
            "applied_fills": county_applied,
            "skipped_fills": county_skipped,
        },
        "township_gap_fill": {
            "gap_components": [
                {"id": c["id"], "candidates": c["candidates"],
                 "candidate_neighbor_px": c["candidate_neighbor_px"],
                 "extended_candidates": c.get("extended_candidates", []),
                 "containing_county": c.get("containing_county"),
                 "containing_county_overlap_px": c.get("containing_county_overlap_px"),
                 "area": c["area"], "centroid_xy": c["centroid_xy"],
                 "bbox_xyxy": c["bbox_xyxy"]}
                for c in township_gap_components
            ],
            "chatgpt": township_chatgpt_meta,
            "applied_fills": township_applied,
            "skipped_fills": township_skipped,
            "created_new_township_masks": created_new,
        },
        "ground_truth": {
            "county_status": gt_county_status,
            "township_status": gt_township_status,
            "n_county_gt": len(gt_county_masks),
            "n_township_gt": len(gt_township_masks),
        },
        "county_iou_vs_gt": county_iou_report,
        "township_iou_vs_gt": township_iou_report,
        "outputs": {
            "visible_map_mask":          "01_visible_map_mask.png",
            "county_gap_union":          "01_county_gap_union.png",
            "township_union_pre":        "01_township_union_pre.png",
            "township_gap_union":        "01_township_gap_union.png",
            "county_gaps_numbered":      "02a_county_gaps_numbered.png",
            "township_gaps_numbered":    "02b_township_gaps_numbered.png",
            "counties_before":           "03a_counties_before_fill.png",
            "counties_after":            "03b_counties_after_fill.png",
            "counties_gt":               "03c_counties_gt.png" if gt_county_masks else None,
            "comparison_counties":       "04_comparison_counties.png" if gt_county_masks else None,
            "townships_before":          "05a_townships_before_fill.png",
            "townships_after":           "05b_townships_after_fill.png",
            "townships_gt":              "05c_townships_gt.png" if gt_township_masks else None,
            "comparison_townships":      "06_comparison_townships.png" if gt_township_masks else None,
            "county_raw_response":       "chatgpt_county_gap_fill_raw_response.txt",
            "township_raw_response":     "chatgpt_township_gap_fill_raw_response.txt",
            "masks_counties_filled_dir": "masks_counties_filled",
            "masks_townships_filled_dir": "masks_townships_filled",
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
