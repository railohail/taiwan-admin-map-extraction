"""
ChatGPT (Azure OpenAI) variant of the overlap-resolve pipeline.

Same overall flow as
Extraction_v1/extract_counties_with_gemini_overlap_resolve.py, but every VLM
call (FILTER and per-level overlap RESOLVE) goes to Azure OpenAI's
chat-completions endpoint instead of Gemini. Pure helpers (per-county
aggregation, denoising, rendering, ground-truth loading, etc.) are reused
from Extraction_v3.extract_counties_with_gemini_filter. The ChatGPT FILTER
plus the data-URL / client helpers come from
Extraction_v3.extract_counties_with_chatgpt_filter_and_refine.

Pipeline:
  [1] run model
  [2] ChatGPT FILTER (drop detections whose name disagrees with visible labels)
  [3] build per-county and per-township mask sets
  [4] for each set: find overlap components -> ChatGPT decides ownership ->
      apply decisions so masks become disjoint
  [5] denoise + drop NON_COUNTY_CLASS_NAMES
  [6] compare with COCO ground truth (counties + townships separately)
  [7] save 3-panel comparison images + per-mask outputs + meta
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
from PIL import Image, ImageDraw
from dotenv import load_dotenv

SUB2SUP = "/home/railohail/sub2sup_plus"
sys.path.insert(0, os.path.join(SUB2SUP, "src"))
sys.path.insert(0, os.path.join(SUB2SUP, "scripts"))

from rfdetr.datasets.coco_hierarchy import load_joint_categories  # noqa: F401
from extract_township_mask_and_fit_shapefile import (
    load_model,
    load_dbf_records,  # noqa: F401
    iou,
)

# Pure helpers from Extraction_v1, and ChatGPT helpers from Extraction_v2's
# filter+refine module.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    prepare_output_dir,
    build_township_to_county_map,
    collect_detections,
    color_for_label,
    draw_detection_overlay,
    resize_for_gemini as resize_for_vlm,
    clean_json_text,
    aggregate_per_county,
    _load_cjk_font,
    render_counties_only,
    denoise_county_dict,
    remove_small_components,
    load_ground_truth_county_masks,
    compose_three_panel,
    safe_filename,
)
from Extraction_v3.extract_counties_with_chatgpt_filter_and_refine import (
    filter_detections_with_chatgpt,
    image_to_data_url,
    _build_client,
)

# Extraction_v1's modules call load_dotenv() at import time, which loads the
# repo-level .env (Gemini key) first. Force the local .env to override so the
# Azure OpenAI key in Extraction_v2/.env wins.
_LOCAL_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env.chatgpt")
load_dotenv(_LOCAL_ENV, override=True)

# ============== FIXED CONFIG ==============
IMAGE_PATH    = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan/valid/hier_combined_taipei_up_modified_noise_clean_win1_xy_100.png"
DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
CHECKPOINT    = "/home/railohail/sub2sup_plus/output_seg2xl_joint_full_taiwan/checkpoint_best_total.pth"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_overlap_resolve_output_chatgpt"
PRESERVE_EXISTING_OUTPUT = True
THRESHOLD     = 0.2
CHATGPT_ENDPOINT   = "https://railohail-2.openai.azure.com/openai/v1"
CHATGPT_DEPLOYMENT = "gpt-chat-latest"
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"

# --- overlap resolution ---
OVERLAP_MIN_PIXELS    = 200    # skip overlaps smaller than this
VLM_MAX_DIM           = 2048   # downscale full images sent to ChatGPT
RESOLVE_COUNTY_OVERLAPS    = True
RESOLVE_TOWNSHIP_OVERLAPS  = True
OVERLAP_LABEL_FONT_SIZE = 28

# --- denoise / display (same as filter-only script) ---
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


# -------------------- overlap finding --------------------

def find_overlap_components(masks_by_name, min_pixels):
    """Return [{id, mask, candidates, area, centroid_xy, bbox_xyxy}] for each
    connected region of pixels covered by 2+ input masks."""
    if not masks_by_name:
        return []
    H, W = next(iter(masks_by_name.values())).shape
    overlap_count = np.zeros((H, W), dtype=np.uint8)
    for m in masks_by_name.values():
        overlap_count += m.astype(np.uint8)
    overlap_pixels = overlap_count >= 2
    if not overlap_pixels.any():
        return []

    n_labels, labels = cv2.connectedComponents(overlap_pixels.astype(np.uint8))
    components = []
    next_id = 1
    for cid in range(1, n_labels):
        comp_mask = labels == cid
        area = int(comp_mask.sum())
        if area < min_pixels:
            continue
        candidates = sorted(
            n for n, m in masks_by_name.items() if (m & comp_mask).any()
        )
        if len(candidates) < 2:
            continue
        ys, xs = np.nonzero(comp_mask)
        components.append({
            "id": next_id,
            "mask": comp_mask,
            "candidates": candidates,
            "area": area,
            "centroid_xy": [int(xs.mean()), int(ys.mean())],
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        })
        next_id += 1
    return components


# -------------------- visualization --------------------

def render_masks_panel(image_rgb, masks_by_name, label_font, fill_alpha=0.40,
                       outline_px=2):
    """Each mask in a stable color, translucent fill + outline + name label.
       (Differs from render_counties_only by also drawing overlap regions naturally
        as mixed colors via repeated alpha blending.)"""
    out = image_rgb.copy().astype(np.float32)
    for name, mask in masks_by_name.items():
        if not mask.any():
            continue
        bgr = color_for_label(name)
        rgb = np.array([bgr[2], bgr[1], bgr[0]], dtype=np.float32)
        out[mask] = fill_alpha * rgb + (1.0 - fill_alpha) * out[mask]
    out = out.astype(np.uint8)

    bgr_view = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    label_anchors = []
    for name, mask in masks_by_name.items():
        if not mask.any():
            continue
        bgr = color_for_label(name)
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr_view, contours, -1, bgr, outline_px)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                label_anchors.append((name, cx, cy, (bgr[2], bgr[1], bgr[0])))
    out = cv2.cvtColor(bgr_view, cv2.COLOR_BGR2RGB)

    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    for name, cx, cy, color_rgb in label_anchors:
        bbox = draw.textbbox((0, 0), name, font=label_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0, y0 = cx - tw // 2 - 5, cy - th // 2 - 3
        x1, y1 = cx + tw // 2 + 5, cy + th // 2 + 3
        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
        draw.rectangle([x0, y0, x1, y1], outline=color_rgb, width=2)
        draw.text((cx - tw // 2 - bbox[0], cy - th // 2 - bbox[1]),
                  name, fill=(255, 255, 255), font=label_font)
    return np.array(pil)


def render_overlap_components_panel(image_rgb, components, font):
    """Raw image with each overlap region outlined and numbered #1, #2, ..."""
    out = image_rgb.copy()
    bgr_view = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    for c in components:
        contours, _ = cv2.findContours(c["mask"].astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr_view, contours, -1, (0, 0, 0), 4)   # black
        cv2.drawContours(bgr_view, contours, -1, (0, 255, 255), 2)  # yellow
    out = cv2.cvtColor(bgr_view, cv2.COLOR_BGR2RGB)

    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    for c in components:
        cx, cy = c["centroid_xy"]
        text = f"#{c['id']}"
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0, y0 = cx - tw // 2 - 6, cy - th // 2 - 4
        x1, y1 = cx + tw // 2 + 6, cy + th // 2 + 4
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 0))
        draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=2)
        draw.text((cx - tw // 2 - bbox[0], cy - th // 2 - bbox[1]),
                  text, fill=(0, 0, 0), font=font)
    return np.array(pil)


# -------------------- ChatGPT overlap-resolution call --------------------

def parse_overlap_decisions(raw):
    text = clean_json_text(raw)
    decisions = {}
    parse_meta = {"method": "json", "n_decisions": 0}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # Try to recover via regex on `"id": n, "chosen": "name"` patterns.
        pattern = re.compile(
            r'"id"\s*:\s*(\d+)\s*,\s*"chosen"\s*:\s*"((?:[^"\\]|\\.)*)"',
            re.DOTALL,
        )
        for m in pattern.finditer(text):
            decisions[int(m.group(1))] = m.group(2)
        parse_meta = {"method": "regex_fallback",
                      "json_error": str(exc),
                      "n_decisions": len(decisions)}
        return decisions, parse_meta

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
    parse_meta["n_decisions"] = len(decisions)
    return decisions, parse_meta


def resolve_overlaps_with_chatgpt(image_rgb, masks_by_name, components,
                                  level_label, output_dir, client, debug_prefix):
    """level_label is just for logging/prompt wording, e.g. 'COUNTY' or 'TOWNSHIP'."""
    if not components:
        return {}, {"called": False, "reason": "no_overlaps", "n_components": 0}

    label_font = _load_cjk_font(LABEL_FONT_SIZE)
    overlap_font = _load_cjk_font(OVERLAP_LABEL_FONT_SIZE)
    masks_panel    = render_masks_panel(image_rgb, masks_by_name, label_font)
    overlaps_panel = render_overlap_components_panel(image_rgb, components, overlap_font)

    Image.fromarray(masks_panel).save(
        os.path.join(output_dir, f"{debug_prefix}_a_masks.png"))
    Image.fromarray(overlaps_panel).save(
        os.path.join(output_dir, f"{debug_prefix}_b_overlaps.png"))

    raw_send,    _ = resize_for_vlm(image_rgb,    VLM_MAX_DIM)
    masks_send,  _ = resize_for_vlm(masks_panel,  VLM_MAX_DIM)
    overlaps_send, _ = resize_for_vlm(overlaps_panel, VLM_MAX_DIM)

    overlap_table = [
        {"id": c["id"],
         "candidates": c["candidates"],
         "area_px": c["area"],
         "centroid_xy_px": c["centroid_xy"],
         "bbox_xyxy_px": c["bbox_xyxy"]}
        for c in components
    ]

    prompt_text = f"""
**ROLE**
You are reviewing predicted administrative masks on a Taiwan map at the
**{level_label}** level. Several masks overlap (claim the same pixels). Each
overlap region must be assigned to ONE name from its candidates.

**INPUTS**
- Image 1: raw map (full image; bboxes/centroids in original pixel coords).
- Image 2: same map with each predicted mask drawn translucent in a distinct
  color, outlined and labeled at its centroid. Where masks overlap, you can see
  the colors mix.
- Image 3: same map with the OVERLAP REGIONS only - each one outlined in
  yellow/black and tagged "#<id>" (a yellow box).
- A JSON list of overlaps with their candidate names, areas, and bboxes.

**TASK**
For each overlap region in the JSON list, pick exactly ONE name from its
"candidates" using:
  1. Visible TEXT LABELS printed on the raw map at/near the overlap region
     (place names, district names).
  2. Basic Taiwan administrative geography: which {level_label.lower()}s border
     each other and roughly where each one sits. Use general knowledge of
     Taiwan's administrative layout if available to you.
  3. Visible map evidence: rivers, coastlines, color-block boundaries, road
     lines, label fences.

If a candidate is clearly outside its plausible area (e.g. an inland
{level_label.lower()} claim being assigned a coastal overlap that is obviously
in another {level_label.lower()}), do not pick it.

**OUTPUT**
Strict JSON, no commentary, no code fences. The "chosen" value MUST be one of
the strings in that overlap's "candidates" list.
{{
  "decisions": [
    {{"id": <int>, "chosen": "<name>", "reason": "<short, grounded in visible labels or geography>"}},
    ...
  ]
}}

**OVERLAPS**
{json.dumps(overlap_table, ensure_ascii=False, indent=2)}
""".strip()

    user_content = [
        {"type": "text", "text": prompt_text},
        {"type": "text", "text": "Image 1 (raw map):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(raw_send)}},
        {"type": "text", "text": "Image 2 (all masks):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(masks_send)}},
        {"type": "text", "text": "Image 3 (overlap regions):"},
        {"type": "image_url", "image_url": {"url": image_to_data_url(overlaps_send)}},
    ]

    completion = client.chat.completions.create(
        model=CHATGPT_DEPLOYMENT,
        messages=[{"role": "user", "content": user_content}],
        response_format={"type": "json_object"},
    )
    raw = completion.choices[0].message.content or ""
    with open(os.path.join(output_dir, f"{debug_prefix}_chatgpt_raw_response.txt"),
              "w", encoding="utf-8") as f:
        f.write(raw)

    decisions, parse_meta = parse_overlap_decisions(raw)
    return decisions, {
        "called": True,
        "endpoint": CHATGPT_ENDPOINT,
        "deployment": CHATGPT_DEPLOYMENT,
        "level": level_label,
        "n_components": len(components),
        "parse": parse_meta,
        "decisions": decisions,
    }


def apply_overlap_decisions(masks_by_name, components, decisions):
    """Mutate-free: return a new dict where each overlap region's pixels live
    in exactly one mask (the chosen one). Components without a valid decision
    fall back to the first candidate (deterministic) so we don't keep the overlap."""
    cleaned = {n: m.copy() for n, m in masks_by_name.items()}
    fallback_log = []
    for c in components:
        cid = c["id"]
        chosen = decisions.get(cid)
        if chosen not in c["candidates"]:
            chosen = c["candidates"][0]
            fallback_log.append({"id": cid, "fallback_chosen": chosen,
                                 "candidates": c["candidates"]})
        comp_mask = c["mask"]
        for n in c["candidates"]:
            if n == chosen:
                continue
            cleaned[n] &= ~comp_mask  # remove these pixels from non-chosen masks
    return cleaned, fallback_log


# -------------------- township GT loader --------------------

def load_ground_truth_township_masks(coco_path, image_filename, township_set, H, W):
    """Per-township GT masks from COCO annotations (exact name match)."""
    if not os.path.exists(coco_path):
        return {}, f"missing_coco_file:{coco_path}"
    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    img_entry = next((im for im in coco["images"] if im["file_name"] == image_filename), None)
    if img_entry is None:
        return {}, "image_not_in_annotations"
    image_id = img_entry["id"]
    cat_id_to_name = {c["id"]: c["name"] for c in coco.get("categories", [])}
    if not cat_id_to_name:
        for key in ("categories_l0", "categories_l1"):
            for c in coco.get(key, []):
                cat_id_to_name.setdefault(c["id"], c["name"])

    masks = {}
    for ann in coco["annotations"]:
        if ann.get("image_id") != image_id:
            continue
        name = cat_id_to_name.get(ann.get("category_id"))
        if not name or name not in township_set:
            continue
        if name not in masks:
            masks[name] = np.zeros((H, W), dtype=np.uint8)
        seg = ann.get("segmentation")
        if isinstance(seg, str):
            try:
                seg = json.loads(seg)
            except json.JSONDecodeError:
                continue
        if not isinstance(seg, list):
            continue
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6:
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(masks[name], [pts], 1)
    return ({n: m.astype(bool) for n, m in masks.items() if m.any()},
            "ok" if masks else "no_township_annotations_for_image")


# -------------------- township aggregation (predictions) --------------------

def build_per_township_masks(dets, kept_indices):
    """One mask per township NAME (union across detections of the same name)."""
    masks = {}
    for d in dets:
        if d["index"] not in kept_indices:
            continue
        if d["kind"] != "township":
            continue
        name = d["name"]
        if name not in masks:
            masks[name] = np.zeros_like(d["mask"], dtype=bool)
        masks[name] |= d["mask"]
    return masks


# -------------------- helpers reused/inlined --------------------

def render_masks_for_comparison(image_rgb, masks_by_name):
    """Same look as render_counties_only but accepts a flat dict of masks."""
    fake = {n: {"mask": m, "components": []} for n, m in masks_by_name.items()}
    out, _ = render_counties_only(image_rgb, fake)
    return out


def denoise_components_only(masks_by_name, label):
    """Stage-1 only: drop small disconnected components. NEVER drops a whole name.

    This is what we use on POST-resolve masks so ChatGPT-chewed names stay visible
    (even at low IoU) instead of being silently deleted by the area filter.
    """
    cleaned = {}
    stats = {}
    total_dropped_components = 0
    for name, mask in masks_by_name.items():
        cleaned_mask, s = remove_small_components(
            mask,
            NOISE_MIN_COMPONENT_PIXELS,
            NOISE_MIN_COMPONENT_FRACTION_OF_LARGEST,
        )
        cleaned[name] = cleaned_mask  # keep entry even if mask is now empty
        stats[name] = {**s, "total_area_px": int(cleaned_mask.sum())}
        total_dropped_components += s["dropped"]
    print(f"    [{label}] kept all {len(cleaned)} names; "
          f"{total_dropped_components} sub-components dropped")
    return cleaned, stats


def iou_report(pre_masks, post_masks, gt_masks, label):
    """Report pre-IoU and post-IoU vs GT; delta is computed wherever both exist."""
    in_pre  = set(pre_masks.keys())
    in_post = set(post_masks.keys())
    in_gt   = set(gt_masks.keys())

    iou_pre  = {n: float(iou(pre_masks[n],  gt_masks[n])) for n in (in_pre  & in_gt)}
    iou_post = {n: float(iou(post_masks[n], gt_masks[n])) for n in (in_post & in_gt)}
    common = sorted((in_pre & in_post & in_gt))
    delta = {n: iou_post[n] - iou_pre[n] for n in common}

    pre_only_in_pre  = sorted((in_pre  & in_gt) - in_post)
    post_only_in_post = sorted((in_post & in_gt) - in_pre)
    not_in_gt = sorted((in_pre | in_post) - in_gt)
    not_in_pred = sorted(in_gt - (in_pre | in_post))

    if common:
        mean_pre  = float(np.mean([iou_pre[n]  for n in common]))
        mean_post = float(np.mean([iou_post[n] for n in common]))
        mean_delta = mean_post - mean_pre
    else:
        mean_pre = mean_post = mean_delta = None

    print(f"\n  [{label}] IoU vs GT (per name)")
    print(f"  {'name':<24}  {'pre':>5}  {'post':>5}  {'Δ':>7}")
    all_names = sorted((in_pre | in_post) & in_gt)
    for n in all_names:
        p  = f"{iou_pre[n]:.3f}"  if n in iou_pre  else "  -  "
        po = f"{iou_post[n]:.3f}" if n in iou_post else "  -  "
        d  = f"{delta[n]:+.3f}"   if n in delta    else "   -   "
        print(f"  {n:<24}  {p}  {po}  {d}")
    if mean_post is not None:
        print(f"  Mean over {len(common)} fully-matched names: "
              f"pre={mean_pre:.3f}  post={mean_post:.3f}  delta={mean_delta:+.3f}")
    if pre_only_in_pre:
        print(f"  [warn] in pre but missing from post (ChatGPT decimated?): {pre_only_in_pre}")
    if not_in_gt:
        print(f"  [warn] predicted names with no GT: {not_in_gt}")
    if not_in_pred:
        print(f"  [warn] GT names not predicted at all: {not_in_pred}")

    return {"iou_pre": iou_pre, "iou_post": iou_post, "delta": delta,
            "mean_pre": mean_pre, "mean_post": mean_post, "mean_delta": mean_delta,
            "pre_only_in_pre": pre_only_in_pre,
            "post_only_in_post": post_only_in_post,
            "predicted_names_no_gt": not_in_gt,
            "gt_names_not_predicted": not_in_pred}


# -------------------- main --------------------

def main():
    output_dir = prepare_output_dir(OUTPUT_DIR, PRESERVE_EXISTING_OUTPUT)
    print(f"[0] Output dir: {output_dir}")

    print("[1] Building class names...")
    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set   = set(class_names[:n_counties])
    township_set = set(class_names[n_counties:])
    print(f"    {len(class_names)} classes ({len(county_set)} counties + {len(township_set)} townships)")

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

    client = _build_client()

    print("[6] Asking ChatGPT to FILTER detections by visible map text...")
    remove_set, filter_meta = filter_detections_with_chatgpt(
        image_rgb, dets, output_dir, client,
    )
    print(f"    ChatGPT flagged {len(remove_set)} detections to remove")
    kept_indices = {d["index"] for d in dets} - remove_set
    kept_dets = [d for d in dets if d["index"] in kept_indices]
    print(f"    {len(kept_dets)} detections kept")
    Image.fromarray(draw_detection_overlay(image_rgb, kept_dets, color_by_kind=True)).save(
        os.path.join(output_dir, "03_kept_detections.png"))

    # ================== COUNTIES ==================
    print("\n[7] Building per-COUNTY masks (county det ∪ townships via DBF)...")
    per_county, unmapped = aggregate_per_county(dets, kept_indices, township_to_county, H, W)
    # Drop NON_COUNTY_CLASS_NAMES early (e.g. "noise" class).
    per_county = {n: info for n, info in per_county.items()
                  if n not in NON_COUNTY_CLASS_NAMES}
    county_masks_pre = {n: info["mask"].copy() for n, info in per_county.items()}
    print(f"    {len(county_masks_pre)} counties built (excluding {sorted(NON_COUNTY_CLASS_NAMES)})")

    print("[8] Finding county overlap regions...")
    county_overlaps = find_overlap_components(county_masks_pre, OVERLAP_MIN_PIXELS)
    print(f"    {len(county_overlaps)} overlap region(s) >= {OVERLAP_MIN_PIXELS}px")
    for c in county_overlaps:
        print(f"      #{c['id']}  area={c['area']}  candidates={c['candidates']}")

    if RESOLVE_COUNTY_OVERLAPS and county_overlaps:
        print("[9] Asking ChatGPT to resolve county overlaps...")
        county_decisions, county_resolve_meta = resolve_overlaps_with_chatgpt(
            image_rgb, county_masks_pre, county_overlaps,
            level_label="COUNTY", output_dir=output_dir, client=client,
            debug_prefix="04_county_overlap",
        )
        for cid, name in county_decisions.items():
            print(f"      #{cid} -> {name}")
        county_masks_post, county_fallbacks = apply_overlap_decisions(
            county_masks_pre, county_overlaps, county_decisions,
        )
        if county_fallbacks:
            print(f"    [warn] {len(county_fallbacks)} county overlaps used fallback")
    else:
        county_masks_post = {n: m.copy() for n, m in county_masks_pre.items()}
        county_decisions  = {}
        county_resolve_meta = {"called": False, "n_components": len(county_overlaps),
                               "reason": "no_overlaps_or_disabled"}
        county_fallbacks = []

    # ================== TOWNSHIPS ==================
    print("\n[10] Building per-TOWNSHIP masks from kept detections...")
    township_masks_pre = build_per_township_masks(dets, kept_indices)
    print(f"     {len(township_masks_pre)} townships present")

    print("[11] Finding township overlap regions...")
    township_overlaps = find_overlap_components(township_masks_pre, OVERLAP_MIN_PIXELS)
    print(f"     {len(township_overlaps)} overlap region(s) >= {OVERLAP_MIN_PIXELS}px")
    for c in township_overlaps:
        print(f"       #{c['id']}  area={c['area']}  candidates={c['candidates']}")

    if RESOLVE_TOWNSHIP_OVERLAPS and township_overlaps:
        print("[12] Asking ChatGPT to resolve township overlaps...")
        township_decisions, township_resolve_meta = resolve_overlaps_with_chatgpt(
            image_rgb, township_masks_pre, township_overlaps,
            level_label="TOWNSHIP", output_dir=output_dir, client=client,
            debug_prefix="07_township_overlap",
        )
        for cid, name in township_decisions.items():
            print(f"       #{cid} -> {name}")
        township_masks_post, township_fallbacks = apply_overlap_decisions(
            township_masks_pre, township_overlaps, township_decisions,
        )
        if township_fallbacks:
            print(f"     [warn] {len(township_fallbacks)} township overlaps used fallback")
    else:
        township_masks_post = {n: m.copy() for n, m in township_masks_pre.items()}
        township_decisions  = {}
        township_resolve_meta = {"called": False, "n_components": len(township_overlaps),
                                 "reason": "no_overlaps_or_disabled"}
        township_fallbacks = []

    # ================== Ground truth ==================
    print("\n[13] Loading ground-truth masks (counties + townships)...")
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    gt_county_masks, gt_county_status = load_ground_truth_county_masks(
        coco_ann_path, Path(IMAGE_PATH).name, county_set, township_to_county, H, W,
    )
    gt_township_masks, gt_township_status = load_ground_truth_township_masks(
        coco_ann_path, Path(IMAGE_PATH).name, township_set, H, W,
    )
    print(f"     GT counties: {gt_county_status} ({len(gt_county_masks)})")
    print(f"     GT townships: {gt_township_status} ({len(gt_township_masks)})")

    # ================== Denoise ==================
    # PRE and GT use the full denoise (component cleaning + whole-mask area filter).
    # POST uses component-only cleaning, so ChatGPT-chewed names stay in view even
    # if their remaining pixel count is small (otherwise they'd be silently
    # deleted and we'd never see the regression).
    print("\n[14] Denoising county and township masks...")
    gt_county_masks   = {n: m for n, m in gt_county_masks.items()
                         if n not in NON_COUNTY_CLASS_NAMES}
    county_pre_clean,  county_pre_stats  = denoise_county_dict(county_masks_pre,  "county_pre")
    county_post_clean, county_post_stats = denoise_components_only(county_masks_post, "county_post")
    county_gt_clean,   county_gt_stats   = denoise_county_dict(gt_county_masks,   "county_gt")
    township_pre_clean,  township_pre_stats  = denoise_county_dict(township_masks_pre,  "township_pre")
    township_post_clean, township_post_stats = denoise_components_only(township_masks_post, "township_post")
    township_gt_clean,   township_gt_stats   = denoise_county_dict(gt_township_masks,   "township_gt")

    # ================== Render + comparison images ==================
    print("\n[15] Rendering county comparison...")
    pre_view_c   = render_masks_for_comparison(image_rgb, county_pre_clean)
    post_view_c  = render_masks_for_comparison(image_rgb, county_post_clean)
    gt_view_c    = render_masks_for_comparison(image_rgb, county_gt_clean)
    Image.fromarray(pre_view_c).save(os.path.join(output_dir,  "05a_counties_pre_resolve.png"))
    Image.fromarray(post_view_c).save(os.path.join(output_dir, "05b_counties_post_resolve.png"))
    Image.fromarray(gt_view_c).save(os.path.join(output_dir,   "05c_counties_gt.png"))
    Image.fromarray(compose_three_panel(
        pre_view_c, post_view_c, gt_view_c,
        titles=("Counties: pre-resolve", "Counties: after ChatGPT overlap resolve", "Counties: ground truth"),
    )).save(os.path.join(output_dir, "06_comparison_counties.png"))

    print("[16] Rendering township comparison...")
    pre_view_t  = render_masks_for_comparison(image_rgb, township_pre_clean)
    post_view_t = render_masks_for_comparison(image_rgb, township_post_clean)
    gt_view_t   = render_masks_for_comparison(image_rgb, township_gt_clean)
    Image.fromarray(pre_view_t).save(os.path.join(output_dir,  "08a_townships_pre_resolve.png"))
    Image.fromarray(post_view_t).save(os.path.join(output_dir, "08b_townships_post_resolve.png"))
    Image.fromarray(gt_view_t).save(os.path.join(output_dir,   "08c_townships_gt.png"))
    Image.fromarray(compose_three_panel(
        pre_view_t, post_view_t, gt_view_t,
        titles=("Townships: pre-resolve", "Townships: after ChatGPT overlap resolve", "Townships: ground truth"),
    )).save(os.path.join(output_dir, "09_comparison_townships.png"))

    # ================== IoU report ==================
    print("\n[17] IoU report...")
    county_iou   = iou_report(county_pre_clean,   county_post_clean,   county_gt_clean,   "counties")
    township_iou = iou_report(township_pre_clean, township_post_clean, township_gt_clean, "townships")

    # ================== Save per-mask masks ==================
    masks_root = os.path.join(output_dir, "masks")
    for sub, masks in [
        ("counties_pre",   county_pre_clean),
        ("counties_post",  county_post_clean),
        ("townships_pre",  township_pre_clean),
        ("townships_post", township_post_clean),
    ]:
        d = os.path.join(masks_root, sub)
        os.makedirs(d, exist_ok=True)
        for name, m in masks.items():
            Image.fromarray((m.astype(np.uint8) * 255)).save(
                os.path.join(d, f"{safe_filename(name)}.png"))

    # ================== Meta ==================
    meta = {
        "image_path": IMAGE_PATH,
        "output_dir": output_dir,
        "image_shape_hw": [H, W],
        "threshold": THRESHOLD,
        "n_detections_total": len(dets),
        "n_detections_county": n_county_d,
        "n_detections_township": n_town_d,
        "n_kept_after_filter": len(kept_dets),
        "chatgpt_filter": filter_meta,
        "county_overlap": {
            "components": [
                {"id": c["id"], "candidates": c["candidates"], "area": c["area"],
                 "centroid_xy": c["centroid_xy"], "bbox_xyxy": c["bbox_xyxy"]}
                for c in county_overlaps
            ],
            "decisions": county_decisions,
            "fallbacks": county_fallbacks,
            "resolve_meta": county_resolve_meta,
        },
        "township_overlap": {
            "components": [
                {"id": c["id"], "candidates": c["candidates"], "area": c["area"],
                 "centroid_xy": c["centroid_xy"], "bbox_xyxy": c["bbox_xyxy"]}
                for c in township_overlaps
            ],
            "decisions": township_decisions,
            "fallbacks": township_fallbacks,
            "resolve_meta": township_resolve_meta,
        },
        "ground_truth": {
            "county_status": gt_county_status,
            "township_status": gt_township_status,
            "n_county_gt": len(gt_county_masks),
            "n_township_gt": len(gt_township_masks),
        },
        "county_iou": county_iou,
        "township_iou": township_iou,
        "denoise_stats": {
            "county_pre": county_pre_stats,
            "county_post": county_post_stats,
            "county_gt": county_gt_stats,
            "township_pre": township_pre_stats,
            "township_post": township_post_stats,
            "township_gt": township_gt_stats,
        },
        "outputs": {
            "raw_image": "01_raw_image.png",
            "all_detections_overlay": "02_all_detections.png",
            "kept_detections_overlay": "03_kept_detections.png",
            "county_overlap_inputs": ["04_county_overlap_a_masks.png",
                                      "04_county_overlap_b_overlaps.png"],
            "counties_pre_resolve": "05a_counties_pre_resolve.png",
            "counties_post_resolve": "05b_counties_post_resolve.png",
            "counties_gt": "05c_counties_gt.png",
            "comparison_counties": "06_comparison_counties.png",
            "township_overlap_inputs": ["07_township_overlap_a_masks.png",
                                        "07_township_overlap_b_overlaps.png"],
            "townships_pre_resolve": "08a_townships_pre_resolve.png",
            "townships_post_resolve": "08b_townships_post_resolve.png",
            "townships_gt": "08c_townships_gt.png",
            "comparison_townships": "09_comparison_townships.png",
            "masks_dir": "masks",
            "filter_raw_response": "chatgpt_filter_raw_response.txt",
            "county_resolve_raw_response": "04_county_overlap_chatgpt_raw_response.txt",
            "township_resolve_raw_response": "07_township_overlap_chatgpt_raw_response.txt",
        },
        "config": {
            "OVERLAP_MIN_PIXELS": OVERLAP_MIN_PIXELS,
            "RESOLVE_COUNTY_OVERLAPS": RESOLVE_COUNTY_OVERLAPS,
            "RESOLVE_TOWNSHIP_OVERLAPS": RESOLVE_TOWNSHIP_OVERLAPS,
            "CHATGPT_ENDPOINT": CHATGPT_ENDPOINT,
            "CHATGPT_DEPLOYMENT": CHATGPT_DEPLOYMENT,
            "NON_COUNTY_CLASS_NAMES": sorted(NON_COUNTY_CLASS_NAMES),
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
