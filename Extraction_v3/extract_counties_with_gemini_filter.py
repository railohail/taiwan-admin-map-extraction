"""
Refine a Taiwan map down to the COUNTY level.

Pipeline:
1. Run the joint county+township model on the raw image.
2. Send the raw image (with all detection boxes drawn on top) to Gemini, ask it
   to read the visible map text/labels and flag detections whose name clearly
   contradicts the labels in that area.
3. For every surviving detection, union it into the per-county mask:
     - township detection -> looked up via the shapefile DBF (TOWNNAME -> COUNTYNAME)
     - county detection -> used directly
4. Render an output image that shows ONLY the per-county polygons (rest of the
   image is dimmed) and save per-county masks + metadata.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
import json
import re
import colorsys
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
)

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ============== FIXED CONFIG ==============
IMAGE_PATH    = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan/valid/hier_combined_N_Changhua_County106_modified_noise_clean_win1_y_80_x_50.png"
DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
CHECKPOINT    = "/home/railohail/sub2sup_plus/output_seg2xl_joint_full_taiwan/checkpoint_best_total.pth"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_refine_output"
PRESERVE_EXISTING_OUTPUT = True
THRESHOLD     = 0.2
GEMINI_MODEL  = "gemini-3.1-pro-preview"
# Down-scale longest side before sending to Gemini (full Taiwan PNGs are huge).
GEMINI_MAX_DIM = 2048
COUNTY_FILL_ALPHA = 0.40   # translucency of the colored fill on top of the raw image
COUNTY_OUTLINE_PX = 4
CJK_FONT_PATH = "/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf"
LABEL_FONT_SIZE = 28
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"  # under DATASET_DIR/valid/
COMPARISON_MAX_PANEL_WIDTH = 1600
COMPARISON_TITLE_FONT_SIZE = 36
# Noise removal applied to BOTH prediction and GT per-county masks.
# A connected component is kept if size >= max(MIN_PIXELS, FRACTION * largest_component_in_that_county).
NOISE_MIN_COMPONENT_PIXELS = 800
NOISE_MIN_COMPONENT_FRACTION_OF_LARGEST = 0.05
NOISE_DROP_EMPTY_COUNTIES = True  # if a county becomes empty after cleaning, drop it
# Whole-county noise filter: drop a county whose TOTAL mask area is below
# max(NOISE_MIN_COUNTY_PIXELS, NOISE_MIN_COUNTY_FRACTION_OF_LARGEST * largest_county_area).
NOISE_MIN_COUNTY_PIXELS = 5000
NOISE_MIN_COUNTY_FRACTION_OF_LARGEST = 0.03
# Class names that are NOT real counties; never rendered in the comparison.
# (The dataset has a literal "noise" class in categories_l0.)
NON_COUNTY_CLASS_NAMES = {"noise"}
# ===========================================


def build_class_names(dataset_dir):
    cats = load_joint_categories(os.path.join(dataset_dir, "valid"))
    counties  = [c["name"] for c in cats["categories_l0"]]
    townships = [t["name"] for t in cats["categories_l1"]]
    return counties + townships, len(counties)


def prepare_output_dir(base_dir, preserve_existing=True):
    if not preserve_existing or not os.path.exists(base_dir):
        os.makedirs(base_dir, exist_ok=True)
        return base_dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{base_dir}_{stamp}"
    os.makedirs(output_dir, exist_ok=False)
    return output_dir


def build_township_to_county_map(dbf_path):
    _fields, records = load_dbf_records(dbf_path)
    mapping = {}
    for record in records:
        town = record.get("TOWNNAME")
        county = record.get("COUNTYNAME")
        if not town or not county:
            continue
        # If the same township name appears in multiple counties (rare but
        # possible), keep all candidates so we can disambiguate later.
        mapping.setdefault(town, set()).add(county)
    return {k: sorted(v) for k, v in mapping.items()}


def collect_detections(detections, class_names, n_counties):
    """Return [{index, kind, name, confidence, bbox(xyxy ints), mask}]."""
    out = []
    for i in range(len(detections)):
        cid = int(detections.class_id[i])
        if not (0 <= cid < len(class_names)):
            continue
        kind = "county" if cid < n_counties else "township"
        x1, y1, x2, y2 = (int(round(v)) for v in detections.xyxy[i].tolist())
        out.append({
            "index": i,
            "class_id": cid,
            "kind": kind,
            "name": class_names[cid],
            "confidence": float(detections.confidence[i]),
            "bbox_xyxy": [x1, y1, x2, y2],
            "mask": np.asarray(detections.mask[i]).astype(bool),
        })
    return out


def color_for_label(label):
    """Stable pastel-ish color per label (BGR for cv2 drawing)."""
    h = (abs(hash(label)) % 1000) / 1000.0
    r, g, b = colorsys.hls_to_rgb(h, 0.55, 0.85)
    return (int(b * 255), int(g * 255), int(r * 255))


def draw_detection_overlay(image_rgb, dets, color_by_kind=True):
    """Return an RGB image with every detection box+label drawn on it."""
    canvas = image_rgb.copy()
    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    for d in dets:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        if color_by_kind:
            color = (60, 60, 220) if d["kind"] == "county" else (60, 200, 60)  # BGR
        else:
            color = color_for_label(d["name"])
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
        label = f"#{d['index']} {d['kind'][0]}:{d['name']} {d['confidence']:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(0, y1 - 4)
        cv2.rectangle(bgr, (x1, ty - th - base), (x1 + tw + 4, ty + base), color, -1)
        cv2.putText(bgr, label, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_for_gemini(image_rgb, max_dim):
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image_rgb, 1.0
    scale = max_dim / float(longest)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def clean_json_text(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def parse_gemini_filter_response(raw):
    """Expect { "remove": [{"index": int, "reason": str}, ...] } (keep is implicit)."""
    text = clean_json_text(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # Fallback: pluck integers out of the text and treat them as remove indices.
        nums = [int(n) for n in re.findall(r'"index"\s*:\s*(-?\d+)', text)]
        if not nums:
            nums = [int(n) for n in re.findall(r"\b(\d+)\b", text)]
        return {"remove_indices": sorted(set(nums)),
                "removals": [{"index": n, "reason": "fallback-parsed"} for n in sorted(set(nums))],
                "parse_method": "regex_fallback",
                "json_error": str(exc)}

    removals = data.get("remove") or data.get("removals") or []
    remove_indices = []
    cleaned_removals = []
    for item in removals:
        if isinstance(item, dict) and "index" in item:
            try:
                idx = int(item["index"])
            except (TypeError, ValueError):
                continue
            remove_indices.append(idx)
            cleaned_removals.append({"index": idx, "reason": str(item.get("reason", ""))})
        elif isinstance(item, int):
            remove_indices.append(int(item))
            cleaned_removals.append({"index": int(item), "reason": ""})
    return {"remove_indices": sorted(set(remove_indices)),
            "removals": cleaned_removals,
            "parse_method": "json"}


def filter_detections_with_gemini(image_rgb, dets, output_dir):
    """Send the annotated image + detection list to Gemini and ask which to drop."""
    if not dets:
        return set(), {"called": False, "reason": "no_detections"}

    annotated_rgb = draw_detection_overlay(image_rgb, dets, color_by_kind=True)
    Image.fromarray(annotated_rgb).save(os.path.join(output_dir, "02_all_detections.png"))

    raw_resized, scale_raw = resize_for_gemini(image_rgb, GEMINI_MAX_DIM)
    annotated_resized, _   = resize_for_gemini(annotated_rgb, GEMINI_MAX_DIM)

    detection_table = [
        {
            "index": d["index"],
            "kind": d["kind"],
            "predicted_name": d["name"],
            "confidence": round(d["confidence"], 3),
            "bbox_xyxy_px": d["bbox_xyxy"],
        }
        for d in dets
    ]

    prompt_text = f"""
**ROLE**
You are reviewing detections produced by an object-detection model on a Taiwan
administrative map. Each detection has a predicted name (a county or township
name in Traditional Chinese) and a bounding box.

**INPUTS**
- Image 1: the raw map (resized; bboxes given in ORIGINAL pixel coords).
- Image 2: the same map with every detection drawn:
  - Red boxes  = county-level predictions
  - Green boxes = township-level predictions
  - Each box is labeled "#<index> <kind>:<name> <conf>".
- A JSON list of detections, identical to what is drawn.

**TASK**
Use the visible TEXT LABELS printed on the map (place names, district names,
county names) to spot detections that are obviously wrong. A detection is
"obviously wrong" when:
  - the predicted name clearly disagrees with the labels visible inside or
    immediately around its bounding box, or
  - the box sits on plain background / sea / off-map area with no related label,
    or
  - the box covers a totally different administrative unit than what its name
    implies (e.g. predicted township is a neighbour of the township whose label
    actually appears in the box).

Be CONSERVATIVE: only remove detections you are confident are wrong from the
text alone. If you cannot read a relevant label, KEEP the detection.

**OUTPUT**
Strict JSON, no commentary, no code fences:
{{
  "remove": [
    {{"index": <int>, "reason": "<short explanation grounded in visible text>"}}
    , ...
  ]
}}
Detections not listed in "remove" are implicitly kept.

**DETECTIONS**
{json.dumps(detection_table, ensure_ascii=False, indent=2)}
""".strip()

    from Extraction_v3.vlm_provider import generate as vlm_generate
    raw = vlm_generate([
        prompt_text,
        "Image 1 (raw map):", Image.fromarray(raw_resized),
        "Image 2 (map with all detections):", Image.fromarray(annotated_resized),
    ])
    with open(os.path.join(output_dir, "gemini_filter_raw_response.txt"), "w", encoding="utf-8") as f:
        f.write(raw)

    parsed = parse_gemini_filter_response(raw)
    remove_set = set(parsed["remove_indices"])
    meta = {
        "called": True,
        "model": GEMINI_MODEL,
        "image_resize_scale": scale_raw,
        "n_detections": len(dets),
        "n_removed": len(remove_set),
        "remove_indices": sorted(remove_set),
        "removals": parsed["removals"],
        "parse_method": parsed.get("parse_method"),
        "json_error": parsed.get("json_error"),
    }
    return remove_set, meta


def resolve_county_for_township(town_name, township_to_county, county_detections_by_name):
    """Pick a single county for a township detection.

    If the township appears in multiple counties (rare), prefer one that has a
    matching county detection in this image; otherwise use the first.
    """
    candidates = township_to_county.get(town_name) or []
    if not candidates:
        return None, "township_not_in_dbf"
    if len(candidates) == 1:
        return candidates[0], "unique_dbf_match"
    overlap = [c for c in candidates if c in county_detections_by_name]
    if overlap:
        return overlap[0], "disambiguated_via_county_detection"
    return candidates[0], "ambiguous_first_match"


def aggregate_per_county(dets, kept_indices, township_to_county, H, W):
    """Build per-county union masks and the composition log."""
    kept_dets = [d for d in dets if d["index"] in kept_indices]
    county_detections_by_name = {d["name"]: d for d in kept_dets if d["kind"] == "county"}

    per_county = {}  # name -> {"mask": ..., "components": [...]}
    unmapped = []

    def add(county_name, source_kind, source):
        if county_name not in per_county:
            per_county[county_name] = {
                "mask": np.zeros((H, W), dtype=bool),
                "components": [],
            }
        per_county[county_name]["mask"] |= source["mask"]
        per_county[county_name]["components"].append({
            "detection_index": source["index"],
            "kind": source_kind,
            "name": source["name"],
            "confidence": source["confidence"],
        })

    for d in kept_dets:
        if d["kind"] == "county":
            add(d["name"], "county_detection", d)
        else:
            county, how = resolve_county_for_township(
                d["name"], township_to_county, county_detections_by_name
            )
            if county is None:
                unmapped.append({
                    "detection_index": d["index"],
                    "name": d["name"],
                    "reason": how,
                })
                continue
            add(county, f"township_via_dbf:{how}", d)

    return per_county, unmapped


def _load_cjk_font(size):
    try:
        return ImageFont.truetype(CJK_FONT_PATH, size=size)
    except (OSError, IOError):
        return ImageFont.load_default()


def render_counties_only(image_rgb, per_county):
    """Raw image with translucent per-county color fills + outlines + CJK labels."""
    H, W = image_rgb.shape[:2]
    out_rgb = image_rgb.copy()

    # 1. Translucent color fills (vectorized blend, raw image stays fully visible).
    union_mask = np.zeros((H, W), dtype=bool)
    label_anchors = []  # (county_name, cx, cy, color_rgb)
    for county_name, info in per_county.items():
        mask = info["mask"]
        if not mask.any():
            continue
        union_mask |= mask
        color_bgr = color_for_label(county_name)
        color_rgb = np.array([color_bgr[2], color_bgr[1], color_bgr[0]], dtype=np.float32)

        out_rgb[mask] = (
            COUNTY_FILL_ALPHA * color_rgb +
            (1.0 - COUNTY_FILL_ALPHA) * out_rgb[mask].astype(np.float32)
        ).astype(np.uint8)

        # Outline + label anchor (largest contour centroid).
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bgr_view = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        cv2.drawContours(bgr_view, contours, -1, color_bgr, COUNTY_OUTLINE_PX)
        out_rgb = cv2.cvtColor(bgr_view, cv2.COLOR_BGR2RGB)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                label_anchors.append((county_name, cx, cy,
                                      (int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2]))))

    # 2. CJK labels via PIL (cv2.putText cannot render Chinese).
    pil = Image.fromarray(out_rgb)
    draw = ImageDraw.Draw(pil)
    font = _load_cjk_font(LABEL_FONT_SIZE)
    for name, cx, cy, color in label_anchors:
        bbox = draw.textbbox((0, 0), name, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x0 = cx - tw // 2 - 6
        y0 = cy - th // 2 - 4
        x1 = cx + tw // 2 + 6
        y1 = cy + th // 2 + 4
        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0, 255))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        draw.text((cx - tw // 2 - bbox[0], cy - th // 2 - bbox[1]),
                  name, fill=(255, 255, 255), font=font)
    return np.array(pil), union_mask


def remove_small_components(mask, min_pixels, min_fraction_of_largest):
    """Drop disconnected components smaller than max(min_pixels, frac * largest)."""
    if not mask.any():
        return mask, {"kept": 0, "dropped": 0, "largest_px": 0, "threshold_px": 0}
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n_labels <= 1:
        return mask, {"kept": 0, "dropped": 0, "largest_px": 0, "threshold_px": 0}
    sizes = stats[1:, cv2.CC_STAT_AREA]  # skip the background label
    largest = int(sizes.max())
    threshold = max(int(min_pixels), int(min_fraction_of_largest * largest))
    keep = np.zeros_like(mask, dtype=bool)
    kept = dropped = 0
    for i, sz in enumerate(sizes, start=1):
        if sz >= threshold:
            keep |= (labels == i)
            kept += 1
        else:
            dropped += 1
    return keep, {"kept": kept, "dropped": dropped,
                  "largest_px": largest, "threshold_px": threshold}


def denoise_county_dict(masks_by_county, label):
    """Two-stage denoise:
      1. drop small components inside each county mask
      2. drop whole counties whose total area is below the size threshold
    """
    # Stage 1 - per-mask component cleaning.
    stage1 = {}
    stats = {}
    for name, mask in masks_by_county.items():
        cleaned_mask, s = remove_small_components(
            mask,
            NOISE_MIN_COMPONENT_PIXELS,
            NOISE_MIN_COMPONENT_FRACTION_OF_LARGEST,
        )
        if NOISE_DROP_EMPTY_COUNTIES and not cleaned_mask.any():
            stats[name] = {**s, "dropped_county": True, "reason": "empty_after_component_cleaning"}
            continue
        stage1[name] = cleaned_mask
        stats[name] = s

    # Stage 2 - whole-county area filter (only meaningful if we have any survivors).
    cleaned = {}
    if stage1:
        county_areas = {n: int(m.sum()) for n, m in stage1.items()}
        largest_area = max(county_areas.values())
        county_threshold = max(
            NOISE_MIN_COUNTY_PIXELS,
            int(NOISE_MIN_COUNTY_FRACTION_OF_LARGEST * largest_area),
        )
        for name, mask in stage1.items():
            area = county_areas[name]
            stats[name]["total_area_px"] = area
            stats[name]["county_area_threshold_px"] = county_threshold
            if area < county_threshold:
                stats[name]["dropped_county"] = True
                stats[name]["reason"] = f"county_area_below_threshold ({area} < {county_threshold})"
                continue
            cleaned[name] = mask

    n_drop_components = sum(v.get("dropped", 0) for v in stats.values())
    n_drop_counties = sum(1 for v in stats.values() if v.get("dropped_county"))
    print(f"    [{label}] {len(masks_by_county)} -> {len(cleaned)} counties "
          f"(dropped {n_drop_counties} whole counties, {n_drop_components} sub-components)")
    return cleaned, stats


def load_ground_truth_county_masks(coco_path, image_filename, county_set,
                                   township_to_county, H, W):
    """Per-county GT masks built from the COCO annotations.

    Delegates to gt_county_masks.load_ground_truth_county_masks_fixed, which
    disambiguates township names that exist in multiple counties (中山區 etc.)
    by spatial overlap instead of the old alphabetical-first pick that created
    phantom counties (e.g. 臺中市 on a Taipei map). Kept as the single entry
    point so every caller scores against the same GT.
    """
    from Extraction_v3.gt_county_masks import load_ground_truth_county_masks_fixed
    return load_ground_truth_county_masks_fixed(
        coco_path, image_filename, county_set, township_to_county, H, W)


def _load_ground_truth_county_masks_legacy(coco_path, image_filename, county_set,
                                           township_to_county, H, W):
    """Old implementation (alphabetical-first for ambiguous townships). Kept
    only for reproducing pre-fix numbers; do not use for new evaluations."""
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

    county_masks = {}

    def fillpoly(name, seg):
        if isinstance(seg, str):
            try:
                seg = json.loads(seg)
            except json.JSONDecodeError:
                return
        if not isinstance(seg, list):
            return
        if name not in county_masks:
            county_masks[name] = np.zeros((H, W), dtype=np.uint8)
        m = county_masks[name]
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6:
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(m, [pts], 1)

    for ann in coco["annotations"]:
        if ann.get("image_id") != image_id:
            continue
        cat_name = cat_id_to_name.get(ann.get("category_id"))
        if not cat_name:
            continue
        if cat_name in county_set:
            fillpoly(cat_name, ann.get("segmentation"))
        elif cat_name in township_to_county:
            candidates = township_to_county[cat_name]
            fillpoly(candidates[0], ann.get("segmentation"))
        # else: unknown name (probably a township that's not in the DBF) - skip.

    return ({n: m.astype(bool) for n, m in county_masks.items() if m.any()},
            "ok" if county_masks else "no_county_or_township_annotations_for_image")


def compose_three_panel(raw_rgb, result_rgb, gt_rgb, titles=("Raw", "Refined", "Ground truth")):
    """Stack three same-shape RGB images side-by-side with titles on top."""
    h, w = raw_rgb.shape[:2]
    panel_w = min(COMPARISON_MAX_PANEL_WIDTH, w)
    if panel_w != w:
        scale = panel_w / float(w)
        panel_h = int(round(h * scale))
        raw_rgb    = cv2.resize(raw_rgb,    (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        result_rgb = cv2.resize(result_rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        gt_rgb     = cv2.resize(gt_rgb,     (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    else:
        panel_h = h

    title_band = 60
    canvas = np.full((panel_h + title_band, panel_w * 3, 3), 255, dtype=np.uint8)
    canvas[title_band:, 0:panel_w]                 = raw_rgb
    canvas[title_band:, panel_w:panel_w * 2]       = result_rgb
    canvas[title_band:, panel_w * 2:panel_w * 3]   = gt_rgb

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    font = _load_cjk_font(COMPARISON_TITLE_FONT_SIZE)
    for i, t in enumerate(titles):
        bbox = draw.textbbox((0, 0), t, font=font)
        tw = bbox[2] - bbox[0]
        x = i * panel_w + (panel_w - tw) // 2
        draw.text((x, 12), t, fill=(0, 0, 0), font=font)
    return np.array(pil)


def safe_filename(name):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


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

    print("[6] Asking Gemini to filter detections from the raw image...")
    remove_set, gemini_meta = filter_detections_with_gemini(image_rgb, dets, output_dir)
    print(f"    Gemini flagged {len(remove_set)} detections to remove")
    for r in gemini_meta.get("removals", [])[:20]:
        try:
            d = next(x for x in dets if x["index"] == r["index"])
            print(f"      remove #{r['index']} ({d['kind']}:{d['name']}) -- {r.get('reason','')}")
        except StopIteration:
            print(f"      remove #{r['index']} (unknown index) -- {r.get('reason','')}")

    kept_indices = {d["index"] for d in dets} - remove_set
    kept_dets = [d for d in dets if d["index"] in kept_indices]
    print(f"    {len(kept_dets)} detections kept")

    kept_overlay = draw_detection_overlay(image_rgb, kept_dets, color_by_kind=True)
    Image.fromarray(kept_overlay).save(os.path.join(output_dir, "03_kept_detections.png"))

    print("[7] Aggregating to per-county masks...")
    per_county, unmapped = aggregate_per_county(dets, kept_indices, township_to_county, H, W)
    print(f"    {len(per_county)} counties built")
    if unmapped:
        print(f"    {len(unmapped)} township detections could not be mapped to a county:")
        for u in unmapped[:10]:
            print(f"      #{u['detection_index']}  {u['name']}  ({u['reason']})")

    print("[8] Loading ground-truth county masks...")
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    county_set = set(class_names[:n_counties])
    gt_county_masks, gt_status = load_ground_truth_county_masks(
        coco_ann_path, Path(IMAGE_PATH).name, county_set, township_to_county, H, W,
    )
    print(f"    GT status: {gt_status}; {len(gt_county_masks)} counties")

    print("[9] Removing noise components from predicted and GT county masks...")
    excluded_pred = sorted(set(per_county.keys()) & NON_COUNTY_CLASS_NAMES)
    excluded_gt   = sorted(set(gt_county_masks.keys()) & NON_COUNTY_CLASS_NAMES)
    if excluded_pred:
        print(f"    excluding non-county classes from predicted: {excluded_pred}")
    if excluded_gt:
        print(f"    excluding non-county classes from ground truth: {excluded_gt}")
    pred_masks_only = {n: info["mask"] for n, info in per_county.items()
                       if n not in NON_COUNTY_CLASS_NAMES}
    gt_county_masks = {n: m for n, m in gt_county_masks.items()
                       if n not in NON_COUNTY_CLASS_NAMES}
    pred_clean, pred_clean_stats = denoise_county_dict(pred_masks_only, "predicted")
    gt_clean, gt_clean_stats = denoise_county_dict(gt_county_masks, "ground_truth")

    # Rebuild per_county against cleaned masks (preserving the components log).
    per_county = {
        n: {"mask": pred_clean[n], "components": per_county[n]["components"]}
        for n in pred_clean
    }
    gt_county_masks = gt_clean

    print("[10] Rendering county-only view (predicted)...")
    final_view, _union = render_counties_only(image_rgb, per_county)
    Image.fromarray(final_view).save(os.path.join(output_dir, "04_counties_only.png"))

    masks_dir = os.path.join(output_dir, "county_masks")
    os.makedirs(masks_dir, exist_ok=True)
    for county_name, info in per_county.items():
        out_path = os.path.join(masks_dir, f"{safe_filename(county_name)}.png")
        Image.fromarray((info["mask"].astype(np.uint8) * 255)).save(out_path)

    print("[11] Rendering county-only view (ground truth)...")
    gt_per_county = {n: {"mask": m, "components": []} for n, m in gt_county_masks.items()}
    gt_view, _ = render_counties_only(image_rgb, gt_per_county)
    Image.fromarray(gt_view).save(os.path.join(output_dir, "05_ground_truth.png"))

    print("[12] Composing 3-panel comparison...")
    comparison = compose_three_panel(
        image_rgb, final_view, gt_view,
        titles=("Raw image", "Refined (Gemini-filtered, denoised)", "Ground truth (denoised)"),
    )
    Image.fromarray(comparison).save(os.path.join(output_dir, "06_comparison.png"))

    iou_per_county = {}
    common = sorted(set(per_county.keys()) & set(gt_county_masks.keys()))
    for name in common:
        iou_per_county[name] = float(iou(per_county[name]["mask"], gt_county_masks[name]))
    only_pred = sorted(set(per_county.keys()) - set(gt_county_masks.keys()))
    only_gt   = sorted(set(gt_county_masks.keys()) - set(per_county.keys()))
    if iou_per_county:
        mean_iou = float(np.mean(list(iou_per_county.values())))
        print(f"    Mean IoU over {len(iou_per_county)} matched counties: {mean_iou:.3f}")
        for name in common:
            print(f"      {name}: IoU={iou_per_county[name]:.3f}")
    if only_pred:
        print(f"    Predicted-only counties: {only_pred}")
    if only_gt:
        print(f"    GT-only counties: {only_gt}")

    meta = {
        "image_path": IMAGE_PATH,
        "output_dir": output_dir,
        "image_shape_hw": [H, W],
        "threshold": THRESHOLD,
        "n_detections_total": len(dets),
        "n_detections_county": n_county_d,
        "n_detections_township": n_town_d,
        "gemini_filter": gemini_meta,
        "n_kept_after_filter": len(kept_dets),
        "kept_detections": [
            {"index": d["index"], "kind": d["kind"], "name": d["name"],
             "confidence": d["confidence"], "bbox_xyxy": d["bbox_xyxy"]}
            for d in kept_dets
        ],
        "removed_detections": [
            {"index": d["index"], "kind": d["kind"], "name": d["name"],
             "confidence": d["confidence"], "bbox_xyxy": d["bbox_xyxy"]}
            for d in dets if d["index"] in remove_set
        ],
        "counties": {
            name: {
                "area_px": int(info["mask"].sum()),
                "components": info["components"],
            }
            for name, info in per_county.items()
        },
        "unmapped_townships": unmapped,
        "outputs": {
            "raw_image": "01_raw_image.png",
            "all_detections_overlay": "02_all_detections.png",
            "kept_detections_overlay": "03_kept_detections.png",
            "counties_only": "04_counties_only.png",
            "ground_truth": "05_ground_truth.png",
            "comparison": "06_comparison.png",
            "county_masks_dir": "county_masks",
            "gemini_filter_raw": "gemini_filter_raw_response.txt",
        },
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
            "drop_empty_counties": NOISE_DROP_EMPTY_COUNTIES,
            "non_county_class_names": sorted(NON_COUNTY_CLASS_NAMES),
            "excluded_predicted": excluded_pred,
            "excluded_ground_truth": excluded_gt,
            "predicted": pred_clean_stats,
            "ground_truth": gt_clean_stats,
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
