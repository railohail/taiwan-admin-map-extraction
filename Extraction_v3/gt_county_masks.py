"""
Fixed ground-truth county-mask loader.

The original load_ground_truth_county_masks (extract_counties_with_gemini_filter.py)
resolves township names that exist in multiple counties (中山區/中正區/信義區/大安區/
北區/南區/東區/西區) by picking the alphabetically first candidate county. On e.g.
hier_10001-1 that assigns Taipei City's 大安區 to 臺中市 and its 中山/中正/信義 to
基隆市, corrupting the GT masks of every county involved.

This version disambiguates spatially: an ambiguous township is assigned to the
candidate county whose mask (built from that county's direct annotation plus its
unambiguous townships on the same image) it overlaps most. If no candidate has
any overlap, the township is skipped rather than guessed.

Kept in a separate module so the (shared, currently-in-use-by-live-runs) original
is untouched; swap the implementation there only when no eval run is in flight.
"""

import os
import json

import cv2
import numpy as np


def _polys_to_mask(seg, H, W):
    if isinstance(seg, str):
        try:
            seg = json.loads(seg)
        except json.JSONDecodeError:
            return None
    if not isinstance(seg, list):
        return None
    m = np.zeros((H, W), dtype=np.uint8)
    for poly in seg:
        if isinstance(poly, list) and len(poly) >= 6:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
    return m if m.any() else None


def load_ground_truth_county_masks_fixed(coco_path, image_filename, county_set,
                                         township_to_county, H, W):
    """Drop-in replacement for load_ground_truth_county_masks (same signature,
    same (masks, status) return)."""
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

    def add(name, mask):
        if name not in county_masks:
            county_masks[name] = np.zeros((H, W), dtype=np.uint8)
        county_masks[name] |= mask

    # Pass 1: direct county annotations + unambiguous townships.
    ambiguous = []  # (township_name, candidates, mask)
    for ann in coco["annotations"]:
        if ann.get("image_id") != image_id:
            continue
        cat_name = cat_id_to_name.get(ann.get("category_id"))
        if not cat_name:
            continue
        if cat_name in county_set:
            m = _polys_to_mask(ann.get("segmentation"), H, W)
            if m is not None:
                add(cat_name, m)
        elif cat_name in township_to_county:
            candidates = township_to_county[cat_name]
            m = _polys_to_mask(ann.get("segmentation"), H, W)
            if m is None:
                continue
            if len(candidates) == 1:
                add(candidates[0], m)
            else:
                ambiguous.append((cat_name, candidates, m))

    # Pass 2: ambiguous townships -> candidate county with max spatial overlap.
    for _name, candidates, m in ambiguous:
        best, best_ov = None, 0
        for cand in candidates:
            if cand in county_masks:
                ov = int((county_masks[cand] & m).sum())
                if ov > best_ov:
                    best, best_ov = cand, ov
        if best is not None:
            add(best, m)
        # else: no candidate county present on this image -> skip, don't guess.

    return ({n: m.astype(bool) for n, m in county_masks.items() if m.any()},
            "ok" if county_masks else "no_county_or_township_annotations_for_image")
