"""
Gemini overlap-resolve, SEAM-AWARE variant.

Same pipeline as Extraction_v3/extract_counties_with_gemini_overlap_resolve.py
(filter -> per-county/township masks -> Gemini overlap decisions -> apply ->
denoise -> GT compare), but the apply step is replaced:

  apply_overlap_decisions            (original winner-takes-all)
        ->
  apply_overlap_decisions_seam_aware (this file)

For each overlap component:
  * duplicate / containment  -> winner-takes-all using the Gemini decision
    (this is where a wrong/duplicate detection still gets cleaned away).
  * shared border "seam"     -> the contested strip is SPLIT between the
    candidates with an edge-aware watershed: each candidate's exclusive core
    seeds a basin and the cut snaps onto the boundary actually drawn on the
    map (river / road / printed border), falling back to a distance-transform
    (Voronoi) midline where no clear edge exists.

This kills the "straight blob" artifact where a whole shared border got
assigned to one side. Every pure / Gemini helper is reused from the existing
Extraction_v3 modules; only the apply function + main() live here.

Run:  python Extraction_v3/extract_counties_with_gemini_overlap_resolve_seam.py
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SUB2SUP = "/home/railohail/sub2sup_plus"
sys.path.insert(0, os.path.join(SUB2SUP, "src"))
sys.path.insert(0, os.path.join(SUB2SUP, "scripts"))

from extract_township_mask_and_fit_shapefile import load_model, iou  # noqa: F401

# Make `Extraction_v3` importable as a namespace package.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# --- pure / orchestration helpers (filter side) ---
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    prepare_output_dir,
    build_township_to_county_map,
    collect_detections,
    draw_detection_overlay,
    filter_detections_with_gemini,
    aggregate_per_county,
    denoise_county_dict,
    load_ground_truth_county_masks,
    compose_three_panel,
    safe_filename,
)

# --- pure / Gemini helpers (overlap side) reused verbatim ---
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    find_overlap_components,
    resolve_overlaps_with_gemini,
    build_per_township_masks,
    load_ground_truth_township_masks,
    render_masks_for_comparison,
    denoise_components_only,
    iou_report,
    GEMINI_MODEL,
)

# ============== FIXED CONFIG ==============
IMAGE_PATH    = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan/valid/hier_combined_taipei_up_modified_noise_clean_win1_xy_100.png"
DATASET_DIR   = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan"
CHECKPOINT    = "/home/railohail/sub2sup_plus/output_seg2xl_joint_full_taiwan/checkpoint_best_total.pth"
TOWNSHIP_DBF  = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.dbf"
OUTPUT_DIR    = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/county_overlap_resolve_output_seam"
PRESERVE_EXISTING_OUTPUT = True
THRESHOLD     = 0.2
COCO_ANN_FILENAME = "_annotations_joint_seg.coco.json"

OVERLAP_MIN_PIXELS         = 200
RESOLVE_COUNTY_OVERLAPS    = True
RESOLVE_TOWNSHIP_OVERLAPS  = True
NON_COUNTY_CLASS_NAMES     = {"noise"}

# --- seam-split tuning -------------------------------------------------------
# An overlap component is a "duplicate / containment" (winner-takes-all is
# correct) when the LEAST-exclusive candidate keeps less than this fraction of
# its own area outside the contested region. Above it, the component is a
# shared border "seam" and is split between candidates instead of won outright.
OVERLAP_DUPLICATE_EXCLUSIVE_RATIO = 0.15
OVERLAP_SPLIT_ROI_PAD = 64       # px padding around the seam bbox for watershed
OVERLAP_MARKER_ERODE_PX = 2      # shrink each candidate's core before seeding
OVERLAP_EDGE_BOOST = True        # deepen the watershed ridge along drawn borders
# ===========================================


def _voronoi_labels(shape, cores):
    """Per-pixel nearest-core label (1-based). cores: list of bool ROI arrays.
    Pixels equidistant/with no core fall to the first non-empty core."""
    H, W = shape
    best_d = np.full((H, W), np.inf, dtype=np.float32)
    best_k = np.zeros((H, W), dtype=np.int32)
    for k, core in enumerate(cores, start=1):
        if not core.any():
            continue
        d = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
        upd = d < best_d
        best_d[upd] = d[upd]
        best_k[upd] = k
    return best_k


def apply_overlap_decisions_seam_aware(masks_by_name, components, decisions,
                                       image_rgb=None, output_dir=None,
                                       debug_prefix="overlap"):
    """Return (cleaned_masks, fallback_log).

    Each overlap component is classified and resolved:

      * duplicate / containment  -> winner-takes-all using the VLM `decisions`
        (this is where a wrong/duplicate detection gets cleaned away).
      * shared border "seam"     -> the contested strip is SPLIT between the
        candidates with an edge-aware watershed: each candidate's exclusive
        core seeds a basin and the cut snaps onto the boundary actually drawn
        on the map (river / road / printed border), falling back to a
        distance-transform (Voronoi) midline where no clear edge exists.

    Winner-takes-all is also used when `image_rgb` is None (back-compat) or the
    seam cannot be seeded on both sides. `fallback_log` keeps an entry whenever
    a component used winner-takes-all because the decision was invalid/missing
    or the seam degenerated (preserves the existing "[warn] ... fallback" count).
    """
    cleaned = {n: m.copy() for n, m in masks_by_name.items()}
    fallback_log = []
    H, W = next(iter(masks_by_name.values())).shape if masks_by_name else (0, 0)

    edges_full = None
    if OVERLAP_EDGE_BOOST and image_rgb is not None:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        edges_full = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 120)

    debug_canvas = image_rgb.copy() if (image_rgb is not None and output_dir) else None
    palette = [(255, 80, 80), (80, 160, 255), (80, 220, 120),
               (240, 200, 60), (200, 100, 240)]

    for c in components:
        cid = c["id"]
        comp = c["mask"]
        cands = list(c["candidates"])
        chosen = decisions.get(cid)
        decision_invalid = chosen not in cands
        if decision_invalid:
            chosen = cands[0]
        comp_area = int(comp.sum())

        # Exclusive-area ratio per candidate (how much of its body is NOT
        # contested here). Low min => one mask is basically just this overlap.
        excl_ratio = {}
        for n in cands:
            a = int(masks_by_name[n].sum())
            excl_ratio[n] = 0.0 if a == 0 else float((masks_by_name[n] & ~comp).sum()) / a
        min_excl = min(excl_ratio.values()) if excl_ratio else 0.0

        # Strip the contested pixels from every candidate; we re-deal them below.
        for n in cands:
            cleaned[n] &= ~comp

        def winner_takes_all(reason):
            cleaned[chosen] |= comp
            fallback_log.append({"id": cid, "fallback_chosen": chosen,
                                 "candidates": cands, "reason": reason})

        # Duplicate / containment, or back-compat (no image): winner-takes-all.
        if image_rgb is None:
            winner_takes_all("no_image" if not decision_invalid else "invalid_decision")
            continue
        if min_excl < OVERLAP_DUPLICATE_EXCLUSIVE_RATIO:
            winner_takes_all("duplicate_or_containment"
                             if not decision_invalid else "invalid_decision")
            continue

        # ---- shared seam: edge-aware watershed split ----
        ys, xs = np.nonzero(comp)
        y0 = max(0, int(ys.min()) - OVERLAP_SPLIT_ROI_PAD)
        y1 = min(H, int(ys.max()) + 1 + OVERLAP_SPLIT_ROI_PAD)
        x0 = max(0, int(xs.min()) - OVERLAP_SPLIT_ROI_PAD)
        x1 = min(W, int(xs.max()) + 1 + OVERLAP_SPLIT_ROI_PAD)
        comp_roi = comp[y0:y1, x0:x1]

        cores = []
        for n in cands:
            core = (masks_by_name[n] & ~comp)[y0:y1, x0:x1].copy()
            if OVERLAP_MARKER_ERODE_PX > 0 and core.any():
                k = OVERLAP_MARKER_ERODE_PX * 2 + 1
                er = cv2.erode(core.astype(np.uint8),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                if er.any():
                    core = er.astype(bool)
            cores.append(core)

        if sum(cr.any() for cr in cores) < 2:
            # Only one side has a body locally -> it owns the strip.
            seeded = [cands[i] for i, cr in enumerate(cores) if cr.any()]
            if seeded:
                chosen = seeded[0]
            winner_takes_all("seam_unseeded")
            continue

        vor = _voronoi_labels(comp_roi.shape, cores)
        markers = np.zeros(comp_roi.shape, dtype=np.int32)
        for k, core in enumerate(cores, start=1):
            markers[core] = k

        elev = image_rgb[y0:y1, x0:x1].copy()
        if edges_full is not None:
            elev[edges_full[y0:y1, x0:x1] > 0] = 0  # deepen ridge on drawn borders
        cv2.watershed(cv2.cvtColor(elev, cv2.COLOR_RGB2BGR), markers)

        final = np.where(markers > 0, markers, vor)  # fill -1 ridge & unseeded
        for k, n in enumerate(cands, start=1):
            sel = comp_roi & (final == k)
            if sel.any():
                cleaned[n][y0:y1, x0:x1] |= sel
        # Safety net: any contested pixel still unclaimed -> VLM-chosen.
        claimed = np.zeros(comp_roi.shape, dtype=bool)
        for k in range(1, len(cands) + 1):
            claimed |= comp_roi & (final == k)
        leftover = comp_roi & ~claimed
        if leftover.any():
            cleaned[chosen][y0:y1, x0:x1] |= leftover

        if debug_canvas is not None:
            for k in range(len(cands)):
                sel_full = np.zeros((H, W), dtype=bool)
                sel_full[y0:y1, x0:x1] = comp_roi & (final == k + 1)
                debug_canvas[sel_full] = palette[k % len(palette)]

    if debug_canvas is not None and output_dir:
        Image.fromarray(debug_canvas).save(
            os.path.join(output_dir, f"{debug_prefix}_d_seam_splits.png"))

    return cleaned, fallback_log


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

    print("[6] Asking Gemini to FILTER detections by visible map text...")
    remove_set, filter_meta = filter_detections_with_gemini(image_rgb, dets, output_dir)
    print(f"    Gemini flagged {len(remove_set)} detections to remove")
    kept_indices = {d["index"] for d in dets} - remove_set
    kept_dets = [d for d in dets if d["index"] in kept_indices]
    print(f"    {len(kept_dets)} detections kept")
    Image.fromarray(draw_detection_overlay(image_rgb, kept_dets, color_by_kind=True)).save(
        os.path.join(output_dir, "03_kept_detections.png"))

    # ================== COUNTIES ==================
    print("\n[7] Building per-COUNTY masks (county det ∪ townships via DBF)...")
    per_county, unmapped = aggregate_per_county(dets, kept_indices, township_to_county, H, W)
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
        print("[9] Asking Gemini to resolve county overlaps...")
        county_decisions, county_resolve_meta = resolve_overlaps_with_gemini(
            image_rgb, county_masks_pre, county_overlaps,
            level_label="COUNTY", output_dir=output_dir, debug_prefix="04_county_overlap",
        )
        for cid, name in county_decisions.items():
            print(f"      #{cid} -> {name}")
        county_masks_post, county_fallbacks = apply_overlap_decisions_seam_aware(
            county_masks_pre, county_overlaps, county_decisions,
            image_rgb=image_rgb, output_dir=output_dir,
            debug_prefix="04_county_overlap",
        )
        if county_fallbacks:
            print(f"    [info] {len(county_fallbacks)} county overlaps used "
                  f"winner-takes-all (duplicate/invalid/unseeded)")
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
        print("[12] Asking Gemini to resolve township overlaps...")
        township_decisions, township_resolve_meta = resolve_overlaps_with_gemini(
            image_rgb, township_masks_pre, township_overlaps,
            level_label="TOWNSHIP", output_dir=output_dir, debug_prefix="07_township_overlap",
        )
        for cid, name in township_decisions.items():
            print(f"       #{cid} -> {name}")
        township_masks_post, township_fallbacks = apply_overlap_decisions_seam_aware(
            township_masks_pre, township_overlaps, township_decisions,
            image_rgb=image_rgb, output_dir=output_dir,
            debug_prefix="07_township_overlap",
        )
        if township_fallbacks:
            print(f"     [info] {len(township_fallbacks)} township overlaps used "
                  f"winner-takes-all (duplicate/invalid/unseeded)")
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
        titles=("Counties: pre-resolve",
                "Counties: Gemini overlap resolve (seam-aware)",
                "Counties: ground truth"),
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
        titles=("Townships: pre-resolve",
                "Townships: Gemini overlap resolve (seam-aware)",
                "Townships: ground truth"),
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
        "variant": "gemini_overlap_resolve_seam_aware",
        "image_path": IMAGE_PATH,
        "output_dir": output_dir,
        "image_shape_hw": [H, W],
        "threshold": THRESHOLD,
        "n_detections_total": len(dets),
        "n_detections_county": n_county_d,
        "n_detections_township": n_town_d,
        "n_kept_after_filter": len(kept_dets),
        "gemini_filter": filter_meta,
        "county_overlap": {
            "components": [
                {"id": c["id"], "candidates": c["candidates"], "area": c["area"],
                 "centroid_xy": c["centroid_xy"], "bbox_xyxy": c["bbox_xyxy"]}
                for c in county_overlaps
            ],
            "decisions": county_decisions,
            "winner_takes_all_log": county_fallbacks,
            "resolve_meta": county_resolve_meta,
        },
        "township_overlap": {
            "components": [
                {"id": c["id"], "candidates": c["candidates"], "area": c["area"],
                 "centroid_xy": c["centroid_xy"], "bbox_xyxy": c["bbox_xyxy"]}
                for c in township_overlaps
            ],
            "decisions": township_decisions,
            "winner_takes_all_log": township_fallbacks,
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
            "county_seam_splits": "04_county_overlap_d_seam_splits.png",
            "counties_pre_resolve": "05a_counties_pre_resolve.png",
            "counties_post_resolve": "05b_counties_post_resolve.png",
            "counties_gt": "05c_counties_gt.png",
            "comparison_counties": "06_comparison_counties.png",
            "township_overlap_inputs": ["07_township_overlap_a_masks.png",
                                        "07_township_overlap_b_overlaps.png"],
            "township_seam_splits": "07_township_overlap_d_seam_splits.png",
            "townships_pre_resolve": "08a_townships_pre_resolve.png",
            "townships_post_resolve": "08b_townships_post_resolve.png",
            "townships_gt": "08c_townships_gt.png",
            "comparison_townships": "09_comparison_townships.png",
            "masks_dir": "masks",
            "filter_raw_response": "gemini_filter_raw_response.txt",
            "county_resolve_raw_response": "04_county_overlap_gemini_raw_response.txt",
            "township_resolve_raw_response": "07_township_overlap_gemini_raw_response.txt",
        },
        "config": {
            "OVERLAP_MIN_PIXELS": OVERLAP_MIN_PIXELS,
            "RESOLVE_COUNTY_OVERLAPS": RESOLVE_COUNTY_OVERLAPS,
            "RESOLVE_TOWNSHIP_OVERLAPS": RESOLVE_TOWNSHIP_OVERLAPS,
            "GEMINI_MODEL": GEMINI_MODEL,
            "NON_COUNTY_CLASS_NAMES": sorted(NON_COUNTY_CLASS_NAMES),
            "OVERLAP_DUPLICATE_EXCLUSIVE_RATIO": OVERLAP_DUPLICATE_EXCLUSIVE_RATIO,
            "OVERLAP_SPLIT_ROI_PAD": OVERLAP_SPLIT_ROI_PAD,
            "OVERLAP_MARKER_ERODE_PX": OVERLAP_MARKER_ERODE_PX,
            "OVERLAP_EDGE_BOOST": OVERLAP_EDGE_BOOST,
        },
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
