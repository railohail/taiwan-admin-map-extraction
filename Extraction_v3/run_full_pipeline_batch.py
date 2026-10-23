"""
Batch driver for the FULL pipeline (detector -> VLM filter -> overlap resolve ->
gap fill) over a set of validation images, with per-stage scoring.

Per image it runs the two chained stage scripts as subprocesses (using the
PIPE_* env overrides added to them), then scores three snapshots of the masks
against the COCO ground truth with the SAME scorer used everywhere else
(score_level from eval_pipeline_full_valid):

  stage "filter"   = s1/masks/*_pre      (detector + VLM filter)
  stage "overlap"  = s1/masks/*_post     (+ overlap resolution)
  stage "final"    = s2/masks_*_filled   (+ hierarchy-guided gap fill)

It also computes a CONTAINMENT-VIOLATION metric (fraction of township mask area
lying outside its parent county's mask) before vs after the pipeline — this
needs no ground truth.

Default image list = the same images used by the Gemini-only baseline
(gemini_only_per_image.csv), so all rows of the comparison table share a set.

Cost: several Gemini calls per image. Smoke-test with --limit 1 first.

Run:
  python run_full_pipeline_batch.py --limit 1                    # smoke test
  python run_full_pipeline_batch.py --limit 30                   # full subset
"""

import os
import sys
import csv
import json
import argparse
import subprocess

import cv2
import numpy as np

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names,
    build_township_to_county_map,
    load_ground_truth_county_masks,
    safe_filename,
    NON_COUNTY_CLASS_NAMES,
    DATASET_DIR,
    TOWNSHIP_DBF,
    COCO_ANN_FILENAME,
)
from Extraction_v3.extract_counties_with_gemini_overlap_resolve import (
    load_ground_truth_township_masks,
)

V3_DIR = "/home/railohail/VLM_Extraction_Example/Extraction_v3"
STAGE1 = os.path.join(V3_DIR, "extract_counties_with_gemini_overlap_resolve.py")
STAGE2 = os.path.join(V3_DIR, "extract_counties_townships_gap_fill_gemini.py")
PLUS_CHECKPOINT = ("/home/railohail/sub2sup_plus/"
                   "output_seg2xl_joint_full_taiwan_plus_finetune/checkpoint_best_ema.pth")
GEMINI_LIST_CSV = os.path.join(V3_DIR, "gemini_only_per_image.csv")
STAGE_TIMEOUT_S = 1800


def load_masks_dir(dir_path, name_map):
    """Load {region_name: bool mask} from a directory of <safe_filename>.png."""
    masks = {}
    if not os.path.isdir(dir_path):
        return masks
    for fn in sorted(os.listdir(dir_path)):
        if not fn.lower().endswith(".png"):
            continue
        stem = os.path.splitext(fn)[0]
        name = name_map.get(stem, stem)
        img = cv2.imread(os.path.join(dir_path, fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        masks[name] = img > 127
    return masks


def containment_violation(township_masks, county_masks, township_to_county):
    """Mean fraction of each township's area lying OUTSIDE its parent county.
    Only townships whose parent county mask exists are counted. No GT needed."""
    fracs = []
    for tname, tmask in township_masks.items():
        if not tmask.any():
            continue
        parents = township_to_county.get(tname)
        if not parents:
            continue
        parent = parents[0] if isinstance(parents, (list, tuple)) else parents
        cmask = county_masks.get(parent)
        if cmask is None:
            continue
        outside = np.logical_and(tmask, ~cmask).sum()
        fracs.append(float(outside) / float(tmask.sum()))
    return (float(np.mean(fracs)) if fracs else float("nan")), len(fracs)


def run_stage(script, env_overrides, log_path):
    env = dict(os.environ)
    # Stage scripts import themselves as `Extraction_v3.<module>`, so the parent
    # of Extraction_v3 must be importable in the subprocess.
    env["PYTHONPATH"] = ("/home/railohail/VLM_Extraction_Example"
                         + os.pathsep + env.get("PYTHONPATH", ""))
    env.update(env_overrides)
    with open(log_path, "w") as logf:
        proc = subprocess.run(
            [sys.executable, script],
            env=env, cwd=V3_DIR,
            stdout=logf, stderr=subprocess.STDOUT,
            timeout=STAGE_TIMEOUT_S,
        )
    return proc.returncode == 0


def main():
    ap = argparse.ArgumentParser(description="Full-pipeline batch run + per-stage scoring")
    ap.add_argument("--limit", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0, help="run only images with index %% --of == --shard")
    ap.add_argument("--of", type=int, default=1, help="number of shards (1 = everything)")
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--out_root", type=str, default=os.path.join(V3_DIR, "results_v3", "batch_pipeline"))
    ap.add_argument("--out_json", type=str, default=os.path.join(V3_DIR, "pipeline_batch_summary.json"))
    ap.add_argument("--out_csv", type=str, default=os.path.join(V3_DIR, "pipeline_batch_per_image.csv"))
    args = ap.parse_args()

    # Image list: same set as the Gemini-only baseline for a shared comparison.
    if os.path.exists(GEMINI_LIST_CSV):
        with open(GEMINI_LIST_CSV) as f:
            file_names = [r["image"] for r in csv.DictReader(f)]
        src = "gemini_only_per_image.csv"
    else:
        coco = json.load(open(os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)))
        file_names = [im["file_name"] for im in coco["images"]]
        src = "valid annotations"
    file_names = file_names[: args.limit]
    print(f"[setup] {len(file_names)} images (list from {src})")
    print(f"[setup] detector checkpoint: {PLUS_CHECKPOINT}")

    class_names, n_counties = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_counties]) - set(NON_COUNTY_CLASS_NAMES)
    township_set = set(class_names[n_counties:])
    township_to_county = build_township_to_county_map(TOWNSHIP_DBF)
    coco_ann_path = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    valid_dir = os.path.join(DATASET_DIR, "valid")
    name_map = {safe_filename(n): n for n in class_names}

    STAGES = ["filter", "overlap", "final"]
    rows = []
    agg = {s: {"cty_iou": [], "twn_iou": [], "cty_fp": [], "twn_fp": [],
               "cty_prec": [], "twn_prec": [], "cty_rec": [], "twn_rec": []}
           for s in STAGES}
    viol_pre, viol_post = [], []
    n_failed = 0

    for i, fname in enumerate(file_names):
        if i % args.of != args.shard:
            continue
        img_path = os.path.join(valid_dir, fname)
        if not os.path.exists(img_path):
            continue
        stem = os.path.splitext(fname)[0][:80]
        s1 = os.path.join(args.out_root, stem, "s1")
        s2 = os.path.join(args.out_root, stem, "s2")
        os.makedirs(s1, exist_ok=True)
        os.makedirs(s2, exist_ok=True)

        # Resume support: skip a stage whose outputs already exist, so a rerun
        # after e.g. Gemini daily-quota exhaustion only pays for missing images.
        # s1/meta.json is written last in stage 1 -> reliable completion marker.
        def _nonempty(d):
            return os.path.isdir(d) and len(os.listdir(d)) > 0
        s1_done = os.path.exists(os.path.join(s1, "meta.json"))
        s2_done = (_nonempty(os.path.join(s2, "masks_counties_filled"))
                   and _nonempty(os.path.join(s2, "masks_townships_filled")))

        print(f"[{i+1}/{len(file_names)}] {fname}"
              + ("  (resume: done -> score only)" if s1_done and s2_done
                 else "  (resume: stage 2 only)" if s1_done else ""))
        if not s1_done:
            ok1 = run_stage(STAGE1, {
                "PIPE_IMAGE_PATH": img_path, "PIPE_OUTPUT_DIR": s1,
                "PIPE_CHECKPOINT": PLUS_CHECKPOINT, "PIPE_PRESERVE": "0",
            }, os.path.join(args.out_root, stem, "s1.log"))
            if not ok1:
                print("    stage 1 FAILED -> skip"); n_failed += 1; continue
        if not s2_done:
            ok2 = run_stage(STAGE2, {
                "PIPE_INPUT_DIR": s1, "PIPE_OUTPUT_DIR": s2, "PIPE_PRESERVE": "0",
            }, os.path.join(args.out_root, stem, "s2.log"))
            if not ok2:
                print("    stage 2 FAILED -> skip"); n_failed += 1; continue

        # Mask snapshots per stage.
        snaps = {
            "filter":  (load_masks_dir(os.path.join(s1, "masks", "counties_pre"), name_map),
                        load_masks_dir(os.path.join(s1, "masks", "townships_pre"), name_map)),
            "overlap": (load_masks_dir(os.path.join(s1, "masks", "counties_post"), name_map),
                        load_masks_dir(os.path.join(s1, "masks", "townships_post"), name_map)),
            "final":   (load_masks_dir(os.path.join(s2, "masks_counties_filled"), name_map),
                        load_masks_dir(os.path.join(s2, "masks_townships_filled"), name_map)),
        }
        any_mask = next((m for cty, twn in snaps.values() for m in list(cty.values()) + list(twn.values())), None)
        if any_mask is None:
            print("    no masks produced -> skip"); n_failed += 1; continue
        H, W = any_mask.shape

        gt_cty, _ = load_ground_truth_county_masks(coco_ann_path, fname, county_set, township_to_county, H, W)
        gt_cty = {n: m for n, m in gt_cty.items() if n not in NON_COUNTY_CLASS_NAMES}
        gt_twn, _ = load_ground_truth_township_masks(coco_ann_path, fname, township_set, H, W)

        row = {"image": fname}
        for s in STAGES:
            cty_masks, twn_masks = snaps[s]
            cty_masks = {n: m for n, m in cty_masks.items() if n not in NON_COUNTY_CLASS_NAMES}
            sc = score_level(cty_masks, gt_cty, H, W, args.iou_thr)
            st = score_level(twn_masks, gt_twn, H, W, args.iou_thr)
            row[f"{s}_cty_iou"] = sc["mean_iou"]; row[f"{s}_twn_iou"] = st["mean_iou"]
            row[f"{s}_cty_fp"] = sc["fp_count"];  row[f"{s}_twn_fp"] = st["fp_count"]
            if sc["n_gt"]:
                agg[s]["cty_iou"].append(sc["mean_iou"]); agg[s]["cty_rec"].append(sc["recall@iou"])
            if st["n_gt"]:
                agg[s]["twn_iou"].append(st["mean_iou"]); agg[s]["twn_rec"].append(st["recall@iou"])
            if sc["n_pred"]:
                agg[s]["cty_prec"].append(sc["precision@iou"])
            if st["n_pred"]:
                agg[s]["twn_prec"].append(st["precision@iou"])
            agg[s]["cty_fp"].append(sc["fp_count"]); agg[s]["twn_fp"].append(st["fp_count"])

        v_pre, n_pre = containment_violation(snaps["filter"][1], snaps["filter"][0], township_to_county)
        v_post, n_post = containment_violation(snaps["final"][1], snaps["final"][0], township_to_county)
        if not np.isnan(v_pre):
            viol_pre.append(v_pre)
        if not np.isnan(v_post):
            viol_post.append(v_post)
        row["containment_viol_pre"] = v_pre
        row["containment_viol_final"] = v_post
        rows.append(row)
        print(f"    filter IoU c/t {row['filter_cty_iou']:.3f}/{row['filter_twn_iou']:.3f}"
              f" | final {row['final_cty_iou']:.3f}/{row['final_twn_iou']:.3f}"
              f" | viol {v_pre:.3f}->{v_post:.3f}")

    def m(x):
        return float(np.mean(x)) if x else float("nan")
    summary = {
        "config": {"n_images": len(rows), "n_failed": n_failed, "iou_thr": args.iou_thr,
                   "checkpoint": PLUS_CHECKPOINT, "image_list_source": src},
        "stages": {s: {
            "county_mean_iou": m(agg[s]["cty_iou"]), "township_mean_iou": m(agg[s]["twn_iou"]),
            "county_recall": m(agg[s]["cty_rec"]), "township_recall": m(agg[s]["twn_rec"]),
            "county_precision": m(agg[s]["cty_prec"]), "township_precision": m(agg[s]["twn_prec"]),
            "county_fp_per_img": m(agg[s]["cty_fp"]), "township_fp_per_img": m(agg[s]["twn_fp"]),
        } for s in STAGES},
        "containment_violation": {"pre_mean": m(viol_pre), "final_mean": m(viol_post)},
    }
    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"FULL PIPELINE ({len(rows)} images, {n_failed} failed)")
    print("=" * 70)
    print(f"{'stage':<10}{'cty IoU':>9}{'twn IoU':>9}{'cty FP':>8}{'twn FP':>8}")
    for s in STAGES:
        d = summary["stages"][s]
        print(f"{s:<10}{d['county_mean_iou']:>9.3f}{d['township_mean_iou']:>9.3f}"
              f"{d['county_fp_per_img']:>8.2f}{d['township_fp_per_img']:>8.2f}")
    cv = summary["containment_violation"]
    print(f"\ncontainment violation (township outside county): "
          f"{cv['pre_mean']:.4f} -> {cv['final_mean']:.4f}")
    print(f"\nSummary -> {args.out_json}")


if __name__ == "__main__":
    main()
