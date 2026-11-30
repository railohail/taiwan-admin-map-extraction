"""
Full pipeline (detector -> VLM filter -> overlap resolution -> gap fill ->
containment projection) on the REAL published figures of real_figures_gt.py.

Runs the two unmodified stage scripts per figure, exactly as
run_full_pipeline_batch.py does for the in-domain subset, then scores every
stage snapshot against the georeferenced ground truth with the same scorer and
the same "ignore" handling as eval_real_figures.py. Nothing is tuned on these
figures; the backend defaults to Claude Fable 5, the paper's choice.

Stages are resumable (a finished stage is skipped), so the run can be split:

  PIPE_VLM=fable python run_real_figures_pipeline.py --shard 0 --of 4   # x4, in tmux
  python run_real_figures_pipeline.py --score_only                      # after all shards
"""

import os
import sys
import csv
import json
import argparse

import numpy as np

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.eval_pipeline_full_valid import score_level
from Extraction_v3.run_full_pipeline_batch import (
    load_masks_dir, containment_violation, run_stage, STAGE1, STAGE2, PLUS_CHECKPOINT,
)
from Extraction_v3.extract_counties_with_gemini_filter import (
    build_class_names, build_township_to_county_map, safe_filename,
    NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF,
)
from Extraction_v3.containment_projection import project
from Extraction_v3.eval_real_figures import load_gt, application_metrics, cluster_ci

V3_DIR = os.path.dirname(os.path.abspath(__file__))
SNAPS = {
    "filter": ("s1/masks/counties_pre", "s1/masks/townships_pre"),
    "overlap": ("s1/masks/counties_post", "s1/masks/townships_post"),
    "gapfill": ("s2/masks_counties_filled", "s2/masks_townships_filled"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--root", default=os.path.join(V3_DIR, "real_figures"))
    ap.add_argument("--out_root", default=os.path.join(V3_DIR, "results_v3", "real_figures_pipeline_fable51"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.root, "manifest.json"), encoding="utf-8"))["images"]
    if args.limit:
        manifest = manifest[:args.limit]
    class_names, _ = build_class_names(DATASET_DIR)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    name_map = {safe_filename(n): n for n in class_names}
    print(f"[setup] backend PIPE_VLM={os.environ.get('PIPE_VLM', 'gemini (default)')}  "
          f"shard {args.shard}/{args.of}  out={args.out_root}", flush=True)

    rows, failed = [], []
    for i, e in enumerate(manifest):
        if not args.score_only and i % args.of != args.shard:
            continue
        stem = e["image"][:-4]
        base = os.path.join(args.out_root, stem)
        s1, s2 = os.path.join(base, "s1"), os.path.join(base, "s2")
        nonempty = lambda d: os.path.isdir(d) and len(os.listdir(d)) > 0
        s1_done = os.path.exists(os.path.join(s1, "meta.json"))
        s2_done = nonempty(os.path.join(s2, "masks_counties_filled")) or \
            os.path.exists(os.path.join(s2, "meta.json"))
        if not args.score_only:
            os.makedirs(s1, exist_ok=True)
            os.makedirs(s2, exist_ok=True)
            print(f"[{i+1}/{len(manifest)}] {stem}", flush=True)
            if not s1_done:
                s1_done = run_stage(STAGE1, {
                    "PIPE_IMAGE_PATH": os.path.join(args.root, "images", e["image"]),
                    "PIPE_OUTPUT_DIR": s1, "PIPE_CHECKPOINT": PLUS_CHECKPOINT,
                    "PIPE_PRESERVE": "0"}, os.path.join(base, "s1.log"))
            if s1_done and not s2_done:
                s2_done = run_stage(STAGE2, {
                    "PIPE_INPUT_DIR": s1, "PIPE_OUTPUT_DIR": s2, "PIPE_PRESERVE": "0"},
                    os.path.join(base, "s2.log"))
            print(f"    stage1={'ok' if s1_done else 'FAILED'} stage2={'ok' if s2_done else 'FAILED'}",
                  flush=True)
            continue
        if not (s1_done and s2_done):
            failed.append(stem)
            continue

        H, W, gt_c, gt_t, ign_c, ign_t = load_gt(os.path.join(args.root, "gt", stem + ".npz"))
        row = {"image": e["image"], "source": e["source"]}
        snaps = {}
        for s, (cd, td) in SNAPS.items():
            c = {n: m for n, m in load_masks_dir(os.path.join(base, *cd.split("/")), name_map).items()
                 if n not in NON_COUNTY_CLASS_NAMES}
            t = load_masks_dir(os.path.join(base, *td.split("/")), name_map)
            snaps[s] = (c, t)
        # the paper's final method: gap-filled masks + containment projection
        snaps["final"] = project(dict(snaps["gapfill"][0]), dict(snaps["gapfill"][1]), t2c, "expand")
        for s, (c, t) in snaps.items():
            viol, nv = containment_violation(t, c, t2c)
            c_s = {n: m for n, m in c.items() if n not in ign_c}
            t_s = {n: m for n, m in t.items() if n not in ign_t}
            sc = score_level(c_s, gt_c, H, W, 0.5)
            st = score_level(t_s, gt_t, H, W, 0.5)
            app = application_metrics(c_s, gt_c, H, W)
            row.update({
                f"{s}_cty_iou": sc["mean_iou"] if sc["n_gt"] else "",
                f"{s}_cty_recall": sc["recall@iou"] if sc["n_gt"] else "",
                f"{s}_cty_precision": sc["precision@iou"] if sc["n_pred"] else "",
                f"{s}_cty_fp": sc["fp_count"],
                f"{s}_twn_iou": st["mean_iou"] if st["n_gt"] else "",
                f"{s}_twn_recall": st["recall@iou"] if st["n_gt"] else "",
                f"{s}_twn_precision": st["precision@iou"] if st["n_pred"] else "",
                f"{s}_twn_fp": st["fp_count"],
                f"{s}_containment": viol if nv else "",
                **{f"{s}_{k}": ("" if v != v else v) for k, v in app.items()},
            })
        rows.append(row)

    if not args.score_only:
        return
    out_csv = os.path.join(V3_DIR, "real_figures_pipeline_per_image.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # paired with the detector / rule rows of eval_real_figures.py
    det = {r["image"]: r for r in csv.DictReader(open(os.path.join(V3_DIR, "real_figures_per_image.csv")))}
    rng = np.random.default_rng(args.seed)
    groups = [r["source"] for r in rows]
    fl = lambda r, k: float(r[k]) if r.get(k, "") != "" else float("nan")
    metrics = ["cty_iou", "cty_recall", "cty_precision", "cty_fp", "presence_f1", "exact_set",
               "top1", "share_mae", "twn_iou", "twn_recall", "twn_precision", "twn_fp", "containment"]
    cols = [("detector", lambda r, m: fl(det[r["image"]], f"det_{m}")),
            ("rules", lambda r, m: fl(det[r["image"]], f"rule_{m}")),
            ("VLM filter", lambda r, m: fl(r, f"filter_{m}")),
            ("VLM pipeline", lambda r, m: fl(r, f"final_{m}"))]
    summary = {"n_images": len(rows), "n_sources": len(set(groups)), "failed": failed,
               "backend": os.environ.get("PIPE_VLM", "see s1/meta.json"), "methods": {}}
    print("\n" + "=" * 110)
    print(f"REAL FIGURES, FULL PIPELINE  ({len(rows)} figures, {len(set(groups))} sources, "
          f"{len(failed)} failed; 95% CI resamples sources)")
    print("=" * 110)
    print(f"  {'metric':15s}" + "".join(f"{n:>23s}" for n, _ in cols))
    for m in metrics:
        line = f"  {m:15s}"
        for name, get in cols:
            mean, lo, hi, n, _ = cluster_ci([get(r, m) for r in rows], groups, args.B, rng)
            summary["methods"].setdefault(name, {})[m] = {"mean": mean, "ci95": [lo, hi], "n": n}
            line += f"  {mean:6.3f} [{lo:5.2f},{hi:5.2f}]"
        print(line)
    print("\n  paired difference, VLM pipeline minus detector:")
    summary["pipeline_minus_detector"] = {}
    for m in ("cty_iou", "cty_fp", "presence_f1", "top1", "share_mae", "twn_iou", "twn_fp"):
        d = [fl(r, f"final_{m}") - fl(det[r["image"]], f"det_{m}") for r in rows]
        mean, lo, hi, n, _ = cluster_ci(d, groups, args.B, rng)
        sig = not (lo <= 0 <= hi)
        summary["pipeline_minus_detector"][m] = {"diff": mean, "ci95": [lo, hi], "significant": sig, "n": n}
        print(f"    {m:13s} {mean:+.3f} [{lo:+.3f},{hi:+.3f}] {'*' if sig else 'n.s.'}  (n={n})")
    print("\n  county IoU by number of counties drawn:")
    summary["by_n_county"] = {}
    for label, test in (("1", lambda k: k == 1), ("2-3", lambda k: 2 <= k <= 3), ("4+", lambda k: k >= 4)):
        sel = [r for r in rows if test(int(det[r["image"]]["n_gt_county"]))]
        a = np.nanmean([fl(det[r["image"]], "det_cty_iou") for r in sel]) if sel else float("nan")
        b = np.nanmean([fl(r, "final_cty_iou") for r in sel]) if sel else float("nan")
        summary["by_n_county"][label] = {"n": len(sel), "detector": float(a), "pipeline": float(b)}
        print(f"    {label:4s} n={len(sel):2d}   detector {a:.3f}   VLM pipeline {b:.3f}")
    if failed:
        print(f"\n  failed / incomplete: {failed}")
    with open(os.path.join(V3_DIR, "real_figures_pipeline_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n-> {out_csv}, real_figures_pipeline_summary.json")


if __name__ == "__main__":
    main()
