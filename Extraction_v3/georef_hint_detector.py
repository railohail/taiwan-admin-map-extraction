"""
Stage 1 of detector -> alignment -> VLM: cache what the detector offers as hints.
For each real figure: county confidences and areas, the rule-filtered masks, the
union of its detections, and a township vote for parent counties.

Run: CUDA_VISIBLE_DEVICES=1 python georef_hint_detector.py    (conda `plus`)
"""

import os
import sys
import json

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")

from Extraction_v3.eval_real_figures import (
    build_class_names, build_township_to_county_map, collect_detections, detector_masks,
    rule_masks, estimate_visible_map_mask, load_model, DATASET_DIR, TOWNSHIP_DBF,
    PLUS_CHECKPOINT, PRIORS, V3_DIR,
)

ROOT = os.environ.get("GEOREF_ROOT", os.path.join(V3_DIR, "real_figures"))
OUT = os.path.join(ROOT, "georef", "hint")


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    cfg = json.load(open(os.path.join(V3_DIR, "rule_based_summary.json")))["config"]
    priors = json.load(open(PRIORS))
    class_names, n_counties = build_class_names(DATASET_DIR)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    model = load_model("joint", PLUS_CHECKPOINT, len(class_names))
    for i, e in enumerate(manifest):
        stem = e["image"][:-4]
        rgb = np.array(Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB"))
        H, W = rgb.shape[:2]
        dets = collect_detections(model.predict(Image.fromarray(rgb), threshold=0.2), class_names, n_counties)
        union = np.zeros((H, W), dtype=bool)
        for d in dets:
            union |= d["mask"]
        visible = estimate_visible_map_mask(rgb, seed_mask=union)
        det_c, _ = detector_masks(dets, t2c, H, W)
        rule_c, _ = rule_masks(dets, visible, t2c, priors, cfg, H, W)
        conf, vote, best = {}, {}, {}
        for d in dets:
            conf[d["name"]] = max(conf.get(d["name"], 0.0), d["confidence"])
            if d["name"] in t2c and t2c[d["name"]]:
                w = d["confidence"] * float(d["mask"].sum()) / (H * W)
                best[d["name"]] = max(best.get(d["name"], 0.0), w)
        for name, w in best.items():
            parents = t2c[name]
            for p in parents:
                vote[p] = vote.get(p, 0.0) + w / len(parents)
        np.savez_compressed(os.path.join(OUT, stem + ".npz"), union=np.packbits(union),
                            rule_names=np.array(list(rule_c), dtype=object),
                            rule_masks=np.array([np.packbits(m) for m in rule_c.values()], dtype=object),
                            det_names=np.array(list(det_c), dtype=object),
                            det_masks=np.array([np.packbits(m) for m in det_c.values()], dtype=object),
                            allow_pickle=True)
        json.dump({"H": H, "W": W,
                   "counties": {n: {"conf": round(conf.get(n, 0.0), 3),
                                    "area": round(float(m.sum()) / (H * W), 4)} for n, m in det_c.items()},
                   "rule": list(rule_c), "vote": {k: round(v, 4) for k, v in vote.items()}},
                  open(os.path.join(OUT, stem + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[{i+1:2d}/{len(manifest)}] {stem} det={list(det_c)} rule={list(rule_c)}", flush=True)
    print("DETECTOR DONE")


if __name__ == "__main__":
    main()
