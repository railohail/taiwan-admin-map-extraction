"""
Single-entry V3 comparison driver: runs the full Extraction_v3 pipeline
(overlap-resolve -> county/township gap-fill) for BOTH Gemini and ChatGPT on
ONE image, so results can be compared side by side.

Change ONE thing -- IMAGE_PATH below -- to compare a different image.
The SEAM variant is intentionally NOT used.

What it does, per engine:
  Stage 1  overlap-resolve   (model predict -> VLM filter -> per-county /
                               per-township masks -> VLM overlap resolve)
  Stage 2  gap-fill           (county gap-fill -> township gap-fill, using
                               Stage 1's post-resolve masks as input)

Outputs (everything regenerable, leaf dirs are cleaned each run):
  <OUTPUT_ROOT>/<image_stem>/gemini/overlap/    full overlap-resolve output
  <OUTPUT_ROOT>/<image_stem>/gemini/gapfill/    full gap-fill output
  <OUTPUT_ROOT>/<image_stem>/chatgpt/overlap/
  <OUTPUT_ROOT>/<image_stem>/chatgpt/gapfill/

The interesting comparison images are:
  .../gapfill/04_comparison_counties.png   (before / after / ground truth)
  .../gapfill/06_comparison_townships.png
  .../gapfill/meta.json -> "county_iou_vs_gt" / "township_iou_vs_gt"

Note: each engine re-loads the detection model and re-runs predict (the
existing overlap-resolve mains own that step). Predictions are deterministic
(fixed checkpoint + threshold), so both engines start from identical masks;
only the VLM decisions differ. This favours correctness/simplicity over speed.
"""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
import shutil
import traceback
from pathlib import Path

from dotenv import load_dotenv

# ==================== CHANGE THIS ONE LINE ====================
IMAGE_PATH = "/home/railohail/GIS_GEN/coco_hierarchy_full_taiwan/valid/hier_combined_Yunlin_CountyMap_modified_noise_clean_win1_y_80_x_50.png"
# =============================================================

OUTPUT_ROOT = "/home/railohail/VLM_Extraction_Example/Extraction_v3/results_v3/compare_2"
RUN_GEMINI  = True
RUN_CHATGPT = True

THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, REPO_ROOT)

GEMINI_ENV  = os.path.join(THIS_DIR, ".env")
CHATGPT_ENV = os.path.join(THIS_DIR, ".env.chatgpt")

# Import the four real pipeline modules (NOT the *_seam one).
from Extraction_v3 import extract_counties_with_gemini_overlap_resolve as gem_overlap
from Extraction_v3 import extract_counties_townships_gap_fill_gemini as gem_gapfill
from Extraction_v3 import extract_counties_with_chatgpt_overlap_resolve as cgpt_overlap
from Extraction_v3 import extract_counties_townships_gap_fill_chatgpt as cgpt_gapfill


def _fresh_dir(path):
    """Remove and recreate a leaf output dir so each run is clean & predictable."""
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def _run_engine(engine, overlap_mod, gapfill_mod, env_file, base_dir):
    """Run Stage 1 (overlap) then Stage 2 (gap-fill) for one engine."""
    print(f"\n{'#' * 70}\n# {engine.upper()}  ({Path(IMAGE_PATH).name})\n{'#' * 70}")

    # The correct API_KEY must win RIGHT NOW: both .env files define API_KEY,
    # so whichever was loaded last at import time may be the wrong engine's key.
    load_dotenv(env_file, override=True)

    overlap_dir = _fresh_dir(os.path.join(base_dir, "overlap"))
    gapfill_dir = _fresh_dir(os.path.join(base_dir, "gapfill"))

    # ---- Stage 1: overlap-resolve ----
    print(f"\n=== [{engine}] STAGE 1: overlap-resolve -> {overlap_dir}")
    overlap_mod.IMAGE_PATH = IMAGE_PATH
    overlap_mod.OUTPUT_DIR = overlap_dir
    overlap_mod.PRESERVE_EXISTING_OUTPUT = False  # use the exact dir, no timestamp
    overlap_mod.main()

    # ---- Stage 2: gap-fill (consumes Stage 1's post-resolve masks) ----
    print(f"\n=== [{engine}] STAGE 2: gap-fill -> {gapfill_dir}")
    gapfill_mod.INPUT_DIR = overlap_dir
    gapfill_mod.OUTPUT_DIR = gapfill_dir
    gapfill_mod.PRESERVE_EXISTING_OUTPUT = False
    gapfill_mod.main()

    print(f"\n=== [{engine}] DONE")
    print(f"    overlap : {overlap_dir}")
    print(f"    gapfill : {gapfill_dir}")
    return {"overlap": overlap_dir, "gapfill": gapfill_dir}


def main():
    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(f"IMAGE_PATH does not exist: {IMAGE_PATH}")

    image_stem = Path(IMAGE_PATH).stem
    run_root = os.path.join(OUTPUT_ROOT, image_stem)
    os.makedirs(run_root, exist_ok=True)
    print(f"Image     : {IMAGE_PATH}")
    print(f"Run root  : {run_root}")

    results = {}
    failures = {}

    engines = []
    if RUN_GEMINI:
        engines.append(("gemini", gem_overlap, gem_gapfill, GEMINI_ENV))
    if RUN_CHATGPT:
        engines.append(("chatgpt", cgpt_overlap, cgpt_gapfill, CHATGPT_ENV))

    for engine, ov_mod, gf_mod, env_file in engines:
        base_dir = os.path.join(run_root, engine)
        try:
            results[engine] = _run_engine(engine, ov_mod, gf_mod, env_file, base_dir)
        except Exception as exc:  # noqa: BLE001 - one engine failing must not kill the other
            failures[engine] = repr(exc)
            print(f"\n[ERROR] {engine} pipeline failed: {exc}")
            traceback.print_exc()

    # ---------------- summary ----------------
    print(f"\n{'=' * 70}\nSUMMARY  ({image_stem})\n{'=' * 70}")
    for engine in ("gemini", "chatgpt"):
        if engine in results:
            r = results[engine]
            print(f"[{engine}] OK")
            print(f"   counties comparison : {r['gapfill']}/04_comparison_counties.png")
            print(f"   townships comparison: {r['gapfill']}/06_comparison_townships.png")
            print(f"   IoU vs GT (meta)    : {r['gapfill']}/meta.json")
        elif engine in failures:
            print(f"[{engine}] FAILED -> {failures[engine]}")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
