"""eval_real_figures.py with the county clean-up thresholds scaled to image size.

The stock clean-up drops any county under 5,000 px (and components under
800 px). Those are absolute pixel counts tuned for ~800 px generated maps; on a
425x209 figure 5,000 px is 5.6% of the whole image, so small counties such as
Taipei or Keelung are deleted even when detected at 0.9+ confidence. Here the
two thresholds are scaled by (image area / 800x800). Nothing else changes.

    python real_figures_township_combos_eval/run_eval_scaled_cleanup.py <tag> <checkpoint.pth>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
tag, checkpoint = sys.argv[1], sys.argv[2]
out = os.path.join(HERE, tag)
root = os.path.join(out, "real_figures")
os.makedirs(root, exist_ok=True)
for name in ("images", "gt", "manifest.json"):
    link = os.path.join(root, name)
    if not os.path.lexists(link):
        os.symlink(os.path.join(V3, "real_figures", name), link)
link = os.path.join(out, "rule_based_summary.json")
if not os.path.lexists(link):
    os.symlink(os.path.join(V3, "rule_based_summary.json"), link)

sys.path.insert(0, V3)
import eval_real_figures as erf
import Extraction_v3.extract_counties_with_gemini_filter as flt

REF_AREA = 800 * 800
BASE_COUNTY, BASE_COMPONENT = flt.NOISE_MIN_COUNTY_PIXELS, flt.NOISE_MIN_COMPONENT_PIXELS
_orig = flt.denoise_county_dict


def scaled(masks_by_county, label):
    if masks_by_county:
        h, w = next(iter(masks_by_county.values())).shape[:2]
        f = min(1.0, h * w / REF_AREA)
        flt.NOISE_MIN_COUNTY_PIXELS = max(1, int(BASE_COUNTY * f))
        flt.NOISE_MIN_COMPONENT_PIXELS = max(1, int(BASE_COMPONENT * f))
    try:
        return _orig(masks_by_county, label)
    finally:
        flt.NOISE_MIN_COUNTY_PIXELS, flt.NOISE_MIN_COMPONENT_PIXELS = BASE_COUNTY, BASE_COMPONENT


erf.denoise_county_dict = scaled
erf.V3_DIR = out
sys.argv = ["eval_real_figures.py", "--root", root, "--checkpoint", checkpoint]
erf.main()
