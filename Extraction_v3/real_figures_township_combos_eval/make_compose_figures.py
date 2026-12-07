"""Paper figures for Sec. res:compose (generated compositions, ablation examples,
shape placement steps, failure case). Panels come from the report deck assets,
which were rendered from abl_maps_only/, abl_maps_shapes/ and
shapefile_rebuild_v3f_abl_maps_shapes/.

Figures shown (all outside every hold-out tier of holdout_check.py):
  data_0833_20839  4 counties  (match_*, det_*)
  data_2808_11133  3 counties  (ex2_*)
  data_2000_22273  2 counties  (ex3_*)
  data_1538_17627  7 counties  (fail_*)
"""
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

A = Path("/home/railohail/GIS_GEN/docs/report_2026-12-07/assets")
OUT = Path("/home/railohail/VLM_Extraction_Example/paper/figures")
FONT = "/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf"
font = lambda s: ImageFont.truetype(FONT, s)
WHITE = (255, 255, 255)
INK = (25, 25, 25)


def fit(path, w, h):
    im = Image.open(A / path).convert("RGB")
    im.thumbnail((w, h), Image.LANCZOS)
    cv = Image.new("RGB", (w, h), WHITE)
    cv.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return cv


def grid(rows, cell_w, cell_h, out, header=None, gap=24, cap_h=52, head_h=60):
    """rows: list of rows; each row a list of (asset, caption)."""
    ncol = max(len(r) for r in rows)
    H = (head_h if header else 0) + len(rows) * (cell_h + cap_h + gap)
    W = ncol * cell_w + (ncol - 1) * gap
    cv = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(cv)
    y = 0
    if header:
        f = font(36)
        for j, t in enumerate(header):
            x = j * (cell_w + gap)
            tw = d.textlength(t, font=f)
            d.text((x + (cell_w - tw) / 2, 8), t, font=f, fill=INK)
        y = head_h
    k = 0
    for r in rows:
        for j, (asset, cap) in enumerate(r):
            x = j * (cell_w + gap)
            cv.paste(fit(asset, cell_w, cell_h), (x, y))
            d.rectangle([x, y, x + cell_w - 1, y + cell_h - 1], outline=(200, 200, 200), width=2)
            letter = "(%s)" % "abcdefghijklmnop"[k]
            k += 1
            lf = font(34)
            bb = d.textbbox((0, 0), letter, font=lf)
            d.rectangle([x + 6, y + 6, x + 18 + bb[2], y + 16 + bb[3]], fill=WHITE)
            d.text((x + 12, y + 8), letter, font=lf, fill=INK)
            if cap:
                f = font(32)
                tw = d.textlength(cap, font=f)
                d.text((x + (cell_w - tw) / 2, y + cell_h + 6), cap, font=f, fill=INK)
        y += cell_h + cap_h + gap
    cv.save(OUT / out, dpi=(300, 300))
    print(out, cv.size)


# 1. the eight styles
shutil.copy(A / "styles_grid.png", OUT / "fig6_composition_styles.png")
print("fig6_composition_styles.png copied")

# 2. ablation examples: published / maps / maps+compositions / + shape placement
cty = lambda c, t: "county %.2f · township %.2f" % (c, t)
grid(
    [
        [("match_orig.png", "4 counties, grey fill"), ("det_maps_only.png", cty(0.00, 0.00)),
         ("det_maps_shapes.png", cty(0.43, 0.38)), ("match_counties.png", cty(0.73, 0.54))],
        [("ex2_orig.png", "3 counties, choropleth"), ("ex2_mo.png", cty(0.33, 0.57)),
         ("ex2_ms.png", cty(0.84, 0.73)), ("ex2_match.png", cty(0.96, 0.92))],
        [("ex3_orig.png", "2 counties, case dots"), ("ex3_mo.png", cty(0.48, 0.39)),
         ("ex3_ms.png", cty(0.49, 0.50)), ("ex3_match.png", cty(0.95, 0.81))],
    ],
    760, 520, "fig7_composition_examples.png",
    header=["Published figure", "+ maps", "+ maps and compositions", "+ shapefile placement"],
)

# 3. shapefile placement steps, then the failure case
grid(
    [
        [("match_orig.png", "input"), ("match_outline.png", "outer outline"),
         ("match_townships.png", "placed townships"), ("match_counties.png", "county unions")],
    ],
    760, 400, "fig8_shapefile_placement.png",
)
grid(
    [[("fail_orig.png", "7 counties, rings over the map"), ("fail_match.png", "output: county 0.24")]],
    900, 700, "fig9_composition_failure.png",
)
