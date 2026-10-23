"""
Build the annotation scaffold for the area-proportional retrieval pilot.

The paper motivates itself with retrieval -- ranking map figures by how much of a
queried region they show -- but evaluates only extraction. This script prepares
the ground truth that a retrieval evaluation needs; `retrieval_pilot.py` consumes
it and scores the rankings.

What a human has to supply, per figure: which counties are visible, and roughly
what fraction of the figure's map area each one occupies. Township-level
annotation is deliberately not requested -- it is far more expensive and the
ranking application is county-level.

Outputs
  <out>/annotations_template.csv   one row per (figure x county) to be filled in
  <out>/figures.csv                per-figure row for caption / paper text
  <out>/sheets/sheet_XX.png        contact sheets, 12 figures each, for labelling

Filling in `annotations_template.csv`:
  figure          pre-filled
  county          pre-filled with all 22; DELETE the rows for counties that are
                  not visible in that figure, or set area_frac to 0
  area_frac       your estimate, in [0,1], of the fraction of the figure's MAP
                  AREA (not the whole image) that this county covers.
                  Estimates to the nearest 0.05 are fine -- the metrics use the
                  ranking these induce, not their exact values.
  notes           free text, optional

Run:
  python retrieval_annotate.py --figures_dir /home/railohail/GIS_GEN/no-letter-images_plus
"""

import os
import csv
import json
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

V3_DIR = os.path.dirname(os.path.abspath(__file__))
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
COUNTIES = [
    "臺北市", "新北市", "桃園市", "臺中市", "臺南市", "高雄市", "基隆市",
    "新竹市", "新竹縣", "苗栗縣", "彰化縣", "南投縣", "雲林縣", "嘉義市",
    "嘉義縣", "屏東縣", "宜蘭縣", "花蓮縣", "臺東縣", "澎湖縣", "金門縣",
    "連江縣",
]


def load_font(size):
    for p in (CJK_FONT, "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(p, size=size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def contact_sheets(figures, figures_dir, out_dir, per_sheet=12, cell=380, cols=4):
    os.makedirs(out_dir, exist_ok=True)
    font = load_font(18)
    n_sheets = 0
    for start in range(0, len(figures), per_sheet):
        chunk = figures[start:start + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 26)), "white")
        d = ImageDraw.Draw(sheet)
        for k, fn in enumerate(chunk):
            r, c = divmod(k, cols)
            try:
                im = Image.open(os.path.join(figures_dir, fn)).convert("RGB")
            except Exception:
                continue
            im.thumbnail((cell - 8, cell - 8))
            x = c * cell + (cell - im.width) // 2
            y = r * (cell + 26) + 22 + (cell - 8 - im.height) // 2
            sheet.paste(im, (x, y))
            d.text((c * cell + 4, r * (cell + 26) + 3),
                   f"[{start + k:03d}] {fn[:38]}", fill="black", font=font)
        path = os.path.join(out_dir, f"sheet_{start // per_sheet:02d}.png")
        sheet.save(path)
        n_sheets += 1
    return n_sheets


def main():
    ap = argparse.ArgumentParser(description="Scaffold the retrieval-pilot annotations")
    ap.add_argument("--figures_dir", required=True)
    ap.add_argument("--out_dir", default=os.path.join(V3_DIR, "retrieval_pilot"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_sheets", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    figures = sorted(f for f in os.listdir(args.figures_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if args.limit:
        figures = figures[: args.limit]
    if not figures:
        raise SystemExit(f"no images found in {args.figures_dir}")

    tmpl = os.path.join(args.out_dir, "annotations_template.csv")
    with open(tmpl, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["figure", "county", "area_frac", "notes"])
        for fn in figures:
            for c in COUNTIES:
                w.writerow([fn, c, "", ""])

    figs = os.path.join(args.out_dir, "figures.csv")
    with open(figs, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["figure", "paper_title", "caption", "paper_text"])
        for fn in figures:
            w.writerow([fn, "", "", ""])

    n_sheets = 0
    if not args.no_sheets:
        n_sheets = contact_sheets(figures, args.figures_dir,
                                  os.path.join(args.out_dir, "sheets"))

    json.dump({"figures_dir": args.figures_dir, "n_figures": len(figures),
               "counties": COUNTIES},
              open(os.path.join(args.out_dir, "pilot_config.json"), "w"),
              ensure_ascii=False, indent=2)

    print(f"figures            : {len(figures)}")
    print(f"annotation template: {tmpl}")
    print(f"                     ({len(figures) * len(COUNTIES)} rows; delete or"
          f" zero the counties not visible)")
    print(f"figure metadata    : {figs}")
    if n_sheets:
        print(f"contact sheets     : {os.path.join(args.out_dir, 'sheets')} "
              f"({n_sheets} sheets)")
    print("\nNext: fill in area_frac, then run retrieval_pilot.py")


if __name__ == "__main__":
    main()
