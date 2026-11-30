"""
Ground truth for REAL published map figures, from their georeferencing.

Input: a folder of GeoTIFFs that were hand-registered to geographic coordinates
(the `*_modified.tif` files in ~/modified-gis-data). These are figures from the
literature, not generated maps, and none of them is a training base map.

Because each figure carries an affine pixel->lon/lat transform, the MOI county
and township shapefiles can be rasterised straight into its pixel grid. That
gives pixel masks for every administrative unit with no polygon drawing.

One thing the shapefile cannot know is WHICH units the figure actually draws.
A figure of one county on a blank page still has its neighbours "underneath"
the white margin geographically. We therefore keep a unit as ground truth only
if the figure draws it: at least --min_cover of the unit's in-image area must
lie on the map body (everything that is not page background reachable from the
image border; frame lines are removed first so a boxed figure does not count
as all body). Units smaller than --min_area_frac of the image are dropped.
Both thresholds and the per-unit coverage are written to the manifest so the
rule can be audited, and QA overlays are rendered for every image.

Run (needs rasterio + geopandas -> the `gis` env):
  /home/railohail/miniconda3/envs/gis/bin/python real_figures_gt.py
"""

import os
import re
import glob
import json
import argparse

import cv2
import numpy as np
import rasterio
from rasterio import features
import geopandas as gpd
from PIL import Image, ImageDraw, ImageFont

V3_DIR = os.path.dirname(os.path.abspath(__file__))
COUNTY_SHP = "/home/railohail/GIS_GEN/datasets/shapefile/county/COUNTY_MOI_1130718.shp"
TOWN_SHP = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.shp"


def stem_of(path):
    s = os.path.basename(path)
    s = re.sub(r"_modified\.tif$", "", s)
    return re.sub(r"\s+", "_", s)


def source_of(stem):
    """'data_0819_14486_copy_2' -> 'data_0819': figures from one source cluster."""
    m = re.match(r"(data_\d+)", stem)
    return m.group(1) if m else stem


def read_rgb(ds):
    """RGB with everything that is not figure turned into white page.

    The registration warp leaves pure-black wedges along the edges of the 3-band
    files and does not tag them as nodata, so they are removed by hand: exactly
    black pixels connected to the image border, no deeper than 8% of the short
    side (a real black fill that touches the edge loses at most that strip).
    """
    a = ds.read()
    rgb = np.transpose(a[:3], (1, 2, 0)).astype(np.uint8)
    rgb[ds.dataset_mask() == 0] = 255
    H, W = rgb.shape[:2]
    black = (rgb.max(axis=2) <= 2).astype(np.uint8)
    _, lab = cv2.connectedComponents(black, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    wedge = np.isin(lab, edge[edge != 0])
    d = max(int(0.08 * min(H, W)), 4)
    rim = np.ones((H, W), dtype=bool)
    rim[d:H - d, d:W - d] = False
    rgb[wedge & rim] = 255
    return np.ascontiguousarray(rgb)


def map_body(rgb, sea=None, tol=18):
    """True on the drawn figure; False on page background.

    Background is every page-coloured region connected to the image border OR to
    open sea. The sea seed matters: warped figures carry slightly rotated frame
    lines that stop a border-only fill, and the georeferencing tells us exactly
    which pixels are sea, so an undrawn neighbour (blank land that runs into
    blank sea with no coastline between them) is still reached."""
    H, W = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int32)
    q = (border // 8)
    keys, counts = np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2], return_counts=True)
    k = keys[counts.argmax()]
    bg = np.array([(k // 1024) * 8 + 4, ((k // 32) % 32) * 8 + 4, (k % 32) * 8 + 4])
    ink = (np.abs(rgb.astype(np.int32) - bg).max(axis=2) > tol).astype(np.uint8)

    # remove frame lines (long, THIN straight runs) so a boxed figure is not all
    # body. A plain opening would also keep wide filled regions, so a run only
    # counts as frame if it is not also part of a thick block.
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(int(0.75 * W), 3), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(int(0.75 * H), 3)))
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    frame = (cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk) |
             cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)) & (1 - thick)
    frame = cv2.dilate(frame, np.ones((3, 3), np.uint8))
    ink = ink & (1 - frame)

    sealed = cv2.dilate(ink, np.ones((3, 3), np.uint8))       # close hairline gaps
    free = (1 - sealed).astype(np.uint8)
    _, lab = cv2.connectedComponents(free, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge != 0]
    seeds = set(edge.tolist())
    if sea is not None and sea.any():
        ids, cnt = np.unique(lab[sea & (lab > 0)], return_counts=True)
        seeds |= {int(i) for i, c in zip(ids, cnt) if c >= 25}
    background = np.isin(lab, sorted(seeds))
    # frame pixels on the image border are background too
    background |= frame.astype(bool)
    return ~background, ink.astype(bool)


# Partial views of a single county that the automatic rule cannot decide (too
# little of the county lies in view, and the cut edges carry no printed
# boundary). Checked by eye and assigned by hand, 2026-11-22; ground truth is the
# drawn part of that county, as for any other filled unit.
# The drawn part comes from the figure, not from the fill rule: "outline" figures
# are dashed outlines on a white page, so the outline is closed first and the
# region it encloses is taken; "fill" keeps the largest piece of the map body,
# which drops a title band or legend standing apart from the map.
# The three outline maps draw the former Taichung City (before the 2010 merger),
# so their drawn area is exactly its eight districts, taken from the township
# shapefile through the figure's registration; their dashed outlines do not
# close well enough for the fill rule.
OLD_TAICHUNG_CITY = ["中區", "東區", "南區", "西區", "北區", "西屯區", "南屯區", "北屯區"]
MANUAL_DRAWN = {
    "data_1448_9708": (["臺中市"], ("towns", OLD_TAICHUNG_CITY)),
    "data_1448_9709": (["臺中市"], ("towns", OLD_TAICHUNG_CITY)),
    "data_1450_18833": (["臺中市"], ("towns", OLD_TAICHUNG_CITY)),
    "data_2006_41407": (["高雄市"], "fill"),
}


def largest(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax() if n > 1 else mask.astype(bool)


def drawn_units(masks, vis_frac, body, ink, H, W, args):
    """Three-way decision per unit: drawn / undrawn / ignore. -> {name: info}

    drawn    ground truth. Either the unit lies on the map body (cover >=
             min_cover) and its free boundary is inked ("fill"), or its interior
             is blank but its free boundary is inked ("outline": an outline map).
    undrawn  the figure clearly does not show it (blank interior, blank free
             boundary). A method that predicts it is charged a false positive.
    ignore   everything in between: too small to judge, a sliver of a county
             that mostly lies off the figure, a half-covered unit, or body
             coverage with no boundary to confirm it (typically a legend or
             title sitting on a blank neighbour). Ignored units are neither
             ground truth nor false positives.

    "Free boundary" is the part of the unit's outline that is inside the image
    and not next to a filled neighbour, so a blank neighbour gets no credit for
    the edge of the filled county beside it.
    """
    k3 = np.ones((3, 3), np.uint8)
    near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    inner = np.zeros((H, W), dtype=bool)
    inner[4:H - 4, 4:W - 4] = True
    cover = {n: float((m & body).sum()) / m.sum() for n, m in masks.items()}
    filled = {n for n, c in cover.items() if c >= args.min_cover}
    info = {}
    for n, m in masks.items():
        u8 = m.astype(np.uint8)
        edge = (u8 & (1 - cv2.erode(u8, k3))).astype(bool) & inner
        others = np.zeros((H, W), dtype=np.uint8)
        for o in filled - {n}:
            others |= masks[o].astype(np.uint8)
        free = edge & ~cv2.dilate(others, np.ones((15, 15), np.uint8)).astype(bool)
        o = float((free & near_ink).sum()) / free.sum() if free.sum() >= 40 else None
        c, share = cover[n], float(m.sum()) / (H * W)
        sliver = vis_frac.get(n, 1.0) < 0.25 and share < 0.10
        state, how = "ignore", ""
        if share >= args.min_area_frac and not sliver:
            if c >= args.min_cover and (o >= 0.5 if o is not None else c >= 0.8):
                state, how = "drawn", "fill"
            elif o is not None and o >= 0.7:
                state, how = "drawn", "outline"
        if state == "ignore" and share >= args.min_area_frac:
            if c < 0.2 and (o is None or o < 0.3):
                state = "undrawn"
        info[n] = {"area_frac": share, "cover": c, "outline": o, "vis_frac": vis_frac.get(n, 1.0),
                   "state": state, "how": how, "drawn": state == "drawn"}
    return info


def rasterise(gdf, name_col, transform, H, W):
    """-> {name: bool[H,W]}; same-named units are unioned (the scorer's convention)."""
    out = {}
    for name, geom in zip(gdf[name_col], gdf.geometry):
        if geom is None or geom.is_empty:
            continue
        m = features.rasterize([(geom, 1)], out_shape=(H, W), transform=transform,
                               fill=0, dtype="uint8").astype(bool)
        if m.any():
            out[name] = out[name] | m if name in out else m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--src", default="/home/railohail/modified-gis-data")
    ap.add_argument("--out", default=os.path.join(V3_DIR, "real_figures"))
    ap.add_argument("--min_cover", type=float, default=0.5)
    ap.add_argument("--min_area_frac", type=float, default=0.002)
    args = ap.parse_args()

    for d in ("images", "gt", "qa"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    counties = gpd.read_file(COUNTY_SHP)
    towns = gpd.read_file(TOWN_SHP)
    try:
        font = ImageFont.truetype("/home/railohail/.fonts/NotoSansCJKtc-Regular.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    manifest = []
    for path in sorted(glob.glob(os.path.join(args.src, "*_modified.tif"))):
        stem = stem_of(path)
        with rasterio.open(path) as ds:
            rgb = read_rgb(ds)
            tf = ds.transform
            box = ds.bounds
        H, W = rgb.shape[:2]
        Image.fromarray(rgb).save(os.path.join(args.out, "images", stem + ".png"))

        sub_c = counties.cx[box.left:box.right, box.bottom:box.top]
        sub_t = towns.cx[box.left:box.right, box.bottom:box.top]
        all_c = rasterise(sub_c, "COUNTYNAME", tf, H, W)
        all_t = rasterise(sub_t, "TOWNNAME", tf, H, W)
        land = np.zeros((H, W), dtype=np.uint8)
        for m in all_c.values():
            land |= m.astype(np.uint8)
        # sea = clearly off the coast (tolerance for registration error)
        sea = cv2.dilate(land, np.ones((17, 17), np.uint8)) == 0
        body, ink = map_body(rgb, sea)

        from shapely.geometry import box as _box
        view = _box(box.left, box.bottom, box.right, box.top)
        vis = {}
        for name, geom in zip(sub_c["COUNTYNAME"], sub_c.geometry):
            if geom is not None and not geom.is_empty and geom.area > 0:
                vis[name] = vis.get(name, 0.0) + geom.intersection(view).area / geom.area
        info_c = drawn_units(all_c, vis, body, ink, H, W, args)
        manual_names, manual_how = MANUAL_DRAWN.get(stem, ([], None))
        for n in manual_names:
            info_c[n].update(state="drawn", how="manual", drawn=True)

        # Ground truth is the part of the unit the figure draws: a filled unit is
        # clipped to the map body (a county that is only half shown is scored on
        # that half); an outline-only unit keeps its full shape.
        body_closed = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE,
                                       np.ones((9, 9), np.uint8)).astype(bool)
        if manual_how == "fill":
            body_closed = largest(body_closed)
        elif manual_how:
            county, towns_in = manual_names[0], manual_how[1]
            pick = sub_t[(sub_t["COUNTYNAME"] == county) & sub_t["TOWNNAME"].isin(towns_in)]
            body_closed = np.zeros((H, W), dtype=bool)
            for m in rasterise(pick, "TOWNNAME", tf, H, W).values():
                body_closed |= m
        gt_c = {n: (m if info_c[n]["how"] == "outline" else m & body_closed)
                for n, m in all_c.items() if info_c[n]["drawn"]}
        ignore_c = [n for n, v in info_c.items() if v["state"] == "ignore"]

        parent = dict(zip(sub_t["TOWNNAME"], sub_t["COUNTYNAME"]))
        gt_t, ignore_t = {}, []
        for n, m in all_t.items():
            p = parent.get(n)
            pstate = info_c[p]["state"] if p in info_c else "undrawn"
            if pstate == "undrawn":
                continue                                   # predicting it is a false positive
            c = float((m & (body_closed if manual_how else body)).sum()) / m.sum()
            big = m.sum() >= args.min_area_frac * H * W
            if pstate == "drawn" and big and info_c[p]["how"] == "outline":
                gt_t[n] = m
            elif pstate == "drawn" and big and c >= args.min_cover:
                gt_t[n] = m & body_closed
            elif pstate == "drawn" and big and c < 0.2:
                continue                                   # blank part of a drawn county
            else:
                ignore_t.append(n)

        np.savez_compressed(
            os.path.join(args.out, "gt", stem + ".npz"), H=H, W=W,
            county_names=np.array(list(gt_c), dtype=object),
            county_masks=np.array([np.packbits(m) for m in gt_c.values()], dtype=object),
            town_names=np.array(list(gt_t), dtype=object),
            town_masks=np.array([np.packbits(m) for m in gt_t.values()], dtype=object),
            ignore_county=np.array(ignore_c, dtype=object),
            ignore_town=np.array(ignore_t, dtype=object),
            # raw (unclipped) shapefile masks of every county in view, with the
            # drawn/undrawn/ignore decision: registration_alignment.py needs the
            # untouched boundary, not the one clipped to the map body
            all_county_names=np.array(list(all_c), dtype=object),
            all_county_masks=np.array([np.packbits(m) for m in all_c.values()], dtype=object),
            all_county_state=np.array([info_c[n]["state"] for n in all_c], dtype=object),
            all_county_cover=np.array([info_c[n]["cover"] for n in all_c], dtype=float),
            body=np.packbits(body), allow_pickle=True)

        # QA overlay: drawn counties green, undrawn red, township lines thin blue
        vis_img = rgb.copy()
        for n, m in gt_t.items():
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis_img, cs, -1, (40, 90, 255), 1)
        for n, m in all_c.items():
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            col = {"drawn": (0, 170, 0), "ignore": (255, 150, 0), "undrawn": (230, 0, 0)}[info_c[n]["state"]]
            cv2.drawContours(vis_img, cs, -1, col, 2)
        pil = Image.fromarray(vis_img)
        dr = ImageDraw.Draw(pil)
        for n, m in gt_c.items():
            ys, xs = np.nonzero(m)
            dr.text((int(xs.mean()) - 18, int(ys.mean()) - 7), n, fill=(0, 90, 0), font=font,
                    stroke_width=2, stroke_fill=(255, 255, 255))
        pil.save(os.path.join(args.out, "qa", stem + ".png"))

        manifest.append({
            "image": stem + ".png", "source": source_of(stem), "tif": os.path.basename(path),
            "H": H, "W": W, "body_frac": float(body.mean()),
            "n_county": len(gt_c), "n_township": len(gt_t),
            "counties": {n: round(float(m.sum()) / (H * W), 4) for n, m in gt_c.items()},
            "how": {n: info_c[n]["how"] for n in gt_c},
            "ignore_counties": ignore_c,
            "undrawn_counties": [n for n, v in info_c.items() if v["state"] == "undrawn"],
            "n_ignore_township": len(ignore_t),
            "detail": {n: {k: (None if v[k] is None else round(v[k], 3))
                           for k in ("area_frac", "cover", "outline", "vis_frac")} | {"state": v["state"]}
                       for n, v in info_c.items()},
        })
        print(f"{stem:34s} {W}x{H}  body={body.mean():.2f}  counties={len(gt_c)} "
              f"({'/'.join(gt_c)})  towns={len(gt_t)}  ignore={'/'.join(ignore_c)}")

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"min_cover": args.min_cover, "min_area_frac": args.min_area_frac,
                   "images": manifest}, f, ensure_ascii=False, indent=1)
    n0 = sum(1 for m in manifest if m["n_county"] == 0)
    print(f"\n{len(manifest)} figures, {len({m['source'] for m in manifest})} sources; "
          f"{n0} with no drawn county\n-> {args.out}/manifest.json")


if __name__ == "__main__":
    main()
