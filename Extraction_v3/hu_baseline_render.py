"""
Hu et al. (2022, IJGIS) baseline, step 1: render base silhouettes.

Their GIS-based data augmentation starts from one shapefile per candidate
area, projects it under p map projections, and rasterises each projection to a
plain map image of that area alone. This script does exactly that for the 22
Taiwanese counties under 5 projections (their p = 5): Plate Carree and Web
Mercator, which they add to every category, plus one equal-area, one conformal
and one equidistant projection centred on Taiwan, as they select per region.

Output: hu_baseline/base/<county_index>_<projection>.png, black area on white,
square. The remaining strategies (scaling, resizing, rotation, noise, blurring,
binarisation) are image operations and are applied in hu_baseline_train.py.

Run:  /home/railohail/miniconda3/envs/gis/bin/python hu_baseline_render.py
"""
import os, json
import numpy as np
import geopandas as gpd
from rasterio import features
from affine import Affine
from PIL import Image

V3_DIR = os.path.dirname(os.path.abspath(__file__))
COUNTY_SHP = "/home/railohail/GIS_GEN/datasets/shapefile/county/COUNTY_MOI_1130718.shp"
OUT = os.path.join(V3_DIR, "hu_baseline", "base")
SIZE, MARGIN = 512, 0.12
PROJ = {
    "platecarree": "EPSG:4326",
    "webmercator": "EPSG:3857",
    "albers": "+proj=aea +lat_1=22.5 +lat_2=24.5 +lat_0=23.5 +lon_0=121 +datum=WGS84 +units=m",
    "lambertconf": "+proj=lcc +lat_1=22.5 +lat_2=24.5 +lat_0=23.5 +lon_0=121 +datum=WGS84 +units=m",
    "equidconic": "+proj=eqdc +lat_1=22.5 +lat_2=24.5 +lat_0=23.5 +lon_0=121 +datum=WGS84 +units=m",
}


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gpd.read_file(COUNTY_SHP).set_crs("EPSG:4326", allow_override=True)
    names = sorted(g["COUNTYNAME"].unique())
    json.dump(names, open(os.path.join(V3_DIR, "hu_baseline", "classes.json"), "w"), ensure_ascii=False)
    for pname, crs in PROJ.items():
        gp = g.to_crs(crs)
        for ci, name in enumerate(names):
            geom = gp[gp["COUNTYNAME"] == name].geometry.union_all()
            x0, y0, x1, y1 = geom.bounds
            span = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            px = span / SIZE
            tf = Affine(px, 0, cx - span / 2, 0, -px, cy + span / 2)
            m = features.rasterize([(geom, 1)], out_shape=(SIZE, SIZE), transform=tf, fill=0, dtype="uint8")
            Image.fromarray(np.where(m > 0, 0, 255).astype(np.uint8)).save(
                os.path.join(OUT, f"{ci:02d}_{pname}.png"))
    print(f"{len(names)} counties x {len(PROJ)} projections -> {OUT}")


if __name__ == "__main__":
    main()
