"""
Can a figure be georeferenced from coordinates printed on it?

The Academia Sinica GIS Center post of 2026-10-26 georeferences two Taiwan maps
with a VLM reading EPSG:3826 grid labels or frame bars. That only applies to a
figure that prints coordinates, so before testing accuracy this asks how many of
the 80 real figures do. Each figure is inspected at 2x by the same model the post
used (Claude Opus 5.5).

Positive controls: six figures get a lon/lat graticule with labels drawn from
their true transform. A model that misses these cannot be trusted when it says
the real figures have no coordinates.

Run (transforms.json is written once from the GeoTIFFs in the `gis` env; this runs in `plus`):
  PIPE_VLM=opus55 python georef_triage.py
"""

import os
import sys
import csv
import json
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
from Extraction_v3.vlm_provider import generate, active_provider_name

V3_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(V3_DIR, "real_figures")
OUT = os.path.join(ROOT, "georef")
# Opus 5.5 is the baseline run and keeps the unsuffixed paths
TAG = "" if active_provider_name() == "opus55" else "_" + active_provider_name()
CONTROLS = ["data_0492_32258_1", "data_1017_21338", "data_1250_2064",
            "data_3127_41055", "data_6868_31227", "data_7179_21435"]

PROMPT = """You are inspecting a map figure ({w}x{h} pixels, enlarged 2x) from a published paper.
Decide whether it could be georeferenced from COORDINATES PRINTED ON THE FIGURE.

Report only what is actually visible:
- coordinate_grid: grid or graticule lines drawn across the map
- coordinate_ticks: tick marks along a frame or axis
- frame_bars: an alternating black-and-white graduated map frame
- coordinate_labels: every printed coordinate value, copied exactly (e.g. 121°30'E, 25°N, 2750000). Numbers on a scale bar, legend, or data classes are NOT coordinates.
- usable: true only if at least two distinct coordinate values on each axis can be read and located.
- other_aids: other things on the figure that could locate it (place names, inset locator map, scale bar, north arrow).

Return JSON: {{"coordinate_grid": bool, "coordinate_ticks": bool, "frame_bars": bool, "coordinate_labels": [str], "usable": bool, "other_aids": [str], "note": str}}"""


def add_graticule(img, tf, step):
    """Draw labelled lon/lat lines using the figure's true transform (control only)."""
    W, H = img.size
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    a, c, e, f = tf
    lon0, lon1 = c, c + a * W
    lat1, lat0 = f, f + e * H
    for lon in np.arange(np.ceil(lon0 / step) * step, lon1, step):
        x = (lon - c) / a
        d.line([(x, 0), (x, H)], fill=(90, 90, 90))
        d.text((x + 2, 2), f"{lon:.2f}E", fill=(0, 0, 0), font=font)
    for lat in np.arange(np.ceil(lat0 / step) * step, lat1, step):
        y = (lat - f) / e
        d.line([(0, y), (W, y)], fill=(90, 90, 90))
        d.text((2, y + 2), f"{lat:.2f}N", fill=(0, 0, 0), font=font)
    return img


def one(job):
    name, img, control = job
    w, h = img.size
    big = img.resize((w * 2, h * 2), Image.LANCZOS)
    path = os.path.join(OUT, "triage" + TAG, name + ".json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    try:
        rec = json.loads(generate([PROMPT.format(w=w, h=h), big]))
    except Exception as ex:
        rec = {"error": f"{type(ex).__name__}: {ex}"[:200]}
    rec.update(image=name, control=control)
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {name:36s} usable={rec.get('usable')} labels={rec.get('coordinate_labels')}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--transforms", default=os.path.join(OUT, "transforms.json"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "triage" + TAG), exist_ok=True)
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    tfs = json.load(open(args.transforms))

    jobs = [(e["image"][:-4], Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB"), False)
            for e in manifest]
    for s in CONTROLS:
        img = Image.open(os.path.join(ROOT, "images", s + ".png")).convert("RGB")
        t = tfs[s]
        span = abs(t[0]) * img.size[0]
        step = 0.05 if span < 0.4 else 0.1 if span < 1 else 0.25
        jobs.append(("CONTROL_" + s, add_graticule(img, (t[0], t[2], t[4], t[5]), step), True))

    with ThreadPoolExecutor(args.workers) as ex:
        recs = list(ex.map(one, jobs))

    with open(os.path.join(OUT, f"triage{TAG}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "control", "usable", "grid", "ticks", "frame", "labels", "other_aids", "note", "error"])
        for r in recs:
            w.writerow([r["image"], r["control"], r.get("usable"), r.get("coordinate_grid"),
                        r.get("coordinate_ticks"), r.get("frame_bars"), r.get("coordinate_labels"),
                        r.get("other_aids"), r.get("note"), r.get("error", "")])
    real = [r for r in recs if not r["control"]]
    ctrl = [r for r in recs if r["control"]]
    print(f"\nreal figures usable: {sum(bool(r.get('usable')) for r in real)}/{len(real)}; "
          f"any printed label: {sum(bool(r.get('coordinate_labels')) for r in real)}; "
          f"errors: {sum('error' in r for r in real)}")
    print(f"positive controls usable: {sum(bool(r.get('usable')) for r in ctrl)}/{len(ctrl)}")


if __name__ == "__main__":
    main()
