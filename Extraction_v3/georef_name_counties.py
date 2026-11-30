"""
Which counties does a real figure draw? First step of shape-based georeferencing:
none of the 80 figures prints coordinates (georef_triage.py), so a shapefile can
only be aligned to one once we know which outline to align. Uses Opus 5.5.

Run: PIPE_VLM=opus55 python georef_name_counties.py    (conda `plus`)
"""

import os
import sys
import json
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
from Extraction_v3.vlm_provider import generate, active_provider_name

V3_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GEOREF_ROOT", os.path.join(V3_DIR, "real_figures"))
OUT = os.path.join(ROOT, "georef")
TAG = "" if active_provider_name() == "opus55" else "_" + active_provider_name()

PROMPT = """This is a map figure of part of Taiwan from a published paper.
List the administrative counties/cities that the MAIN map body draws. Ignore inset
locator maps and neighbours that are only named or left blank outside the study area.
Use the current names below; older names map to the current ones (e.g. 臺北縣 -> 新北市,
高雄縣 -> 高雄市, 臺南縣 -> 臺南市, 臺中縣 -> 臺中市, 桃園縣 -> 桃園市).

Names: {names}

If only part of a county is drawn, set "partial": true.
Return JSON: {{"counties": [names], "partial": bool, "note": str}}"""


def one(e):
    stem = e["image"][:-4]
    path = os.path.join(OUT, "names" + TAG, stem + ".json")
    if os.path.exists(path):
        return
    img = Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB")
    big = img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
    try:
        rec = json.loads(generate([PROMPT.format(names="、".join(NAMES)), big]))
    except Exception as ex:
        rec = {"counties": [], "error": f"{type(ex).__name__}: {ex}"[:200]}
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {stem:30s} {rec.get('counties')} partial={rec.get('partial')}", flush=True)


NAMES = json.load(open(os.path.join(OUT, "county_names.json"), encoding="utf-8"))

if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "names" + TAG), exist_ok=True)
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, manifest))
    print("NAMING DONE")
