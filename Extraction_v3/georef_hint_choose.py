"""
Stage 3 of detector -> alignment -> VLM: the model sees the figure, the detector's
hints, and overlays of each candidate, then picks one, falls back to the detector,
or revises the counties (which triggers one re-alignment in the score stage).

--v2 gives no detector hint text, so a wrong detector label cannot anchor the
choice; the options carry only the overlays and their fit distance.

--v3 is the same protocol over hint3/: options A-F, detector as G.

Run: PIPE_VLM=opus55 python georef_hint_choose.py [--v2 | --v3]    (conda `plus`, also PIPE_VLM=astra)
"""

import os
import sys
import json
import argparse
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
from Extraction_v3.vlm_provider import generate, active_provider_name

V3_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GEOREF_ROOT", os.path.join(V3_DIR, "real_figures"))
OUT = os.path.join(ROOT, "georef", "hint")
OUT2 = os.path.join(ROOT, "georef", "hint2")
OUT3 = os.path.join(ROOT, "georef", "hint3")
TAG = "_" + active_provider_name()
NAMES = json.load(open(os.path.join(ROOT, "georef", "county_names.json"), encoding="utf-8"))

PROMPT = """You are checking automatic georeferencing of a map figure of part of Taiwan from a published paper.
The first image is the original figure. The next images are numbered options:
- Options A-D overlay magenta boundaries of named counties, taken from the official shapefile and aligned to the figure by a program.
- Option E, if present, is a segmentation detector's own regions, tinted blue and labelled.

Detector hints (may be wrong): {hint}

Pick the option whose named counties match what the MAIN map draws (ignore inset locator maps and blank neighbours) and whose boundaries lie on the figure's printed boundaries. Check coastlines and outer edges. Prefer E when its region covers the map correctly and A-D are misaligned.
If every option names the wrong counties, answer "revise" and list the right ones from: {names}
Older names map to current ones (臺北縣 -> 新北市, 高雄縣 -> 高雄市, 臺南縣 -> 臺南市, 臺中縣 -> 臺中市, 桃園縣 -> 桃園市).

Return JSON: {{"choice": "A"|"B"|"C"|"D"|"E"|"revise", "counties": [names, only for revise], "why": str}}"""


PROMPT_V2 = """You are checking automatic georeferencing of a map figure of part of Taiwan from a published paper.
The first image is the original figure. The next images are lettered options:
- Options A-E, as present, overlay magenta boundaries of named counties, taken from the official shapefile and aligned to the figure by a program. Their order means nothing.
- Option F, if present, is a segmentation detector's own regions, tinted blue and labelled.

Judge each option from the images. Pick the one whose named counties match what the MAIN map draws (ignore inset locator maps and blank neighbours) and whose boundaries lie on the figure's printed boundaries. Check coastlines and outer edges. Prefer F when its regions cover the map correctly and every other option is misaligned.
If every option names the wrong counties, answer "revise" and list the right ones from: {names}
Older names map to current ones (臺北縣 -> 新北市, 高雄縣 -> 高雄市, 臺南縣 -> 臺南市, 臺中縣 -> 臺中市, 桃園縣 -> 桃園市).

Return JSON: {{"choice": "A"|"B"|"C"|"D"|"E"|"F"|"revise", "counties": [names, only for revise], "why": str}}"""


def one_v2(e):
    stem = e["image"][:-4]
    path = os.path.join(OUT2, "choice" + TAG, stem + ".json")
    if os.path.exists(path):
        return
    cand = json.load(open(os.path.join(OUT2, stem + ".cand.json"), encoding="utf-8"))
    parts = [PROMPT_V2.format(names="、".join(NAMES)), "Original figure:",
             Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB")]
    for L, c in cand.items():
        parts += [f"Option {L}: {'、'.join(c['counties'])} (outline-to-ink distance {c['cost']} px):",
                  Image.open(os.path.join(OUT2, "overlay", f"{stem}_{L}.png")).convert("RGB")]
    p = os.path.join(OUT2, "overlay", f"{stem}_F.png")
    if os.path.exists(p):
        parts += ["Option F: detector regions:", Image.open(p).convert("RGB")]
    try:
        rec = json.loads(generate(parts))
    except Exception as ex:
        rec = {"choice": "F", "error": f"{type(ex).__name__}: {ex}"[:200]}
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {stem:30s} {rec.get('choice')} {rec.get('counties', '')} {rec.get('error', '')}", flush=True)


PROMPT_V3 = """You are checking automatic georeferencing of a map figure of part of Taiwan from a published paper.
The first image is the original figure. The next images are lettered options:
- Options A-F, as present, overlay magenta boundaries of named counties, taken from the official shapefile and aligned to the figure by a program. Their order means nothing.
- Option G, if present, is a segmentation detector's own regions, tinted blue and labelled.

Judge each option from the images. Pick the one whose named counties match what the MAIN map draws (ignore inset locator maps and blank neighbours) and whose boundaries lie on the figure's printed boundaries. Check coastlines and outer edges. Prefer G when its regions cover the map correctly and every other option is misaligned.
If every option names the wrong counties, answer "revise" and list the right ones from: {names}
Older names map to current ones (臺北縣 -> 新北市, 高雄縣 -> 高雄市, 臺南縣 -> 臺南市, 臺中縣 -> 臺中市, 桃園縣 -> 桃園市).

Return JSON: {{"choice": "A"|"B"|"C"|"D"|"E"|"F"|"G"|"revise", "counties": [names, only for revise], "why": str}}"""


def one_v3(e):
    stem = e["image"][:-4]
    path = os.path.join(OUT3, "choice" + TAG, stem + ".json")
    if os.path.exists(path):
        return
    cand = json.load(open(os.path.join(OUT3, stem + ".cand.json"), encoding="utf-8"))
    parts = [PROMPT_V3.format(names="、".join(NAMES)), "Original figure:",
             Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB")]
    for L, c in cand.items():
        parts += [f"Option {L}: {'、'.join(c['counties'])} (outline-to-ink distance {c['cost']} px):",
                  Image.open(os.path.join(OUT3, "overlay", f"{stem}_{L}.png")).convert("RGB")]
    p = os.path.join(OUT3, "overlay", f"{stem}_G.png")
    if os.path.exists(p):
        parts += ["Option G: detector regions:", Image.open(p).convert("RGB")]
    try:
        rec = json.loads(generate(parts))
    except Exception as ex:
        rec = {"choice": "G", "error": f"{type(ex).__name__}: {ex}"[:200]}
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {stem:30s} {rec.get('choice')} {rec.get('counties', '')} {rec.get('error', '')}", flush=True)


def one(e):
    stem = e["image"][:-4]
    path = os.path.join(OUT, "choice" + TAG, stem + ".json")
    if os.path.exists(path):
        return
    cand = json.load(open(os.path.join(OUT, stem + ".cand.json"), encoding="utf-8"))
    hint = json.load(open(os.path.join(OUT, stem + ".json"), encoding="utf-8"))
    total = sum(hint["vote"].values()) or 1.0
    votes = sorted(hint["vote"].items(), key=lambda kv: -kv[1])[:5]
    text = json.dumps({"counties": hint["counties"], "after_rules": hint["rule"],
                       "township_vote_share": {k: round(v / total, 2) for k, v in votes}}, ensure_ascii=False)
    parts = [PROMPT.format(hint=text, names="、".join(NAMES)), "Original figure:",
             Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB")]
    for L, c in cand.items():
        parts += [f"Option {L}: {'、'.join(c['counties'])} (outline-to-ink distance {c['cost']} px):",
                  Image.open(os.path.join(OUT, "overlay", f"{stem}_{L}.png")).convert("RGB")]
    p = os.path.join(OUT, "overlay", f"{stem}_E.png")
    if os.path.exists(p):
        parts += ["Option E: detector regions:", Image.open(p).convert("RGB")]
    try:
        rec = json.loads(generate(parts))
    except Exception as ex:
        rec = {"choice": "E", "error": f"{type(ex).__name__}: {ex}"[:200]}
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {stem:30s} {rec.get('choice')} {rec.get('counties', '')} {rec.get('error', '')}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--v3", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT3 if args.v3 else OUT2 if args.v2 else OUT, "choice" + TAG), exist_ok=True)
    manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    if args.limit:
        manifest = manifest[:args.limit]
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(one_v3 if args.v3 else one_v2 if args.v2 else one, manifest))
    print("CHOOSE DONE")
