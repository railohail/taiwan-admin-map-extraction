"""
Coordinate-convention decoding for the VLM-only baselines.

THE PROBLEM
-----------
All VLM-only baselines send the identical prompt, which asks for polygon
coordinates on a 1000x1000 normalised grid. The models do not agree:

    model            max-coord/1000     max-coord/image-dim   convention
    Gemini           0.96 / 0.91        1.43 / 1.44           normalised (as asked)
    GPT-5.6-sol      0.97 / 0.95        1.44 / 1.50           normalised (as asked)
    Claude Opus 4.8  0.74 / 0.67        1.01 / 1.00           RAW IMAGE PIXELS

Claude emits pixel coordinates, matching Anthropic's documented Opus 4.7+
behaviour that returned coordinates map 1:1 to image pixels. Decoding those on
the 1000-grid squashes every polygon into the top-left corner: on the same
responses, county mean IoU reads 0.096 instead of 0.205. That measures
coordinate-convention compliance, not boundary-tracing ability.

THE FIX
-------
`detect_coord_mode` decides per response using ONLY the returned coordinates and
the image size -- it never looks at ground truth, so it cannot be tuned to
flatter any model. It is applied identically to every model.

Validation on the saved responses: Gemini 80/81 and GPT 96/98 are classified
`normalized` (i.e. their published numbers are essentially unchanged), Claude
25/28 `pixel`. The rule independently flags exactly the Claude images whose
alternative decoding scored better, which is the check it was not given.

LIMITATION
----------
The two conventions are only separable when the image is materially smaller than
the 1000-grid. Every image in this dataset is 535-800 px, so they separate
cleanly. On a ~1000 px image the rule degrades to "normalised", which is the
instructed convention and therefore the safe default.
"""

import numpy as np
import cv2

COORD_SCALE = 1000


def _all_points(regions):
    return [p for r in regions
            for p in (r.get("polygon") or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2]


def _axis_mode(max_v, extent, tol=1.05, grid_frac=0.95):
    """Convention for ONE axis, from its maximum coordinate and the image extent."""
    if max_v > extent * tol:
        return "normalized"          # runs outside the image: cannot be pixels
    if max_v > COORD_SCALE * grid_frac:
        return "normalized"          # reaches the top of the 1000-grid
    return "pixel"


def detect_coord_mode_axes(regions, W, H, tol=1.05, grid_frac=0.95):
    """Return (x_mode, y_mode). Ground-truth free.

    The axes are resolved INDEPENDENTLY because Claude Fable 5 mixes conventions
    within a single response -- e.g. on an 800x334 image it returned x in [0,1000]
    (normalised) and y in [0,333] (pixels). Forcing one convention on both axes
    divides the pixel axis by 1000 and collapses every polygon into a thin strip;
    the JSON still parses and the shapes still look plausible, so the error is
    silent. Resolving per axis fixes it.
    """
    pts = _all_points(regions)
    if not pts:
        return "normalized", "normalized"
    try:
        mx = max(float(p[0]) for p in pts)
        my = max(float(p[1]) for p in pts)
    except (TypeError, ValueError):
        return "normalized", "normalized"
    return _axis_mode(mx, W, tol, grid_frac), _axis_mode(my, H, tol, grid_frac)


def detect_coord_mode(regions, W, H, tol=1.05, grid_frac=0.95):
    """Back-compatible single-label view: "pixel" only when BOTH axes are pixels."""
    xm, ym = detect_coord_mode_axes(regions, W, H, tol, grid_frac)
    return "pixel" if (xm == "pixel" and ym == "pixel") else "normalized"


def decode_regions(regions, H, W, sent_hw=None, mode="auto"):
    """Rasterise {name, polygon} regions to {name: bool[H,W]}.

    mode: "auto" (detect per response), "pixel", or "normalized".
    sent_hw: (h, w) of the image actually sent to the model, when it was resized.
    """
    sh, sw = sent_hw if sent_hw else (H, W)
    if mode == "auto":
        xm, ym = detect_coord_mode_axes(regions, sw, sh)
        mode = f"{xm[0]}{ym[0]}"  # "pp", "nn", "np", "pn"
    elif mode == "pixel":
        xm = ym = "pixel"
    else:
        xm = ym = "normalized"

    sx = W / float(sw) if xm == "pixel" else W / float(COORD_SCALE)
    sy = H / float(sh) if ym == "pixel" else H / float(COORD_SCALE)

    masks = {}
    for r in regions:
        name = r.get("name")
        poly = r.get("polygon")
        if not name or not isinstance(poly, list) or len(poly) < 3:
            continue
        pts = []
        for p in poly:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    pts.append([float(p[0]) * sx, float(p[1]) * sy])
                except (TypeError, ValueError):
                    continue
        if len(pts) < 3:
            continue
        if name not in masks:
            masks[name] = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(masks[name], [np.array(pts, dtype=np.int32)], 1)
    return {n: m.astype(bool) for n, m in masks.items() if m.any()}, mode
