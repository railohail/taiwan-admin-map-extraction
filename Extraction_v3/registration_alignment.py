"""
How well is each real figure registered to the shapefile? A measured answer.

The ground truth for the real-figure set is not drawn by hand: it is the MOI
shapefile rasterised through each figure's georeferencing. The only human step
is the registration, so annotation quality IS registration quality, and that
can be measured without a second annotator:

  For each figure, take the raw shapefile outline of the fully drawn counties,
  keep the part that faces sea or a blank neighbour (always printed, unlike the
  lines between filled counties), and measure for every outline pixel the
  distance to the nearest printed edge in the image.

Reported per figure: median and 90th-percentile distance in pixels and as a
fraction of the image diagonal, and the share of boundary within 2 / 4 / 8 px.
A null baseline shifts the same boundary by a random 5% of the diagonal, to
show what an unregistered boundary scores on the same images.

Run:  /home/railohail/miniconda3/envs/gis/bin/python registration_alignment.py
"""
import os, json, csv
import cv2
import numpy as np
from PIL import Image

V3_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(V3_DIR, "real_figures")


def boundary_of(mask):
    u8 = mask.astype(np.uint8)
    return (u8 & (1 - cv2.erode(u8, np.ones((3, 3), np.uint8)))).astype(bool)


def main():
    rng = np.random.default_rng(0)
    man = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))["images"]
    rows = []
    for e in man:
        stem = e["image"][:-4]
        z = np.load(os.path.join(ROOT, "gt", stem + ".npz"), allow_pickle=True)
        H, W = int(z["H"]), int(z["W"])
        un = lambda p: np.unpackbits(np.asarray(p, dtype=np.uint8), count=H * W).reshape(H, W).astype(bool)
        names, states, cover = list(z["all_county_names"]), list(z["all_county_state"]), z["all_county_cover"]
        raw = {n: un(m) for n, m in zip(names, z["all_county_masks"])}
        # Use the RAW shapefile outline (the scored ground truth is clipped to the
        # drawn area, so its edge would match the image by construction). Only
        # fully drawn counties, and only the part of their outline that faces
        # sea or a blank neighbour: that edge is always printed, whereas the line
        # between two filled counties is often omitted by the figure.
        full = [n for n, st, c in zip(names, states, cover) if st == "drawn" and c >= 0.9]
        if not full:
            continue
        union = np.zeros((H, W), dtype=bool)
        for n in full:
            union |= raw[n]
        shared = np.zeros((H, W), dtype=np.uint8)
        for n, st in zip(names, states):
            if n not in full and st != "undrawn":
                shared |= raw[n].astype(np.uint8)
        inner = np.zeros((H, W), dtype=bool)
        inner[6:H - 6, 6:W - 6] = True          # the image frame is not a map boundary
        b = boundary_of(union) & inner & ~cv2.dilate(shared, np.ones((13, 13), np.uint8)).astype(bool)
        if b.sum() < 50:
            continue
        gray = cv2.cvtColor(np.array(Image.open(os.path.join(ROOT, "images", e["image"])).convert("RGB")),
                            cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 35, 110) > 0
        dist = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)
        d = dist[b]
        diag = float(np.hypot(H, W))
        # null: same boundary, shifted 5% of the diagonal in a random direction
        null = []
        ys, xs = np.nonzero(b)
        for _ in range(20):
            a = rng.uniform(0, 2 * np.pi)
            yy = np.clip((ys + 0.05 * diag * np.sin(a)).astype(int), 0, H - 1)
            xx = np.clip((xs + 0.05 * diag * np.cos(a)).astype(int), 0, W - 1)
            null.append(np.median(dist[yy, xx]))
        rows.append({"image": e["image"], "source": e["source"], "boundary_px": int(b.sum()),
                     "median_px": float(np.median(d)), "p90_px": float(np.percentile(d, 90)),
                     "median_pct_diag": 100 * float(np.median(d)) / diag,
                     "within_2px": float((d <= 2).mean()), "within_4px": float((d <= 4).mean()),
                     "within_8px": float((d <= 8).mean()), "null_median_px": float(np.mean(null))})
    with open(os.path.join(V3_DIR, "registration_alignment.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    col = lambda k: np.array([r[k] for r in rows])
    print(f"REGISTRATION ALIGNMENT  ({len(rows)} figures with a fully drawn county)")
    print(f"  median boundary-to-edge distance : {np.median(col('median_px')):.2f} px "
          f"(mean {col('median_px').mean():.2f}, worst {col('median_px').max():.1f})   "
          f"= {np.median(col('median_pct_diag')):.2f}% of the image diagonal")
    print(f"  null (boundary shifted 5% diag)  : {np.median(col('null_median_px')):.2f} px")
    for k in ("within_2px", "within_4px", "within_8px"):
        print(f"  boundary {k.replace('_', ' ')}: mean {col(k).mean():.3f}   median {np.median(col(k)):.3f}")
    print(f"  figures with median <= 2 px: {(col('median_px') <= 2).sum()}   "
          f"<= 4 px: {(col('median_px') <= 4).sum()}   > 8 px: {(col('median_px') > 8).sum()}")
    worst = sorted(rows, key=lambda r: -r["median_px"])[:6]
    print("  worst:", ", ".join(f"{r['image'][:-4]} {r['median_px']:.1f}px" for r in worst))
    json.dump({"n": len(rows), "median_px": float(np.median(col("median_px"))),
               "median_pct_diag": float(np.median(col("median_pct_diag"))),
               "null_median_px": float(np.median(col("null_median_px"))),
               "within_4px_mean": float(col("within_4px").mean()),
               "within_8px_mean": float(col("within_8px").mean())},
              open(os.path.join(V3_DIR, "registration_alignment.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
