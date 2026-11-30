"""
Hu et al. (2022, IJGIS) baseline, step 2: train and test the classifier.

Reproduces their method on our task so the two can be compared on the one
question both can answer: WHICH county is a map mainly about.

Training data, as in their Section 3.3. Each base silhouette (22 counties x 5
projections, from hu_baseline_render.py) is expanded by
    scaling   9  (0, +-5, +-10, +-15, +-20 %)
    resizing  5  (width-to-height 100, 50, 75, 125, 150 %)
    rotation  7  (0, +-10, +-20, +-30 degrees)
    quality   3  (as is, Gaussian blur sigma in (0,3], Gaussian noise sd 0.1)
    polarity  2  (black-on-white and white-on-black binary images)
= 1,890 images per projection, 9,450 per county, 207,900 in total, the same
counts they report. Images are generated on the fly, deterministically.

Model, as in their Section 3.4: ImageNet-pretrained ResNet-50 or Inception-v3
with the output layer replaced by one neuron per candidate area, fine-tuned.

Test, as in their Section 3.5: the test image is converted to a binary image
with Triangle thresholding and classified. No test image is used in training.

Test sets:
  real   the 80 georeferenced published figures (real_figures_gt.py)
  indom  the 98-image in-domain subset of generated maps used in the paper
The label of an image is the county with the largest ground-truth area in it.
"strict" accuracy requires that county; "lenient" accepts any county the image
shows, which is the most generous reading for a one-label method on a
multi-county map.

Run:  conda activate plus && python hu_baseline_train.py --arch resnet50
"""
import os, sys, csv, json, glob, argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision

V3_DIR = os.path.dirname(os.path.abspath(__file__))
HB = os.path.join(V3_DIR, "hu_baseline")
SCALES = [0, .05, .10, .15, .20, -.05, -.10, -.15, -.20]
RATIOS = [1.0, 0.5, 0.75, 1.25, 1.5]
ROTS = [0, 10, 20, 30, -10, -20, -30]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
WORK = 256


def to_tensor(binary_u8, size):
    """binary uint8 image (0/255) -> normalised 3xSxS tensor."""
    im = cv2.resize(binary_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (np.repeat(im[None], 3, 0) - MEAN[:, None, None]) / STD[:, None, None]
    return torch.from_numpy(x)


class HuGenerated(Dataset):
    def __init__(self, size, rotations=True):
        self.size = size
        self.base = []
        for f in sorted(glob.glob(os.path.join(HB, "base", "*.png"))):
            im = cv2.resize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), (WORK, WORK), interpolation=cv2.INTER_AREA)
            self.base.append((im, int(os.path.basename(f)[:2])))
        rots = ROTS if rotations else [0]
        self.combos = [(b, s, r, a, q, p) for b in range(len(self.base)) for s in SCALES
                       for r in RATIOS for a in rots for q in range(3) for p in range(2)]

    def __len__(self):
        return len(self.combos)

    def __getitem__(self, i):
        b, s, r, a, q, p = self.combos[i]
        im, label = self.base[b]
        rng = np.random.default_rng(i)
        c = WORK / 2.0
        # scaling about the centre (outward crops, inward pads), then squeeze the
        # width-to-height ratio, then rotate about the centre; background white
        M = np.array([[(1 + s) * r, 0, c - (1 + s) * r * c], [0, (1 + s), c - (1 + s) * c]], np.float32)
        out = cv2.warpAffine(im, M, (WORK, WORK), flags=cv2.INTER_LINEAR, borderValue=255)
        if a:
            R = cv2.getRotationMatrix2D((c, c), a, 1.0)
            out = cv2.warpAffine(out, R, (WORK, WORK), flags=cv2.INTER_LINEAR, borderValue=255)
        f = out.astype(np.float32) / 255.0
        if q == 1:
            sigma = float(rng.uniform(0.05, 3.0))
            k = int(4 * sigma) * 2 + 1
            f = cv2.GaussianBlur(f, (k, k), sigma)
        elif q == 2:
            f = f + rng.normal(0, 0.1, f.shape).astype(np.float32)
        binary = np.where(f > 0.5, 255, 0).astype(np.uint8)
        if p == 1:
            binary = 255 - binary
        return to_tensor(binary, self.size), label


def triangle_binary(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)
    return b


def load_real(classes):
    from PIL import Image
    root = os.path.join(V3_DIR, "real_figures")
    items = []
    for e in json.load(open(os.path.join(root, "manifest.json"), encoding="utf-8"))["images"]:
        if not e["counties"]:
            continue
        top = max(e["counties"], key=e["counties"].get)
        rgb = np.array(Image.open(os.path.join(root, "images", e["image"])).convert("RGB"))
        items.append({"image": e["image"], "source": e["source"], "rgb": rgb,
                      "top": top, "present": set(e["counties"]), "n": len(e["counties"])})
    return items


def load_indomain(classes):
    from PIL import Image
    sys.path.insert(0, "/home/railohail/VLM_Extraction_Example")
    sys.path.insert(0, "/home/railohail/sub2sup_plus/src")
    sys.path.insert(0, "/home/railohail/sub2sup_plus/scripts")
    from Extraction_v3.extract_counties_with_gemini_filter import (
        build_class_names, build_township_to_county_map, load_ground_truth_county_masks,
        NON_COUNTY_CLASS_NAMES, DATASET_DIR, TOWNSHIP_DBF, COCO_ANN_FILENAME)
    class_names, n_c = build_class_names(DATASET_DIR)
    county_set = set(class_names[:n_c]) - set(NON_COUNTY_CLASS_NAMES)
    t2c = build_township_to_county_map(TOWNSHIP_DBF)
    coco = os.path.join(DATASET_DIR, "valid", COCO_ANN_FILENAME)
    names = [r["image"] for r in csv.DictReader(open(os.path.join(V3_DIR, "pipeline_fable_matched98_per_image.csv")))]
    items = []
    for fn in names:
        rgb = np.array(Image.open(os.path.join(DATASET_DIR, "valid", fn)).convert("RGB"))
        H, W = rgb.shape[:2]
        gt, _ = load_ground_truth_county_masks(coco, fn, county_set, t2c, H, W)
        gt = {n: m for n, m in gt.items() if n not in NON_COUNTY_CLASS_NAMES and m.any()}
        if not gt:
            continue
        items.append({"image": fn, "source": fn, "rgb": rgb, "top": max(gt, key=lambda n: gt[n].sum()),
                      "present": set(gt), "n": len(gt)})
    return items


@torch.no_grad()
def evaluate(model, items, classes, size, device):
    model.eval()
    rows = []
    for it in items:
        x = to_tensor(triangle_binary(it["rgb"]), size)[None].to(device)
        pred = classes[int(model(x).argmax(1))]
        rows.append({"image": it["image"], "source": it["source"], "n_county": it["n"], "label": it["top"],
                     "pred": pred, "strict": int(pred == it["top"]), "lenient": int(pred in it["present"])})
    return rows


def report(tag, rows):
    acc = lambda rs, k: float(np.mean([r[k] for r in rs])) if rs else float("nan")
    out = {"n": len(rows), "strict": acc(rows, "strict"), "lenient": acc(rows, "lenient"), "by_n": {}}
    print(f"  {tag}: n={len(rows)}  strict {out['strict']:.3f}  lenient {out['lenient']:.3f}")
    for lab, t in (("1", lambda k: k == 1), ("2-3", lambda k: 2 <= k <= 3), ("4+", lambda k: k >= 4)):
        rs = [r for r in rows if t(r["n_county"])]
        out["by_n"][lab] = {"n": len(rs), "strict": acc(rs, "strict"), "lenient": acc(rs, "lenient")}
        print(f"      {lab:4s} counties  n={len(rs):2d}  strict {acc(rs,'strict'):.3f}  lenient {acc(rs,'lenient'):.3f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "inception_v3"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no_rotation", action="store_true",
                    help="their best ablation setting (Table 3: rotation removed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true",
                    help="load the saved model and re-score the real figures only (after a ground-truth change)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    classes = json.load(open(os.path.join(HB, "classes.json")))
    size = 299 if args.arch == "inception_v3" else 224
    tag = args.arch + ("_norot" if args.no_rotation else "")

    if args.eval_only:
        if args.arch == "resnet50":
            model = torchvision.models.resnet50()
        else:
            # weights="IMAGENET1K_V1" at training time turns on transform_input; match it
            model = torchvision.models.inception_v3(aux_logits=True, init_weights=False, transform_input=True)
            model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, len(classes))
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.load_state_dict(torch.load(os.path.join(HB, f"model_{tag}.pth"), map_location=device))
        model = model.to(device)
        rr = evaluate(model, load_real(classes), classes, size, device)
        summary = json.load(open(os.path.join(HB, f"summary_{tag}.json")))
        summary["real"] = report("real figures", rr)
        json.dump(summary, open(os.path.join(HB, f"summary_{tag}.json"), "w"), indent=2)
        with open(os.path.join(HB, f"pred_{tag}_real.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
        return

    ds = HuGenerated(size, rotations=not args.no_rotation)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=24, drop_last=True,
                    persistent_workers=True)
    if args.arch == "resnet50":
        model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    else:
        model = torchvision.models.inception_v3(weights="IMAGENET1K_V1", aux_logits=True)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, len(classes))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))
    crit = nn.CrossEntropyLoss()
    print(f"[{tag}] {len(ds)} generated training images, {len(classes)} classes, {args.epochs} epochs", flush=True)

    real, indom = load_real(classes), load_indomain(classes)
    for ep in range(args.epochs):
        model.train()
        tot = correct = seen = 0
        for it, (x, y) in enumerate(dl):
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                loss = crit(out[0], y) + 0.4 * crit(out[1], y) if isinstance(out, tuple) or hasattr(out, "logits") else crit(out, y)
                logits = out[0] if isinstance(out, tuple) or hasattr(out, "logits") else out
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(y); seen += len(y); correct += int((logits.argmax(1) == y).sum())
            if it % 200 == 0:
                print(f"  ep {ep} it {it}/{len(dl)} loss {tot/seen:.4f} train acc {correct/seen:.4f}", flush=True)
        print(f"[{tag}] epoch {ep}: loss {tot/seen:.4f}  train acc {correct/seen:.4f}", flush=True)

    print(f"\n[{tag}] TEST (Triangle-thresholded input, as in Hu et al.)")
    rr, ri = evaluate(model, real, classes, size, device), evaluate(model, indom, classes, size, device)
    summary = {"arch": tag, "train_images": len(ds), "epochs": args.epochs, "final_train_acc": correct / seen,
               "real": report("real figures", rr), "indomain": report("in-domain 98", ri)}
    json.dump(summary, open(os.path.join(HB, f"summary_{tag}.json"), "w"), indent=2)
    for name, rows in (("real", rr), ("indomain", ri)):
        with open(os.path.join(HB, f"pred_{tag}_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    torch.save(model.state_dict(), os.path.join(HB, f"model_{tag}.pth"))


if __name__ == "__main__":
    main()
