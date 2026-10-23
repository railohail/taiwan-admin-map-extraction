# Experiments Plan — what to run for the IJGIS paper

This is the submission gate. SCOPE (Path A, decided 2026-06-07): the evaluated
claim is the in-distribution map domain + cross-era generalization. Real
academic-figure ranking is the motivating application / future work (figure-like
training data is being generated separately to close that gap).

The goal is to support these claims with evidence:
- **C-era (HEADLINE)**: the pipeline generalises to held-out map editions — evaluated on unseen base maps spanning ~3 decades, it recovers regions despite style change.
- **C-method**: detector + VLM refinement beats VLM-only and detector-only.
- **C-containment**: the VLM containment constraint reduces hierarchy violations (township area outside its county) vs. running the refinement without it.
- **C-augment**: GIS-based augmentation (windowing, boundary-preserving aug) helps (à la Hu et al. 2022).
- **C-retrieval (secondary/demo)**: area-proportional ranking beats keyword ranking — demonstrate at small scale; the headline doesn't depend on it.

Tags: 🟢 = uses existing checkpoint/logs (cheap) · 🔴 = requires retraining (expensive) · 🟡 = needs new data/labeling.

> **Avoid the rejection trap:** do NOT evaluate only on augmented crops of the
> training maps (same distribution). The held-out set must be *unseen editions*
> (different years/styles) — that is what makes the cross-era claim real
> generalization rather than memorization.

---

## 1. Test sets

### Test set A — held-out EDITIONS 🟢 **— PRIMARY, headline**
- Source: the existing valid split. VERIFIED (2026-06-07): the 80/20 split (seed 42) is assigned PER BASE MAP, and train (226 base maps) and valid (56 base maps) have ZERO base-map overlap. So valid = genuinely unseen editions/base maps.
- Spans eras (valid includes 1982 and 2017 editions), so it demonstrates robustness across ~3 decades of style — but the split is RANDOM across editions, NOT directional by era.
- **Claim it supports:** "generalises to held-out editions spanning ~3 decades." Do NOT claim "train old → test new" (that's Option B below).
- Has ground-truth masks already; this is genuine out-of-sample generalization (not same-distribution testing) — it carries the paper.

> **Optional Option B (stronger, needs retrain):** to claim *directional* cross-era generalization (train on older editions, test on newer), you must (1) add year/edition metadata to images in GIS_GEN, (2) add era-split logic + `--train_eras/--val_eras` flags in sub2sup_plus `build_joint_seg_dataset`, and (3) retrain. No era metadata or split mechanism exists today.

### Test set B — real academic-figure maps 🟡 **— SECONDARY, honest limitation**
- Collect a small set of real Taiwan map figures (N ≈ 20–50 is enough for an honest secondary result).
- Hand-label GT masks for the queried regions only.
- Purpose: honestly characterise the domain gap — report (likely modest) numbers, show the VLM stage helps most here, and frame as a limitation + the motivation for the figure-like-data work in progress.
- Precedent: Hu et al. (2022) reported real-map accuracy of only 0.44 and still published — modest numbers here are fine *if framed honestly*. Do NOT hide this; reporting it is what makes the paper credible.

---

## 2. Metrics

- **Two eval systems** (use both): (1) the *detector* eval in sub2sup_plus (`engine.py evaluate()`) reports COCO **segmentation mAP / AP@50 / per-class P,R,F1** — runnable now via the documented `--eval --resume` command; (2) the *full-pipeline* eval in VLM_Extraction_Example reports **per-region IoU vs GT** (reuse `iou()` / `render_masks_for_comparison()`). The detector mAP gives the headline held-out-edition number; pipeline IoU shows the refinement gains.
- **Extraction quality**: per-region IoU (county-level and township-level separately), plus mean IoU.
- **Area error** (for ranking): |predicted area − GT area| / GT area, per region. This is the quantity that drives ranking, so report it directly.
- **Ranking quality** (retrieval experiment): Spearman ρ and/or Kendall τ between predicted ranking and a human-judged "ground-truth" ordering; optionally nDCG@k.
- Report mean ± std across the test set.

---

## 3. Main comparison table (Table: extraction quality)

Run all rows on Test set A **and** Test set B. Columns = county IoU, township IoU, mean IoU, area error.

| Method | Notes |
|---|---|
| VLM-only (Gemini) 🟢 | Prompt Gemini to outline/identify regions directly (no detector). Expect weak masks — this is the point. |
| VLM-only (GPT) 🟢 | Same, with GPT. |
| Detector-only (RF-DETR) 🟢 | Raw detector masks, no VLM refinement. |
| Traditional contour+shapefile 🟡 | Optional; include if feasible, else cite as brittle and skip. |
| **Ours (detector + VLM refine)** 🟢 | Full pipeline. |

The story this table tells: VLM-only is poor (can't segment), detector-only is decent but structurally inconsistent, **ours is best**.

---

## 4. Ablations (IJGIS makes these central)

### 4a. Pipeline-stage ablation 🟢 — *do this first, it's nearly free*
You already log per-stage state in `meta.json`. Measure mean IoU after each cumulative stage:

| Configuration | county IoU | township IoU |
|---|---|---|
| detector-only | | |
| + filter | | |
| + overlap resolution | | |
| + gap-fill (county+township) | | |
| + boundary refinement (= full) | | |

Shows each component contributes. This is your cleanest ablation and uses existing outputs.

### 4b. Containment ablation 🟢 — *VLM-stage toggle, NO retraining*
The detector is the plain joint model; containment is enforced in the VLM stage. So ablate it there: run the extraction pipeline twice — with the "redraw must contain township sub-pieces" constraint (+ hierarchy-guided gap-fill) ON vs OFF — on the same detector outputs. Compare:
- mean IoU vs GT, AND
- a **containment-violation metric**: fraction of township mask pixels falling outside the parent county mask (lower = better).

> Report as "the VLM containment constraint reduces hierarchy violations from X% to Y%." This needs no retraining — just a flag/prompt toggle in `VLM_Extraction_Example`.
> (Note: detector-level structural losses exist in the code but were NOT used and gave negligible gain in preliminary trials — mention as motivation/future work, not as a result.)

### 4c. Augmentation ablation 🔴 — *requires retraining; mirrors Hu et al. 2022 Table 3/5*
Remove one augmentation at a time (no-windowing, no-noise, no-hue, no-grayscale, no-rotation) and report test accuracy/IoU. Hu et al. found augmentation effectiveness depends on test-set characteristics — frame your findings the same way. If retraining budget is limited, prioritize **no-windowing** (your core sampling contribution) and **no-augmentation-at-all** as the two most informative rows.

---

## 5. Retrieval experiment (the GIScience payoff — C-retrieval) 🟡

This is the experiment that makes it an IJGIS paper rather than a CV paper. Currently the least-developed; design:

1. Assemble a figure collection (can reuse Test set B + distractor figures that do NOT show the queried region).
2. Pick a set of query regions (e.g. several counties incl. Taipei).
3. For each query, rank all figures by predicted proportional area of that region.
4. Baseline: rank by keyword presence (does the figure's paper mention the region) — i.e. the status quo.
5. Ground truth: have humans order (or score relevance of) figures for each query.
6. Report Spearman/Kendall/nDCG: **ours vs keyword baseline.**

Even a small-scale version (a few queries, ~30 figures) is enough to demonstrate the concept.

---

## 6. Qualitative results 🟢
- Use your existing 3-panel pre/post/GT comparison images.
- Show 2–3 hard real figures (cropped, annotated, township-scale) where VLM-only and detector-only fail but the full pipeline succeeds. These sell the paper.

---

## Suggested order (by value-per-effort, Path A)
1. 🟢 **Held-out-edition result on Test set A** (Section 1) — the headline. Run the documented eval command on `checkpoint_best_total.pth`; report county/township segmentation mAP (detector eval) and, via the VLM_Extraction pipeline, per-region IoU + area error.
2. 🟢 **4a pipeline-stage ablation** on Test set A — almost free, uses existing logs.
3. 🟢 **Main comparison table** on Test set A (VLM-only vs detector-only vs ours).
4. 🟡 **Test set B** (small real-figure set) — honest secondary result + qualitative failures, characterising the domain gap.
5. 🟢 **4b containment ablation** — VLM-stage toggle (no retrain), report containment-violation drop.
6. 🟡 **Retrieval experiment** (small scale) — secondary demo.
7. 🔴 **4c augmentation ablation** — if budget allows (detector retrain).

## Resolved / open
- ✅ Split: random per-base-map, train/val base maps disjoint (verified). Test set A = held-out editions.
- ✅ Detector held-out result obtained: segm mAP 0.475 / AP@50 0.731 (plain joint model = the actual detector).
- ✅ Containment is VLM-stage (4b needs no retrain). Only 4c (augmentation ablation) needs a detector retrain.
- Open: build the small real-figure Test set B; build the retrieval set; decide whether to run 4c.
