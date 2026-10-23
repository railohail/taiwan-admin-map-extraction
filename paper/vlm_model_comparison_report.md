# Vision-Language Model Comparison for Administrative Region Extraction

**Taiwan administrative map dataset — county (縣市) and township (鄉鎮市區) levels**
**Date:** 2026-08-04 · **Status:** VLM-only benchmark complete (4 models); refinement-backend study 2/3 complete

---

## 1. Purpose

Two questions motivated this study.

1. **Is a general vision-language model sufficient on its own?** If a VLM can delineate
   administrative regions directly from a map image, a trained detector is unnecessary.
2. **Does the answer depend on which VLM is used?** Earlier work in this project evaluated a single
   model and concluded VLMs were categorically unable to trace administrative boundaries. That
   conclusion rested on one system and required testing.

We therefore benchmarked the **current flagship of each of the three most widely deployed frontier
providers** — Gemini 3.1 Pro, GPT-5.6 Sol, and Claude Fable 5 — plus **Claude Opus 4.8** as a
previous-generation control, at both administrative levels, against the fine-tuned RF-DETR detector
and the full detector + VLM pipeline.

**Model selection.** The selection is deliberately favourable to the VLM-only baseline. The claim
under test is that general-purpose VLMs are insufficient for pixel-level extraction, so the relevant
comparison is against the strongest generally available models rather than an exhaustive survey — a
baseline built from weaker models would make the claim easier to support, not harder. An early
version of this study used Claude Opus 4.8, which Anthropic classifies as a legacy model; retaining
it as a control makes the generational effect visible rather than confounding it with the
cross-vendor comparison.

---

## 2. Experimental protocol

**Controlled comparison.** Each model receives an identical prompt, identical image, identical
polygon rasterisation, and identical scoring code. Only the model differs. The prompt supplies the
candidate region names and asks for one polygon per visible region.

**Matched image sets.** Every row within a table is computed on exactly the same images. Images on
which a model's API call failed are excluded from *all* rows at that level rather than scored as
zero, so no model is credited or penalised for another's infrastructure failures.

| Level | Images | Base maps | GT region comparisons |
|---|---|---|---|
| County | 98 | 30 | 460 |
| Township | 83 | 25 | 3,134 |

The township set is smaller because the Gemini township run completed 85/100 images (15 API errors).

**Metrics.** Mean IoU against COCO ground truth (a missed region scores 0); recall and precision at
IoU ≥ 0.5; top-1 class accuracy (is the single largest predicted region correct); and false
positives per image (predicted classes absent from ground truth).

### 2.1 A measurement hazard worth recording

The models **do not agree on the coordinate convention**, even though the prompt specifies one.
Measured over the saved responses:

| Model | max-coord ÷ 1000 | max-coord ÷ image-dim | Convention used |
|---|---|---|---|
| Gemini 3.1 Pro | 0.96 | 1.43 | normalised grid (as instructed) |
| GPT-5.6 Sol | 0.97 | 1.44 | normalised grid (as instructed) |
| Claude Opus 4.8 | 0.74 | **1.00** | **raw image pixels** |
| Claude Fable 5 | — | — | **mixed within a single response** |

Both Claude models return pixel coordinates, consistent with documented behaviour for that model
generation. Decoding those on the requested 1000×1000 grid compresses every polygon toward the
top-left corner and reports **county IoU 0.076 instead of 0.205 on identical responses**. The
failure is silent: the JSON parses cleanly and the polygons look like plausible region shapes.

Claude Fable 5 is harder still — it emits one axis on the 1000-grid and the other in pixels within
the *same* response (e.g. `(1000, 545)` on an 799×550 image), so no single convention describes it.

We resolve the convention per response using only the returned coordinates and the image
dimensions — never ground truth — and apply the identical procedure to every model. The rule
classifies Gemini 80/81 and GPT 96/98 as normalised (their results are unchanged), Claude Opus 4.8
85/100 as pixel, and Claude Fable 5 78/100 as pixel. On a 30-image validation sample it
independently flagged exactly those Claude responses whose alternative decoding scored better — the
check it was not given.

For Fable 5 this rule is **conservative**: decoding it uniformly as pixel coordinates instead would
raise its county IoU from 0.329 to 0.366. We report the lower figure because the per-response rule
is applied identically to all models, and no conclusion depends on the choice — Fable 5 leads the
VLM-only comparison under either rule.

**Implication for future benchmarks:** verify coordinate conventions before scoring any new model.

---

## 3. Results — county level

98 images, IoU threshold 0.5.

| Method | Mean IoU | Recall@0.5 | Precision@0.5 | Top-1 | FP/img |
|---|---|---|---|---|---|
| VLM-only (Gemini 3.1 Pro) | 0.151 | 0.154 | 0.535 | 0.571 | 0.02 |
| VLM-only (Claude Opus 4.8) † | 0.205 | 0.186 | 0.472 | 0.684 | 0.13 |
| VLM-only (GPT-5.6 Sol) | 0.315 | 0.343 | 0.505 | 0.653 | 0.73 |
| VLM-only (Claude Fable 5) | 0.329 | 0.349 | 0.571 | 0.847 | 0.37 |
| **Detector-only** | **0.736** | **0.794** | **0.953** | **0.980** | **0.06** |
| **Detector + VLM (ours)** | **0.763** | **0.826** | **0.960** | — | 0.07 |

† previous-generation model, retained as a generational control.

**Performance varies by a factor of 2.2 across models** (0.151 → 0.329) — and, critically, **the two
Claude generations differ by more than most cross-vendor pairs** (0.205 → 0.329, +60%). A
single-model benchmark measures the model, not the model class; a benchmark using a superseded model
understates its vendor.

**Every VLM nonetheless falls far short of the detector.** The strongest reaches 45% of the
detector's boundary accuracy. The gap is not a matter of prompt engineering: all four receive the
same prompt and the same information.

**The models fail differently, which is more informative than the ranking.** Claude Fable 5
identifies the dominant county correctly in 85% of images — far above GPT (0.65) and approaching the
detector (0.98) — while delineating boundaries less than half as accurately. It recognises *which*
region is present without resolving *where* its boundary runs. GPT is the most over-confident,
asserting 0.73 spurious counties per image against Gemini's 0.02.

---

## 4. Results — township level

83 images, IoU threshold 0.5. The candidate set grows from 22 counties to several hundred townships.

| Method | Mean IoU | Recall@0.5 | Precision@0.5 | Top-1 | FP/img |
|---|---|---|---|---|---|
| VLM-only (Gemini 3.1 Pro) | 0.018 | 0.010 | 0.065 | 0.229 | 0.08 |
| VLM-only (Claude Opus 4.8) † | 0.036 | 0.021 | 0.093 | 0.277 | 1.92 |
| VLM-only (GPT-5.6 Sol) | 0.070 | 0.042 | 0.164 | 0.325 | 3.47 |
| VLM-only (Claude Fable 5) | 0.137 | 0.093 | 0.162 | 0.566 | 1.40 |
| **Detector-only** | **0.717** | **0.832** | 0.936 | **0.952** | 0.23 |
| **Detector + VLM (ours)** | 0.686 | 0.792 | **0.936** | — | **0.12** |

**The model ordering is preserved at both levels**, but absolute performance collapses. The best VLM
reaches 0.137 against the detector's 0.717 — roughly a **five-fold gap**, against 2.2-fold at county
level.

**Hallucination scales with the label space.** GPT emits 3.47 and Claude Opus 4.8 1.92 spurious
townships per image, against 0.73 and 0.13 at county level. Precision falls to 0.065–0.181. The
models are not merely imprecise at this level; they assert regions that are not present.

This is the strongest single result in the study: whatever general VLMs contribute, fine-grained
hierarchical region extraction is not it.

---

## 5. Detector and pipeline context

For reference, the detector evaluated on the full 476-image held-out set attains mean IoU 0.720
(county) and 0.661 (township), with top-1 accuracy 0.926/0.830. Style-variant augmentation
(colour maps plus grayscale, line-drawing, and silhouette variants) improved real colour-map
accuracy by +0.067 box AP and +0.051 mask AP; that variant-trained detector is used throughout.

The VLM refinement stage contributes **structural rather than geometric** improvement, and its
balance differs by level:

- **County:** improves every metric — IoU 0.736 → 0.763, recall 0.794 → 0.826, precision 0.953 →
  0.960 — with false positives essentially unchanged.
- **Township:** removes 48% of spurious regions (0.23 → 0.12 per image) at equal precision, but
  costs coverage — IoU falls 0.717 → 0.686 and recall 0.832 → 0.792, because the conservative
  filtering stage prunes correctly detected townships that later stages do not fully recover.

Hierarchical consistency, measured without ground truth, is high: **98.3%** of predicted township
area falls inside the predicted parent county.

---

## 6. Conclusions

1. **A learned, domain-specific detector is indispensable.** Prompting a general VLM is not a
   substitute at either level, and is not remotely close at township level. For a VLM to overturn
   this, it would need to roughly double the best county result observed and improve five-fold at
   township — whereas the entire spread across four frontier models is 0.15–0.33.
2. **Claims about "VLM ability" require multiple models *and* current ones.** A 2.2-fold spread at
   county level, with two generations of one vendor differing by 60%, means a single-model benchmark
   measures the model rather than the model class — and a superseded model understates its vendor.
3. **The division of labour is empirically supported.** The detector supplies boundary geometry; the
   VLM supplies cross-region structural consistency. Neither component alone produces the output.
4. **Coordinate-convention verification is mandatory** before scoring any new model.

---

## 7. Future work — evaluation of the new model results

The benchmark above measures each VLM at **tracing polygon geometry**. The refinement stage in our
pipeline performs a **different task**: it never emits masks, but reads rendered overlays of the
detector's output and returns structured decisions — which detections to drop, which overlapping
claim wins, which gap belongs to which region. Skill at one does not imply skill at the other.

Our pipeline currently uses Gemini at all four refinement call sites — the model that ranks *last*
on the standalone benchmark. That choice is presently unjustified, and is the obvious reviewer
objection. It cannot be settled by the results above, because they measure the wrong task.

**Results so far.** The refinement backend was made swappable, with the Gemini path preserved
byte-identically so the existing run remains valid. The full 98-image pipeline has been re-run
end-to-end under Claude Opus 4.8 and GPT-5.6 Sol, holding the detector, prompts, images, and scorer
fixed:

| Refinement backend | County IoU | Township IoU | cty FP | twn FP | Containment viol. |
|---|---|---|---|---|---|
| Gemini 3.1 Pro *(current)* | 0.763 | 0.686 | 0.07 | **0.13** | 0.0170 |
| Claude Opus 4.8 | 0.785 | 0.697 | 0.05 | 0.22 | 0.0230 |
| GPT-5.6 Sol | **0.796** | **0.700** | **0.03** | 0.29 | **0.0162** |

**Gemini — the current backend — ranks last on both IoU metrics.** GPT gains +0.033 county and
+0.014 township, with the highest precision and lowest county false-positive rate. The one point in
Gemini's favour is township false positives (0.13 vs 0.29): it is the most conservative gap-filler.
A Claude Fable 5 backend run is in progress.

Note this ordering does **not** match the VLM-only ranking, consistent with the two tasks being
different: standalone tracing measures geometry, refinement measures structured reasoning over a
detector's output.

**Remaining work:**

1. Complete the Fable 5 backend run and finalise the ablation table.
2. Switch the pipeline backend on the evidence, regenerating all pipeline-dependent numbers.
3. Report cost and latency per backend, relevant given the refinement stage's inference overhead.

Remaining work beyond this study: qualitative comparison panels, a label-free containment evaluation
on real academic-figure maps, and the area-proportional retrieval experiment.

---

## Appendix — configuration

| Item | Value |
|---|---|
| Models | `gemini-3.1-pro-preview`; `gpt-5.6-sol` (Azure OpenAI); `claude-fable-5` and `claude-opus-4-8` (Anthropic Foundry) |
| Detector | RF-DETR Seg-2XLarge, joint 22-county + 368-township, variant-augmented checkpoint |
| Dataset | 85,800 train / 476 validation images; validation base maps disjoint from training |
| Scoring | Identical `score_level` for every method; IoU threshold 0.5 |
| Sampling | Temperature 0 where the API accepts it; Claude and GPT reject sampling parameters |

**Caveats.** The comparison subsets are contiguous prefixes of the validation set in dataset order,
not random samples, and are easier than the full set — the detector's false-positive rate is
0.06/0.23 on these images versus 0.31/0.77 across all 476. Absolute values therefore differ from
full-set figures; within-table comparisons are unaffected since all rows share the same images.
Township scoring is keyed by bare township name, so identically named townships in different
counties merge in both prediction and ground truth — a known limitation of name-keyed classes.
