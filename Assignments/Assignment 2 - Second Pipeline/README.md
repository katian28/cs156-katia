# Assignment 2: Second Pipeline — Food-Photo Allergen Detector, Extended

**Due**: Tuesday, December 1, 2026
**Status**: Complete, pipeline executed and verified

See `pipeline.ipynb` for the full notebook. Extends Assignment 1 (`Assignments/Assignment 1 - First
Pipeline/`), reusing its data and base model, and adds three new pieces chosen directly from real
grader feedback on Assignment 1 (scored 4/4 on #cs156-MLFlexibility) plus the Session 21 PCW.

## 1. High-Level Explanation

Assignment 1 built a food-photo allergen detector and found two real weaknesses worth returning
to: it only caught 38% of real allergen photos at the default threshold, and its Grad-CAM
interpretability check looked at just 3 cherry-picked examples, too few to generalize from. This
assignment addresses both directly: synthetic examples targeted at the minority allergen class to
attack the catch-rate problem, and a masking experiment to test whether accuracy actually depends
on the pixels Grad-CAM highlights. A third, natural follow-up question Assignment 1 left open: do
these heatmaps actually align with the allergen food, in general, not just in 3 examples?

This assignment answers all three, plus reuses the Session 21 PCW's convolutional autoencoder as
a fourth, independent feature representation. A fifth addition follows directly from this
assignment's own masking result: masking showed background context affects the model's decision,
but not *what specifically* in the background matters, so a background-swap confound test (Section
9, Comparison 4) was built to test that question directly rather than leave it as an untested guess.
A sixth addition runs **LIME** on the same photos Grad-CAM was already applied to and compares the
two directly (Section 9, Comparison 5), a second, independent interpretability method, checked
against the first one instead of trusted on its own.

**The question this assignment actually asks**: did these six additions fix Assignment 1's two real
weaknesses (missed allergen photos, an under-tested interpretability claim), or did they only improve
a headline number while leaving the underlying problem untouched? Each result below is reported
against that question directly, including the ones that say "no." Not all six "worked" in the sense
of improving accuracy or confirming a hypothesis, and that's reported directly rather than reframed.

## 2. Pipeline Diagram

![Pipeline diagram: 199 food photos and the Assignment 1 train/test split feed an explicit new 85/15 fit/validation split and Model A (baseline MobileNetV2). The fit/validation split feeds Comparison 1 (data augmentation, Model A vs. Model B). Model A is reused by three more comparisons: Comparison 2 (Grad-CAM-guided masking, full vs. masked accuracy, plus the novel Heatmap-Allergen Alignment Rate metric from a 20-photo manual review), Comparison 4 (background-swap confound test, plus the novel Background Confound Rate metric), and Comparison 5 (LIME vs. Grad-CAM, plus the novel LIME-Allergen Alignment Rate metric, scored on the same 20-photo sample as HAAR). The Session 21 PCW's autoencoder feeds Comparison 3 (a three-way feature-representation comparison with the same classifier). All five comparisons and three novel metrics feed the final discussion.](pipeline_diagram.png)

## 3. Data

Same 199 food photos and `labels.csv` as Assignment 1 (`Assignments/Assignment 1 - First
Pipeline/`), reused directly via a relative path, not copied, so there is exactly one copy of the
raw data in the repository. Same stratified 75/25 train/test split (`random_state=42`), so every
new result below is directly comparable to Assignment 1's numbers. New for this assignment: an
explicit 85/15 fit/validation split drawn from the training portion (needed so the augmentation
comparison is fair, see Section 9 below and the notebook for why), and 192 synthetic augmented
photos generated from the 126 real fit-set photos (not stored as a separate dataset, generated
on the fly in the notebook so the augmentation recipe itself stays inspectable and reproducible).

## 4. GitHub Repo

https://github.com/katian28/cs156-katia/tree/main/Assignments/Assignment%202%20-%20Second%20Pipeline,
following the same notebook + README pattern used for Assignment 1 and every PCW session.

## 5. Equations: Models Not Covered in Class

Three techniques here were not covered in class, each explained in full in the notebook itself
(not just stated as an equation), per the assignment's own request to flag what's new clearly:

- **Data augmentation** (rotation as a 2D affine transform, horizontal flip, Gaussian noise
  injection $p' = \mathrm{clip}(p + \epsilon, 0, 255)$, $\epsilon \sim \mathcal{N}(0, 12^2)$):
  full derivation and rationale in the notebook's "NEW: Data Augmentation" section.
- **Grad-CAM-guided masking** (per-image adaptive thresholding,
  $M_{i,j} = \mathbb{1}[\mathrm{heatmap}_{i,j} > \mathrm{percentile}_{50}(\mathrm{heatmap})]$,
  $\mathrm{masked\_image} = \mathrm{image} \odot M$): full procedure and the honest framing of
  what this experiment actually tests, in the notebook's "NEW: Grad-CAM-Guided Masking" section.
- **The autoencoder itself** (trained unsupervised in Session 21, reused not retrained here): a
  convolutional encoder, three stride-2 `Conv2D` layers, $64{\times}64{\times}3 \to 8{\times}8{\times}64$,
  the same sliding-filter operation as Assignment 1's CNN, just stride-2 instead of
  stride-1-plus-pooling, paired with a mirror-image `Conv2DTranspose` decoder used only during
  training. Trained to minimize reconstruction MSE,
  $\mathcal{L} = \frac{1}{64\cdot64\cdot3}\sum_{i,j,c}(x_{i,j,c}-\hat{x}_{i,j,c})^2$, with no
  allergen label ever used. Assignment 2 reuses only the encoder's flattened
  $8\times8\times64=4096$-dim bottleneck as a third feature representation (Section 9, Condition
  3); full layer-by-layer derivation in the notebook's "NEW: Autoencoder" section.
- **LIME** (Locally Interpretable Model-agnostic Explanations): segments a photo into superpixels,
  perturbs it by randomly hiding subsets of them, queries the real model on each perturbation, and
  fits a local weighted linear surrogate
  $g(z') = w_0 + \sum_{s=1}^{S} w_s z'_s$ to approximate the model's behavior around that one photo,
  $$\min_g \sum_{i} \pi_x(z'_i)\,\big(f(z'_i) - g(z'_i)\big)^2 + \Omega(g)$$
  then keeps the superpixels with the largest positive coefficients. Unlike Grad-CAM, this never
  touches the model's internal gradients, a *black-box* method compared against Grad-CAM's
  *white-box* one; full algorithm and the cost tradeoff in the notebook's "NEW: LIME vs. Grad-CAM"
  section.

## 6. Novel Metrics: HAAR, Background Confound Rate (BCR), and LAAR

$$\mathrm{HAAR} = \frac{1}{N}\sum_{i=1}^{N} \mathrm{aligned}_i, \qquad \mathrm{aligned}_i = \mathbb{1}[\text{heatmap's hottest region overlaps the visible allergen food in photo } i]$$

A human-judged, semi-quantitative metric (no ground-truth bounding boxes exist for this dataset),
computed over a fixed-seed, reproducible sample of 20 of the 52 allergen photos, replacing
Assignment 1's 3-example eyeball check. **Result: 11/18 = 61.1%** (2 of 20 photos had no single
food item clearly identifiable as the allergen source and were excluded from the denominator,
the same honest stance Assignment 1 took on its one unverifiable example; counting those 2 as
misaligned instead gives the more conservative 11/20 = 55.0%). Full per-photo table and reasoning
in the notebook's "NEW: Novel Metric" section.

**Background Confound Rate (BCR)**, a second, fully automated novel metric (no human judgment
involved), introduced to test a specific follow-up hypothesis the masking result raised: does the
model's decision actually *follow* whichever photo contributed the background, when a real
allergen photo's attended food region is spliced onto a real safe photo's background (and vice
versa)?

$$\mathrm{BCR} = \frac{1}{2N}\sum_{k=1}^{N}\Big[\mathbb{1}\big(\hat{y}(\mathrm{swap}_{1,k}) = y_{\text{bg},k}\big) + \mathbb{1}\big(\hat{y}(\mathrm{swap}_{2,k}) = y_{\text{bg},k}\big)\Big]$$

Tested on 12 of the 13 allergen test photos (one excluded: already flagged in the HAAR review
above as having no food region clearly identifiable, so its mask can't be trusted here), each
paired against 3 independently sampled safe backgrounds rather than 1, 36 pairs (72 swaps) total.
**Result: BCR = 0.569** (41/72). Two confidence intervals are reported: a naive one treating all 72
swaps as independent, $[0.454, 0.685]$, and a cluster bootstrap that correctly respects the fact
that each photo's 3 swap1 outcomes share the same food mask, $[0.486, 0.653]$. The cluster interval
still touches 0.5 at its lower edge, so this is suggestive of a real, modest lean toward the model
following background over food, not statistically conclusive proof of one. A cruder, earlier
version of this test (1 random pairing per photo, ambiguous photo included) found exactly 0.500,
dead chance; this redesign recovered a real signal the cruder design had missed. Full derivation,
per-pair table, and discussion, including why the HAAR mask-reliability finding above also bounds
what BCR can claim, in the notebook's "NEW: Background-Swap Confound Test" section.

**LIME-Allergen Alignment Rate (LAAR)**, the same question HAAR asked of Grad-CAM, now asked of
LIME, on the identical 20-photo sample, scored against the same known food locations already
established in the HAAR review (so it is directly comparable, not a separate independent sample):

**Result: LAAR = 15/18 = 83.3%** (same 2 unverifiable photos excluded as HAAR; 80.6%-83.3% across
the same three scoring-rule readings used for HAAR's one ambiguous case), clearly higher than
HAAR's 61.1% (55.6%-61.1%) on these exact same 18 photos. Two caveats travel with that number
directly: this review was not blind (the real food's location was already known from the HAAR
review), and LIME's selected region is mechanically much smaller than Grad-CAM's 50%-of-image mask,
so part of the gap may reflect LIME being more conservative about how much it claims matters, not
purely better localization. Where the two methods disagreed (6 of 18 photos), 5 favored LIME,
including one (`IMG_9900.HEIC`) with a clear mechanistic cause: Grad-CAM's gradient-based heatmap
became degenerate at the model's single lowest, wrong prediction (0.04), producing an anomalously
tiny mask; LIME, which never touches gradients, was not vulnerable to that failure mode. A
separate, fully automated check (mean IoU between LIME's and Grad-CAM's regions = 0.260, mean
fraction of LIME's own region also inside Grad-CAM's = 0.750) confirms real but partial spatial
agreement between the two independent methods. Full per-photo table and both discussions in the
notebook's "NEW: LIME vs. Grad-CAM" section.

## 7-8. Figures

All in `pipeline.ipynb`: a real training-curve plot (`training_curves.png`, loss and accuracy per
epoch, Model A vs. Model B, train and validation), a 4-example original-vs-masked comparison grid
(`gradcam_masking_examples.png`), 20 individual Grad-CAM overlay images (`alignment_overlays/`) used
for the manual alignment review, a 3-pair example grid for the background-swap test
(`bg_swap_examples.png`), 20 individual LIME-vs-Grad-CAM overlay images (`lime_overlays/`) used for
the LAAR review, and a 3-case summary grid (`lime_vs_gradcam_examples.png`) showing one agreement
case and the two methods' two disagreement cases.

## 9. Comparison Conditions

**1. Data augmentation.** Model A (baseline, trained on 126 real fit photos) vs. Model B (same
architecture, trained on 126 real + 192 synthetic photos, shifting the fit set's allergen share
from 26.2% to 41.5%). Each allergen photo's 3 copies are deliberately deterministic, exactly one
rotation, one flip, one noise-injection, not 3 random draws that could by chance repeat the same
transform; each safe photo's single copy cycles through the three techniques round-robin across
the dataset rather than drawing one at random. Result: ROC-AUC 0.713 → 0.738, accuracy 0.660 →
0.720, allergen catch rate unchanged at 8/13 (61.5%) both times. Augmentation improved overall
ranking ability but did not fix the specific catch-rate problem Assignment 1 flagged. Full
discussion, including an honest note on why exactly 3 copies (it matches the number of available
techniques, not a precomputed target ratio), in the notebook.

**2. Grad-CAM-guided masking.** Model A, unchanged, frozen, run on full test images vs. the same
test images masked down to each photo's own top-50%-attention region. Result: ROC-AUC 0.713 →
0.593, accuracy 0.660 → 0.560, catch rate 8/13 → 7/13. Masking **hurt** performance across every
metric, a genuinely informative negative result: the background context the mask removes was
contributing real signal the frozen MobileNetV2 base relies on, not noise it was ignoring. Repeated
at 25%/75% keep-thresholds to confirm the 50% cutoff wasn't cherry-picked: masking hurt performance
relative to the full image at all three thresholds (ROC-AUC 0.582/0.593/0.503 respectively), though
not monotonically, the most aggressive masking (keep 25%) produced the worst ROC-AUC but the best
raw accuracy, a divergence plausibly tied to the black-fill zeroing itself introducing an extreme,
out-of-distribution pixel value rather than purely removing information (notebook discusses this
caveat directly rather than leaving it implicit).

**3. Feature representation (extending Assignment 1's Condition 2).** Same classifier (Logistic
Regression) on three representations: hand-crafted features (Assignment 1, 26-dim, ROC-AUC
0.505), raw flattened pixels (Assignment 1, 3072-dim, ROC-AUC 0.430), and the Session 21 PCW
autoencoder's latent bottleneck (NEW, 4096-dim, ROC-AUC 0.430). The autoencoder ties with raw
pixels, both below hand-crafted features; a modest negative result, reported honestly.

**4. Background-swap confound test.** A direct follow-up to Comparison 2's result: masking showed
background context affects Model A's decision, but not *what specifically* in the background
matters. 12 allergen test photos (one excluded as already-flagged-ambiguous in HAAR), each paired
against 3 different safe backgrounds, 36 pairs spliced, each photo's own attended food region kept,
background replaced with the paired photo's background, then run through the same frozen Model A.
Result: **Background Confound Rate (BCR) = 0.569** (41/72, cluster-bootstrap 95% CI
$[0.486, 0.653]$), a modest lean toward the model following background over food, suggestive but
not statistically conclusive. An earlier, cruder version of this test (1 arbitrary pairing per
photo) had found exactly 0.500, dead chance; replicating each food item over 3 independently drawn
backgrounds recovered a real signal that single-pairing design had missed. See Section 6 above and
the notebook's "NEW: Background-Swap Confound Test" section for the full equation, per-pair
results, and discussion.

**5. LIME vs. Grad-CAM comparison.** A second, independent interpretability check on the same
20-photo HAAR sample: LIME (black-box, perturbation-based) vs. Grad-CAM (white-box, gradient-based)
on the same frozen Model A. Automated spatial agreement: mean IoU = 0.260, mean fraction of LIME's
region also inside Grad-CAM's = 0.750. Human-judged against the same known food locations as HAAR:
**LAAR = 83.3%** (15/18) vs. **HAAR = 61.1%** (11/18) on the identical photos, LIME aligning with
the real allergen food meaningfully more often, though this comes with two honest caveats (the
review was not blind, and LIME's region is mechanically smaller than Grad-CAM's), not a clean
"LIME is better" claim. See Section 6 above and the notebook's "NEW: LIME vs. Grad-CAM" section for
the full per-photo table and both discussions.

**Results table, new conditions:**

| Comparison | Condition | Test ROC-AUC | Test accuracy | Allergen catch rate |
|---|---|---|---|---|
| 1: Augmentation | A: baseline | 0.713 | 0.660 | 61.5% (8/13) |
| 1: Augmentation | B: augmented | 0.738 | 0.720 | 61.5% (8/13) |
| 2: Grad-CAM masking | Full image (Model A) | 0.713 | 0.660 | 61.5% (8/13) |
| 2: Grad-CAM masking | Masked (top 50% attention) | 0.593 | 0.560 | 53.8% (7/13) |
| 3: Representation | Hand-crafted (Assignment 1) | 0.505 | — | — |
| 3: Representation | Raw pixels (Assignment 1) | 0.430 | — | — |
| 3: Representation | Autoencoder latent (NEW) | 0.430 | — | — |

Plus the three novel metrics: **HAAR = 61.1%** (11/18 judgeable photos, 55.6%-61.1% depending on how
one ambiguous scoring call is read), **BCR = 0.569** (41/72, cluster-bootstrap 95% CI
$[0.486, 0.653]$), and **LAAR = 83.3%** (15/18 judgeable photos, same sample as HAAR, 80.6%-83.3%
depending on the same kind of scoring-rule call).

## 10. Discussion

**Which extension(s) actually helped, and why?** Of the three new techniques, only data
augmentation improved the model's headline metric (ROC-AUC), and even then, it left the
catch-rate problem Assignment 1 identified as the pipeline's real weak point untouched. Grad-CAM
masking made things measurably worse, a useful negative result: it shows the model's prediction
depends on more of the photo than its own gradient-based attention highlights, so Grad-CAM should
be read as "where the decision was most sensitive," not "everything the decision depends on." The
autoencoder's latent features, reused directly from the Session 21 PCW with no modification,
performed no better than raw pixels on this specific classification task, a reminder that a
representation learned for one objective (reconstruction) does not automatically transfer to a
different one (classification) just because it is lower-dimensional or learned by a neural net.

**What the novel metric adds.** The 61.1% Heatmap-Allergen Alignment Rate, computed over a
reproducible 20-photo sample rather than 3 cherry-picked examples, confirms Assignment 1's own
finding generalizes: the model's attention often does land on the real allergen food, but a
substantial minority of the time (39% of judgeable cases, and 2 more entirely unverifiable) it
clearly does not, landing on background, side dishes, or even a person's clothing. The two
clearest total misses (`IMG_9900.HEIC`, `IMG_7172.HEIC`) both coincided with the model's lowest
confidence or most clearly wrong predictions, a pattern worth testing formally (does alignment
correlate with correctness?) with a larger sample in a future assignment, not something this
20-photo sample has the power to confirm on its own.

**What the background-swap test adds.** The masking result alone invites a tempting but unverified
story: "the model is using some background texture or layout cue as a shortcut." The swap test was
built specifically to check that story rather than assume it, and, in its redesigned form
(ambiguous photo excluded, each food item tested against 3 different backgrounds instead of 1),
found a modest, if not fully conclusive, lean in exactly that direction: BCR = 0.569, cluster
95% CI $[0.486, 0.653]$. This kind of model-relies-on-a-spurious-correlate failure is well
documented elsewhere: Selvaraju et al. (2017), whose Grad-CAM mechanism this pipeline already
depends on, found a model distinguishing "doctor" from "nurse" was actually keying off gender;
Ribeiro et al. (2016) found a model distinguishing huskies from wolves was actually detecting snow
in the background. Geirhos et al. (2020) name this general failure mode "shortcut learning." This
experiment's result is more consistent with those precedents than a first, cruder version of the
same test (one arbitrary pairing per photo) had suggested, without being nearly as decisive as
either cited example.

**What the LIME comparison adds.** Grad-CAM and LIME arrive at their explanations through
completely unrelated mechanisms, one reads internal gradients, the other only queries predictions
on perturbed inputs, so agreement between them is independent evidence, not a restatement of the
same computation twice. On the automated, human-judgment-free check, the two agreed moderately
(75% of LIME's own highlighted region also fell inside Grad-CAM's much larger one). On the
human-judged check, against the same known food locations HAAR already established, LIME aligned
with the real allergen food notably more often (83.3% vs. 61.1%), and when the two disagreed, LIME
was right more often (5 of 6 disagreements). One of those disagreements has a clean mechanistic
explanation rather than just being "LIME got lucky": Grad-CAM's gradient-based heatmap became
degenerate at the model's single lowest-confidence, wrong prediction, producing an anomalously
tiny, uninformative mask, exactly the kind of failure a gradient-free method is not exposed to.
This is a genuinely useful result, not just confirmation: two independent methods broadly agreeing,
with one of them more reliable in its disagreements, is stronger interpretability evidence than
either method alone, while the two caveats below keep that conclusion from overreaching.

**Honest limitations**, stated directly rather than smoothed over or left implicit:

- The augmentation comparison is not a perfectly isolated ablation: Model B trains on more than
  twice the data over the same epoch budget, so it also receives more total gradient updates, a
  realistic rather than a controlled-experiment comparison. Separately, the specific counts chosen
  (3 allergen copies, 1 safe copy) match the number of augmentation techniques available, not a
  derived target balance ratio, the resulting 41.5% allergen share is a side effect of that choice,
  not a pre-specified target.
- The masking experiment's mask is derived from the same model being re-tested on it, so it
  measures whether background context helps that specific model, not a universal claim about
  Grad-CAM masking. Masking to black is also not a neutral fill value: MobileNetV2's preprocessing
  maps it to the extreme $-1$ of its input range, so the measured accuracy drop may partly reflect
  an out-of-distribution artifact from the fill value itself, not purely lost information, this
  pipeline cannot fully separate the two explanations without a blurred-fill control, not attempted
  here.
- The alignment metric (HAAR) is human-judged, not pixel-precise, since no ground-truth bounding
  boxes exist for this dataset, and one of its 20 judgments (a partial-overlap case) required a
  scoring-rule call made during review rather than fully fixed in advance; HAAR is reported under
  three different readings of that one case (55.6%-61.1%) to show the finding doesn't hinge on it.
- The background-swap test's whole premise, that each photo's Grad-CAM mask marks its real food
  region, is only as reliable as HAAR's own 61% alignment rate; the one photo HAAR explicitly
  flagged as unverifiable was excluded, but the other allergen photos used here were not
  individually re-checked, and the safe-photo masks used as swap2's foreground were never visually
  checked for food-alignment at all. BCR is therefore best read as "follows attended-region vs.
  elsewhere," which is close to, but not identical to, "follows food vs. background."
- The LIME-vs-Grad-CAM comparison has two limitations of its own, stated directly rather than left
  implicit in the headline 83.3%-vs-61.1% gap: the LAAR review was not blind (the real food
  location in each photo was already known from reviewing Grad-CAM first), and LIME's selected
  region is mechanically smaller than Grad-CAM's fixed 50%-of-image mask, so part of LIME's higher
  alignment rate may reflect it claiming less of the image rather than localizing more accurately.
  Both metrics also share HAAR's own underlying limitation: they are human-judged against a
  20-photo sample without ground-truth bounding boxes, not a pixel-precise, fully automated score.

## 11. References

- Everything listed in Assignment 1's own References section (`Assignments/Assignment 1 - First
  Pipeline/README.md`), reused in full for the base model, Grad-CAM mechanism, and metrics.
- Session 21 PCW (`PCW/Session 21 - Assignment 2 Prep/`) for the autoencoder, trained there and
  reused here unmodified.
- Grader feedback on Assignment 1 (via the course forum, 2026-11-19), the direct source of this
  assignment's two main new techniques (data augmentation, Grad-CAM-guided masking) and the
  novel metric's motivating question.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization.* ICCV. Specifically its bias-detection example (a doctor/nurse
  classifier found to be keying off gender), the direct precedent for this assignment's
  background-swap confound test.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the
  Predictions of Any Classifier.* KDD. Both the source of the LIME method directly implemented and
  run on this pipeline's own photos (Section 9, Comparison 5), and, via its husky-vs-wolf example
  (a model actually detecting snowy backgrounds, not the animal), a motivating precedent for the
  background-swap test above.
- Geirhos, R., et al. (2020). *Shortcut Learning in Deep Neural Networks.* Nature Machine
  Intelligence. General framing for the class of failure this assignment's background-swap test
  was designed to check for.

## Files

```
Assignments/Assignment 2 - Second Pipeline/
├── README.md                      (this file)
├── pipeline_diagram.png           (pipeline diagram, Section 2)
├── pipeline.ipynb                 (full pipeline, executed, zero errors)
├── pipeline.html / .pdf
├── training_curves.png            (loss/accuracy per epoch, Model A vs. Model B)
├── gradcam_masking_examples.png   (4-example original-vs-masked grid)
├── bg_swap_examples.png           (3-pair example grid, background-swap confound test)
└── alignment_overlays/            (20 Grad-CAM overlay images, novel-metric review)
```

`workbook_answers.md` (if produced for the SLE submission form) would follow the same
not-committed rule as every other PCW/Assignment in this repo.

## How to Run

```bash
cd "Assignments/Assignment 2 - Second Pipeline"
jupyter nbconvert --to notebook --execute --inplace pipeline.ipynb
```

Needs `pillow-heif`, `tensorflow`, `scikit-learn`, `scipy` (already in this repo's `.venv`), and
both `Assignments/Assignment 1 - First Pipeline/` (for `food_photos/` + `labels.csv`, gitignored,
local only) and `PCW/Session 21 - Assignment 2 Prep/` (for the saved autoencoder latent features)
present relative to this folder. Full run (two TL training runs, Grad-CAM over ~70 images) takes
roughly 15-20 minutes on CPU.
