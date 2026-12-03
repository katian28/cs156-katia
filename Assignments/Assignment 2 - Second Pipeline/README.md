# Assignment 2: Second Pipeline (Food-Photo Allergen Detector, Extended)

**Due**: Tuesday, December 1, 2026 (extension granted, submitted by Friday, December 4, 2026)
**Status**: Complete, pipeline executed and verified

See `pipeline.ipynb` for the full notebook. Extends Assignment 1 (`Assignments/Assignment 1 - First
Pipeline/`), reusing its data and base model, informed by Assignment 1's feedback plus the Session 21
PCW. The new work is grouped by purpose: three attempts to improve the model, one trying a different
representation, two trying to understand it.

## 1. High-Level Explanation

Assignment 1 built a food-photo allergen detector and left two real weaknesses: it caught only 38%
of real allergen photos at the default threshold, and its Grad-CAM interpretability check looked at
just 3 cherry-picked examples. Assignment 1's feedback pointed at two concrete ways forward, augment
the data and turn the Grad-CAM heatmaps into an accuracy test, so Assignment 2 follows both and then
looks harder at what the model is doing. Model A (Assignment 1's winning network) is held fixed, and
each comparison changes one thing around it.

**Trying to improve the model.** (1) **Data augmentation** targeted at the minority allergen class,
to attack the catch rate (Comparison 1). (2) **Fine-tuning** MobileNetV2's top layers, the other
standard lever for a transfer model, left as future work in Assignment 1 (Comparison 2). (3)
**Grad-CAM-guided masking**: show the frozen model only the pixels it attends to and check whether
accuracy rises, plus the mirror test, only the background (Comparison 3).

**A different representation.** (4) The Session 21 PCW's **convolutional autoencoder**, tried as a
third feature representation and as a reconstruction-error signal (Comparison 4).

**Trying to understand the model.** (5) **LIME vs. Grad-CAM**, a second, independent interpretability
method checked against the first; both scored for whether their highlighted region lands on the
allergen food, with the novel **HAAR** and **LAAR** metrics over 20 photos (Comparison 5). (6) A
**background-swap confound test**, checking whether the model follows the food or the background,
plus the novel **BCR** metric (Comparison 6).

**What this project set out to answer, and what it found.** Did these additions fix Assignment 1's
two weaknesses? The interpretability side is now well characterized. The catch rate is not: neither
augmentation nor fine-tuning moved it, and masking the model down to its attended pixels lowered
accuracy instead of raising it. With only 126 training photos, the evidence points to the data, not
the model, as the ceiling. Every result is reported against that question, including the ones that
came back "no."

## 2. Pipeline Diagram

![Pipeline diagram: 199 hand-labeled food photos and Assignment 1's stratified 75/25 train/test split feed an explicit 85/15 fit/validation split and Model A, a frozen MobileNetV2 baseline. Six comparisons are grouped by purpose. Trying to improve the model: Comparison 1 data augmentation (Model A vs. Model B), Comparison 2 fine-tuning MobileNetV2's top layers (Model A vs. Model C), and Comparison 3 Grad-CAM-guided masking of the frozen Model A (food-only, background-only, and a 25/50/75 percentile check). A different representation: Comparison 4, a convolutional autoencoder's bottleneck as classifier features plus its reconstruction error tested as a classifier. Trying to understand the model: Comparison 5 LIME vs. Grad-CAM with the novel HAAR and LAAR alignment metrics over 20 photos, and Comparison 6 a background-swap confound test with the novel BCR metric. Model A is reused by Comparisons 2, 3, 5, and 6; the autoencoder feeds Comparison 4. All six comparisons and the three novel metrics feed a final discussion concluding that with only 126 training photos the data, not the model, is the ceiling.](pipeline_diagram.png)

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

The methods below were not covered in class, each explained in full in the notebook's **Appendix**
(the main sections carry a short summary; the full mini-lesson, every equation with symbols defined
and provenance, is in the appendix), per the assignment's own request to flag what's new clearly:

- **Data augmentation** (rotation as a 2D affine transform, horizontal flip, Gaussian noise
  injection $p' = \mathrm{clip}(p + \epsilon, 0, 255)$, $\epsilon \sim \mathcal{N}(0, 12^2)$):
  full derivation and rationale in notebook Appendix A1.
- **Fine-tuning a transfer model** (unfreezing the top ~30 convolutional layers of the frozen
  MobileNetV2 base, keeping all `BatchNormalization` layers frozen, and continuing training at a
  100x-lower learning rate of $10^{-5}$): full recipe and the reasoning for each choice on a
  126-photo fit set, in notebook Appendix A2.
- **Grad-CAM-guided masking** (per-image adaptive thresholding,
  $M_{i,j} = \mathbb{1}[\mathrm{heatmap}_{i,j} > \mathrm{percentile}_{50}(\mathrm{heatmap})]$,
  $\mathrm{masked\_image} = \mathrm{image} \odot M$): full procedure in notebook Appendix A4.
- **The autoencoder itself** (trained unsupervised in Session 21, reused not retrained here): a
  convolutional encoder, three stride-2 `Conv2D` layers, $64{\times}64{\times}3 \to 8{\times}8{\times}64$,
  the same sliding-filter operation as Assignment 1's CNN, just stride-2 instead of
  stride-1-plus-pooling, paired with a mirror-image `Conv2DTranspose` decoder used only during
  training. Trained to minimize reconstruction MSE,
  $\mathcal{L} = \frac{1}{64\cdot64\cdot3}\sum_{i,j,c}(x_{i,j,c}-\hat{x}_{i,j,c})^2$, with no
  allergen label ever used. Assignment 2 reuses only the encoder's flattened
  $8\times8\times64=4096$-dim bottleneck as a third feature representation (Comparison 4); full
  layer-by-layer derivation in notebook Appendix A3.
- **LIME** (Locally Interpretable Model-agnostic Explanations): segments a photo into superpixels,
  perturbs it by randomly hiding subsets of them, queries the real model on each perturbation, and
  fits a local weighted linear surrogate
  $g(z') = w_0 + \sum_{s=1}^{S} w_s z'_s$ to approximate the model's behavior around that one photo,
  $$\min_g \sum_{i} \pi_x(z'_i)\,\big(f(z'_i) - g(z'_i)\big)^2 + \Omega(g)$$
  then keeps the superpixels with the largest positive coefficients. Unlike Grad-CAM, this never
  touches the model's internal gradients, a *black-box* method compared against Grad-CAM's
  *white-box* one; full algorithm and the cost tradeoff in notebook Appendix A5.

## 6. Novel Metrics (HAAR, Background Confound Rate, and LAAR)

$$\mathrm{HAAR} = \frac{1}{N}\sum_{i=1}^{N} \mathrm{aligned}_i, \qquad \mathrm{aligned}_i = \mathbb{1}[\text{heatmap's hottest region overlaps the visible allergen food in photo } i]$$

A human-judged, semi-quantitative metric (no ground-truth bounding boxes exist for this dataset),
computed over a fixed-seed, reproducible sample of 20 of the 52 allergen photos, replacing
Assignment 1's 3-example eyeball check. **Result: 11/18 = 61.1%** (2 of 20 photos had no single
food item clearly identifiable as the allergen source and were excluded from the denominator,
the same approach Assignment 1 took on its one unverifiable example; counting those 2 as
misaligned instead gives the more conservative 11/20 = 55.0%). Full per-photo table and reasoning
in the notebook's HAAR section.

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
what BCR can claim, in the notebook's background-swap section.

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
notebook's LIME vs. Grad-CAM section.

## 7-8. Figures

**Showing what the methods do.** `augmentation_examples.png` shows one real allergen photo next to
its three synthetic variants (rotation, horizontal flip, Gaussian noise), making concrete what
Comparison 1 feeds the model. `recon_error_distribution.png` overlays the safe and allergen
reconstruction-error histograms, showing visually why that error classifies at chance (Comparison 4):
the two distributions overlap almost completely despite a statistically significant mean difference.

**Characterizing the model's learning.** `training_curves.png` plots loss and accuracy per epoch
for Model A (baseline) and Model B (augmented), train and validation lines on the same axes. Both
models' train loss keeps falling across all 15 epochs while validation loss flattens (Model A) or
turns back upward past epoch 6 (Model B), a standard overfitting signature on a fit set this small.
Model B's train/validation gap is visibly wider, consistent with it seeing more than twice the
photos over the same fixed, non-early-stopped epoch budget (Section 5's optimization write-up flags
this fixed-epoch choice). The headline comparison below is unaffected, both reported numbers come
from the held-out test set, not these curves; the overfitting gap is a cost of that fixed-epoch
budget.

**Characterizing the model's final performance.** `gradcam_masking_examples.png` is a 4-example
grid (2 allergen, 2 safe) showing each original test photo next to its top-50%-attention-only
masked version. It shows what "masking hurt accuracy" (Comparison 3) actually removes:
plate edges, cutlery, and surrounding table, not only background clutter.
`bg_swap_examples.png` is a 3-background example for one allergen photo, each swapped image labeled
with Model A's resulting prediction and whether it followed the food or the background, the pixels
behind the Background Confound Rate summary number (Section 6). `lime_vs_gradcam_examples.png` is a
3-case grid (one agreement, one case each method got right that the other missed) comparing LIME's
top-5 superpixels against the same photo's Grad-CAM overlay, the images behind the LAAR-vs-HAAR
comparison (Section 6). Two supplementary directories hold the full per-photo image sets behind the
two manual reviews: 20 Grad-CAM overlays (`alignment_overlays/`, the HAAR review) and 20 matching
LIME-vs-Grad-CAM overlays (`lime_overlays/`, the LAAR review).

## 9. Comparison Conditions

**1. Data augmentation.** Model A (baseline, trained on 126 real fit photos) vs. Model B (same
architecture, trained on 126 real + 192 synthetic photos, shifting the fit set's allergen share
from 26.2% to 41.5%). Each allergen photo's 3 copies are deliberately deterministic, exactly one
rotation, one flip, one noise-injection, not 3 random draws that could by chance repeat the same
transform; each safe photo's single copy cycles through the three techniques round-robin across
the dataset rather than drawing one at random. Result: ROC-AUC 0.713 → 0.738, accuracy 0.660 →
0.720, allergen catch rate unchanged at 8/13 (61.5%) both times. Augmentation improved overall
ranking ability but did not fix the specific catch-rate problem Assignment 1 flagged. Full
discussion, including why exactly 3 copies (it matches the number of available techniques, not a
precomputed target ratio), in the notebook.

**2. Fine-tuning MobileNetV2's top layers.** Model A (frozen base) vs. Model C (top ~30 convolutional
layers unfrozen, all BatchNorm layers kept frozen, learning rate $10^{-5}$), trained on the same 126
real fit photos. Result: every fine-tuned variant scored a *lower* test ROC-AUC than the 0.713
baseline, and worse the more was unfrozen or the longer it trained (0.680 at 10 epochs → 0.659 at 20
→ 0.640 with more layers), the signature of overfitting a 126-photo fit set. The mildest variant's
accuracy rose (0.660 → 0.740) but its catch rate *fell* (8/13 → 7/13): it got "more accurate" by
predicting the majority class (safe) more often, catching fewer allergens. Combined with Comparison
1, both standard model-improvement levers (more data, more trainable weights) failed to move the
catch rate, which points to data volume, not model choice, as the binding constraint.

**3. Grad-CAM-guided masking.** Model A, unchanged, frozen, run on full test images vs. the same
test images masked down to each photo's own top-50%-attention region. Result: ROC-AUC 0.713 →
0.593, accuracy 0.660 → 0.560, catch rate 8/13 → 7/13. Masking **hurt** performance across every metric, so the background context the mask removes was
contributing signal the frozen MobileNetV2 base relies on. The mirror test (keep only the
background, black out the attended food region) makes this concrete: with only the background,
ROC-AUC falls to 0.555 (near chance) and the catch rate drops to 0/13, the model labels every photo
"safe," so its 0.740 accuracy there is the majority-class trap. The allergen-discriminating signal
lives mostly in the food region, while the background adds context that lifts the full-image AUC
above either half alone. Repeated at 25%/75% keep-thresholds to
confirm the 50% cutoff wasn't cherry-picked: masking hurt performance relative to the full image at
all three thresholds (ROC-AUC 0.582/0.593/0.503 respectively), though not monotonically, the most
aggressive masking (keep 25%) produced the worst ROC-AUC but the best raw accuracy, a divergence
plausibly tied to the black-fill zeroing introducing an extreme, out-of-distribution pixel value
rather than purely removing information (the notebook discusses this caveat).

**4. Feature representation (extending Assignment 1's Condition 2).** Same classifier (Logistic
Regression) on three representations: hand-crafted features (Assignment 1, 26-dim, ROC-AUC 0.505),
raw flattened pixels (Assignment 1, 3072-dim, ROC-AUC 0.430), and the Session 21 PCW autoencoder's
latent bottleneck (NEW, 4096-dim, ROC-AUC 0.430). The autoencoder ties with raw pixels, both below
hand-crafted features; a modest negative result. The same autoencoder's **reconstruction error**,
tested directly as a one-number classifier, reaches only test ROC-AUC 0.534 (chance), despite a
statistically significant safe-vs-allergen difference in Session 21 (p = 0.01), a clean example of
statistical significance not implying predictive power.

**5. LIME vs. Grad-CAM comparison.** A second, independent interpretability check on the same
20-photo HAAR sample: LIME (black-box, perturbation-based) vs. Grad-CAM (white-box, gradient-based)
on the same frozen Model A. Automated spatial agreement: mean IoU = 0.260, mean fraction of LIME's
region also inside Grad-CAM's = 0.750. Human-judged against the same known food locations as HAAR:
**LAAR = 83.3%** (15/18) vs. **HAAR = 61.1%** (11/18) on the identical photos, LIME aligning with
the real allergen food meaningfully more often. Two caveats keep this short of a clean "LIME is
better" claim: the review was not blind, and LIME's region is mechanically smaller than Grad-CAM's. See Section 6 above and the notebook's LIME vs. Grad-CAM section for
the full per-photo table and both discussions.

**6. Background-swap confound test.** A direct follow-up to Comparison 3's result: masking showed
background context affects Model A's decision, but not *what specifically* in the background
matters. 12 allergen test photos (one excluded as already-flagged-ambiguous in HAAR), each paired
against 3 different safe backgrounds, 36 pairs spliced, each photo's own attended food region kept,
background replaced with the paired photo's background, then run through the same frozen Model A.
Result: **Background Confound Rate (BCR) = 0.569** (41/72, cluster-bootstrap 95% CI
$[0.486, 0.653]$), a modest lean toward the model following background over food, suggestive but
not statistically conclusive. An earlier, cruder version of this test (1 arbitrary pairing per
photo) had found exactly 0.500, dead chance; replicating each food item over 3 independently drawn
backgrounds recovered a real signal that single-pairing design had missed. See Section 6 above and
the notebook's background-swap section for the full equation, per-pair
results, and discussion.

**Results table, new conditions:**

| Comparison | Condition | Test ROC-AUC | Test accuracy | Allergen catch rate |
|---|---|---|---|---|
| 1: Augmentation | A: baseline | 0.713 | 0.660 | 61.5% (8/13) |
| 1: Augmentation | B: augmented | 0.738 | 0.720 | 61.5% (8/13) |
| 2: Fine-tuning | A: frozen baseline | 0.713 | 0.660 | 61.5% (8/13) |
| 2: Fine-tuning | C: top layers unfrozen (best) | 0.680 | 0.740 | 53.8% (7/13) |
| 3: Grad-CAM masking | Full image (Model A) | 0.713 | 0.660 | 61.5% (8/13) |
| 3: Grad-CAM masking | Food only (top 50% attention) | 0.593 | 0.560 | 53.8% (7/13) |
| 3: Grad-CAM masking | Background only (food removed) | 0.555 | 0.740 | 0.0% (0/13) |
| 4: Representation | Hand-crafted (Assignment 1) | 0.505 | N/A | N/A |
| 4: Representation | Raw pixels (Assignment 1) | 0.430 | N/A | N/A |
| 4: Representation | Autoencoder latent (NEW) | 0.430 | N/A | N/A |
| 4: Representation | Autoencoder recon-error (NEW) | 0.534 | N/A | N/A |

Plus the three novel metrics: **HAAR = 61.1%** (11/18 judgeable photos, 55.6%-61.1% depending on how
one ambiguous scoring call is read), **LAAR = 83.3%** (15/18 judgeable photos, same sample as HAAR,
80.6%-83.3% depending on the same kind of scoring-rule call), and **BCR = 0.569** (41/72,
cluster-bootstrap 95% CI $[0.486, 0.653]$).

## 10. Discussion

**Did anything actually improve the model?** Barely. Of the three
model-improvement attempts, only data augmentation moved a headline metric (ROC-AUC 0.713 → 0.738),
and even that left the catch-rate problem untouched (8/13 both times). Fine-tuning the top layers
*hurt* every metric and got worse the more aggressively it was applied, overfitting 126 training
photos. The autoencoder's latent features matched raw pixels (below hand-crafted), and its
reconstruction error classified at chance (0.534). So both standard levers for improving a transfer
model, more data (augmentation) and more trainable weights (fine-tuning), ran into the same wall.
The most defensible reading is that with only 126 labeled training photos, the frozen Model A is
already near the ceiling this dataset supports: the binding constraint is data volume, not the model
or the training recipe.

**What the "understanding" half added.** Grad-CAM masking made performance measurably worse, which
is informative: the model's prediction depends on more of the photo than its own gradient-based
attention highlights, so Grad-CAM should be read as "where the decision was most sensitive," not
"everything the decision depends on." The autoencoder result is a reminder that a representation
learned for one objective (reconstruction) does not automatically transfer to a different one
(classification) just because it is lower-dimensional or learned by a neural net.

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
explanation instead of being chance: Grad-CAM's gradient-based heatmap became
degenerate at the model's single lowest-confidence, wrong prediction, producing an anomalously
tiny, uninformative mask, exactly the kind of failure a gradient-free method is not exposed to.
Two independent methods broadly agreeing, with one of them more reliable in its disagreements, is
stronger interpretability evidence than either method alone; the two caveats below keep that
conclusion from overreaching.

**Limitations:**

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
- The LIME-vs-Grad-CAM comparison has two limitations of its own behind the headline 83.3%-vs-61.1%
  gap: the LAAR review was not blind (the real food location in each photo was already known from
  reviewing Grad-CAM first), and LIME's selected
  region is mechanically smaller than Grad-CAM's fixed 50%-of-image mask, so part of LIME's higher
  alignment rate may reflect it claiming less of the image rather than localizing more accurately.
  Both metrics also share HAAR's own underlying limitation: they are human-judged against a
  20-photo sample without ground-truth bounding boxes, not a pixel-precise, fully automated score.

**Next steps, briefly.** Since both model-improvement levers tried here (augmentation, fine-tuning)
ran into the small-data ceiling, the most useful next step is more labeled data, more hand-labeled
photos, or semi-supervised use of unlabeled ones, rather than a fancier model on the same 199.
Within the current data, early stopping on validation loss would at least curb the fixed-epoch
overfitting the fine-tuning and training-curve results both show. And given that the hand-crafted
features still win Comparison 4, a worthwhile follow-up is PCA on those 26 features to see
whether any are redundant, rather than reaching for a higher-dimensional representation that the
autoencoder result suggests would not help.

## 11. References

- Everything listed in Assignment 1's own References section (`Assignments/Assignment 1 - First
  Pipeline/README.md`), reused in full for the base model, Grad-CAM mechanism, and metrics.
- Session 21 PCW (`PCW/Session 21 - Assignment 2 Prep/`) for the autoencoder, trained there and
  reused here unmodified.
- Feedback on Assignment 1 (via the course forum, 2026-11-19), the source of this assignment's two
  main new directions (data augmentation, Grad-CAM-guided masking) and the novel metrics' motivating
  question.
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
├── augmentation_examples.png      (one allergen photo + its 3 synthetic variants)
├── training_curves.png            (loss/accuracy per epoch, Model A vs. Model B)
├── recon_error_distribution.png   (reconstruction-error histograms by class)
├── gradcam_masking_examples.png   (4-example original-vs-masked grid)
├── bg_swap_examples.png           (3-pair example grid, background-swap confound test)
├── lime_vs_gradcam_examples.png   (3-case LIME-vs-Grad-CAM summary grid)
├── alignment_overlays/            (20 Grad-CAM overlay images, HAAR review)
└── lime_overlays/                 (20 LIME-vs-Grad-CAM overlay images, LAAR review)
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
