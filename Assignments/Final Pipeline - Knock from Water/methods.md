# How supervised NMF separates the knock from the water

This is the methods section for the report. It is written so the method can be
rebuilt from scratch, intuition first, then the equations.

## The idea in one sentence

A spectrogram is a non-negative table of "how much energy at each frequency, at each
time." Non-negative matrix factorization (NMF) explains that table as a small set of
recurring **frequency patterns** switched on and off over time. If we learn one set of
patterns for the knock and one for the water, we can ask how much of the mixture each
set explains, and keep only the knock's share.

## The factorization: V ≈ W H

Take the magnitude spectrogram of a signal, $V \in \mathbb{R}_{\ge 0}^{F \times T}$
($F$ frequency bins, $T$ time frames). NMF approximates it as a product of two
non-negative matrices:

$$ V \approx W H, \qquad W \in \mathbb{R}_{\ge 0}^{F \times k}, \quad H \in \mathbb{R}_{\ge 0}^{k \times T}. $$

- $W$ is the **dictionary**: each of its $k$ columns is one frequency pattern (a fixed
  "shape" over the $F$ bins), for example the spectral signature of a knock.
- $H$ holds the **activations**: each row says how strongly its pattern is switched on
  across the $T$ time frames.
- Column $t$ of $V$ (one time frame) is rebuilt as a non-negative weighted sum of the
  dictionary columns, with weights given by column $t$ of $H$.

## Why non-negativity is the right constraint

Magnitude spectrograms have no negative values: energy cannot be less than zero. Forcing
$W$ and $H$ to be non-negative means patterns can only **add up**, never cancel. That
matches how real sound mixes (the knock's energy and the water's energy accumulate), and
it pushes the factorization toward a few interpretable parts-based patterns instead of
abstract components that cancel each other, as PCA or a plain SVD would allow.

## Supervised vs unsupervised NMF

- **Unsupervised NMF** runs on the mixture alone and learns $W$ and $H$ together. You
  then have to guess which learned columns are "knock" and which are "water." That
  labelling step is unreliable.
- **Supervised NMF** (what we use) learns the dictionaries **ahead of time from labelled
  example recordings**: $W_{knock}$ from a reference knock, $W_{water}$ from a water
  recording. At separation time we **freeze** the combined dictionary
  $W = [\,W_{knock} \mid W_{water}\,]$ and solve only for the activations $H$ on the
  mixture. Because we already know which columns are knock and which are water, no
  guessing is needed.

The reference recordings are **separate** from the test signals on purpose: the test
knock is a different recording than the reference knock, and the test water is a
different segment than the water used to build $W_{water}$. This tests whether the
learned patterns generalize, rather than memorizing the exact test clip.

## Learning W: the objective and the updates

We fit $V \approx WH$ by minimizing the generalized **Kullback-Leibler divergence**,
which suits spectrogram magnitudes better than plain squared error:

$$ D(V \,\|\, WH) = \sum_{f,t} \Big( V_{ft} \log \frac{V_{ft}}{(WH)_{ft}} - V_{ft} + (WH)_{ft} \Big). $$

Lee and Seung's **multiplicative update** rules minimize this while keeping every entry
non-negative (here $\mathbf{1}$ is an all-ones matrix, and all operations are
element-wise):

$$ H \leftarrow H \odot \frac{W^{\top}\big(V \oslash (WH)\big)}{W^{\top}\mathbf{1}},
\qquad
W \leftarrow W \odot \frac{\big(V \oslash (WH)\big)H^{\top}}{\mathbf{1}H^{\top}}. $$

Each update can only scale entries by a non-negative factor, so non-negativity is
preserved automatically and the divergence decreases monotonically.

## Separating the mixture

1. Compute the mixture's complex STFT $Z_{mix}$ and its magnitude $V = |Z_{mix}|$.
2. With $W = [\,W_{knock} \mid W_{water}\,]$ **fixed**, run only the $H$ update above until
   it converges. This explains the mixture as knock patterns plus water patterns.
3. Split the reconstruction into each source's share:
   $$ \hat{V}_{knock} = W_{knock} H_{knock}, \qquad \hat{V}_{water} = W_{water} H_{water}. $$

## The soft mask and reconstruction

Instead of using $\hat{V}_{knock}$ directly, we build a **soft (Wiener-style) mask**, the
knock's fraction of the explained energy at each time-frequency point:

$$ m_{ft} = \frac{(W_{knock} H_{knock})_{ft}}{(W_{knock} H_{knock})_{ft} + (W_{water} H_{water})_{ft}}, \qquad m_{ft} \in [0,1]. $$

A value near 1 means "this bin is mostly knock, keep it"; near 0 means "mostly water,
suppress it." We apply the mask to the **original complex mixture** and invert:

$$ \hat{z}_{knock} = \text{iSTFT}\big(m \odot Z_{mix}\big). $$

Masking the real mixture (rather than resynthesizing from $\hat{V}_{knock}$) keeps the
actual recorded detail wherever the mask passes it through.

## The phase question

NMF only models **magnitude**; it says nothing about phase (the waveform's timing within
each bin). A magnitude-only method would have to invent phase (for example with
Griffin-Lim), which adds artifacts. We sidestep this: because the mask is applied to the
complex $Z_{mix}$, the recovered knock **reuses the mixture's own phase**. This is exact
where the knock dominates a bin and approximate where knock and water overlap. The
residual phase error in overlapping bins is a known limitation and one source of the
artifacts seen in the failure case.

## Why SI-SDR is the primary metric

We score against the known isolated knock (synthetic mixing, or a clip mixed at a chosen
SNR, gives ground truth). **Scale-invariant signal-to-distortion ratio** projects the
estimate onto the reference before measuring error, so a method is not rewarded or
punished for simply making the output louder or quieter:

$$ \alpha = \frac{\langle \hat{s}, s \rangle}{\langle s, s \rangle}, \qquad
\text{SI-SDR} = 10 \log_{10} \frac{\lVert \alpha s \rVert^2}{\lVert \hat{s} - \alpha s \rVert^2}\ \text{(dB)}. $$

We report **improvement over the raw mixture**, SI-SDR(recovered) − SI-SDR(mixture), so
every number answers "how much closer to the true knock did this method get us?"
Scale-invariance matters here because the mask changes overall level, and we want to
measure separation quality, not loudness.
