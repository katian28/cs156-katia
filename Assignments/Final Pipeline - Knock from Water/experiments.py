"""
Core ML evaluation with confidence intervals, a class-method (PCA) comparison, and a
model-improvement experiment.

Test set: 20 knock/water pairs (each from distinct ESC-50 source recordings; reference
knock != test knock, learning water != test water) x 3 SNRs = 60 held-out mixtures, all
at a fixed 1500 Hz muffle. Every method is scored by SI-SDR improvement over the raw
mixture, so we can report mean, a 95% confidence interval, and the win-rate (share of
mixtures where the method helps).

1. Methods compared (same muffled reference where a reference is used):
     band-pass  |  PCA/SVD basis  |  NMF  |  NMF with a CLEAN reference (upper bound)
   PCA vs NMF isolates the effect of the non-negativity constraint.
2. Model improvement: learn the knock dictionary from ONE clip vs from FIVE clips
   (more training data, test knock always excluded), measured on the same mixtures.

Outputs (new files, nothing existing is overwritten):
  - results_eval.csv        per (pair, snr, method) improvement
  - methods_comparison.png  mean improvement with 95% CI, four methods
  - improvement.png         one-clip vs five-clip knock dictionary, mean with 95% CI

Run:  python experiments.py
"""
from __future__ import annotations
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import separation as sep
import esc50_loader as esc

HERE = os.path.dirname(os.path.abspath(__file__))
SNRS = [-5.0, 0.0, 5.0]
CUTOFF = 1500.0
NMF_ITERS = 200
N_MULTI = 5            # clips in the multi-clip knock dictionary
ONSET_SEC = 0.5


def ci95(vals):
    """Half-width of the 95% confidence interval for the mean (normal approximation)."""
    v = np.asarray(vals, float)
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def improvement(rec, target, base):
    """SI-SDR improvement of a recovered signal over the raw-mixture baseline (dB)."""
    return sep.si_sdr(rec, target) - base


def main():
    """Evaluate all methods on 60 held-out mixtures, run significance tests, save figures + CSV."""
    knocks = esc.load_knock_pool()          # 20 trimmed knock clips
    waters = esc.load_water_pool()          # 20 water segments
    n = len(knocks)
    rows = []

    for i in range(n):
        ref, test = knocks[i], knocks[(i + 1) % n]            # reference != test
        lwater, twater = waters[i], waters[(i + 1) % n]       # learn != test water
        ref_muff = sep.lowpass(ref, CUTOFF)
        # multi-clip knock dictionary: this reference + other clips, test knock excluded
        others = [knocks[j] for j in range(n) if j not in (i, (i + 1) % n)][:N_MULTI - 1]
        multi_muff = [sep.lowpass(c, CUTOFF) for c in [ref] + others]

        for snr in SNRS:
            target = sep.place_knock_in_track(test, len(twater), ONSET_SEC)
            mixture = sep.mix_at_snr(target, twater, snr)
            base = sep.si_sdr(mixture, target)

            rec_bp, _   = sep.bandpass_baseline(mixture, ref_muff)
            rec_pca, _  = sep.separate_pca(mixture, ref_muff, lwater)
            rec_nmf, _  = sep.separate_nmf(mixture, ref_muff, lwater, iters=NMF_ITERS)
            rec_cln, _  = sep.separate_nmf(mixture, ref, lwater, iters=NMF_ITERS)
            rec_mul, _  = sep.separate_nmf(mixture, multi_muff, lwater, iters=NMF_ITERS)

            for method, rec in [("band-pass", rec_bp), ("PCA", rec_pca),
                                ("NMF (1 clip)", rec_nmf), ("NMF (clean ref)", rec_cln),
                                ("NMF (5 clips)", rec_mul)]:
                rows.append(dict(pair=i, snr=snr, method=method,
                                 improvement=improvement(rec, target, base)))

    with open(os.path.join(HERE, "results_eval.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pair", "snr", "method", "improvement"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "improvement": f"{r['improvement']:.3f}"})

    def stats(method):
        """(mean, 95% CI half-width, win-rate) for one method across all 60 mixtures."""
        v = [r["improvement"] for r in rows if r["method"] == method]
        return np.mean(v), ci95(v), float(np.mean(np.array(v) > 0))

    # ---- Methods comparison figure (4 methods, 95% CI) ----
    methods = ["band-pass", "PCA", "NMF (1 clip)", "NMF (clean ref)"]
    means = [stats(m)[0] for m in methods]; cis = [stats(m)[1] for m in methods]
    colors = ["#9E9E9E", "#C06A3B", "#4C78A8", "#355C7D"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(len(methods)), means, yerr=cis, capsize=5, color=colors)
    ax.axhline(0, color="#D62728", lw=1, ls="--")
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods)
    ax.set_ylabel("mean SI-SDR improvement (dB)")
    ax.set_title(f"Methods compared on {len(SNRS)*len(knocks)} held-out mixtures (mean, 95% CI)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "methods_comparison.png"), dpi=130)
    plt.close(fig)

    # ---- Model-improvement figure (1 clip vs 5 clips) ----
    imp_methods = ["NMF (1 clip)", "NMF (5 clips)"]
    im = [stats(m)[0] for m in imp_methods]; ic = [stats(m)[1] for m in imp_methods]
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.bar(range(2), im, yerr=ic, capsize=5, color=["#4C78A8", "#2E7D32"])
    ax.axhline(0, color="#D62728", lw=1, ls="--")
    ax.set_xticks(range(2)); ax.set_xticklabels(["1-clip\ndictionary", "5-clip\ndictionary"])
    ax.set_ylabel("mean SI-SDR improvement (dB)")
    ax.set_title("Model improvement: more training data (muffled ref, 95% CI)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "improvement.png"), dpi=130)
    plt.close(fig)

    # ---- Printed summary ----
    print(f"{len(knocks)} pairs x {len(SNRS)} SNR = {len(knocks)*len(SNRS)} held-out mixtures, "
          f"muffle {CUTOFF:.0f} Hz\n")
    print(f"{'method':<18}{'mean dB':>9}{'95% CI':>12}{'win-rate':>10}")
    print("-" * 49)
    for m in ["band-pass", "PCA", "NMF (1 clip)", "NMF (5 clips)", "NMF (clean ref)"]:
        mean, ci, win = stats(m)
        print(f"{m:<18}{mean:>+9.2f}{'+/- '+format(ci,'.2f'):>12}{win*100:>9.0f}%")
    # Paired significance tests (Wilcoxon signed-rank) across the 60 mixtures.
    from scipy.stats import wilcoxon
    piv = {}
    for r in rows:
        piv.setdefault(r["method"], {})[(r["pair"], r["snr"])] = r["improvement"]

    def paired(a, b):
        """Paired Wilcoxon on two methods' per-mixture scores: (W, p, median diff, n)."""
        keys = sorted(set(piv[a]) & set(piv[b]))
        va = [piv[a][k] for k in keys]; vb = [piv[b][k] for k in keys]
        w, pv = wilcoxon(va, vb)
        return w, pv, float(np.median([x - y for x, y in zip(va, vb)])), len(keys)

    print("\npaired Wilcoxon signed-rank (per-mixture difference):")
    for a, b in [("NMF (1 clip)", "band-pass"), ("NMF (1 clip)", "PCA"),
                 ("NMF (5 clips)", "NMF (1 clip)")]:
        w, pv, med, nk = paired(a, b)
        verdict = "significant" if pv < 0.05 else "NOT significant"
        print(f"  {a} vs {b:<12} median {med:+.2f} dB  p={pv:.2e}  ({verdict}, n={nk})")

    print("\nSaved: results_eval.csv, methods_comparison.png, improvement.png")


if __name__ == "__main__":
    main()
