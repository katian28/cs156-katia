"""
Robustness grid: does NMF keep beating the fair band-pass baseline, and does
muffling the reference actually hurt, across noise level and muffling severity?

Sweep SNR x muffle-cutoff over several knock/water pairs built from distinct
ESC-50 source recordings (reference and test knock always from different sources,
learning and test water likewise). For each (SNR, cutoff, pair) we score three
conditions against the isolated test knock, by SI-SDR improvement over the mixture:
  - band-pass, MUFFLED reference  (the fair baseline)
  - NMF, MUFFLED reference        (the headline method)
  - NMF, CLEAN reference          (upper bound: the cost of muffling)

Outputs (new files, nothing existing is overwritten):
  - results_grid.csv        per (snr, cutoff, pair) row
  - robustness_heatmap.png  NMF (muffled) absolute improvement, SNR x cutoff (red = worse)
  - spread.png              per-run spread of NMF improvement (shows it is unreliable)
  - muffling_effect.png     NMF improvement vs cutoff, muffled vs clean, mean +/- 1 std
  - failure_case.png        spectrograms of the locked, reproducible failure case
  - failure_{mixture,target,recovered}.wav  audio for the failure case

Run:  python grid_experiment.py        (needs AUDIO clips; see download_clips.sh)
"""
from __future__ import annotations
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import separation as sep
import esc50_loader as esc

HERE = os.path.dirname(os.path.abspath(__file__))

SNRS    = [-5.0, 0.0, 5.0]              # noise difficulty (dB)
CUTOFFS = [500.0, 800.0, 1500.0, 3000.0]  # muffling severity (Hz); lower = more muffled
ONSET_SEC = 0.5
NMF_ITERS = 200                         # a touch faster than 300 for a 6x12 sweep

# Six knock/water pairs from distinct source recordings (second three swap roles).
KNOCKS = [esc.REF_KNOCK, esc.TEST_KNOCK] + esc.EXTRA_KNOCKS      # 6 distinct sources
WATERS = [esc.LEARN_WATER, esc.TEST_WATER] + esc.EXTRA_WATERS    # 6 distinct sources
PAIR_IDX = [(0, 1), (2, 3), (4, 5), (1, 0), (3, 2), (5, 4)]

# Locked failure case (worst + reproducible): the reference knock (1-82817) mismatches
# the test knock (1-52290), the reference is aggressively muffled, and the mixture is
# already fairly clean so the mask has little room to help.
FAILURE_PAIR = 5          # PAIR_IDX[5] = (5, 4)
FAILURE_SNR = 5.0
FAILURE_CUTOFF = 500.0


def build_pairs():
    """Load + trim each clip once, then assemble (ref_knock, test_knock, learn_water,
    test_water) tuples. Returns a list of six such tuples."""
    knocks = [esc.trim_transient(sep.load_wav(os.path.join(esc.DATA_ROOT, f))) for f in KNOCKS]
    waters = [esc.take_water(sep.load_wav(os.path.join(esc.DATA_ROOT, f))) for f in WATERS]
    return [(knocks[a], knocks[b], waters[a], waters[b]) for a, b in PAIR_IDX]


def score_cell(ref_knock, test_knock, learn_water, test_water, snr, cutoff):
    """Return (bandpass_improv, nmf_muffled_improv, nmf_clean_improv) for one setting."""
    ref_muff = sep.lowpass(ref_knock, cutoff)
    target = sep.place_knock_in_track(test_knock, len(test_water), ONSET_SEC)
    mixture = sep.mix_at_snr(target, test_water, snr)
    base = sep.si_sdr(mixture, target)

    rec_bp, _  = sep.bandpass_baseline(mixture, ref_muff)                       # fair baseline
    rec_nm, _  = sep.separate_nmf(mixture, ref_muff,  learn_water, iters=NMF_ITERS)
    rec_nc, _  = sep.separate_nmf(mixture, ref_knock, learn_water, iters=NMF_ITERS)
    return (sep.si_sdr(rec_bp, target) - base,
            sep.si_sdr(rec_nm, target) - base,
            sep.si_sdr(rec_nc, target) - base)


def render_failure(pairs):
    """Render the locked failure case: 3-panel spectrogram + audio. Returns its
    SI-SDR improvement (negative: NMF made the already-clean mixture worse)."""
    ref_knock, test_knock, learn_water, test_water = pairs[FAILURE_PAIR]
    ref_muff = sep.lowpass(ref_knock, FAILURE_CUTOFF)
    target = sep.place_knock_in_track(test_knock, len(test_water), ONSET_SEC)
    mixture = sep.mix_at_snr(target, test_water, FAILURE_SNR)
    rec, _ = sep.separate_nmf(mixture, ref_muff, learn_water, iters=NMF_ITERS)
    imp = sep.si_sdr(rec, target) - sep.si_sdr(mixture, target)

    sep.save_wav(os.path.join(HERE, "failure_mixture.wav"), mixture)
    sep.save_wav(os.path.join(HERE, "failure_target.wav"), target)
    sep.save_wav(os.path.join(HERE, "failure_recovered.wav"), rec)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    panels = [(mixture, "Mixture"), (target, "Isolated knock (truth)"),
              (rec, f"NMF recovery  (fails: {imp:+.1f} dB)")]
    for ax, (sig, title) in zip(axes, panels):
        f, t, Z = sep.stft(sig)
        ax.pcolormesh(t, f, 20 * np.log10(np.abs(Z) + sep.EPS), shading="auto",
                      vmin=-80, vmax=0, cmap="magma")
        ax.set_title(title); ax.set_xlabel("time (s)")
    axes[0].set_ylabel("frequency (Hz)")
    fig.suptitle(f"Failure case: mismatched knock, {FAILURE_CUTOFF:.0f} Hz muffle, "
                 f"{FAILURE_SNR:+.0f} dB SNR (pair {FAILURE_PAIR})")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "failure_case.png"), dpi=130)
    plt.close(fig)
    return imp


def main():
    """Run the SNR x cutoff grid over all pairs, write results_grid.csv, and save every figure."""
    pairs = build_pairs()
    rows = []
    for snr in SNRS:
        for cutoff in CUTOFFS:
            for pid, pr in enumerate(pairs):
                bp, nm, nc = score_cell(*pr, snr, cutoff)
                rows.append(dict(snr=snr, cutoff=cutoff, pair=pid,
                                 bandpass=bp, nmf_muffled=nm, nmf_clean=nc))

    with open(os.path.join(HERE, "results_grid.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["snr", "cutoff", "pair",
                                           "bandpass", "nmf_muffled", "nmf_clean"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    def cell_mean(key, snr, cutoff):
        """Mean of one column over the runs in a single (SNR, cutoff) cell."""
        return float(np.mean([r[key] for r in rows
                              if r["snr"] == snr and r["cutoff"] == cutoff]))

    # ---- Headline heatmap: NMF (muffled) ABSOLUTE improvement, so failures show as red.
    grid = np.array([[cell_mean("nmf_muffled", s, c) for c in CUTOFFS] for s in SNRS])
    vmax = float(np.max(np.abs(grid))) or 1.0
    fig, ax = plt.subplots(figsize=(7.5, 4))
    im = ax.imshow(grid, cmap="RdBu", norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
                   aspect="auto")
    ax.set_xticks(range(len(CUTOFFS))); ax.set_xticklabels([f"{c:.0f}" for c in CUTOFFS])
    ax.set_yticks(range(len(SNRS)));    ax.set_yticklabels([f"{s:+.0f}" for s in SNRS])
    ax.set_xlabel("muffle cutoff (Hz)   <- more muffled    less muffled ->")
    ax.set_ylabel("mixture SNR (dB)")
    ax.set_title("NMF (muffled reference): mean SI-SDR improvement over the mixture (dB)\n"
                 "blue = recovered signal,  red = made it worse")
    for i in range(len(SNRS)):
        for j in range(len(CUTOFFS)):
            ax.text(j, i, f"{grid[i, j]:+.1f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, label="SI-SDR improvement (dB)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "robustness_heatmap.png"), dpi=130)
    plt.close(fig)

    # ---- Reliability: per-run spread of NMF-muffled improvement (hidden by the means).
    data = [[r["nmf_muffled"] for r in rows if r["cutoff"] == c] for c in CUTOFFS]
    pos = list(range(1, len(CUTOFFS) + 1))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.boxplot(data, positions=pos, widths=0.5, showfliers=False)
    for p, vals in zip(pos, data):
        ax.scatter(np.full(len(vals), p) + (rng.random(len(vals)) - 0.5) * 0.25,
                   vals, s=16, alpha=0.6, color="#4C78A8")
    ax.axhline(0, color="#D62728", lw=1, ls="--", label="no improvement over mixture")
    ax.set_xticks(pos); ax.set_xticklabels([f"{c:.0f}" for c in CUTOFFS])
    ax.set_xlabel("muffle cutoff (Hz)"); ax.set_ylabel("SI-SDR improvement (dB)")
    ax.set_title(f"NMF is unreliable: per-run spread ({len(data[0])} runs per cutoff)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(HERE, "spread.png"), dpi=130); plt.close(fig)

    # ---- Cost of muffling: muffled vs clean reference, mean +/- 1 std.
    def mstd(key, c):
        """(mean, std) of one column over all runs at a single muffle cutoff."""
        v = [r[key] for r in rows if r["cutoff"] == c]
        return float(np.mean(v)), float(np.std(v))
    mm = [mstd("nmf_muffled", c) for c in CUTOFFS]
    cc = [mstd("nmf_clean", c) for c in CUTOFFS]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.errorbar(CUTOFFS, [m for m, _ in mm], yerr=[s for _, s in mm], fmt="o-",
                capsize=4, label="NMF, muffled reference")
    ax.errorbar(CUTOFFS, [m for m, _ in cc], yerr=[s for _, s in cc], fmt="s--",
                capsize=4, label="NMF, clean reference (upper bound)")
    ax.axhline(0, color="#D62728", lw=1, ls=":")
    ax.set_xlabel("muffle cutoff (Hz)"); ax.set_ylabel("SI-SDR improvement (dB)")
    ax.set_title("Cost of muffling the reference (mean +/- 1 std over SNR and pairs)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(HERE, "muffling_effect.png"), dpi=130); plt.close(fig)

    # ---- Locked failure case: spectrograms + audio for the worst reproducible setting.
    fail_imp = render_failure(pairs)
    print(f"locked failure case: pair {FAILURE_PAIR}, {FAILURE_CUTOFF:.0f} Hz, "
          f"{FAILURE_SNR:+.0f} dB  ->  NMF improvement {fail_imp:+.2f} dB\n")

    # Printed summary.
    print(f"{len(pairs)} pairs x {len(SNRS)} SNR x {len(CUTOFFS)} cutoff = {len(rows)} runs\n")
    print(f"{'cutoff':>7}{'bandpass':>11}{'NMF muff':>11}{'NMF clean':>11}{'NMF-filter':>12}")
    print("-" * 52)
    for c in CUTOFFS:
        bp = np.mean([r["bandpass"] for r in rows if r["cutoff"] == c])
        nm = np.mean([r["nmf_muffled"] for r in rows if r["cutoff"] == c])
        nc = np.mean([r["nmf_clean"] for r in rows if r["cutoff"] == c])
        print(f"{c:>7.0f}{bp:>+11.2f}{nm:>+11.2f}{nc:>+11.2f}{nm-bp:>+12.2f}")
    print("\nSaved: results_grid.csv, robustness_heatmap.png, spread.png, "
          "muffling_effect.png, failure_case.png, failure_*.wav")


if __name__ == "__main__":
    main()
