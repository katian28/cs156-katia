"""
Interpretation figure -> interpretation.png.

Shows WHAT the model learned, not just how well it scores:
  1. the learned knock dictionary W_knock (frequency patterns of a knock),
  2. the learned water dictionary W_water (broadband patterns of water),
  3. the soft mask on one mixture (where the model decides "keep = knock").
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import separation as sep
import esc50_loader as esc

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = 1500.0


def main():
    """Learn the two dictionaries, build one mixture's soft mask, and save interpretation.png."""
    knocks, waters = esc.load_knock_pool(), esc.load_water_pool()
    ref, test = knocks[0], knocks[1]
    learn_water, test_water = waters[0], waters[1]
    ref_muff = sep.lowpass(ref, CUTOFF)

    # Learn the two dictionaries we want to look at.
    Wk, _, _ = sep.nmf_learn(sep._magnitude_matrix(ref_muff), 8, iters=300, seed=0)
    Ww, _, _ = sep.nmf_learn(sep._magnitude_matrix(learn_water), 16, iters=300, seed=1)

    # Build one mixture and get its soft mask.
    target = sep.place_knock_in_track(test, len(test_water), 0.5)
    mixture = sep.mix_at_snr(target, test_water, -5.0)
    f, t, Zmix = sep.stft(mixture)
    V = np.abs(Zmix)
    W = np.concatenate([Wk, Ww], axis=1)
    H = sep.nmf_transform(V, W, iters=300, seed=2)
    knock_mag = Wk @ H[:8]
    water_mag = Ww @ H[8:]
    mask = knock_mag / (knock_mag + water_mag + sep.EPS)

    # Normalise dictionary columns for display.
    Wk_n = Wk / (Wk.max(axis=0, keepdims=True) + sep.EPS)
    Ww_n = Ww / (Ww.max(axis=0, keepdims=True) + sep.EPS)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].imshow(Wk_n, aspect="auto", origin="lower", cmap="magma",
                   extent=[0, Wk.shape[1], f[0], f[-1]])
    axes[0].set_title("Learned knock dictionary $W_{knock}$")
    axes[0].set_xlabel("dictionary atom"); axes[0].set_ylabel("frequency (Hz)")

    axes[1].imshow(Ww_n, aspect="auto", origin="lower", cmap="magma",
                   extent=[0, Ww.shape[1], f[0], f[-1]])
    axes[1].set_title("Learned water dictionary $W_{water}$")
    axes[1].set_xlabel("dictionary atom")

    im = axes[2].pcolormesh(t, f, mask, shading="auto", cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Soft mask on a mixture (1 = keep as knock)")
    axes[2].set_xlabel("time (s)"); axes[2].set_ylabel("frequency (Hz)")
    fig.colorbar(im, ax=axes[2], label="knock share")

    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "interpretation.png"), dpi=130)
    plt.close(fig)
    print("saved interpretation.png")
    print(f"knock dictionary energy below 1500 Hz: "
          f"{(Wk[f <= 1500].sum() / (Wk.sum() + sep.EPS)) * 100:.0f}%")
    print(f"water dictionary energy below 1500 Hz: "
          f"{(Ww[f <= 1500].sum() / (Ww.sum() + sep.EPS)) * 100:.0f}%")


if __name__ == "__main__":
    main()
