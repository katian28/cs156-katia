"""
Milestone 0: one test clip, end to end.

Run:  python run_milestone0.py

Produces, in this folder:
  - the headline SI-SDR table (printed + results_milestone0.csv)
  - audio artifacts in audio/  (mixture, ground-truth target, three recoveries)
  - learning_curve.png       (NMF convergence -> "characterising learning")
  - performance_spectrograms.png  (mixture vs truth vs recovery -> "final performance")

Uses synthetic stand-in audio so the pipeline is proven before real recordings
are collected. To use real recordings, drop these four files in audio/ and set
USE_REAL = True:  ref_knock.wav, test_knock.wav, water_dict.wav, test_water.wav
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import separation as sep

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "audio")
os.makedirs(AUDIO, exist_ok=True)

AUDIO_SOURCE = "synthetic"  # "synthetic" | "esc50" (real public clips) | "files" (your own .wav)
MUFFLE_CUTOFF_HZ = 1500.0   # reference knock low-passed above this to "muffle" it
SNR_DB = 0.0                # knock vs water power in the test mixture
ONSET_SEC = 0.5             # where the test knock lands in the water clip


def get_audio():
    """Return (ref_knock_clean, test_knock, water_dict, test_water)."""
    if AUDIO_SOURCE == "esc50":
        import esc50_loader                      # real knock + water from public ESC-50
        return esc50_loader.get_esc50_audio()
    if AUDIO_SOURCE == "files":                  # your own recordings in audio/
        return (sep.load_wav(f"{AUDIO}/ref_knock.wav"),
                sep.load_wav(f"{AUDIO}/test_knock.wav"),
                sep.load_wav(f"{AUDIO}/water_dict.wav"),
                sep.load_wav(f"{AUDIO}/test_water.wav"))
    # synthetic stand-ins: different seeds -> genuinely different knock/water instances
    return (sep.synthesize_knock(seed=1),
            sep.synthesize_knock(seed=2),
            sep.synthesize_water(seed=10),
            sep.synthesize_water(seed=11))


def main():
    """Run the single end-to-end example and save audio, the SI-SDR table, and figures."""
    ref_knock_clean, test_knock, water_dict, test_water = get_audio()
    ref_knock_muffled = sep.lowpass(ref_knock_clean, MUFFLE_CUTOFF_HZ)

    # Build the fixed test mixture and its ground-truth isolated knock.
    total_len = len(test_water)
    target = sep.place_knock_in_track(test_knock, total_len, ONSET_SEC)
    mixture = sep.mix_at_snr(target, test_water, SNR_DB)

    # Three conditions on the SAME mixture.
    rec_base, base_info = sep.bandpass_baseline(mixture, ref_knock_clean)
    rec_clean, clean_info = sep.separate_nmf(mixture, ref_knock_clean, water_dict)
    rec_muff, _ = sep.separate_nmf(mixture, ref_knock_muffled, water_dict)

    # SI-SDR improvement over the raw mixture.
    base_mix = sep.si_sdr(mixture, target)
    rows = []
    for name, rec in [("band-pass baseline", rec_base),
                      ("NMF, clean reference", rec_clean),
                      ("NMF, muffled reference", rec_muff)]:
        out = sep.si_sdr(rec, target)
        rows.append((name, out, out - base_mix))

    # Save audio artifacts (for listening + MLDevelopment reuse).
    sep.save_wav(f"{AUDIO}/mixture.wav", mixture)
    sep.save_wav(f"{AUDIO}/target.wav", target)
    sep.save_wav(f"{AUDIO}/recovered_baseline.wav", rec_base)
    sep.save_wav(f"{AUDIO}/recovered_nmf_clean.wav", rec_clean)
    sep.save_wav(f"{AUDIO}/recovered_nmf_muffled.wav", rec_muff)

    # Headline table.
    print(f"\nTest mixture: SNR {SNR_DB:+.0f} dB | raw mixture SI-SDR vs truth: {base_mix:+.2f} dB")
    print(f"Baseline band-pass chosen from reference: "
          f"{base_info['band_hz'][0]:.0f}-{base_info['band_hz'][1]:.0f} Hz\n")
    print(f"{'Condition':<26}{'SI-SDR (dB)':>13}{'Improvement (dB)':>18}")
    print("-" * 57)
    for name, out, imp in rows:
        print(f"{name:<26}{out:>13.2f}{imp:>+18.2f}")
    print()

    with open(f"{HERE}/results_milestone0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "si_sdr_db", "improvement_db"])
        for name, out, imp in rows:
            w.writerow([name, f"{out:.2f}", f"{imp:.2f}"])

    # Learning figure: NMF KL-divergence convergence for the clean knock dictionary.
    plt.figure(figsize=(6, 4))
    plt.plot(clean_info["knock_loss"])
    plt.xlabel("NMF iteration")
    plt.ylabel("KL divergence  D(V || W H)")
    plt.title("Learning the clean knock dictionary (NMF convergence)")
    plt.tight_layout()
    plt.savefig(f"{HERE}/learning_curve.png", dpi=130)
    plt.close()

    # Performance figure: mixture vs ground truth vs NMF(clean) recovery.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, sig, title in [(axes[0], mixture, "Mixture (knock + water)"),
                           (axes[1], target, "Ground-truth knock"),
                           (axes[2], rec_clean, "Recovered (NMF, clean ref)")]:
        f, t, Z = sep.stft(sig)
        ax.pcolormesh(t, f, 20 * np.log10(np.abs(Z) + sep.EPS), shading="auto",
                      vmin=-80, vmax=0, cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("frequency (Hz)")
    plt.tight_layout()
    plt.savefig(f"{HERE}/performance_spectrograms.png", dpi=130)
    plt.close()

    print("Saved: audio/*.wav, results_milestone0.csv, learning_curve.png, "
          "performance_spectrograms.png")


if __name__ == "__main__":
    main()
