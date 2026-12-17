"""
Knock-from-water source separation: core pipeline.

One question: can we recover a door knock mixed into running water when the only
reference example of the knock is muffled (high frequencies removed)?

Three conditions, all evaluated on the SAME fixed test mixture with the SAME
metric (SI-SDR improvement over the raw mixture):
  1. band-pass baseline  (filter band chosen from the CLEAN reference knock)
  2. supervised NMF, CLEAN reference knock dictionary
  3. supervised NMF, MUFFLED reference knock dictionary (clean ref, low-passed)

Only the knock dictionary changes between conditions 2 and 3; the water
dictionary, the test mixture, and the baseline are held fixed.

Audio I/O uses scipy only (no librosa), so the pipeline runs on the repo's
existing environment. The synthesize_* functions produce clearly-labelled
STAND-IN audio so the pipeline can be proven end-to-end before real knock and
water recordings are collected; real recordings drop in via load_wav().
"""

from __future__ import annotations
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 16_000          # sample rate (Hz); 16 kHz is plenty for knocks + water
N_FFT = 1024         # STFT window length (samples) -> 64 ms at 16 kHz
HOP = 256            # STFT hop (samples) -> 75% overlap
EPS = 1e-9


# --------------------------------------------------------------------------- #
# Audio I/O
# --------------------------------------------------------------------------- #
def load_wav(path: str, sr: int = SR) -> np.ndarray:
    """Load a WAV as mono float32 in [-1, 1]. Resamples to `sr` if needed."""
    file_sr, data = wavfile.read(path)
    data = data.astype(np.float32)
    if data.ndim == 2:                       # stereo -> mono
        data = data.mean(axis=1)
    if np.issubdtype(np.int16, data.dtype) or data.max() > 1.5:
        data = data / 32768.0                # int16 -> float
    if file_sr != sr:                        # resample by polyphase filtering
        data = signal.resample_poly(data, sr, file_sr)
    return data.astype(np.float32)


def save_wav(path: str, x: np.ndarray, sr: int = SR) -> None:
    """Save a float waveform to 16-bit PCM WAV, peak-normalised to avoid clipping."""
    peak = np.max(np.abs(x)) + EPS
    pcm = np.clip(x / peak * 0.98, -1.0, 1.0)
    wavfile.write(path, sr, (pcm * 32767).astype(np.int16))


# --------------------------------------------------------------------------- #
# Stand-in audio (placeholders until real recordings are collected)
# --------------------------------------------------------------------------- #
def synthesize_knock(seed: int, sr: int = SR, duration: float = 0.18) -> np.ndarray:
    """A single knock: a fast-attack, fast-decay burst of a few damped low/mid
    partials plus a broadband onset click. `seed` varies the partials so the
    reference knock and the test knock are genuinely different recordings."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    # three damped partials in the "thock" range, jittered per seed
    partials = rng.uniform(120, 700, size=3)
    decays = rng.uniform(35, 70, size=3)      # larger = faster decay
    knock = sum(np.sin(2 * np.pi * f * t) * np.exp(-d * t) for f, d in zip(partials, decays))
    # broadband onset click (the high-frequency "tap"), decays very fast
    click = rng.standard_normal(n) * np.exp(-180.0 * t)
    knock = knock + 0.6 * click
    knock = knock / (np.max(np.abs(knock)) + EPS)
    return knock.astype(np.float32)


def synthesize_water(seed: int, sr: int = SR, duration: float = 2.0) -> np.ndarray:
    """Running water: fairly stationary broadband noise, shaped to emphasise
    mid/high frequencies (where a faucet hiss sits)."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    noise = rng.standard_normal(n)
    sos = signal.butter(4, [500, 7000], btype="bandpass", fs=sr, output="sos")
    water = signal.sosfilt(sos, noise)
    water = water / (np.max(np.abs(water)) + EPS)
    return water.astype(np.float32)


def lowpass(x: np.ndarray, cutoff_hz: float, sr: int = SR, order: int = 6) -> np.ndarray:
    """Low-pass filter: the 'muffling' operation. Removes energy above cutoff,
    modelling (to first order) a knock heard through a closed door."""
    sos = signal.butter(order, cutoff_hz, btype="lowpass", fs=sr, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


# --------------------------------------------------------------------------- #
# Mixing with a known ground truth
# --------------------------------------------------------------------------- #
def place_knock_in_track(knock: np.ndarray, total_len: int, onset_sec: float,
                         sr: int = SR) -> np.ndarray:
    """Return a silent track of length `total_len` with `knock` placed at `onset_sec`.
    This is the ground-truth isolated-knock signal used to score separation."""
    track = np.zeros(total_len, dtype=np.float32)
    start = int(onset_sec * sr)
    end = min(start + len(knock), total_len)
    track[start:end] = knock[: end - start]
    return track


def mix_at_snr(knock_track: np.ndarray, water: np.ndarray, snr_db: float) -> np.ndarray:
    """Add water to the knock track at a target SNR (knock power vs water power,
    measured over the whole clip). Returns the mixture; the knock_track is the
    ground truth it should be compared against."""
    w = water[: len(knock_track)].copy()
    p_knock = np.mean(knock_track ** 2) + EPS
    p_water = np.mean(w ** 2) + EPS
    target_p_water = p_knock / (10 ** (snr_db / 10))
    w *= np.sqrt(target_p_water / p_water)
    return (knock_track + w).astype(np.float32)


# --------------------------------------------------------------------------- #
# STFT helpers
# --------------------------------------------------------------------------- #
def stft(x: np.ndarray, sr: int = SR):
    """Short-time Fourier transform. Returns (freqs, times, complex spectrogram).
    Uses scipy defaults (zero boundary, padded) so the transform is invertible."""
    f, t, Z = signal.stft(x, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP)
    return f, t, Z


def istft(Z: np.ndarray, length: int, sr: int = SR) -> np.ndarray:
    """Inverse STFT, truncated/padded to `length` samples."""
    _, x = signal.istft(Z, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP)
    if len(x) < length:
        x = np.pad(x, (0, length - len(x)))
    return x[:length].astype(np.float32)


# --------------------------------------------------------------------------- #
# NMF (KL-divergence multiplicative updates, Lee & Seung 2001)
# --------------------------------------------------------------------------- #
def nmf_learn(V: np.ndarray, n_components: int, iters: int = 300, seed: int = 0):
    """Learn a dictionary W (F x k) and activations H (k x T) from a magnitude
    spectrogram V (F x T) by minimising the generalised KL divergence
    D(V || W H) with multiplicative updates. Returns (W, H, loss_history)."""
    rng = np.random.default_rng(seed)
    F, T = V.shape
    W = rng.random((F, n_components)) + EPS
    H = rng.random((n_components, T)) + EPS
    ones = np.ones_like(V)
    loss = []
    for _ in range(iters):
        WH = W @ H + EPS
        H *= (W.T @ (V / WH)) / (W.T @ ones + EPS)
        WH = W @ H + EPS
        W *= ((V / WH) @ H.T) / (ones @ H.T + EPS)
        WH = W @ H + EPS
        loss.append(float(np.sum(V * np.log((V + EPS) / WH) - V + WH)))
    return W, H, loss


def nmf_transform(V: np.ndarray, W: np.ndarray, iters: int = 300, seed: int = 0):
    """Solve only the activations H for a FIXED dictionary W (KL divergence).
    Used to explain a mixture with pre-learned knock + water dictionaries."""
    rng = np.random.default_rng(seed)
    H = rng.random((W.shape[1], V.shape[1])) + EPS
    ones = np.ones_like(V)
    for _ in range(iters):
        WH = W @ H + EPS
        H *= (W.T @ (V / WH)) / (W.T @ ones + EPS)
    return H


# --------------------------------------------------------------------------- #
# Separation methods
# --------------------------------------------------------------------------- #
def _magnitude_matrix(x, sr: int = SR) -> np.ndarray:
    """Magnitude spectrogram of one clip, or of several clips concatenated in time
    when `x` is a list (used to learn a dictionary from more than one example)."""
    if isinstance(x, (list, tuple)):
        return np.concatenate([np.abs(stft(xi, sr)[2]) for xi in x], axis=1)
    return np.abs(stft(x, sr)[2])


def separate_nmf(mixture: np.ndarray, ref_knock, water_dict: np.ndarray,
                 k_knock: int = 8, k_water: int = 16, iters: int = 300,
                 sr: int = SR, seed: int = 0):
    """Supervised NMF separation.

    1. Learn a knock dictionary W_knock from the reference knock spectrogram.
    2. Learn a water dictionary W_water from a SEPARATE water recording.
    3. Fix [W_knock | W_water] and solve the mixture's activations H.
    4. Build a soft (Wiener-style) mask from the knock part and apply it to the
       complex mixture STFT, then invert.
    Returns (recovered_waveform, extras) where extras holds the learning history.
    """
    # ref_knock may be one clip or a list of clips (multi-clip dictionary).
    Wk, _, loss_k = nmf_learn(_magnitude_matrix(ref_knock, sr), k_knock, iters, seed)
    Ww, _, _ = nmf_learn(_magnitude_matrix(water_dict, sr), k_water, iters, seed + 1)

    _, _, Zmix = stft(mixture, sr)
    Vmix = np.abs(Zmix)
    W = np.concatenate([Wk, Ww], axis=1)
    H = nmf_transform(Vmix, W, iters, seed + 2)

    knock_mag = Wk @ H[:k_knock]
    water_mag = Ww @ H[k_knock:]
    mask = knock_mag / (knock_mag + water_mag + EPS)      # soft mask in [0, 1]
    recovered = istft(mask * Zmix, length=len(mixture), sr=sr)
    return recovered, {"knock_loss": loss_k, "W_knock": Wk, "mask": mask}


def bandpass_baseline(mixture: np.ndarray, ref_knock: np.ndarray, sr: int = SR,
                      lo_pct: float = 10.0, hi_pct: float = 90.0):
    """Simple baseline: band-pass the mixture to the band that holds the bulk of
    the CLEAN reference knock's energy. The band is chosen from the REFERENCE,
    never from the test clip, so it is a fair, fixed baseline."""
    f, _, Zref = stft(ref_knock, sr)
    psd = (np.abs(Zref) ** 2).sum(axis=1)
    cumulative = np.cumsum(psd) / (psd.sum() + EPS)
    lo = f[np.searchsorted(cumulative, lo_pct / 100.0)]
    hi = f[min(np.searchsorted(cumulative, hi_pct / 100.0), len(f) - 1)]
    lo = max(lo, 20.0)
    hi = min(hi, sr / 2 - 100.0)
    if hi <= lo:
        hi = min(lo + 200.0, sr / 2 - 100.0)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    # zero-phase (forward-backward) filtering so SI-SDR is not penalised by the
    # group delay a causal filter would introduce.
    recovered = signal.sosfiltfilt(sos, mixture).astype(np.float32)
    return recovered, {"band_hz": (float(lo), float(hi))}


def separate_pca(mixture: np.ndarray, ref_knock, water_dict: np.ndarray,
                 k_knock: int = 8, k_water: int = 16, sr: int = SR):
    """Baseline that mirrors separate_nmf but uses a class-covered PCA/SVD basis
    instead of a non-negative dictionary.

    We learn a linear subspace for the knock and for the water (top singular vectors
    of each magnitude spectrogram), unmix the mixture magnitude by least squares, and
    build the same soft mask. The key difference: PCA coefficients can be NEGATIVE, so
    patterns may cancel, which is unphysical for magnitude energy. Comparing this to
    NMF isolates the effect of the non-negativity constraint.
    """
    def basis(x, k):
        """Top-k left singular vectors (PCA directions) of the clip's magnitude spectrogram."""
        V = _magnitude_matrix(x, sr)               # F x T
        U, _, _ = np.linalg.svd(V, full_matrices=False)
        return U[:, :min(k, U.shape[1])]           # top-k left singular vectors (F x k)

    Uk, Uw = basis(ref_knock, k_knock), basis(water_dict, k_water)
    _, _, Zmix = stft(mixture, sr)
    V = np.abs(Zmix)
    U = np.concatenate([Uk, Uw], axis=1)
    C = np.linalg.pinv(U) @ V                       # least-squares coefficients (may be < 0)
    knock_mag = np.abs(Uk @ C[:Uk.shape[1]])        # abs: magnitudes cannot be negative
    water_mag = np.abs(Uw @ C[Uk.shape[1]:])
    mask = knock_mag / (knock_mag + water_mag + EPS)
    recovered = istft(mask * Zmix, length=len(mixture), sr=sr)
    return recovered, {"U_knock": Uk}


# --------------------------------------------------------------------------- #
# Metric
# --------------------------------------------------------------------------- #
def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio (dB). Higher is better.
    Projects the estimate onto the reference, so a constant gain does not matter."""
    n = min(len(estimate), len(reference))
    est, ref = estimate[:n], reference[:n]
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + EPS)
    target = alpha * ref
    noise = est - target
    return float(10 * np.log10((np.sum(target ** 2) + EPS) / (np.sum(noise ** 2) + EPS)))
