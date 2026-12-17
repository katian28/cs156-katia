"""
Load real knock and water clips from the public ESC-50 dataset.

ESC-50 (Piczak, 2015, CC BY-NC 3.0): 2000 labelled environmental clips, 5 s each.
We use two classes: `door_wood_knock` and `pouring_water`. The reference knock and
the test knock come from DIFFERENT source recordings, and the learning water and the
test water likewise, so nothing leaks between the example given to the model and the
signal it must recover.

Download the handful of clips this file names with `download_clips.sh` (or any means),
into DATA_ROOT. Only a dozen ~440 KB files are needed, not the full 600 MB dataset.

Drop-in replacement for the synthetic `get_audio()` in run_milestone0.py: returns
(ref_knock_clean, test_knock, water_dict, test_water) as 16 kHz mono float arrays.
"""
from __future__ import annotations
import os
import numpy as np
import separation as sep

# Where the downloaded .wav files live (override with the ESC50_DIR env var).
DATA_ROOT = os.environ.get(
    "ESC50_DIR",
    os.path.expanduser("~/Downloads/esc50_src/audio"),
)

# Fixed test clips (different source recordings -> genuinely different signals).
REF_KNOCK  = "1-101336-A-30.wav"   # reference knock (the example the model is given)
TEST_KNOCK = "2-114254-A-30.wav"   # a DIFFERENT knock, the one hidden in the water
LEARN_WATER = "1-118559-A-17.wav"  # water used only to learn the water dictionary
TEST_WATER  = "1-50625-A-17.wav"   # a DIFFERENT water recording, used in the mixture

# Spares (distinct sources) for the robustness grid over several knock/water pairs.
EXTRA_KNOCKS = ["1-103995-A-30.wav", "1-26188-A-30.wav", "1-52290-A-30.wav", "1-82817-A-30.wav"]
EXTRA_WATERS = ["1-50688-A-17.wav", "1-51433-A-17.wav", "1-61221-A-17.wav", "1-51436-A-17.wav"]

# Larger pools (20 distinct source recordings per class) for the evaluation with
# confidence intervals and for the multi-clip dictionary experiment.
KNOCK_POOL = [
    "1-101336-A-30.wav", "1-103995-A-30.wav", "1-103999-A-30.wav", "1-26188-A-30.wav",
    "1-52290-A-30.wav", "1-81001-A-30.wav", "1-82817-A-30.wav", "2-114254-A-30.wav",
    "2-118624-A-30.wav", "2-118625-A-30.wav", "2-120218-A-30.wav", "2-133889-A-30.wav",
    "2-134915-A-30.wav", "2-140841-A-30.wav", "3-144510-A-30.wav", "3-151089-A-30.wav",
    "3-152594-A-30.wav", "3-154378-A-30.wav", "3-170574-A-30.wav", "3-180147-A-30.wav",
]
WATER_POOL = [
    "1-118559-A-17.wav", "1-50625-A-17.wav", "1-50688-A-17.wav", "1-51433-A-17.wav",
    "1-51436-A-17.wav", "1-61221-A-17.wav", "1-67152-A-17.wav", "1-79220-A-17.wav",
    "2-102414-A-17.wav", "2-126433-A-17.wav", "3-108451-A-17.wav", "3-127874-A-17.wav",
    "3-142349-A-17.wav", "3-145719-A-17.wav", "3-149448-A-17.wav", "3-154439-A-17.wav",
    "3-161500-A-17.wav", "4-168868-A-17.wav", "4-172377-A-17.wav", "4-180453-A-17.wav",
]


def load_knock_pool():
    """Trimmed knock clips (list of arrays), one per distinct source recording."""
    return [trim_transient(_load(f)) for f in KNOCK_POOL]


def load_water_pool():
    """Stationary water segments (list of arrays), one per distinct source recording."""
    return [take_water(_load(f)) for f in WATER_POOL]


def _load(name: str) -> np.ndarray:
    """Load one ESC-50 clip by filename as a 16 kHz mono float array (errors if missing)."""
    path = os.path.join(DATA_ROOT, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing ESC-50 clip: {path}\n"
            f"Download the clips into {DATA_ROOT} (see download_clips.sh)."
        )
    return sep.load_wav(path)   # resamples to 16 kHz, mono, float


def trim_transient(x: np.ndarray, dur: float = 0.3, sr: int = sep.SR) -> np.ndarray:
    """Return the single loudest `dur`-second window: the actual knock inside a clip
    that also holds silence and background. Isolates one clean knock to learn from
    or to mix in, matching the short isolated-knock shape the pipeline expects."""
    n = int(dur * sr)
    if len(x) <= n:
        return x.astype(np.float32)
    energy = np.convolve(x.astype(np.float64) ** 2, np.ones(n), mode="valid")
    start = int(np.argmax(energy))
    seg = x[start:start + n].astype(np.float32)
    return seg / (np.max(np.abs(seg)) + sep.EPS)


def take_water(x: np.ndarray, dur: float = 2.0, start_frac: float = 0.3,
               sr: int = sep.SR) -> np.ndarray:
    """Return a `dur`-second stationary slice of a water recording."""
    n = int(dur * sr)
    if len(x) <= n:
        return x.astype(np.float32)
    start = min(int(start_frac * len(x)), len(x) - n)
    return x[start:start + n].astype(np.float32)


def get_esc50_audio():
    """(ref_knock_clean, test_knock, water_dict, test_water) from fixed ESC-50 clips."""
    ref_knock  = trim_transient(_load(REF_KNOCK))
    test_knock = trim_transient(_load(TEST_KNOCK))
    water_dict = take_water(_load(LEARN_WATER))
    test_water = take_water(_load(TEST_WATER))
    return ref_knock, test_knock, water_dict, test_water
