
import numpy as np
import scipy.signal as signal
from scipy.io import wavfile
import math
from blackout import simulate_quantization_reduction  # reused quantization simulation
from Moon_entry import masking



def resample(x, fs_in, fs_out):
    if fs_in == fs_out:
        return np.asarray(x, dtype=float)
    gcd = math.gcd(int(fs_in),int(fs_out))
    return signal.resample_poly(x, int(fs_out) // gcd, int(fs_in) // gcd ) #anti aliasing

def load_audio(path, target_fs=44100):
    fs_in, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = resample(x, target_fs, fs_in)
    return target_fs, x / np.max(np.abs(x))

def fit_duration(x, fs, seconds):
    n = int(round(seconds * fs))
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.zeros(n)
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    return x[:n]

def hann_cosine(n):
    return signal.windows.hann(2*n -1)[:n]

def crossfade_concat(segments, fs, crossfade_s = 0.2):
    out = None
    for seg in segments:
        if isinstance(seg,tuple):
            x,xfs = seg
        else: x, xfs = seg, crossfade_s
        x = np.asarray(x, dtype=float)

        # Fix removing the previous parts of the signal 
        if out is None:
            out = x.copy()
            continue

        n = int(min(fs*xfs, len(out) // 2, len(x) // 2))
        if  n<=0:
            out = np.concatenate([out, x])
            continue

        up = hann_cosine(n)
        out[-n:] = out[-n:] * (1.0 - up) + x[:n] * up
        out = np.concatenate([out, x[n:]])
    return out

def degrade(x, fs, effect_fs, bits):
    y = resample(x, fs, effect_fs) if effect_fs < fs else np.asarray(x, dtype=float)
    if bits is not None and bits < 16:
        y = simulate_quantization_reduction(y, target_bit_depth=bits)
    y = resample(y, effect_fs, fs) if effect_fs < fs else y
    return fit_duration(y, fs, len(x) / fs)  # resample_poly can be off by a sample


DEFAULT_STAGES = [  # (effective sample rate, bit depth)  -> bandwidth = fs / 2
    (8000, 4),
    (11025, 6),
    (16000, 8),
    (22050, 12),
]


def apply_gradual_recovery( x, fs=44100, stages=DEFAULT_STAGES, stage_weights=None, fade_s=0.35, dropouts=14):

    x = np.asarray(x, dtype=float)
    n = len(x)
    versions = [degrade(x, fs, f_eff, b) for f_eff, b in stages] + [x]  # last = clean

    k = len(versions)
    if stage_weights is None:
        stage_weights = [1.0] * (k - 1) + [1.6]
    edges = np.cumsum(stage_weights) / np.sum(stage_weights) * n  # section end samples

    out = versions[0].copy()
    half = int(fade_s * fs / 2)
    for i in range(1, k):
        c = int(edges[i - 1])  # boundary between version i-1 and i
        low, high = max(0, c - half), min(n, c + half)
        step = np.zeros(n)
        step[high:] = 1.0
        step[low:high] = hann_cosine(high - low)
        out += step * (versions[i] - versions[i - 1])

    if dropouts:
        out = out * masking(n, fs, dropouts)[::-1]  #moon entry mask played backwards
    return out

#########(Made by AI to intergrate into main)###########
# main.ipynb imports this for the final export
def master_and_save_stereo(x, path, fs=44100, target_peak=0.9):
    """Remove DC, peak-normalize, duplicate to stereo and write a 16-bit WAV. Returns (N, 2) float array."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x * (target_peak / peak)
    stereo = np.column_stack([x, x])
    wavfile.write(path, fs, (stereo * 32767).astype(np.int16))
    return stereo
############################################################
