"""Shared front-end for Stage 1 (MFCC) and Stage 2 (log-Mel).

Both stages use ONE log-Mel tensor of shape [50, 64] computed from the same
1.632 s segment. Stage 1 applies the 64->40 DCT on top of it; Stage 2 uses it directly.
Any change here changes both stages and requires retraining.
"""
import numpy as np
from mfcc_reference import PureNumpyMFCC

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
N_MFCC = 40
N_FRAMES = 50
FMIN, FMAX = 0.0, 8000.0
TARGET_SAMPLES = N_FFT + (N_FRAMES - 1) * HOP_LENGTH   # 26112 = 1.632 s
SEARCH_STEP = 2000

_engine = PureNumpyMFCC(
    sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
    n_mels=N_MELS, n_mfcc=N_MFCC, fmin=FMIN, fmax=FMAX, expected_frames=N_FRAMES,
)
DCT_BASIS = _engine.dct_basis  # shape (40, 64), exported for firmware


def select_segment(wav):
    """Return a TARGET_SAMPLES-long segment with the highest energy (sliding window)."""
    if len(wav) <= TARGET_SAMPLES:
        return wav
    best_start, best_energy = 0, -1.0
    for start in range(0, len(wav) - TARGET_SAMPLES + 1, SEARCH_STEP):
        seg = wav[start:start + TARGET_SAMPLES]
        energy = float(np.sum(seg * seg))
        if energy > best_energy:
            best_energy, best_start = energy, start
    return wav[best_start:best_start + TARGET_SAMPLES]


def fix_length(wav):
    """Centre-pad or truncate to exactly TARGET_SAMPLES."""
    if len(wav) < TARGET_SAMPLES:
        pad = TARGET_SAMPLES - len(wav)
        wav = np.pad(wav, (pad // 2, pad - pad // 2), mode="constant")
    else:
        wav = wav[:TARGET_SAMPLES]
    return wav.astype(np.float32)


def preprocess_wave(wav):
    """Raw mono PCM at 16 kHz -> fixed 26112-sample segment."""
    return fix_length(select_segment(np.asarray(wav, dtype=np.float32)))


def logmel(wav_fixed):
    """Fixed-length PCM -> log-Mel [50, 64]."""
    assert len(wav_fixed) == TARGET_SAMPLES, f"expected {TARGET_SAMPLES} samples"
    lm = _engine.process_logmel(wav_fixed)
    assert lm.shape == (N_FRAMES, N_MELS), lm.shape
    return lm.astype(np.float32)


def mfcc_from_logmel(lm):
    """Log-Mel [50, 64] -> MFCC [40, 50] (Stage 1 input layout)."""
    return (lm @ DCT_BASIS.T).T.astype(np.float32)
