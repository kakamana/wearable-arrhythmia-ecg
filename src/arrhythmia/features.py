"""Feature extraction for ECG segments.

Time domain: HR + RR mean/std/RMSSD + irregular-RR fraction + QRS-width estimate.
Frequency domain: log-power in 5 bands.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import SAMPLE_RATE

FEATURE_NAMES = [
    "hr_bpm",
    "rr_mean",
    "rr_std",
    "rmssd",
    "irreg_rr_frac",
    "qrs_width_est",
    "fft_log_vlf",
    "fft_log_lf",
    "fft_log_hf",
    "fft_log_cardiac",
    "fft_lf_hf_ratio",
]


def _bandpass(sig: np.ndarray, low: float = 0.5, high: float = 30.0) -> np.ndarray:
    nyq = SAMPLE_RATE / 2
    b, a = butter(N=4, Wn=[low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, sig)


def detect_r_peaks(sig: np.ndarray) -> np.ndarray:
    bp = _bandpass(sig)
    # Minimum distance between R peaks: 250 ms => 25 samples at 100 Hz
    height = np.std(bp) * 1.2
    peaks, _ = find_peaks(bp, distance=25, height=height)
    return peaks


def time_domain_features(sig: np.ndarray) -> dict:
    peaks = detect_r_peaks(sig)
    n = len(peaks)
    if n < 2:
        return dict(
            hr_bpm=0.0, rr_mean=0.0, rr_std=0.0, rmssd=0.0, irreg_rr_frac=0.0,
            qrs_width_est=0.0,
        )
    rr = np.diff(peaks) / SAMPLE_RATE  # seconds
    rr_mean = float(rr.mean())
    rr_std = float(rr.std())
    hr_bpm = 60.0 / rr_mean if rr_mean > 0 else 0.0
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) >= 2 else 0.0
    if len(rr) >= 2:
        irreg = np.abs(np.diff(rr)) / rr_mean
        irreg_rr_frac = float((irreg > 0.20).mean())
    else:
        irreg_rr_frac = 0.0
    # QRS width estimate: mean width-at-half-max of windows around peaks
    bp = _bandpass(sig)
    widths = []
    for p in peaks:
        lo = max(0, p - 12)
        hi = min(len(bp), p + 12)
        window = bp[lo:hi]
        if len(window) < 5:
            continue
        peak_val = window.max()
        half = peak_val * 0.5
        above = window > half
        widths.append(int(above.sum()))
    qrs_width_est = float(np.mean(widths)) if widths else 0.0
    return dict(
        hr_bpm=hr_bpm,
        rr_mean=rr_mean,
        rr_std=rr_std,
        rmssd=rmssd,
        irreg_rr_frac=irreg_rr_frac,
        qrs_width_est=qrs_width_est,
    )


def freq_domain_features(sig: np.ndarray) -> dict:
    fft = np.fft.rfft(sig - sig.mean())
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SAMPLE_RATE)
    power = np.abs(fft) ** 2
    bands = {
        "vlf": (0.04, 0.15),
        "lf": (0.15, 0.40),
        "hf": (0.40, 4.0),
        "cardiac": (4.0, 40.0),
    }
    out = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        p = float(power[mask].sum()) if mask.any() else 0.0
        out[f"fft_log_{name}"] = float(np.log1p(p))
    lf = out["fft_log_lf"]
    hf = out["fft_log_hf"]
    out["fft_lf_hf_ratio"] = float(lf - hf)  # log-space ratio
    return out


def featurize_one(sig: np.ndarray) -> dict:
    feats = {}
    feats.update(time_domain_features(sig))
    feats.update(freq_domain_features(sig))
    return feats


def featurize_many(signals: np.ndarray) -> np.ndarray:
    rows = []
    for s in signals:
        f = featurize_one(s)
        rows.append([f[name] for name in FEATURE_NAMES])
    return np.array(rows, dtype=np.float32)


def build_feature_pipeline() -> Pipeline:
    """Standardiser pipeline for the feature matrix."""
    return Pipeline(steps=[("scaler", StandardScaler())])
