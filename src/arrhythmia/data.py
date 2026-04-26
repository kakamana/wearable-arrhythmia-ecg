"""Synthetic ECG segment generator (10 s @ 100 Hz, single channel).

Writes:
  data/processed/segments/<label_set>/seg_<i>.npz
  data/processed/manifest.parquet

Research demo only - NOT real ECG data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import LABELS, SAMPLE_RATE, SEGMENT_LEN

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"
SEG_DIR = PROCESSED / "segments"

N_DEFAULT = 32_000  # > 30,000


def _qrs_complex(width: int = 8, amplitude: float = 1.0) -> np.ndarray:
    """A crude P-QRS-T complex template, length ~ 50 samples."""
    t = np.arange(50)
    # P wave
    p = 0.15 * np.exp(-((t - 8) ** 2) / 6.0)
    # QRS spike
    q = -0.2 * np.exp(-((t - 22) ** 2) / 1.5)
    r = amplitude * np.exp(-((t - 25) ** 2) / (width * 0.3))
    s = -0.25 * np.exp(-((t - 28) ** 2) / 1.5)
    # T wave
    tw = 0.25 * np.exp(-((t - 40) ** 2) / 12.0)
    return p + q + r + s + tw


def _gen_normal(rng: np.random.Generator, base_hr: float) -> np.ndarray:
    """Generate a clean ECG at base_hr bpm."""
    sig = np.zeros(SEGMENT_LEN, dtype=np.float32)
    rr = 60.0 / base_hr  # seconds
    rr_samples = int(rr * SAMPLE_RATE)
    pos = 20
    qrs = _qrs_complex()
    while pos + len(qrs) < SEGMENT_LEN:
        amp = 1.0 + rng.normal(0, 0.05)
        sig[pos : pos + len(qrs)] += qrs * amp
        pos += rr_samples + int(rng.normal(0, rr_samples * 0.02))
    sig += rng.normal(0, 0.02, size=SEGMENT_LEN).astype(np.float32)
    return sig


def _gen_afib(rng: np.random.Generator, base_hr: float) -> np.ndarray:
    """Irregularly-irregular RR + suppressed P + fibrillatory baseline."""
    sig = np.zeros(SEGMENT_LEN, dtype=np.float32)
    rr_target = 60.0 / base_hr
    pos = 20
    qrs = _qrs_complex()
    # Suppress the P portion
    qrs_no_p = qrs.copy()
    qrs_no_p[:15] *= 0.3
    while pos + len(qrs_no_p) < SEGMENT_LEN:
        amp = 1.0 + rng.normal(0, 0.08)
        sig[pos : pos + len(qrs_no_p)] += qrs_no_p * amp
        # Heavy RR irregularity
        jitter = rng.normal(0, rr_target * 0.25)
        pos += int((rr_target + jitter) * SAMPLE_RATE)
    # Fibrillatory baseline
    f = 6 + rng.uniform(-1, 1)
    t_arr = np.arange(SEGMENT_LEN) / SAMPLE_RATE
    sig += (0.1 * np.sin(2 * np.pi * f * t_arr)).astype(np.float32)
    sig += rng.normal(0, 0.04, size=SEGMENT_LEN).astype(np.float32)
    return sig


def _gen_pvc_overlay(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Insert wide premature beats at random positions."""
    out = sig.copy()
    n_pvc = int(rng.integers(2, 6))
    wide_qrs = _qrs_complex(width=20, amplitude=1.6)
    for _ in range(n_pvc):
        pos = int(rng.integers(60, SEGMENT_LEN - len(wide_qrs)))
        out[pos : pos + len(wide_qrs)] += wide_qrs
    return out


def _gen_av_block(rng: np.random.Generator, base_hr: float) -> np.ndarray:
    """Drop a QRS after every 3 P waves (Mobitz II-like)."""
    sig = np.zeros(SEGMENT_LEN, dtype=np.float32)
    rr_samples = int((60.0 / base_hr) * SAMPLE_RATE)
    qrs = _qrs_complex()
    pos = 20
    beat = 0
    while pos + len(qrs) < SEGMENT_LEN:
        if beat % 3 == 2:
            # Only the P portion appears
            sig[pos : pos + 15] += qrs[:15]
        else:
            sig[pos : pos + len(qrs)] += qrs * (1.0 + rng.normal(0, 0.05))
        pos += rr_samples
        beat += 1
    sig += rng.normal(0, 0.02, size=SEGMENT_LEN).astype(np.float32)
    return sig


def generate_one(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Generate one segment with random label set."""
    # Pick base_hr first
    bucket = rng.choice(["brady", "normal", "tachy"], p=[0.20, 0.55, 0.25])
    if bucket == "brady":
        base_hr = float(rng.uniform(38, 50))
        bradycardia = 1
        tachycardia = 0
    elif bucket == "tachy":
        base_hr = float(rng.uniform(110, 165))
        bradycardia = 0
        tachycardia = 1
    else:
        base_hr = float(rng.uniform(58, 95))
        bradycardia = 0
        tachycardia = 0

    # AV-block: 10% chance
    is_av = bool(rng.random() < 0.10)
    if is_av:
        sig = _gen_av_block(rng, base_hr)
        afib = 0
        # AV-block typically slows; force bradycardia label off if rate above 50
    else:
        is_afib = bool(rng.random() < 0.18)
        if is_afib:
            sig = _gen_afib(rng, base_hr)
            afib = 1
        else:
            sig = _gen_normal(rng, base_hr)
            afib = 0

    # PVC overlay: 22% chance, independent of others
    pvc = 0
    if rng.random() < 0.22:
        sig = _gen_pvc_overlay(sig, rng)
        pvc = 1

    av_block = int(is_av)
    # 'normal' label is ON only if no other arrhythmia present
    abnormal_any = afib or pvc or bradycardia or tachycardia or av_block
    normal = int(not abnormal_any)

    meta = dict(
        base_hr=float(base_hr),
        normal=normal,
        afib=afib,
        pvc=pvc,
        bradycardia=bradycardia,
        tachycardia=tachycardia,
        av_block=av_block,
    )
    return sig.astype(np.float32), meta


def generate_dataset(n: int = N_DEFAULT, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    SEG_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(n):
        sig, meta = generate_one(rng)
        active = [lab for lab in LABELS if meta[lab] == 1]
        bucket = "_".join(active) if active else "unlabeled"
        bucket = bucket.replace("/", "_")
        out_dir = SEG_DIR / bucket
        out_dir.mkdir(parents=True, exist_ok=True)
        rel = f"segments/{bucket}/seg_{i:06d}.npz"
        np.savez_compressed(PROCESSED / rel, signal=sig)
        meta["segment_id"] = f"E{i:07d}"
        meta["file_path"] = rel
        rows.append(meta)

    df = pd.DataFrame(rows)
    df = df[["segment_id", "file_path", "base_hr"] + LABELS]
    df.to_parquet(PROCESSED / "manifest.parquet", index=False)
    return df


def load_manifest() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "manifest.parquet")


def load_signal(rel_path: str) -> np.ndarray:
    return np.load(PROCESSED / rel_path)["signal"]


if __name__ == "__main__":
    df = generate_dataset()
    print(
        f"wrote {len(df):,} segments -> data/processed/segments/ + manifest.parquet\n"
        f"label rates:\n{df[LABELS].mean().round(3).to_string()}"
    )
