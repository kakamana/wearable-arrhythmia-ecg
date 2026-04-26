"""Inference wrapper for the arrhythmia demo."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import DISCLAIMER, LABELS, SEGMENT_LEN, models
from .features import featurize_one


ALERT_TEMPLATES = {
    "afib": "AFib pattern detected",
    "pvc": "Premature ventricular contraction(s) detected",
    "bradycardia": "Bradycardia (low heart rate)",
    "tachycardia": "Tachycardia (high heart rate)",
    "av_block": "Possible AV block",
}


@lru_cache(maxsize=1)
def _load() -> dict:
    return dict(
        clf=models.load("ecg_clf.pkl"),
        thresholds=models.load_thresholds(),
    )


def predict_signal(signal: list[float] | np.ndarray) -> dict:
    sig = np.asarray(signal, dtype=np.float32)
    if len(sig) != SEGMENT_LEN:
        # Pad / trim to SEGMENT_LEN
        if len(sig) > SEGMENT_LEN:
            sig = sig[:SEGMENT_LEN]
        else:
            sig = np.pad(sig, (0, SEGMENT_LEN - len(sig)), mode="constant")
    art = _load()
    feats = featurize_one(sig)
    from .features import FEATURE_NAMES
    X = np.array([[feats[n] for n in FEATURE_NAMES]], dtype=np.float32)
    proba = art["clf"].predict_proba(X)[0]
    arrhythmias = {lab: float(p) for lab, p in zip(LABELS, proba)}
    thr = art["thresholds"]
    alerts = [
        ALERT_TEMPLATES.get(lab, lab)
        for lab, p in arrhythmias.items()
        if lab != "normal" and p >= thr.get(lab, 0.5)
    ]
    if not alerts:
        alerts = ["No arrhythmia alert at calibrated thresholds"]
    return dict(
        arrhythmias=arrhythmias,
        alerts=alerts,
        disclaimer=DISCLAIMER,
    )
