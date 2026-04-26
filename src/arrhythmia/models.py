"""Train + persist the multi-label arrhythmia classifier."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from . import LABELS
from .features import build_feature_pipeline

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_arrhythmia(
    X: np.ndarray, Y: np.ndarray, params: dict | None = None
) -> Pipeline:
    """Fit OvR LR with isotonic per-class calibration on the feature matrix."""
    params = params or dict(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42,
    )
    base = LogisticRegression(**params)
    pipe = Pipeline(
        steps=[
            ("preproc", build_feature_pipeline()),
            (
                "clf",
                OneVsRestClassifier(
                    CalibratedClassifierCV(estimator=base, method="isotonic", cv=3)
                ),
            ),
        ]
    )
    pipe.fit(X, Y)
    return pipe


def best_thresholds(pipe: Pipeline, X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Per-class optimal F1 threshold."""
    proba = pipe.predict_proba(X)
    out = {}
    for i, lab in enumerate(LABELS):
        if Y[:, i].sum() == 0:
            out[lab] = 0.5
            continue
        prec, rec, thr = precision_recall_curve(Y[:, i], proba[:, i])
        f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
        if len(thr) == 0:
            out[lab] = 0.5
        else:
            best = int(np.argmax(f1[:-1])) if len(f1) > 1 else 0
            out[lab] = float(thr[best])
    return out


def evaluate(
    pipe: Pipeline, X: np.ndarray, Y: np.ndarray, thresholds: dict[str, float] | None = None
) -> dict:
    proba = pipe.predict_proba(X)
    thr = thresholds or {lab: 0.5 for lab in LABELS}
    pred = np.zeros_like(Y)
    per_label = {}
    for i, lab in enumerate(LABELS):
        pred[:, i] = (proba[:, i] >= thr[lab]).astype(int)
        if Y[:, i].sum() == 0:
            per_label[lab] = dict(precision=float("nan"), recall=float("nan"),
                                  f1=float("nan"), auroc=float("nan"),
                                  avg_precision=float("nan"))
            continue
        per_label[lab] = dict(
            precision=float(((pred[:, i] == 1) & (Y[:, i] == 1)).sum()
                            / max((pred[:, i] == 1).sum(), 1)),
            recall=float(((pred[:, i] == 1) & (Y[:, i] == 1)).sum()
                         / max(Y[:, i].sum(), 1)),
            f1=float(f1_score(Y[:, i], pred[:, i], zero_division=0)),
            auroc=float(roc_auc_score(Y[:, i], proba[:, i])),
            avg_precision=float(average_precision_score(Y[:, i], proba[:, i])),
        )
    macro_f1 = float(np.nanmean([per_label[l]["f1"] for l in LABELS]))
    return dict(per_label=per_label, macro_f1=macro_f1, thresholds=thr)


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def save_thresholds(thr: dict[str, float], name: str = "thresholds.json") -> Path:
    path = MODEL_DIR / name
    path.write_text(json.dumps(thr, indent=2))
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def load_thresholds(name: str = "thresholds.json") -> dict[str, float]:
    path = MODEL_DIR / name
    if not path.exists():
        return {lab: 0.5 for lab in LABELS}
    return json.loads(path.read_text())
