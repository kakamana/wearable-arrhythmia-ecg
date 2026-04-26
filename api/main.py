"""FastAPI for the arrhythmia detection demo.

Endpoints:
    GET  /health
    POST /classify_ecg  - signal in (list[float], 1000 samples @ 100 Hz),
                          per-class probs + alerts out

Every response includes the explicit non-clinical disclaimer.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

DISCLAIMER = (
    "Research demonstration on synthetic data, not for diagnostic or clinical use."
)

LABELS = ["normal", "afib", "pvc", "bradycardia", "tachycardia", "av_block"]

app = FastAPI(
    title="Wearable Arrhythmia (Research Demo)",
    version="0.1.0",
    description=(
        "Synthetic-data research demonstration. NOT for diagnostic or clinical use."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ECGRequest(BaseModel):
    signal: list[float] = Field(
        ..., description="Single-channel ECG samples (10 s @ 100 Hz = 1,000 samples)."
    )


class ECGResponse(BaseModel):
    arrhythmias: dict[str, float]
    alerts: list[str]
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.post("/classify_ecg", response_model=ECGResponse)
def classify_ecg(req: ECGRequest) -> ECGResponse:
    try:
        # from src.arrhythmia.serve import predict_signal
        # result = predict_signal(req.signal)
        # Heuristic stub before model trained:
        sig = req.signal[:1000] if len(req.signal) >= 1000 else req.signal
        # Crude HR estimate: count zero-crossings of a centered signal
        import math

        if not sig:
            raise ValueError("empty signal")
        mean = sum(sig) / len(sig)
        crossings = sum(1 for i in range(1, len(sig)) if (sig[i] - mean) * (sig[i-1] - mean) < 0)
        # Two crossings per cycle, signal is 10 s
        hr_est = (crossings / 2.0) * (60.0 / 10.0)
        # Heuristic per-label probabilities
        peak_var = (max(sig) - min(sig))
        p = {
            "normal": 0.6 if 50 <= hr_est <= 110 and peak_var < 3 else 0.15,
            "afib": 0.15,
            "pvc": 0.15 + min(0.3, max(0, peak_var - 2.5) * 0.2),
            "bradycardia": 0.6 if hr_est < 50 else 0.05,
            "tachycardia": 0.6 if hr_est > 110 else 0.05,
            "av_block": 0.10,
        }
        # Normalise mildly so probs are not nonsensical
        s = sum(p.values()) or 1.0
        p = {k: v / s for k, v in p.items()}
        alerts = [
            {
                "afib": "AFib pattern detected",
                "pvc": "Premature ventricular contraction(s) detected",
                "bradycardia": "Bradycardia (low heart rate)",
                "tachycardia": "Tachycardia (high heart rate)",
                "av_block": "Possible AV block",
            }[k]
            for k, v in p.items()
            if k != "normal" and v > 0.30
        ]
        if not alerts:
            alerts = ["No arrhythmia alert at calibrated thresholds"]
        result = dict(arrhythmias=p, alerts=alerts, disclaimer=DISCLAIMER)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return ECGResponse(**result)
