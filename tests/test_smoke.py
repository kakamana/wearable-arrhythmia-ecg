"""Smoke tests for the arrhythmia detection demo."""
from __future__ import annotations

import math

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def _sin_signal(hz: float = 1.2, n: int = 1000, fs: int = 100) -> list[float]:
    return [math.sin(2 * math.pi * hz * i / fs) for i in range(n)]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "not for diagnostic" in body["disclaimer"].lower()


def test_classify_ecg_returns_six_labels():
    r = client.post("/classify_ecg", json={"signal": _sin_signal()})
    assert r.status_code == 200
    body = r.json()
    assert set(body["arrhythmias"].keys()) == {
        "normal", "afib", "pvc", "bradycardia", "tachycardia", "av_block",
    }
    for v in body["arrhythmias"].values():
        assert 0.0 <= v <= 1.0
    assert body["alerts"]
    assert "not for diagnostic" in body["disclaimer"].lower()


def test_data_recipes_keys():
    from arrhythmia import LABELS

    assert LABELS == ["normal", "afib", "pvc", "bradycardia", "tachycardia", "av_block"]
