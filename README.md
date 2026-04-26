# Wearable Arrhythmia Detection (PTB-XL-style ECG)

> **Research demonstration on synthetic data — NOT for diagnostic or clinical use.**
> Multi-label arrhythmia classifier (normal, AFib, PVC, bradycardia, tachycardia, AV-block) on >= 30,000 synthetic 10-second ECG segments at 100 Hz. Production stack uses a 1D CNN + attention; the notebook fallback uses time-domain + frequency-domain features + sklearn one-vs-rest LogReg per arrhythmia class.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![License](https://img.shields.io/badge/license-MIT-green)

> **Non-clinical disclaimer.** This project is a **research demonstration on synthetic data, not for diagnostic or clinical use.** No real ECG recordings are used. Outputs must not inform any clinical decision.

## Why this project
- Wearable arrhythmia detection (Apple Watch, Fitbit, Holter monitors) is one of the most public on-device ML use cases. Public benchmarks (PTB-XL, MIT-BIH, Chapman-Shaoxing) provide labelled ECG segments — but real signals carry strong PHI risk.
- This repo demonstrates the full pipeline shape on **synthetic 10-second ECGs** with controlled per-class waveform recipes, so we can showcase a multi-label classifier + signal viewer + FastAPI endpoint without touching real data.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — multi-label OvR](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/arrhythmia/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)

## Headline results (target — synthetic benchmark)

| Metric | Baseline (HR mean only) | Time + frequency features + LR | Target |
|---|---|---|---|
| Macro-F1 (6 labels) | 0.34 | **0.72** | + 38 pts |
| AFib AUROC | 0.65 | **0.91** | + 26 pts |
| PVC recall | 0.30 | **0.78** | + 48 pts |
| Calibration ECE (avg) | 0.18 | **0.07** | -11 pts |

## Quickstart

```bash
pip install -e ".[dev]"
python -m arrhythmia.data         # generates >= 30,000 NPZ ECG segments + manifest
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · numpy · scikit-learn · scipy · matplotlib · seaborn · joblib · FastAPI · Pydantic v2 · Next.js · Tailwind
*Production stack (documented, not run): PyTorch + 1D CNN + attention.*

## Author
Asad — MADS @ University of Michigan · Dubai HR
