# Business Requirements — Wearable Arrhythmia Detection

> **Non-clinical disclaimer.** Research demonstration on synthetic data, not for diagnostic / clinical use.

## 1. Problem Statement
Wearable + Holter ECG devices generate millions of short ECG segments per day. Cardiologists need an **on-device or back-end multi-label arrhythmia detector** that flags AFib, PVCs, bradycardia, tachycardia, and AV-block — separately, because patients can present multiple co-occurring rhythms. Public benchmarks (PTB-XL, MIT-BIH, Chapman-Shaoxing) provide labelled segments, but real signals carry strong PHI risk.

This portfolio project demonstrates the pipeline shape on **synthetic 10-second ECG segments at 100 Hz** — no real recordings.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Cardiologist (advisor) | Reliable AFib + PVC alerting | high recall on AFib + PVC |
| Wearable product team | Per-class probability + alerts | sub-200 ms inference, JSON contract |
| Privacy officer | No PHI | synthetic only |
| ML engineer | Reusable feature pipeline | one fit + per-class predict |

## 3. Business Objectives
1. **Macro-F1 >= 0.65** across the 6 labels.
2. **AFib AUROC >= 0.88**.
3. **PVC recall >= 0.70**.
4. Per-segment **alerts list** (one per arrhythmia above its calibrated threshold) in the API.
5. **Disclaimer-by-default**.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Macro-F1 | mean F1 across 6 labels | >= 0.65 | 0.34 |
| AFib AUROC | binary AFib vs others | >= 0.88 | 0.65 |
| PVC recall | recall on PVC label | >= 0.70 | 0.30 |
| Avg ECE | mean per-class ECE | < 0.10 | 0.18 |
| p95 latency (CPU) | per-segment scoring | < 200 ms | n/a |

## 5. Scope
**In scope:** synthetic 10-second ECG segments at 100 Hz, multi-label OvR LR notebook track, FastAPI single-segment endpoint, Next.js signal viewer with per-class probabilities + alert badges.
**Out of scope:** beat-level annotation, multi-lead 12-lead processing, real-time streaming.

## 6. Constraints & Assumptions
- **No real ECG data**.
- **CPU only**.
- **Disclaimer-by-default**.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Misuse for clinical alerting | High | Critical | Disclaimer everywhere |
| Synthetic-to-real gap | High | Medium | Frame as research demo |
| Multi-label correlation handled incorrectly | Medium | Medium | Per-class OvR + per-class threshold |
| False alarms on artefacts | Medium | High | Document low-fidelity nature in model card |

## 8. Timeline
- Week 1 — synthetic generator + EDA
- Week 2 — feature pipeline + OvR LR
- Week 3 — calibration + alert thresholds
- Week 4 — UI + model card
