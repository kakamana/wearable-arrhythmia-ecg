# Evaluation Plan — Wearable Arrhythmia ECG

> **Non-clinical disclaimer.** Research demonstration on synthetic data, not for diagnostic / clinical use.

## 1. Held-out test set
20% stratified holdout (stratified on AFib label).

## 2. Primary scorecard
| Label | Precision | Recall | F1 | AUROC | ECE |
|-------|-----------|--------|----|-------|-----|
| normal | – | – | – | – | – |
| AFib | – | – | – | – | – |
| PVC | – | – | – | – | – |
| bradycardia | – | – | – | – | – |
| tachycardia | – | – | – | – | – |
| AV-block | – | – | – | – | – |

## 3. Calibration
Per-class reliability + Brier decomposition. Acceptable if avg ECE < 0.10.

## 4. Per-class threshold optimisation
Sweep threshold on validation fold; persist optimal F1 thresholds.

## 5. Confusion-style multi-label coverage
- Per-label TP / FP / FN counts at chosen threshold.
- Pairwise label co-occurrence in true vs predicted.

## 6. Robustness
- Add 5% Gaussian baseline-wander noise -> measure macro-F1 decay.
- Resample to 50 Hz -> measure decay.
- Inject 1% impulsive artefact -> measure decay.

## 7. Deployment readiness checklist
- [ ] Macro-F1 >= 0.65
- [ ] AFib AUROC >= 0.88
- [ ] PVC recall >= 0.70
- [ ] avg ECE < 0.10
- [ ] alerts fire only above per-class threshold
- [ ] Disclaimer in API, UI banner, README, model card
