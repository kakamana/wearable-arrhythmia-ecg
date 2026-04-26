# Methodology — Wearable Arrhythmia ECG

> **Non-clinical disclaimer.** Research demonstration on synthetic data, not for diagnostic / clinical use.

The pipeline answers two questions per 10-second ECG segment:
1. **Which arrhythmia labels apply?** — multi-label classifier (6 binary heads).
2. **What alerts should fire?** — per-class calibrated threshold.

---

## 1. Time-domain features
- **HR** (beats per minute) — from R-peak detection (`scipy.signal.find_peaks` on a band-passed signal).
- **RR mean / std / RMSSD** — heart-rate variability summary.
- **QRS width estimate** — full-width-half-maximum of the average detected R-peak window.
- **% irregular RR** — fraction of consecutive RR intervals that differ by > 20%.

## 2. Frequency-domain features
For a signal $x \in \mathbb{R}^{1000}$ sampled at $f_s = 100$ Hz, the FFT power $P(f) = |\mathcal{F}\{x\}(f)|^2$ is binned into:
- **Very low frequency (VLF):** 0.04 - 0.15 Hz
- **Low frequency (LF):** 0.15 - 0.40 Hz
- **High frequency (HF):** 0.40 - 4.0 Hz
- **Cardiac band:** 4 - 40 Hz
- **LF/HF ratio**

Per-band log-power forms 5 features.

## 3. Classifier
- **Notebook track:** `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` over the 9-feature vector. Per-class isotonic calibration via `CalibratedClassifierCV`.
- **Production track:** 1D CNN (3 conv blocks + attention pooling + multi-label sigmoid head). Class imbalance handled via per-class focal loss.

## 4. Per-class thresholds
Default decision threshold = 0.5; per-class thresholds chosen to maximise F1 on the validation fold and stored in `models/thresholds.json`.

## 5. Cross-validation
5-fold stratified by the AFib label (the rarest synthetic class) so each fold has positives.

## 6. Evaluation metrics
| Aspect | Primary | Secondary |
|--------|---------|-----------|
| Multi-label head | macro-F1 | per-class precision/recall |
| AFib | AUROC | AvgPrecision |
| PVC | recall | F1 |
| Calibration | per-class ECE | per-class Brier |

## 7. References
- Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data 2020.
- Moody & Mark, *MIT-BIH Arrhythmia Database*, IEEE EMB 2001.
- Hannun et al., *Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network*, Nature Medicine 2019.
- Acharya et al., *Heart Rate Variability: A Review*, Med. Biol. Eng. Comput. 2006.
