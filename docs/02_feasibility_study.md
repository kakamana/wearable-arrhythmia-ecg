# Feasibility Study — Wearable Arrhythmia ECG

> **Non-clinical disclaimer.** Research demonstration on synthetic data, not for diagnostic / clinical use.

## 1. Data feasibility

### Synthetic generator (this repo)
- `src/arrhythmia/data.py::generate_dataset` produces >= 30,000 NPZ files.
- Each file contains a single-channel 10-second ECG signal at 100 Hz (1,000 samples).
- Multi-label per recipe:
  - **normal:** clean P-QRS-T at ~70 bpm.
  - **AFib:** irregularly-irregular RR + suppressed P + fine fibrillatory baseline.
  - **PVC:** wide premature beats inserted at random.
  - **bradycardia:** HR < 50 bpm.
  - **tachycardia:** HR > 110 bpm.
  - **AV-block:** dropped QRS after every k P waves.
- Manifest: `data/processed/manifest.parquet` with file path + per-label binary columns + base-HR.

### Production-track datasets (documented)
| Source | URL | Use |
|--------|-----|-----|
| PTB-XL | https://physionet.org/content/ptb-xl/ | Real labelled 12-lead ECG |
| MIT-BIH | https://physionet.org/content/mitdb/ | Beat-level rhythm annotations |
| Chapman-Shaoxing | https://figshare.com/collections/ChapmanECG | Multi-label arrhythmia |

## 2. Technical feasibility
- **Algorithmic shortlist (notebook):** time-domain (HR, RR-variability, QRS-width estimate) + frequency-domain (FFT band power) features -> sklearn one-vs-rest LogReg per label.
- **Algorithmic shortlist (production):** 1D CNN with attention pooling + multi-label sigmoid head.
- **Compute (notebook):** CPU only, training < 1 min on 30k segments.
- **Serving:** FastAPI single-segment endpoint, signal in (list of floats), per-class probs + alerts out.

## 3. Economic feasibility
| Line item | Monthly |
|-----------|---------|
| 1x small CPU container | ~$8 |
| Storage (NPZ files) | ~$3 |
| **Total** | **~$11** |

## 4. Operational feasibility
- **Retraining:** weekly GH Action regenerates synthetic data + retrains.
- **Monitoring:** per-class precision-recall curves in notebook 04.

## 5. Ethical / legal feasibility
- **No real ECG**: synthetic only.
- **Disclaimer-by-default**.
- **Bias caveats:** synthetic per-arrhythmia recipes are caricature; do not generalise.

## 6. Recommendation
**Go**. Real-data deployment requires PhysioNet credentialing + clinical validation.
