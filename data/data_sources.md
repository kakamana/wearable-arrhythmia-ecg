# Data Sources — Wearable Arrhythmia ECG

> **Non-clinical disclaimer.** Research demonstration on synthetic data, not for diagnostic / clinical use.

## Primary (this repo)
| # | Source | Path | License |
|---|--------|------|---------|
| 1 | Synthetic ECG segments (NPZ) | `data/processed/segments/` | MIT |
| 2 | Manifest | `data/processed/manifest.parquet` | MIT |

## Secondary (referenced; not downloaded)
| Source | URL | Use |
|--------|-----|-----|
| PTB-XL | https://physionet.org/content/ptb-xl/ | Real 12-lead ECG benchmark |
| MIT-BIH | https://physionet.org/content/mitdb/ | Beat-level annotations |
| Chapman-Shaoxing | https://figshare.com/collections/ChapmanECG | Multi-label arrhythmia |
| WaveForm Database (WFDB) | https://wfdb.io/ | Toolkit for ECG I/O |

## How to (re)build
```bash
python -m arrhythmia.data
```
