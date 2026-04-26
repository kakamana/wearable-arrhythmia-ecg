"""Wearable arrhythmia detection — synthetic PTB-XL-style demo.

Research demonstration on synthetic data, not for diagnostic / clinical use.
"""

__version__ = "0.1.0"

DISCLAIMER = (
    "Research demonstration on synthetic data, not for diagnostic or clinical use."
)

LABELS = ["normal", "afib", "pvc", "bradycardia", "tachycardia", "av_block"]
SAMPLE_RATE = 100  # Hz
SEGMENT_LEN = 1000  # 10 s
