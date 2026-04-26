# Data Card — Wearable Arrhythmia ECG (synthetic)

> **Non-clinical disclaimer.** Research demonstration on synthetic data, not for diagnostic / clinical use.

## Dataset composition

| Layer | Source | Size |
|-------|--------|------|
| Segments | `src/arrhythmia/data.py` | >= 30,000 NPZ files |
| Manifest | same | >= 30,000 rows |

## Segment format
- `.npz` file per segment, key `signal` -> `np.float32` array of length 1,000 (10 s @ 100 Hz, single channel).
- Path: `data/processed/segments/<label_set>/seg_<i>.npz`.

## Manifest schema

| Column | Type | Description |
|--------|------|-------------|
| segment_id | str | unique synthetic id |
| file_path | str | relative path to NPZ |
| base_hr | float | base heart rate used during generation |
| normal | int | 0/1 multi-label |
| afib | int | 0/1 |
| pvc | int | 0/1 |
| bradycardia | int | 0/1 |
| tachycardia | int | 0/1 |
| av_block | int | 0/1 |

## Multi-label distribution (target)
- normal: ~35%
- afib: ~18%
- pvc: ~22%
- bradycardia: ~12%
- tachycardia: ~15%
- av_block: ~10%

(Multi-label: a segment can have several labels.)

## Known limitations
- Synthetic waveforms are caricature; QRS morphology is simplified.
- No baseline wander, no muscle artefact (optional in the generator).
- Single channel; real PTB-XL is 12-lead.

## PII
None.

## Splits
Train 60% / val 20% / test 20%, stratified on AFib.

## Reproducing
```bash
python -m arrhythmia.data
```
Deterministic seed = 42.

## Licensing
Synthetic generator code — MIT.
