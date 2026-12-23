# SPPG v15 — Cross-class S/D overlap loss (research experiment)

This package **re-trains on the exact original v15 negative-aware synthetic dataset generator**, not on the subsequent shoulder-shape v16 dataset. It starts from the **same `assets/peaknet_ppg.pt`** checkpoint, uses the same four waveform types and the same train/validation record seeds. No real PPG recordings are used for labels.

## What changed

Only the PyTorch training objective adds a nearby S/D exclusion term:

```python
ps = torch.sigmoid(logits[:, 0:1, :])
pd = torch.sigmoid(logits[:, 1:2, :])
near_s = F.max_pool1d(ps, 17, stride=1, padding=8)
overlap = (pd * near_s * (1 - target[:, 1:2, :])).mean()
loss = weighted_bce + overlap_lambda * overlap
```

The 17-sample window excludes D activations within ±8 samples (80 ms at 100 Hz) of a strong S activation. D positive targets are exempted from the overlap loss in proportion to their Gaussian target value. **The model is never forced to output D, or to maximize S–D separation.** Other loss, AdamW rates, data, architecture, QAT and export settings stay at v15 defaults.

**Limitations:** v15's D labels identify the center of a simulator Gaussian component, not necessarily a true secondary local maximum. Penalizing S/D overlap on such synthetic targets can conflict with genuine signal structure. These candidate models are not real-data validated.

## Models

- `v15_reference/include/` — original deployed v15 model, all parameters and golden vectors; **verified exact byte match to v15 firmware**.
- `ablation/lambda_000/` — independently retrained with `lambda=0`; **byte-for-byte identical to original v15 header**.
- `include/` — new candidate **lambda=0.20** (moderate), with `.pt`, Noodle2 INT8 headers, Q31 quantization and vectors.
- `ablation/lambda_050/` — new candidate **lambda=0.50**, same exports.

All models use six convolutional layers represented as 1×K Conv2D nodes in Noodle2. Parameters remain **10,304 B**, graph activation arena **10,496 B**. Noodle2's INT8 golden tests pass for both new models (direct and 4×4 tiled).

## Training (Python 3.10+, numpy, scipy, torch)

```bash
python -m pip install -r requirements.txt
python tools/train_overlap.py --overlap-lambda 0.20 --guard 8 --output include
python tools/train_overlap.py --overlap-lambda 0.50 --guard 8 --output ablation/lambda_050
python tools/train_overlap.py --overlap-lambda 0 --guard 8 --output ablation/lambda_000
make test all
```

The original implementation is archived as `tools/train_v15_original.py`. Both variants follow the original v15 FP32 (six epochs) → QAT (six epochs) schedule, with the fixed train seed 1007 and validation seed 92926. The exported dataset fingerprints are recorded in training metrics.

## Offline INT8 evaluation (same waveforms for all three models)

```bash
make all
python tools/evaluate_overlap.py \
  --subjects 4 --seconds 10 --bpms 45,60,75,90,105,120 \
  --out results_repeat
```

For exploratory **unlabeled** recordings (do not interpret detection counts as accuracy):

```bash
python tools/evaluate_overlap.py --real-csv-dir /path/to/recorded_csvs \
  --subjects 4 --seconds 10 --bpms 45,60,75,90,105,120 --out results_with_real
```

Read `RESULTS.md` and `results_full/summary.csv` for the completed comparison on 168 synthetic + 10 real recordings. We recommend **keeping the original v15 firmware in use**, not flashing a new model based only on these results.
