# PeakNet v19 — multi-domain continued QAT (research experiment)

Frozen v18 remains the reference. No changes to the deployed firmware, topology, Noodle2 kernels, activation scales, or the decoder. No YOLO or interval regression. This package is for training and development evaluation, not clinical use.

## Run

```sh
python -m pip install -r requirements.txt  # if dependencies are missing
python test_core.py
bash run_all.sh
# Optional native integer golden tests on all exported candidates (g++ required):
bash native_check.sh baseline runs_v19/*/export
zip -r PeakNet_v19_results.zip runs_v19
```

One run: `python train.py --arm b --seed 1007`. Short smoke run: use `--epochs 1 --steps 1 --out smoke`, not `runs_v19`. Default `run_all.sh` executes nine runs. Run from the extracted directory. The output directory contains best checkpoints, epoch histories, summary JSON, exported INT8 headers, exact Python integer golden vectors and manifests. `summarize.py` reports mean and sample SD across the three seeds. Native testing is separate from training; the exactness check validates implementation, not physiological accuracy.

## Data and provenance

* `baseline/peaknet_negative_qat.pt`, manifest, training metrics and header: recovered from `SPPG_PeakNet_v2_Training_With_TRAINING_MD.zip` (the original `real_finetuned`, not `real_finetuned_v2_candidate`). Header matches `SPPG_Frozen_RealFineTune_v17_2026-11-16.zip` exactly. `v18_weights.pt` is a sanitized copy containing unchanged tensors and activation scales cast to Python floats, without legacy NumPy metrics that can fail PyTorch weights-only loading.
* Original generator (`negative_training_data.py`, `ppg_synth.py`): exactly the prior generator sources. Generate 1,800 train windows (120 records, seed 1007) and 600 historical development windows (40 records, seed 92926). Generator labels are constructed landmarks, not clinical adjudications.
* Original real `real_256_windows_reviewed.csv`: 126 windows from the same 18 training recordings; 35 windows from the same five historical holdouts. Historical holdouts now serve as **development** data; they are not independent prospective tests. Real S labels are mostly pseudo-labels and D supervision is masked when uncertain. Recordings are not necessarily independent subjects. No extra MAX30102 records from later PeakPairNet experiments are added.
* PPG-BP train/val NPZ copied from `PeakPairNet_v2.0_Hybrid_FP32.zip`: 127/18 subject windows, respectively. Input is already normalized and resampled to 100 Hz. Only S is supervised, within +/-12 samples intersected with valid positions. D and DN are distinct; DN is ignored. Unannotated locations are not negatives. Local masks are a conservative annotation assumption. PPG-BP test data are excluded. The prior PeakPairNet tests are not used for training or selection; some of those MAX30102 recordings were previously used by v18, so they cannot be treated as independent v18 tests.

## Protocol

Seeds 1007,1008,1009; all start from identical v18 weights. N=3 measures stochastic training variability, not three independently pretrained models or subjects. Each run uses 10 epochs x 48 steps x 32 windows, AdamW LR 1e-5, weight decay 1e-4, original 0.015 additive normalized noise, original fake quantization with fixed scales. Draws are without replacement within a batch and may repeat across batches. The approximate original synthetic/real ratio is 3:1 rather than reproducing the original epoch sampling schedule exactly.

| Arm | Synthetic | Real MAX30102 | PPG-BP |
|---|---:|---:|---:|
| A | 24 | 8 | 0 |
| B | 18 | 6 | 8 |
| C | 12 | 4 | 16 |

Loss: weighted independent BCE (1+9y), mean over supervised positions per window-channel, then equal mean over supervised window-channels; reproduces original loss on fully supervised channels. PPG-BP local S supervision is normalized by its own mask, so the batch ratios are **not** ratios of individual supervised samples. Original 0.5 overlap penalty is applied only on supervised D positions, with +/-8 sample S proximity. Shared backbone updates can still affect D even when its direct loss is masked.

Epoch zero is eligible. Select minimum equal-domain mean of normalized development BCE ratios (mean S/D for synthetic and real, S only for PPG-BP), subject to each original-domain S and D BCE being no more than 5% above v18. This 5% heuristic is predeclared for this experiment, not a physiological noninferiority margin or guarantee of real-world improvement. No thresholds tuned. Report all seeds and epoch-zero selections; do not use test results to pick the winner.

Development metrics use the original fake-quantized PyTorch model (not bit-exact Noodle2 logits). Window-level event metrics use positions 96:224, logit >= 0, same-class separation 35 samples, within-window D guard +/-8, matching tolerance S +/-5, D +/-10. These metrics are diagnostic: overlapping windows, partial real annotation, and no cross-window guard make them not equivalent to continuous firmware performance. Synthetic noise-only FP/min is per scored-window exposure. PPG-BP recovery searches near the annotated S only, so it is not global precision or F1. Independent fully annotated continuous MAX30102 recordings and native/on-device evaluation are needed before promoting a candidate.

## Verification performed before packaging

Dataset counts, masked gradients, topology and matching tests passed. One optimization step and one epoch of development evaluation/export completed for each arm (A seed1008, B seed1007, C seed1009). Native Noodle2 direct/tiled golden tests passed for the baseline and each smoke export; 10,304 parameter bytes and 10,496-byte arena. Smoke runs do not constitute training results. Full nine-run experiment and physical device tests have not been performed.
