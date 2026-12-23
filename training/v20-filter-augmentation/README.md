# PeakNet v20 — zero-phase filter augmentation ablation

Research candidate, 25 November 2026. The user reports v19 B-1009 is visually comparable to the frozen v18 on live MAX30102. That is qualitative, not quantitative evidence of noninferiority. This study tests whether training-time filtering improves robustness **on unchanged unfiltered deployment inputs**. No topology, decoder, Noodle2, activation scale or firmware changes. No YOLO regression. Keep v18 and v19 intact.

## Run on the laptop

```bash
python -m pip install -r requirements.txt  # only if needed
bash run_all.sh
bash native_check.sh start_v19 runs_v20/*/export
zip -r PeakNet_v20_results.zip runs_v20 filter_audit/summary.json filter_audit/landmark_audit.csv
```

`run_all.sh` regenerates the augmentation bank and audit, runs both unit tests and trains twelve candidates. `filter_audit/bank.npz` is generated locally (not shipped); it is not needed in the results ZIP. Use `python filter_augment.py` to build it separately. Single run: `python train_filter.py --arm c --seed 1007`. Smoke: `python train_filter.py --arm d --seed 1007 --epochs 1 --steps 1 --out smoke`. Custom `--out` runs should be summarized separately; default summary reads `runs_v20`. `train.py` is retained unchanged as historical v19 support and provides the loader, model, loss and evaluator; **use `train_filter.py` for v20**. `README_V19.md` preserves provenance of the original training files.

## Paired controlled study

All twelve runs begin with the same v19 B-1009 QAT weights (`start_v19/best.pt` extracted from the user results, original exported header identical to the user's downloaded v19 header). Seeds 1007, 1008, 1009 measure stochastic fine-tuning variability, not independent pretraining or participant count. For each seed, the four arms see exactly the same original window indices and Gaussian-noise draws; a separate seeded augmentation RNG chooses whether to replace each window with a filtered version. The original domain mixture is fixed at 18 synthetic, 6 real MAX30102, 8 PPG-BP per 32-window batch. Continue QAT for 10 epochs, 48 steps per epoch, AdamW LR 1e-5, weight decay 1e-4. Keep fixed activation scales, original Gaussian noise std 0.015, weighted masked BCE (1+9y), lambda=0.5 overlap penalty, +/-8-sample proximity. No D loss or overlap loss on PPG-BP. Independent sigmoid logits (not softmax).

| Arm | Nominal unfiltered probability | Nominal filter probability |
|---|---:|---:|
| A | 100% | 0% |
| B | 90% | 10% |
| C | 75% | 25% |
| D | 50% | 50% |

These are probabilities, not exact realized proportions. Each requested variant is selected uniformly among eligible variants; if none qualifies, keep the original. Log requested/applied/fallback and per-domain/per-filter exposure. Unfiltered inputs in all arms still receive the inherited Gaussian augmentation. Augmented variants replace rather than append windows, so training budgets are matched. Filter-type mixture is shared across all filtered arms, subject to the audit and data sampling; the experiment tests dose of the combined filter policy, not efficacy of individual filters.

## Filtering policy

100 Hz, offline only. Finite grid of 12 variants, using SciPy SOS forward/backward filtering and centered Savitzky–Golay smoothing (degree 3). Butterworth design order parameter N=2 per pass, not the effective two-pass order. Forward/backward response is |H|^2, hence zero phase in the interior under ideal conditions, not an exact guarantee that extrema remain fixed. Bandpass N=2 is a fourth-order single-pass realization. Cutoffs below refer to the single-pass design, not a corrected effective -3 dB frequency.

- LPF: 10, 15, 20 Hz.
- HPF: 0.1, 0.3, 0.5 Hz.
- Bandpass: (0.1,10), (0.3,15), (0.5,20) Hz.
- Savitzky–Golay: 5, 7, 9 samples.

Reconstruct the exact 120 synthetic training records from the v19 generator/seed and check every unfiltered window against the old loader. Filter each full 12-second record before windowing. MAX30102: recover only the original 18 training raw-IR records from `SPPG_PeakNet_v2_Training_With_TRAINING_MD.zip` (`data/auto_session.json`); invert, filter full recording, extract 256 samples and normalize. Check reconstruction against the existing CSV. PPG-BP: use only the 127 normalized 100 Hz valid segments from the prior NPZ; filter valid samples (no padding), re-normalize and restore padding; no full pre-resampling waveform is available in this package. Boundary effects may remain, especially for 0.1 Hz HPF on short segments. No validation data enter filter bank. Training masks and heatmaps unchanged.

## Label preservation audit

For each supervised positive S or D heatmap center, find nearest raw and filtered local maxima in +/-8 samples of the label (ties resolved by higher amplitude, then earlier sample). Reject the whole candidate window if a maximum is missing, the raw-to-filtered maximum displacement exceeds 3 samples (30 ms), or the filtered maximum lies more than 5 samples (S) or 8 samples (D) from its label. Also reject degenerate signals or std attenuation below 3% of original. No forced label shifting. No DN-as-D labeling. Auditing only positive centers is a conservative heuristic: neighboring noise maxima may be mistaken for a landmark, heatmaps are not independently adjudicated, and this does not guarantee preservation of shoulders or negative-region morphology. No-label noise-only windows are still negative examples. The original partial PPG-BP S mask remains +/-12 samples intersected with valid samples. Full audit is in `filter_audit/landmark_audit.csv`.

| Domain | Training windows | Candidate variants | Accepted | Windows with >=1 eligible variant |
|---|---:|---:|---:|---:|
| Synthetic | 1800 | 21600 | 14530 | 1732 |
| MAX30102 | 126 | 1512 | 1404 | 126 |
| PPG-BP | 127 | 1524 | 1518 | 127 |

These are **augmentation audit counts**, not detection accuracy, and overlapping windows are not independent. The stricter acceptance on synthetic D examples can bias the realized augmentation mix. Inspect per-filter and per-domain counts before interpretation.

## Selection and evaluation

Only unchanged, unfiltered historical development data enter selection: 600 synthetic windows, 35 MAX30102 windows from five original development recordings, 18 partially annotated PPG-BP windows. Use same v19 normalized multi-domain BCE score relative to v19 B-1009. Keep epoch zero eligible, and for any updated checkpoint each of the four original-domain channel BCEs must be <=1.05 times the smaller of the v18 and v19 B-1009 baseline values. This is a heuristic retention screen, not clinical equivalence. All four arms include the same continued-training control, and all 12 runs should be reported (mean +/- sample SD, paired per-seed deltas against A). Raw validation metrics are those from v19, including noise-only S FP/min, window S/D F1 and reference-conditioned PPG-BP S localization. These are not fully independent continuous test metrics. No test data selected or used for training. Historical development sets have been repeatedly used; independent fresh annotated continuous MAX30102 testing remains necessary. Compare frozen v18, v19 B-1009, and a validation-selected v20 candidate on identical recordings. A separate filtered-input stress evaluation may be conducted later, with no threshold tuning on the test recordings.

## Deployment and verification

Each run exports `export/peaknet_model_flash.h` and its matching `peaknet_golden.h`. Preserve all original firmware behavior. 10,304 parameter bytes, 10,496 activation arena bytes. Replace only the parameter header in a separate firmware copy if independent evaluation justifies it; replace golden header as well for diagnostic mode. The native tests establish integer exactness with the exported Python reference, not model accuracy. The QAT development evaluator remains fake-quantized, not identical to native integer inference. The baseline and one-step 0% and 50% smoke runs completed; both selected epoch zero. Direct/tiled golden tests passed for starting v19 and the exported 50% smoke model (epoch zero, not an improved trained candidate). Dataset, mask, augmentation, padding, paired sampling and rejection tests passed. Full 12-run training and live validation are pending. No production firmware has been modified.
