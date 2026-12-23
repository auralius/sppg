# SPPG — training archive guide

The historical document below describes v19. The complete v20 scripts and all twelve runs have now been recovered in training/v20-filter-augmentation/. See training/README.md for the experiment index. The verified supplied model is v20 B-1009 (10% filter augmentation), not the previously documented D-1009 (50%). D-1009 remains a preserved candidate. This is not a new training run.

---

# SPPG PeakNet — Data Annotation, Training, and INT8 Export

**Last updated:** 25 November 2026.

**Status:** The frozen SPPG v18 model remains the reference firmware. The historical 27-recording v2 experiment is retained for reproducibility (Sections 1–11). **PeakNet v19 is the current multi-domain training experiment** (Sections 12–19). All nine v19 runs have completed; the validation-selected B-1009 parameter header has been tried on the ESP32, with qualitatively similar live performance to v18 as reported by the developer. Independent continuous-detection testing is still pending. This is not a clinically validated physiological landmark detector.

**Research direction:** *PeakNet: A Lightweight Anchor-Free Dense Temporal Landmark Detection Network for Embedded Photoplethysmography* (proposed paper title). PeakNet performs dense sample-level landmark detection, not interval or bounding-box regression. The separate YOLO-SPPG/PeakPairNet experiments are archived; their architecture and weights are not part of v19. The same six-layer PeakNet, preprocessing, temporal decoder and Noodle2 implementation are retained.

**How to read this document:** Sections 1–5 explain the original acquisition, annotation and window export; Sections 6–11 record the earlier v2 experiment and its limitations; Sections 12–19 describe the new v19 protocol, results, deployment and next evaluation. The historical v2 dataset (27 recordings) must not be confused with the original 23-recording dataset actually used in v19.

## 1. The essential distinction: annotation filtering vs. NN input

The MAX30102 raw ADC recordings have **two separate processing branches**:

```text
MAX30102 (100 Hz; original RED and IR ADC samples)
     |
     +--- ANNOTATION / HUMAN REVIEW (offline)
     |       raw IR
     |         -> invert polarity
     |         -> zero-phase Butterworth bandpass (0.45–12 Hz)
     |         -> 9-sample, degree-3 Savitzky–Golay smoothing
     |         -> precomputed waveform embedded in review.html
     |         -> manually review S, DN, D at ORIGINAL sample indices
     |         -> manual_review_v2.json
     |
     +--- NEURAL-NETWORK INPUT (training and embedded inference)
             raw IR
               -> invert polarity
               -> per-256-sample-window z-score
               -> fixed-scale signed INT8 quantization at deployment
               -> 6-layer PeakNet -> S and D logits

             The reviewed sample indices from the first branch
             supervise the corresponding RAW-IR training windows.
```

**Neither the annotation Butterworth filter nor the Savitzky–Golay smoother is applied to the input tensors used for PeakNet training or live inference.** The ESP32's causal LCD HPF/LPF is a third, separate display path and is likewise **not** part of default PeakNet preprocessing.

## 2. Raw data acquisition

The MAX30102 recordings are 100 Hz, 10-second captures, each containing 1,001 contiguous indexed samples (`sample_idx = 0..1000`) of **raw RED and IR ADC counts**. A typical CSV contains:

```csv
# sensor=MAX30102 channels=RED+IR raw_adc=1
# fs_hz=100 pulse_width_us=411 led_amplitude=0x1F fifo_average=1 adc_range_na=8192
# display=IR hpf=1 hpf_hz=0.500 lpf=1 lpf_hz=20.000
# capture_seconds=10 samples=1001 fifo_bursts_ge4=0
# read_elapsed_us is the ESP32 FIFO read time, NOT a hardware ADC timestamp
sample_idx,nominal_time_ms,read_elapsed_us,red,ir
```

The `display=... hpf=... lpf=...` line describes **LCD configuration**, not preprocessing of the saved ADC values. `nominal_time_ms` follows the nominal 100 Hz rate; `read_elapsed_us` is a software FIFO-read timing field, **not** the sensor's ADC timestamp.

Source: `data/PPG00_original.zip`, `data/PPG0030.CSV`–`data/PPG0033.CSV`; input checks in `tools/auto_label.py`.

## 3. Offline annotation waveform: exactly which filters?

**Script:** `tools/auto_label.py` (run during annotation-dataset generation, **before** opening `review.html`). The implementation is:

```python
from scipy.signal import butter, sosfiltfilt, savgol_filter

FS = 100
sos = butter(2, (0.45, 12.0), btype='bandpass', fs=FS, output='sos')

# ir = original, unfiltered IR ADC samples
waveform = -sosfiltfilt(sos, ir)
waveform = savgol_filter(waveform, 9, 3, mode='interp')
```

- **Butterworth:** 0.45–12 Hz bandpass, SciPy design parameter `N=2`. For a bandpass, that corresponds to a **fourth-order causal filter realization** before forward–backward filtering; it should not be described as a simple second-order HPF plus second-order LPF in series. `sosfiltfilt` applies the filter in both directions, giving **zero net phase** and a **squared magnitude response**.
- **Savitzky–Golay:** nine samples (90 ms window at 100 Hz), polynomial degree 3, centered for interior samples. It smooths the display without introducing a **fixed** interior sample delay; the boundary uses polynomial interpolation (`mode='interp'`).
- **Polarity:** the leading minus sign makes the optical minima appear as upward peaks in the review waveform.
- **Storage:** `auto_session.json` stores the original `red[]` and `ir[]` arrays alongside the **precomputed** `waveform[]`. The HTML displays `waveform[]`; the browser does not recalculate these filters on every redraw.

**Time alignment:** The review tool saves the mouse-selected location as the **original sample index**. No fixed group-delay offset is subtracted because the offline filter is zero-phase, and the symmetric Savitzky–Golay smoother has no fixed interior delay. This **does not prove exact sample-for-sample equivalence** between extrema in filtered and raw signals: filtering may shift local extrema through magnitude reshaping and may create edge artifacts. Annotator uncertainty and this possible morphology-dependent shift should be disclosed in the paper.

## 4. Landmark proposal and manual review

`tools/auto_label.py` proposes systolic locations on the *annotation waveform* via SciPy `find_peaks`:

```python
prominence = max(75.0, 0.30 * float(np.std(waveform)))
s, _ = find_peaks(waveform, distance=52, prominence=prominence)
```

S suggestions are **algorithmic pseudo-labels** unless explicitly corrected/reviewed. Candidate dicrotic notches (`DN?`) and secondary peaks (`D?`) are **tentative**, not ground truth. The reviewer uses `review.html` / `review_v2.html` to record or modify S, DN, and D sample indices and classify secondary morphology as `distinct`, `shoulder`, `absent`, or `unreviewed`/`uncertain`.

The separate JSON export, `data/manual_review_v2.json`, is the durable record of manual decisions. It preserves the original 23 recording IDs and beat IDs; the v2 annotation tool adds only PPG0030–PPG0033. Manual review of a filtered display does **not** mean filtered data was used as a network input.

**Label policy:** A `shoulder` is **not** a positive D-event target; `absent` is also a reviewed negative. An **unreviewed D** is masked out of the D loss rather than treated as absent. **DN is annotated for analysis but is not a trained output** in this two-class model.

## 5. Exporting the actual network input and training targets

**Script:** `tools/export_reviewed_training.py`.

Each recording yields **seven** overlapping, 256-sample windows with starts:

```python
WINDOW = 256
STARTS = (0, 128, 256, 384, 512, 640, 745)
```

The input for each window is computed from the *raw IR ADC array*, with no Butterworth or Savitzky–Golay call:

```python
ir = np.asarray(record['ir'], dtype=float)
vals = -(ir[start:start + 256])
vals = (vals - vals.mean()) / max(float(vals.std()), 1e-6)
```

Thus for sample `n` in a window:

$$
 x[n] = \frac{-r_{\rm IR}[n] - \mu(-r_{\rm IR})}
               {\max(\sigma(-r_{\rm IR}), 10^{-6})}
$$

The S and D targets are **Gaussian heatmaps**, centered at the reviewed/provisional source sample index **minus `start`**. For real records the heatmap width parameter is **$\sigma=3$ samples (30 ms)**:

```python
heatmap[n] = max(exp(-0.5 * ((n - label_index) / 3.0) ** 2)
                 for label_index in landmark_indices)
```

The exporter writes `x_000..x_255`, `s_000..s_255`, `d_000..d_255`, `dn_000..dn_255`, plus sample/window IDs and supervision masks. `dn_supervised=0` throughout. The main supervision masks are `s_supervised` and `d_supervised`. A D window is supervised only when its **full beat coverage** is explicitly reviewed. The flags prevent uncertain secondary morphology from becoming negative training data.

**Export for the historical v2 dataset:**

```bash
python tools/export_reviewed_training.py \
  --package . \
  --review data/manual_review_v2.json \
  --out data/real_256_windows_reviewed_v2.csv
```

The source's existing exporter retains original `next_s` metadata when an S sample is manually moved. An audit found this stale boundary in `PPG0032_b11`; recomputing the boundary did not change the 189 v2 exported windows in the previous audit, but fixing the metadata is recommended before a finalized paper release. One legacy DN placement (`PPG0021_b05`) also needs re-review; DN does not enter the present training loss.

## 6. Historical dataset versions and experimental split (v18 / v2)

| Dataset | Original reviewed set | New recordings | Total recordings | Annotated beats | Real 256-sample windows |
|---|---:|---:|---:|---:|---:|
| Frozen-v18 source | 23 | — | **23** | **262** | **161** |
| Experimental v2 | 23 | PPG0030–PPG0033 | **27** | **305** | **189** |

The **v2 manual decisions** contain **113** `distinct` D labels, **186** `shoulder`, **4** `absent`, and **2** unreviewed. Its 189 windows comprise **175 S-supervised**, **160 D-supervised**, and **86 D-supervised windows containing a distinct D**.

**The actual v2 training excludes six complete recordings**, not individual overlapping windows:

- Original holdouts: `PPG0001`, `PPG0002`, `PPG0007`, `PPG0010`, `PPG0022`.
- New holdout: `PPG0031`.
- V2 real training: the other **21 complete recordings** (18 original + PPG0030, PPG0032, PPG0033), or **147 real windows**; holdout: **42 windows**.

The original five holdouts were defined using SHA-256 ordering in the v1 research protocol; v2 explicitly adds PPG0031 as an additional held-out recording. **These are recording-level holdouts, not verified independent-participant holdouts.**

## 7. Model architecture and historical v2 fine-tuning procedure

**Model implementation:** `tools/peaknet_quant_support.py`. Six 1D convolutional stages, stride 1 and same-length zero padding:

| Layer | Input → output channels | Kernel | Activation |
|---|---|---:|---|
| Conv1 | 1 → 8 | 15 | ReLU |
| Conv2 | 8 → 16 | 15 | ReLU |
| Conv3 | 16 → 16 | 15 | ReLU |
| Conv4 | 16 → 16 | 15 | ReLU |
| Conv5 | 16 → 16 | 1 | ReLU |
| Conv6 | 16 → 2 | 1 | Logits (no activation) |

The network predicts an S-logit and a D-logit at **each** of 256 positions; its two channels are trained using **independent sigmoid/BCE objectives**, **not softmax**. Noodle2 deploys these 1D convolutions as `1×K` Conv2D operators using CHW tensors.

**Fine-tune script:** `tools/finetune_real_v2.py`.

| Item | Actual v2 setting |
|---|---|
| Initial weights | Frozen SPPG v18 QAT checkpoint: `models/real_finetuned/peaknet_negative_qat.pt` |
| Training material | 1,800 synthetic windows + 147 real windows repeated four times per epoch |
| Synthetic validation | 600 windows, independent seed |
| Synthetic cases | Dual, weak secondary, systolic-only, noise/motion-only |
| Optimizer | AdamW, learning rate `1e-5`, weight decay `1e-4` |
| Fine-tuning | 3 epochs, batch size 32, RNG seed `20261116` |
| Input augmentation | Additive Gaussian noise, std. `0.015`, on normalized input |
| Positive BCE weighting | `1 + 9 × target` (per sample) |
| S/D loss masks | Do not include unreviewed classes in loss numerator or denominator |
| Additional exclusion penalty | `lambda = 0.5`, penalizing D response near predicted S where D is not labeled |
| Exclusion proximity | `±8` samples (80 ms) |
| Activation INT8 scales | Inherited/frozen from the starting checkpoint |

The v2 training command is:

```bash
python tools/finetune_real_v2.py --epochs 3
```

The frozen-v18 model was itself obtained by fine-tuning the prior `lambda=0.5` synthetic QAT baseline on the original 23-recording review (see `tools/finetune_real.py` and `README_V1_FROZEN_RESEARCH.md`). **Do not describe v2 as trained from scratch or directly from the synthetic-only baseline.**

## 8. Historical v2 INT8 export, deployment, and validation

The exporter derives **signed INT8 weights**, **INT32 biases**, quantization multipliers/shifts, and the Noodle2 Flash model header. It preserves the original activation quantization scales to isolate the weight update. Inputs are quantized with the exported `input_scale`, rounding away from zero and clipping to signed INT8.

- Frozen firmware header: `models/real_finetuned/peaknet_model_flash.h`.
- Experimental header: `models/real_finetuned_v2_candidate/peaknet_model_flash.h`.
- V2 checkpoint: `models/real_finetuned_v2_candidate/peaknet_negative_qat.pt`.
- V2 validation vectors: `models/real_finetuned_v2_candidate/peaknet_golden.h`.
- Native Noodle2 graph: **10,304 parameter bytes; 10,496 activation-arena bytes**.
- Native exactness check: **three golden vectors passed**, including identical direct/tiled INT8 logits. This is **not** an ESP32 smoke test.

The deployed SPPG default inference path also uses **raw IR → inversion → 256-sample z-score → INT8**, independent of the LCD's causal HPF/LPF. Changing only the display filter does **not** require retraining, although visible LCD peaks and NN markers can shift relative to one another because the LCD filter is causal.

## 9. Historical v2 event-level evaluation and interpretation

**Scripts:** `tools/evaluate_real_int8_v2.py` and `results/heldout_summary_v2.json`.

- Event logits come from **native Noodle2 INT8 inference**, not approximate FP32 PyTorch output.
- Streaming-style scored positions are **96–863 inclusive** (central 128 samples from starts `0,128,256,384,512,640`). The seventh, end-aligned window is not part of this event evaluation.
- Candidate local maxima require INT8 logit **≥ 0**. Same-class peak separation is **35 samples**; the v17 postprocessor rejects D detections within **±8 samples** of an S detection.
- D predictions match reviewed distinct D reference positions within **±10 samples (100 ms)**. Unknown beats are not counted as negatives.

| Held-out event metric, v17 guard | Frozen SPPG v18 | Experimental v2 |
|---|---:|---:|
| True D events found | 10 | 13 |
| False D events | 30 | 32 |
| Missed D events | 5 | 2 |
| D precision | 0.2500 | 0.2889 |
| D recall | 0.6667 | 0.8667 |
| D F1 | 0.3636 | 0.4333 |
| S pseudo-reference matches | 49/49 | 49/49 |

The held-out evaluation contains **only 15 scored distinct D events across six recordings**, including eight from PPG0031. V2 improves this preliminary D-event F1 but also increases false D detections (30 → 32). The original S references are mostly pseudo-labeled. The study has one annotator, no established independent-participant test set, and no v2 on-device evaluation. **These results do not establish generalization or justify replacing the frozen firmware.**

## 10. Reproduce historical v2 from the `training/` directory

```bash
python -m pip install -r requirements.txt

# Build raw-IR training windows with reviewed S/D locations
python tools/export_reviewed_training.py \
  --package . \
  --review data/manual_review_v2.json \
  --out data/real_256_windows_reviewed_v2.csv

# Fine-tune a separate candidate starting from frozen v18
python tools/finetune_real_v2.py --epochs 3

# Linux / PC INT8 graph validation
cd cpp
make -j4 all build/test_v2 build/batch_v2
./build/test_v2
cd ..

# Event comparison on the six held-out recordings
python tools/evaluate_real_int8_v2.py
```

**Dependencies:** NumPy ≥1.24, SciPy ≥1.10, PyTorch ≥2.0 (`requirements.txt`). Native compilation additionally requires a working C++ toolchain and `make`. The original annotation generator also imports Matplotlib; it is not listed in the training `requirements.txt`, so install it separately if regenerating the review plots.

**Key audit artifacts:** `data/manual_review_v2.json`, `data/auto_session.json`, `data/real_256_windows_reviewed_v2.csv`, `models/real_finetuned_v2_candidate/training_metrics.json`, `results/heldout_int8_events_v2.csv`, `results/heldout_summary_v2.json`, and `results/noodle2_v2_exact_test.log`.

## 11. Historical v2 methods wording for a paper

> Raw red and infrared photoplethysmography (PPG) signals were recorded using the MAX30102 at a nominal sampling frequency of 100 Hz. For human landmark annotation, the infrared signal was inverted, processed using forward–backward Butterworth bandpass filtering (0.45–12 Hz), and smoothed using a centered nine-sample, third-degree Savitzky–Golay filter. The resulting waveform was used only for visualization and landmark review. Systolic peaks were initially proposed algorithmically, whereas secondary morphology and distinct diastolic peaks were reviewed manually. Landmark positions were stored as indices in the original sampled record without a fixed delay correction, because the annotation filtering was zero-phase; possible morphology-dependent localization differences remain a source of annotation uncertainty. The network input consisted of unfiltered infrared samples, inverted and standardized independently within each 256-sample window. Systolic and diastolic targets were constructed as Gaussian heatmaps. Unreviewed secondary events were excluded from D supervision using explicit loss masks. An existing six-layer INT8 quantization-aware-trained PeakNet checkpoint was further fine-tuned on synthetic and reviewed real windows, with complete recordings held out for preliminary event-level comparison using native integer inference.

**Paper caution:** Describe annotation as *single-reviewer, filter-assisted* and S reference locations as predominantly *provisional*. Do not claim zero-phase filtering ensures exact physiological peak timing, or that the preliminary six-recording comparison is independent-subject validation.

---

## 12. PeakNet v19: motivation and unchanged architecture

The earlier interval-regression experiment (PeakPairNet) was successful in native and embedded integer inference, but live MAX30102 inspection suggested that its systolic detections were less reliable than those of the original PeakNet, particularly on rounded crests. This motivated returning to the original dense detector rather than adding regression heads. The observations are qualitative, not a controlled quantitative comparison of the two architectures.

PeakNet directly predicts two independent logit maps at every one of 256 temporal positions. For input $x\in\mathbb{R}^{1\times256}$, its output is $o\in\mathbb{R}^{2\times256}$. The output index itself specifies a candidate landmark coordinate. No anchors, box offsets, pair-objectness channel or interval NMS are required. S and D confidence scores are independent sigmoids, not mutually exclusive softmax classes. Peak extraction, same-class temporal suppression and the S–D guard convert the dense maps to discrete detections. The six convolutional layers in Section 7 remain unchanged.

**Landmark semantics:** S is the systolic crest, D is a distinct post-systolic secondary maximum, and DN is a dicrotic notch. D and DN are not interchangeable. Neither the old nor the new two-output PeakNet predicts DN as a separate class. A shoulder without a distinct secondary maximum is not a positive D label under our annotation policy.

The v19 research question is whether additional physiological diversity from a partially annotated public dataset improves the original detector while retaining the benefits of noisy synthetic data and sensor-specific training. We refer to this as **multi-domain supervised fine-tuning with partial labels**, not zero-shot transfer: each of the three data sources can contribute weight updates in the mixed arms. The model is initialized from v18, not trained from scratch. Testing on multiple domains is desirable, but is not a defining requirement of multi-domain training.

## 13. v19 datasets, provenance and separation

| Data source | Training pool | Development pool | Supervision |
|---|---|---|---|
| Noisy synthetic PPG | 1,800 windows (120 synthetic records; seed 1007) | 600 windows (40 records; seed 92926) | Dense S and D heatmaps, including negatives known by construction |
| Primary: original MAX30102 | 126 windows (18 recordings) | 35 windows (5 recordings) | S and D with existing channel masks |
| Secondary: PPG-BP | 127 subject windows | 18 subject windows | S only, locally masked |

The synthetic data use the original `tools/negative_training_data.py` and `tools/ppg_synth.py` generator sources, including dual peaks, weak secondary peaks, systolic-only and noise/motion-only signals. The 12-second generated records are converted to overlapping windows. Synthetic landmark locations are known by construction, not adjudicated clinical labels. The v19 sampling scheme is described below; it does not reproduce the original v18 epoch schedule exactly.

The original MAX30102 windows in `data/real_256_windows_reviewed.csv` come from the 23-recording source of frozen v18, **not** the extended 27-recording v2 set. The five historical holdouts (`PPG0001`, `PPG0002`, `PPG0007`, `PPG0010`, `PPG0022`) are now development recordings because their metrics contribute to v19 checkpoint selection. No new PeakPairNet MAX30102 recordings are added to the v19 training pool. The other 18 recordings retain their original training assignments. Overlapping windows from a recording remain together. The real S references are predominantly pseudo-labels. A recording is not necessarily a unique participant.

The new PPG-BP input arrays in `data/train.npz` and `data/val.npz` were copied from `PeakPairNet_v2.0_Hybrid_FP32.zip`; they are already resampled to 100 Hz and normalized. The prior dataset preparation used anti-aliased 1000-to-100 Hz resampling and consensus-selected S/DN landmark pairs, with one selected annotated pulse per subject window. v19 reads the `x`, `s`, `valid` and `names` arrays; the E/DN index is not used in its loss. Padding is excluded by the valid-sample mask. The supplied train/val sets contain disjoint names; the PPG-BP test partition is not included in the training package. The prior PeakPairNet test results must not be treated as new blind v19 results.

**Partial supervision on PPG-BP:** The S target is a Gaussian of width 3 samples, centered at the consensus S index. Only valid locations within ±12 samples of that index contribute to the S loss. All other S positions are unknown, not negatives. The D mask is zero for the entire window. The S–D overlap penalty is likewise disabled on PPG-BP windows. The PPG-BP mask does not supply exhaustive background supervision; the original synthetic training pool supplies dense background and noise-only supervision.

**Test policy:** None of the v19 development results below is an independent prospective test. PPG-BP test data are excluded from training and selection, but were previously examined for PeakPairNet. Some MAX30102 recordings used in the PeakPairNet test were part of v18 training. An independent comparison must use fresh, fully annotated continuous MAX30102 recordings, ideally with participant-disjoint splits, and must freeze the candidates and postprocessing before scoring.

## 14. v19 controlled multi-domain continued QAT

The initialization is the original `models/real_finetuned/peaknet_negative_qat.pt` from `SPPG_PeakNet_v2_Training_With_TRAINING_MD.zip`, not the experimental `real_finetuned_v2_candidate`. The baseline exported header matches the frozen v17/v18 model header. `baseline/v18_weights.pt` is a sanitized copy containing the same tensors and activation scales, without legacy metrics that can obstruct PyTorch weights-only loading.

| Item | Actual v19 setting |
|---|---|
| Training code | `train.py`; `run_all.sh` |
| Initial weights | Identical frozen v18 checkpoint for all runs |
| Training seeds | 1007, 1008, 1009 |
| Number of runs | 3 arms × 3 seeds = 9 |
| Epochs | 10 |
| Optimization steps per epoch | 48 |
| Batch size | 32 |
| Optimizer | AdamW; LR `1e-5`; weight decay `1e-4` |
| Noise augmentation | Additive Gaussian noise, std. `0.015` on normalized input |
| Quantization | Continued fake-quantized QAT; original activation scales frozen |
| Checkpoint selection | Development score subject to original-domain retention constraint |

Each run has 480 optimization steps. Training draws are without replacement within each source's contribution to a batch; windows may recur across batches. Synthetic and real proportions retain an approximate 3:1 ratio within the original domains. In each batch:

| Arm | Synthetic | Primary MAX30102 | Secondary PPG-BP | Original / new fraction |
|---|---:|---:|---:|---|
| A — continued-training control | 24 (75%) | 8 (25%) | 0 (0%) | 100% / 0% |
| B — mixed | 18 (56.25%) | 6 (18.75%) | 8 (25%) | 75% / 25% |
| C — balanced | 12 (37.5%) | 4 (12.5%) | 16 (50%) | 50% / 50% |

A controls for additional optimization on the original domains, not for the original training schedule. B and C replace some original-domain windows with PPG-BP while holding the optimization budget fixed. These are **window mixture fractions, not fractions of supervised time positions**, because PPG-BP uses a local mask. All runs share the original weights and the same datasets. N=3 refers to stochastic training repetitions, not independent human subjects or independent pretraining runs.

## 15. Masked BCE and custom temporal overlap loss

Let $y_{b,c,t}$ be a Gaussian target, $m_{b,c,t}\in\{0,1\}$ its supervision mask, and $p_{b,c,t}=\operatorname{sigmoid}(o_{b,c,t})$, where $c\in\{S,D\}$. Define $n_{b,c}=\sum_t m_{b,c,t}$. The classification objective is the mean of masked, target-weighted BCE over the window-channel pairs for which $n_{b,c}>0$:

$$
\ell_{b,c}=\frac{\sum_t m_{b,c,t}(1+9y_{b,c,t})\,\operatorname{BCEWithLogits}(o_{b,c,t},y_{b,c,t})}{n_{b,c}},\qquad n_{b,c}>0.
$$

$$
\mathcal L_{\mathrm{BCE}}=\operatorname{mean}_{b,c:n_{b,c}>0}\ell_{b,c}.
$$

The custom soft exclusion penalty uses max pooling over a 17-sample neighborhood (±8 samples, or ±80 ms at 100 Hz):

$$
q_{b,t}=\max_{j\in[\max(0,t-8),\min(255,t+8)]}p_{b,S,j}.
$$

$$
\mathcal L_{\mathrm{overlap}}=\operatorname{mean}_{b:n_{b,D}>0}\left[\frac{\sum_t m_{b,D,t}\,(1-y_{b,D,t})\,p_{b,D,t}\,q_{b,t}}{n_{b,D}}\right].
$$

The total training loss is:

$$
\mathcal L=\mathcal L_{\mathrm{BCE}}+0.5\,\mathcal L_{\mathrm{overlap}}.
$$

An empty set of supervised window-channels contributes zero in the implementation. This is a soft confidence-overlap penalty, **not direct regression of S–D distance**. The factor $(1-y_D)$ reduces the penalty where D has a positive target. It discourages high D confidence close to high S confidence in D-supervised regions. The physical minimum-distance assumption is an engineering prior, not a clinically established universal minimum.

```python
# train.py (core of the overlap term)
near = F.max_pool1d(torch.sigmoid(o[:, 0:1]), 17, stride=1, padding=8)
per = (torch.sigmoid(o[:, 1:2]) * near * (1-y[:, 1:2]) * m[:, 1:2]).sum((1, 2)) / n[:, 1].clamp_min(1)
```

PPG-BP contributes neither D BCE nor overlap gradients. It can still indirectly modify D performance through shared convolutional features. At inference, a separate hard temporal guard rejects D detections within ±8 samples of S; this guard is unchanged from v18. The loss is a training-time mechanism and introduces no additional embedded operators.

## 16. Development metrics and checkpoint selection

The normalized selection score is the equal mean of three domain-level BCE ratios relative to epoch-zero v18. If $r_{d,c}$ is the current BCE divided by its baseline BCE for domain $d$ and channel $c$, then:

$$
J=\frac{1}{3}\left(\frac{r_{\mathrm{syn},S}+r_{\mathrm{syn},D}}{2}+\frac{r_{\mathrm{real},S}+r_{\mathrm{real},D}}{2}+r_{\mathrm{PPGBP},S}\right).
$$

Epoch zero is eligible ($J=1$). Choose the lowest score among checkpoints with each of the four original-domain S/D BCE ratios ≤1.05. This heuristic retention constraint was established before the runs; it is not a formal statistical noninferiority margin and does not guarantee event-level or live-performance retention. The overlap term participates in training but not in the selection score. No detection thresholds are tuned by the experiment.

**Important distinction from historical v2:** v19 development metrics come from PyTorch fake-quantized outputs, not native Noodle2 event logits. The native golden-vector tests in Section 18 are a separate exactness check. In `train.py`, synthetic and real development events are evaluated within each window at positions 96–223 inclusive. Candidate maxima must have logits ≥0; same-class separation is 35 samples, and D is rejected within ±8 of a detected S. Matching tolerances are ±5 samples (50 ms) for S and ±10 (100 ms) for D. Only supervised window-channels are scored. F1 is calculated from aggregated TP, FP and FN; localization MAE uses matched events only. The window-local evaluator does not reproduce the complete streaming merge/guard behavior. Repeated/overlapping windows are not independent beats. Synthetic noise-only false detections/min are normalized to the summed 1.28-second scored-window exposure, not measured on a live continuous stream.

PPG-BP metrics search for the strongest qualifying local maximum within ±5 samples of the reference S, without counting all other peaks in the window. They are **reference-conditioned S recovery and localization metrics**, not global S precision, F1 or continuous false-positive rates.

## 17. v19 results (25 November 2026)

Source: `PeakNet_v19_results.zip`, nine `runs_v19/<arm>_<seed>/summary.json` and `history.csv` files. Archive integrity, the shared baseline, selected checkpoint retention constraints and nine exported native test logs were checked for this update. Values below were recomputed directly from the selected-checkpoint summaries. Mean ± sample SD over three training seeds; the frozen-v18 column is a single shared reference, not three independent baseline models.

| Development metric | Frozen v18 | A (0% PPG-BP) | B (25%) | C (50%) |
|---|---:|---:|---:|---:|
| Synthetic S F1 (%) | 93.17 | 93.28 ± 0.16 | 93.19 ± 0.09 | 93.29 ± 0.17 |
| Synthetic D F1 (%) | 73.14 | 74.05 ± 0.02 | 74.36 ± 0.48 | 75.14 ± 0.43 |
| MAX30102 S F1 (%) | 97.83 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| MAX30102 D F1 (%) | 23.81 | 27.27 ± 0.00 | 28.55 ± 2.22 | 29.61 ± 2.05 |
| MAX30102 S MAE (ms) | 17.11 | 12.39 ± 0.22 | 12.17 ± 0.78 | 12.25 ± 0.45 |
| PPG-BP S MAE (ms) | 7.22 | 6.48 ± 0.32 | 5.93 ± 0.85 | 4.63 ± 0.64 |
| Synthetic noise-only S false detections/min | 10.62 | 11.04 ± 0.72 | 11.87 ± 1.25 | 13.12 ± 0.00 |

All models recovered 18/18 annotated PPG-BP development S references. C yields the smallest mean localization error there, a reduction of about 35.9% versus frozen v18 and 28.6% versus A. The mean MAX30102 S F1 is 100% for all three arms on these historical development windows, with lower matched-event MAE than v18. D F1 improves slightly but remains low on real data. The addition of PPG-BP coincides with increasing false S detections on synthetic noise-only windows. C's noise-only false detection rate is about 23.5% higher than v18. These results motivate a conservative mixture rather than claiming that more PPG-BP is always better.

| Arm | Seed | Selected epoch | Normalized development score |
|---|---:|---:|---:|
| A | 1007 | 10 | 0.952353 |
| A | 1008 | 10 | 0.954634 |
| A | 1009 | 10 | 0.953353 |
| B | 1007 | 9 | 0.947829 |
| B | 1008 | 9 | 0.947955 |
| B | 1009 | 10 | 0.945333 |
| C | 1007 | 10 | 0.947768 |
| C | 1008 | 10 | 0.947216 |
| C | 1009 | 9 | 0.946241 |

Every selected epoch is 9 or 10, and all nine satisfy the original-domain BCE constraint. Scores for B and C are close; these descriptive results do not establish a statistically significant difference between them. B-1009 is the development-selected hardware candidate (lowest score, 0.945333; noise-only false S detections/min 10.625, identical to v18 on this metric). C-1007 has the best PPG-BP localization MAE (3.89 ms) but is not the chosen firmware candidate. The earlier v2 native event table in Section 9 used different recordings/scored positions and should not be directly compared numerically with this table.

## 18. v19 export, native verification and parameter-only deployment

Every training run automatically exports its own best checkpoint and integer model:

```text
runs_v19/
  a_1007/ ... a_1009/
  b_1007/ ... b_1009/
  c_1007/ ... c_1009/
  <arm>_<seed>/
    best.pt
    history.csv
    summary.json
    export/
      peaknet_model_flash.h
      peaknet_golden.h
      peaknet_quantized.npz
      peaknet_manifest.json
      native_test.log  # after native_check.sh
```

All nine archived native logs report three distinct golden vectors passing direct and tiled inference: 27 vectors, 54 executions, 27,648 compared INT8 output elements (2×256 outputs per execution), zero mismatches. Graph nodes: 7; planned activation arena: 10,496 B; naive arena: 19,200 B; parameter storage: 10,304 B. The test checks agreement with integer reference outputs, not landmark accuracy. For this documentation update the archived logs were inspected, not freshly executed. The exported header used for the B-1009 live trial was confirmed byte-identical to the corresponding header in the results archive.

| Candidate / interface | Value |
|---|---|
| Candidate | B-1009, epoch 10 |
| Input scale | 0.04900991334689883 |
| Output scale | 0.13460579519196755 |
| Header | `runs_v19/b_1009/export/peaknet_model_flash.h` |
| SHA-256 (header) | `d0a594d94a08ac9606a5ab1e6f0479eac46a43084297d88577adb8ec2e246bf8` |
| SHA-256 (shared sanitized starting checkpoint) | `55af9f826e3bbca6d28944be5202dc3a0a754b1f833f31755700faca1e00c228` |

The Flash export contains INT8 weights, INT32 biases and the associated weight-dependent multipliers/shifts; original input and activation/output quantization scales remain fixed. No further conversion is necessary. To try v19 on the v18 firmware:

1. Back up the frozen v18 model header and preserve its original firmware archive.
2. Replace `include/peaknet_model_flash.h` in a **separate copy** of v18 with the header from the chosen run's `export/` directory.
3. Rebuild and upload using the existing v18 PlatformIO environment. If running golden-vector diagnostics, use the matching `peaknet_golden.h` as well; old golden vectors are not expected to match new weights.
4. Keep raw inverted IR, 256-sample z-score, sampling rate, decoder thresholds, temporal guard, LCD, sensor code and Noodle2 unchanged.

**Live observation (25 November 2026):** After trying the B-1009 candidate, the developer reported that it worked well and that the difference from the previous PeakNet was not readily apparent. This is an encouraging informal retention check, not evidence of superior or statistically equivalent detection performance. No independent v19 test results or live timing logs were supplied for this documentation update. v18 remains the frozen reference and v19 remains a candidate.

## 19. Reproduce v19 and report the next experiment

Use the separate `PeakNet_v19_MultiDomain.zip` project (not the historical v2 `training/` directory).

```bash
cd PeakNet_v19_MultiDomain
python -m pip install -r requirements.txt
python test_core.py
bash run_all.sh
bash native_check.sh baseline runs_v19/*/export
zip -r PeakNet_v19_results.zip runs_v19
```

To reproduce a single run: `python train.py --arm b --seed 1009`. To summarize a completed experiment: `python summarize.py`. Dependencies are NumPy ≥1.24, SciPy ≥1.10, PyTorch ≥2.0 and `g++` for native golden checks. Do not overwrite an existing results directory when using a short smoke configuration; choose a separate `--out` for smoke runs.

**Next evaluation:** Freeze v18, B-1009 and any other predeclared candidates before collecting a new test set. Record raw MAX30102 waveforms under varied morphologies and contact/motion conditions, including difficult rounded systolic crests and noise-only intervals. Review the continuous recordings without showing model predictions, with explicit uncertainty masks for D. Replay the same recordings through native integer models and the unchanged firmware-equivalent decoder. Report S and D separately: precision, recall, F1, matched-event timing MAE, false detections/min, and the independent unit of evaluation (participant if known, otherwise recording). Report per-recording variability and per-seed results rather than treating overlapping windows as independent subjects. Also report on-device latency and drops under active sensing/display if measured. Do not use these tests to reselect the candidate and then claim an independent performance estimate.

**Suggested v19 methods wording:**

> PeakNet is a lightweight, anchor-free dense temporal landmark detection network consisting of six one-dimensional convolutional layers with independent systolic and diastolic logits at each temporal sample. Starting from a frozen quantization-aware-trained reference checkpoint, we performed continued quantization-aware fine-tuning using three training-batch compositions and three stochastic seeds per composition. The original noisy synthetic PPG and primary MAX30102 training recordings were retained; mixed-domain arms additionally included partially annotated PPG-BP windows. The public dataset contributed only locally masked systolic supervision, while unlabeled diastolic and background positions were excluded from their respective losses. A soft temporal confidence-overlap penalty discouraged nearby unsupported diastolic detections, complemented by an unchanged inference-time temporal guard. Activation quantization scales, architecture and embedded decoder were held fixed. Checkpoints were selected on development data under a prespecified original-domain BCE retention constraint. Exported signed INT8 parameters were verified against integer golden vectors using direct and tiled Noodle2 inference. The quantitative results reported here are development results; independent continuous-recording evaluation is required to assess real-world generalization.

**Research record:** Preserve `TRAINING.md`, `PeakNet_v19_MultiDomain.zip`, `PeakNet_v19_results.zip`, the original v18 training/model archives, and each candidate manifest with the firmware header used in evaluation. Do not describe the nine runs as nine independently pretrained models, treat D and DN as the same label, claim independent validation on the development set, or infer clinically validated detection from native numerical exactness.

