# SPPG — Embedded PPG Landmark Detection with PeakNet

SPPG is a research and teaching platform for real-time photoplethysmography (PPG) acquisition, neural-network-based pulse landmark detection, and visualization on low-cost microcontrollers.

At its core is **PeakNet**, a lightweight, anchor-free, one-dimensional convolutional neural network (CNN) that estimates the locations of systolic (S) and diastolic (D) landmarks directly from PPG signals. PeakNet runs entirely on an ESP32 using the **Noodle2** INT8 inference engine, without requiring a cloud service or an external computer for live inference.

![SPPG setup](assets/sppg_setup.png)

https://github.com/user-attachments/assets/a6d0cf26-5b67-4a07-a3ce-b883c2bfbba3

## Consolidated research archive — 24 December 2026

- [Firmware](firmware/README.md): SD logit recorder, screenshot variant, Noodle2/YAPID, matching model export, and historical patches/tests.
- firmware-release/: original compiled paper-screenshot firmware, not a rebuilt recorder image.
- data-examples/: 47 raw PPG recordings. The logit-output example folder contains the plotter only.
- [Training](training/README.md): v15 overlap ablation; v18 real-data fine-tuning and experimental v2 branch; v19 all nine runs; v20 all twelve runs; both model candidates.
- paper/: original five-page A4 manuscript source, figures and PDFs.
- tools/synthetic-example/: standalone equation-based generator and its example outputs.
- [Archive notes](provenance/ARCHIVE_NOTES.md): provenance, known discrepancies, and verification.

**Model identity and manuscript caveat:** The verified supplied model is v20 B-1009 (10% nominal filter augmentation, 25% public data). The archived manuscript says 50% filter augmentation and no prewarping, while the supplied firmware has explicit prewarping. The paper is preserved unchanged. Reconcile the two discrepancies before asserting that the paper precisely describes this firmware. D-1009 has not been silently substituted or flashed.

## Main features

- Real-time RED and IR acquisition using the MAX30102 optical sensor at 100 Hz.
- Fully embedded, quantized INT8 CNN inference using Noodle2.
- Independent dense confidence outputs for systolic and diastolic landmarks.
- Real-time confidence-encoded PPG waveform visualization on a 320 × 170 LCD.
- Selectable raw or causally filtered waveform display, independent of the neural network input.
- BOOT-triggered microSD recording of raw PPG samples and sample-aligned neural network logits.
- Offline Python visualization and support for subsequent landmark threshold analysis.

## System overview

```mermaid
flowchart TD
    A[MAX30102 RED and IR at 100 Hz] --> B[Raw PPG recording]
    A --> C[Raw IR inversion and window z-score]
    C --> D[INT8 quantization]
    D --> E[PeakNet on Noodle2]
    E --> F[S and D logits]
    F --> G[Temporal landmark decoder]
    F --> H[Combined confidence and color mapping]
    A --> I[Raw or causal filtered display waveform]
    I --> J[Confidence-colored LCD waveform]
    H --> J
    F --> K[Sample-aligned logit recording]
    B --> L[microSD CSV]
    K --> L
    L --> M[Offline Python analysis]
```

The neural-network input and the display signal follow separate processing paths. By default, PeakNet receives inverted, window-normalized **raw IR**, while the LCD can display a filtered waveform. Display filtering does not alter the raw ADC values recorded to the SD card or the default network input.

## PeakNet

PeakNet treats physiological landmark localization as a dense temporal detection problem. Rather than directly regressing landmark coordinates, the network produces two confidence maps, with one output per input sample for each landmark class.

| Property | Frozen research baseline |
| --- | --- |
| Model | PeakNet v20 B-1009 |
| Architecture | Six-layer Conv1D CNN |
| Input tensor | 1 × 256 |
| Output tensor | 2 × 256 (S and D logits) |
| Quantization | Signed INT8 weights and activations |
| Sampling frequency | 100 Hz |
| Input window | 2.56 s (256 samples) |
| Inference hop | 1.28 s (128 samples) |
| Trusted output region | Local indices 96–223, inclusive |
| Model parameter storage | 10,304 bytes |
| Activation arena | 10,496 bytes |
| Inference engine | Noodle2 |

Parameter storage and activation arena figures refer to the model and its inference arena, not the total firmware Flash and RAM usage.

### Training approach

The training pipeline uses Gaussian heatmap supervision, weighted binary cross-entropy, a temporal overlap penalty, and quantization-aware training (QAT). Training data include synthetic PPG, reviewed MAX30102 recordings, and partially annotated PPG-BP data. The PPG-BP contribution provides S supervision without treating unannotated D landmarks as negatives. The v20 study additionally investigates zero-phase filter augmentation with a landmark-preservation audit. The default deployment preprocessing remains based on raw IR.

### Confidence-encoded waveform

The two output channels are independently transformed using the sigmoid function. For a sample at index `n`, the combined visualization score is the arithmetic mean of the two confidence scores:

```math
C[n] = \frac{\sigma(z_S[n])+\sigma(z_D[n])}{2}
```

For the symmetric INT8 output, the logits are dequantized using the model's output scale before sigmoid evaluation. A fixed RGB565 palette maps the combined score continuously from cyan through green and red to yellow. Gray indicates unavailable inference coverage, rather than low confidence.

This visualization uses the network's native dense outputs before landmark thresholding and temporal suppression. It is not Grad-CAM, a calibrated clinical probability, or a measurement of blood pressure or arterial stiffness. The landmark decoder remains separate from the display coloring.

## Hardware

The reference prototype uses:

- Classic ESP32 HMI board with an ST7789 320 × 170 landscape LCD.
- MAX30102 optical PPG sensor (I2C).
- microSD storage (SPI).
- Onboard BOOT button for initiating recording.

| Peripheral | Reference ESP32 GPIO connections |
| --- | --- |
| MAX30102 | SDA 4, SCL 5 |
| microSD | SCK 18, MISO 19, MOSI 23, CS 27 |
| BOOT | GPIO 0, active low |

Check the board's actual pinout and TFT_eSPI configuration before using a different hardware revision.

## Firmware and recording

The firmware is built using PlatformIO and depends on the Arduino ESP32 framework, TFT_eSPI, the SparkFun MAX3010x sensor library, YAPID, and Noodle2. Use the existing project configuration and matching exported PeakNet model header. Select the appropriate PlatformIO environment for the desired display mode.

1. Build and upload the firmware to the ESP32.
2. Insert a compatible microSD card before booting the device.
3. Place a finger on the MAX30102 and wait for a stable waveform and valid inference outputs.
4. Press BOOT to initiate a 10-second recording.
5. Keep the finger steady until the device begins saving; the recorder collects additional context and finishes pending inference before writing the CSV.
6. Retrieve the recording from the microSD card for offline analysis.

Each default recording contains 1,001 raw samples (indices 0–1000). The two logit columns preserve signed INT8 values before thresholding and temporal suppression.

```csv
sample_idx,nominal_time_ms,read_elapsed_us,red,ir,logit_s,logit_d
```

Comment-prefixed metadata records acquisition settings, output quantization scale and zero point, inference window and hop, trusted decoding bounds, and coverage information. `read_elapsed_us` measures software FIFO-read timing, not hardware ADC timestamps.

Only the trusted 128-sample region of each inference is retained. Missing inference outputs are written as empty fields, not zeros. Overlapping full output windows are not archived; exact reproduction of local-maximum decisions at the edges of retained regions may therefore require additional context.

## Offline visualization

The standalone `plot_sppg_heatmap.py` script reconstructs the confidence-colored waveform using the recorded raw ADC samples and logits, without rerunning PeakNet.

Install the Python dependencies:

```bash
python3 -m pip install numpy matplotlib
```

Run the plotter from the directory containing the script:

```bash
python3 plot_sppg_heatmap.py PPG0001.CSV
```

Show the individual S and D confidence curves alongside the waveform:

```bash
python3 plot_sppg_heatmap.py PPG0001.CSV --scores
```

Export a light-background figure for a report or publication:

```bash
python3 plot_sppg_heatmap.py PPG0001.CSV --scores --light --save figure.png
```

The default offline display filter is a second-order high-pass filter at 0.4 Hz followed by a fifth-order low-pass filter at 20 Hz, using the same causal Tustin difference equations and frequency prewarping as the corresponding embedded display configuration. Select matching firmware cutoffs through the PlatformIO build settings; the source-level fallback cutoffs may differ. The plotter's `--hp` and `--lp` options allow other cutoff values.

Since the CSV does not contain the filter history preceding BOOT, offline initial conditions differ from those on the running device. Startup transients may therefore differ, although the filter dynamics are mathematically equivalent. Recorded logits themselves are unaffected by offline filtering.

## Research directions

- Offline optimization of independent S and D thresholds using recorded logits and reviewed reference landmarks.
- Evaluation of detection accuracy and timing errors on independent annotated PPG recordings.
- Detection of the inter-pulse minimum (V) and investigation of a richer S–E–V landmark representation.
- Extraction of pulse morphology and timing features for future physiological research.
- Exploration of distributed CNN inference and custom network partitioning using Noodle2.

Threshold selection should use validation recordings; final performance should be assessed on separate test recordings. Samples with missing inference coverage should be handled explicitly rather than treated as negative detections.

## Project status

The supplied November 2026 firmware header and compiled screenshot binary match **v20 B-1009** (10% nominal filter augmentation). D-1009 (50%) is preserved separately. The default source is the SD logit recorder recovered from the supplied backup; the original compiled screenshot variant is preserved under firmware-release/. The portable recording and confidence-mapping helpers have undergone host-side tests. Full on-device validation of the extended recorder and independent quantitative landmark evaluation remain research tasks.

SPPG is intended for embedded AI research, signal-processing education, and experimental PPG analysis. It is **not a clinically validated medical device** and is not intended for diagnosis or patient monitoring.
