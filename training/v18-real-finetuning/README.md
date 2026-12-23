# SPPG PeakNet — Experimental v2 fine-tuning (27 recordings)

**Status: research candidate; NOT a replacement for frozen SPPG v18.**

This archive contains the reproducible fine-tune from the **frozen SPPG v18 QAT model** on the 23 original MAX30102 recordings and three newer recordings. **PPG0031 was held out**, along with the five original held-out recordings. All 23 original raw recording objects and beat IDs in `auto_session.json` were preserved exactly.

## Data and labeling

- `data/PPG00_original.zip`: 23 original raw RED+IR recordings. These are preserved.
- `data/PPG0030.CSV`, `PPG0031.CSV`, `PPG0032.CSV`, `PPG0033.CSV`: four new raw recordings, 1001 samples each at 100 Hz.
- `data/manual_review_v2.json`: final manual annotation, SHA-256 `38ce1cc97c27a48bc46951fb615aa6fb46b8cd3bd85e512d7302593557469963`.
- `data/review_v2.html`: annotation viewer (zero-phase offline bandpass visualization only).
- `data/auto_session.json` and `tables/auto_session.json`: original 23 proposals plus four new proposals.
- `data/real_256_windows_reviewed_v2.csv`: generated **189** 256-sample windows (7/recording); **175** S-supervised, **160** D-supervised, **86** D-supervised positive-D windows.
- **305** beats: 113 `distinct`, 186 `shoulder`, 4 `absent`, 2 unreviewed. New four: 41 `distinct`, 1 `shoulder`, 1 `absent`.
- Original 23 decisions have **nine edited beat entries** in v2, mostly DN locations. One original DN position (`PPG0021_b05`, DN=461 after next S=447) still needs review; DN is **not** a model target.
- Inference input remains **inverted RAW IR -> per-window z-score -> frozen INT8 input scale**. The LCD filter does not enter training.

## Fine-tuning method

- Starting checkpoint: `models/real_finetuned/peaknet_negative_qat.pt` (**frozen SPPG v18**); **not** baseline-lambda050 alone.
- 6-layer Conv1D PeakNet, two outputs (S,D), QAT with frozen activation quantization scales, synthetic negative-aware windows + masked real windows.
- Hold out entire recordings `PPG0001`, `PPG0022`, `PPG0002`, `PPG0010`, `PPG0007`, `PPG0031` from v2 training; train on original remaining 18 + new `PPG0030`, `PPG0032`, `PPG0033`.
- 3 epochs, lr=1e-5, real-repeat=4, lambda=0.5, guard=8; fixed seed 20261116.
- Keep the frozen model header SHA-256 **62f88df0143bab57032d47b210ea5f3ebc9b9be20c4a4f00d8475a8f0cecc660** untouched. Candidate model header SHA-256 **24c2765d96aa362c61ebe173b590c03bef247527d71869158698976c3edb15f3**.

## Results (held-out, NOT independent-subject validation)

- QAT masked S loss: **0.48704 -> 0.46403** (lower better).
- QAT masked D loss: **0.34774 -> 0.32180**.
- Synthetic validation weighted loss: **0.56247 -> 0.56269**, essentially unchanged, slightly worse.
- Noodle2 native **INT8** D event F1 with existing 80-ms guard: **0.3636 -> 0.4333**, TP **10 -> 13**, FP **30 -> 32**, FN **5 -> 2**.
- **S events:** 49/49 reference matches for each model, but S positions are primarily algorithmic pseudo-labels, not independent ground truth.
- Existing Noodle2 native host direct-vs-tiled exact test: **PASS** (three golden vectors, 10304 parameter bytes, 10496 activation-arena bytes).
- **Caution:** 15 held-out D positives only, 6 recordings, same-person/source conditions may be correlated; these metrics do not prove generalized improvement. This experiment does not change ESP32 firmware and has not been hardware tested.

## Reproduce from the `training` directory

```bash
python -m pip install -r requirements.txt
python tools/export_reviewed_training.py --package . --review data/manual_review_v2.json --out data/real_256_windows_reviewed_v2.csv
python tools/finetune_real_v2.py --epochs 3
cd cpp
make -j4 all build/test_v2 build/batch_v2
./build/test_v2
cd ..
python tools/evaluate_real_int8_v2.py
```

`models/real_finetuned_v2_candidate/` contains the **experimental** quantized `.npz`, flash `.h`, C++ golden `.h`, QAT `.pt` and metrics/manifest. `cpp/v2/` contains the exported header used in tests. `results/heldout_summary_v2.json` and `results/heldout_int8_events_v2.csv` contain real INT8 event-level evaluation results. Old v1 research logs/results and the frozen model remain available in the archive for comparison.

**Do not move the v2 header into the frozen SPPG demo without another independent validation and on-device smoke test.**
