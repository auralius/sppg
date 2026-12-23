# PeakNet — Full confidence-colored trace (display-only experiment)

Based on the exact supplied `Pasted text(20261127-222146).txt` (latest main.cpp).
Copy `src/main.cpp` and `include/peaknet_confidence.h` into the existing project,
after backing up main.cpp. Keep all other headers, model, PlatformIO settings,
and libraries. Build/upload the usual environment. No retraining or model export.

For each valid sample, compute C=(sigmoid(qS*output_scale)+sigmoid(qD*output_scale))/2.
PeakNet uses independent sigmoid scores with symmetric INT8 logits; no softmax.
A 256-entry Q16 sigmoid LUT is initialized once using the actual exported scale.
The combined score is rounded to 8 bits. Line color is the rounded mean of the two
endpoint scores. The fixed palette is cyan (0), green (~0.25), red (~0.5), yellow
(1), interpolated in RGB565; uncomputed samples or segments touching a missing
sample are gray. No min-max scaling, thresholding or S/D pairing is used for this
visualization. This is a combined visualization index, not an event probability.
The earlier red segment decoder and guard still run unchanged for event counts.
The original 3-pixel line width, logo, footer, LED drive, acquisition and filters
are retained. Default PPG_CONFIDENCE_TRACE=1; add -DPPG_CONFIDENCE_TRACE=0 to restore
the earlier visualization.

Eight 128-sample blocks store scores indexed by absolute sample number, using
only the existing decoded region [96,224). Newest block wins; skipped windows
are not interpolated. History is reset on recording pause under the existing
lock. A 300-sample page snapshot is taken under that same lock before drawing.
No dynamic allocation. Host sizes: history 1096 B, LUTs 1024 B, draw snapshot
608 B (304 uint16 values); target compiler alignment can differ. Existing region
history remains intact for legacy rendering.

Host verification (from this directory):

    g++ -std=c++11 -Wall -Wextra -Werror -Iinclude -Itests tests/test_confidence.cpp -o /tmp/test_confidence
    /tmp/test_confidence

The test uses the recovered archived peaknet_live.h in tests/ for the original
window constants. Do not replace the project's existing peaknet_live.h with it.
All 65,536 INT8 pairs checked at the v20 D-1009 scale, plus history gaps, reset,
wraparound, eviction and color endpoints. Actual ESP32 build and display not
verified here (PlatformIO unavailable). Check FIFO burst warnings and NN drops.
