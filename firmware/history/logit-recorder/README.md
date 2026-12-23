# PeakNet BOOT — raw PPG + INT8 logits

Based on the actual `PeakNet_Confidence_Trace.zip` (2026-11-27). Back up the existing project and copy `src/main.cpp` and `include/peaknet_logit_record.h` into the corresponding directories. `include/peaknet_confidence.h` is included unchanged for convenience. Keep the existing model header, all other headers, Noodle2, YAPID, and PlatformIO configuration. No training or decoder changes.

Press BOOT once as before. The raw record contains 1001 samples at the default 100 Hz / 10 s setting. After the final recorded sample, collect only the right context needed to submit the window whose trusted central region covers the final row (normally 32–159 extra samples; these are not CSV rows). Then stop the sensor, allow the final submitted inference to finish or fail, seal the logit arrays, invalidate the inference stream, save, and resume. The recorder uses the same latest-window-wins queue, not a separate inference pass. The tail and drain have 4 s and 8 s timeout limits, respectively. Missing results remain missing rather than being fabricated. A capture begun immediately after startup may lack left context. Prefer waiting for the first valid NN results before pressing BOOT. Keep the finger steady through the right-context phase. No additional SD writes while acquiring.

CSV schema:

    sample_idx,nominal_time_ms,read_elapsed_us,red,ir,logit_s,logit_d

The existing five columns are unchanged. S and D are signed INT8 outputs before thresholding or temporal suppression. Each 2x256 inference contributes its original trusted [96,224) range (128 values per channel). Both fields are empty for missing inference coverage, including skipped windows or failures; zero is a valid logit. Metadata includes actual model output scale, zero point, input mode, global start, window and hop sizes, decoded bounds, coverage counts, context samples, timeouts, and last submitted window start (when available). Existing FIFO burst warning count includes right context. `read_elapsed_us` is a host-read timestamp, not the ADC clock.

Use `pandas.read_csv(filename, comment='#')`; empty fields load as NaN. Recover each sigmoid as `1/(1+np.exp(-scale*q))` using the scale recorded in the metadata. Plot or sweep thresholds using only valid contiguous runs. Do not interpret blanks as background or bridge gaps. The two columns preserve the dense trusted outputs, not every overlapping 256-sample window; exact original per-window local-maximum decisions at region edges may depend on logits outside this retained region. Use a consistent offline peak detector and matched reference annotations for threshold tuning; tune on validation and report on separate test data. Record the model revision alongside each dataset.

Memory: 2002 bytes logits + 126 bytes validity bitmap at the default length, plus small bookkeeping; host sizeof Capture<1001> = 2152 bytes (target alignment may differ). No dynamic allocation. All cross-core writes and drain tracking use the existing nnGuard; CSV reads happen after sealing under the lock. The confidence display and event decoder remain unchanged.

Host tests (archived peaknet_live.h is a test dependency only; do not copy it into your firmware):

    g++ -std=c++11 -Wall -Wextra -Werror -Iinclude -Itests tests/test_logit_record.cpp -o /tmp/test_logit_record
    /tmp/test_logit_record
    g++ -std=c++11 -Wall -Wextra -Werror -Iinclude -Itests tests/test_confidence.cpp -o /tmp/test_confidence
    /tmp/test_confidence

Tests cover all 128 capture-start phases, uint32 wrap, raw logit alignment, context length, skipped/overwritten jobs, zero logits, reset, and sealing; the existing confidence tests cover all 65536 logit pairs. They test the portable helper, not FreeRTOS task scheduling or ESP32 firmware integration. PlatformIO is not available here; build/upload the normal environment and check `# REC logits valid=...` and CSV coverage before collecting paper data.
