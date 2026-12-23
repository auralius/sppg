# Firmware source and build variants

Default src/main.cpp is the SD raw-ADC + INT8-logit recorder recovered byte-for-byte from firmware/src/main.bak. The latest supplied active screenshot source is preserved byte-for-byte as variants/paper-screenshot/main.cpp. Neither has been newly built or hardware-flashed during consolidation.

## Default: recorder

Use PlatformIO from this directory (pio run -e ir; for upload, pio run -e ir -t upload after checking wiring). Model header, golden vectors and manifest correspond to v20 B-1009. Default LCD cutoffs are 0.4 Hz HPF and 20 Hz LPF; the code explicitly prewarps cutoff frequencies.

## Screenshot mode

Back up src/main.cpp outside src, then replace it with variants/paper-screenshot/main.cpp before building. BOOT sends the LCD framebuffer over serial; use tools/receive_screenshot.py. Do not put a second main.cpp in src. The original binary under ../firmware-release/paper-screenshot-b1009 corresponds to screenshot mode, NOT the recorder.

## Dependencies

Original configuration: espressif32@6.12.0, esp32dev, Arduino. Cached libraries were TFT_eSPI 2.5.43 and SparkFun MAX3010x Pulse and Proximity Sensor Library 1.1.2. Noodle2 and YAPID are included locally. Generated .pio and .vscode artifacts are excluded; PlatformIO can regenerate them. The original precompiled release image and debugging artifacts remain available separately.

Historical recorder, confidence and screenshot patches and tests are in history/. See ../provenance/model-verification.txt for the host golden-vector tests. New recording coverage and real-world detection still require independent evaluation.
