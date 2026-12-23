# SPPG — Paper Screenshot Variant

This is a separate alternative `main.cpp`, derived from the frozen `PeakNet_Logit_Recorder.zip` source. Keep that original CSV-recording firmware unchanged. This build replaces BOOT's CSV recording action with transmission of the currently displayed LCD framebuffer to a serial receiver.

## Installation

1. Back up your existing `src/main.cpp` **outside** `src/` (do not leave two `.cpp` entry points in the PlatformIO source directory).
2. Copy this variant's `src/main.cpp` into the existing frozen SPPG project. Keep your model header, Noodle2, YAPID, PeakNet headers, logo, and PlatformIO configuration.
3. Build and upload with your existing display environment, for example `pio run -e ir -t upload`. Use your actual environment name. For the filtered paper figure, confirm your existing flags select `PPG_HPF=1`, `PPG_LPF=1`, `PPG_HPF_CUTOFF_HZ=0.4f`, `PPG_LPF_CUTOFF_HZ=20.0f`; for the raw figure, use your existing IR RAW environment. The screenshot variant does not change these build-time filter settings.
4. Close PlatformIO's serial monitor. Install the receiver's dependencies and start it from your PC:

   ```bash
   python3 -m pip install pyserial pillow
   python3 receive_screenshot.py /dev/ttyUSB0 --upscale 3
   ```

   Substitute your actual CH340 serial port. The default baud rate is **460800**. If your connection is unreliable, add `-DPPG_SCREENSHOT_BAUD=115200` to the firmware build flags and pass `--baud 115200` to the receiver. (For boot-time ROM logs the ESP32 may still use 115200.)

5. Let the live waveform and confidence colors settle, then press BOOT once. Do not hold BOOT during reset. Each press saves a timestamped 320×170 PNG under `screenshots/`. `--upscale 3` additionally saves a 960×510 nearest-neighbor PNG. `--once` exits after one valid image. Ctrl+C stops the receiver.

## How it works

The archived classic ESP32 HMI configuration uses `TFT_MISO=-1`, so no LCD GRAM readback is assumed. All drawing operations (including the logo, text, wide-line confidence coloring, and footer) target a 320×170 16-bit `TFT_eSprite`. The same framebuffer is pushed to the LCD in short row bands. Normal updates push only the dynamic body, leaving the static header untouched.

BOOT captures the last fully rendered screen; it does not request a new inference or replot the waveform on the PC. The framebuffer and LCD remain unchanged during the transfer. Sensor FIFO polling and the core-0 NN worker continue; display updates resume after transfer. Timing and FIFO behavior on the device still need to be validated. Screen capture is refused until the first waveform has been displayed.

The binary frame is sent over UART as:

```
\nSPPG_SCREEN_V1 320 170 108800\n
<108800 bytes, RGB565 big-endian, row-major top-left to bottom-right>
\nSPPG_SCREEN_END <8 hexadecimal CRC32 digits>\n
```

CRC32 covers only the pixel payload. The receiver rejects incomplete/corrupted frames. It expands RGB565 to RGB888 and saves lossless PNG; no perspective correction, interpolation, or generated pixels are applied to the native file. Nearest-neighbor enlargement is optional and adds no new display information.

## Resources and limitations

- One full RGB565 framebuffer: 108,800 bytes (about 106.25 KiB), plus sprite bookkeeping. No second framebuffer is used.
- The raw sample/INT8 recording arrays and SD initialization are removed in this variant to free RAM. CSV recording requires restoring the original frozen `main.cpp`.
- Full sprite allocation requires a sufficiently large contiguous heap block; the firmware prints free heap and largest block before allocation and stops with an explicit message if it cannot allocate the sprite. Check that NN initialization also succeeds (`# NN started ...`). No ESP32 compilation or physical board test was performed here.
- At 460800 baud, 8N1, raw payload transmission has a theoretical minimum of about 2.36 seconds; real transfer can take longer. At 115200 baud it is about 9.44 seconds. The receiver has a 30-second per-frame timeout by default.
- Periodic NN worker logging and raw serial streaming are disabled to prevent binary-frame interleaving; setup diagnostics and FIFO warnings outside the frame remain available. The CRC guards against unexpected corruption.
- The image represents the digital RGB565 pixels sent to the TFT, not optical panel brightness/gamma, the PCB, or physical hardware. Keep the native screenshot as the primary paper artifact.
- The model, decoder, confidence mapping, preprocessing, and filters remain unchanged. The paper screenshot build is not a replacement for the frozen research-data recorder.

## Host checks

The Python frame parser and PNG converter were tested for known RGB565 colors, pixel order, CRC mismatch rejection, truncated input, native output dimensions, and 3× scaling. The C++ CRC implementation was checked against the standard `123456789` test vector (`CBF43926`). Hardware build, contiguous heap allocation, LCD color correctness, and live serial transfer remain to be checked.
