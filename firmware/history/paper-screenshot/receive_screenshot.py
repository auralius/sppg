#!/usr/bin/env python3
"""Receive lossless RGB565 SPPG screenshots over UART and save PNGs."""
import argparse
from datetime import datetime
from pathlib import Path
import re
import struct
import time
import zlib
from PIL import Image

WIDTH, HEIGHT = 320, 170
FRAME_BYTES = WIDTH * HEIGHT * 2
HEADER = re.compile(rb"SPPG_SCREEN_V1 (\d+) (\d+) (\d+)\r?\n")
TRAILER = re.compile(rb"SPPG_SCREEN_END ([0-9a-fA-F]{8})\r?\n")


def read_exact(port, count, deadline):
    data = bytearray()
    while len(data) < count:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"received {len(data)}/{count} bytes")
        data.extend(port.read(min(4096, count - len(data))))
    return bytes(data)


def read_frame(port, header, timeout=30):
    match = HEADER.fullmatch(header)
    if not match:
        raise ValueError("invalid screenshot header")
    w, h, size = map(int, match.groups())
    if (w, h, size) != (WIDTH, HEIGHT, FRAME_BYTES):
        raise ValueError(f"unexpected frame dimensions or length: {w}x{h}, {size}")
    deadline = time.monotonic() + timeout
    payload = read_exact(port, size, deadline)
    # Firmware emits a newline before the CRC footer.
    if read_exact(port, 1, deadline) != b"\n":
        raise ValueError("missing CRC separator")
    tail = bytearray()
    while not tail.endswith(b"\n"):
        if len(tail) >= 64:
            raise ValueError("invalid CRC footer")
        tail.extend(read_exact(port, 1, deadline))
    match = TRAILER.fullmatch(tail)
    if not match:
        raise ValueError("invalid CRC footer")
    expected = int(match.group(1), 16)
    actual = zlib.crc32(payload) & 0xFFFFFFFF
    if actual != expected:
        raise ValueError(f"CRC mismatch: received {expected:08X}, computed {actual:08X}")
    return payload


def rgb565_image(payload, width=WIDTH, height=HEIGHT):
    if len(payload) != width * height * 2:
        raise ValueError("incorrect pixel payload length")
    rgb = bytearray(width * height * 3)
    for i, (p,) in enumerate(struct.iter_unpack(">H", payload)):
        r, g, b = (p >> 11) & 31, (p >> 5) & 63, p & 31
        # Bit replication expands each RGB565 component into 8 bits.
        rgb[3*i:3*i+3] = bytes(((r << 3) | (r >> 2),
                                  (g << 2) | (g >> 4),
                                  (b << 3) | (b >> 2)))
    return Image.frombytes("RGB", (width, height), bytes(rgb))


def save_frame(payload, outdir, upscale=1):
    outdir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("SPPG_%Y%m%d_%H%M%S_%f")
    filename = outdir / (stem + ".png")
    image = rgb565_image(payload)
    image.save(filename, format="PNG")
    if upscale > 1:
        enlarged = image.resize((WIDTH*upscale, HEIGHT*upscale), Image.Resampling.NEAREST)
        enlarged.save(outdir / f"{stem}_{upscale}x.png", format="PNG")
    return filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="e.g. /dev/ttyUSB0 or COM3")
    parser.add_argument("--baud", type=int, default=460800)
    parser.add_argument("--out", type=Path, default=Path("screenshots"))
    parser.add_argument("--upscale", type=int, default=1,
                        help="also save a nearest-neighbor enlarged PNG (e.g. 3)")
    parser.add_argument("--timeout", type=float, default=30,
                        help="maximum seconds to receive one frame")
    parser.add_argument("--once", action="store_true", help="exit after one valid image")
    args = parser.parse_args()
    if args.upscale < 1 or args.baud <= 0 or args.timeout <= 0:
        parser.error("baud, timeout and upscale must be positive")
    import serial  # pyserial
    try:
        port = serial.Serial(port=None, baudrate=args.baud, timeout=0.25,
                             rtscts=False, dsrdtr=False)
        # Avoid intentionally asserting the auto-program/reset lines on ESP32.
        port.dtr = False
        port.rts = False
        port.port = args.port
        port.open()
        with port:
            print(f"Listening on {args.port} at {args.baud}. Press BOOT; Ctrl+C to quit.", flush=True)
            # Scan bounded chunks for complete ASCII header lines. During a
            # valid frame, consume exactly the advertised binary payload.
            pending = bytearray()
            while True:
                # Read one line at a time, without buffering bytes beyond LF.
                line = port.readline(256)
                if not line:
                    continue
                pending.extend(line)
                if len(pending) > 512:
                    pending = pending[-256:]
                if not pending.endswith(b"\n"):
                    continue
                header = bytes(pending)
                pending.clear()
                if not HEADER.fullmatch(header):
                    if header.startswith(b"#"):
                        print(header.decode("ascii", errors="replace").rstrip(), flush=True)
                    continue
                try:
                    payload = read_frame(port, header, args.timeout)
                except (ValueError, TimeoutError) as exc:
                    print(f"Discarded incomplete/corrupt image: {exc}. Press BOOT again.", flush=True)
                    continue
                filename = save_frame(payload, args.out, args.upscale)
                print(f"Saved {filename} ({WIDTH}x{HEIGHT}, CRC OK)", flush=True)
                if args.once:
                    return
    except KeyboardInterrupt:
        print("\nStopped.")
    except serial.SerialException as exc:
        parser.exit(1, f"Serial error: {exc}\n")


if __name__ == "__main__":
    main()
