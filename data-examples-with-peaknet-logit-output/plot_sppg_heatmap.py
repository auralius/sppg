#!/usr/bin/env python3
"""Plot a BOOT CSV from SPPG PeakNet_Logit_Recorder.

Causal YAPID H2 + L5 with prewarped Tustin and firmware RGB565 palette.
Requires numpy and matplotlib. No inference or model file required.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable


def read_csv(path, channel):
    meta = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        lines = []
        for line in f:
            if line.lstrip().startswith('#'):
                meta.update(re.findall(r'(\w+)=([^\s]+)', line))
            elif line.strip():
                lines.append(line)
    reader = csv.DictReader(lines)
    required = {'sample_idx', channel}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f'Missing required columns: {required - set(reader.fieldnames or [])}')
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError('At least two samples are required.')
    idx = np.array([int(r['sample_idx']) for r in rows], dtype=np.int64)
    if not np.all(np.diff(idx) == 1):
        raise ValueError('sample_idx must be consecutive: cannot filter across missing raw samples.')
    raw = np.array([float(r[channel]) for r in rows])
    if not np.all(np.isfinite(raw)):
        raise ValueError('Invalid raw ADC samples.')
    def logits(key):
        result = []
        for r in rows:
            value = (r.get(key) or '').strip()
            q = int(value) if value else np.nan
            if value and not -128 <= q <= 127:
                raise ValueError(f'{key} outside signed INT8 range: {q}')
            result.append(q)
        return np.array(result, dtype=float)
    return meta, idx, raw, logits('logit_s'), logits('logit_d')


def biquad(x, fs, fc, c, highpass=False):
    """YAPID SOHP/SOLP, direct form I, zero initial history.
    Float64 evaluation of the same mathematical recurrence as the firmware.
    """
    wc = 2 * fs * np.tan(np.pi * fc / fs)
    q = 2 / ((1 / fs) * wc)
    q2 = q*q
    A = 1 + c*q + q2
    b0, b1, b2 = (q2/A, -2*q2/A, q2/A) if highpass else (1/A, 2/A, 1/A)
    a1, a2 = 2*(1-q2)/A, (1-c*q+q2)/A
    y = np.empty_like(x, dtype=float)
    x1 = x2 = y1 = y2 = 0.0
    for k, x0 in enumerate(x):
        y0 = b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2
        y[k] = y0
        x2, x1, y2, y1 = x1, x0, y1, y0
    return y


def folp(x, fs, fc):
    """YAPID FOLP, tau = 1 / prewarped cutoff."""
    wc = 2 * fs * np.tan(np.pi * fc / fs)
    alpha = 2*(1/wc)/(1/fs)
    y = np.empty_like(x, dtype=float)
    x1 = y1 = 0.0
    for k, x0 in enumerate(x):
        y0 = (x0 + x1 - y1*(1-alpha))/(1+alpha)
        y[k] = y0
        x1, y1 = x0, y0
    return y


def filter_ppg(raw, fs=100., hp=.4, lp=20.):
    """Same section order and polarity as the LCD, with a fresh filter state."""
    if not 0 < hp < lp < fs/2:
        raise ValueError('Require 0 < HPF < LPF < fs/2.')
    x = np.asarray(raw, dtype=float)
    ac = biquad(x-x[0], fs, hp, 1.41421356, highpass=True)  # S2
    y = folp(ac, fs, lp)
    y = biquad(y, fs, lp, .61803399)  # S6
    y = biquad(y, fs, lp, 1.61803399)  # S7
    return -y  # LCD uses negative filtered IR (or RED)


def rgb565(r, g, b):
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def decode565(v):
    return ((v >> 11 & 31)/31, (v >> 5 & 63)/63, (v & 31)/31)


def palette():
    """Exact 256-entry RGB565 palette in peaknet_confidence.h."""
    colors = []
    for c in range(256):
        if c <= 64:
            rgb = (0, 255, 255-c*255//64)
        elif c <= 128:
            r = (c-64)*255//64
            rgb = (r, 255-r, 0)
        else:
            rgb = (255, (c-128)*255//127, 0)
        colors.append(decode565(rgb565(*rgb)))
    return np.array(colors)


def confidence(qs, qd, scale):
    """Replicate the 16-bit sigmoid LUT, 8-bit combined score, and rounding."""
    valid = np.isfinite(qs) & np.isfinite(qd)
    ps = np.full(len(qs), np.nan)
    pd = np.full(len(qd), np.nan)
    score = np.full(len(qs), 256, dtype=np.int64)  # missing sentinel
    if valid.any():
        if scale is None or not np.isfinite(scale) or scale <= 0:
            raise ValueError('Valid logits require a positive logit_scale header or --scale.')
        z = np.arange(-128, 128, dtype=np.float32)*np.float32(scale)
        p = np.float32(1)/(np.float32(1)+np.exp(np.clip(-z, -88, 88)))
        lut = (p*np.float32(65535)+np.float32(.5)).astype(np.int64)
        s, d = qs[valid].astype(int)+128, qd[valid].astype(int)+128
        ps[valid], pd[valid] = p[s], p[d]
        score[valid] = ((lut[s]+lut[d])*255+65535)//131070
    return ps, pd, score


def plot(t, y, ps, pd, score, title, extra=False, light=False):
    colors = palette()
    if extra:
        fig, (ax, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 6),
                                     gridspec_kw={'height_ratios': [3, 1]}, layout='constrained')
    else:
        fig, ax = plt.subplots(figsize=(12, 4), layout='constrained')
    bg, fg, grid = ('white', '#172033', '#dddddd') if light else ('#000000', '#eeeeee', '#333333')
    fig.patch.set_facecolor(bg)
    points = np.column_stack((t, y))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    valid = (score[:-1] < 256) & (score[1:] < 256)
    seg_colors = np.tile(decode565(0x7BEF), (len(segments), 1))
    # Firmware lineColor: rounded average of adjacent 8-bit scores.
    seg_colors[valid] = colors[(score[:-1][valid]+score[1:][valid]+1)//2]
    ax.add_collection(LineCollection(segments, colors=seg_colors, linewidths=2.7, capstyle='round'))
    ax.set_xlim(t[0], t[-1])
    amp = max(1., float(np.max(np.abs(y))))*1.1
    ax.set_ylim(-amp, amp)
    ax.axhline(0, color=grid, linewidth=.7, zorder=0)
    ax.set_ylabel('Filtered PPG (ADC counts)')
    ax.set_title(title, loc='left', fontsize=12)
    if extra:
        ax2.plot(t, ps, label='S', color='#00b9d7', linewidth=1.2)
        ax2.plot(t, pd, label='D', color='#ed627b', linewidth=1.2)
        ax2.plot(t, (ps+pd)/2, label='(S+D)/2', color='#c0aa38', linewidth=1., linestyle='--')
        ax2.set_ylim(-.02, 1.03)
        ax2.set_ylabel('Confidence')
        ax2.legend(loc='upper right', facecolor=bg, labelcolor=fg, edgecolor=grid)
        ax2.set_xlabel('Time (s)')
    else:
        ax.set_xlabel('Time (s)')
    for a in fig.axes:
        a.set_facecolor(bg)
        a.tick_params(colors=fg)
        a.xaxis.label.set_color(fg)
        a.yaxis.label.set_color(fg)
        a.title.set_color(fg)
        for spine in a.spines.values():
            spine.set_color(grid)
    cmap = ListedColormap(colors)
    bounds = np.linspace(0, 1, 257)
    cb = fig.colorbar(ScalarMappable(norm=BoundaryNorm(bounds, 256), cmap=cmap),
                      ax=ax, orientation='horizontal', fraction=.09, pad=.12,
                      aspect=45, ticks=[0,.25,.5,.75,1])
    cb.set_label('Mean landmark confidence (S + D) / 2  |  gray = missing logits', color=fg)
    cb.ax.tick_params(colors=fg)
    cb.outline.set_edgecolor(grid)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='BOOT CSV file')
    parser.add_argument('--channel', choices=['ir', 'red'], default='ir')
    parser.add_argument('--hp', type=float, default=.4, help='HPF cutoff Hz (default .4)')
    parser.add_argument('--lp', type=float, default=20., help='LPF cutoff Hz (default 20)')
    parser.add_argument('--fs', type=float, help='Sampling frequency override; otherwise CSV fs_hz or 100')
    parser.add_argument('--scale', type=float, help='Override CSV logit_scale (not input scale)')
    parser.add_argument('--scores', action='store_true', help='Also plot separate S and D confidence curves')
    parser.add_argument('--light', action='store_true', help='White figure background for papers')
    parser.add_argument('--save', type=Path, help='Save figure, e.g. plot.png or plot.pdf')
    parser.add_argument('--no-show', action='store_true', help='Do not open plot window')
    args = parser.parse_args()
    try:
        meta, idx, raw, qs, qd = read_csv(args.csv, args.channel)
        fs = args.fs if args.fs is not None else float(meta.get('fs_hz', 100))
        scale = args.scale if args.scale is not None else (float(meta['logit_scale']) if 'logit_scale' in meta else None)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError('Invalid sampling rate.')
        if float(meta.get('logit_zero_point', 0)) != 0:
            raise ValueError('This firmware palette expects logit_zero_point=0.')
        t = (idx-idx[0])/fs
        y = filter_ppg(raw, fs, args.hp, args.lp)
        ps, pd, score = confidence(qs, qd, scale)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    count = int(np.count_nonzero(score < 256))
    print(f'{args.csv.name}: {len(raw)} samples, {fs:g} Hz, valid logits {count}/{len(raw)}')
    if not count:
        print('WARNING: no valid S/D logits; the entire trace will be gray.')
    if args.channel == 'red':
        print('Note: confidence is from the IR-based PeakNet, even when plotting RED.')
    print(f'H2 {args.hp:g} Hz -> L5 {args.lp:g} Hz; logit_scale={scale}; zero initial filter state')
    fig = plot(t, y, ps, pd, score,
               f'{args.csv.name} | {args.channel.upper()} H2 {args.hp:g} Hz L5 {args.lp:g} Hz',
               args.scores, args.light)
    if args.save:
        fig.savefig(args.save, dpi=300, facecolor=fig.get_facecolor())
        print(f'Saved {args.save}')
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
