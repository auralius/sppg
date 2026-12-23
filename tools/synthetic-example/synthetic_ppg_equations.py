"""Synthetic PPG generation using Eqs. (4)-(6) of the SPPG paper.

Dependencies: numpy, matplotlib, scipy (only for optional motion artifacts).
Run: python synthetic_ppg_equations.py
     python synthetic_ppg_equations.py --noise --save

The four parameter sets and beat perturbations are taken from PeakNet's
original ppg_synth.py. This is an equation-oriented demonstration, not a
replacement for the full training-data pipeline.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Each row contains (A_j, c_j, w_j) for j = 1, 2, 3.
P = np.array([
    [[0.724, 0.168, 0.077], [0.345, 0.362, 0.096], [0.947, 0.500, 0.316]],
    [[0.793, 0.164, 0.075], [0.319, 0.353, 0.104], [0.927, 0.500, 0.342]],
    [[0.621, 0.162, 0.075], [0.392, 0.332, 0.123], [1.006, 0.500, 0.372]],
    [[0.683, 0.155, 0.071], [0.407, 0.328, 0.116], [0.986, 0.500, 0.369]],
])

# Sampling grid for numerical evaluation of the maximum in Eq. (6).
phi_grid = np.linspace(0.0, 1.0, 4001)


def d(phi, c):
    """Eq. (4): wrapped phase displacement."""
    return ((phi - c + 0.5) % 1.0) - 0.5


def gaussian(phi, A_j, c_j, w_j):
    """The j-th Gaussian component of Eq. (5)."""
    return A_j * np.exp(-d(phi, c_j)**2 / (2.0 * w_j**2))


def g(phi, A, c, w):
    """Eq. (5): sum of three wrapped Gaussians."""
    return sum(gaussian(phi, A[j], c[j], w[j]) for j in range(3))


def x_k(t, t_k, T_k, B_k, A, c, w):
    """Eq. (6): baseline-corrected, amplitude-normalized beat k."""
    phi_k = (t - t_k) / T_k

    def g_k(phi):
        return g(phi, A, c, w)

    denominator = np.max(g_k(phi_grid) - g_k(0.0))
    if denominator <= 0:
        raise ValueError('Degenerate pulse template')
    return B_k * (g_k(phi_k) - g_k(0.0)) / denominator


def generate_ppg(fs=100, duration=12.0, hr=75.0, B_0=1.0, seed=42):
    """Concatenate successive beats with the original parameter variations.

    Set hr=None to draw a nominal heart rate uniformly from 45-120 bpm.
    B_0 is the nominal pulse amplitude (arbitrary units).
    Returns time t and clean synthetic waveform x.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration * fs))) / fs
    x = np.zeros_like(t)

    if hr is None:
        hr = rng.uniform(45.0, 120.0)
    T_0 = 60.0 / hr
    f_resp = rng.uniform(0.15, 0.35)
    theta_resp = rng.uniform(0.0, 2.0 * np.pi)
    a_resp = rng.uniform(0.0, 0.12)

    # A random initial phase, as in the training generator.
    t_k = -rng.uniform(0.0, T_0)
    while t_k < duration:
        # Respiratory modulation and random beat-duration variation.
        T_k = T_0 * (1.0 + 0.04 * np.sin(2*np.pi*f_resp*t_k + theta_resp)
                     + rng.normal(0.0, 0.02))
        # Randomly select and perturb one of the four base templates.
        A, c, w = P[rng.integers(len(P))].T.copy()
        A *= np.exp(rng.normal(0.0, 0.10, 3))
        w *= np.exp(rng.normal(0.0, 0.10, 3))
        c += rng.normal(0.0, 0.008, 3)

        # Beat amplitude B_k, including respiratory modulation.
        B_k = B_0 * np.exp(rng.normal(0.0, 0.15)) * (
            1.0 + a_resp * np.sin(2*np.pi*f_resp*t_k + theta_resp + 1.0))

        # t_{k+1} = t_k + T_k; only use samples in this beat.
        t_next = t_k + T_k
        mask = (t >= t_k) & (t < t_next)
        x[mask] = x_k(t[mask], t_k, T_k, B_k, A, c, w)
        t_k = t_next
    return t, x


def add_noise(t, x, fs=100, B_0=1.0, seed=43):
    """Optional baseline drift, Gaussian noise and motion artifacts.

    Relative amplitude ranges follow the original generator (which uses
    nominal amplitude 1000 and noise0=11.5). Separate RNG for clarity.
    """
    from scipy import signal
    rng = np.random.default_rng(seed)
    x_noisy = x.copy()
    for _ in range(rng.integers(1, 4)):
        x_noisy += rng.uniform(0.05, 0.8)*B_0 * np.sin(
            2*np.pi*rng.uniform(0.03, 0.3)*t + rng.uniform(0, 2*np.pi))
    sigma = 0.0115 * B_0 * np.exp(rng.uniform(np.log(0.5), np.log(3.0)))
    x_noisy += rng.normal(0.0, sigma, len(t))
    for _ in range(rng.poisson(1.0)):
        if len(t) < 160:
            break
        start = int(rng.integers(0, len(t)-150))
        L = int(rng.integers(30, 150))
        sos = signal.butter(2, [0.5, 5.0], btype='bandpass', fs=fs, output='sos')
        art = signal.sosfilt(sos, rng.normal(0.0, 1.0, L+100))[100:]
        art /= max(art.std(), 1e-6)
        x_noisy[start:start+L] += art * B_0 * rng.uniform(0.5, 2.0)*np.hanning(L)
    return x_noisy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--noise', action='store_true', help='add realistic disturbances')
    parser.add_argument('--save', action='store_true', help='save plots and CSV alongside script')
    parser.add_argument('--no-show', action='store_true', help='do not open plot windows')
    args = parser.parse_args()

    fs = 100
    # Fig. 3: the first base template, before normalization in Eq. (6).
    A, c, w = P[0].T
    phi = phi_grid
    fig1, ax = plt.subplots(figsize=(7, 4))
    for j in range(3):
        ax.plot(phi, gaussian(phi, A[j], c[j], w[j]), '--', label=f'Gaussian {j+1}')
    ax.plot(phi, g(phi, A, c, w), linewidth=2, label=r'Pulse template $g(\phi)$')
    ax.set(xlabel=r'Normalized beat phase $\phi$', ylabel='Amplitude (a.u.)', xlim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend()
    fig1.tight_layout()

    t, x = generate_ppg(fs=fs, duration=12.0, hr=75.0, B_0=1.0, seed=42)
    fig2, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(t, x, label='Clean synthetic PPG', linewidth=1.5)
    if args.noise:
        x_noisy = add_noise(t, x, fs=fs)
        ax.plot(t, x_noisy, label='PPG with disturbances', alpha=0.8)
    ax.set(xlabel='Time (s)', ylabel='Amplitude (a.u.)', xlim=(0, 12))
    ax.grid(alpha=0.2)
    ax.legend()
    fig2.tight_layout()

    if args.save:
        out = Path(__file__).resolve().parent
        fig1.savefig(out/'ppg_gaussian_template.png', dpi=200)
        fig2.savefig(out/'ppg_synthetic_signal.png', dpi=200)
        data = np.column_stack((t, x, x_noisy)) if args.noise else np.column_stack((t, x))
        header = 'time_s,ppg_clean,ppg_noisy' if args.noise else 'time_s,ppg_clean'
        np.savetxt(out/'ppg_synthetic_signal.csv', data, delimiter=',', header=header, comments='')
    if not args.no_show:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    main()
