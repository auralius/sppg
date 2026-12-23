
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path("peakpairnet_data")
FS = 100
WINDOW = 256

# Review thresholds only; these do NOT remove training data.
SHORT_MS = 120
LONG_MS = 500
S_PEAK_TOLERANCE = 4  # samples, 40 ms


def load_split(split):
    path = DATA / f"ppgbp_{split}.npz"
    with np.load(path, allow_pickle=False) as z:
        x = z["x"].astype(np.float32)
        valid = z["valid"].astype(bool)
        s = z["s"].astype(int)
        e = z["e"].astype(int)
        names = z["names"].astype(str)

    n = len(names)
    assert x.shape == (n, 1, WINDOW), x.shape
    assert valid.shape == (n, WINDOW), valid.shape
    assert s.shape == e.shape == (n,)
    assert len(set(names)) == n
    assert np.isfinite(x).all()

    return x, valid, s, e, names


def audit_split(split):
    x, valid, s, e, names = load_split(split)
    rows = []
    flagged = []

    for i, name in enumerate(names):
        n_valid = int(valid[i].sum())

        # Padding is valid only at the end of the window.
        padding_ok = (
            valid[i, :n_valid].all()
            and not valid[i, n_valid:].any()
        )

        pair_ok = 0 <= s[i] < e[i] < n_valid
        interval_ms = int((e[i] - s[i]) * 1000 / FS)

        flags = []
        if not padding_ok:
            flags.append("invalid_padding")
        if not pair_ok:
            flags.append("invalid_pair")

        if pair_ok:
            if interval_ms < SHORT_MS:
                flags.append("short_interval")
            if interval_ms > LONG_MS:
                flags.append("long_interval")

            # Alignment diagnostic only. Do not move the label.
            lo = max(0, s[i] - 8)
            hi = min(n_valid, s[i] + 9)
            local_peak = lo + int(np.argmax(x[i, 0, lo:hi]))
            peak_error = local_peak - s[i]

            if abs(peak_error) > S_PEAK_TOLERANCE:
                flags.append("s_peak_offset")
        else:
            peak_error = None

        row = {
            "split": split,
            "recording": name,
            "s_sample": int(s[i]),
            "e_sample": int(e[i]),
            "interval_ms": interval_ms,
            "valid_samples": n_valid,
            "s_peak_offset_samples": peak_error,
            "flags": "|".join(flags) if flags else "ok",
        }
        rows.append(row)

        if flags:
            flagged.append((row, x[i, 0], n_valid))

    values = np.array(
        [r["interval_ms"] for r in rows
         if "invalid_pair" not in r["flags"]],
        dtype=float,
    )

    print(f"\n{split.upper()} ({len(rows)} pairs)")
    if len(values):
        print(f"  Min:    {values.min():.0f} ms")
        print(f"  P05:    {np.percentile(values, 5):.0f} ms")
        print(f"  Median: {np.median(values):.0f} ms")
        print(f"  P95:    {np.percentile(values, 95):.0f} ms")
        print(f"  Max:    {values.max():.0f} ms")
    print(f"  Flagged for review: {len(flagged)}")

    return rows, values, flagged


def main():
    DATA.mkdir(exist_ok=True)
    all_rows = []
    distributions = {}
    flagged = []

    # Deliberately do NOT inspect the held-out test partition.
    for split in ("train", "val"):
        rows, values, suspects = audit_split(split)
        all_rows.extend(rows)
        distributions[split] = values
        flagged.extend(suspects)

    with (DATA / "interval_audit_trainval.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(all_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(all_rows)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.arange(0, 811, 20)

    for split, values in distributions.items():
        ax.hist(
            values, bins=bins, alpha=0.5,
            label=f"{split} (n={len(values)})",
        )

    ax.axvline(SHORT_MS, ls="--", color="tab:red")
    ax.axvline(LONG_MS, ls="--", color="tab:red")
    ax.set_xlabel("S to E interval (ms)")
    ax.set_ylabel("Number of annotated pairs")
    ax.set_title("PeakPairNet: PPG-BP S-to-DN intervals")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(DATA / "interval_distribution.png", dpi=150)
    plt.close(fig)

    # Plot suspicious annotations for manual QC.
    if flagged:
        flagged.sort(
            key=lambda item: (
                "invalid" not in item[0]["flags"],
                item[0]["interval_ms"],
            )
        )
        examples = flagged[:12]
        fig, axes = plt.subplots(4, 3, figsize=(13, 10))

        for ax in axes.flat:
            ax.set_visible(False)

        for ax, (r, waveform, n_valid) in zip(
            axes.flat, examples
        ):
            ax.set_visible(True)
            t = np.arange(n_valid) / FS
            ax.plot(t, waveform[:n_valid], lw=1.2)
            ax.axvline(r["s_sample"] / FS, color="tab:red")
            ax.axvline(r["e_sample"] / FS, color="tab:green")
            ax.set_title(
                f'{r["recording"]}: {r["interval_ms"]} ms\n'
                f'{r["flags"]}',
                fontsize=9,
            )
            ax.grid(alpha=0.2)

        fig.tight_layout()
        fig.savefig(DATA / "interval_review.png", dpi=150)
        plt.close(fig)

    print("\nSaved:")
    print("  interval_audit_trainval.csv")
    print("  interval_distribution.png")
    if flagged:
        print("  interval_review.png")

    # Never automatically discard flagged examples.
    print("\nNo labels or dataset splits were modified.")


if __name__ == "__main__":
    main()

