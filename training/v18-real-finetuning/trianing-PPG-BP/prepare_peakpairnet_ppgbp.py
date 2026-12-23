
import argparse
import csv
import io
import random
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

FS = 100
WINDOW = 256
SEED = 20261125
REVIEW_TOLERANCE = 0.010  # 10 ms


def load_mat(z, path, key):
    data = loadmat(
        io.BytesIO(z.read(path)),
        squeeze_me=True,
        struct_as_record=False,
    )
    return np.atleast_1d(data[key]).ravel()


def landmark_times(record, field):
    try:
        raw = getattr(getattr(record.annot, field), "t")
        values = np.asarray(raw, dtype=float).reshape(-1)
        return sorted(float(t) for t in values if np.isfinite(t))
    except (AttributeError, TypeError, ValueError):
        return []


def consensus(a, b):
    """Match independent annotators, never reuse a match."""
    used = set()
    matched = []

    for t in a:
        candidates = [
            (abs(t - v), i, v)
            for i, v in enumerate(b)
            if i not in used
        ]
        if not candidates:
            continue

        diff, i, v = min(candidates)
        if diff <= REVIEW_TOLERANCE:
            used.add(i)
            matched.append((0.5 * (t + v), diff * 1000))

    return sorted(matched)


def choose_pair(mg, pc):
    s = consensus(
        landmark_times(mg, "pk"),
        landmark_times(pc, "pk"),
    )
    dn = consensus(
        landmark_times(mg, "dn"),
        landmark_times(pc, "dn"),
    )

    # Use one matched, complete S->DN pair per subject.
    for i, (ts, es) in enumerate(s):
        next_s = s[i + 1][0] if i + 1 < len(s) else float("inf")
        possible = [
            (td, ed) for td, ed in dn
            if 0.05 <= td - ts <= 0.9 and td < next_s
        ]
        if possible:
            td, ed = possible[0]
            return ts, td, es, ed

    return None


def make_sample(raw, fs, ts, te):
    if abs(fs - 1000.0) > 0.01:
        raise ValueError(f"Unexpected source rate: {fs}")

    # Proper anti-aliasing from 1000 Hz to 100 Hz.
    sig = resample_poly(raw, 1, 10).astype(np.float32)

    s = int(round(ts * FS))
    e = int(round(te * FS))

    if not (0 <= s < e < len(sig)):
        raise ValueError("Landmark outside resampled recording")

    # Most recordings are ~210 samples; long records are cropped.
    start = max(0, min(s - 40, max(0, len(sig) - WINDOW)))

    if e >= start + WINDOW:
        raise ValueError("Paired interval does not fit in 256 samples")

    crop = sig[start:start + WINDOW]
    normalized = (
        crop - crop.mean()
    ) / max(float(crop.std()), 1e-6)

    x = np.zeros(WINDOW, dtype=np.float32)
    valid = np.zeros(WINDOW, dtype=np.uint8)

    n = len(normalized)
    x[:n] = normalized
    valid[:n] = 1

    return x, valid, s - start, e - start, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot", default="PPG-BP_annot.zip")
    ap.add_argument("--split", default="peakpairnet_ppgbp_split.csv")
    ap.add_argument("--out", default="peakpairnet_data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.split, newline="") as f:
        partitions = {
            row["recording"]: row
            for row in csv.DictReader(f)
        }

    with zipfile.ZipFile(args.annot) as z:
        signals = load_mat(z, "PPG-BP_ref1.mat", "ppg_data")
        mg = load_mat(
            z,
            "MGfinal_PPG-BP_annot/MGfinal_PPG-BP_annot.mat",
            "fiducial_annot",
        )
        pc = load_mat(
            z,
            "PCfinal_PPG-BP_annot/PCfinal_PPG-BP_annot.mat",
            "fiducial_annot",
        )

    mg_by_name = {str(r.name): r for r in mg}
    pc_by_name = {str(r.name): r for r in pc}

    batches = {
        p: {"x": [], "valid": [], "s": [], "e": [], "name": []}
        for p in ("train", "val", "test")
    }
    audit = []

    for rec in signals:
        name = str(rec.name)
        row = partitions.get(name)

        if row is None:
            raise ValueError(f"Missing split assignment: {name}")

        split = row["split"]
        result = {
            "recording": name,
            "subject": row["subject"],
            "split": split,
            "status": "",
            "s": "",
            "e": "",
            "agreement_s_ms": "",
            "agreement_dn_ms": "",
            "valid_samples": "",
        }

        pair = choose_pair(
            mg_by_name[name], pc_by_name[name]
        )

        if pair is None:
            result["status"] = "no_reviewer_consensus_pair"
        else:
            ts, te, es, ee = pair
            try:
                x, valid, s, e, n = make_sample(
                    np.asarray(rec.sig, dtype=np.float32).ravel(),
                    float(rec.fs), ts, te
                )
                batch = batches[split]
                batch["x"].append(x)
                batch["valid"].append(valid)
                batch["s"].append(s)
                batch["e"].append(e)
                batch["name"].append(name)

                result.update(
                    status="ok",
                    s=s,
                    e=e,
                    agreement_s_ms=round(es, 3),
                    agreement_dn_ms=round(ee, 3),
                    valid_samples=n,
                )
            except ValueError as exc:
                result["status"] = str(exc)

        audit.append(result)

    with open(out / "annotation_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)

    for split, batch in batches.items():
        x = np.asarray(batch["x"], dtype=np.float32)
        valid = np.asarray(batch["valid"], dtype=np.uint8)

        if x.size == 0:
            x = np.empty((0, WINDOW), np.float32)
            valid = np.empty((0, WINDOW), np.uint8)

        np.savez_compressed(
            out / f"ppgbp_{split}.npz",
            x=x[:, None, :],       # NCHW-like: N, C, T
            valid=valid,          # input/padding validity
            s=np.asarray(batch["s"], dtype=np.int64),
            e=np.asarray(batch["e"], dtype=np.int64),
            names=np.asarray(batch["name"]),
        )

    # Inspect TRAIN subjects only; don't tune against the test set.
    train = batches["train"]
    rng = random.Random(SEED)
    indices = rng.sample(
        range(len(train["x"])),
        min(12, len(train["x"]))
    )

    if indices:
        fig, axes = plt.subplots(4, 3, figsize=(13, 9))
        for ax in axes.flat:
            ax.set_visible(False)

        for ax, i in zip(axes.flat, indices):
            ax.set_visible(True)
            x = train["x"][i]
            n = int(train["valid"][i].sum())
            s, e = train["s"][i], train["e"][i]

            ax.plot(np.arange(n) / FS, x[:n], lw=1.2)
            ax.axvline(s / FS, color="tab:red", label="S")
            ax.axvline(e / FS, color="tab:green", label="E=DN")
            ax.axvspan(s / FS, e / FS, alpha=0.1)
            ax.set_title(train["name"][i], fontsize=10)
            ax.grid(alpha=0.2)

        fig.tight_layout()
        fig.savefig(out / "ppgbp_train_qc.png", dpi=150)
        plt.close(fig)

    print("Original subjects:", len(signals))
    print("Annotation audit:", dict(Counter(r["status"] for r in audit)))
    for split, batch in batches.items():
        print(f"{split:5s}: {len(batch['x']):3d} usable S->DN pairs")
    print("Output:", out.resolve())


if __name__ == "__main__":
    main()

