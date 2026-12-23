
import csv
import io
import json
import random
import zipfile
from pathlib import Path

from scipy.io import loadmat

SEED = 20261125

# PPG-BP: select one annotated recording per subject.
with zipfile.ZipFile("PPG-BP_annot.zip") as z:
    data = loadmat(
        io.BytesIO(z.read("PPG-BP_ref1.mat")),
        squeeze_me=True,
        struct_as_record=False,
    )["ppg_data"]

recordings = sorted(str(x.name) for x in data.flat)
subjects = sorted({r.split("_")[0] for r in recordings})

assert len(recordings) == 219
assert len(subjects) == 219

random.Random(SEED).shuffle(subjects)

subject_split = {}
for split, selected in (
    ("train", subjects[:153]),
    ("val", subjects[153:175]),
    ("test", subjects[175:]),
):
    for subject in selected:
        subject_split[subject] = split

with open("peakpairnet_ppgbp_split.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["recording", "subject", "split"])
    for r in recordings:
        subject = r.split("_")[0]
        w.writerow([r, subject, subject_split[subject]])

# MAX30102: preserve our selected recording-level split.
review = json.loads(Path("manual_review_v2.json").read_text())
decisions = review["decisions"]

val = {"PPG0004.CSV", "PPG0001.CSV", "PPG0006.CSV"}
test = {
    "PPG0030.CSV", "PPG0018.CSV", "PPG0031.CSV",
    "PPG0019.CSV", "PPG0011.CSV",
}

assert len(decisions) == 27
assert val.isdisjoint(test)
assert val | test <= set(decisions)

with open("peakpairnet_max30102_split.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["recording", "split", "n_beats", "n_dp", "n_dn"])
    for name, record in sorted(decisions.items()):
        split = "val" if name in val else "test" if name in test else "train"
        beats = list(record["beats"].values())
        w.writerow([
            name, split, len(beats),
            sum(b.get("d_confirmed") is not None for b in beats),
            sum(b.get("dn_confirmed") is not None for b in beats),
        ])

print("PPG-BP: 153 train / 22 val / 44 test subjects")
print("MAX30102: 19 train / 3 val / 5 test recordings")
print("Split manifests generated.")

