# PeakNet training archive

Each experiment directory retains its original internal layout. Run the original commands from that directory. Saved results are development evidence, not independent clinical validation.

| Directory | Contents |
|---|---|
| v15-overlap-loss | Synthetic training, temporal overlap penalty ablation, weights, logs and results |
| v18-real-finetuning | Original 23-recording dataset and reviews, real fine-tune, 27-recording experimental v2 branch, public datasets and historical PeakPairNet preparation |
| v19-multidomain | Multi-domain QAT scripts, data, reference, all nine runs and exports, runs_v19/per_run.csv |
| v20-filter-augmentation | Filter augmentation scripts and audit, all twelve runs/exports, runs_v20/per_run.csv |
| final-model/verified-b1009 | Matching v20 B-1009 checkpoint, export, golden vectors, manifest and metrics |
| final-model/alternate-d1009 | Separate v20 D-1009 checkpoint, export, golden vectors, manifest and metrics |

The v20 B arm has 10% nominal filter augmentation; D has 50%. Both use 18 synthetic / 6 MAX30102 / 8 public windows per batch. The B arm label in v20 is NOT the same experimental factor as the B domain mixture in v19.

The original misspelled directory trianing-PPG-BP is retained to avoid breaking relative paths. Two historical review files not otherwise available are preserved in its legacy-review subdirectory. The final-model snapshots are convenience copies; canonical records remain in runs_v20. Keep each model, checkpoint, manifest and golden vectors together.
