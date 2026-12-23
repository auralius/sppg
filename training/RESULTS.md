# V2 evaluation summary

| Metric | Frozen v18 real-finetuned | Experimental v2 |
|---|---:|---:|
| Held-out S masked weighted BCE (QAT) | 0.48704 | **0.46403** |
| Held-out D masked weighted BCE (QAT) | 0.34774 | **0.32180** |
| Synthetic validation weighted BCE (QAT) | **0.56247** | 0.56269 |
| Held-out true D (Noodle2 INT8) | 10 | **13** |
| False D (Noodle2 INT8) | **30** | 32 |
| Missed D (Noodle2 INT8) | 5 | **2** |
| D precision | 0.2500 | **0.2889** |
| D recall | 0.6667 | **0.8667** |
| D F1 | 0.3636 | **0.4333** |
| S pseudo-reference matches | 49/49 | 49/49 |

## Important interpretation

- 15 held-out D positive events in the scored center regions, of which 8 are from **new PPG0031** and 7 from the original five holdouts.
- On PPG0031, the frozen model finds 5 of 8 and v2 finds 7 of 8, with 0 false D events *after* the 80-ms guard for both.
- Across the original five heldouts, the frozen model has 5 TP/30 FP/2 FN; v2 has 6 TP/32 FP/1 FN. False D predictions on shoulder-only beats remain a weakness.
- One human annotator; most S positions were algorithmically proposed. No independent-subject evaluation or hardware run. Never claim v2 is a proven improved firmware release.

Full per-record statistics: `results/heldout_int8_events_v2.csv`. Full training loss history: `models/real_finetuned_v2_candidate/training_metrics.json`.
