# v15 cross-class overlap experiment — results

## Provenance and controls

- Original training data generator: `tools/negative_training_data.py`, not the newer shoulder-focused v16 synthetic dataset.
- Four groups: dual (40%), weak secondary (25%), systolic-only (25%), noise-only (10%) at record level, with actual seeded counts recorded in `training_metrics.json`.
- Training: 1,800 windows, validation: 600 windows, 100 Hz, 256 samples/window; 6 FP32 epochs + 6 QAT epochs. The initial checkpoint and calibration workflow are copied from v15.
- A run with λ=0 yielded the **same SHA-256 model-header digest** as the original v15 firmware: `34a06bae974392f1628f2704988ce83b13c0284214b6d21d1a593ecc59bedb68`.
- The only algorithmic addition is a cross-class exclusion term within ±8 samples of predicted S, with D-ground-truth masking; it does not modify the Noodle2 inference graph.

## Validation from original seeded dataset

| Model | QAT validation weighted BCE | QAT validation overlap term | Noodle2 test |
|---|---:|---:|---|
| v15 (λ=0) | 0.56103 | 0.04221 | Reproduced |
| λ=0.20 | 0.56055 | 0.03799 | PASS |
| λ=0.50 | 0.56101 | 0.03410 | PASS |

The overlap term numbers are on the *validation windows*, and use the same measurement code on each candidate. Lower values do not guarantee improved landmark detection. Model selection used the full training objective, not BCE alone.

## Identical Noodle2 INT8 evaluation

The `results_full/` study used 168 fixed synthetic records across 7 scenarios × 6 heart rates × 4 virtual profiles, duration 10 s each, plus 10 **unlabeled** physical MAX30102 SD recordings. All three models use the *same waveform windows*, with their own frozen INT8 input scales, the same decoder threshold and exact Noodle2 C++ inference. D labels in simulation are generator-defined.

| Test | v15 original | λ=0.20 | λ=0.50 |
|---|---:|---:|---:|
| Weak-secondary D F1 (simulated) | 0.925 | 0.921 | 0.923 |
| Familiar D F1 (simulated) | 0.915 | 0.917 | 0.914 |
| High-noise D F1 (simulated) | 0.883 | 0.875 | 0.894 |
| Absent-secondary false D/min (simulated) | 22.46 | 22.46 | 21.48 |
| Real unlabeled D candidates/min | 64.06 | 64.06 | 63.28 |
| Real unlabeled D within 80 ms of S | 25.6% | 24.4% | 25.9% |

Note that **overlapping candidates are counted as within ±80 ms**, and a near-coincident pair is not automatically a false detection without a labeled reference. Synthetic F1 is only for the simulated Gaussian-component centers, with ±100 ms matching tolerance; F1 for a scenario with no D target is undefined. Real metrics are counts rather than precision or recall.

## Interpretation

This experiment does **not** establish that the overlap-regularized candidate outperforms v15 on real PPG. λ=0.20 only reduces real overlapping D candidates by ~1.2 percentage points, while keeping real D candidate rate unchanged. λ=0.50 has no clear real overlap benefit. We therefore do **not** replace v15's deployed raw-IR model.

The near-coincident S/D problem seen when v15 was fed *Tustin-filtered* IR is a separate input-domain change; neither candidate was trained on filtered inputs. Without real S/D reference annotations, cross-class loss adjustments might hide true secondary peaks as readily as false ones. The next important experiment is collecting annotated paired raw signals and comparing logits/decoder decisions before flashing.
