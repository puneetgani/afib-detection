# Atrial fibrillation detection on MIT-BIH (mitdb + afdb) with NSTDB noise stress testing

Inter-patient (subject-split) AFib detection from single-lead ECG, using MIT-BIH Arrhythmia (mitdb), MIT-BIH Atrial
Fibrillation (afdb) and MIT-BIH Noise Stress Test (nstdb) from PhysioNet. All three databases are open access.
**This repository contains code and the trained model weights** (see [`models/README.md`](models/README.md)); no PhysioNet signals or annotations are included.

## Headline results (held-out test subjects, never used for training, tuning or model selection)

| Model | Test acc | Se | Sp | PPV | F1 | AUROC |
|---|---|---|---|---|---|---|
| **Best GBM, A_osea_w30_ctx1-3-10** (30 s, OSEA beats, multi-scale context) | **97.46 %** | 99.83 % | 94.76 % | 95.59 % | 97.66 % | 0.999 |
| CNN 1D ResNet, B_cnn_w10 (10 s) | 95.47 % | 98.92 % | 91.62 % | 92.94 % | 95.84 % | 0.993 |
| Ensemble (10 s GBM + CNN) | 98.41 % | 99.40 % | 97.31 % | 97.63 % | 98.50 % | 0.998 |
| Reference beats (upper bound), A_ref_w30 | 97.01 % | 96.69 % | 97.38 % | 97.68 % | 97.18 % | 0.996 |

The **99 % target was not reached** under inter-patient evaluation. A random *window-level* split of the same
features reaches 99.0–99.5 %, which shows how much a leaky split inflates accuracy (see below).

Model selection used only the development-subject CV: the best deployable model by mean subject-grouped 5-fold CV
accuracy is A_osea_w30_ctx1-3-10 (CV 98.71 % ± 1.24). Its held-out test accuracy is lower (97.46 %). The noise-augmented
variant A_osea_aug_w30_ctx1-3-10 scored 98.82 % on the test set but only 98.44 % on CV, and was therefore **not** selected.
Choosing it because of its test score would be tuning on the test set.

> **These results are not regulatory evidence.** The models above were trained on MIT-BIH records, and the
> MIT-BIH Arrhythmia and NST databases are the ANSI/AAMI EC57 test sets. For the EC57 evaluation see the next
> section.

## ANSI/AAMI EC57 evaluation (regulatory track)

The EC57 model `E57_ptd*` is trained and tuned on **afdb + ltafdb only**. It is then tested once, as EC57
requires, on all 44 non-paced MIT-BIH records and the 12 NST records (5-min learning period, per-record
reporting, gross and average aggregates).

* Report: [`docs/regulatory/EC57_REPORT.md`](docs/regulatory/EC57_REPORT.md) (generated)
* Disclosures required by EC57: [`docs/regulatory/EC57_DISCLOSURES.md`](docs/regulatory/EC57_DISCLOSURES.md)
* What is still missing for an FDA submission: [`docs/regulatory/REGULATORY_GAPS.md`](docs/regulatory/REGULATORY_GAPS.md)
* Code: `src/afib_detect/ec57.py` (EC57 comparisons, tests in `tests/test_ec57.py`), `scripts/train_ec57.py`

```
# PhysioNet ltafdb 1.0.0 into data/ltafdb (in addition to mitdb, afdb, nstdb)
PYTHONPATH=src:scripts python scripts/train_ec57.py            # features -> CV -> frozen model -> EC57 test
```

## Data and preprocessing
* Databases: mitdb (48 records, 360 Hz), afdb (23 records with signal, 250 Hz; 00735 and 03665 have no signal),
  nstdb noise records em / ma / bw (360 Hz). Download them into \`data/\` with
  \`wfdb.dl_database("mitdb", "data/mitdb")\` (and the same for afdb and nstdb), or with \`wget -r -np -nH --cut-dirs=3\`.
* Everything is resampled to **128 Hz** (\`scipy.signal.resample_poly\`). Only the **first channel** is used
  (MLII in mitdb, ECG1 in afdb). For the RR/HRV features the signal is band-passed at 0.5–40 Hz.
* Rhythm labels come from the rhythm-change annotations (\`aux_note\` \`(AFIB\`, \`(AFL\`, \`(N\`, ...).
  **Atrial flutter (AFL) is treated as a separate class**: every window that contains any AFL is dropped, so AFL is
  neither a positive nor a negative. Windows before the first rhythm annotation are dropped as well.
* Windows are non-overlapping and either **10 s** or **30 s** long. A window is **AF if at least 50 %** of its samples are
  AFIB. It is **non-AF only if it contains no AFIB at all**. Windows with some AFIB but less than 50 % are ambiguous
  transitions and are dropped from training and scoring.
* Subjects: mitdb records 201 and 202 come from the same patient, so they are grouped together. Paced mitdb records
  (102, 104, 107, 217) are kept; 107 and 217 fell into the test set.
* Noise: for each NSTDB noise type and SNR (24, 12, 6, 0 dB), the noise is added with a random offset. It is scaled
  so that 10·log10(S/N) equals the target SNR, with S = (QRS peak-to-peak)²/8 as in NSTDB. Held-out test records are
  evaluated on every noise type and SNR. Development records get one random noise type per SNR, which is used for
  noise augmentation (\`_aug\` models).

## Models
* **Model A, RR/HRV + LightGBM.** Features per window: number of beats, mean and median RR, SDNN, RMSSD, normalised
  RMSSD, pNN20, pNN50, CoV, median and IQR of |ΔRR|, sample entropy (m=1, r=30 ms), COSEn, turning-point ratio,
  Poincaré SD1, SD2 and SD1/SD2, Shannon entropy of the RR distribution, fraction and maximum of large ΔRR,
  a **P-wave absence proxy** (coherence of the ensemble-averaged P region, correlation with the P template), QRS-template
  correlation, and heart rate. The median of the features over ±k neighbouring windows of the same record is appended
  as context (k=1 by default; the multi-scale variants add k=3 and k=10, i.e. ±1.5–5 min at 30 s).
  Probabilities are median-filtered over ±k windows; k and the decision threshold are chosen **only on validation
  folds** (the out-of-fold predictions of the other development folds).
* **Beat front ends** for Model A: reference annotations (\`ref\`, an upper bound that is not deployable),
  \`wfdb.processing.xqrs\`, and **OSEA from newOseaClassifier** (\`osea\`, see credit below). The OSEA beat types
  (fraction of PVC and of unknown beats) are added as features for the OSEA variant.
* **Model B, 1D ResNet CNN** (PyTorch, CPU) on raw 10 s windows. It is trained with on-the-fly NSTDB noise
  augmentation. CPU only (no GPU present); trained on a subsample of up to 12 000 windows per CV fold and
  20 000 for the final model, using a compact ResNet (widths 16/32/64/64).
* **Ensemble**: average probability of the best 10 s GBM (by CV) and the CNN.

## Evaluation protocol
* Split **by subject**, never by window: 20 % of subjects are held out as the final test set, stratified by database
  and by whether the mitdb subject has AF. The remaining subjects are split into 5 subject-grouped CV folds.
* Test subjects (14): afdb 06426, 07910, 08215, 08219, 08455; mitdb 107, 113, 114, 118, 123, 213, 217, 222, 232.

## Results

### Inter-patient results (window level, kept windows)

CV = 5-fold subject-grouped CV on development subjects (mean ± sd of fold accuracy; other metrics pooled). Test = held-out subjects, never used for training or tuning.

| Model | CV acc | CV Se | CV Sp | CV F1 | Test acc | Test Se | Test Sp | Test PPV | Test F1 | Test AUROC | k | thr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_ref_w10 | 97.52 ± 1.36 | 95.20 | 98.40 | 95.97 | 95.99 | 96.68 | 95.22 | 95.76 | 96.22 | 0.994 | 5 | 0.40 |
| A_xqrs_w10 | 97.50 ± 1.24 | 97.97 | 97.12 | 96.17 | 95.98 | 99.53 | 92.02 | 93.30 | 96.31 | 0.998 | 5 | 0.16 |
| A_xqrs_aug_w10 | 97.88 ± 1.38 | 97.72 | 97.74 | 96.63 | 97.09 | 99.54 | 94.35 | 95.16 | 97.30 | 0.998 | 5 | 0.23 |
| A_osea_w10 | 97.78 ± 1.27 | 98.08 | 97.59 | 96.67 | 95.40 | 99.80 | 90.49 | 92.13 | 95.81 | 0.997 | 5 | 0.18 |
| A_osea_aug_w10 | 97.26 ± 1.25 | 96.23 | 97.60 | 95.73 | 95.03 | 99.75 | 89.77 | 91.58 | 95.49 | 0.997 | 5 | 0.13 |
| A_ref_w30 | 97.59 ± 1.36 | 95.35 | 98.47 | 96.12 | 97.01 | 96.69 | 97.38 | 97.68 | 97.18 | 0.996 | 2 | 0.44 |
| A_xqrs_w30 | 97.57 ± 1.74 | 97.12 | 97.57 | 96.18 | 97.24 | 99.28 | 94.92 | 95.70 | 97.46 | 0.998 | 2 | 0.15 |
| A_xqrs_aug_w30 | 98.21 ± 1.42 | 97.43 | 98.41 | 97.14 | 98.44 | 98.96 | 97.84 | 98.12 | 98.54 | 0.999 | 1 | 0.23 |
| A_osea_w30 | 98.56 ± 1.20 | 97.94 | 98.71 | 97.70 | 97.49 | 99.86 | 94.79 | 95.62 | 97.69 | 0.998 | 1 | 0.30 |
| A_osea_aug_w30 | 98.09 ± 1.33 | 97.12 | 98.39 | 96.96 | 97.78 | 99.71 | 95.58 | 96.25 | 97.95 | 0.998 | 2 | 0.16 |
| B_cnn_w10 | 81.20 ± 9.94 | 86.76 | 78.05 | 75.17 | 95.47 | 98.92 | 91.62 | 92.94 | 95.84 | 0.993 | 5 | 0.35 |
| A_osea_w30_ctx1-3 | 98.55 ± 1.31 | 97.63 | 98.85 | 97.67 | 97.07 | 99.88 | 93.87 | 94.89 | 97.32 | 0.998 | 1 | 0.18 |
| A_osea_aug_w30_ctx1-3 | 98.09 ± 1.02 | 97.72 | 98.12 | 97.01 | 97.64 | 99.80 | 95.18 | 95.94 | 97.83 | 0.999 | 1 | 0.05 |
| A_osea_w30_ctx1-3-10 | 98.71 ± 1.24 | 97.91 | 98.97 | 97.93 | 97.46 | 99.83 | 94.76 | 95.59 | 97.66 | 0.999 | 1 | 0.22 |
| A_osea_aug_w30_ctx1-3-10 | 98.44 ± 1.36 | 97.28 | 98.84 | 97.48 | 98.82 | 99.74 | 97.77 | 98.08 | 98.90 | 0.999 | 1 | 0.22 |
| A_osea_w10_ctx1-3 | 98.22 ± 0.92 | 97.80 | 98.28 | 97.19 | 96.28 | 99.74 | 92.42 | 93.62 | 96.58 | 0.998 | 5 | 0.16 |
| A_osea_aug_w10_ctx1-3 | 97.31 ± 1.07 | 96.52 | 97.53 | 95.82 | 95.59 | 99.67 | 91.04 | 92.54 | 95.98 | 0.998 | 5 | 0.08 |
| A_osea_w10_ctx1-3-10 | 97.85 ± 1.03 | 96.94 | 98.11 | 96.58 | 96.70 | 99.74 | 93.32 | 94.33 | 96.96 | 0.998 | 3 | 0.18 |
| A_osea_aug_w10_ctx1-3-10 | 97.09 ± 1.20 | 95.98 | 97.44 | 95.44 | 96.53 | 99.72 | 92.97 | 94.06 | 96.81 | 0.999 | 3 | 0.05 |
| A_xqrs_w30_ctx1-3 | 98.12 ± 1.50 | 97.27 | 98.36 | 97.00 | 97.23 | 98.79 | 95.44 | 96.11 | 97.43 | 0.998 | 1 | 0.43 |
| A_xqrs_aug_w30_ctx1-3 | 98.21 ± 1.78 | 97.07 | 98.61 | 97.14 | 98.19 | 98.68 | 97.64 | 97.94 | 98.31 | 0.999 | 1 | 0.20 |
| A_xqrs_w30_ctx1-3-10 | 98.48 ± 1.34 | 98.67 | 98.22 | 97.59 | 96.71 | 98.94 | 94.17 | 95.08 | 96.97 | 0.998 | 1 | 0.19 |
| A_xqrs_aug_w30_ctx1-3-10 | 98.30 ± 1.57 | 97.23 | 98.70 | 97.31 | 98.25 | 98.76 | 97.67 | 97.97 | 98.37 | 0.999 | 1 | 0.23 |
| ENS_A_osea_w10_ctx1-3+B_cnn_w10 | 95.18 ± 4.50 | 95.06 | 95.50 | 93.16 | 98.41 | 99.40 | 97.31 | 97.63 | 98.50 | 0.998 | 5 | 0.51 |

### Held-out test confusion matrices (rows: true non-AF / AF)

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| A_ref_w10 | 8904 | 447 | 346 | 10087 |
| A_xqrs_w10 | 8605 | 746 | 49 | 10384 |
| A_xqrs_aug_w10 | 8823 | 528 | 48 | 10385 |
| A_osea_w10 | 8462 | 889 | 21 | 10412 |
| A_osea_aug_w10 | 8394 | 957 | 26 | 10407 |
| A_ref_w30 | 2971 | 80 | 115 | 3362 |
| A_xqrs_w30 | 2896 | 155 | 25 | 3452 |
| A_xqrs_aug_w30 | 2985 | 66 | 36 | 3441 |
| A_osea_w30 | 2892 | 159 | 5 | 3472 |
| A_osea_aug_w30 | 2916 | 135 | 10 | 3467 |
| B_cnn_w10 | 8567 | 784 | 113 | 10320 |
| A_osea_w30_ctx1-3 | 2864 | 187 | 4 | 3473 |
| A_osea_aug_w30_ctx1-3 | 2904 | 147 | 7 | 3470 |
| A_osea_w30_ctx1-3-10 | 2891 | 160 | 6 | 3471 |
| A_osea_aug_w30_ctx1-3-10 | 2983 | 68 | 9 | 3468 |
| A_osea_w10_ctx1-3 | 8642 | 709 | 27 | 10406 |
| A_osea_aug_w10_ctx1-3 | 8513 | 838 | 34 | 10399 |
| A_osea_w10_ctx1-3-10 | 8726 | 625 | 27 | 10406 |
| A_osea_aug_w10_ctx1-3-10 | 8694 | 657 | 29 | 10404 |
| A_xqrs_w30_ctx1-3 | 2912 | 139 | 42 | 3435 |
| A_xqrs_aug_w30_ctx1-3 | 2979 | 72 | 46 | 3431 |
| A_xqrs_w30_ctx1-3-10 | 2873 | 178 | 37 | 3440 |
| A_xqrs_aug_w30_ctx1-3-10 | 2980 | 71 | 43 | 3434 |
| ENS_A_osea_w10_ctx1-3+B_cnn_w10 | 9099 | 252 | 63 | 10370 |

### NSTDB noise stress test (held-out test subjects; accuracy %, mean of em/ma/bw; per-type in summary.json)

| Model | clean | 24 dB | 12 dB | 6 dB | 0 dB | Se @0 dB | Sp @0 dB |
|---|---|---|---|---|---|---|---|
| A_xqrs_w10 | 95.98 | 95.87 | 94.92 | 89.08 | 79.51 | 87.08 | 71.07 |
| A_xqrs_aug_w10 | 97.09 | 97.03 | 96.41 | 92.23 | 84.40 | 99.58 | 67.46 |
| A_osea_w10 | 95.40 | 95.05 | 94.23 | 91.75 | 81.32 | 99.94 | 60.56 |
| A_osea_aug_w10 | 95.03 | 94.87 | 94.02 | 92.21 | 84.08 | 99.86 | 66.46 |
| A_xqrs_w30 | 97.24 | 97.24 | 96.38 | 89.97 | 79.28 | 83.32 | 74.69 |
| A_xqrs_aug_w30 | 98.44 | 98.38 | 97.95 | 96.43 | 92.15 | 97.79 | 85.73 |
| A_osea_w30 | 97.49 | 97.45 | 96.78 | 94.27 | 83.85 | 99.84 | 65.63 |
| A_osea_aug_w30 | 97.78 | 97.80 | 97.27 | 96.77 | 92.91 | 98.77 | 86.23 |
| B_cnn_w10 | 95.47 | 95.40 | 95.11 | 94.81 | 92.40 | 98.28 | 85.84 |
| A_osea_w30_ctx1-3 | 97.07 | 97.02 | 96.10 | 93.39 | 81.63 | 99.87 | 60.84 |
| A_osea_aug_w30_ctx1-3 | 97.64 | 97.67 | 97.10 | 96.47 | 91.74 | 98.54 | 83.98 |
| A_osea_w30_ctx1-3-10 | 97.46 | 97.43 | 96.61 | 94.15 | 80.47 | 99.89 | 58.33 |
| A_osea_aug_w30_ctx1-3-10 | 98.82 | 98.75 | 98.62 | 98.10 | 94.96 | 98.12 | 91.36 |
| A_osea_w10_ctx1-3 | 96.28 | 96.12 | 95.29 | 92.80 | 81.61 | 99.90 | 61.21 |
| A_osea_aug_w10_ctx1-3 | 95.59 | 95.54 | 94.90 | 93.51 | 86.72 | 99.72 | 72.21 |
| A_osea_w10_ctx1-3-10 | 96.70 | 96.67 | 95.81 | 93.29 | 81.30 | 99.88 | 60.57 |
| A_osea_aug_w10_ctx1-3-10 | 96.53 | 96.49 | 95.98 | 94.71 | 90.27 | 99.38 | 80.11 |
| A_xqrs_w30_ctx1-3 | 97.23 | 97.24 | 96.36 | 88.77 | 80.52 | 80.30 | 80.78 |
| A_xqrs_aug_w30_ctx1-3 | 98.19 | 98.29 | 97.63 | 96.70 | 93.14 | 97.25 | 88.46 |
| A_xqrs_w30_ctx1-3-10 | 96.71 | 96.76 | 95.90 | 87.41 | 75.63 | 75.31 | 76.00 |
| A_xqrs_aug_w30_ctx1-3-10 | 98.25 | 98.37 | 97.82 | 97.01 | 93.94 | 97.85 | 89.48 |
| ENS_A_osea_w10_ctx1-3+B_cnn_w10 | 98.41 | 98.47 | 98.40 | 97.80 | 91.40 | 99.72 | 82.13 |

### Random window-level split (OPTIMISTIC, windows of the same patient in train and test — for comparison only)

| Model | acc | Se | Sp | F1 | AUROC |
|---|---|---|---|---|---|
| windowsplit_A_ref_w10 | 98.40 | 97.27 | 99.08 | 97.85 | 0.999 |
| windowsplit_A_osea_w10 | 99.04 | 99.07 | 99.03 | 98.73 | 0.999 |
| windowsplit_A_ref_w30 | 98.72 | 97.55 | 99.42 | 98.28 | 0.999 |
| windowsplit_A_osea_w30 | 99.47 | 99.48 | 99.47 | 99.30 | 1.000 |

### WFDB-based AF scoring (predicted rhythm written with wfdb.wrann, compared with .atr via wfdb.rdann; EC57-style)

Duration Se/+P and episode Se/+P in %, time accuracy over all annotated time (whole records, transitions and AFL included).

| Model | Set | Python DSe | Python D+P | Python ESe | Python E+P | Time acc | epicmp DSe | epicmp D+P | epicmp ESe | epicmp E+P |
|---|---|---|---|---|---|---|---|---|---|---|
| A_osea_w30_ctx1-3-10 | cv | 97.73 | 94.65 | 73.55 | 85.71 | 97.51 | 97.68 | 95.05 | 72.96 | 86.63 |
| A_osea_w30_ctx1-3-10 | test | 99.81 | 92.29 | 88.52 | 60.71 | 95.70 | 99.88 | 92.77 | 90.00 | 60.71 |
| A_osea_w10_ctx1-3 | cv | 97.76 | 93.68 | 76.09 | 76.62 | 97.17 | 97.67 | 94.45 | 75.56 | 78.57 |
| A_osea_w10_ctx1-3 | test | 99.70 | 91.66 | 86.07 | 51.06 | 95.28 | 99.96 | 92.30 | 87.50 | 51.06 |
| B_cnn_w10 | cv | 86.59 | 64.05 | 73.91 | 62.53 | 80.18 | 86.79 | 65.35 | 73.70 | 63.48 |
| B_cnn_w10 | test | 98.86 | 90.81 | 82.79 | 69.70 | 94.38 | 98.96 | 92.00 | 84.17 | 71.88 |
| A_ref_w30 | cv | 95.24 | 93.75 | 69.57 | 82.46 | 96.45 | 95.12 | 94.06 | 68.89 | 82.94 |
| A_ref_w30 | test | 96.56 | 94.45 | 86.89 | 67.74 | 95.41 | 96.58 | 94.91 | 88.33 | 67.74 |

epicmp columns use the EC57 default (comparison starts 5 min into each record); the -f 0 (whole-record) run is in summary.json.


### QRS detection vs reference beats (wfdb.processing.compare_annotations, 150 ms window)

mitdb reference = cardiologist-audited .atr beats; afdb reference = .qrsc (manually corrected, 2 records) else the unaudited automatic .qrs annotations, so afdb numbers partly measure agreement with another detector.

| Detector | DB | Split | Records | Se | +P | F1 |
|---|---|---|---|---|---|---|
| xqrs | mitdb | cv | 39 | 99.44 | 98.93 | 99.18 |
| xqrs | mitdb | test | 9 | 97.89 | 94.59 | 96.21 |
| xqrs | mitdb | all | 48 | 99.17 | 98.14 | 98.65 |
| xqrs | afdb | cv | 18 | 95.38 | 94.24 | 94.81 |
| xqrs | afdb | test | 5 | 98.79 | 97.41 | 98.10 |
| xqrs | afdb | all | 23 | 96.14 | 94.96 | 95.55 |
| osea | mitdb | cv | 39 | 99.34 | 99.39 | 99.36 |
| osea | mitdb | test | 9 | 99.48 | 99.90 | 99.69 |
| osea | mitdb | all | 48 | 99.36 | 99.48 | 99.42 |
| osea | afdb | cv | 18 | 96.54 | 94.89 | 95.71 |
| osea | afdb | test | 5 | 99.77 | 96.83 | 98.28 |
| osea | afdb | all | 23 | 97.27 | 95.33 | 96.29 |

Noisy held-out test records:

| Detector | Noise | Se | +P | F1 |
|---|---|---|---|---|
| xqrs | bw_0dB | 98.66 | 96.95 | 97.80 |
| xqrs | bw_12dB | 98.73 | 97.21 | 97.96 |
| xqrs | bw_24dB | 98.72 | 97.21 | 97.96 |
| xqrs | bw_6dB | 98.75 | 97.20 | 97.97 |
| xqrs | em_0dB | 89.31 | 62.38 | 73.45 |
| xqrs | em_12dB | 98.27 | 93.95 | 96.06 |
| xqrs | em_24dB | 98.71 | 97.16 | 97.93 |
| xqrs | em_6dB | 95.57 | 77.83 | 85.79 |
| xqrs | ma_0dB | 97.54 | 89.36 | 93.27 |
| xqrs | ma_12dB | 98.84 | 96.85 | 97.83 |
| xqrs | ma_24dB | 98.73 | 97.21 | 97.96 |
| xqrs | ma_6dB | 98.62 | 95.71 | 97.15 |
| osea | bw_0dB | 99.75 | 96.87 | 98.29 |
| osea | bw_12dB | 99.75 | 97.05 | 98.38 |
| osea | bw_24dB | 99.75 | 97.02 | 98.37 |
| osea | bw_6dB | 99.75 | 97.01 | 98.36 |
| osea | em_0dB | 95.98 | 68.90 | 80.22 |
| osea | em_12dB | 99.67 | 95.22 | 97.40 |
| osea | em_24dB | 99.75 | 96.99 | 98.35 |
| osea | em_6dB | 99.24 | 86.97 | 92.70 |
| osea | ma_0dB | 98.03 | 78.29 | 87.06 |
| osea | ma_12dB | 99.74 | 96.23 | 97.95 |
| osea | ma_24dB | 99.75 | 97.01 | 98.36 |
| osea | ma_6dB | 99.52 | 92.39 | 95.82 |


![ROC](results/figures/roc_test.png)
![Confusion matrix](results/figures/confusion_best.png)
![Accuracy vs SNR](results/figures/accuracy_vs_snr.png)
![QRS vs SNR](results/figures/qrs_vs_snr.png)

## Why 99 % was not reached
* The errors are concentrated in a few unseen subjects. For the best model, afdb/08219 alone accounts for 134 of the
  160 false-positive 30 s windows. It is a regular non-AF rhythm (atrial bigeminy/flutter-like patterns) that looks
  irregular to the RR features. mitdb/222 (ventricular ectopy, paced) adds 6 more. The other 12 test subjects are at
  95.8–100 %. With only about 14 test subjects, subject-to-subject variation dominates, and one atypical patient
  moves accuracy by more than a percentage point.
* A random window-level split puts windows of the same patient in both train and test. The model can then recognise
  patient-specific patterns, which gives 99.0–99.5 %. That number is **optimistic and not a fair estimate** of
  performance on new patients.
* Using annotated reference beats instead of detected beats does not close the gap (A_ref_w30: 97.0 % on test).
  Beat detection is therefore not the limiting factor.
* The CNN was trained small and briefly on CPU. It is unstable across CV folds (81.2 % ± 9.9 %), although its held-out
  test accuracy is 95.5 %. It is also the most robust model under heavy noise (92.4 % at 0 dB).

## Comparison with published AFDB results
Published methods are usually scored per beat or per sample on all of AFDB, often with thresholds tuned on the same
database. They are not directly comparable with the inter-patient window results above.

| Study | Method | AFDB Se | AFDB Sp |
|---|---|---|---|
| Tateno & Glass, Med Biol Eng Comput 39:664–671, 2001 | Kolmogorov–Smirnov test on ΔRR histograms | 94.4 % | 97.2 % |
| Dash, Chon, Lu & Raeder, Ann Biomed Eng 37:1701–1709, 2009 | RMSSD/mean RR, turning-point ratio, Shannon entropy | 94.4 % | 95.1 % |
| Petrėnas, Marozas & Sörnmo, Comput Biol Med 56:138–147, 2015 | 8-beat sliding window, ectopic filtering | 97.1 % | 98.3 % |
| Andersen, Peimankar & Puthusserypady, Expert Syst Appl 115:465–473, 2019 | CNN–BiLSTM on RR segments | 98.98 % | 96.95 % |

The values above were checked against the papers' abstracts. The Andersen et al. numbers are from their 5-fold CV;
on unseen datasets they report 98.96 % specificity and 86.04 % sensitivity.
The WFDB duration Se/+P of our best model on held-out records (99.8 % / 92.3 %) is the closest analogue to these
beat-level Se/Sp figures.

## WFDB-based scoring
See the tables above. Implementation: \`src/afib_detect/wfdb_eval.py\`.
* **QRS detection**: \`wfdb.processing.compare_annotations\` (the Comparitor) with a 150 ms window, run on the
  original sampling grid. mitdb reference beats are the audited \`.atr\` beats. For afdb the manually corrected
  \`.qrsc\` beats are used where they exist (2 records); otherwise the unaudited automatic \`.qrs\` annotations are
  used, so afdb scores measure agreement with another detector more than true accuracy.
* **AF rhythm**: each test record's predicted rhythm is written as a WFDB annotation file with \`wfdb.wrann\`, with
  \`+\` symbols and \`aux_note\` \`(AFIB\` / \`(N\` at every change. The predictions and the reference \`.atr\` rhythm
  annotations are both read back with \`wfdb.rdann\`. They are compared in EC57 style: AF duration Se and +P,
  AF episode Se and +P (an episode counts as detected if the other annotation overlaps it), and time-based accuracy.
  Here AFL counts as non-AF, unannotated time is excluded, and the whole record is used.
* **epicmp**: the WFDB C library (10.7.0) was built locally from source. \`epicmp -r REC -a atr pred -L -A out.txt\`
  is run both with the EC57 default (comparison starts 5 min into the record) and with \`-f 0\` (whole record).
  The \`-f 0\` run matches the Python implementation to within rounding.

## newOseaClassifier reference
* Reference: https://github.com/ruipimenta/newOseaClassifier (commit b562c15, 2016), an ECG beat detector and
  Normal/Ventricular classifier derived from OSEA by Patrick S. Hamilton (E.P. Limited). It is licensed under the
  **GNU GPL v2**. The OSEA files carry their own "GNU Library General Public License v2 or later" notices.
* **No code from it is copied into this repository.** The GPL is incompatible with this project's MIT license if the
  code were combined into one distributed work. Instead, \`scripts/build_osea.sh\` clones the repository into the
  git-ignored \`reference/\` directory and compiles its original OSEA detector plus its modified classifier sources
  (\`testonerecordNewosea\` variant) together with our own small stdin/stdout driver, \`tools_src/osea_driver.c\`.
  This produces a local binary under the git-ignored \`tools/osea/\`. The Python package calls that binary through a
  subprocess (\`src/afib_detect/osea.py\`), resampled to OSEA's 200 Hz at 200 units/mV. The resulting binary is not
  committed or distributed.
* What is used from it: its QRS detection and beat classification are used as the beat front end for Model A. Its
  beat-type outputs (PVC, unknown) are used as extra features, and its QRS detection is compared with XQRS using
  \`compare_annotations\` (tables above). **OSEA was kept** as the default front end: it has higher QRS F1 than XQRS
  on both databases and under noise, and OSEA-based 30 s models had the best CV accuracy.
  The repository's classifier only separates Normal from Ventricular beats; it is not an AF classifier.
* Credit: newOseaClassifier by R. Pimenta et al.; OSEA by Patrick S. Hamilton, E.P. Limited, and George B. Moody.

## Reproducing
\`\`\`bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
# download mitdb, afdb, nstdb into data/  (wfdb.dl_database)
bash scripts/build_osea.sh                 # optional OSEA front end (needs gcc, git)
export PYTHONPATH=src
python -m afib_detect.cli prepare          # beat detection + features (clean and noisy), cached in data/cache
python -m afib_detect.cli gbm              # Model A, all detectors, 10 s / 30 s
python scripts/iterate.py                  # multi-scale context variants (CV-only selection)
python -m afib_detect.cli cnn              # Model B
python -m afib_detect.cli report           # ensemble, WFDB scoring, plots, results/results.md
python scripts/final_results.py            # results/final_results.json
pytest -q
\`\`\`
Data directory override: \`--data-dir\` or \`AFIB_DATA_DIR\`. Configuration: \`config.yaml\`.

## Our own beat detector (ptd) and the model retrained on it
`firmware/beatdet/` contains our own streaming QRS detector and beat classifier in C99 (float32, no malloc, about
7 KB of RAM at 128 Hz; MIT licence). It is written from the Pan-Tompkins / Hamilton-Tompkins publications, with OSEA
used as a design reference and as the benchmark (see `firmware/beatdet/README.md`). The same C file is compiled for
training (ctypes, `src/afib_detect/beatdet.py`, detector `ptd`) and for the MCU, so the model is trained on exactly
the beats the device will produce. The tunables were chosen on the **training records only**.

QRS detection on the 14 held-out test records (F1 %, 150 ms window, `results/ptd_qrs_test.json`):

| Detector | clean | em 12 dB | em 6 dB | em 0 dB | ma 6 dB | ma 0 dB | bw 0 dB |
|---|---|---|---|---|---|---|---|
| **ptd (ours)** | **98.50** | **98.07** | **95.02** | **82.58** | **97.54** | **92.58** | **98.48** |
| OSEA | 98.39 | 97.42 | 92.73 | 80.35 | 95.85 | 87.14 | 98.31 |

AF models retrained on ptd beats (`scripts/train_ptd.py`): same splits, same noise seeds and same protocol as the
original models. The model is selected by development-CV accuracy only (`results/ptd_selection.json`):

| Model | CV acc | Test acc | Se | Sp | 12 dB | 6 dB | 0 dB |
|---|---|---|---|---|---|---|---|
| **A_ptd_w30_ctx1-3-10 (selected)** | 98.40 ± 1.76 | **98.53** | 99.91 | 96.95 | 97.80 | 95.63 | 83.89 |
| A_ptd_aug_w30_ctx1-3-10 (not selected: lower CV) | 98.13 ± 1.94 | 99.34 | 99.86 | 98.75 | 99.13 | 98.69 | 96.48 |
| A_osea_w30_ctx1-3-10 (original selection) | 98.71 ± 1.24 | 97.46 | 99.83 | 94.76 | 96.61 | 94.15 | 80.47 |

The noise columns are the mean of em/ma/bw on the test subjects. The beat-class features (PVC / unknown fractions)
carry less than 1 % of the model gain. The ptd PVC labels are weak on the paced test records 107/217 (V Se 42 %,
PPV 23 %), so improve the classifier before relying on the PVC output itself.

```bash
PYTHONPATH=src python scripts/ptd_eval.py --split test --osea --noise   # detector vs OSEA
PYTHONPATH=src python scripts/train_ptd.py                              # features + 6 model variants + selection
PYTHONPATH=src:tests pytest tests/test_beatdet.py
```

## Streamlit app: best model on the test patients
`app.py` runs the selected model **A_osea_w30_ctx1-3-10** on any of the 71 patients. Each one is labelled **TEST**
(14 held-out patients) or **TRAIN · fold k** (57 development patients). The final model was fit on the train patients,
so their results are in-sample and optimistic, and the app says so. Views:
* **Patient timeline:** reference rhythm vs model prediction, smoothed P(AF) with the CV-tuned threshold, false
  positives and false negatives, heart rate, the confusion matrix, and a list of misclassified windows.
* **ECG player & features:** a 30-s ECG view (ECG-paper grid) that can be scrolled (drag, mouse wheel, slider, or
  arrow keys) and played at 0.25×–30× through a 10-, 30- or 60-minute segment. It shows the R peaks with their OSEA
  beat class (N, V, Q), the PhysioNet reference beat annotations, RR intervals in ms, the P-wave and QRS regions
  the features are computed on, the reference rhythm and model bands, and an RR tachogram. Below the trace, all 26
  features of the window under the playhead are listed. There is also an R-aligned beat overlay (P-wave
  coherence/correlation) and a full feature table, with the ±1/±3/±10-window context values and the model gain.
* **Summary: all patients:** per-patient table and pooled metrics for the test set (checked against the published
  numbers, plus the NSTDB noise stress test) or for the train set (in-sample).
* Any patient can also be viewed with NSTDB noise (em, ma or bw at 24, 12, 6 or 0 dB), using the same seed as the
  stress test.

```bash
pip install -r requirements.txt          # in .venv; LightGBM on macOS also needs `brew install libomp`
# PhysioNet data into data/mitdb, data/afdb, data/nstdb (all top-level record files of each database, v1.0.0)
bash scripts/build_osea.sh               # OSEA beat detector used by the best model
PYTHONPATH=src python scripts/precompute_app.py   # optional: caches the 14 test patients and checks the test accuracy
streamlit run app.py
```
Predictions are cached in `data/cache/app/` (git-ignored). The first run of an uncached record takes a while.

## Layout
\`src/afib_detect/\`: data, qrs, osea, noise, windows, features, metrics, cnn, pipeline, experiment, wfdb_eval, plots, cli.
\`tests/\`: tests on synthetic signals. \`results/\`: metrics tables (JSON/CSV/MD) and aggregate plots.
\`models/\` holds the trained weights (see \`models/README.md\`). \`data/\`, \`reference/\`, \`tools/\` and the prediction dumps in \`models/\` are git-ignored.

## License
MIT (see LICENSE). The optional OSEA/newOseaClassifier component is GPL-2 and is downloaded and built locally only.
