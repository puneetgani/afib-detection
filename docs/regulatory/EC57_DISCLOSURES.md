# EC57 disclosures for the AF detection algorithm

ANSI/AAMI EC57:2012/(R)2020 requires the tester to disclose how the evaluation was done, in enough detail for a
third party to reproduce it. This document covers each disclosure the standard asks for. Results are in
`EC57_REPORT.md`, which `scripts/train_ec57.py` generates.

## Device under test and claims

| Item | Value |
|---|---|
| Algorithm | Single-lead AF detector: beat detector (`firmware/beatdet/beatdet.c`) → RR-interval and P-wave features per 30-s window, with medians over ±1, ±3 and ±10 neighbouring windows → LightGBM classifier → probability smoothing → threshold → minimum-episode post-processing |
| Frozen artefacts | Model file, operating point and SHA-256 of the model and the beat-detector source: `results/ec57/model.json`. The test stage refuses to run if the model file has changed. |
| Claimed outputs | AF episodes (onset and offset), QRS locations. Heart rate is computed from the device's detected beats with the formula in *Heart rate measurement* below; the firmware does not yet output a heart-rate value of its own. |
| Not claimed | VEB / SVEB classification, ventricular or supraventricular runs, VF, HRV, ST. The detector's internal beat classes are used only as features and are not output. Every detected beat is annotated `N`. |

## Test data (EC57 3.1, 3.2.5, A.3.1)

* **MIT-BIH Arrhythmia Database:** the 44 records of Table A.1 form all aggregate statistics. The device has no
  pace-artifact detection or enhancement hardware, so 3.1.2 requires the paced records 102, 104, 107 and 217 to
  be tested and reported record by record. They are reported in a separate section of the report and excluded
  from every aggregate. The device is not intended for paced patients.
* **NST Database:** the 12 records 118e24, 118e18, 118e12, 118e06, 118e00, 118e_6 and the same for 119. The
  noise-only records bw, em and ma are not test records (3.1.2). Records 118 and 119 contain no AF, so for NST
  only false AF episodes (episode and duration +P) can be measured, not AF sensitivity.
* **Not used:** AHA database (not available; see `REGULATORY_GAPS.md`), CU and ESC databases (no VF or ST claim).
* **Database versions:** PhysioNet mitdb 1.0.0 and nstdb 1.0.0. The files are verified against PhysioNet's
  SHA-256 lists (`data/*.SHA256SUMS.txt`). The reference annotation files (`.atr`) are used unaltered (4.2).
* **Learning period:** the first 5 minutes of every record are not scored. The entire remainder is the test
  period (3.1.1).
* **VF segments** (`[` … `]`, only in record 207) are excluded from the beat-by-beat comparison only (3.1.2).

## Versions of the device under test

| Version | Report | Model description | Status |
|---|---|---|---|
| v1 | `EC57_REPORT.md` | AF detector; every beat output as N | Superseded; kept as the record |
| v2 | `EC57_REPORT_v2.md` | Adds an N / S / V beat classifier. Its classes feed the AF model and are output per beat. | Superseded; kept as the record (package in git commit 7658de1) |
| v3 | `submission/EC57_Algorithm_Test_Report.pdf` | Beat classifier v3 (V / S / F / Q one-vs-rest, noise augmentation; F and Q disabled) and AF on / off hysteresis. | Current |

**v3 was designed after the v1 and v2 EC57 results were seen.** Its beat classifier and AF hysteresis were
developed, tuned and selected by nested cross-validation on training data only (afdb + ltafdb for the AF model;
svdb + incartdb + ltafdb + ltdb for the beat classifier). The v3 identification is in
`results/ec57/model_v3.json` and `results/beatclass_v3/model.json`; the PDF report (section 2) lists every
hash. The v2 description below is kept for the record.

**v2 was designed after the v1 EC57 results were seen.** Its changes are:

* the beat classifier;
* 9 beat-class window features: fractions of S and V beats, and RR irregularity of intervals between two N
  beats;
* a tuning fix, so windows without a reference rhythm annotation no longer count as non-AF.

All of these were developed, tuned and selected on training data only (cross-validation on afdb + ltafdb for
the AF model; svdb + incartdb + ltafdb for the beat classifier). The EC57 test set itself was not used for
tuning, but it is no longer untouched: its v1 results motivated the v2 design.

**Beat classifier (v2):**

* **Training data:** MIT-BIH Supraventricular Arrhythmia DB (svdb, 78 records, first signal), St Petersburg
  INCART 12-lead DB (incartdb, 75 records from 32 patients, lead II, resampled 257 → 128 Hz) and ltafdb (84
  records). Beats come from the device's beat detector, matched within 150 ms to the reference labels. The
  labels are mapped to AAMI classes N / S / V; F and Q are not trained on. Each record contributes all its S
  and V beats and up to 4000 random N beats.
* **Model:** two one-vs-rest LightGBM models (V, S), patient-grouped 5-fold CV, decision thresholds by maximum
  F1 on out-of-fold predictions (nested). Frozen in `results/beatclass/model.json` with the model hashes.
* **Cross-fitting:** for AF-model training, beat classes of ltafdb records come from the beat-CV fold model that
  did not see that record. afdb records (not in beat training) use the final beat model.
* **Output:** bundle-branch-block beats are output as N (AAMI). There is no LBBB / RBBB claim.

## Separation of training and test data

**Fitted in this evaluation, on afdb + ltafdb only** (beat classifier: svdb + incartdb + ltafdb). The model weights, the choice between the two
noise-augmentation variants and the operating point (smoothing, threshold, minimum AF episode, gap filling) were
fitted and tuned only on the MIT-BIH Atrial Fibrillation Database (afdb, 23 records with signals) and the
Long-Term AF Database (ltafdb, 84 records). No MIT-BIH Arrhythmia or NST signal or label was used for these
steps. The software enforces this:

* Training refuses to run unless the feature cache contains exactly the afdb + ltafdb records.
* The test refuses to run if any test record's source subject (NST records map to MIT-BIH 118 and 119) is in
  the training list.
* The test refuses to run if the model file or the beat-detector source differs from the frozen SHA-256.

**Fixed earlier in development, with MIT-BIH involved (design history).** The following design choices predate
this evaluation. They were made in experiments whose training and selection data included MIT-BIH Arrhythmia
records:

* **Beat detector:** the tunables (thresholds, classifier rules) of `firmware/beatdet` were tuned on the MIT-BIH
  development split (`scripts/ptd_eval.py`; see `firmware/beatdet/README.md`).
* **Feature set and window:** the feature list, the 30-s window and the context scales ±1/±3/±10 were selected by
  cross-validation over afdb and 38 MIT-BIH subjects (`results/ptd_selection.json`, `results/splits.json`).
* **Hyperparameters:** the LightGBM hyperparameters in `config.yaml` come from the same experiments.

These EC57 results are therefore not a fully independent test of those design choices. A fully independent
evaluation would re-tune the detector and redo the architecture selection on afdb + ltafdb only. That is listed
in `REGULATORY_GAPS.md`.

**Noise augmentation:** training used noise-augmented copies of the training records, made with the NSTDB
recordings ma (muscle artifact) and bw (baseline wander) only. The em (electrode motion) recording was excluded,
because MIT made the NST test records with it.

**Earlier models:** the `A_*` models in `results/` were trained on MIT-BIH records. They are **not** the device
under test, and their numbers are not EC57 results.

**Cross-validation limitation:** in the nested CV used for variant selection, each fold's operating point is
tuned on the other folds' out-of-fold predictions. The models behind those predictions saw the held-out fold in
training, which gives a small optimistic bias in the CV figures. The EC57 test results are not affected.

## Test environment (3.3)

* **Software:** Python 3.11.17, numpy 2.4.2, scipy 1.17.1, wfdb (Python) 6.3.0, LightGBM 4.7.0, scikit-learn
  1.8.0. The beat detector is compiled with Apple clang 17.0.0 (`-O2 -std=c99`). Platform: macOS 27.3,
  Apple-silicon arm64.
* **Beat detector:** the C file used in the test is the same source file intended for the device firmware.
* **Not yet shown:** that the complete algorithm gives the same output on the target hardware (ESP32, float32).
  The feature extraction and classifier currently run in Python on the PC. EC57 3.3 requires this correlation to
  be tested and disclosed before the results can be claimed for the device. It is listed as outstanding in
  `REGULATORY_GAPS.md`.
* **Multi-patient monitoring (3.3):** not applicable. The device analyses one patient.

## Signal presentation and preprocessing (4.1)

* Each record is given to the algorithm continuously from its first to its last sample, with no rewinding or
  skipping.
* **Lead (3.4):** only the first signal of each record is used. This is MLII in every MIT-BIH and NST record
  except MIT-BIH 114, where the first signal is V5 (the leads are swapped in that recording). The rule "first
  signal" is fixed for every record and was not changed for 114.
* **Resampling:** 360 Hz → 128 Hz by polyphase resampling (`scipy.signal.resample_poly`, up 16, down 45, default
  Kaiser window). This is the device's sampling rate. Device annotation times are mapped back to the 360 Hz time
  base by `round(sample × 360 / 128)`.
* **Reformatting and rescaling:** samples are converted to physical units (mV) using the header gain and baseline
  (`wfdb.rdsamp`). No other gain change is applied. Missing samples (NaN) would be set to 0; there are none in
  these records.
* **Filtering:** none outside the device. The device's own processing includes the beat detector's internal
  filters and a 0.5–40 Hz zero-phase Butterworth band-pass used for P-wave and QRS morphology features.
* **AGC:** the device has none, so no `xform` gain adjustment is used.
* **Analysis timing:** the AF decision for a 30-s window uses neighbouring-window context (up to ±10 windows,
  about ±5 minutes) and probability smoothing. The analysis is therefore **retrospective**: a decision can depend
  on up to about 5.5 minutes of later signal. The device is evaluated as a recording-analysis device (Holter,
  patch), not as a real-time alarm. The reported time to detection refers to this retrospective output.

## Generating the test annotation files (4.2)

`scripts/train_ec57.py → run_device` writes one WFDB annotation file per record:
`results/ec57/annotations/<db>/<record>.ec57`.

* **Beats:** an `N` annotation at every QRS the device detected (its R-peak time).
* **Rhythm:** a `+` annotation with aux `(AFIB` or `(N` at sample 0 and at every change of the device's AF
  decision. A decision covers its 30-s window. The tail after the last full window keeps the last decision.
* No interface step changes the device output. The annotation files are a direct translation of it.

## Comparison software (4.2, 4.3, 4.5)

The comparisons are done by `src/afib_detect/ec57.py`, a Python implementation written from the text of
EC57 4.3.2 (beat-by-beat) and 4.5 (AF episode and duration). Its logic is covered by `tests/test_ec57.py`: the
match window, the pairing rule, the learning-period boundary rule, VF exclusion, episode overlap, duration,
learning-period clipping and the aggregates.

The v1 and v2 reports were made without the WFDB C programs. For v3 the same device annotation files were
re-scored with WFDB 10.7.0 `bxb`, `rxr` and `epicmp` (`scripts/wfdb_crosscheck.py`, report in
`WFDB_CROSSCHECK.md`): 0 differences in 3660 statistics on all 60 test records. Per record, in a directory
holding `REC.hea`, `REC.atr` and `REC.ec57`:

```
bxb -r REC -a atr ec57 -L bxb.out sd.out
rxr -r REC -a atr ec57 -L vruns.out sruns.out
epicmp -r REC -a atr ec57 -l -A af.out
```

The cross-check led to two corrections in `ec57.py` (v3 results onward): escape beats (e, j, n) are class S,
as EC57 4.2 and bxb have them, and the run comparison is a line-by-line port of `rxr.c`. Inside an AF or AFL
segment rxr counts every N-class beat as an SVEB, so a V beat splits an AF segment into several SVE runs.

Implementation choices that differ from or go beyond the standard's text:

* **Reference AF (v3)** is `(AFIB` only, as the reference program epicmp scores it by default: reference flutter
  is not AF, and device AF during flutter counts against +P. Results with AF **or** flutter as reference
  (EC57 2.1) are reported as a supplement (`af_afl`). For v1 and v2 the primary definition was AF or flutter.
* **Episodes** are clipped to the test period. An episode that starts during the learning period counts only
  for its scored part.
* **Time to detection** is the time from a detected reference episode's onset to the first device-AF sample
  inside it. It is 0 if the device's AF started earlier.

## Heart rate measurement (4.3.3.1)

The heart rate under test is 60 / (mean RR interval) of the beats the device detected in each 30-s window of the
test period. The windows cover the whole test period; the last one may be shorter. The firmware does not yet
compute this value itself: the evaluation computes it from the device's beat annotations, so it tests the beat
detector plus this disclosed formula. A firmware heart-rate output must give identical values, or be evaluated
separately.

The reference heart rate uses the same method on the reference beat annotations, so the two methods are
identical. A window with fewer than 4 beats gives no measurement. The error for each window is device minus
reference. The report gives, per record:

* the mean reference heart rate;
* the RMS error in bpm and as a percentage of that mean;
* the number of windows where the reference has a heart rate but the device produced none. These failures are
  reported in their own column rather than hidden; they are not part of the RMS error.

## Shutdown (A.3.5.2)

The device never suspends analysis and writes no `U` annotations. Total shutdown time is 0 for every record.

Reference unreadable segments come from `U` pairs and from `~` noise annotations whose subtype marks a signal as
unreadable (bits 4–7, or −1). Each such segment runs to the next `~`. Test beats inside them are counted as Xn,
and missed reference beats inside them as Nx. With no device shutdown, the "% beats missed during shutdown"
statistic counts only reference beats inside reference-unreadable segments, and those segments normally contain
no reference beats. The % N, % V and % F variants are 0 for the same reason.

## Statistics (A.3.5.1)

Gross statistics pool counts and durations over the records. Average statistics are the mean of per-record
values, over records where the value is defined. 95 % confidence limits come from a record-level bootstrap
(2000 resamples, seed 0).

## Reproducing the evaluation

```
PYTHONPATH=src:scripts python scripts/train_ec57.py --stage features   # training features (afdb, ltafdb)
PYTHONPATH=src:scripts python scripts/train_ec57.py --stage train      # CV, selection, frozen model
PYTHONPATH=src:scripts python scripts/train_ec57.py --stage test       # EC57 run, report
```
