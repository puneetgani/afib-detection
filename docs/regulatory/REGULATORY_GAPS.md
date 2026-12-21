# Regulatory readiness: status and gaps (AF detection algorithm)

**Status: not ready for an FDA submission.** The repository now contains an EC57-conformant *algorithm*
evaluation (see `EC57_REPORT.md` and `EC57_DISCLOSURES.md`). A submission also needs device-level evidence,
quality-system records and clinical evidence, which code cannot supply. This list is engineering input for
regulatory and QA staff. It is not regulatory advice. Confirm the pathway with a regulatory professional,
ideally through an FDA Pre-Submission (Q-Sub).

## 1. Done in this repository

| Item | Where |
|---|---|
| EC57 test sets: 44 MIT-BIH records with paced records excluded (3.1.2), 12 NST records | `src/afib_detect/ec57.py` `ec57_records` |
| 5-min learning period, whole remaining test period scored (3.1.1) | `ec57.score_record` |
| Beat-by-beat comparison per 4.3.2: QRS Se / +P, shutdown statistics | `ec57.bxb`, tests in `tests/test_ec57.py` |
| Heart-rate RMS error (4.3.3.1) | `ec57.hr_error` |
| AF episode and duration Se / +P, time to detection, false AF report (4.5, Table 2) | `ec57.af_compare` |
| Record-by-record tables with gross and average aggregates and bootstrap confidence limits (3.5, A.3.5.1) | `EC57_REPORT.md` |
| Device output as WFDB annotation files, so a third party can re-score them (4.2) | `results/ec57/annotations/` |
| Model weights, augmentation choice and operating point fitted only on afdb + ltafdb, with checks that refuse an incomplete or foreign training cache and any test subject (NST mapped to MIT-BIH 118 / 119) in training | `scripts/train_ec57.py` |
| em noise (the NST noise source) excluded from training augmentation | `train_ec57.drop_em_noise` |
| Frozen device: SHA-256 of the model and the beat-detector source, test refuses either if changed | `results/ec57/model.json` |
| Paced MIT-BIH records reported per record and excluded from aggregates (3.1.2) | report |
| Unreadable reference segments (`U`, and `~` with the unreadable subtype) handled as X pseudo-beats | `ec57._unreadable_noise` |
| Disclosures required by 3.3, 3.4, 4.1, 4.2 and 4.3.3.1 | `EC57_DISCLOSURES.md` |
| Licensed copy of the EC57 standard removed from git history and git-ignored | `.gitignore` |

## 2. Outstanding: algorithm and engineering

1. **Design choices made with MIT-BIH data (independence).** The beat-detector tunables, the feature set, the
   30-s window, the context scales and the LightGBM hyperparameters were fixed in earlier experiments that used
   MIT-BIH records. The model weights and operating point were not. For a fully independent EC57 test:
   * re-tune the detector on afdb + ltafdb (it has no reference beat labels in mitdb's sense: ltafdb `.atr`
     beats can serve);
   * redo the architecture selection on afdb + ltafdb;
   * re-run the EC57 test once.

   Otherwise, present the current design history to FDA as disclosed.
2. **Beat classification claims (v3).** The device outputs N / S / V beat classes, so Table 1's VEB and
   ventricular-run items are reported (`submission/EC57_Algorithm_Test_Report.pdf`). v3 results on MIT-BIH,
   gross (v2 in brackets, scored with the v2 definitions):
   * **VEB:** Se 90.6 % (93.5), +P 94.5 % (83.2), FPR 0.4 % (1.4).
   * **SVEB:** Se 21.3 % (35.5), +P 76.8 % (45.1). Escape beats (e, j, n) are now scored as S, as EC57 4.2 and
     WFDB bxb require; the beat classifier was trained with them as N, which costs SVEB sensitivity.
   * **Ventricular runs:** short-run +P 75 % (34).
   * **NST:** VEB Se 79.2 %, +P 84.2 % (37).

   Decisions needed:
   * Whether to claim SVEB detection at all. It is optional (Table 2), and the current performance does not
     support a claim. Recommendation: use S classes only internally for AF, and do not output or claim them.
   * Whether the VEB and run performance is acceptable for the intended use. That needs clinical input.
   * LBBB / RBBB as separate classes. The beat-labelled training databases contain no LBBB beats and RBBB from
     only 3 INCART records. A credible approach needs a database such as PTB-XL with recording-level
     bundle-branch-block labels.
3. **Firmware heart-rate output.** The evaluated heart rate is computed from the device's beats with a
   disclosed formula. The firmware must implement exactly that formula, or its own heart-rate output must be
   evaluated.
4. **AHA database testing (EC57 3.2.1–3.2.3, Table 1).** QRS detection, heart rate and shutdown statistics must
   also be reported on the AHA database (80 records, sold by ECRI). It is not in this repository.
5. **Device correlation (EC57 3.3): host part done, target part outstanding.**
   * **Done on the host compiler:** the feature extraction (`firmware/afdet`) and the classifier
     (`firmware/afdet_model`, exported from the frozen model) are C. On all 60 EC57 records they reproduce the
     evaluated algorithm, with bit-identical features and 0 AF decision flips
     (`docs/regulatory/DEVICE_CORRELATION.md`).
   * **Outstanding:**
     * Port the post-processing (smoothing, threshold, minimum episode, gap filling) and the heart-rate formula
       to C.
     * Run the same comparison on the ESP32 itself, for example with `afm_predict_leaf_index` and the feature
       vectors over the EC57 windows.
     * Measure timing and RAM on the target. The double-precision feature build needs about 94 KB of RAM and is
       estimated at 50–100 ms per window.
5a. **False AF (positive predictivity): improved in v2 and v3, test set re-used.**
    * **v1:** gross AF episode +P 56 %, duration +P 79 %.
    * **v2** (beat-class features, tuning fix; designed and selected on training data only): episode +P 82 %,
      duration +P 83 %. Sensitivity is unchanged (episode 98 %, duration 99.8 %). False AF episodes fell from 9
      to 2 (MIT-BIH 209 and 234; none on NST).
    * **v3** (beat classifier v3, AF hysteresis; selected by nested CV on training data only): no false AF
      episodes (MIT-BIH and NST); episode +P 100 %. With the primary reference of epicmp (AFIB only) episode Se
      is 97.4 %, duration Se 99.8 % and duration +P 74.4 %; with AF or flutter as reference (EC57 2.1,
      supplementary) episode Se 97.8 % and duration +P 83.8 %, the same as before the change of definition.

    Remaining duration +P loss is mostly over-extended AF in record 222 (junctional and atrial-bigeminy segments
    next to AF / AFL) and in 219.

    Because v2 and v3 were designed after earlier test results were seen, the EC57 set is no longer untouched.
    All reports are kept, and FDA may expect confirmation on data not used before.
5b. **Beat classifier on the device.** The beat-feature extraction and the two beat models are not yet ported to
    C, and the v2 / v3 AF models have 9 more input features than the C feature port (`firmware/afdet`) covers.
    Port them and repeat the device-correlation test (`scripts/ec57_device_correlation.py`) for v3. The v3 AF
    hysteresis must be ported as well.
6. **Cross-check with the reference WFDB tools: done for v3.** WFDB 10.7.0 `bxb`, `rxr` and `epicmp` re-scored
   the v3 annotation files of all 60 test records: 0 differences in 3660 statistics
   (`WFDB_CROSSCHECK.md`). The cross-check corrected two definitions in `ec57.py`: escape beats are class S,
   and the run comparison is now a port of `rxr.c` (beats inside AF count as SVEBs). AF is scored as epicmp
   does (reference AFIB only). `mxm` is not run (no heart-rate annotations in the device files).
7. **Real-time behaviour.** The current algorithm is retrospective: it looks up to about 5.5 minutes ahead. If
   the intended use includes real-time notification, design and evaluate a causal variant and report AF time to
   detection for it.
8. **Atrial flutter.** EC57 2.1 counts flutter as AF, but the reference program epicmp scores AFIB only, and
   the primary v3 AF results follow epicmp (AF-or-flutter results are a supplement). The model was trained with
   flutter windows excluded and the device reports flutter as AF, which costs duration +P (74.4 % vs 83.8 %).
   Decide whether to claim flutter detection or to exclude flutter in the labelling.
9. **Software verification and validation records** under IEC 62304. That includes unit and integration tests
   for the firmware (17 detector tests and 10 EC57-logic tests exist today) and anomaly lists.
10. **Software of unknown provenance (SOUP) list and SBOM:** numpy, scipy, LightGBM, wfdb, and the compiler and
   runtime on the device.
11. **Licensing:** a legal check of the clean-room beat detector (OSEA is GPL-2; see the README) and of all
   dependencies before commercial release.

## 3. Outstanding: regulatory, quality system and clinical (outside the code)

1. **Intended use and indications for use:** population (adult? paediatric?), setting (Holter or patch
   analysis, clinician review), whether output is for clinician review or the patient, prescription or OTC.
   Everything else depends on this.
2. **Classification and predicate:** identify the regulation and product code (for example an arrhythmia
   detector, 21 CFR 870.1025, or Holter analysis software) and a predicate device for a 510(k). Otherwise
   consider De Novo. Confirm through a Q-Sub.
3. **Quality management system:** 21 CFR Part 820 (QMSR, aligned with ISO 13485:2016). Design controls, design
   history file, document control, CAPA, supplier control.
4. **Risk management:** ISO 14971. Hazards such as missed AF, false AF leading to unnecessary anticoagulation,
   signal loss and noise; risk controls; residual risk.
5. **Software lifecycle:** IEC 62304, with software safety classification, plus FDA's guidance on content of
   premarket submissions for device software functions (documentation level).
6. **AI/ML-specific:** FDA guidance on AI-enabled device software functions. Model description, training and
   test data management, bias and subgroup analysis (sex, age, race and ethnicity where available), and a
   Predetermined Change Control Plan if the model will be updated.
7. **Cybersecurity:** if the device connects (ESP32 Wi-Fi or BLE), section 524B of the FD&C Act and FDA's
   cybersecurity guidance apply. Threat model, SBOM, update and patch plan.
8. **Hardware (if the ESP32 device is the product):** IEC 60601-1 (safety), IEC 60601-1-2 (EMC), IEC 60601-2-47
   (ambulatory ECG) or 60601-2-25 / -27 as applicable, ISO 10993 biocompatibility for skin-contact parts,
   IEC 62366-1 usability.
9. **Clinical performance:** a validation study on independent data representative of the intended population
   and device: its own front end, electrode placement, lead, noise and motion. The 1980s MIT-BIH and NST Holter
   tapes cannot stand in for this. EC57 itself calls database results "uncertain indicators of performance in
   clinical settings" (1.1). Pre-specify endpoints, for example AF episode and duration sensitivity and PPV
   against cardiologist-adjudicated reference annotations.
10. **Labelling:** instructions for use, performance summary (EC57 and clinical), limitations (paced patients,
    noise, flutter, retrospective analysis), warnings.

## 4. Suggested order

Intended use → Q-Sub with FDA → QMS and risk file → causal or retrospective design decision → firmware port and
device-correlation test (§2.5) → AHA testing (§2.4) → clinical validation study → submission.
