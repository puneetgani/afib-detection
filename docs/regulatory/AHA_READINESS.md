# AHA database readiness (EC57 3.2.1–3.2.3, Table 1, Table A.1)

**Status:** the AHA database has **not** been tested. It is licensed and sold by ECRI, it is not on PhysioNet,
and it is not on this machine. The code can take it once it is obtained (below). Until then, the Table 1 items
for the AHA DB column are an open gap. See `REGULATORY_GAPS.md` for the list of gaps.

## What EC57 requires from the AHA DB

* 3.2.1 QRS detection, 3.2.2 heart-rate measurement and 3.2.3 VEB detection are tested on the AHA DB, the
  MIT-BIH DB and the NST DB at a minimum. 3.2.4 (VF, only if VF detection is claimed) also uses it.
  3.2.5 (SVEB, AF) does **not** require it.
* Table 1 ("R" in the AHA DB column), reported record by record with gross and average statistics:
  QRS Se and +P; VEB Se, +P and FPR; RMS heart-rate error; ventricular couplet, short-run and long-run Se and +P;
  % beats, % N, % V and % F missed during shutdown; and total shutdown time.
* Table A.1 lists the records in a complete test, using the 35-min record IDs. There are 78:
  1201–1210, 2201, 2203–2210, 3201–3210, 4201–4210, 5201–5210, 6201–6210, 7201–7210, 8201–8204 and 8206–8210.
  The paced records 2202 and 8205 are excluded (3.1.2). They may be reported record by record, but they never
  go into aggregates. The list is `ec57.AHA_RECORDS`, and `ec57.AHA_PACED` holds the paced records.
* Learning period (3.1.1, A.3.1): use the 35-min version. The first 5 min are a learning period and the last
  30 min are scored. This is the same `LEARNING_S` rule used for MIT-BIH, so `score_record` and
  `score_record_classes` apply unchanged. If you have the 3-hour version, its IDs have "0" as the second digit
  (for example 1001 instead of 1201). Only its **final 35 min** may be presented to the device. Trim each
  record to that and rename it with the 35-min ID.
* The AHA DB has no AF or atrial-flutter rhythm annotations that matter for AF scoring. On AHA records the AF
  comparison (4.5) has no reference episodes, and any AF the device reports there counts as a false AF
  episode. Report AHA as its own group. Do not pool it with MIT-BIH or NST.

## How to obtain, convert and place it

1. **Obtain:** buy the AHA Database for Evaluation of Ventricular Arrhythmia Detectors from ECRI (address in
   EC57 3.1.1). The 35-min version (80 records) is enough. Keep the licence terms with the submission records.
2. **Convert to WFDB format:** use the WFDB Software Package (the same build as the WFDB cross-check, see
   `WFDB_CROSSCHECK.md`). The ECRI distribution ships signals and annotations in AHA format. `a2m` converts
   AHA-format annotation files to MIT (WFDB) format. Signal files must also be converted to a WFDB format
   signal file plus a `.hea` header. The exact steps depend on the distribution medium. Follow the
   WFDB Applications Guide for the format you received. Depending on the WFDB version, the package has `a2m`
   for annotations and an AHA record converter such as `ahaecg2mit`. Check which ones your build installed.
   Record the conversion commands and the tool version in the disclosures. EC57 4.2 says the reference
   annotations may not be altered, so convert them only. Never edit them.
3. **Place:** put each record in `data/ahadb/` as `<ID>.hea`, the signal file(s) and `<ID>.atr` (the reference
   annotator must be named `atr`). Use the 35-min IDs of Table A.1, for example `data/ahadb/1201.hea`.
   A `RECORDS` file is optional. Records are found by their `.hea` files.
4. **Check:**
   `PYTHONPATH=src .venv/bin/python -c "from pathlib import Path; from afib_detect import ec57 as E; print(len(E.aha_records(Path('data'))), E.aha_missing(Path('data')))"`
   should print `78 []`.

## How to run

* `ec57.ec57_records(root, include_paced=..., include_aha=True)` appends `("ahadb", ID)` for every AHA record
  present. With `include_paced=True` it also appends 2202 and 8205. The default `include_aha=False` keeps every
  existing result reproducible.
* `scripts/train_ec57_v2.py` (stage `test`) and `scripts/ec57_device_correlation.py` call
  `ec57_records(root, include_paced=True)`. They do **not** include AHA yet. To include it, make these changes
  in a reviewed edit (left undone here on purpose, because the frozen v2 test script is under change control):
  1. Pass `include_aha=True`.
  2. Mark `paced` for `ahadb` records in `ec57.AHA_PACED`, as is done for `D.MITDB_PACED`.
  3. Add an `("AHA", "ahadb")` group to the summary loop. Report QRS, heart rate, VEB, ventricular runs and
     shutdown. The AF statistics for this group are only a false-AF count.
  4. Add an AHA section to the report.
  Records load through `D.load_record`, which resamples the AHA DB's 250 Hz signals to the device rate, as it
  does for other databases. The device annotations are written at the original 250 Hz sample numbers.
  Scoring reads the reference beats from `.atr` through `ec57.load_reference`. For `Record.ref_beats` to be
  filled as well, add `"ahadb"` to `D.ATR_BEAT_DBS` in `src/afib_detect/data.py`. The EC57 test does not
  need it.
* The record-subject leak check (`ec57.source_subject`) treats every AHA record as its own subject
  (`ahadb/<ID>`). The AHA DB was never used for training.
* Re-run the WFDB cross-check (`scripts/wfdb_crosscheck.py`). It scores every record in the results file,
  including AHA records once they are there.

## Tests

`tests/test_wfdb_crosscheck.py` covers the AHA helpers with synthetic stubs, not real AHA data:
* the 78-record Table A.1 list
* `aha_records` and `aha_missing` with and without `data/ahadb`
* paced records left out unless requested
* `ec57_records` unchanged by default
* scoring of a synthetic 35-min, 250 Hz record: 5-min learning period, and device AF counted as a false AF
  episode
