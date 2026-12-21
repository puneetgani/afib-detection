# WFDB reference-tool cross-check (EC57 4.2)

**Status: not run** (2026-12-17T17:31:29, device version v2): missing WFDB programs: bxb, rxr, epicmp.

The EC57 results were produced by the Python equivalent `src/afib_detect/ec57.py` (EC57 4.2 allows "bxb, rxr, epic and mxm ... or equivalent"). The independent re-scoring with the WFDB C programs is prepared (`scripts/wfdb_crosscheck.py`, parser tested in `tests/test_wfdb_crosscheck.py`) but has not been executed, because the programs are not installed on this machine.

## Programs searched

* `bxb`: not found
* `rxr`: not found
* `epicmp`: not found
* `mxm`: not found
* `sumstats`: not found

## Planned command lines (per record, `WFDB` = a temp dir with REC.hea, REC.atr, REC.ec57)

* `bxb -r REC -a atr ec57 -f 5:0 -L bxb.out sd.out`
* `rxr -r REC -a atr ec57 -f 5:0 -L vruns.out sruns.out`
* `epicmp -r REC -a atr ec57 -A af.out`

## To run

```
The WFDB C programs bxb, rxr and epicmp were not found (looked in: --wfdb-bin, $WFDB_BIN, $PATH,
/Users/Puneetgani/Documents/afib-detection/tools/wfdb-install/bin).

This script does not download or build them. To run the cross-check:
  1. Obtain the WFDB Software Package source from PhysioNet (https://physionet.org/content/wfdb/), e.g. the
     wfdb-10.7.x tarball, and verify its checksum.
  2. Build it into the project (needs a C compiler; libcurl / expat are optional):
         ./configure --prefix=/Users/Puneetgani/Documents/afib-detection/tools/wfdb-install --without-netfiles
         make install
     (or install it system-wide, or set WFDB_BIN to the directory holding bxb / rxr / epicmp).
  3. Check the option syntax against the installed man pages (man bxb, man rxr, man epicmp) and, if needed,
     override the command templates with --bxb-cmd / --rxr-cmd / --epicmp-cmd.
  4. Re-run:  PYTHONPATH=src:scripts .venv/bin/python scripts/wfdb_crosscheck.py --version v2
```
