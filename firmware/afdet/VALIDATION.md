# afdet feature extraction: C vs Python validation

This report supports ANSI/AAMI EC57 section 3.3: the algorithm on the device (C, float32 signal path) performs
like the PC evaluation (Python). It compares `firmware/afdet/afdet_features.c` with the Python reference that
produced the training and test features. The Python path is `qrs.bandpass` → `inference._features(..., "ptd",
30, [1, 3, 10])`: `features.rr_features` + `pipeline._det_features` + `features.add_context`.

* **Reproduce:**
  * `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_afdet_features.py` gives 50 passed.
  * `PYTHONPATH=src .venv/bin/python tests/test_afdet_features.py` prints the tables below.
* **Environment:** macOS arm64, Apple clang 17.0.0 (`-O2 -std=c99 -Wall -Wextra -ffp-contract=off`), Python
  3.11.17, numpy 2.4.2, scipy 1.17.1.
* **Inputs:**
  * Records: mitdb 100, mitdb 201 and afdb 04015 (10 h), lead 0, resampled to 128 Hz with
    `data.load_record` (`cache=False`).
  * Beats and types: `beatdet.ptd_detect`.
* **Device path compared:** raw ECG → `afdet_filtfilt` → `afdet_record_features` → `afdet_context_matrix`. Python
  receives the same raw ECG and the same beats.
* **Error definitions:**
  * Errors are taken over all 4 column groups of a feature (base, @ctx1, @ctx3, @ctx10), in all windows.
  * Relative error = |c − py| / |py|.
  * A window counts as "within tolerance" only if all 104 columns are within tolerance, with the NaN pattern
    identical.

## Acceptance criteria

| Columns | Device build (default) | Float-only build (`-DAFDET_FLOAT_ONLY`, informative) |
|---|---|---|
| NaN positions | identical | identical |
| RR/HRV, count and beat-type features (23 base features and their context) | bit-exact | ≤ 1e-6 + 1e-5·\|py\| |
| `p_coherence`, `p_corr`, `qrs_corr` (and context) | ≤ 1e-5 + 1e-4·\|py\| | ≤ 1e-4 + 1e-3·\|py\| |

## Results

The device build is **bit-identical to Python in all 1347 windows × 104 columns**, NaN positions included.

The 34 synthetic window cases in the test suite also pass the same criteria. They cover:
* 0-5 beats (the NaN boundaries)
* constant RR (`sd2 = 0`)
* RR/mean exactly on histogram bin edges
* beats whose P/QRS regions fall off the signal ends
* a flat signal (zero-variance segments, NaN correlations)
* 150 beats per window
* random rhythms and type mixes
* the context with NaN, all-NaN and tied columns for 1-40 windows

### Device build (default): 1347 windows (mitdb/100 60, mitdb/201 60, afdb/04015 1227)
| feature | max abs err | max rel err | bit-exact | within tol | NaN mismatches |
|---|---|---|---|---|---|
| n_beats | 0 | 0 | 100.000 % | 100.000 % | 0 |
| mean_rr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| median_rr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| sdnn | 0 | 0 | 100.000 % | 100.000 % | 0 |
| rmssd | 0 | 0 | 100.000 % | 100.000 % | 0 |
| rmssd_norm | 0 | 0 | 100.000 % | 100.000 % | 0 |
| pnn20 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| pnn50 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| cov | 0 | 0 | 100.000 % | 100.000 % | 0 |
| mad_drr_norm | 0 | 0 | 100.000 % | 100.000 % | 0 |
| iqr_drr_norm | 0 | 0 | 100.000 % | 100.000 % | 0 |
| sampen | 0 | 0 | 100.000 % | 100.000 % | 0 |
| cosen | 0 | 0 | 100.000 % | 100.000 % | 0 |
| tpr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| sd1 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| sd2 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| sd1_sd2 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| shannon_ent | 0 | 0 | 100.000 % | 100.000 % | 0 |
| frac_big_drr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| max_drr_norm | 0 | 0 | 100.000 % | 100.000 % | 0 |
| p_coherence | 0 | 0 | 100.000 % | 100.000 % | 0 |
| p_corr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| qrs_corr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| hr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| frac_pvc | 0 | 0 | 100.000 % | 100.000 % | 0 |
| frac_unknown | 0 | 0 | 100.000 % | 100.000 % | 0 |

windows with all 104 columns within tolerance: 1347/1347 (100.000 %)

### Float-only build (`-DAFDET_FLOAT_ONLY`): 1347 windows (mitdb/100 60, mitdb/201 60, afdb/04015 1227)
| feature | max abs err | max rel err | bit-exact | within tol | NaN mismatches |
|---|---|---|---|---|---|
| n_beats | 0 | 0 | 100.000 % | 100.000 % | 0 |
| mean_rr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| median_rr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| sdnn | 1.19e-07 | 2.01e-07 | 61.563 % | 100.000 % | 0 |
| rmssd | 1.19e-07 | 1.2e-07 | 87.082 % | 100.000 % | 0 |
| rmssd_norm | 1.19e-07 | 1.43e-07 | 65.256 % | 100.000 % | 0 |
| pnn20 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| pnn50 | 0 | 0 | 100.000 % | 100.000 % | 0 |
| cov | 1.79e-07 | 2.24e-07 | 52.914 % | 100.000 % | 0 |
| mad_drr_norm | 5.96e-08 | 1.64e-07 | 83.575 % | 100.000 % | 0 |
| iqr_drr_norm | 5.96e-08 | 1.19e-07 | 82.183 % | 100.000 % | 0 |
| sampen | 1.19e-07 | 1.67e-05 | 27.803 % | 100.000 % | 0 |
| cosen | 4.77e-07 | 1.16e-07 | 73.515 % | 100.000 % | 0 |
| tpr | 1.19e-07 | 1.16e-07 | 84.428 % | 100.000 % | 0 |
| sd1 | 1.19e-07 | 1.86e-07 | 60.004 % | 100.000 % | 0 |
| sd2 | 2.98e-07 | 4.62e-07 | 36.266 % | 100.000 % | 0 |
| sd1_sd2 | 9.54e-07 | 5.56e-07 | 25.780 % | 100.000 % | 0 |
| shannon_ent | 4.77e-07 | 2.28e-07 | 58.909 % | 100.000 % | 0 |
| frac_big_drr | 0 | 0 | 100.000 % | 100.000 % | 0 |
| max_drr_norm | 4.77e-07 | 1.51e-07 | 78.582 % | 100.000 % | 0 |
| p_coherence | 1.72e-05 | 0.000524 | 2.042 % | 100.000 % | 0 |
| p_corr | 1.84e-05 | 0.000319 | 5.345 % | 100.000 % | 0 |
| qrs_corr | 2.57e-06 | 3.13e-05 | 27.413 % | 100.000 % | 0 |
| hr | 1.53e-05 | 1.65e-07 | 82.387 % | 100.000 % | 0 |
| frac_pvc | 0 | 0 | 100.000 % | 100.000 % | 0 |
| frac_unknown | 0 | 0 | 100.000 % | 100.000 % | 0 |

windows with all 104 columns within tolerance: 1347/1347 (100.000 %)

### Device streaming: per-window band-pass with a margin M (instead of whole-record filtfilt)
| margin | max abs err (signal features) | max rel err | bit-exact columns (signal) | windows all-in-tol |
|---|---|---|---|---|
| 1 s | 0.0127 | 0.114 | 0.48 % (RR max err 0) | 58/1347 (4.31 %) |
| 2 s | 0.00167 | 0.0204 | 6.09 % (RR max err 0) | 815/1347 (60.50 %) |
| 5 s | 1.55e-06 | 7.04e-06 | 64.06 % (RR max err 0) | 1347/1347 (100.00 %) |
| 10 s | 7.45e-09 | 1.2e-07 | 99.98 % (RR max err 0) | 1347/1347 (100.00 %) |

The RR features never depend on the filter, so their error is 0 for every margin. With M ≥ 5 s, every window
meets the tolerance; the column applied is the float-only tolerance. With M = 10 s, 99.98 % of the
signal-feature values are bit-exact. **Use M = 10 s** for a device that cannot hold the whole record, or filter
the whole buffered record for bit-exact output.

## Filter equivalence

On arm64, scipy's `sosfiltfilt` was built with FMA contraction. The portable (default) C kernel matches scipy's
float32 output in 99.999 % of samples on these records. The rest differ by 1 float32 ulp: max 5.7e-14 on
mitdb 100, 3.7e-9 on 201, 1.5e-8 mV on 04015. None of these differences changed a feature.

The `-DAFDET_FILT_FMA` build reproduces scipy's arm64 kernel and is bit-identical on every sample. The test checks
this on Apple silicon.

## Features that could not be matched exactly

The device build has none. Remaining sources of possible last-bit differences on other platforms:
* the BLAS summation order inside `np.corrcoef`
* the platform's `log`/`log2`
* how the scipy wheel was compiled (FMA)

The tolerance above covers all of these by orders of magnitude.
