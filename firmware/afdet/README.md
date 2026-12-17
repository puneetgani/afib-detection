# afdet: AF-detector feature extraction in C99 (MIT)

This is the device implementation of the features the AF model (LightGBM, `ptd` detector, 30-s windows,
context k = 1, 3, 10) is trained on. It is a C99 port of the Python reference:

| Python (reference) | C (`afdet_features.c`) |
|---|---|
| `qrs.bandpass(x, 128)`: Butterworth order 2, 0.5-40 Hz, `scipy.signal.sosfiltfilt` | `afdet_filtfilt()` |
| `features.rr_features()` + `p_wave_features()` (24 features) | `afdet_window_features()`, columns 0-23 |
| `pipeline._det_features()` `frac_pvc`, `frac_unknown` | `afdet_window_features()`, columns 24-25 |
| `features.window_feature_matrix()`, `windows.window_starts()` | `afdet_record_features()`, `afdet_n_windows()` |
| `features.add_context()` (nanmedian over ±k windows), `inference._features()` | `afdet_context_row()`, `afdet_context_matrix()` |

The Python binding is `src/afib_detect/afdet_features.py`. It compiles this file into `tools/afdet/libafdet.dylib`
and rebuilds it when the source changes, the same way `beatdet.py` builds the beat detector. The comparison
against Python is in `tests/test_afdet_features.py`, and the results are in [VALIDATION.md](VALIDATION.md).

## Design

* **Same code on PC and device.** The training and evaluation pipeline can call the C file through ctypes, and the
  ESP32 runs the same C file. Style follows `firmware/beatdet`: C99, no malloc, no global mutable state, MIT
  licence. The code builds with no warnings under `-Wall -Wextra -pedantic -Wshadow`.
* **Same operation order as numpy.** Every reduction reproduces numpy 2.x's pairwise summation (sequential below
  8 elements, 8 interleaved accumulators up to 128, then recursive halving). Values that numpy computes in float32
  are computed in float32 here: the ensemble average and variances of the float32 band-passed signal. Values numpy
  computes in float64 use `afd_acc` (`double` by default): RR/HRV statistics, `np.corrcoef`, `np.nanmean`, and the
  IIR filter state. The code also reproduces the following numpy details: `np.percentile` linear interpolation
  with numpy's two-sided `_lerp`, `np.histogram` bin-edge correction, `np.median`, the `np.corrcoef` scaling
  order (`c *= 1/(N-1)`, then `/ sd0`, then `/ sd1`, then clip), and the masked-array `np.nanmedian`
  (`(lo + hi) / 2` in float32).
* **The filter is scipy's own algorithm.** The C filter uses the second-order-section coefficients and
  `sosfilt_zi` for 128 Hz, hard-coded in shortest-repr double precision. It applies the odd extension of
  `padlen = 15` samples, computed in float32 as scipy does for a float32 input. It runs the scipy `_sosfilt`
  direct-form-II-transposed kernel forward and backward, then casts the result to float32.
* **NaN means the same as in Python.**

  | Condition | Features that are NaN |
  |---|---|
  | < 4 beats | all RR features |
  | < 5 beats | `sampen` and `cosen` |
  | `sd2 == 0` | `sd1_sd2` |
  | < 3 beats, or < 3 complete P/QRS regions | P-wave and QRS features |
  | every per-beat correlation is NaN | P-wave and QRS correlation features |
  | no beats | `frac_pvc` and `frac_unknown` |
  | every neighbour is NaN | the context median |

  Do not build with `-ffast-math`.
* **Floating-point contraction is off.** FMA changes the rounding. The C file sets `#pragma STDC FP_CONTRACT OFF`
  for clang. For GCC/ESP-IDF, add `-ffp-contract=off`. With `-std=c99` GCC already defaults to `off`, but the
  explicit flag documents the intent.

## API (`afdet_features.h`)

```c
int     afdet_filtfilt(const float *x, int32_t n, float fs, float *y, afd_acc *work);   /* work: n + 30 */
int     afdet_window_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats,
                              const uint8_t *types, int32_t n_beats, float fs, float out[26]);
int32_t afdet_n_windows(int32_t n, int32_t win_len);
int32_t afdet_record_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats,
                              const uint8_t *types, int32_t n_beats, float fs, int32_t win_len, float *out);
void    afdet_context_row(const float *base, int32_t n_rows, int32_t i, float out[104]);
void    afdet_context_matrix(const float *base, int32_t n_rows, float *out);
```

* `beats` and `types` are the output of `bd_run` / `bd_process` in `firmware/beatdet`: sample indices and WFDB
  codes 1, 5 or 13. The beats must be sorted, and their indices are relative to `sig`.
* `afdet_window_features` reads P-wave and QRS regions that can reach outside the window: 250 ms before the first
  beat and 60 ms after the last one. For bit-exact agreement, `sig` must either start at the recording start or
  hold at least 250 ms before the window. Likewise, it must either end at the recording end or hold at least 60 ms
  after the window.
* Column order of the 104-vector:
  * base: `n_beats … hr, frac_pvc, frac_unknown`
  * then the same 26 features as `@ctx1`, `@ctx3` and `@ctx10`

  This equals `inference.feature_names("ptd", [1, 3, 10])`. Names are in `afdet_base_names[]`.

### Device flow (retrospective / Holter-style)

The context is **non-causal**: window *i* uses windows *i-10 … i+10*. Process it retrospectively:

1. Store the raw ECG (flash/SD, or PSRAM) and run `bd_process` on it as it arrives. Keep the beats and types of
   the current window.
2. When window *i* plus a margin *M* of signal on each side is available, run `afdet_filtfilt` on the segment
   `[s_i - M, s_i + 30 s + M]`, clipped to the recording. Then run `afdet_window_features` on window *i*, using
   beat indices shifted by the segment start. Append the 26 floats to a buffer of base rows.
3. Keep the last 21 base rows. Once row *i+10* exists, `afdet_context_row(rows, n_rows, i - first_row, out)`
   gives the 104-vector of window *i*, which goes to the model. At the end of the recording, score the last 10
   windows with the rows that exist. This matches Python's clipping at the record end.

Latency is 10 windows: 5 minutes, plus the margin.

Per-window filtering with a margin is not identical to filtering the whole record, because the IIR transients
differ. The effect is measured in [VALIDATION.md](VALIDATION.md):

| Margin *M* | Signal-derived features | RR features |
|---|---|---|
| 10 s | bit-exact in 99.98 % of values, max abs err 7.5e-9 | bit-exact |
| 5 s | max rel err 7e-6 | bit-exact |
| 2 s or less | not recommended | — |

**Use M = 10 s.** To get bit-exact output, filter the whole buffered record in one call instead (`work` holds
*n* + 30 doubles).

## Memory (defaults: `AFDET_MAX_FS` 500, `AFDET_MAX_BEATS` 256)

| Item | Bytes | Notes |
|---|---|---|
| `afdet_work` (scratch, reusable) | 12 744 | 6 688 with `-DAFDET_MAX_FS=128 -DAFDET_MAX_BEATS=160`; 7 640 / 3 860 with `-DAFDET_FLOAT_ONLY` |
| Base-row buffer for the context | 2 184 | 21 windows × 26 × float32 |
| Output vector | 416 | 104 × float32 |
| Beats + types of one window | 1 280 | 256 × (int32 + uint8) |
| Filter segment, M = 10 s (50 s at 128 Hz) | 25 600 + 51 440 | float32 signal + double work (n + 30). Float-only build: 25 720 work |
| Stack | < 1 KB | `-fstack-usage`: deepest chain is `afdet_window_features` (272) → `region_features` (320) → `sum_a` (64 × 2) |
| Code (ROM) | ~6.3 KB `-Os`, ~11 KB `-O2` | arm64 host build. Expect a similar size on Xtensa, plus libm `log`, `log2`, `sqrt` and soft-double helpers (a few KB) |
| Constant data | ~0.6 KB | names table, filter coefficients |

Total RAM for the device path with M = 10 s and double accumulation is about 94 KB. Most of that is the filter
segment, which can live in PSRAM. Ways to reduce it:

* Use `-DAFDET_FLOAT_ONLY` for float32 filter work: about 68 KB.
* Use the whole-record filter on a PSRAM buffer.

### CPU (estimated, not measured on hardware)

The ESP32 FPU is single precision, so `double` is software-emulated, at roughly 50-100 cycles per operation.

| Work per 30-s window | Approximate cost | At 240 MHz |
|---|---|---|
| Filter, 50-s segment | 6 400 samples × 2 passes × 2 sections × 9 double ops ≈ 230 k ops ≈ 12-23 M cycles | 50-100 ms |
| Sample entropy | ≤ 11 k double comparisons | |
| Correlations | ≈ 150 beats × 22 samples × 6 double ops | |
| Everything else | O(n) on n ≤ 256 | |

Total is well under 1 % CPU at one window per 30 s. `-DAFDET_FLOAT_ONLY` uses the hardware FPU.

## Known numeric differences

1. **Default (device) build: none observed.** On mitdb 100, mitdb 201 and afdb 04015 (1347 windows × 104
   columns), the full device path is bit-identical to the Python pipeline, including every NaN. Full device path
   means C filter → C features → C context, compared with `bandpass` → `_features`.
2. **Filter.** scipy's macOS arm64 wheel was compiled with FMA contraction of the `_sosfilt` kernel. The exact
   form found is `xn = fma(b0,x,z0); z0 = fma(b1,x,-(a1*xn)) + z1; z1 = fma(b2,x,-(a2*xn))`. x86-64 wheels
   probably use plain arithmetic, because the x86-64 baseline has no FMA (not verified).
   * The portable C kernel has no contraction. On arm64 it matches scipy's float32 output in 99.999 % of samples.
     The rest differ by 1 float32 ulp (≤ 1.5e-8 mV).
   * `-DAFDET_FILT_FMA` reproduces the arm64 form, and is bit-identical on every sample (the test checks this on
     Apple silicon).
   * The 1-ulp flips did not change any feature value on the three records.
3. **`np.corrcoef` uses BLAS `dot`.** Its summation order is implementation-defined. C sums sequentially. This can
   change the last bit of the float64 correlation, which almost never survives the cast to float32. It was not
   observed here. The test tolerance for signal-derived columns, 1e-5 + 1e-4·|x|, covers it.
4. **`-DAFDET_FLOAT_ONLY` (float32 everywhere).** NaN positions and the discrete features are identical. Discrete
   features are `n_beats`, `pnn20`, `pnn50`, `frac_big_drr`, the means of RR and the type fractions.
   * Other RR features: up to 2 float32 ulp (max abs 1.5e-5 on `hr`, rel ≤ 6e-7, except `sampen` near 0).
   * P-wave and QRS features: max rel 5e-4.

   Use this build only if double emulation is too slow.
5. **Per-window filtering on the device.** See the margin table above. The RR features never change.
6. **Window bounds.** The beat limit is `AFDET_MAX_BEATS` per window. More beats returns -1; Python has no limit.
   With the beatdet 200-ms refractory period, at most 150 beats fit in a 30-s window. Signals are limited to
   `fs ≤ AFDET_MAX_FS`. Filter coefficients are only provided for 128 Hz, the model's rate.
