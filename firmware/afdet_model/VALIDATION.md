# afdet_model: C export vs LightGBM equivalence (EC57 section 3.3 evidence)

This compares the generated C classifier (`afm_model.c`, float32 inputs) with `lightgbm.Booster.predict` (the PC reference) on the same float32 inputs.

- **Model:** `models/A_ptd_w30_ctx1-3-10.txt`, SHA-256 `b5630abaa17ead56f48489bbd7cd4975736ebdca1cd073372bac59cfddf7a862`. 400 trees, 104 features, `binary sigmoid:1`.
- **Test:** `tests/test_lgbm_export.py`. It exports to a temp directory and builds with `cc -O2 -std=c99 -Wall -Wextra -Werror -shared -fPIC`, then calls the library through ctypes.
- **Environment:** LightGBM 4.7.0, numpy 2.4.2, Python 3.11.17, Apple clang 17.0.0 on arm64 (macOS). Run on 2026-12-17 with `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_lgbm_export.py`. Result: **4 passed**.
- **Acceptance:** max |p_C - p_LightGBM| < 1e-5, **zero** decision flips at p >= 0.32, and the leaf reached in every tree matches `predict(pred_leaf=True)` on every row.

## Results

| input set | rows | rows with any tree-path difference | max abs dp (double acc.) | max abs dp (`_f32`) | max abs d raw | flips @0.32 (double / f32) | windows with p >= 0.32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) random + adversarial | 6 000 | **0** | 3.5e-8 | 3.5e-7 | 2.4e-7 | **0 / 0** | 2 179 |
| (b) real features, all 71 records, clean + 4 NSTDB noise variants | 208 320 | **0** | 4.2e-8 | 5.0e-7 | 5.0e-7 | **0 / 0** | 96 855 |

**(a) random + adversarial inputs**
- Features are normal values at scales from 0.01 to 100.
- In 60% of the entries of every split feature, the value is set exactly at a split threshold. The candidates are the float32 floor `T`, `T` plus or minus 1 ulp, and the round-to-nearest float32 of the double threshold.
- 15% of all entries are special values: NaN, +0, -0, ±1e-36, 1e-35, ±2e-35 and ±inf.
- A further 10% of entries are NaN.
- 50 rows are all-NaN and 50 rows are all-zero.

**(b) real feature matrices**
- Source: `data/cache/features_ptd/*.npz` (23 afdb and 48 mitdb records, read-only). Keys `w30_X_ptd` and `noisy_{bw_24,ma_12,em_6,ma_0}_ptd_w30`.
- The 104 columns are rebuilt as in `scripts/train_ptd.py recontext()`: `base = X[:, :26]`, then `hstack(base, add_context(base, k)[:, 26:] for k in (1, 3, 10))`.
- These matrices are float32 in the cache and are nearly NaN-free (NaN fraction 1.6e-6). That is why set (a) includes heavy NaN injection.

The PC evaluation feeds LightGBM these same float32 features. Casting the matrices to float64 changed nothing: max |dp| = 0 and 0 flips. So the device's float32 inputs are the same inputs the PC metrics were computed on.

## Sensitivity check

The test catches real semantic errors. To show this, each fault below was injected into the generated C and test (a) was run again:

| fault injected | rows with a tree-path difference | max abs dp | flips | detected |
|---|---:|---:|---:|---|
| thresholds as `(float)thr` (round-to-nearest) instead of the floor rule | 5 761 / 6 000 | 0.30 | 189 | yes (the exporter also refuses this at export time) |
| `default_left` inverted | 701 / 6 000 | 0.089 | 14 | yes |
| zero-snap (`\|v\| <= 1e-35` set to 0) removed | 0 | — | 0 | no effect on this model: it has no `missing_type Zero` splits and no thresholds strictly inside (-1e-35, 1e-35) |

The zero-snap step is kept so that the C code matches LightGBM's input parser for models where it would matter.

## Model tables and memory

| | |
|---|---|
| trees / split nodes / leaves | 400 / 11 487 / 11 887 |
| split types | `<=` only: 11 368 `missing None`, 119 `missing NaN` (58 default-left, 61 default-right), 0 categorical |
| ROM (const tables) | 142 648 B: split_feature 11 487, threshold 45 948, flags 11 487, children (int8) 22 974, leaf_value 47 548, tree offsets 3 204 |
| object size | `__TEXT` 143 836 B (-O2) / 143 344 B (-Os), `__DATA` 0 B |
| RAM | no static state, a few scalars on the stack |
| host speed | about 6.5 µs per prediction (Apple arm64, -O2) |

## Approximations relative to LightGBM

- **Leaf values stored as float32.** This is the only numeric approximation. Its effect is shown in the dp columns above, at most 5e-7, which is 20 times below the 1e-5 bound.
- **Thresholds.** These are exact for float32 inputs (floor rule, checked for all 11 487 splits). This is not an approximation.
- **Not exercised:** on-target ESP32 execution. The test ran on the host compiler. The code is plain C99 with IEEE float semantics, so the ESP32 (Xtensa, single-precision FPU) is expected to take identical tree paths. The `expf`/`exp` and accumulation rounding may differ in the last ulp, which is well inside the bound. Running `afm_predict_leaf_index` on the device over the same vectors would close this gap.
