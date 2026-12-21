# afdet_model: LightGBM AF classifier as portable C99

This folder holds the AF window classifier as C99 code generated from a LightGBM model by `scripts/export_lgbm_c.py`. It has no malloc, no static RAM and no dependency other than `<math.h>`. The PC (LightGBM) and the device (ESP32, float32) run the same model, and `tests/test_lgbm_export.py` shows they give the same answers. The measured numbers are in [VALIDATION.md](VALIDATION.md). This is the evidence for ANSI/AAMI EC57 section 3.3.

| file | content |
|---|---|
| `afm_model.h` / `afm_model.c` | generated from `models/A_ptd_w30_ctx1-3-10.txt` (SHA-256 in the header, `AFM_MODEL_SHA256`). **Do not edit.** Re-export whenever the model changes, for example after the EC57 retrain on afdb + LTAFDB. |

## Generate

```sh
PYTHONPATH=src .venv/bin/python scripts/export_lgbm_c.py models/<model>.txt [--name afm] [--out firmware/afdet_model]
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_lgbm_export.py      # equivalence proof
```

The test exports `models/A_ptd_w30_ctx1-3-10.txt`. To validate a different model, change `MODEL` in the test.

## API (`afm_model.h`)

```c
#define AFM_N_FEATURES 104        /* 26 base RR/QRS features + medians over +-1, +-3, +-10 windows */
float afm_predict_proba(const float *x);      /* P(AF) = lightgbm Booster.predict(x); double accumulation   */
float afm_predict_proba_f32(const float *x);  /* same, float-only arithmetic (no soft-double)                */
float afm_predict_raw(const float *x);        /* raw score (sum of leaves)                                 */
void  afm_predict_leaf_index(const float *x, int16_t *leaf);  /* validation hook = predict(pred_leaf=True) */
```

`x` is the 104-column window feature vector in training column order, as built by `scripts/train_ptd.py recontext()`. Use NaN for a missing feature. The device decision is `p >= 0.32`, the threshold used in the PC evaluation.

Both probability variants pass the 1e-5 test bound and give zero decision flips. On the ESP32 the hardware FPU is single precision, so `afm_predict_proba` adds 400 software double additions, which is negligible. Use `_f32` if you want FPU-only code.

Build with `cc -std=c99 -Wall -Wextra` (warning-clean, also with `-pedantic -Werror`). **Do not use `-ffast-math`**: it breaks NaN tests, and the file refuses to compile under it with `#error`.

## Numeric semantics (LightGBM 4.x, reproduced exactly)

For each split node (LightGBM `Tree::NumericalDecision`):

1. **Zero-snap.** If the value is not NaN and `!(|v| > 1e-35f)`, it is set to 0. This matches LightGBM's dense-row parser, which drops entries with `|v| <= kZeroThreshold` (missing entries then read as 0.0).
2. **Missing values:**
   - `missing_type None`: NaN is treated as 0.0.
   - `missing_type Zero`: NaN becomes 0.0, and 0.0 goes to the default child.
   - `missing_type NaN`: NaN goes to the default child.
   - The default child is left if `default_left`, otherwise right.
3. Otherwise the value goes left if `v <= threshold`. Only `decision_type '<='` is supported. Categorical splits (`'=='`), linear trees, multiclass, non-`binary` objectives and `average_output` (random forest) make the exporter fail with an `ExportError`.
4. **Output.** `raw` is the sum of the leaf values of all trees (shrinkage is already folded into the leaves). The probability is `1/(1+exp(-sigmoid*raw))`, with `sigmoid` parsed from the objective string (`binary sigmoid:1` gives 1.0, emitted as `AFM_SIGMOID`). `num_class` must be 1.

**Thresholds (design choice).** LightGBM stores double thresholds and compares `(double)v <= thr`. The exporter stores each threshold as a float32 `T`, the largest float32 `<= thr` (rounded toward -inf, using `nextafter` when round-to-nearest lands above `thr`). For every float32 `v`, `v <= T` holds exactly when `(double)v <= thr`. So float32 inputs follow bit-for-bit the same tree path as LightGBM fed the same float32 values, with no double thresholds in ROM. The exporter checks this rule on every threshold at export time. Plain round-to-nearest `(float)thr` would be wrong: it changed the tree path for 5761 of 6000 adversarial test rows (see VALIDATION.md).

**The only approximation** is that leaf values are stored as float32 (relative error at most 2^-24 per leaf). Measured effect: |dp| below 5e-7 with float accumulation and below 5e-8 with double accumulation.

## Memory (current model: 400 trees, 11 487 splits, 11 887 leaves)

| table | type | bytes |
|---|---|---:|
| `split_feature` | uint8 per split | 11 487 |
| `threshold` | float per split | 45 948 |
| `flags` (default_left, missing_type) | uint8 per split | 11 487 |
| `left_child`, `right_child` | int8 per split (int16 if a tree has >= 127 nodes) | 22 974 |
| `leaf_value` | float per leaf | 47 548 |
| `tree_node_offset`, `tree_leaf_offset` | int32 per tree | 3 204 |
| **total ROM (const, in flash)** | | **142 648** |

Measured object size: `__TEXT` 143 836 B at -O2 and 143 344 B at -Os, with `__DATA` 0 B. RAM: no static or global state. The stack holds a few scalars per call (no arrays). Speed: about 6.5 µs per prediction on an Apple arm64 host. On the ESP32 it should be well under 1 ms per 30 s window (this estimate has not been measured on the device).

Child encoding follows LightGBM: `>= 0` is an internal node index and `< 0` is `~leaf_index`, both relative to the tree. Node and leaf indices are the same as LightGBM's `split_index` and `leaf_index`, so any path can be traced back to `Booster.dump_model()`.

Copyright (c) 2026 Puneet Gani. MIT License.
