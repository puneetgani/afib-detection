# beatdet: QRS detector and beat classifier for MCUs (MIT)

This is a streaming single-lead QRS detector with a beat classifier (normal / PVC / unknown) in portable C99 with
float32 arithmetic. The same file is used in two places:
* **training and evaluation**, through `src/afib_detect/beatdet.py` (ctypes), as detector `ptd` in the pipeline;
* **the device** (ESP32 and other MCUs). The beats the AF model is trained on are therefore exactly the beats the
  firmware produces.

## Design
The detector is a Pan-Tompkins filter chain (5–15 Hz band-pass → 5-point derivative → |·| → 100 ms moving-window
integration). Its decision logic follows Hamilton & Tompkins (1986): the threshold is set from the medians of the
last 8 QRS peaks and the last 8 noise peaks, one QRS is allowed per 200 ms, and a search-back runs after
1.8 × the median RR. It was written from the publications. OSEA / newOseaClassifier (GPL-2) served only as a design
reference and as the benchmark, and none of its code is included.

Additions:

| | |
|---|---|
| Any sampling rate up to `BD_MAX_FS` (default 500 Hz) | no resampling to 200 Hz |
| 2-s learning phase, candidate peaks replayed afterwards | no beats lost at start-up (OSEA: 8 s) |
| Baseline-shift test (biphasic slopes) and T-wave test (slope < 0.8 × last QRS within 360 ms) | |
| Search-back only accepts QRS-like slopes | fewer false beats in noise |
| Polarity-aware R-peak localisation on 0.5–40 Hz, with group-delay compensation | median R offset 0 ms |
| Template classifier: dominant-beat correlation (±2-sample alignment), slope-based QRS width, amplitude, prematurity plus compensatory pause, PVC template memory, noise check, re-learning of the dominant template | |

## API
```c
#include "beatdet.h"
static bd_state det;                 // ~24.6 KB at BD_MAX_FS 500; -DBD_MAX_FS=128 gives ~7 KB
bd_init(&det, 128.0f);
// for every ADC sample (in mV):
bd_beat out[BD_MAX_EMIT];
int n = bd_process(&det, sample_mv, out);
for (int i = 0; i < n; i++) handle_beat(out[i].sample, out[i].type);   // 1 = N, 5 = PVC, 13 = unknown
```
Beats are emitted in time order with a short delay (one beat for classification, plus the 200 ms peak hold). There
is no `malloc`. `bd_set_params()` overrides the tunables, and `bd_get_reasons()` reports which classifier rule
labelled each beat (diagnostics).

## Evaluation
Run `PYTHONPATH=src python scripts/ptd_eval.py --split train|test --osea [--noise]` (MIT-BIH at 128 Hz, first 5 s
skipped, 150 ms match window). Tuning used the **training records only**. See the main README for the numbers on
the held-out test records.

## Tests
`PYTHONPATH=src:tests pytest tests/test_beatdet.py`: sampling rates 128/250/360 Hz, irregular AF-like rhythm,
learning-phase beats, amplitude/polarity invariance, PVC classification, and degenerate input.
