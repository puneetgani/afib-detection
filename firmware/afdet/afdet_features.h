/*
 * afdet_features.h - AF-detector feature extraction for single-lead ECG (ESP32 / MCU friendly).
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 *
 * C99 port of the Python reference implementation used to train the AF model:
 *   src/afib_detect/features.py   rr_features(), p_wave_features(), window_feature_matrix(), add_context()
 *   src/afib_detect/pipeline.py   _det_features()   (frac_pvc, frac_unknown from the beat classifier)
 *   src/afib_detect/inference.py  _features()       (base + nanmedian context at k = 1, 3, 10 -> 104 columns)
 *   src/afib_detect/qrs.py        bandpass()        (2nd-order Butterworth 0.5-40 Hz, scipy sosfiltfilt)
 *
 * Pipeline (fs = 128 Hz, 30-s non-overlapping windows starting at sample 0, last partial window dropped):
 *   1. afdet_filtfilt():          zero-phase 0.5-40 Hz band-pass of the raw ECG (exactly scipy's sosfiltfilt,
 *                                 odd padding, sosfilt_zi initial conditions).
 *   2. afdet_window_features():   26 base features of one window from its beats (sample indices + WFDB types
 *                                 from firmware/beatdet) and the band-passed signal.
 *   3. afdet_context_row():       104-column model input of window i = base(i) followed by the NaN-ignoring median
 *                                 of base over windows [i-k, i+k] (clipped to the recording) for k = 1, 3, 10.
 *                                 The context is NON-CAUSAL: window i can be scored once window i+10 is complete
 *                                 (5 min latency). Retrospective processing keeps the base rows of the last
 *                                 21 windows (21 x 26 x 4 B = 2184 B); see README.md.
 *
 * No malloc, no global mutable state (re-entrant). All memory is caller-provided: one afdet_work (see
 * afdet_work_size(): 12744 B with the defaults AFDET_MAX_FS = 500, AFDET_MAX_BEATS = 256 and double
 * accumulation; 6688 B with AFDET_MAX_FS = 128, AFDET_MAX_BEATS = 160). Stack < 1 KB. Code ~6-11 KB.
 *
 * Numerics: quantities that numpy computes in float64 (all RR/HRV statistics, correlations, the filter) use
 * afd_acc = double by default; quantities numpy computes in float32 (ensemble averages / variances of the
 * float32 signal) use float with numpy's pairwise summation order, so the C output matches the Python
 * reference to the last float32 bit in almost all windows (see VALIDATION.md). Define AFDET_FLOAT_ONLY to use
 * float everywhere (ESP32 hardware FPU only); the resulting differences are quantified in VALIDATION.md.
 * Do not compile with -ffast-math (NaN semantics) and keep floating-point contraction off (-ffp-contract=off
 * for GCC; clang honours the pragma in the .c file).
 *
 * NaN semantics are those of the Python reference: a feature is NaN exactly where Python gives NaN
 * (e.g. RR features with < 4 beats, sampen/cosen with < 5 beats, sd1_sd2 when sd2 == 0, P-wave features with
 * < 3 complete P regions, frac_pvc/frac_unknown with no beats or types == NULL).
 */
#ifndef AFDET_FEATURES_H
#define AFDET_FEATURES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef AFDET_MAX_FS
#define AFDET_MAX_FS 500                /* highest supported sampling rate (sizes the template buffers) */
#endif
#ifndef AFDET_MAX_BEATS
#define AFDET_MAX_BEATS 256             /* beats per window (30 s at 300 bpm = 150) */
#endif
#define AFDET_SEG_MAX (AFDET_MAX_FS / 4 + 1)    /* P region 250 -> 80 ms before R, QRS region +-60 ms */

#define AFDET_N_BASE 26                 /* 24 RR/P-wave features + frac_pvc + frac_unknown */
#define AFDET_N_SCALES 3                /* context half-widths k = 1, 3, 10 windows */
#define AFDET_N_FEATURES (AFDET_N_BASE * (1 + AFDET_N_SCALES))   /* 104 = model input */
#define AFDET_CTX_MAX 10                /* largest context half-width */

#define AFDET_FILT_FS 128               /* sampling rate of the hard-coded band-pass coefficients */
#define AFDET_FILT_PADLEN 15            /* scipy sosfiltfilt default padlen for the 2-section band-pass */

/* Base feature indices (FEATURE_NAMES order of features.py, then pipeline._det_features). */
enum {
    AFDET_N_BEATS, AFDET_MEAN_RR, AFDET_MEDIAN_RR, AFDET_SDNN, AFDET_RMSSD, AFDET_RMSSD_NORM, AFDET_PNN20,
    AFDET_PNN50, AFDET_COV, AFDET_MAD_DRR_NORM, AFDET_IQR_DRR_NORM, AFDET_SAMPEN, AFDET_COSEN, AFDET_TPR,
    AFDET_SD1, AFDET_SD2, AFDET_SD1_SD2, AFDET_SHANNON_ENT, AFDET_FRAC_BIG_DRR, AFDET_MAX_DRR_NORM,
    AFDET_P_COHERENCE, AFDET_P_CORR, AFDET_QRS_CORR, AFDET_HR, AFDET_FRAC_PVC, AFDET_FRAC_UNKNOWN
};

#ifdef AFDET_FLOAT_ONLY
typedef float afd_acc;
#else
typedef double afd_acc;
#endif

/* Scratch memory for afdet_window_features (no state is kept between calls). */
typedef struct {
    afd_acc rr[AFDET_MAX_BEATS];
    afd_acc drr[AFDET_MAX_BEATS];
    afd_acc tmp[AFDET_MAX_BEATS];
    afd_acc cs[AFDET_MAX_BEATS];        /* per-beat correlations with the ensemble average */
    float var[AFDET_MAX_BEATS];         /* per-beat P-region variances */
    float avg[AFDET_SEG_MAX];           /* ensemble average */
    float row[AFDET_SEG_MAX];           /* one centred beat segment */
    float sq[AFDET_SEG_MAX];            /* squared deviations (variance scratch) */
    afd_acc t0[AFDET_SEG_MAX], t1[AFDET_SEG_MAX];   /* float64 copies for np.corrcoef */
} afdet_work;

/* Feature names, index-aligned with the enum (base) and the 104-column vector ("<name>@ctx<k>"). */
extern const char *const afdet_base_names[AFDET_N_BASE];
extern const int afdet_ctx_scales[AFDET_N_SCALES];

/*
 * Zero-phase 0.5-40 Hz band-pass at fs = 128 Hz, identical to scipy.signal.sosfiltfilt(butter(2, [0.5, 40],
 * 'band', fs=128, output='sos'), x) (odd extension of AFDET_FILT_PADLEN samples, steady-state initial
 * conditions), cast to float32. x and y may alias. work: n + 2 * AFDET_FILT_PADLEN afd_acc values.
 * Returns 0, -1 if n <= AFDET_FILT_PADLEN (scipy raises), -2 if fs != AFDET_FILT_FS.
 */
int afdet_filtfilt(const float *x, int32_t n, float fs, float *y, afd_acc *work);

/*
 * 26 base features of one window.
 *   sig, sig_len: band-passed signal. Beat indices are relative to sig. For bit-exact agreement with the
 *                 Python reference, sig must either start at the recording start or contain >= 250 ms before
 *                 the window, and either end at the recording end or contain >= 60 ms after the window
 *                 (P/QRS regions of beats near the window edges reach outside the window).
 *   beats:        sorted sample indices of the beats inside the window [s, s + w), n_beats of them.
 *   types:        WFDB beat codes from beatdet (1 normal, 5 PVC, 13 unknown); NULL -> frac_pvc/unknown NaN.
 *   fs:           sampling rate (Hz), <= AFDET_MAX_FS.
 * Returns 0, -1 if n_beats > AFDET_MAX_BEATS or n_beats < 0, -2 if fs is out of range.
 */
int afdet_window_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats,
                          const uint8_t *types, int32_t n_beats, float fs, float out[AFDET_N_BASE]);

/* Number of windows of win_len samples in a recording of n samples (Python window_starts). */
int32_t afdet_n_windows(int32_t n, int32_t win_len);

/*
 * Base features of every window of a buffered recording (sorted beats over the whole buffer, indices
 * relative to sig). out: afdet_n_windows(sig_len, win_len) x AFDET_N_BASE, row-major.
 * Returns the number of windows, or a negative error from afdet_window_features.
 */
int32_t afdet_record_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats,
                              const uint8_t *types, int32_t n_beats, float fs, int32_t win_len, float *out);

/*
 * 104-column model input of window i. base: n_rows x AFDET_N_BASE rows of CONSECUTIVE windows of one
 * recording (row-major); the context of row i uses rows max(0, i-k) .. min(n_rows-1, i+k). A device keeping a
 * sliding buffer of the last 2 * AFDET_CTX_MAX + 1 = 21 base rows gets Python's result as long as the buffer
 * holds every row of [i-10, i+10] that exists in the recording.
 */
void afdet_context_row(const float *base, int32_t n_rows, int32_t i, float out[AFDET_N_FEATURES]);

/* afdet_context_row for every row: out is n_rows x AFDET_N_FEATURES. */
void afdet_context_matrix(const float *base, int32_t n_rows, float *out);

/* sizeof(afdet_work) and sizeof(afd_acc), for bindings. */
int32_t afdet_work_size(void);
int32_t afdet_acc_size(void);

#ifdef __cplusplus
}
#endif
#endif
