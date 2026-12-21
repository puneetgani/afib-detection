/*
 * beatdet.h - streaming QRS detector + beat classifier for single-lead ECG (ESP32 / MCU friendly).
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 *
 * Design: Pan-Tompkins style filter chain (5-15 Hz band-pass, derivative, rectification, moving-window
 * integration) with median-based adaptive thresholds and search-back as described by Hamilton & Tompkins
 * (IEEE TBME 33(12), 1986) and Pan & Tompkins (IEEE TBME 32(3), 1985). Written from those publications; it is an
 * independent implementation (no OSEA / newOseaClassifier source code), with these additions:
 *   - any sampling rate up to BD_MAX_FS (no resampling to 200 Hz),
 *   - 2-s learning phase whose candidate peaks are detected retroactively (no beats lost at start-up),
 *   - T-wave rejection by slope comparison and baseline-shift rejection by biphasic-slope test,
 *   - QRS-shape check on search-back candidates,
 *   - polarity-aware R-peak localisation on a 0.5-40 Hz signal,
 *   - template beat classifier: dominant-template correlation (+-2 sample alignment), QRS width, amplitude,
 *     prematurity + compensatory pause, PVC template memory, noise check, dominant-template re-learning.
 *
 * Fixed memory (no malloc), float32 arithmetic (ESP32 has a single-precision FPU). One bd_state is ~25 KB at
 * BD_MAX_FS = 500 Hz; reduce BD_MAX_FS for smaller RAM.
 *
 * Output beat types follow WFDB codes: BD_NORMAL (1), BD_PVC (5), BD_UNKNOWN (13).
 * Beats are emitted in time order, typically 0.3-2 s after they occur (one-beat classification delay).
 */
#ifndef BEATDET_H
#define BEATDET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef BD_MAX_FS
#define BD_MAX_FS 500
#endif
#define BD_RING_S 4                         /* seconds of filtered signal kept for localisation/search-back */
#define BD_RING (BD_MAX_FS * BD_RING_S)
#define BD_SEG_MAX (2 * (BD_MAX_FS * 120 / 1000) + 1)   /* beat segment: +-120 ms */
#define BD_NV_TEMPL 4                       /* stored PVC morphologies */
#define BD_LEARN_PEAKS 32
#define BD_MAX_EMIT 4

#define BD_NORMAL 1
#define BD_PVC 5
#define BD_UNKNOWN 13

typedef struct { int32_t sample; uint8_t type; } bd_beat;

typedef struct { float b0, b1, b2, a1, a2, z1, z2; } bd_biquad;

typedef struct {
    float b[BD_SEG_MAX];
    int width;          /* samples above 25 % of |max| */
    float p2p;
} bd_seg;

typedef struct {
    /* configuration (derived from fs) */
    float fs;
    int ms100, ms120, ms200, ms360, ms95, mwi_len, seg_half, learn_len;
    /* tunables */
    float th_frac;        /* threshold = noise + th_frac * (qrs - noise) */
    float sb_factor;      /* search-back after sb_factor * median RR */
    float twave_ratio;    /* T wave if slope < twave_ratio * last QRS slope (within 360 ms) */
    float match_corr, wide_ms, premature, noise_lim, loose_corr;
    int fid_delay;        /* group delay of the 0.5-40 Hz path, compensated in the fiducial */
    /* filters */
    bd_biquad hp5, lp15, hp05, lp40;
    float dbuf[5];        /* derivative input history */
    float mwi_buf[BD_MAX_FS / 4 + 1];
    float mwi_sum;
    int mwi_pos;
    /* rings (index = absolute sample % BD_RING) */
    float ecg[BD_RING];   /* 0.5-40 Hz signal */
    float qrsf[BD_RING];  /* 5-15 Hz signal */
    int32_t n;            /* samples processed */
    /* peak finder on the MWI signal */
    float pk_max, last_mwi;
    int32_t pk_idx, pk_since;
    float hold_val; int32_t hold_idx; int hold_cnt;
    /* detection state */
    int learning;
    float learn_max[3];
    int32_t learn_idx[BD_LEARN_PEAKS]; float learn_val[BD_LEARN_PEAKS]; int n_learn;
    float qbuf[8], nbuf[8]; int32_t rrbuf[8];
    float qmed, nmed, thr; int32_t rrmed;
    int32_t last_qrs;     /* MWI index of last accepted QRS */
    int32_t last_fid;     /* fiducial of last accepted QRS */
    float last_slope;
    float sb_val; int32_t sb_idx;
    float sec_max[5]; int sec_pos; float cur_sec_max; int32_t sec_cnt;
    /* classifier */
    int n_beats;
    bd_seg learn_seg[8]; int n_learn_seg;
    float dom[BD_SEG_MAX]; float dom_p2p; int dom_width; int have_dom;
    float vt[BD_NV_TEMPL][BD_SEG_MAX]; int n_vt, vt_next;
    float cand[BD_SEG_MAX]; int cand_cnt;
    int32_t nn_rr[8]; int n_nn; int32_t last_type_fid; int last_type;
    /* one-beat classification delay */
    int have_pending; int32_t pend_fid, pend_rr_pre; bd_seg pend_seg; float pend_noise;
} bd_state;

/* Initialise for sampling rate fs (Hz, <= BD_MAX_FS). Returns 0 on success. */
int bd_init(bd_state *s, float fs);
/* Feed one sample (mV). Writes up to BD_MAX_EMIT finished beats to out; returns how many. */
int bd_process(bd_state *s, float x_mv, bd_beat *out);
/* Emit the beat still waiting for classification at the end of a recording. */
int bd_flush(bd_state *s, bd_beat *out);
/* Convenience for offline use / tests: whole signal in, beats out. Returns number of beats (<= max_out). */
int bd_run(const float *x, int32_t n, float fs, int32_t *samples, uint8_t *types, int32_t max_out);
/* Tunables (defaults in beatdet.c), applied at the next bd_init:
 *  0 th_frac  1 sb_factor  2 twave_ratio  3 match_corr  4 wide_ms  5 premature  6 noise_lim  7 loose_corr */
#define BD_N_PARAMS 9   /* 8 debug: output 100 + deciding rule instead of the class */
void bd_set_params(const float *p, int n);
void bd_get_params(float *p);
/* Diagnostics: beats decided by each classifier rule since the last call (then reset). */
void bd_get_reasons(int32_t *r);
/* Size of bd_state in bytes (for bindings). */
int32_t bd_state_size(void);

#ifdef __cplusplus
}
#endif
#endif
