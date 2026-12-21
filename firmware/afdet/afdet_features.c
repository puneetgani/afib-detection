/*
 * afdet_features.c - AF-detector feature extraction. See afdet_features.h for the design notes and README.md.
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 *
 * Every computation reproduces the operation order of the Python reference (numpy 2.x / scipy), including
 * numpy's pairwise summation, so that results agree to the last float32 bit wherever possible.
 */
#include "afdet_features.h"

#include <math.h>
#include <string.h>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF            /* no fused multiply-add: keep IEEE results equal to numpy/scipy */
#endif

const char *const afdet_base_names[AFDET_N_BASE] = {
    "n_beats", "mean_rr", "median_rr", "sdnn", "rmssd", "rmssd_norm", "pnn20", "pnn50", "cov",
    "mad_drr_norm", "iqr_drr_norm", "sampen", "cosen", "tpr", "sd1", "sd2", "sd1_sd2", "shannon_ent",
    "frac_big_drr", "max_drr_norm", "p_coherence", "p_corr", "qrs_corr", "hr", "frac_pvc", "frac_unknown"
};
const int afdet_ctx_scales[AFDET_N_SCALES] = {1, 3, 10};

int32_t afdet_work_size(void) { return (int32_t)sizeof(afdet_work); }
int32_t afdet_acc_size(void) { return (int32_t)sizeof(afd_acc); }

/* ------------------------------------------------------------------------------------- numpy-order sums */
/* numpy's pairwise summation (numpy/_core/src/umath/loops_utils.h.src): sequential below 8 elements,
 * 8 interleaved accumulators up to 128, recursive halving above. Used for every reduction numpy performs
 * along a contiguous axis (sum, mean, var, std). */
#define PAIRWISE_SUM(NAME, T)                                                                         \
    static T NAME(const T *a, int32_t n) {                                                            \
        if (n < 8) {                                                                                  \
            T res = (T)-0.0; int32_t i;                                                               \
            for (i = 0; i < n; i++) res += a[i];                                                      \
            return res;                                                                               \
        } else if (n <= 128) {                                                                        \
            T r[8], res; int32_t i, j;                                                                \
            for (j = 0; j < 8; j++) r[j] = a[j];                                                      \
            for (i = 8; i < n - (n % 8); i += 8)                                                      \
                for (j = 0; j < 8; j++) r[j] += a[i + j];                                             \
            res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));                  \
            for (; i < n; i++) res += a[i];                                                           \
            return res;                                                                               \
        } else {                                                                                      \
            int32_t n2 = n / 2;                                                                       \
            n2 -= n2 % 8;                                                                             \
            return NAME(a, n2) + NAME(a + n2, n - n2);                                                \
        }                                                                                             \
    }
PAIRWISE_SUM(sum_f, float)
#ifndef AFDET_FLOAT_ONLY
PAIRWISE_SUM(sum_a, afd_acc)
#else
#define sum_a sum_f
#endif

/* numpy var (ddof = 0) of a contiguous vector: mean, deviations, squares, pairwise sum, divide. tmp: n. */
static float var_f(const float *x, int32_t n, float *tmp) {
    float m = sum_f(x, n) / (float)n; int32_t i;
    for (i = 0; i < n; i++) { float d = x[i] - m; tmp[i] = d * d; }
    return sum_f(tmp, n) / (float)n;
}

static afd_acc var_a(const afd_acc *x, int32_t n, afd_acc *tmp) {
    afd_acc m = sum_a(x, n) / (afd_acc)n; int32_t i;
    for (i = 0; i < n; i++) { afd_acc d = x[i] - m; tmp[i] = d * d; }
    return sum_a(tmp, n) / (afd_acc)n;
}

static void sort_a(afd_acc *v, int32_t n) {          /* insertion sort, n <= AFDET_MAX_BEATS */
    int32_t i, j;
    for (i = 1; i < n; i++) {
        afd_acc x = v[i];
        for (j = i; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
        v[j] = x;
    }
}

/* np.median of a sorted vector: middle element, or the mean of the two middle elements. */
static afd_acc median_sorted(const afd_acc *s, int32_t n) {
    return (n & 1) ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / (afd_acc)2;
}

/* np.percentile(..., method='linear') of a sorted vector, numpy's _lerp included. q in [0, 1]. */
static afd_acc percentile_sorted(const afd_acc *s, int32_t n, afd_acc q) {
    afd_acc vi = (afd_acc)(n - 1) * q, g, a, b, d;
    int32_t lo;
    if (vi >= (afd_acc)(n - 1)) return s[n - 1];
    lo = (int32_t)floor((double)vi);
    g = vi - (afd_acc)lo; a = s[lo]; b = s[lo + 1]; d = b - a;
    return (g >= (afd_acc)0.5) ? b - d * ((afd_acc)1 - g) : a + d * g;
}

/* ------------------------------------------------------------------------------------- band-pass filter */
/* scipy.signal.butter(2, [0.5, 40], 'band', fs=128, output='sos') and sosfilt_zi(sos), repr()-exact. */
static const double SOS[2][6] = {
    {0.40967467451008394, 0.8193493490201679, 0.40967467451008394, 1.0, 0.455472714475894, 0.21225761530565876},
    {1.0, -2.0, 1.0, 1.0, -1.9652929508345802, 0.9658947459476598},
};
static const double SOS_ZI[2][2] = {
    {0.5729174561103265, 0.20111201204648926},
    {-0.9825921306202179, 0.9825921306202245},
};

/* scipy _sosfilt kernel (direct form II transposed per section), in place, zi scaled by x0. */
static void sosfilt_run(afd_acc *x, int32_t n, afd_acc x0) {
    afd_acc z[2][2], c[2][6];
    int32_t i, s;
    for (s = 0; s < 2; s++) {
        for (i = 0; i < 6; i++) c[s][i] = (afd_acc)SOS[s][i];
        z[s][0] = (afd_acc)SOS_ZI[s][0] * x0; z[s][1] = (afd_acc)SOS_ZI[s][1] * x0;
    }
    for (i = 0; i < n; i++) {
        afd_acc xc = x[i];
        for (s = 0; s < 2; s++) {
#ifdef AFDET_FILT_FMA
            /* operation order of scipy's arm64 (macOS) wheel, whose compiler contracted the kernel into FMAs */
            afd_acc xn = fma(c[s][0], xc, z[s][0]);
            z[s][0] = fma(c[s][1], xc, -(c[s][4] * xn)) + z[s][1];
            z[s][1] = fma(c[s][2], xc, -(c[s][5] * xn));
#else
            afd_acc xn = c[s][0] * xc + z[s][0];          /* scipy _sosfilt.pyx, no contraction (x86-64 wheels) */
            z[s][0] = c[s][1] * xc - c[s][4] * xn + z[s][1];
            z[s][1] = c[s][2] * xc - c[s][5] * xn;
#endif
            xc = xn;
        }
        x[i] = xc;
    }
}

int afdet_filtfilt(const float *x, int32_t n, float fs, float *y, afd_acc *work) {
    const int32_t P = AFDET_FILT_PADLEN, N = n + 2 * AFDET_FILT_PADLEN;
    int32_t i;
    if (fs != (float)AFDET_FILT_FS) return -2;
    if (n <= P) return -1;
    /* odd extension, computed in the input precision (float32) as scipy's odd_ext does */
    for (i = 0; i < P; i++) work[i] = (afd_acc)(2.0f * x[0] - x[P - i]);
    for (i = 0; i < n; i++) work[P + i] = (afd_acc)x[i];
    for (i = 0; i < P; i++) work[P + n + i] = (afd_acc)(2.0f * x[n - 1] - x[n - 2 - i]);
    sosfilt_run(work, N, work[0]);
    for (i = 0; i < N / 2; i++) { afd_acc t = work[i]; work[i] = work[N - 1 - i]; work[N - 1 - i] = t; }
    sosfilt_run(work, N, work[0]);
    for (i = 0; i < n; i++) y[i] = (float)work[N - 1 - P - i];     /* reverse back, drop the padding */
    return 0;
}

/* ------------------------------------------------------------------------------------- P-wave / QRS */
/*
 * features.py _templates + p_wave_features for one region [q - a, q + b): centre each complete segment by its
 * float32 mean, ensemble-average (sequential over beats, as numpy does along axis 0), then correlate each
 * centred segment with the average in float64 (np.corrcoef). want_coh: also compute p_coherence.
 */
static int32_t seg_row(const float *sig, int32_t q, int32_t a, int32_t L, float *row) {
    int32_t j; float m;
    for (j = 0; j < L; j++) row[j] = sig[q - a + j];
    m = sum_f(row, L) / (float)L;
    for (j = 0; j < L; j++) row[j] = row[j] - m;
    return L;
}

static afd_acc corrcoef01(const float *p, const float *avg, int32_t L, afd_acc *t0, afd_acc *t1) {
    afd_acc m0, m1, s00 = 0, s11 = 0, s01 = 0, f, c00, c11, c01, r;
    int32_t j;
    for (j = 0; j < L; j++) { t0[j] = (afd_acc)p[j]; t1[j] = (afd_acc)avg[j]; }
    m0 = sum_a(t0, L) / (afd_acc)L; m1 = sum_a(t1, L) / (afd_acc)L;
    for (j = 0; j < L; j++) {
        afd_acc d0 = t0[j] - m0, d1 = t1[j] - m1;
        s00 += d0 * d0; s11 += d1 * d1; s01 += d0 * d1;   /* BLAS dot: summation order not reproducible */
    }
    f = (afd_acc)1 / (afd_acc)(L - 1);                    /* np.cov: c *= 1 / (N - 1) */
    c00 = s00 * f; c11 = s11 * f; c01 = s01 * f;
    r = c01 / (afd_acc)sqrt((double)c00) / (afd_acc)sqrt((double)c11);
    if (r > (afd_acc)1) r = 1;                            /* np.clip(-1, 1); NaN propagates */
    if (r < (afd_acc)-1) r = -1;
    return r;
}

static void region_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats, int32_t nb,
                            double fs, double a_s, double b_s, int want_coh, float *coh, float *corr) {
    const int32_t a = (int32_t)(a_s * fs), b = (int32_t)(b_s * fs), L = a + b;   /* Python int(): truncation */
    int32_t i, j, np_ = 0, nc = 0, ncs = 0;
    *corr = NAN;
    if (coh) *coh = NAN;
    if (L <= 1 || L > AFDET_SEG_MAX) return;
    for (j = 0; j < L; j++) w->avg[j] = 0.0f;
    for (i = 0; i < nb; i++) {
        int32_t q = beats[i];
        if (q - a < 0 || q + b > sig_len) continue;
        seg_row(sig, q, a, L, w->row);
        if (np_ == 0) for (j = 0; j < L; j++) w->avg[j] = w->row[j];
        else for (j = 0; j < L; j++) w->avg[j] += w->row[j];
        if (want_coh) w->var[np_] = var_f(w->row, L, w->sq);
        np_++;
    }
    if (np_ < 3) return;
    for (j = 0; j < L; j++) w->avg[j] = w->avg[j] / (float)np_;
    if (want_coh) {
        float single = sum_f(w->var, np_) / (float)np_ + (float)1e-9;
        float va = var_f(w->avg, L, w->sq);
        *coh = va / single;
    }
    for (i = 0; i < nb; i++) {
        int32_t q = beats[i];
        if (q - a < 0 || q + b > sig_len) continue;
        seg_row(sig, q, a, L, w->row);
        if (!(var_f(w->row, L, w->sq) > 0.0f)) continue;  /* np.std(p) > 0 */
        w->cs[ncs++] = corrcoef01(w->row, w->avg, L, w->t0, w->t1);
    }
    if (ncs == 0) return;                                 /* `if cs else nan` */
    for (i = 0; i < ncs; i++) {                           /* np.nanmean: NaN -> 0 in place, count the rest */
        if (w->cs[i] != w->cs[i]) w->cs[i] = 0; else nc++;
    }
    *corr = (float)(sum_a(w->cs, ncs) / (afd_acc)nc);     /* 0 / 0 = NaN when every entry was NaN */
}

/* ------------------------------------------------------------------------------------- one window */
int afdet_window_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats,
                          const uint8_t *types, int32_t n_beats, float fs_f, float out[AFDET_N_BASE]) {
    const double fs = (double)fs_f;
    int32_t i, k;
    if (n_beats < 0 || n_beats > AFDET_MAX_BEATS) return -1;
    if (!(fs_f > 0.0f) || fs_f > (float)AFDET_MAX_FS) return -2;
    for (k = 0; k < AFDET_N_BASE; k++) out[k] = NAN;
    out[AFDET_N_BEATS] = (float)n_beats;

    if (n_beats >= 4) {
        const int32_t n = n_beats - 1, nd = n_beats - 2;
        afd_acc *rr = w->rr, *drr = w->drr, *t = w->tmp;
        afd_acc m, var_rr, var_drr, sd, rmssd, sd1, sd2, mx = 0, se;
        int32_t c20 = 0, c50 = 0, cbig = 0, tp = 0;
        for (i = 0; i < n; i++) rr[i] = (afd_acc)(beats[i + 1] - beats[i]) / (afd_acc)fs;
        for (i = 0; i < nd; i++) drr[i] = rr[i + 1] - rr[i];
        m = sum_a(rr, n) / (afd_acc)n;
        out[AFDET_MEAN_RR] = (float)m;
        memcpy(t, rr, (size_t)n * sizeof(afd_acc)); sort_a(t, n);
        out[AFDET_MEDIAN_RR] = (float)median_sorted(t, n);
        out[AFDET_HR] = (float)((afd_acc)60 / m);
        var_rr = var_a(rr, n, t);
        sd = (afd_acc)sqrt((double)var_rr);
        out[AFDET_SDNN] = (float)sd;
        for (i = 0; i < nd; i++) t[i] = drr[i] * drr[i];
        rmssd = (afd_acc)sqrt((double)(sum_a(t, nd) / (afd_acc)nd));
        out[AFDET_RMSSD] = (float)rmssd;
        out[AFDET_RMSSD_NORM] = (float)(rmssd / m);
        for (i = 0; i < nd; i++) {
            afd_acc ad = (afd_acc)fabs((double)drr[i]);
            c20 += ad > (afd_acc)0.02; c50 += ad > (afd_acc)0.05; cbig += ad / m > (afd_acc)0.15;
            if (ad > mx) mx = ad;
            t[i] = ad;
        }
        out[AFDET_PNN20] = (float)((afd_acc)c20 / (afd_acc)nd);
        out[AFDET_PNN50] = (float)((afd_acc)c50 / (afd_acc)nd);
        out[AFDET_COV] = (float)(sd / m);
        sort_a(t, nd);
        out[AFDET_MAD_DRR_NORM] = (float)(median_sorted(t, nd) / m);
        memcpy(t, drr, (size_t)nd * sizeof(afd_acc)); sort_a(t, nd);
        out[AFDET_IQR_DRR_NORM] = (float)((percentile_sorted(t, nd, (afd_acc)0.75) -
                                           percentile_sorted(t, nd, (afd_acc)0.25)) / m);
        /* sample entropy, m = 1, r = 0.03 s (features.sample_entropy): templates i = 0 .. n-2 */
        if (n < 4) {
            se = NAN;
        } else {
            const afd_acc r = (afd_acc)0.03;
            int32_t j, B = 0, A = 0;
            for (i = 0; i < n - 1; i++)
                for (j = i + 1; j < n - 1; j++) {
                    afd_acc d0 = (afd_acc)fabs((double)(rr[i] - rr[j]));
                    if (d0 <= r) {
                        B++;
                        if ((afd_acc)fabs((double)(rr[i + 1] - rr[j + 1])) <= r) A++;
                    }
                }
            if (A == 0 || B == 0) se = (afd_acc)log((double)((afd_acc)((n - 1) * (n - 2)) / (afd_acc)2));
            else se = -(afd_acc)log((double)((afd_acc)A / (afd_acc)B));
        }
        out[AFDET_SAMPEN] = (float)se;
        if (se == se)
            out[AFDET_COSEN] = (float)(se - (afd_acc)log((double)((afd_acc)2 * (afd_acc)0.03)) -
                                       (afd_acc)log((double)m));
        for (i = 1; i < n - 1; i++)
            tp += (rr[i] > rr[i - 1] && rr[i] > rr[i + 1]) || (rr[i] < rr[i - 1] && rr[i] < rr[i + 1]);
        out[AFDET_TPR] = (float)((afd_acc)tp / ((afd_acc)(2 * n - 4) / (afd_acc)3));
        var_drr = var_a(drr, nd, t);
        sd1 = (afd_acc)sqrt((double)var_drr) / (afd_acc)sqrt(2.0);
        {
            afd_acc v = (afd_acc)2 * var_rr - sd1 * sd1;
            sd2 = (afd_acc)sqrt((double)(v > (afd_acc)0 ? v : (afd_acc)0));
        }
        out[AFDET_SD1] = (float)sd1; out[AFDET_SD2] = (float)sd2;
        if (sd2 > (afd_acc)0) out[AFDET_SD1_SD2] = (float)(sd1 / sd2);
        {   /* np.histogram(rr / m, bins=16, range=(0.5, 1.5)); edges 0.5 + k/16 are exact binary fractions */
            int32_t h[16], tot = 0, nz = 0;
            memset(h, 0, sizeof h);
            for (i = 0; i < n; i++) {
                afd_acc x = rr[i] / m;
                if (x >= (afd_acc)0.5 && x <= (afd_acc)1.5) {
                    int32_t bi = (int32_t)((x - (afd_acc)0.5) / (afd_acc)1.0 * (afd_acc)16);
                    if (bi >= 16) bi = 15;
                    if (bi > 0 && x < (afd_acc)0.5 + (afd_acc)bi / (afd_acc)16) bi--;
                    if (bi < 15 && x >= (afd_acc)0.5 + (afd_acc)(bi + 1) / (afd_acc)16) bi++;
                    h[bi]++; tot++;
                }
            }
            for (k = 0; k < 16; k++)
                if (h[k] > 0) {
                    afd_acc p = (afd_acc)h[k] / (afd_acc)tot;
                    t[nz++] = p * (afd_acc)log2((double)p);
                }
            out[AFDET_SHANNON_ENT] = (float)(-sum_a(t, nz));
        }
        out[AFDET_FRAC_BIG_DRR] = (float)((afd_acc)cbig / (afd_acc)nd);
        out[AFDET_MAX_DRR_NORM] = (float)(mx / m);
    }
    if (n_beats >= 3) {
        region_features(w, sig, sig_len, beats, n_beats, fs, 0.25, -0.08, 1, &out[AFDET_P_COHERENCE],
                        &out[AFDET_P_CORR]);
        region_features(w, sig, sig_len, beats, n_beats, fs, 0.06, 0.06, 0, NULL, &out[AFDET_QRS_CORR]);
    }
    if (types && n_beats > 0) {
        int32_t npvc = 0, nunk = 0;
        for (i = 0; i < n_beats; i++) { npvc += types[i] == 5; nunk += types[i] == 13; }
        out[AFDET_FRAC_PVC] = (float)((afd_acc)npvc / (afd_acc)n_beats);
        out[AFDET_FRAC_UNKNOWN] = (float)((afd_acc)nunk / (afd_acc)n_beats);
    }
    return 0;
}

/* ------------------------------------------------------------------------------------- recording */
int32_t afdet_n_windows(int32_t n, int32_t win_len) {
    if (win_len <= 0 || n < win_len) return 0;
    return (n - win_len) / win_len + 1;
}

int32_t afdet_record_features(afdet_work *w, const float *sig, int32_t sig_len, const int32_t *beats,
                              const uint8_t *types, int32_t n_beats, float fs, int32_t win_len, float *out) {
    const int32_t nw = afdet_n_windows(sig_len, win_len);
    int32_t i, lo = 0, hi;
    for (i = 0; i < nw; i++) {
        const int32_t s = i * win_len;
        int rc;
        while (lo < n_beats && beats[lo] < s) lo++;                 /* np.searchsorted(beats, [s, s + w]) */
        hi = lo;
        while (hi < n_beats && beats[hi] < s + win_len) hi++;
        rc = afdet_window_features(w, sig, sig_len, beats + lo, types ? types + lo : NULL, hi - lo, fs,
                                   out + (size_t)i * AFDET_N_BASE);
        if (rc) return rc;
        lo = hi;
    }
    return nw;
}

/* ------------------------------------------------------------------------------------- context */
/* np.nanmedian along axis 0 (numpy's masked-array path): (low + high) / 2 in float32, NaN if all NaN. */
static float nanmedian_col(const float *base, int32_t a, int32_t b, int32_t col) {
    float v[2 * AFDET_CTX_MAX + 1];
    int32_t i, j, n = 0;
    for (i = a; i < b; i++) {
        float x = base[(size_t)i * AFDET_N_BASE + col];
        if (x != x) continue;
        for (j = n; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
        v[j] = x; n++;
    }
    if (n == 0) return NAN;
    return (v[(n - 1) / 2] + v[n / 2]) / 2.0f;
}

void afdet_context_row(const float *base, int32_t n_rows, int32_t i, float out[AFDET_N_FEATURES]) {
    int32_t s, c;
    memcpy(out, base + (size_t)i * AFDET_N_BASE, AFDET_N_BASE * sizeof(float));
    for (s = 0; s < AFDET_N_SCALES; s++) {
        const int32_t k = afdet_ctx_scales[s];
        const int32_t a = i - k < 0 ? 0 : i - k, b = i + k + 1 > n_rows ? n_rows : i + k + 1;
        for (c = 0; c < AFDET_N_BASE; c++) out[AFDET_N_BASE * (1 + s) + c] = nanmedian_col(base, a, b, c);
    }
}

void afdet_context_matrix(const float *base, int32_t n_rows, float *out) {
    int32_t i;
    for (i = 0; i < n_rows; i++) afdet_context_row(base, n_rows, i, out + (size_t)i * AFDET_N_FEATURES);
}
