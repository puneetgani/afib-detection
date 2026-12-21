/*
 * beatdet.c - streaming QRS detector + beat classifier. See beatdet.h for the design notes.
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 */
#include "beatdet.h"

#include <math.h>
#include <string.h>

#define RING(i) ((int32_t)(((i) % BD_RING + BD_RING) % BD_RING))

/* ------------------------------------------------------------------------------------------- filters */
static void biquad_design(bd_biquad *q, float fs, float f0, int highpass) {
    const float Q = 0.70710678f;
    float w0 = 2.0f * 3.14159265f * f0 / fs, cw = cosf(w0), al = sinf(w0) / (2.0f * Q), a0 = 1.0f + al;
    if (highpass) {
        q->b0 = (1.0f + cw) / 2.0f / a0; q->b1 = -(1.0f + cw) / a0; q->b2 = q->b0;
    } else {
        q->b0 = (1.0f - cw) / 2.0f / a0; q->b1 = (1.0f - cw) / a0; q->b2 = q->b0;
    }
    q->a1 = -2.0f * cw / a0; q->a2 = (1.0f - al) / a0; q->z1 = q->z2 = 0.0f;
}

static float biquad(bd_biquad *q, float x) {
    float y = q->b0 * x + q->z1;
    q->z1 = q->b1 * x - q->a1 * y + q->z2;
    q->z2 = q->b2 * x - q->a2 * y;
    return y;
}

/* ------------------------------------------------------------------------------------------- small helpers */
static float medianf(const float *v, int n) {
    float t[16]; int i, j;
    for (i = 0; i < n; i++) {                     /* insertion sort of a copy (n <= 16) */
        float x = v[i];
        for (j = i; j > 0 && t[j - 1] > x; j--) t[j] = t[j - 1];
        t[j] = x;
    }
    return (n & 1) ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]);
}

static int32_t mediani(const int32_t *v, int n) {
    float t[16]; int i;
    for (i = 0; i < n; i++) t[i] = (float)v[i];
    return (int32_t)(medianf(t, n) + 0.5f);
}

static void push_f(float *b, int n, float v) { memmove(b + 1, b, (size_t)(n - 1) * sizeof(float)); b[0] = v; }
static void push_i(int32_t *b, int n, int32_t v) { memmove(b + 1, b, (size_t)(n - 1) * sizeof(int32_t)); b[0] = v; }

static int ms(float fs, float m) { return (int)(m * fs / 1000.0f + 0.5f); }

/* Pearson correlation of a and b (length len) with the best shift in [-2, 2]. */
static float corr_shift(const float *a, const float *b, int len) {
    float best = -1.0f; int sh;
    for (sh = -2; sh <= 2; sh++) {
        float sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0; int i, m = 0;
        for (i = 0; i < len; i++) {
            int k = i + sh;
            if (k < 0 || k >= len) continue;
            sa += a[i]; sb += b[k]; saa += a[i] * a[i]; sbb += b[k] * b[k]; sab += a[i] * b[k]; m++;
        }
        if (m < 4) continue;
        {
            float cov = sab - sa * sb / m, va = saa - sa * sa / m, vb = sbb - sb * sb / m;
            float c = (va > 1e-12f && vb > 1e-12f) ? cov / sqrtf(va * vb) : 0.0f;
            if (c > best) best = c;
        }
    }
    return best;
}

/* ------------------------------------------------------------------------------------------- init */
int32_t bd_state_size(void) { return (int32_t)sizeof(bd_state); }

static float g_par[BD_N_PARAMS] = {0.55f, 1.8f, 0.8f, 0.86f, 110.0f, 0.88f, 0.35f, 0.6f, 0.0f};

void bd_set_params(const float *p, int n) { int i; for (i = 0; i < n && i < BD_N_PARAMS; i++) g_par[i] = p[i]; }
/* diagnostic counters: which classifier rule decided each beat */
static int32_t g_reason[10];
static int g_last_reason;
void bd_get_reasons(int32_t *r) { int i; for (i = 0; i < 10; i++) { r[i] = g_reason[i]; g_reason[i] = 0; } }

void bd_get_params(float *p) { int i; for (i = 0; i < BD_N_PARAMS; i++) p[i] = g_par[i]; }

int bd_init(bd_state *s, float fs) {
    if (fs < 50.0f || fs > (float)BD_MAX_FS) return -1;
    memset(s, 0, sizeof(*s));
    s->fs = fs;
    s->ms95 = ms(fs, 95); s->ms100 = ms(fs, 100); s->ms120 = ms(fs, 120); s->ms200 = ms(fs, 200);
    s->ms360 = ms(fs, 360);
    s->mwi_len = ms(fs, 100); if (s->mwi_len < 2) s->mwi_len = 2;
    s->seg_half = ms(fs, 120);
    s->learn_len = (int)(2.0f * fs);
    s->th_frac = g_par[0]; s->sb_factor = g_par[1]; s->twave_ratio = g_par[2];
    s->match_corr = g_par[3]; s->wide_ms = g_par[4]; s->premature = g_par[5];
    s->noise_lim = g_par[6]; s->loose_corr = g_par[7];
    biquad_design(&s->hp5, fs, 5.0f, 1);  biquad_design(&s->lp15, fs, 15.0f, 0);
    biquad_design(&s->hp05, fs, 0.5f, 1); biquad_design(&s->lp40, fs, fs * 0.45f < 40.0f ? fs * 0.45f : 40.0f, 0);
    {   /* low-frequency group delay of the 2nd-order Butterworth low-pass: sqrt(2) / (2 pi fc) */
        float fc = fs * 0.45f < 40.0f ? fs * 0.45f : 40.0f;
        s->fid_delay = (int)(1.41421356f / (2.0f * 3.14159265f * fc) * fs + 0.5f);
    }
    s->learning = 1;
    s->rrmed = (int32_t)fs;
    s->last_qrs = s->last_fid = -1000000;
    s->last_type = -1;
    return 0;
}

/* ------------------------------------------------------------------------------------------- beat analysis */
/* QRS fiducial + slopes around an MWI peak. Returns 0 if the window is not available. */
static int analyse_peak(bd_state *s, int32_t idx, int32_t *fid, float *slope, int *bls) {
    int32_t lo = idx - s->mwi_len - s->ms120, hi = idx, k;
    float mean = 0, best = -1, spos = 0, sneg = 0;
    if (lo < 1 || s->n - lo >= BD_RING - s->seg_half) return 0;
    for (k = lo; k <= hi; k++) mean += s->ecg[RING(k)];
    mean /= (float)(hi - lo + 1);
    for (k = lo; k <= hi; k++) {
        float v = fabsf(s->ecg[RING(k)] - mean), d = s->qrsf[RING(k)] - s->qrsf[RING(k - 1)];
        if (v > best) { best = v; *fid = k - s->fid_delay; }
        if (d > spos) spos = d;
        if (-d > sneg) sneg = -d;
    }
    *slope = spos > sneg ? spos : sneg;
    /* a QRS has steep up- and down-strokes; a baseline shift is (nearly) monophasic */
    *bls = (spos < sneg ? spos : sneg) < 0.15f * (*slope);
    return 1;
}

static void extract_seg(bd_state *s, int32_t fid, bd_seg *g, float *noise) {
    int L = 2 * s->seg_half + 1, i, first = -1, last = -1;
    float mean = 0, mx = 0, lo = 1e9f, hi = -1e9f, hf = 0;
    for (i = 0; i < L; i++) { g->b[i] = s->ecg[RING(fid + s->fid_delay - s->seg_half + i)]; mean += g->b[i]; }
    mean /= (float)L;
    for (i = 0; i < L; i++) {
        g->b[i] -= mean;
        if (fabsf(g->b[i]) > mx) mx = fabsf(g->b[i]);
        if (g->b[i] < lo) lo = g->b[i];
        if (g->b[i] > hi) hi = g->b[i];
        if (i >= 2) hf += fabsf(g->b[i] - 2.0f * g->b[i - 1] + g->b[i - 2]);
    }
    /* QRS width: contiguous high-slope region around the fiducial (gaps of <= 2 samples bridged, so the
       zero crossing between R and S does not split it); slope threshold 20 % of the central maximum */
    {
        float e[BD_SEG_MAX], emax = 0; int h = s->seg_half, c60 = s->ms120 / 2, gap;
        for (i = 1; i < L - 1; i++) e[i] = fabsf(g->b[i + 1] - g->b[i - 1]);
        e[0] = e[1]; e[L - 1] = e[L - 2];
        for (i = h - c60; i <= h + c60; i++) if (i >= 0 && i < L && e[i] > emax) emax = e[i];
        first = last = h;
        for (i = h, gap = 0; i >= 0 && gap <= 2; i--) { if (e[i] > 0.2f * emax) { first = i; gap = 0; } else gap++; }
        for (i = h, gap = 0; i < L && gap <= 2; i++) { if (e[i] > 0.2f * emax) { last = i; gap = 0; } else gap++; }
        (void)mx;
    }
    g->width = last - first + 1;
    g->p2p = hi - lo;
    *noise = g->p2p > 1e-6f ? hf / (float)(L - 2) / g->p2p : 1.0f;
}

/* ------------------------------------------------------------------------------------------- classifier */
static int classify(bd_state *s, const bd_seg *g, float noise, int32_t rr_pre, int32_t rr_post) {
    int L = 2 * s->seg_half + 1, i, j, type;
    float c, amp, wms, dwms;
    int32_t rr_ref;
    s->n_beats++;
    if (!s->have_dom) {                                  /* learn the dominant morphology */
        if (s->n_learn_seg < 8) s->learn_seg[s->n_learn_seg++] = *g;
        if (s->n_learn_seg >= 6) {
            int best = 0, cnt = 0, widths[8]; float bs = -1e9f;
            for (i = 0; i < s->n_learn_seg; i++) {
                float sum = 0;
                for (j = 0; j < s->n_learn_seg; j++) if (j != i) sum += corr_shift(s->learn_seg[i].b, s->learn_seg[j].b, L);
                if (sum > bs) { bs = sum; best = i; }
            }
            memset(s->dom, 0, sizeof(s->dom)); s->dom_p2p = 0;
            for (i = 0; i < s->n_learn_seg; i++) {
                if (i == best || corr_shift(s->learn_seg[best].b, s->learn_seg[i].b, L) >= 0.85f) {
                    for (j = 0; j < L; j++) s->dom[j] += s->learn_seg[i].b[j];
                    s->dom_p2p += s->learn_seg[i].p2p; widths[cnt++] = s->learn_seg[i].width;
                }
            }
            if (cnt >= 3 || s->n_learn_seg == 8) {
                float wf[8];
                for (j = 0; j < L; j++) s->dom[j] /= (float)cnt;
                s->dom_p2p /= (float)cnt;
                for (i = 0; i < cnt; i++) wf[i] = (float)widths[i];
                s->dom_width = (int)(medianf(wf, cnt) + 0.5f);
                s->have_dom = 1;
            } else if (s->n_learn_seg == 8) {
                s->n_learn_seg = 0;
            }
        }
        g_reason[0]++; g_last_reason = 0;
        return BD_UNKNOWN;
    }
    if (noise > s->noise_lim) { g_reason[1]++; g_last_reason = 1; return BD_UNKNOWN; }                /* too much high-frequency content to judge */
    c = corr_shift(g->b, s->dom, L);
    amp = s->dom_p2p > 1e-6f ? g->p2p / s->dom_p2p : 1.0f;
    wms = (float)g->width * 1000.0f / s->fs;
    dwms = (float)s->dom_width * 1000.0f / s->fs;
    rr_ref = s->n_nn >= 3 ? mediani(s->nn_rr, s->n_nn < 8 ? s->n_nn : 8) : s->rrmed;
    {
        int wide = wms >= dwms + 30.0f && wms >= s->wide_ms;
        int premature = rr_pre > 0 && (float)rr_pre < s->premature * (float)rr_ref;
        int comp = rr_post > 0 && (float)(rr_pre + rr_post) >= 1.8f * (float)rr_ref;
        int vmatch = 0;
        for (i = 0; i < s->n_vt; i++) if (corr_shift(g->b, s->vt[i], L) >= 0.9f) { vmatch = 1; break; }
        int wider = wms >= dwms + 15.0f;                 /* mildly wider than the dominant QRS */
        if (c >= s->match_corr && amp > 0.6f && amp < 1.6f && wms < dwms + 60.0f) {
            /* same morphology as the dominant beat: normal (width differences here are measurement noise) */
            type = BD_NORMAL; g_reason[2]++; g_last_reason = 2;
            if (!wide) {
                for (j = 0; j < L; j++) s->dom[j] += (g->b[j] - s->dom[j]) / 16.0f;
                s->dom_p2p += (g->p2p - s->dom_p2p) / 16.0f;
                s->dom_width += (g->width - s->dom_width) / 8;
            }
            s->cand_cnt = 0;
        } else if (wide && c < s->match_corr) {
            type = BD_PVC; g_reason[3]++; g_last_reason = 3;
        } else if (vmatch && c < s->match_corr && (wider || premature)) {
            type = BD_PVC; g_reason[4]++; g_last_reason = 4;            /* a ventricular morphology seen before */
        } else if (c < 0.7f && (premature || wider) && (comp || wider || rr_post == 0)) {
            type = BD_PVC; g_reason[5]++; g_last_reason = 5;            /* very different shape, early and/or wider */
        } else if (!wide && c >= s->loose_corr && amp > 0.4f && amp < 2.5f) {
            type = BD_NORMAL; g_reason[6]++; g_last_reason = 6;         /* narrow and broadly similar: supraventricular */
        } else {
            type = BD_UNKNOWN; g_last_reason = wide ? 7 : (c < s->loose_corr ? 8 : 9); g_reason[g_last_reason]++;
        }
        if (type == BD_PVC && !vmatch) {                 /* remember this ventricular morphology */
            memcpy(s->vt[s->vt_next], g->b, (size_t)L * sizeof(float));
            s->vt_next = (s->vt_next + 1) % BD_NV_TEMPL;
            if (s->n_vt < BD_NV_TEMPL) s->n_vt++;
        }
        /* dominant re-learning: a run of mutually similar, narrow, non-matching beats becomes the new dominant */
        if (type == BD_UNKNOWN && !wide) {
            if (s->cand_cnt > 0 && corr_shift(g->b, s->cand, L) >= 0.9f) {
                for (j = 0; j < L; j++) s->cand[j] += (g->b[j] - s->cand[j]) / (float)(s->cand_cnt + 1);
                s->cand_cnt++;
            } else {
                memcpy(s->cand, g->b, (size_t)L * sizeof(float)); s->cand_cnt = 1;
            }
            if (s->cand_cnt >= 8) {
                memcpy(s->dom, s->cand, (size_t)L * sizeof(float));
                s->dom_p2p = g->p2p; s->dom_width = g->width; s->cand_cnt = 0; s->n_vt = 0;
            }
        }
    }
    return type;
}

/* A QRS has been accepted: queue it; classify the previous one (now that its RR-after is known). */
static int emit_beat(bd_state *s, int32_t fid, bd_beat *out, int nout) {
    bd_seg g; float noise;
    if (fid - s->last_fid < s->ms200) return nout;     /* physiological refractory period */
    extract_seg(s, fid, &g, &noise);
    if (s->have_pending && nout < BD_MAX_EMIT) {
        int t = classify(s, &s->pend_seg, s->pend_noise, s->pend_rr_pre, fid - s->pend_fid);
        if (t == BD_NORMAL && s->last_type == BD_NORMAL && s->pend_rr_pre > 0) {
            push_i(s->nn_rr, 8, s->pend_rr_pre);
            if (s->n_nn < 8) s->n_nn++;
        }
        s->last_type = t;
        out[nout].sample = s->pend_fid; out[nout].type = (uint8_t)(g_par[8] > 0 ? 100 + g_last_reason : t); nout++;
    }
    s->pend_rr_pre = s->last_fid > 0 ? fid - s->last_fid : 0;
    s->pend_fid = fid; s->pend_seg = g; s->pend_noise = noise; s->have_pending = 1;
    s->last_fid = fid;
    return nout;
}

/* ------------------------------------------------------------------------------------------- detection */
static void update_thr(bd_state *s) {
    s->qmed = medianf(s->qbuf, 8); s->nmed = medianf(s->nbuf, 8);
    s->thr = s->nmed + s->th_frac * (s->qmed - s->nmed);
}

static int accept_qrs(bd_state *s, float v, int32_t idx, int32_t fid, float slope, bd_beat *out, int nout) {
    push_f(s->qbuf, 8, v);
    if (s->last_qrs > 0 && idx - s->last_qrs > s->ms200) {
        push_i(s->rrbuf, 8, idx - s->last_qrs);
        s->rrmed = mediani(s->rrbuf, 8);
    }
    update_thr(s);
    s->last_qrs = idx; s->last_slope = slope; s->sb_val = 0;
    return emit_beat(s, fid, out, nout);
}

static int decide(bd_state *s, float v, int32_t idx, bd_beat *out, int nout) {
    int32_t fid; float slope; int bls;
    if (!analyse_peak(s, idx, &fid, &slope, &bls) || bls) return nout;
    if (v > s->thr) {
        int twave = s->last_qrs > 0 && idx - s->last_qrs < s->ms360 && slope < s->twave_ratio * s->last_slope;
        if (!twave) return accept_qrs(s, v, idx, fid, slope, out, nout);
    }
    push_f(s->nbuf, 8, v);
    update_thr(s);
    if (idx - s->last_qrs >= s->ms360 && v > s->sb_val && slope >= 0.3f * s->last_slope) {
        s->sb_val = v; s->sb_idx = idx;
    }
    return nout;
}

int bd_process(bd_state *s, float x, bd_beat *out) {
    int nout = 0, i;
    float e, q, d, m;
    int32_t n = s->n;
    /* filters */
    e = biquad(&s->lp40, biquad(&s->hp05, x));
    q = biquad(&s->lp15, biquad(&s->hp5, x));
    s->ecg[RING(n)] = e; s->qrsf[RING(n)] = q;
    memmove(s->dbuf + 1, s->dbuf, 4 * sizeof(float)); s->dbuf[0] = q;
    d = fabsf(2.0f * s->dbuf[0] + s->dbuf[1] - s->dbuf[3] - 2.0f * s->dbuf[4]);
    s->mwi_sum += d - s->mwi_buf[s->mwi_pos];
    s->mwi_buf[s->mwi_pos] = d; s->mwi_pos = (s->mwi_pos + 1) % s->mwi_len;
    m = s->mwi_sum / (float)s->mwi_len;
    s->n = n + 1;

    /* peak finder: a peak is reported when the MWI falls to half its maximum or 95 ms have passed */
    {
        float pk = 0; int32_t pki = 0;
        if (m > s->pk_max && m >= s->last_mwi) { s->pk_max = m; s->pk_idx = n; s->pk_since = 0; }
        else if (s->pk_max > 0) {
            if (++s->pk_since > s->ms95 || m < 0.5f * s->pk_max) { pk = s->pk_max; pki = s->pk_idx; s->pk_max = 0; }
        }
        s->last_mwi = m;
        if (n < s->ms200 + s->ms120) pk = 0;              /* ignore filter start-up transient */
        /* hold each peak 200 ms in case a bigger one follows (one QRS per 200 ms) */
        if (pk > 0) {
            if (s->hold_cnt == 0 || pk > s->hold_val) { s->hold_val = pk; s->hold_idx = pki; s->hold_cnt = s->ms200; }
        }
        if (s->hold_cnt > 0 && --s->hold_cnt == 0) {
            float v = s->hold_val; int32_t idx = s->hold_idx;
            if (v > s->cur_sec_max) s->cur_sec_max = v;
            if (s->learning) {
                if (s->n_learn < BD_LEARN_PEAKS) { s->learn_val[s->n_learn] = v; s->learn_idx[s->n_learn++] = idx; }
            } else {
                nout = decide(s, v, idx, out, nout);
            }
        }
    }

    /* per-second maxima: used for the start-up threshold and for re-learning after a long silence */
    if (++s->sec_cnt >= (int32_t)s->fs) {
        push_f(s->sec_max, 5, s->cur_sec_max);
        if (s->learning && s->sec_pos < 3) s->learn_max[s->sec_pos] = s->cur_sec_max;
        s->sec_pos++; s->cur_sec_max = 0; s->sec_cnt = 0;
    }

    if (s->learning && s->n >= s->learn_len + s->ms200) {
        /* end of learning: initialise thresholds and replay the stored candidate peaks */
        float q0 = 0.5f * (s->learn_max[0] + s->learn_max[1]);
        for (i = 0; i < 8; i++) { s->qbuf[i] = q0; s->nbuf[i] = 0; s->rrbuf[i] = (int32_t)s->fs; }
        update_thr(s);
        s->learning = 0;
        for (i = 0; i < s->n_learn; i++) {
            bd_beat tmp[BD_MAX_EMIT]; int k, c = decide(s, s->learn_val[i], s->learn_idx[i], tmp, 0);
            for (k = 0; k < c && nout < BD_MAX_EMIT; k++) out[nout++] = tmp[k];
        }
    } else if (!s->learning) {
        /* search-back for a missed beat */
        if (s->last_qrs > 0 && (float)(n - s->last_qrs) > s->sb_factor * (float)s->rrmed + (float)s->mwi_len
            && s->sb_val > 0.5f * s->thr && n - s->sb_idx < BD_RING - 2 * s->seg_half - s->ms200) {
            int32_t fid; float slope; int bls;
            if (analyse_peak(s, s->sb_idx, &fid, &slope, &bls) && !bls)
                nout = accept_qrs(s, s->sb_val, s->sb_idx, fid, slope, out, nout);
            s->sb_val = 0;
        }
        /* re-learn thresholds after 5 s without a beat (lead-off, amplitude change) */
        if (n - s->last_qrs > (int32_t)(5.0f * s->fs) && s->sec_pos >= 5) {
            float q0 = medianf(s->sec_max, 5);
            for (i = 0; i < 8; i++) { s->qbuf[i] = q0; s->nbuf[i] = 0; }
            update_thr(s);
            s->rrmed = (int32_t)s->fs; s->last_qrs = n - (int32_t)s->fs; s->sb_val = 0;
        }
    }
    return nout;
}

int bd_flush(bd_state *s, bd_beat *out) {
    if (!s->have_pending) return 0;
    out[0].sample = s->pend_fid;
    out[0].type = (uint8_t)classify(s, &s->pend_seg, s->pend_noise, s->pend_rr_pre, 0);
    s->have_pending = 0;
    return 1;
}

int bd_run(const float *x, int32_t n, float fs, int32_t *samples, uint8_t *types, int32_t max_out) {
    static bd_state st;                     /* static: too large for small stacks */
    bd_beat b[BD_MAX_EMIT];
    int32_t i, cnt = 0;
    int k, c;
    if (bd_init(&st, fs) != 0) return -1;
    for (i = 0; i < n; i++) {
        c = bd_process(&st, x[i], b);
        for (k = 0; k < c && cnt < max_out; k++) { samples[cnt] = b[k].sample; types[cnt] = b[k].type; cnt++; }
    }
    c = bd_flush(&st, b);
    for (k = 0; k < c && cnt < max_out; k++) { samples[cnt] = b[k].sample; types[cnt] = b[k].type; cnt++; }
    return (int)cnt;
}
