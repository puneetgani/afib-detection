/*
 * afm_model.h - LightGBM binary classifier exported to C99 by scripts/export_lgbm_c.py (do not edit).
 *
 * Source model : E57_ptd_aug_w30_ctx1-3-10.txt
 * SHA-256      : 9a04cdeff1704a6000de6bd76a5f62508de6c8e1e78d5d8671c6350f5694091e
 * Trees 400, internal nodes 12000, leaves 12400, input features 104.
 * ROM (const tables) 148804 bytes; RAM: no static state, a few words of stack.
 *
 * Inputs are float32; NaN means "missing" (as in training). Do not compile with -ffast-math (it breaks NaN).
 * See firmware/afdet_model/README.md for the exact numeric semantics.
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 */
#ifndef AFM_MODEL_H
#define AFM_MODEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_N_FEATURES 104
#define AFM_N_TREES 400
#define AFM_SIGMOID 1.0
#define AFM_MODEL_SHA256 "9a04cdeff1704a6000de6bd76a5f62508de6c8e1e78d5d8671c6350f5694091e"

/* Raw score (sum of the leaf values of all trees), accumulated in double. x has AFM_N_FEATURES entries. */
float afm_predict_raw(const float *x);
/* P(AF) = 1 / (1 + exp(-sigmoid * raw)); matches lightgbm.Booster.predict(). Double accumulation. */
float afm_predict_proba(const float *x);
/* Same with float-only arithmetic (no software double on FPU-only MCUs such as the ESP32). */
float afm_predict_proba_f32(const float *x);
/* Validation hook: leaf index reached in every tree (= lightgbm predict(pred_leaf=True)); leaf[AFM_N_TREES]. */
void afm_predict_leaf_index(const float *x, int16_t *leaf);

#ifdef __cplusplus
}
#endif
#endif /* AFM_MODEL_H */
