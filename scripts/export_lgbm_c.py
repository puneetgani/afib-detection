#!/usr/bin/env python
"""Export a LightGBM binary classifier to dependency-free C99 for the MCU firmware.

    PYTHONPATH=src .venv/bin/python scripts/export_lgbm_c.py models/A_ptd_w30_ctx1-3-10.txt \
        [--name afm] [--out firmware/afdet_model]

writes <out>/<name>_model.h and <out>/<name>_model.c: static const tables (ROM, no malloc, no RAM state) plus

    float  <name>_predict_raw(const float *x);        raw score (sum of leaves), double accumulation
    float  <name>_predict_proba(const float *x);      sigmoid(raw), what LightGBM's Booster.predict returns
    float  <name>_predict_proba_f32(const float *x);  float-only accumulation (no soft-double; FPU-only path)
    void   <name>_predict_leaf_index(const float *x, int16_t *leaf)   validation hook (= pred_leaf=True)

Numeric semantics reproduced from LightGBM 4.x (src/io/tree.h NumericalDecision, src/c_api.cpp row parsing):

* Input zero-snap: a dense row value v with !(|v| > 1e-35f) and not NaN is replaced by exactly 0.0 (LightGBM
  drops such entries from the sparse row it builds, and missing entries read as 0.0).
* Per split: missing_type None -> NaN is replaced by 0.0; missing_type Zero -> NaN becomes 0.0 and a value
  with |v| <= 1e-35 goes to the default child; missing_type NaN -> NaN goes to the default child.
  The default child is left if default_left else right. Otherwise: go left iff v <= threshold.
* Thresholds: LightGBM compares (double)v <= threshold_double. For a float32 v this is exactly equivalent
  to v <= T, where T is the largest float32 <= threshold_double (threshold rounded toward -inf). The
  exporter emits T as a float literal with 9 significant digits (round-trips exactly) and asserts the
  equivalence for every threshold, so float32 inputs take bit-for-bit the same path as in LightGBM.
* Output: sum of all leaf values (leaf values already include shrinkage), probability = 1/(1+exp(-s*raw))
  with s the objective's sigmoid parameter. Leaf values are stored as float32 (the only approximation:
  relative error <= 2^-24 per leaf; measured effect in firmware/afdet_model/VALIDATION.md).

Unsupported model features raise ExportError: categorical splits, linear trees, multiclass, objectives other
than binary, random-forest averaging.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# flag bits stored per node (packed in one byte)
F_DEFAULT_LEFT = 0x01
MISSING = {"None": 0, "Zero": 1, "NaN": 2}          # bits 1..2


class ExportError(ValueError):
    pass


def float_floor(t: float) -> np.float32:
    """Largest float32 <= t (t a double). Guarantees: for any float32 x, x <= result  <=>  double(x) <= t."""
    with np.errstate(over="ignore"):
        f = np.float32(t)                          # round to nearest (may overflow to +-inf)
    if np.isnan(t):
        raise ExportError("NaN threshold")
    if float(f) > t:
        f = np.nextafter(f, np.float32(-np.inf))
    return f


def c_float(v: np.float32) -> str:
    v = np.float32(v)
    if np.isinf(v):
        return "-INFINITY" if v < 0 else "INFINITY"
    s = f"{float(v):.9g}"
    assert np.float32(float(s)) == v
    if "e" not in s and "." not in s:
        s += ".0"
    return s + "f"


def flatten(model: dict):
    """Model dict (Booster.dump_model()) -> flat tables. Child code: >=0 node index, <0 ~leaf index (per tree)."""
    if model.get("num_class", 1) != 1 or model.get("num_tree_per_iteration", 1) != 1:
        raise ExportError(f"only binary models (num_class 1) are supported, got num_class={model.get('num_class')}")
    obj = str(model.get("objective", ""))
    m = re.fullmatch(r"binary(?:\s+sigmoid:([0-9eE.+-]+))?", obj.strip())
    if not m:
        raise ExportError(f"unsupported objective {obj!r}: only 'binary' (sigmoid output) is supported")
    sigmoid = float(m.group(1)) if m.group(1) else 1.0
    if model.get("average_output"):
        raise ExportError("average_output (random forest mode) is not supported")
    n_feat = int(model["max_feature_idx"]) + 1

    feat, thr, flags, left, right, leaf, node_off, leaf_off = [], [], [], [], [], [], [0], []
    for t in model["tree_info"]:
        if t.get("num_cat", 0):
            raise ExportError(f"tree {t['tree_index']}: categorical splits are not supported")
        root, nl = t["tree_structure"], int(t["num_leaves"])
        n0, l0 = len(feat), len(leaf)
        leaf_off.append(l0)
        nn = nl - 1
        feat += [0] * nn; thr += [np.float32(0)] * nn; flags += [0] * nn; left += [0] * nn; right += [0] * nn
        leaf += [np.float32(0)] * nl
        seen_n, seen_l = set(), set()

        def code(n):
            return n["split_index"] if "split_index" in n else ~n["leaf_index"]

        stack = [root]
        while stack:
            n = stack.pop()
            if "leaf_value" in n:
                if "leaf_coeff" in n or "leaf_features" in n:
                    raise ExportError(f"tree {t['tree_index']}: linear trees are not supported")
                li = int(n.get("leaf_index", 0))
                seen_l.add(li)
                leaf[l0 + li] = np.float32(n["leaf_value"])
                continue
            if n["decision_type"] != "<=":
                raise ExportError(f"tree {t['tree_index']}: decision_type {n['decision_type']!r} (categorical) "
                                  "is not supported")
            if n["missing_type"] not in MISSING:
                raise ExportError(f"unknown missing_type {n['missing_type']!r}")
            i = int(n["split_index"])
            seen_n.add(i)
            f = int(n["split_feature"])
            if not 0 <= f < n_feat:
                raise ExportError(f"split feature {f} out of range")
            feat[n0 + i] = f
            thr[n0 + i] = float_floor(float(n["threshold"]))
            flags[n0 + i] = (F_DEFAULT_LEFT if n["default_left"] else 0) | (MISSING[n["missing_type"]] << 1)
            left[n0 + i], right[n0 + i] = code(n["left_child"]), code(n["right_child"])
            stack += [n["left_child"], n["right_child"]]
        if seen_n != set(range(nn)) or seen_l != set(range(nl)):
            raise ExportError(f"tree {t['tree_index']}: node/leaf indices are not contiguous")
        node_off.append(len(feat))

    lim = max([int(nl) for nl in np.diff(node_off)] + [1]) + 1
    if lim > 32767:
        raise ExportError("tree too large for int16 child indices")
    ctype = "int8_t" if lim <= 127 else "int16_t"           # child codes range over [-(nodes+1), nodes-1]
    return dict(child_type=ctype, n_feat=n_feat, sigmoid=sigmoid, feat=feat, thr=thr, flags=flags, left=left,
                right=right, leaf=leaf, node_off=node_off, leaf_off=leaf_off, n_trees=len(leaf_off))


def check_thresholds(model: dict) -> int:
    """Brute-force evidence for the rounding rule: for each threshold, float32 neighbours of T agree."""
    n = 0

    def walk(nd):
        nonlocal n
        if "leaf_value" in nd:
            return
        t = float(nd["threshold"])
        T = float_floor(t)
        for x in (np.nextafter(T, np.float32(-np.inf)), T, np.nextafter(T, np.float32(np.inf))):
            if (x <= T) != (float(x) <= t):
                raise ExportError(f"threshold rounding mismatch at {t!r}")
        n += 1
        walk(nd["left_child"]); walk(nd["right_child"])

    for tr in model["tree_info"]:
        walk(tr["tree_structure"])
    return n


def sizes(tb: dict) -> dict:
    nn, nl, nt = len(tb["feat"]), len(tb["leaf"]), tb["n_trees"]
    fbytes = 1 if tb["n_feat"] <= 256 else 2
    cbytes = 1 if tb["child_type"] == "int8_t" else 2
    rom = dict(split_feature=nn * fbytes, threshold=nn * 4, flags=nn, children=nn * 2 * cbytes, leaf_value=nl * 4,
               tree_node_offset=(nt + 1) * 4, tree_leaf_offset=nt * 4)
    rom["total"] = sum(rom.values())
    return dict(nodes=nn, leaves=nl, trees=nt, rom_bytes=rom)


def _arr(ctype, name, vals, fmt=str, per_line=12):
    lines = [", ".join(fmt(v) for v in vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    return f"static const {ctype} {name}[{len(vals)}] = {{\n    " + ",\n    ".join(lines) + "\n};\n"


def generate(model_file: str | Path, out_dir: str | Path, name: str = "afm") -> dict:
    import lightgbm as lgb

    model_file = Path(model_file)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ExportError(f"bad C identifier prefix {name!r}")
    model = lgb.Booster(model_file=str(model_file)).dump_model()
    tb = flatten(model)
    n_thr = check_thresholds(model)
    sz = sizes(tb)
    sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    P, U = name, name.upper()
    ftype = "uint8_t" if tb["n_feat"] <= 256 else "uint16_t"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = f"""/*
 * {P}_model.h - LightGBM binary classifier exported to C99 by scripts/export_lgbm_c.py (do not edit).
 *
 * Source model : {model_file.name}
 * SHA-256      : {sha}
 * Trees {tb['n_trees']}, internal nodes {sz['nodes']}, leaves {sz['leaves']}, input features {tb['n_feat']}.
 * ROM (const tables) {sz['rom_bytes']['total']} bytes; RAM: no static state, a few words of stack.
 *
 * Inputs are float32; NaN means "missing" (as in training). Do not compile with -ffast-math (it breaks NaN).
 * See firmware/afdet_model/README.md for the exact numeric semantics.
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 */
#ifndef {U}_MODEL_H
#define {U}_MODEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {U}_N_FEATURES {tb['n_feat']}
#define {U}_N_TREES {tb['n_trees']}
#define {U}_SIGMOID {tb['sigmoid']!r}
#define {U}_MODEL_SHA256 "{sha}"

/* Raw score (sum of the leaf values of all trees), accumulated in double. x has {U}_N_FEATURES entries. */
float {P}_predict_raw(const float *x);
/* P(AF) = 1 / (1 + exp(-sigmoid * raw)); matches lightgbm.Booster.predict(). Double accumulation. */
float {P}_predict_proba(const float *x);
/* Same with float-only arithmetic (no software double on FPU-only MCUs such as the ESP32). */
float {P}_predict_proba_f32(const float *x);
/* Validation hook: leaf index reached in every tree (= lightgbm predict(pred_leaf=True)); leaf[{U}_N_TREES]. */
void {P}_predict_leaf_index(const float *x, int16_t *leaf);

#ifdef __cplusplus
}}
#endif
#endif /* {U}_MODEL_H */
"""
    nt = tb["n_trees"]
    src = [f"""/*
 * {P}_model.c - LightGBM binary classifier exported to C99 by scripts/export_lgbm_c.py (do not edit).
 *
 * Source model : {model_file.name}
 * SHA-256      : {sha}
 * Thresholds are float32 rounded toward -inf from LightGBM's double thresholds, so that for any float32
 * input v:  v <= thr_f32  <=>  (double)v <= thr_f64  (exact; checked for all {n_thr} splits at export time).
 *
 * Copyright (c) 2026 Puneet Gani. MIT License.
 */
#include "{P}_model.h"

#include <math.h>
#include <stdint.h>

#if defined(__FAST_MATH__)
#error "{P}_model.c needs IEEE NaN semantics: do not build with -ffast-math"
#endif

#define K_ZERO 1e-35f            /* LightGBM kZeroThreshold */
#define FL_DEFAULT_LEFT 0x01u
#define FL_MISSING(f) (((f) >> 1) & 3u)   /* 0 None, 1 Zero, 2 NaN */

""",
           _arr(ftype, "split_feature", tb["feat"], per_line=20),
           _arr("float", "threshold", tb["thr"], c_float, per_line=6),
           _arr("uint8_t", "flags", tb["flags"], per_line=24),
           _arr(tb["child_type"], "left_child", tb["left"], per_line=16),
           _arr(tb["child_type"], "right_child", tb["right"], per_line=16),
           _arr("float", "leaf_value", tb["leaf"], c_float, per_line=6),
           _arr("int32_t", "tree_node_offset", tb["node_off"], per_line=12),
           _arr("int32_t", "tree_leaf_offset", tb["leaf_off"], per_line=12),
           f"""
/* Index of the leaf reached in tree t (LightGBM Tree::GetLeaf / NumericalDecision). */
static int32_t tree_leaf_index(int32_t t, const float *x) {{
    const int32_t n0 = tree_node_offset[t];
    int32_t node = 0;
    if (tree_node_offset[t + 1] == n0) return 0;                                  /* single-leaf tree */
    while (node >= 0) {{
        const int32_t k = n0 + node;
        const unsigned fl = flags[k];
        const unsigned mt = FL_MISSING(fl);
        float v = x[split_feature[k]];
        if (isnan(v)) {{
            if (mt == 2u) {{ node = (fl & FL_DEFAULT_LEFT) ? left_child[k] : right_child[k]; continue; }}
            v = 0.0f;
        }} else if (!(fabsf(v) > K_ZERO)) {{
            v = 0.0f;                                   /* LightGBM's dense-row parser drops |v| <= 1e-35 */
        }}
        if (mt == 1u && v == 0.0f) {{ node = (fl & FL_DEFAULT_LEFT) ? left_child[k] : right_child[k]; continue; }}
        node = (v <= threshold[k]) ? left_child[k] : right_child[k];
    }}
    return ~node;
}}

static float tree_leaf(int32_t t, const float *x) {{
    return leaf_value[tree_leaf_offset[t] + tree_leaf_index(t, x)];
}}

void {P}_predict_leaf_index(const float *x, int16_t *leaf) {{
    int32_t t;
    for (t = 0; t < {nt}; t++) leaf[t] = (int16_t)tree_leaf_index(t, x);
}}

float {P}_predict_raw(const float *x) {{
    double s = 0.0;
    int32_t t;
    for (t = 0; t < {nt}; t++) s += (double)tree_leaf(t, x);
    return (float)s;
}}

float {P}_predict_proba(const float *x) {{
    double s = 0.0;
    int32_t t;
    for (t = 0; t < {nt}; t++) s += (double)tree_leaf(t, x);
    return (float)(1.0 / (1.0 + exp(-({tb['sigmoid']!r}) * s)));
}}

float {P}_predict_proba_f32(const float *x) {{
    float s = 0.0f;
    int32_t t;
    for (t = 0; t < {nt}; t++) s += tree_leaf(t, x);
    return 1.0f / (1.0f + expf(-({tb['sigmoid']!r}f) * s));
}}
"""]
    (out_dir / f"{P}_model.h").write_text(hdr)
    (out_dir / f"{P}_model.c").write_text("".join(src))
    return dict(header=out_dir / f"{P}_model.h", source=out_dir / f"{P}_model.c", sha256=sha,
                n_features=tb["n_feat"], sigmoid=tb["sigmoid"], thresholds_checked=n_thr, **sz)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="LightGBM model text file")
    ap.add_argument("--name", default="afm", help="C prefix and file stem (default afm)")
    ap.add_argument("--out", default=str(ROOT / "firmware" / "afdet_model"))
    a = ap.parse_args(argv)
    try:
        r = generate(a.model, a.out, a.name)
    except ExportError as e:
        sys.exit(f"export_lgbm_c: {e}")
    print(f"wrote {r['header']} and {r['source']}")
    print(f"trees {r['trees']} nodes {r['nodes']} leaves {r['leaves']} features {r['n_features']} "
          f"sigmoid {r['sigmoid']}; ROM {r['rom_bytes']['total']} bytes {r['rom_bytes']}")


if __name__ == "__main__":
    main()
