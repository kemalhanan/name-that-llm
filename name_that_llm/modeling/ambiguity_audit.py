"""Audit of Claude-GLM and GPT-Kimi ambiguities and nested-CV test of length-damped GLM updates.

Produces two aggregate-only diagnostics against V18 (`SPECS.md` section 3 and 6.3):
1. Anatomy of `Claude <-> GLM` (including false GLM overwrites) and `GPT <-> Kimi` errors across
   V18 (plain and TF-IDF prompt-grouped experts) and V22 (adding Gemma 4 12B): length profiles,
   stylometry, PB-115 gate features, per-member recall/pairwise accuracy, and oracle coverage.
2. Strict nested 5-fold GroupKFold(5) + drifted `testlike` evaluation of length-damped, capped,
   and confidence-gated GLM LLR updates compared against both V18 fixed `(1.25, 0.35)` and a
   constant-weight NLL-fitted control.

Writes aggregate numbers only (never passage text) to `reports/ambiguity_audit_v18.json`.

    uv run python -m name_that_llm.modeling.ambiguity_audit
"""

import json

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, REPORTS_DIR
from name_that_llm.features import style_features
from name_that_llm.glm_member import GLM_LABELS, glm_mass
from name_that_llm.modeling.calibrated_blend import (
    DRIFT_CSV,
    STRESS_STRUCTURES,
    apply_drift,
    calibrate_native_rows,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nested_cv_base_calibration,
    nll_score,
    oof_glm_3way_llr_multi,
    oof_glm_18class_multi,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import V18_MEMBERS, load_run, mean_ci
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.two_stage import family_of
from name_that_llm.native_member import prompt_groups

app = typer.Typer()

GEMMA4_RUN = "lora_gemma4_12b_step4"
GEMMA4_TEMP = 1.7678
V18_GLM_W3 = 1.25
V18_GLM_W18 = 0.35
GLM_COVER = 0.30

WORD_BINS = ((0, 60), (60, 100), (100, 150), (150, 10_000))
TOK_BINS = ((0, 80), (80, 140), (140, 200), (200, 10_000))
STYLE_COLS = (
    "em_dash",
    "spaced_em_dash",
    "unspaced_em_dash",
    "curly_quote",
    "straight_quote",
    "semicolon",
    "comma",
    "words_per_sentence",
    "avg_word_len",
    "type_token",
    "log_words",
)
PB_COLS = (
    "flash:n_tok",
    "glm53:lp_mean",
    "flash:lp_mean",
    "glm53:fdg",
    "flash:fdg",
    "d:lp_mean",
    "d:fdg",
    "p:dlp_mean",
)
SPECS_METHODS = (
    "v18_fixed",
    "const_nll_control",
    "len_rational",
    "len_ramp",
    "llr_tanh_cap",
    "len_plus_cap",
    "len_plus_conf_gate",
)


def _glm_top_mask(base_lp: np.ndarray, labels: list[str], cover: float = GLM_COVER) -> np.ndarray:
    mass = glm_mass(base_lp, labels)
    n_sel = round(cover * len(base_lp))
    sel = np.argsort(-mass, kind="stable")[:n_sel]
    mask = np.zeros(len(base_lp), dtype=bool)
    mask[sel] = True
    return mask


def _apply_glm_delta(
    base_lp: np.ndarray,
    delta: np.ndarray,
    sel_mask: np.ndarray,
) -> np.ndarray:
    z = base_lp.copy()
    z[sel_mask] = log_softmax(z[sel_mask] + delta[sel_mask])
    return log_softmax(z)


def _stats_dict(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0}
    return {
        "n": len(arr),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
    }


def _length_bins(mask: np.ndarray, vals: np.ndarray, bins: tuple[tuple[int, int], ...]) -> dict:
    out = {}
    for lo, hi in bins:
        tag = f"[{lo},{hi if hi < 10_000 else '+'})"
        in_bin = (vals >= lo) & (vals < hi)
        out[tag] = {
            "count": int((mask & in_bin).sum()),
            "bin_total": int(in_bin.sum()),
        }
    return out


def _bucket_summary(
    name: str,
    mask: np.ndarray,
    v: V18Parts,
    pred_v18: np.ndarray,
    lp_base: np.ndarray,
    lp_v18: np.ndarray,
    words: np.ndarray,
    n_tok: np.ndarray,
    style_df: pd.DataFrame,
    pb_df: pd.DataFrame,
    member_lps: dict[str, np.ndarray],
    d3: np.ndarray,
    g0: int,
    g1: int,
    non_col: int,
    sel_mask: np.ndarray,
) -> dict:
    idx = np.flatnonzero(mask)
    n = len(idx)
    if n == 0:
        return {"n": 0}

    p_base = np.exp(lp_base[idx])
    p_sorted = np.sort(p_base, axis=1)
    margin = p_sorted[:, -1] - p_sorted[:, -2]
    mass = glm_mass(lp_base[idx], v.labels)

    top2 = np.argsort(-lp_v18[idx], axis=1)[:, :2]
    top2_hit = float(np.mean((top2[:, 0] == v.y[idx]) | (top2[:, 1] == v.y[idx])))

    d3_glm_llr = np.maximum(d3[idx, g0], d3[idx, g1]) - d3[idx, non_col]

    mem_stats = {}
    any_hit = np.zeros(n, dtype=bool)
    wrong_cls = pred_v18[idx]
    true_cls = v.y[idx]
    for m_name, mlp in member_lps.items():
        m_pred = mlp[idx].argmax(1)
        hit = m_pred == true_cls
        any_hit |= hit
        pairwise = mlp[idx, true_cls] > mlp[idx, wrong_cls]
        mem_stats[m_name] = {
            "recall": round(float(hit.mean()), 4),
            "pairwise_true_gt_pred": round(float(pairwise.mean()), 4),
        }

    pb_summary = {}
    for col in PB_COLS:
        if col in pb_df.columns:
            pb_summary[col] = _stats_dict(pb_df[col].to_numpy(float)[idx])

    return {
        "n": n,
        "in_glm_gate": int(sel_mask[idx].sum()),
        "words": _stats_dict(words[idx]),
        "flash_n_tok": _stats_dict(n_tok[idx]),
        "word_bins": _length_bins(mask, words, WORD_BINS),
        "tok_bins": _length_bins(mask, n_tok, TOK_BINS),
        "style_means": {
            c: round(float(style_df[c].to_numpy(float)[idx].mean()), 4) for c in STYLE_COLS
        },
        "base_top1_prob": _stats_dict(p_sorted[:, -1]),
        "base_top1_top2_margin": _stats_dict(margin),
        "base_glm_mass": _stats_dict(mass),
        "d3_glm_minus_nonglm_llr": _stats_dict(d3_glm_llr),
        "pb115": pb_summary,
        "v18_top2_hit": round(top2_hit, 4),
        "any_member_oracle_hit": round(float(any_hit.mean()), 4),
        "members": mem_stats,
    }


def _confusion_counts(
    y: np.ndarray, pred: np.ndarray, fam_of_idx: np.ndarray, labels: list[str]
) -> dict:
    f_true = fam_of_idx[y]
    f_pred = fam_of_idx[pred]
    fable = labels.index("claude-fable-5")
    g53 = labels.index("glm-5.3")
    gfl = labels.index("glm-5.3-flash")
    gpt55 = labels.index("gpt-5.5")
    kimi = labels.index("kimi-k3")

    claude_to_glm = int(((f_true == "claude") & (f_pred == "glm")).sum())
    glm_to_claude = int(((f_true == "glm") & (f_pred == "claude")).sum())
    fable_to_glm = int(((y == fable) & (f_pred == "glm")).sum())
    gpt_to_kimi = int(((f_true == "gpt") & (f_pred == "kimi")).sum())
    kimi_to_gpt = int(((f_true == "kimi") & (f_pred == "gpt")).sum())
    gpt55_to_kimi = int(((y == gpt55) & (pred == kimi)).sum())
    kimi_to_gpt55 = int(((y == kimi) & (pred == gpt55)).sum())
    return {
        "claude_to_glm": claude_to_glm,
        "glm_to_claude": glm_to_claude,
        "claude_glm_total": claude_to_glm + glm_to_claude,
        "fable_to_glm": fable_to_glm,
        "fable_recall": round(float((pred[y == fable] == fable).mean()), 4),
        "glm53_recall": round(float((pred[y == g53] == g53).mean()), 4),
        "glm53_flash_recall": round(float((pred[y == gfl] == gfl).mean()), 4),
        "gpt_to_kimi": gpt_to_kimi,
        "kimi_to_gpt": kimi_to_gpt,
        "gpt_kimi_total": gpt_to_kimi + kimi_to_gpt,
        "gpt55_to_kimi": gpt55_to_kimi,
        "kimi_to_gpt55": kimi_to_gpt55,
        "gpt55_kimi_total": gpt55_to_kimi + kimi_to_gpt55,
        "gpt55_recall": round(float((pred[y == gpt55] == gpt55).mean()), 4),
        "kimi_recall": round(float((pred[y == kimi] == kimi).mean()), 4),
    }


def _flip_counts(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, mask: np.ndarray) -> dict:
    ok_a = pred_a[mask] == y[mask]
    ok_b = pred_b[mask] == y[mask]
    return {
        "n_mask": int(mask.sum()),
        "fixed": int((~ok_a & ok_b).sum()),
        "broken": int((ok_a & ~ok_b).sum()),
        "net": int((~ok_a & ok_b).sum() - (ok_a & ~ok_b).sum()),
    }


def run_error_audit(
    v: V18Parts,
    gemma4_lp: np.ndarray,
    tfidf_groups: np.ndarray,
    x: np.ndarray,
    col_names: list[str],
    d3: np.ndarray,
) -> dict:
    rows = np.arange(len(v.y))
    fam_of_idx = family_of(v.labels)
    words = np.array([len(str(t).split()) for t in v.text], dtype=float)
    n_tok = x[:, col_names.index("flash:n_tok")]
    style_df = style_features(v.text)
    pb_df = pd.DataFrame(x, columns=col_names)

    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    q8_tfidf = log_softmax(
        calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True) / V18["q8"][1]
    )
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    wemm_tfidf = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True) / V18["wemm4"][1]
    )
    gemma4_cal = log_softmax(gemma4_lp / GEMMA4_TEMP)

    member_lps = {
        "svm": v.lp["svm"],
        "q14": v.lp["q14"],
        "mbert": v.lp["mbert"],
        "q8_plain": q8_plain,
        "q8_tfidf": q8_tfidf,
        "wemm4_plain": wemm_plain,
        "wemm4_tfidf": wemm_tfidf,
        "gemma4": gemma4_cal,
    }

    def build_base(native_q8: np.ndarray, native_wemm: np.ndarray, use_gemma: bool) -> np.ndarray:
        w_q14 = 0.5 * V18["q14"][0] if use_gemma else V18["q14"][0]
        w_g4 = 0.5 * V18["q14"][0] if use_gemma else 0.0
        z = (
            V18["svm"][0] * v.lp["svm"]
            + w_q14 * v.lp["q14"]
            + w_g4 * gemma4_cal
            + V18["mbert"][0] * v.lp["mbert"]
            + V18["q8"][0] * native_q8
            + V18["wemm4"][0] * native_wemm
        )
        return log_softmax(z)

    bases = {
        "v18_plain": build_base(q8_plain, wemm_plain, False),
        "v18_tfidf": build_base(q8_tfidf, wemm_tfidf, False),
        "v22_plain": build_base(q8_plain, wemm_plain, True),
        "v22_tfidf": build_base(q8_tfidf, wemm_tfidf, True),
    }

    summary = {}
    preds = {}
    sels = {}
    for name, b_lp in bases.items():
        sel = _glm_top_mask(b_lp, v.labels)
        f_lp = _apply_glm_delta(b_lp, v.delta, sel)
        preds[name] = (b_lp.argmax(1), f_lp.argmax(1))
        sels[name] = sel
        summary[name] = {
            "base_ba": round(balanced_accuracy(v.y, b_lp.argmax(1), v.k), 4),
            "post_glm_ba": round(balanced_accuracy(v.y, f_lp.argmax(1), v.k), 4),
            "base_nll": round(nll_score(b_lp, v.y), 4),
            "post_glm_nll": round(nll_score(f_lp, v.y), 4),
            "base_confusions": _confusion_counts(v.y, b_lp.argmax(1), fam_of_idx, v.labels),
            "post_glm_confusions": _confusion_counts(v.y, f_lp.argmax(1), fam_of_idx, v.labels),
        }

    # Detailed bucket breakdown on V18 plain (plus V18 TF-IDF counts for reference)
    lp_base = bases["v18_plain"]
    sel = sels["v18_plain"]
    lp_v18 = _apply_glm_delta(lp_base, v.delta, sel)
    pred_base = lp_base.argmax(1)
    pred_v18 = lp_v18.argmax(1)

    f_true = fam_of_idx[v.y]
    f_pred = fam_of_idx[pred_v18]
    fable = v.labels.index("claude-fable-5")
    gpt55 = v.labels.index("gpt-5.5")
    kimi = v.labels.index("kimi-k3")
    g0 = v.labels.index(GLM_LABELS[0])
    g1 = v.labels.index(GLM_LABELS[1])
    non_col = next(c for c in range(v.k) if c not in (g0, g1))

    base_ok = pred_base == v.y
    v18_ok = pred_v18 == v.y
    glm_overwrites = sel & base_ok & ~v18_ok
    buckets = {
        "claude_to_glm": (f_true == "claude") & (f_pred == "glm"),
        "fable_to_glm": (v.y == fable) & (f_pred == "glm"),
        "glm_to_claude": (f_true == "glm") & (f_pred == "claude"),
        "glm_false_overwrites_all": glm_overwrites,
        "glm_false_overwrites_to_glm": glm_overwrites & (f_pred == "glm"),
        "glm_false_overwrites_claude_to_glm": glm_overwrites
        & (f_true == "claude")
        & (f_pred == "glm"),
        "glm_false_overwrites_true_glm_hurt": glm_overwrites & (f_true == "glm"),
        "glm_rescues": sel & ~base_ok & v18_ok,
        "claude_ok_in_gate": sel & (f_true == "claude") & v18_ok,
        "claude_ok": (f_true == "claude") & v18_ok,
        "fable_ok": (v.y == fable) & v18_ok,
        "glm_ok": (f_true == "glm") & v18_ok,
        "gpt_to_kimi": (f_true == "gpt") & (f_pred == "kimi"),
        "kimi_to_gpt": (f_true == "kimi") & (f_pred == "gpt"),
        "gpt55_kimi_pair": ((v.y == gpt55) & (pred_v18 == kimi))
        | ((v.y == kimi) & (pred_v18 == gpt55)),
        "gpt55_ok": (v.y == gpt55) & v18_ok,
        "kimi_ok": (v.y == kimi) & v18_ok,
    }

    detailed = {}
    for b_name, b_mask in buckets.items():
        detailed[b_name] = _bucket_summary(
            b_name,
            b_mask,
            v,
            pred_v18,
            lp_base,
            lp_v18,
            words,
            n_tok,
            style_df,
            pb_df,
            member_lps,
            d3,
            g0,
            g1,
            non_col,
            sel,
        )

    # Gemma 4 net flips vs V18
    flips = {}
    for mode in ("plain", "tfidf"):
        p18 = preds[f"v18_{mode}"][1]
        p22 = preds[f"v22_{mode}"][1]
        flips[mode] = {
            "all": _flip_counts(v.y, p18, p22, np.ones(len(v.y), dtype=bool)),
            "claude_or_glm": _flip_counts(v.y, p18, p22, (f_true == "claude") | (f_true == "glm")),
            "fable": _flip_counts(v.y, p18, p22, v.y == fable),
            "gpt_or_kimi": _flip_counts(v.y, p18, p22, (f_true == "gpt") | (f_true == "kimi")),
            "gpt55_or_kimi": _flip_counts(v.y, p18, p22, (v.y == gpt55) | (v.y == kimi)),
        }

    return {
        "summary": summary,
        "buckets_v18_plain": detailed,
        "v22_flips_vs_v18": flips,
    }


def _compute_delta(
    method: str,
    params: np.ndarray,
    d3: np.ndarray,
    d18: np.ndarray,
    n_tok: np.ndarray,
    mass: np.ndarray,
) -> np.ndarray:
    if method == "v18_fixed":
        return V18_GLM_W3 * d3 + V18_GLM_W18 * d18
    if method == "const_nll_control":
        w3, w18 = params
        return w3 * d3 + w18 * d18
    if method == "len_rational":
        w_max, w18, tau = params
        w3 = w_max * n_tok / (n_tok + tau)
        return w3[:, None] * d3 + w18 * d18
    if method == "len_ramp":
        w_max, w18, n0 = params
        w3 = w_max * np.clip(n_tok / n0, 0.0, 1.0)
        return w3[:, None] * d3 + w18 * d18
    if method == "llr_tanh_cap":
        w3, w18, cap = params
        return w3 * (cap * np.tanh(d3 / cap)) + w18 * d18
    if method == "len_plus_cap":
        w_max, w18, tau, cap = params
        w3 = w_max * n_tok / (n_tok + tau)
        return w3[:, None] * (cap * np.tanh(d3 / cap)) + w18 * d18
    if method == "len_plus_conf_gate":
        w_max, w18, tau, gamma = params
        w3 = w_max * (n_tok / (n_tok + tau)) * (np.clip(mass, 1e-6, 1.0) ** gamma)
        return w3[:, None] * d3 + w18 * d18
    raise ValueError(f"unknown method: {method}")


def _fit_glm_params(
    method: str,
    base_lp: np.ndarray,
    d3: np.ndarray,
    d18: np.ndarray,
    n_tok: np.ndarray,
    mass: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    if method == "v18_fixed":
        return np.array([V18_GLM_W3, V18_GLM_W18], dtype=np.float64)

    def obj(p: np.ndarray) -> float:
        delta = _compute_delta(method, p, d3, d18, n_tok, mass)
        return nll_score(base_lp + delta, y)

    if method == "const_nll_control":
        res = minimize(
            obj,
            np.array([1.0, 0.35]),
            method="L-BFGS-B",
            bounds=[(0.0, 2.5), (0.0, 1.5)],
        )
        return np.asarray(res.x, dtype=np.float64)

    if method == "len_rational":
        bounds = [(0.0, 3.0), (0.0, 1.5), (0.0, 300.0)]
        starts = [[1.2, 0.35, t] for t in (0.0, 30.0, 80.0, 160.0)]
    elif method == "len_ramp":
        bounds = [(0.0, 3.0), (0.0, 1.5), (1.0, 300.0)]
        starts = [[1.2, 0.35, n0] for n0 in (40.0, 90.0, 140.0, 200.0)]
    elif method == "llr_tanh_cap":
        bounds = [(0.0, 2.5), (0.0, 1.5), (0.5, 10.0)]
        starts = [[1.1, 0.35, c] for c in (1.5, 3.0, 6.0)]
    elif method == "len_plus_cap":
        bounds = [(0.0, 3.0), (0.0, 1.5), (0.0, 300.0), (0.5, 10.0)]
        starts = [[1.2, 0.35, t, c] for t in (0.0, 60.0, 140.0) for c in (2.0, 5.0)]
    elif method == "len_plus_conf_gate":
        bounds = [(0.0, 3.5), (0.0, 1.5), (0.0, 300.0), (0.0, 1.0)]
        starts = [[1.2, 0.35, t, g] for t in (0.0, 60.0, 140.0) for g in (0.0, 0.25, 0.6)]
    else:
        raise ValueError(method)

    best_x, best_f = None, float("inf")
    for s in starts:
        res = minimize(obj, np.array(s, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
        if float(res.fun) < best_f:
            best_f = float(res.fun)
            best_x = np.asarray(res.x, dtype=np.float64)
    return best_x


def _eval_glm_variants_on_base(
    base_name: str,
    base_lp: np.ndarray,
    v: V18Parts,
    tfidf_groups: np.ndarray,
    d3_evals: list[np.ndarray],
    d18_evals: list[np.ndarray],
    n_tok: np.ndarray,
    boot: list,
    stress_draws: int,
    base_member_raw: dict[str, np.ndarray] | None,
    base_weights: dict[str, float],
    base_temps: dict[str, float],
    is_refit: bool,
    cent_mode: bool,
) -> dict:
    """Nested 5-fold CV + drifted testlike evaluation for one base blend."""
    n = len(v.y)
    rows = np.arange(n)
    fam_of_idx = family_of(v.labels)
    sel_mask = _glm_top_mask(base_lp, v.labels)
    mass = glm_mass(base_lp, v.labels)
    d3_clean, d18_clean = d3_evals[0], d18_evals[0]

    fold_params = {m: [] for m in SPECS_METHODS}
    oof_lps = {m: np.zeros((n, v.k), dtype=np.float64) for m in SPECS_METHODS}
    oof_lps_drifted = {
        m: [np.zeros((n, v.k), dtype=np.float64) for _ in range(3)] for m in SPECS_METHODS
    }

    for f in range(5):
        fit_mask = (v.fold != f) & sel_mask
        held_mask = v.fold == f
        for m in SPECS_METHODS:
            p = _fit_glm_params(
                m,
                base_lp[fit_mask],
                d3_clean[fit_mask],
                d18_clean[fit_mask],
                n_tok[fit_mask],
                mass[fit_mask],
                v.y[fit_mask],
            )
            fold_params[m].append(p)
            delta_clean = _compute_delta(m, p, d3_clean, d18_clean, n_tok, mass)
            oof_lps[m][held_mask] = _apply_glm_delta(base_lp, delta_clean, sel_mask)[held_mask]
            for d_i in range(3):
                delta_d = _compute_delta(m, p, d3_evals[d_i + 1], d18_evals[d_i + 1], n_tok, mass)
                oof_lps_drifted[m][d_i][held_mask] = _apply_glm_delta(base_lp, delta_d, sel_mask)[
                    held_mask
                ]

    # Pre-calculate base predictions for overwrite/rescue counts
    base_pred = base_lp.argmax(1)
    base_ok = base_pred == v.y

    clean_res = {}
    pred_fixed = oof_lps["v18_fixed"].argmax(1)
    ll_fixed = -oof_lps["v18_fixed"][rows, v.y]
    pred_ctrl = oof_lps["const_nll_control"].argmax(1)
    ll_ctrl = -oof_lps["const_nll_control"][rows, v.y]

    for m in SPECS_METHODS:
        lp = oof_lps[m]
        pred = lp.argmax(1)
        ll = -lp[rows, v.y]
        drifted_bas = [balanced_accuracy(v.y, z.argmax(1), v.k) for z in oof_lps_drifted[m]]
        drifted_nlls = [float(-z[rows, v.y].mean()) for z in oof_lps_drifted[m]]

        ok = pred == v.y
        overwrites = int((sel_mask & base_ok & ~ok).sum())
        rescues = int((sel_mask & ~base_ok & ok).sum())
        f_pred = fam_of_idx[pred]
        overwrites_to_glm = int((sel_mask & base_ok & ~ok & (f_pred == "glm")).sum())

        p_arr = np.stack(fold_params[m], axis=0)
        entry = {
            "mean_params": [round(float(x), 4) for x in p_arr.mean(axis=0)],
            "fold_params": [[round(float(x), 4) for x in r] for r in p_arr],
            "oof_ba": round(balanced_accuracy(v.y, pred, v.k), 4),
            "oof_nll": round(float(ll.mean()), 4),
            "oof_drifted_ba_mean": round(float(np.mean(drifted_bas)), 4),
            "oof_drifted_nll_mean": round(float(np.mean(drifted_nlls)), 4),
            "confusions": _confusion_counts(v.y, pred, fam_of_idx, v.labels),
            "gate_rescues": rescues,
            "gate_false_overwrites": overwrites,
            "gate_false_overwrites_to_glm": overwrites_to_glm,
        }
        if m != "v18_fixed":
            d_ll = ll - ll_fixed
            entry["vs_v18_fixed"] = {
                "ba": paired_ci(v.y, pred, pred_fixed, v.k, boot),
                "nll": mean_ci(d_ll, boot),
                "nll_by_fold": [round(float(d_ll[v.fold == f].mean()), 4) for f in range(5)],
            }
        if m not in ("v18_fixed", "const_nll_control"):
            d_ll_c = ll - ll_ctrl
            entry["vs_const_ctrl"] = {
                "ba": paired_ci(v.y, pred, pred_ctrl, v.k, boot),
                "nll": mean_ci(d_ll_c, boot),
                "nll_by_fold": [round(float(d_ll_c[v.fold == f].mean()), 4) for f in range(5)],
            }
        clean_res[m] = entry
        logger.info(
            f"[{base_name}] {m}: BA={entry['oof_ba']:.4f} NLL={entry['oof_nll']:.4f} "
            f"Claude<->GLM={entry['confusions']['claude_glm_total']} "
            f"(rescues={rescues}, overwrites={overwrites})"
        )

    # Drifted testlike stress tests (using fold-matched OOF GLM params so every passage is OOF)
    testlike_res = {}
    for st in STRESS_STRUCTURES:
        is_full = st.base >= 1.0 and st.sigma == 0.0
        n_draws = 1 if is_full else stress_draws
        rng = np.random.default_rng(0)
        ba_vs_fixed = {m: [] for m in SPECS_METHODS if m != "v18_fixed"}
        ll_vs_fixed = {m: [] for m in SPECS_METHODS if m != "v18_fixed"}
        ba_vs_ctrl = {m: [] for m in SPECS_METHODS if m not in ("v18_fixed", "const_nll_control")}
        ll_vs_ctrl = {m: [] for m in SPECS_METHODS if m not in ("v18_fixed", "const_nll_control")}

        for draw_i in range(n_draws):
            rs, grp = (rows, tfidf_groups) if is_full else st.draw(v.y, v.prompt, v.text, v.k, rng)
            use_cent = cent_mode if is_full else st.native_cent
            lps = {
                "svm": v.lp["svm"][rs]
                if not is_refit
                else log_softmax(base_member_raw["svm"][rs] / base_temps["svm"]),
                "q14": v.lp["q14"][rs]
                if not is_refit
                else log_softmax(base_member_raw["q14"][rs] / base_temps["q14"]),
                "mbert": v.lp["mbert"][rs]
                if not is_refit
                else log_softmax(base_member_raw["mbert"][rs] / base_temps["mbert"]),
                "q8": log_softmax(
                    calibrate_native_rows(v.native["q8"], rs, grp, use_cent) / base_temps["q8"]
                ),
                "wemm4": log_softmax(
                    calibrate_native_rows(v.native["wemm4"], rs, grp, use_cent)
                    / base_temps["wemm4"]
                ),
            }
            b_rs = log_softmax(sum(base_weights[k_m] * lps[k_m] for k_m in V18_MEMBERS))
            sel_rs = _glm_top_mask(b_rs, v.labels)
            mass_rs = glm_mass(b_rs, v.labels)
            n_tok_rs = n_tok[rs]
            fold_rs = v.fold[rs]
            y_rs = v.y[rs]
            rows_rs = np.arange(len(rs))

            drift_indices = (1, 2, 3) if is_full else (1 + (draw_i % 3),)
            for d_idx in drift_indices:
                d3_rs = d3_evals[d_idx][rs]
                d18_rs = d18_evals[d_idx][rs]

                method_scores = {}
                for m in SPECS_METHODS:
                    p_mat = np.array([fold_params[m][f] for f in fold_rs], dtype=np.float64)
                    # Evaluate per-row parameter vectors using fold-matched OOF fits
                    if m == "v18_fixed":
                        delta_rs = V18_GLM_W3 * d3_rs + V18_GLM_W18 * d18_rs
                    elif m == "const_nll_control":
                        delta_rs = p_mat[:, 0:1] * d3_rs + p_mat[:, 1:2] * d18_rs
                    elif m == "len_rational":
                        w3 = p_mat[:, 0] * n_tok_rs / (n_tok_rs + p_mat[:, 2])
                        delta_rs = w3[:, None] * d3_rs + p_mat[:, 1:2] * d18_rs
                    elif m == "len_ramp":
                        w3 = p_mat[:, 0] * np.clip(n_tok_rs / p_mat[:, 2], 0.0, 1.0)
                        delta_rs = w3[:, None] * d3_rs + p_mat[:, 1:2] * d18_rs
                    elif m == "llr_tanh_cap":
                        cap = p_mat[:, 2:3]
                        delta_rs = (
                            p_mat[:, 0:1] * (cap * np.tanh(d3_rs / cap)) + p_mat[:, 1:2] * d18_rs
                        )
                    elif m == "len_plus_cap":
                        w3 = p_mat[:, 0] * n_tok_rs / (n_tok_rs + p_mat[:, 2])
                        cap = p_mat[:, 3:4]
                        delta_rs = (
                            w3[:, None] * (cap * np.tanh(d3_rs / cap)) + p_mat[:, 1:2] * d18_rs
                        )
                    elif m == "len_plus_conf_gate":
                        w3 = (
                            p_mat[:, 0]
                            * (n_tok_rs / (n_tok_rs + p_mat[:, 2]))
                            * (np.clip(mass_rs, 1e-6, 1.0) ** p_mat[:, 3])
                        )
                        delta_rs = w3[:, None] * d3_rs + p_mat[:, 1:2] * d18_rs
                    else:
                        raise ValueError(m)
                    z_rs = _apply_glm_delta(b_rs, delta_rs, sel_rs)
                    method_scores[m] = (
                        balanced_accuracy(y_rs, z_rs.argmax(1), v.k),
                        float((-z_rs[rows_rs, y_rs]).mean()),
                    )

                b_fix, ll_fix = method_scores["v18_fixed"]
                b_ctr, ll_ctr = method_scores["const_nll_control"]
                for m, ba_list in ba_vs_fixed.items():
                    ba_m, ll_m = method_scores[m]
                    ba_list.append(ba_m - b_fix)
                    ll_vs_fixed[m].append(ll_m - ll_fix)
                for m, ba_list in ba_vs_ctrl.items():
                    ba_m, ll_m = method_scores[m]
                    ba_list.append(ba_m - b_ctr)
                    ll_vs_ctrl[m].append(ll_m - ll_ctr)

        def _summ(ba_list: list[float], ll_list: list[float]) -> dict:
            ba_a = np.asarray(ba_list, dtype=float)
            ll_a = np.asarray(ll_list, dtype=float)
            return {
                "ba_delta": round(float(ba_a.mean()), 4),
                "ba_se": round(float(ba_a.std() / np.sqrt(len(ba_a))), 4),
                "ba_win": round(float((ba_a > 0).mean()), 3),
                "nll_delta": round(float(ll_a.mean()), 4),
                "nll_se": round(float(ll_a.std() / np.sqrt(len(ll_a))), 4),
                "nll_win": round(float((ll_a < 0).mean()), 3),
            }

        testlike_res[st.name] = {
            m: {
                "vs_v18_fixed": _summ(ba_vs_fixed[m], ll_vs_fixed[m]),
                **(
                    {"vs_const_ctrl": _summ(ba_vs_ctrl[m], ll_vs_ctrl[m])}
                    if m in ba_vs_ctrl
                    else {}
                ),
            }
            for m in ba_vs_fixed
        }

    return {"clean_oof": clean_res, "drifted_testlike": testlike_res}


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    v = V18Parts()
    rows = np.arange(len(v.y))
    boot = make_prompt_bootstrap(v.prompt, draws)
    tfidf_groups = prompt_groups(v.text)

    gemma4_lp = load_run(v, GEMMA4_RUN)
    x, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    n_tok = x[:, col_names.index("flash:n_tok")].astype(np.float64)
    assert np.isfinite(n_tok).all() and (n_tok > 0).all()

    drift_df = pd.read_csv(DRIFT_CSV)
    rng = np.random.default_rng(42)
    x_evals = [x] + [apply_drift(x, col_names, drift_df, rng) for _ in range(3)]
    logger.info("Fitting 5-fold PB-115 3-way RBF-SVC and 18-class LR across clean + 3 drift draws")
    d3_evals = oof_glm_3way_llr_multi(x, v.y, v.fold, v.labels, "rbf_svc", 1.0, x_evals)
    d18_evals = oof_glm_18class_multi(x, v.y, v.fold, v.k, 0.02, x_evals)

    logger.info("Running Part A: Claude-GLM and GPT-Kimi error audit")
    audit = run_error_audit(v, gemma4_lp, tfidf_groups, x, col_names, d3_evals[0])

    # Verify V18 baseline numbers match expectations
    v18_p_ba = audit["summary"]["v18_plain"]["post_glm_ba"]
    v18_t_ba = audit["summary"]["v18_tfidf"]["post_glm_ba"]
    logger.info(f"Reproduced V18 post-GLM BA: plain={v18_p_ba:.4f}, tfidf={v18_t_ba:.4f}")

    logger.info("Running Part B: nested-CV + drifted testlike GLM damping benchmark")
    fixed_weights = {m: V18[m][0] for m in V18_MEMBERS}
    fixed_temps = {m: V18[m][1] for m in V18_MEMBERS}

    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    q8_tfidf = log_softmax(
        calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True) / V18["q8"][1]
    )
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    wemm_tfidf = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True) / V18["wemm4"][1]
    )

    base_fixed_plain = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )
    base_fixed_tfidf = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_tfidf
        + V18["wemm4"][0] * wemm_tfidf
    )

    # Refitted V18 bases (matching step4_blend.py)
    raw_plain = dict(v.lp)
    raw_plain["q8"] = calibrate_native_rows(v.native["q8"], rows, rows, False)
    raw_plain["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, rows, False)
    refit_plain = nested_cv_base_calibration(raw_plain, V18_MEMBERS, v.y, v.fold)

    raw_tfidf = dict(v.lp)
    raw_tfidf["q8"] = calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True)
    raw_tfidf["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True)
    refit_tfidf = nested_cv_base_calibration(raw_tfidf, V18_MEMBERS, v.y, v.fold)

    def _eff_temps(refit_res: dict) -> dict[str, float]:
        # nested_cv_base_calibration multiplies z by mean_alphas; for fixed base v.lp was already
        # divided by V18[m][1], so effective divisor on raw_plain[m] is mean_temps[m]
        return {m: float(refit_res["mean_temps"][m]) for m in V18_MEMBERS}

    glm_benchmark = {
        "v18_fixed_plain": _eval_glm_variants_on_base(
            "v18_fixed_plain",
            base_fixed_plain,
            v,
            tfidf_groups,
            d3_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            None,
            fixed_weights,
            fixed_temps,
            is_refit=False,
            cent_mode=False,
        ),
        "v18_fixed_tfidf": _eval_glm_variants_on_base(
            "v18_fixed_tfidf",
            base_fixed_tfidf,
            v,
            tfidf_groups,
            d3_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            None,
            fixed_weights,
            fixed_temps,
            is_refit=False,
            cent_mode=True,
        ),
        "v18_refit_plain": _eval_glm_variants_on_base(
            "v18_refit_plain",
            refit_plain["oof_lp"],
            v,
            tfidf_groups,
            d3_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            raw_plain,
            refit_plain["mean_w_eff"],
            _eff_temps(refit_plain),
            is_refit=True,
            cent_mode=False,
        ),
        "v18_refit_tfidf": _eval_glm_variants_on_base(
            "v18_refit_tfidf",
            refit_tfidf["oof_lp"],
            v,
            tfidf_groups,
            d3_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            raw_tfidf,
            refit_tfidf["mean_w_eff"],
            _eff_temps(refit_tfidf),
            is_refit=True,
            cent_mode=True,
        ),
    }

    out = {
        "note": "Aggregate diagnostics only (no passage text). GroupKFold(5) by prompt_id.",
        "error_audit": audit,
        "glm_damping_benchmark": glm_benchmark,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "ambiguity_audit_v18.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path}")


if __name__ == "__main__":
    app()
