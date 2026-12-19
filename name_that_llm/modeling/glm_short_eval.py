"""Short-text GLM token-feature stability check & length-aware PB-115 nested-CV evaluation.

Runs two evaluations strictly without modifying third-party ``name_that_llm/glm_ll/token_features.py``:
1. Part A: Unit-tests ``glm_token_extra.extract_extra_score_features`` (ATLAS clipping,
   Exons-Detect entropy masking, FourierGPT FFT ratios, Lastde local dynamics) on synthetic
   short-text edge cases AND compares its cross-hardware stability vs baseline paired features
   on the 40 real ``train.csv`` passages stored in both ``glm_ll_gpu_timing`` and ``glm_ll_tpu_timing``.
2. Part B: Evaluates length-aware short-text GLM calibration & length-interaction PB-115 features
   (``arXiv:2611.10901``) across all 2,699 passages using strict nested 5-fold ``GroupKFold(5)``
   and drifted ``STRESS_STRUCTURES`` (``SPECS.md`` section 6.3), comparing against BOTH
   ``v18_fixed`` and ``const_nll_control``.

Writes aggregate metrics only to ``reports/glm_short_eval_v18.json``.

    uv run python -m name_that_llm.modeling.glm_short_eval
"""

import json
import tempfile
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_ll.token_features import extract_paired_score_features
from name_that_llm.glm_member import GLM_LABELS
from name_that_llm.glm_token_extra import extract_extra_score_features
from name_that_llm.modeling.ambiguity_audit import (
    GEMMA4_RUN,
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _confusion_counts,
    _glm_top_mask,
)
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
from name_that_llm.modeling.step3_blend import V18_MEMBERS, mean_ci
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.two_stage import family_of
from name_that_llm.native_member import prompt_groups

app = typer.Typer()

CORE_INTERACT_COLS = (
    "p:dlp_mean",
    "p:dlp_q50",
    "p:dz_mean",
    "p:dlp_hi_ent",
    "d:lp_mean",
    "d:fdg",
    "glm53:fdg",
    "flash:fdg",
    "glm53:lp_mean",
    "flash:lp_mean",
)
METHODS = (
    "v18_fixed",
    "const_nll_control",
    "len_interact_rbf",
    "winsor_rbf",
    "len_binned_cal",
    "len_interact_plus_binned",
)
TOK_BIN_EDGES = (80.0, 140.0)


def _synthetic_edge_unit_test() -> dict:
    """Verify finite, fixed-schema extraction across n in {0, 1, 2, 4, 8, 15, 32, 128}."""
    lengths = (0, 1, 2, 4, 8, 15, 32, 128)
    with tempfile.TemporaryDirectory() as tmp:
        for tag_seed, name in ((1, "flash_scores.npz"), (2, "glm53_scores.npz")):
            gen = np.random.default_rng(7 + tag_seed)
            chunks, offsets = [], [0]
            for n in lengths:
                if n > 0:
                    lp = -np.abs(gen.normal(2.0, 1.5, size=n))
                    h = np.clip(gen.normal(2.0, 1.0, size=n), 0.1, 6.0)
                    m2 = h * h + np.abs(gen.normal(1.5, 0.5, size=n))
                    rk = gen.integers(0, 50, size=n).astype(np.float64)
                    chunks.append(np.column_stack([lp, h, m2, rk]).astype(np.float32))
                offsets.append(offsets[-1] + n)
            scores = np.vstack(chunks) if chunks else np.zeros((0, 4), dtype=np.float32)
            ids = np.array([f"syn_{i}" for i in range(len(lengths))])
            np.savez(f"{tmp}/{name}", ids=ids, offsets=np.array(offsets), scores=scores)
        df = extract_extra_score_features(f"{tmp}/flash_scores.npz", f"{tmp}/glm53_scores.npz")
    assert df.shape[0] == len(lengths)
    assert np.isfinite(df.to_numpy(np.float64)).all()
    return {"tested_lengths": list(lengths), "n_features": int(df.shape[1]), "all_finite": True}


def _part_a_per_token_audit() -> dict:
    synth = _synthetic_edge_unit_test()
    gpu_dir = INTERIM_DATA_DIR / "glm_ll_gpu_timing"
    tpu_dir = INTERIM_DATA_DIR / "glm_ll_tpu_timing"

    t0 = time.perf_counter()
    base_gpu = extract_paired_score_features(
        gpu_dir / "flash_scores.npz", gpu_dir / "glm53_scores.npz"
    )
    t_base_ms = (time.perf_counter() - t0) * 1000.0
    base_tpu = extract_paired_score_features(
        tpu_dir / "flash_scores.npz", tpu_dir / "glm53_scores.npz"
    )

    t1 = time.perf_counter()
    ext_gpu = extract_extra_score_features(
        gpu_dir / "flash_scores.npz", gpu_dir / "glm53_scores.npz"
    )
    t_ext_ms = (time.perf_counter() - t1) * 1000.0
    ext_tpu = extract_extra_score_features(
        tpu_dir / "flash_scores.npz", tpu_dir / "glm53_scores.npz"
    )

    ext_tpu = ext_tpu.loc[ext_gpu.index]
    base_tpu = base_tpu.loc[base_gpu.index]

    def _drift_summary(df_a: pd.DataFrame, df_b: pd.DataFrame, cols: list[str]) -> dict:
        ratios = {}
        for c in cols:
            a = df_a[c].to_numpy(np.float64)
            b = df_b[c].to_numpy(np.float64)
            sd = float(np.std(a))
            rms = float(np.sqrt(np.mean((b - a) ** 2)))
            ratios[c] = round(rms / max(sd, 1e-9), 4)
        vals = list(ratios.values())
        return {
            "median_rms_over_sd": round(float(np.median(vals)), 4),
            "max_rms_over_sd": round(float(np.max(vals)), 4),
            "selected": {c: ratios[c] for c in cols[:10] if c in ratios},
        }

    focus_base = ["p:dlp_mean", "p:dlp_tstat", "p:dz_mean", "p:dlp_hi_ent", "p:dlp_q50"]
    focus_ext = [
        "p:dlp_clip2_mean",
        "p:dlp_clip2_tstat",
        "p:dz_clip3_mean",
        "p:dlp_trim10_mean",
        "p:dlp_exonic",
        "p:dlp_fft_hi_lo",
        "p:dlp_fft_ent",
        "p:dlp_ld_loc_std_mean",
        "p:dlp_ld_lag1_ac",
        "glm53:fdg_clip3",
    ]
    return {
        "synthetic_edge_test": synth,
        "n_real_passages_tested": len(ext_gpu),
        "note_local_scope": (
            "Full 2,699-row raw {flash,glm53}_scores.npz are absent locally; 40-passage GPU-vs-TPU "
            "timing dumps exist locally and test extraction speed + hardware drift stability."
        ),
        "runtime_40_passages_ms": {
            "pb115_paired": round(t_base_ms, 2),
            "extra_lit": round(t_ext_ms, 2),
            "extrapolated_2699_s": round((t_ext_ms / max(len(ext_gpu), 1)) * 2699 / 1000.0, 3),
        },
        "gpu_vs_tpu_drift": {
            "pb115_paired_all": _drift_summary(base_gpu, base_tpu, list(base_gpu.columns)),
            "pb115_focus": {
                c: round(
                    float(
                        np.sqrt(np.mean((base_tpu[c] - base_gpu[c]) ** 2))
                        / max(float(np.std(base_gpu[c])), 1e-9)
                    ),
                    4,
                )
                for c in focus_base
            },
            "extra_lit_all": _drift_summary(ext_gpu, ext_tpu, list(ext_gpu.columns)),
            "extra_lit_focus": {
                c: round(
                    float(
                        np.sqrt(np.mean((ext_tpu[c] - ext_gpu[c]) ** 2))
                        / max(float(np.std(ext_gpu[c])), 1e-9)
                    ),
                    4,
                )
                for c in focus_ext
            },
        },
    }


def _augment_len_interact(x_mat: np.ndarray, col_names: list[str]) -> np.ndarray:
    """Append ``log1p(n_tok)``, ``1/sqrt(n_tok)``, and interactions from drifted ``x_mat``."""
    n_tok = np.clip(x_mat[:, col_names.index("flash:n_tok")], 1.0, None)
    log_n = np.log1p(n_tok)
    inv_sq = 1.0 / np.sqrt(n_tok)
    extras = [log_n[:, None], inv_sq[:, None]]
    for c in CORE_INTERACT_COLS:
        col = x_mat[:, col_names.index(c)]
        extras.append((inv_sq * col)[:, None])
        extras.append((log_n * col)[:, None])
    return np.hstack([x_mat] + extras)


def _oof_winsor_3way_rbf(
    x: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    C: float,
    x_evals: list[np.ndarray],
) -> list[np.ndarray]:
    """Fit 3-way RBF-SVC with strictly per-fold [1%, 99%] winsorization before scaling."""
    g0 = labels.index(GLM_LABELS[0])
    g1 = labels.index(GLM_LABELS[1])
    y3 = np.zeros(len(y), dtype=int)
    y3[y == g0] = 1
    y3[y == g1] = 2
    k = len(labels)
    outs = [np.zeros((len(y), k), dtype=np.float64) for _ in x_evals]
    non_cols = [c for c in range(k) if c not in (g0, g1)]

    for f in np.unique(fold):
        fit, held = fold != f, fold == f
        lo = np.quantile(x[fit], 0.01, axis=0)
        hi = np.quantile(x[fit], 0.99, axis=0)
        x_fit_c = np.clip(x[fit], lo, hi)
        prior = np.bincount(y3[fit], minlength=3) / fit.sum()
        log_prior = np.log(np.maximum(prior, 1e-12))
        clf = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=C, gamma="scale"), cv=5, ensemble=False),
        )
        clf.fit(x_fit_c, y3[fit])
        rows_held = np.flatnonzero(held)
        for out, x_te in zip(outs, x_evals):
            probs = np.clip(clf.predict_proba(np.clip(x_te[held], lo, hi)), 1e-12, 1.0)
            llr = np.log(probs) - log_prior[None, :]
            out[held, g0] = llr[:, 1]
            out[held, g1] = llr[:, 2]
            out[np.ix_(rows_held, non_cols)] = llr[:, 0:1]
    return outs


def _tok_bins(n_tok: np.ndarray) -> np.ndarray:
    bins = np.zeros(len(n_tok), dtype=int)
    bins[(n_tok >= TOK_BIN_EDGES[0]) & (n_tok < TOK_BIN_EDGES[1])] = 1
    bins[n_tok >= TOK_BIN_EDGES[1]] = 2
    return bins


def _delta_len_binned(
    params: np.ndarray,
    d3: np.ndarray,
    d18: np.ndarray,
    n_tok: np.ndarray,
    g0: int,
    g1: int,
) -> np.ndarray:
    w3_b = params[0:3]
    bg0_b = params[3:6]
    bg1_b = params[6:9]
    w18 = params[9]
    b = _tok_bins(n_tok)
    delta = w3_b[b][:, None] * d3 + w18 * d18
    delta[:, g0] += bg0_b[b]
    delta[:, g1] += bg1_b[b]
    return delta


def _fit_glm_params_method(
    method: str,
    base_lp: np.ndarray,
    d3_base: np.ndarray,
    d3_int: np.ndarray,
    d3_win: np.ndarray,
    d18: np.ndarray,
    n_tok: np.ndarray,
    y: np.ndarray,
    g0: int,
    g1: int,
) -> np.ndarray:
    if method == "v18_fixed":
        return np.array([V18_GLM_W3, V18_GLM_W18], dtype=np.float64)
    if method in ("const_nll_control", "len_interact_rbf", "winsor_rbf"):
        d3 = {"const_nll_control": d3_base, "len_interact_rbf": d3_int, "winsor_rbf": d3_win}[
            method
        ]
        res = minimize(
            lambda p: nll_score(base_lp + p[0] * d3 + p[1] * d18, y),
            np.array([1.0, 0.35], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.0, 2.5), (0.0, 1.5)],
        )
        return np.asarray(res.x, dtype=np.float64)

    d3 = d3_base if method == "len_binned_cal" else d3_int
    reg = 0.05

    def obj_binned(p: np.ndarray) -> float:
        delta = _delta_len_binned(p, d3, d18, n_tok, g0, g1)
        w3 = p[0:3]
        pen = reg * (np.sum((w3 - w3.mean()) ** 2) + np.sum(p[3:6] ** 2) + np.sum(p[6:9] ** 2))
        return nll_score(base_lp + delta, y) + float(pen)

    x0 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35], dtype=np.float64)
    bounds = [(0.0, 2.5)] * 3 + [(-1.5, 1.5)] * 6 + [(0.0, 1.5)]
    res = minimize(obj_binned, x0, method="L-BFGS-B", bounds=bounds)
    return np.asarray(res.x, dtype=np.float64)


def _compute_delta_method(
    method: str,
    params: np.ndarray,
    d3_base: np.ndarray,
    d3_int: np.ndarray,
    d3_win: np.ndarray,
    d18: np.ndarray,
    n_tok: np.ndarray,
    g0: int,
    g1: int,
) -> np.ndarray:
    if method == "v18_fixed":
        return V18_GLM_W3 * d3_base + V18_GLM_W18 * d18
    if method in ("const_nll_control", "len_interact_rbf", "winsor_rbf"):
        d3 = {"const_nll_control": d3_base, "len_interact_rbf": d3_int, "winsor_rbf": d3_win}[
            method
        ]
        return params[0] * d3 + params[1] * d18
    d3 = d3_base if method == "len_binned_cal" else d3_int
    return _delta_len_binned(params, d3, d18, n_tok, g0, g1)


def _eval_base(
    base_name: str,
    base_lp: np.ndarray,
    v: V18Parts,
    words: np.ndarray,
    tfidf_groups: np.ndarray,
    d3_base_evals: list[np.ndarray],
    d3_int_evals: list[np.ndarray],
    d3_win_evals: list[np.ndarray],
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
    n = len(v.y)
    rows = np.arange(n)
    fam_of_idx = family_of(v.labels)
    sel_mask = _glm_top_mask(base_lp, v.labels)
    g0 = v.labels.index(GLM_LABELS[0])
    g1 = v.labels.index(GLM_LABELS[1])

    fold_params = {m: [] for m in METHODS}
    oof_lps = {m: np.zeros((n, v.k), dtype=np.float64) for m in METHODS}
    oof_lps_drifted = {
        m: [np.zeros((n, v.k), dtype=np.float64) for _ in range(3)] for m in METHODS
    }

    for f in range(5):
        fit_mask = (v.fold != f) & sel_mask
        held_mask = v.fold == f
        for m in METHODS:
            p = _fit_glm_params_method(
                m,
                base_lp[fit_mask],
                d3_base_evals[0][fit_mask],
                d3_int_evals[0][fit_mask],
                d3_win_evals[0][fit_mask],
                d18_evals[0][fit_mask],
                n_tok[fit_mask],
                v.y[fit_mask],
                g0,
                g1,
            )
            fold_params[m].append(p)
            delta0 = _compute_delta_method(
                m,
                p,
                d3_base_evals[0],
                d3_int_evals[0],
                d3_win_evals[0],
                d18_evals[0],
                n_tok,
                g0,
                g1,
            )
            oof_lps[m][held_mask] = _apply_glm_delta(base_lp, delta0, sel_mask)[held_mask]
            for d_i in range(3):
                delta_d = _compute_delta_method(
                    m,
                    p,
                    d3_base_evals[d_i + 1],
                    d3_int_evals[d_i + 1],
                    d3_win_evals[d_i + 1],
                    d18_evals[d_i + 1],
                    n_tok,
                    g0,
                    g1,
                )
                oof_lps_drifted[m][d_i][held_mask] = _apply_glm_delta(base_lp, delta_d, sel_mask)[
                    held_mask
                ]

    base_ok = base_lp.argmax(1) == v.y
    short100 = words < 100.0
    short60 = words < 60.0
    pred_fixed = oof_lps["v18_fixed"].argmax(1)
    ll_fixed = -oof_lps["v18_fixed"][rows, v.y]
    pred_ctrl = oof_lps["const_nll_control"].argmax(1)
    ll_ctrl = -oof_lps["const_nll_control"][rows, v.y]

    clean_res = {}
    for m in METHODS:
        lp = oof_lps[m]
        pred = lp.argmax(1)
        ll = -lp[rows, v.y]
        drifted_bas = [balanced_accuracy(v.y, z.argmax(1), v.k) for z in oof_lps_drifted[m]]
        drifted_nlls = [float(-z[rows, v.y].mean()) for z in oof_lps_drifted[m]]
        ok = pred == v.y
        p_arr = np.stack(fold_params[m], axis=0)
        entry = {
            "mean_params": [round(float(x), 4) for x in p_arr.mean(axis=0)],
            "oof_ba": round(balanced_accuracy(v.y, pred, v.k), 4),
            "oof_nll": round(float(ll.mean()), 4),
            "short100_ba": round(balanced_accuracy(v.y[short100], pred[short100], v.k), 4),
            "short100_nll": round(float(ll[short100].mean()), 4),
            "short60_ba": round(balanced_accuracy(v.y[short60], pred[short60], v.k), 4),
            "short60_nll": round(float(ll[short60].mean()), 4),
            "oof_drifted_ba_mean": round(float(np.mean(drifted_bas)), 4),
            "oof_drifted_nll_mean": round(float(np.mean(drifted_nlls)), 4),
            "confusions": _confusion_counts(v.y, pred, fam_of_idx, v.labels),
            "gate_rescues": int((sel_mask & ~base_ok & ok).sum()),
            "gate_false_overwrites": int((sel_mask & base_ok & ~ok).sum()),
            "gate_false_overwrites_to_glm": int(
                (sel_mask & base_ok & ~ok & (fam_of_idx[pred] == "glm")).sum()
            ),
        }
        if m != "v18_fixed":
            d_ll = ll - ll_fixed
            entry["vs_v18_fixed"] = {
                "ba": paired_ci(v.y, pred, pred_fixed, v.k, boot),
                "nll": mean_ci(d_ll, boot),
            }
        if m not in ("v18_fixed", "const_nll_control"):
            d_ll_c = ll - ll_ctrl
            entry["vs_const_ctrl"] = {
                "ba": paired_ci(v.y, pred, pred_ctrl, v.k, boot),
                "nll": mean_ci(d_ll_c, boot),
            }
        clean_res[m] = entry
        logger.info(
            f"[{base_name}] {m}: BA={entry['oof_ba']:.4f} NLL={entry['oof_nll']:.4f} "
            f"short100_NLL={entry['short100_nll']:.4f} Claude<->GLM={entry['confusions']['claude_glm_total']}"
        )

    # Drifted testlike stress tests across all STRESS_STRUCTURES
    testlike_res = {}
    for st in STRESS_STRUCTURES:
        is_full = st.base >= 1.0 and st.sigma == 0.0
        n_draws = 1 if is_full else stress_draws
        rng = np.random.default_rng(0)
        ba_vs_fixed = {m: [] for m in METHODS if m != "v18_fixed"}
        ll_vs_fixed = {m: [] for m in METHODS if m != "v18_fixed"}
        ba_vs_ctrl = {m: [] for m in METHODS if m not in ("v18_fixed", "const_nll_control")}
        ll_vs_ctrl = {m: [] for m in METHODS if m not in ("v18_fixed", "const_nll_control")}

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
            b_rs = log_softmax(sum(base_weights[km] * lps[km] for km in V18_MEMBERS))
            sel_rs = _glm_top_mask(b_rs, v.labels)
            n_tok_rs = n_tok[rs]
            fold_rs = v.fold[rs]
            y_rs = v.y[rs]
            rows_rs = np.arange(len(rs))

            drift_indices = (1, 2, 3) if is_full else (1 + (draw_i % 3),)
            for d_idx in drift_indices:
                d3b_rs = d3_base_evals[d_idx][rs]
                d3i_rs = d3_int_evals[d_idx][rs]
                d3w_rs = d3_win_evals[d_idx][rs]
                d18_rs = d18_evals[d_idx][rs]

                method_scores = {}
                for m in METHODS:
                    if m == "v18_fixed":
                        delta_rs = V18_GLM_W3 * d3b_rs + V18_GLM_W18 * d18_rs
                    elif m in ("const_nll_control", "len_interact_rbf", "winsor_rbf"):
                        p_mat = np.array([fold_params[m][f] for f in fold_rs], dtype=np.float64)
                        d3_sel = {
                            "const_nll_control": d3b_rs,
                            "len_interact_rbf": d3i_rs,
                            "winsor_rbf": d3w_rs,
                        }[m]
                        delta_rs = p_mat[:, 0:1] * d3_sel + p_mat[:, 1:2] * d18_rs
                    else:
                        d3_sel = d3b_rs if m == "len_binned_cal" else d3i_rs
                        p_mat = np.array([fold_params[m][f] for f in fold_rs], dtype=np.float64)
                        b_rs_idx = _tok_bins(n_tok_rs)
                        w3_row = p_mat[rows_rs, b_rs_idx]
                        delta_rs = w3_row[:, None] * d3_sel + p_mat[:, 9:10] * d18_rs
                        delta_rs[:, g0] += p_mat[rows_rs, 3 + b_rs_idx]
                        delta_rs[:, g1] += p_mat[rows_rs, 6 + b_rs_idx]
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


def _specs_gate_verdict(bases_res: dict) -> dict:
    verdicts = {}
    for m in METHODS:
        if m in ("v18_fixed", "const_nll_control"):
            continue
        refit_ok = True
        for bname in ("v18_refit_plain", "v18_refit_tfidf"):
            nll_ci_hi = bases_res[bname]["clean_oof"][m]["vs_const_ctrl"]["nll"][2]
            drifted_ok = all(
                bases_res[bname]["drifted_testlike"][st.name][m]["vs_const_ctrl"]["ba_delta"]
                >= 0.0
                and bases_res[bname]["drifted_testlike"][st.name][m]["vs_const_ctrl"]["nll_delta"]
                <= 0.0
                for st in STRESS_STRUCTURES[:3]
            )
            if not (nll_ci_hi < 0.0 and drifted_ok):
                refit_ok = False
        verdicts[m] = refit_ok
    return verdicts


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    logger.info(
        "Running Part A: extra per-token feature tests & 40-passage GPU-vs-TPU drift audit"
    )
    part_a = _part_a_per_token_audit()

    logger.info("Loading V18 parts and PB-115 matrices for Part B")
    v = V18Parts()
    rows = np.arange(len(v.y))
    words = np.array([len(str(t).split()) for t in v.text], dtype=float)
    boot = make_prompt_bootstrap(v.prompt, draws)
    tfidf_groups = prompt_groups(v.text)

    x, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    n_tok = x[:, col_names.index("flash:n_tok")].astype(np.float64)

    drift_df = pd.read_csv(DRIFT_CSV)
    rng = np.random.default_rng(42)
    x_evals = [x] + [apply_drift(x, col_names, drift_df, rng) for _ in range(3)]
    x_int_evals = [_augment_len_interact(xe, col_names) for xe in x_evals]

    logger.info(
        "Fitting 5-fold 3-way RBF-SVC (base, len_interact, winsor) and 18-class LR across clean+3 drifts"
    )
    d3_base_evals = oof_glm_3way_llr_multi(x, v.y, v.fold, v.labels, "rbf_svc", 1.0, x_evals)
    d3_int_evals = oof_glm_3way_llr_multi(
        x_int_evals[0], v.y, v.fold, v.labels, "rbf_svc", 1.0, x_int_evals
    )
    d3_win_evals = _oof_winsor_3way_rbf(x, v.y, v.fold, v.labels, 1.0, x_evals)
    d18_evals = oof_glm_18class_multi(x, v.y, v.fold, v.k, 0.02, x_evals)

    fixed_weights = {m: V18[m][0] for m in V18_MEMBERS}
    fixed_temps = {m: V18[m][1] for m in V18_MEMBERS}
    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    base_fixed_plain = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )

    raw_plain = dict(v.lp)
    raw_plain["q8"] = calibrate_native_rows(v.native["q8"], rows, rows, False)
    raw_plain["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, rows, False)
    refit_plain = nested_cv_base_calibration(raw_plain, V18_MEMBERS, v.y, v.fold)

    raw_tfidf = dict(v.lp)
    raw_tfidf["q8"] = calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True)
    raw_tfidf["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True)
    refit_tfidf = nested_cv_base_calibration(raw_tfidf, V18_MEMBERS, v.y, v.fold)

    bases_res = {
        "v18_fixed_plain": _eval_base(
            "v18_fixed_plain",
            base_fixed_plain,
            v,
            words,
            tfidf_groups,
            d3_base_evals,
            d3_int_evals,
            d3_win_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            None,
            fixed_weights,
            fixed_temps,
            False,
            False,
        ),
        "v18_refit_plain": _eval_base(
            "v18_refit_plain",
            refit_plain["oof_lp"],
            v,
            words,
            tfidf_groups,
            d3_base_evals,
            d3_int_evals,
            d3_win_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            raw_plain,
            refit_plain["mean_w_eff"],
            {m: float(refit_plain["mean_temps"][m]) for m in V18_MEMBERS},
            True,
            False,
        ),
        "v18_refit_tfidf": _eval_base(
            "v18_refit_tfidf",
            refit_tfidf["oof_lp"],
            v,
            words,
            tfidf_groups,
            d3_base_evals,
            d3_int_evals,
            d3_win_evals,
            d18_evals,
            n_tok,
            boot,
            stress_draws,
            raw_tfidf,
            refit_tfidf["mean_w_eff"],
            {m: float(refit_tfidf["mean_temps"][m]) for m in V18_MEMBERS},
            True,
            True,
        ),
    }

    verdicts = _specs_gate_verdict(bases_res)
    logger.info(f"SPECS.md §6.3 pass flags: {verdicts}")

    out = {
        "note": "Aggregate metrics only (no passage text). GroupKFold(5) by prompt_id.",
        "gemma4_unused_here": GEMMA4_RUN,
        "part_a_per_token_extra": part_a,
        "part_b_pb115_length_eval": bases_res,
        "passes_specs_6_3": verdicts,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "glm_short_eval_v18.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path}")


if __name__ == "__main__":
    app()
