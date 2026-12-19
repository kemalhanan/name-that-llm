"""Tier B1 evaluation: 5-fold ATLAS Llama-3.2-3B SimPO solo, swap, and cross-backbone stack.

Evaluates ``data/interim/atlas_llama3b_simpo_out/atlas_llama3b_simpo_5fold`` under strict
``GroupKFold(5)`` nesting, 2,000-prompt bootstrap CIs (vs both V25 and V25+Tier A),
Dirichlet prior shifts, ``<60``-word / ``<10``-tok OOD stress, exact dynamic 115-col
drifted ``testlike`` draws, and 2x T4 test runtime projections.

    uv run python -m name_that_llm.modeling.tier_b1_llama3b_eval
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import typer

from name_that_llm.clique_verifier import CLIQUE_SPECS
from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, _apply_glm_delta, _glm_top_mask
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    fit_temperature,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.tier_a_combined_eval import _fit_stacker_nested
from name_that_llm.modeling.tier_a_v25_eval import (
    CONCENTRATIONS,
    _adaptive_ks,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
)

app = typer.Typer()


def _apply_dual_atlas(
    base_lp: np.ndarray,
    cen_a: np.ndarray,
    a: float,
    w_a: float,
    cen_b: np.ndarray,
    b: float,
    w_b: float,
    ks: np.ndarray,
) -> np.ndarray:
    """Bayes candidate-set update combining up to two generative backbones."""
    out = base_lp.copy()
    order = np.argsort(-base_lp, axis=1, kind="stable")
    for k_val in np.unique(ks):
        k_int = int(k_val)
        if k_int <= 0:
            continue
        rows = np.flatnonzero(ks == k_int)
        cols = order[rows, :k_int]
        sub_tot = np.zeros((len(rows), k_int), dtype=np.float64)
        if w_a > 0.0:
            sub_a = a * cen_a[rows[:, None], cols]
            sub_tot = sub_tot + w_a * (sub_a - sub_a.mean(axis=1, keepdims=True))
        if w_b > 0.0:
            sub_b = b * cen_b[rows[:, None], cols]
            sub_tot = sub_tot + w_b * (sub_b - sub_b.mean(axis=1, keepdims=True))
        out[rows[:, None], cols] += sub_tot
    return log_softmax(out)


def _fit_dual_nested(
    base_lp: np.ndarray,
    cen_a: np.ndarray,
    cen_b: np.ndarray,
    d_glm: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    *,
    use_a: bool,
    use_b: bool,
    adaptive_budget: float | None,
):
    """Fit per-fold temperatures, candidate gate, and blend weights without leakage."""
    delta_at = np.zeros_like(base_lp)
    pre_lp = np.zeros_like(base_lp)
    post_lp = np.zeros_like(base_lp)
    params = []

    for f in range(5):
        tr, va = fold != f, fold == f
        tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
        a = fit_temperature(cen_a[tr_rows], y[tr_rows], lo=0.01, hi=200.0) if use_a else 1.0
        b = fit_temperature(cen_b[tr_rows], y[tr_rows], lo=0.01, hi=200.0) if use_b else 1.0
        top1_tr = np.exp(base_lp[tr_rows]).max(axis=1)

        if use_a and use_b:
            bounds = [(0.0, 1.5), (0.0, 1.5)]
            w0 = np.array([0.20, 0.15])
        elif use_a:
            bounds = [(0.0, 1.5), (0.0, 0.0)]
            w0 = np.array([0.22, 0.0])
        else:
            bounds = [(0.0, 0.0), (0.0, 1.5)]
            w0 = np.array([0.0, 0.22])

        if adaptive_budget is None:
            thr = float(np.quantile(top1_tr, 0.40))
            ks_tr = np.where(top1_tr <= thr, 4, 0).astype(np.int64)

            def _obj_fixed(w, _tr=tr_rows, _a=a, _b=b, _ks=ks_tr) -> float:
                lp_p = _apply_dual_atlas(
                    base_lp[_tr], cen_a[_tr], _a, float(w[0]), cen_b[_tr], _b, float(w[1]), _ks
                )
                post = _apply_glm_delta(lp_p, d_glm[_tr], _glm_top_mask(lp_p, labels, 0.30))
                return nll_score(post, y[_tr])

            res = minimize(_obj_fixed, w0, method="L-BFGS-B", bounds=bounds)
            wa, wb = float(res.x[0]), float(res.x[1])
            ks_va = np.where(np.exp(base_lp[va_rows]).max(axis=1) <= thr, 4, 0).astype(np.int64)
            lp_va_pre = _apply_dual_atlas(
                base_lp[va_rows], cen_a[va_rows], a, wa, cen_b[va_rows], b, wb, ks_va
            )
            params.append({"alpha_a": a, "alpha_b": b, "w_a": wa, "w_b": wb, "thr": thr})
        else:
            best = None
            for easy_q in (0.35, 0.45, 0.55, 0.65, 0.72):
                thr_easy = float(np.quantile(top1_tr, easy_q))
                lo_q, hi_q = 0.50, 0.995
                for _ in range(18):
                    mid = 0.5 * (lo_q + hi_q)
                    if (
                        float(_adaptive_ks(base_lp[tr_rows], thr_easy, mid).mean())
                        > adaptive_budget
                    ):
                        hi_q = mid
                    else:
                        lo_q = mid
                q_aps = lo_q
                ks_tr = _adaptive_ks(base_lp[tr_rows], thr_easy, q_aps)

                def _obj_ad(w, _tr=tr_rows, _a=a, _b=b, _ks=ks_tr) -> float:
                    lp_p = _apply_dual_atlas(
                        base_lp[_tr], cen_a[_tr], _a, float(w[0]), cen_b[_tr], _b, float(w[1]), _ks
                    )
                    post = _apply_glm_delta(lp_p, d_glm[_tr], _glm_top_mask(lp_p, labels, 0.30))
                    return nll_score(post, y[_tr])

                res = minimize(_obj_ad, w0, method="L-BFGS-B", bounds=bounds)
                cand = (float(res.fun), thr_easy, q_aps, float(res.x[0]), float(res.x[1]))
                if best is None or cand[0] < best[0]:
                    best = cand
            _, thr_easy, q_aps, wa, wb = best
            ks_va = _adaptive_ks(base_lp[va_rows], thr_easy, q_aps)
            lp_va_pre = _apply_dual_atlas(
                base_lp[va_rows], cen_a[va_rows], a, wa, cen_b[va_rows], b, wb, ks_va
            )
            params.append(
                {
                    "alpha_a": a,
                    "alpha_b": b,
                    "w_a": wa,
                    "w_b": wb,
                    "thr_easy": thr_easy,
                    "q_aps": q_aps,
                }
            )

        delta_at[va_rows] = lp_va_pre - base_lp[va_rows]
        pre_lp[va_rows] = lp_va_pre
        post_lp[va_rows] = _apply_glm_delta(
            lp_va_pre, d_glm[va_rows], _glm_top_mask(lp_va_pre, labels, 0.30)
        )

    mean_params = {k: float(np.mean([p[k] for p in params])) for k in params[0]}
    return delta_at, pre_lp, post_lp, mean_params


def _apply_dynamic_dual(
    lp_base_s: np.ndarray,
    lp_map_s: dict[str, np.ndarray],
    cen_a_s: np.ndarray,
    cen_b_s: np.ndarray,
    d_s: np.ndarray,
    words_s: np.ndarray,
    labels: list[str],
    *,
    atlas_params: dict,
    adaptive: bool,
    stacker: dict | None,
) -> np.ndarray:
    """Apply dual ATLAS + optional A3a stacker + GLM delta on a dynamic stress draw."""
    if adaptive:
        ks = _adaptive_ks(lp_base_s, atlas_params["thr_easy"], atlas_params["q_aps"])
    else:
        ks = np.where(np.exp(lp_base_s).max(axis=1) <= atlas_params["thr"], 4, 0).astype(np.int64)
    pre = _apply_dual_atlas(
        lp_base_s,
        cen_a_s,
        atlas_params["alpha_a"],
        atlas_params["w_a"],
        cen_b_s,
        atlas_params["alpha_b"],
        atlas_params["w_b"],
        ks,
    )
    at_delta = pre - lp_base_s
    mask_glm = _glm_top_mask(pre, labels, 0.30)
    glm_eff = np.where(mask_glm[:, None], d_s, 0.0)

    if stacker is None:
        return _apply_glm_delta(pre, d_s, mask_glm)

    p_b = np.exp(lp_base_s)
    ent = -(p_b * lp_base_s).sum(axis=1)
    top2 = -np.partition(-p_b, 1, axis=1)[:, :2]
    feats = np.column_stack([np.log(words_s), ent, top2[:, 0] - top2[:, 1]])
    z = (np.clip(feats, stacker["lo"], stacker["hi"]) - stacker["mu"]) / stacker["sd"]
    x4 = np.column_stack([np.ones(len(words_s)), z])
    scales = np.exp(np.clip(x4 @ stacker["b"].T, -2.0, 2.0))
    s_base = scales[:, :6] * stacker["w_prior"][None, :]
    lp_stack = np.stack([lp_map_s[m] for m in stacker["names"]], axis=0)
    out = (s_base.T[:, :, None] * lp_stack).sum(axis=0)
    out = out + scales[:, 6:7] * at_delta + scales[:, 7:8] * glm_eff
    return log_softmax(out)


def _eval_ood_short10_dual(
    lp_map: dict[str, np.ndarray],
    base_weights: dict[str, float],
    at_delta: np.ndarray,
    d_glm: np.ndarray,
    words: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    sigma: float = 0.05,
) -> float:
    """Nested OOD <10-token length-clamped check for the A3a stacker."""
    names = list(base_weights.keys())
    w_prior = np.array([base_weights[m] for m in names], dtype=np.float64)
    lp_stack = np.stack([lp_map[m] for m in names], axis=0)
    base_lp = log_softmax(np.tensordot(w_prior, lp_stack, axes=(0, 0)))
    pre_lp = log_softmax(base_lp + at_delta)
    glm_eff = np.where(_glm_top_mask(pre_lp, labels, 0.30)[:, None], d_glm, 0.0)
    p_b = np.exp(base_lp)
    ent = -(p_b * base_lp).sum(axis=1)
    top2 = -np.partition(-p_b, 1, axis=1)[:, :2]
    feats = np.column_stack([np.log(words), ent, top2[:, 0] - top2[:, 1]])
    n_terms = len(names) + 2
    out_s10 = np.zeros_like(base_lp)
    for f in range(5):
        tr, va = fold != f, fold == f
        tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
        lo = np.quantile(feats[tr_rows], 0.01, axis=0)
        hi = np.quantile(feats[tr_rows], 0.99, axis=0)
        f_tr = np.clip(feats[tr_rows], lo, hi)
        mu, sd = f_tr.mean(axis=0), np.clip(f_tr.std(axis=0), 1e-6, None)
        z_all = (np.clip(feats, lo, hi) - mu) / sd
        z_s10 = z_all.copy()
        z_s10[:, 0] = (lo[0] - mu[0]) / sd[0]

        def _pred(rows: np.ndarray, bf: np.ndarray, zm: np.ndarray) -> np.ndarray:
            b = bf.reshape(n_terms, 4)
            x4 = np.column_stack([np.ones(len(rows)), zm[rows]])
            scales = np.exp(np.clip(x4 @ b.T, -2.0, 2.0))
            s_base = scales[:, :6] * w_prior[None, :]
            out = (s_base.T[:, :, None] * lp_stack[:, rows, :]).sum(axis=0)
            return log_softmax(
                out + scales[:, 6:7] * at_delta[rows] + scales[:, 7:8] * glm_eff[rows]
            )

        reg = 0.5 / ((sigma**2) * len(tr_rows))
        res = minimize(
            lambda bf, _tr=tr_rows, _reg=reg, _pr=_pred, _z=z_all: (
                nll_score(_pr(_tr, bf, _z), y[_tr]) + _reg * float(np.sum(bf * bf))
            ),
            np.zeros(n_terms * 4, dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5)] * (n_terms * 4),
        )
        out_s10[va_rows] = _pred(va_rows, res.x, z_s10)
    return round(balanced_accuracy(y, out_s10.argmax(1), len(labels)), 4)


def _standalone_diagnostics(
    oof_ll3: pd.DataFrame,
    cen_q4: np.ndarray,
    v,
    v24_tf: np.ndarray,
    labels: list[str],
    q4_meta: dict,
    ll3_meta: dict,
) -> dict:
    """Inspect solo OOF, kimi-k3, in-clique accuracies, error correlation, and T4 projection."""
    n_cls = len(labels)
    variants = {}
    for var in ("mean_ll", "clipped_ll", "sum_ll"):
        raw = oof_ll3[[f"{var}__{c}" for c in labels]].to_numpy(dtype=np.float64)
        cen = raw - raw.mean(axis=1, keepdims=True)
        lp_raw = log_softmax(cen)
        lp_cal = np.zeros_like(cen)
        alphas = []
        for f in range(5):
            tr, va = v.fold != f, v.fold == f
            a = fit_temperature(cen[tr], v.y[tr], lo=0.01, hi=200.0)
            alphas.append(a)
            lp_cal[va] = log_softmax(a * cen[va])
        pred = lp_cal.argmax(1)
        variants[var] = {
            "solo_ba": round(balanced_accuracy(v.y, pred, n_cls), 4),
            "solo_raw_nll": round(nll_score(lp_raw, v.y), 4),
            "solo_cal_nll": round(nll_score(lp_cal, v.y), 4),
            "mean_alpha": round(float(np.mean(alphas)), 4),
            "min_rec": round(_min_class_recall(v.y, pred, n_cls), 4),
        }

    # Compare Llama-3.2-3B clipped_ll and mean_ll vs ATLAS-4B clipped_ll & V24
    raw_l3_clip = oof_ll3[[f"clipped_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cen_l3_clip = raw_l3_clip - raw_l3_clip.mean(axis=1, keepdims=True)
    raw_l3_mean = oof_ll3[[f"mean_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cen_l3_mean = raw_l3_mean - raw_l3_mean.mean(axis=1, keepdims=True)

    p_q4 = cen_q4.argmax(1)
    p_l3 = cen_l3_clip.argmax(1)
    p_l3m = cen_l3_mean.argmax(1)
    p_v24 = v24_tf.argmax(1)

    q4_err = p_q4 != v.y
    l3_err = p_l3 != v.y
    v24_err = p_v24 != v.y
    kimi_idx = labels.index("kimi-k3")
    kimi_mask = v.y == kimi_idx

    cliques = {}
    for cname, cl_labels in CLIQUE_SPECS.items():
        c_idx = np.asarray([labels.index(c) for c in cl_labels], dtype=np.int64)
        mask = np.isin(v.y, c_idx)
        q4_sub = c_idx[cen_q4[np.ix_(mask, c_idx)].argmax(1)]
        l3_sub = c_idx[cen_l3_clip[np.ix_(mask, c_idx)].argmax(1)]
        v24_sub = c_idx[v24_tf[np.ix_(mask, c_idx)].argmax(1)]
        cliques[cname] = {
            "n_rows": int(mask.sum()),
            "qwen4b_in_clique_ba": round(float((q4_sub == v.y[mask]).mean()), 4),
            "llama3b_in_clique_ba": round(float((l3_sub == v.y[mask]).mean()), 4),
            "v24_in_clique_ba": round(float((v24_sub == v.y[mask]).mean()), 4),
            "llama_only_rescues_on_qwen_err": int(
                ((q4_sub != v.y[mask]) & (l3_sub == v.y[mask])).sum()
            ),
            "qwen_only_rescues_on_llama_err": int(
                ((l3_sub != v.y[mask]) & (q4_sub == v.y[mask])).sum()
            ),
        }

    # Linear error correlation across passages & mean per-row logit correlation
    logit_corrs = [float(np.corrcoef(cen_q4[i], cen_l3_clip[i])[0, 1]) for i in range(len(v.y))]
    err_corr = float(np.corrcoef(q4_err.astype(np.float64), l3_err.astype(np.float64))[0, 1])

    # Runtime projection per 4,000 test rows across 2x T4 (GPU 0 holds 3 folds, GPU 1 holds 2 folds)
    q4_eval_s = float(np.mean([q4_meta["folds"][str(k)]["eval_s"] for k in range(5)]))
    l3_eval_s = float(np.mean([ll3_meta["folds"][str(k)]["eval_s"] for k in range(5)]))
    # In DDP during 5-fold training, each fold scored 540 * 18 / 2 = 4,860 passes per GPU
    q4_s_per_pass = q4_eval_s / (540.0 * 18.0 / 2.0)
    l3_s_per_pass = l3_eval_s / (540.0 * 18.0 / 2.0)

    def _proj_min(budget: float, include_q4: bool, include_l3: bool) -> float:
        load_s = (110.0 if include_q4 else 0.0) + (110.0 if include_l3 else 0.0)
        rate = (q4_s_per_pass if include_q4 else 0.0) + (l3_s_per_pass if include_l3 else 0.0)
        return round((load_s + 3.0 * 4000.0 * budget * rate) / 60.0, 1)

    return {
        "variants": variants,
        "kimi_k3": {
            "n_rows": int(kimi_mask.sum()),
            "v24_rec": round(float((p_v24[kimi_mask] == kimi_idx).mean()), 4),
            "qwen4b_clip_rec": round(float((p_q4[kimi_mask] == kimi_idx).mean()), 4),
            "llama3b_clip_rec": round(float((p_l3[kimi_mask] == kimi_idx).mean()), 4),
            "llama3b_mean_rec": round(float((p_l3m[kimi_mask] == kimi_idx).mean()), 4),
        },
        "complementarity_vs_qwen4b": {
            "mean_row_logit_corr": round(float(np.mean(logit_corrs)), 4),
            "error_corr": round(err_corr, 4),
            "v24_errors": int(v24_err.sum()),
            "v24_err_qwen_only_ok": int((v24_err & (~q4_err) & l3_err).sum()),
            "v24_err_llama_only_ok": int((v24_err & q4_err & (~l3_err)).sum()),
            "v24_err_both_ok": int((v24_err & (~q4_err) & (~l3_err)).sum()),
        },
        "cliques": cliques,
        "runtime_proj_4000_min": {
            "qwen4b_mean_eval_s_per_fold": round(q4_eval_s, 1),
            "llama3b_mean_eval_s_per_fold": round(l3_eval_s, 1),
            "qwen4b_s_per_gpu_pass": round(q4_s_per_pass, 4),
            "llama3b_s_per_gpu_pass": round(l3_s_per_pass, 4),
            "v25_qwen4b_b160_min": _proj_min(1.60, True, False),
            "qwen4b_a3b_b120_min": _proj_min(1.20, True, False),
            "llama3b_a3b_b120_min": _proj_min(1.20, False, True),
            "dual_a3b_b120_min": _proj_min(1.20, True, True),
            "dual_a3b_b140_min": _proj_min(1.40, True, True),
        },
    }


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    short60 = words < 60
    cl_glm_mask = np.array([c.startswith(("claude-", "glm-")) for c in labels])[v.y]
    gpt_kimi_mask = np.array([c.startswith(("gpt-", "kimi-")) for c in labels])[v.y]
    kimi_idx = labels.index("kimi-k3")
    kimi_mask = v.y == kimi_idx
    boot = make_prompt_bootstrap(v.prompt, draws)

    q4_meta = json.loads(
        (INTERIM_DATA_DIR / "atlas_4b_5fold_out" / "atlas_4b_5fold" / "meta.json").read_text()
    )
    ll3_dir = INTERIM_DATA_DIR / "atlas_llama3b_simpo_out" / "atlas_llama3b_simpo_5fold"
    ll3_meta = json.loads((ll3_dir / "meta.json").read_text())
    assert ll3_meta["labels"] == list(labels), "Llama-3.2-3B label order mismatch"
    oof_ll3 = pd.read_parquet(ll3_dir / "oof_atlas_scores.parquet").set_index("id").loc[v.ids]
    assert np.array_equal(oof_ll3["fold"].to_numpy(), v.fold), "Llama-3.2-3B fold mismatch"

    cen_l3_clip = oof_ll3[[f"clipped_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cen_l3_clip = cen_l3_clip - cen_l3_clip.mean(axis=1, keepdims=True)
    cen_l3_mean = oof_ll3[[f"mean_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cen_l3_mean = cen_l3_mean - cen_l3_mean.mean(axis=1, keepdims=True)
    assert np.isfinite(cen_l3_clip).all() and np.isfinite(cen_l3_mean).all(), "Non-finite B1 OOF"

    diag = _standalone_diagnostics(
        oof_ll3, comp["cen_at"], v, comp["v24_tfidf"], labels, q4_meta, ll3_meta
    )
    logger.info(f"[solo B1] variants={diag['variants']}")
    logger.info(f"[solo B1] kimi_k3={diag['kimi_k3']} | runtime={diag['runtime_proj_4000_min']}")

    d_glm, d_drift, _ = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )

    # Pre-build exact dynamic StressStructure draws matching tier_a_combined_eval.py
    rng_s = np.random.default_rng(7)
    stress_cache = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        for di in range(stress_draws):
            idx_s, grp_s = st.draw(v.y, v.prompt, v.text, n_cls, rng_s)
            q8_s = log_softmax(
                calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent) / V18["q8"][1]
            )
            wm_s = log_softmax(
                calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                / V18["wemm4"][1]
            )
            lp_map_s = {
                "svm": comp["lp_base_p"]["svm"][idx_s],
                "mbert": comp["lp_base_p"]["mbert"][idx_s],
                "q14": comp["lp_base_p"]["q14"][idx_s],
                "gemma4": comp["lp_base_p"]["gemma4"][idx_s],
                "q8": q8_s,
                "wemm4": wm_s,
            }
            base_s = log_softmax(
                sum(comp["base_weights"][m] * lp_map_s[m] for m in comp["base_weights"])
            )
            items.append((idx_s, lp_map_s, base_s, words[idx_s], di % 3))
        stress_cache[st.name] = items

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(v.y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }

    configs = [
        ("1_v25_ref", True, False, cen_l3_clip, None, False),
        ("2_v25_tier_a_ref", True, False, cen_l3_clip, 1.20, True),
        ("3_swap_llama_clip_b40", False, True, cen_l3_clip, None, False),
        ("4_swap_llama_mean_b40", False, True, cen_l3_mean, None, False),
        ("5_dual_clip_b40", True, True, cen_l3_clip, None, False),
        ("6_dual_clip_a3b_b120", True, True, cen_l3_clip, 1.20, False),
        ("7_dual_clip_a3b_b120_a3a", True, True, cen_l3_clip, 1.20, True),
        ("8_dual_mean_a3b_b120_a3a", True, True, cen_l3_mean, 1.20, True),
        ("9_dual_clip_a3b_b140_a3a", True, True, cen_l3_clip, 1.40, True),
    ]

    evaluated = {}
    ref_v25_tf = ref_v25_p = ref_ta_tf = ref_ta_p = None
    for cname, use_a, use_b, cen_b_mat, budget, use_stack in configs:
        at_d_tf, _, post_tf, ap_tf = _fit_dual_nested(
            comp["v24_tfidf"],
            comp["cen_at"],
            cen_b_mat,
            d_glm,
            v.y,
            v.fold,
            labels,
            use_a=use_a,
            use_b=use_b,
            adaptive_budget=budget,
        )
        at_d_p, _, post_p, ap_p = _fit_dual_nested(
            comp["v24_plain"],
            comp["cen_at"],
            cen_b_mat,
            d_glm,
            v.y,
            v.fold,
            labels,
            use_a=use_a,
            use_b=use_b,
            adaptive_budget=budget,
        )
        if use_stack:
            lp_tf, ms_tf = _fit_stacker_nested(
                comp["lp_base_tf"],
                comp["base_weights"],
                at_d_tf,
                d_glm,
                words,
                v.y,
                v.fold,
                labels,
                0.05,
            )
            lp_p, ms_p = _fit_stacker_nested(
                comp["lp_base_p"],
                comp["base_weights"],
                at_d_p,
                d_glm,
                words,
                v.y,
                v.fold,
                labels,
                0.05,
            )
            ood10_tf = _eval_ood_short10_dual(
                comp["lp_base_tf"],
                comp["base_weights"],
                at_d_tf,
                d_glm,
                words,
                v.y,
                v.fold,
                labels,
                0.05,
            )
        else:
            lp_tf, lp_p, ms_tf, ms_p, ood10_tf = post_tf, post_p, None, None, None

        if ref_v25_tf is None:
            ref_v25_tf, ref_v25_p = lp_tf, lp_p
        elif cname == "2_v25_tier_a_ref":
            ref_ta_tf, ref_ta_p = lp_tf, lp_p

        stress_res = {}
        adaptive = budget is not None
        for st in STRESS_STRUCTURES[:3]:
            ap = ap_tf if st.native_cent else ap_p
            ms = (ms_tf if st.native_cent else ms_p) if use_stack else None
            bas, nlls = [], []
            for idx_s, lp_map_s, base_s, w_s, di3 in stress_cache[st.name]:
                post_s = _apply_dynamic_dual(
                    base_s,
                    lp_map_s,
                    comp["cen_at"][idx_s],
                    cen_b_mat[idx_s],
                    d_drift[di3][idx_s],
                    w_s,
                    labels,
                    atlas_params=ap,
                    adaptive=adaptive,
                    stacker=ms,
                )
                bas.append(balanced_accuracy(v.y[idx_s], post_s.argmax(1), n_cls))
                nlls.append(nll_score(post_s, v.y[idx_s]))
            stress_res[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "se_ba": round(float(np.std(bas, ddof=1) / np.sqrt(len(bas))), 4),
                "mean_nll": round(float(np.mean(nlls)), 4),
            }
        stress_res["mean_drifted_ba"] = round(
            float(np.mean([stress_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )

        p_probs = np.exp(lp_tf)
        prior_res = {}
        for pk, dlist in prior_draws.items():
            bas, mins = [], []
            for idx in dlist:
                pr = p_probs[idx].argmax(1)
                bas.append(balanced_accuracy(v.y[idx], pr, n_cls))
                mins.append(_min_class_recall(v.y[idx], pr, n_cls))
            prior_res[pk] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mins)), 4),
            }

        pred_tf, pred_p = lp_tf.argmax(1), lp_p.argmax(1)
        ta_tf_ref = ref_ta_tf if ref_ta_tf is not None else ref_v25_tf
        ta_p_ref = ref_ta_p if ref_ta_p is not None else ref_v25_p
        evaluated[cname] = {
            "params_tfidf": {k: round(val, 4) for k, val in ap_tf.items()},
            "params_plain": {k: round(val, 4) for k, val in ap_p.items()},
            "tfidf_ba": round(balanced_accuracy(v.y, pred_tf, n_cls), 4),
            "tfidf_ba_ci_vs_v25": paired_ci(v.y, pred_tf, ref_v25_tf.argmax(1), n_cls, boot),
            "tfidf_ba_ci_vs_tier_a": paired_ci(v.y, pred_tf, ta_tf_ref.argmax(1), n_cls, boot),
            "tfidf_min_rec": round(_min_class_recall(v.y, pred_tf, n_cls), 4),
            "tfidf_nll": round(nll_score(lp_tf, v.y), 4),
            "tfidf_nll_ci_vs_v25": _nll_paired_ci(lp_tf, ref_v25_tf, v.y, boot),
            "tfidf_nll_ci_vs_tier_a": _nll_paired_ci(lp_tf, ta_tf_ref, v.y, boot),
            "plain_ba": round(balanced_accuracy(v.y, pred_p, n_cls), 4),
            "plain_ba_ci_vs_v25": paired_ci(v.y, pred_p, ref_v25_p.argmax(1), n_cls, boot),
            "plain_ba_ci_vs_tier_a": paired_ci(v.y, pred_p, ta_p_ref.argmax(1), n_cls, boot),
            "plain_nll": round(nll_score(lp_p, v.y), 4),
            "short60_ba": round(balanced_accuracy(v.y[short60], pred_tf[short60], n_cls), 4),
            "ood_short10_lenclamp_ba": ood10_tf,
            "claude_glm_acc": round(float((pred_tf[cl_glm_mask] == v.y[cl_glm_mask]).mean()), 4),
            "gpt_kimi_acc": round(float((pred_tf[gpt_kimi_mask] == v.y[gpt_kimi_mask]).mean()), 4),
            "kimi_k3_rec": round(float((pred_tf[kimi_mask] == kimi_idx).mean()), 4),
            "stress": stress_res,
            "prior_shift": prior_res,
        }
        logger.info(
            f"[{cname}] tfidf={evaluated[cname]['tfidf_ba']:.4f} (nll={evaluated[cname]['tfidf_nll']:.4f}) "
            f"| plain={evaluated[cname]['plain_ba']:.4f} | drifted={stress_res['mean_drifted_ba']:.4f} "
            f"| w_a={ap_tf['w_a']:.3f}, w_b={ap_tf['w_b']:.3f}"
        )

    out = {"standalone": diag, "configs": evaluated, "elapsed_s": round(time.time() - t0, 1)}
    out_path = REPORTS_DIR / "tier_b1_llama3b_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
