"""Tier A zero-GPU benchmarks on V25 5-fold nested OOF predictions.

Evaluates four zero-GPU upgrades on top of V25 (``V24 + 5-fold ATLAS-4B clipped_ll pre_glm
top4_budget40``), under strict ``GroupKFold(5)`` by ``prompt_id``, 2,000-prompt bootstraps,
3 full-115-col drifted ``STRESS_STRUCTURES``, Dirichlet prior shifts, and ``<10``-token OOD:

  * A1: GLM head sweep (``hybrid_rbf_svc`` vs ``hybrid_winsor_rbf_svc``, ``llr_cap``, ``w3``)
  * A2: Uniform-target KL-relaxed Unbalanced Optimal Transport (P^2OT, arXiv:2401.09825)
  * A3a: Shrinkage-anchored Bayesian hierarchical stacker on ``[log_words, entropy, margin]``
  * A3b: Selection-Safe Conformal adaptive top-k gating for ATLAS forward-pass savings

    uv run python -m name_that_llm.modeling.tier_a_v25_eval
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import fit_glm_head, glm_log_delta
from name_that_llm.modeling.ambiguity_audit import (
    GEMMA4_RUN,
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _glm_top_mask,
)
from name_that_llm.modeling.atlas_blend import apply_atlas_update
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    apply_drift,
    calibrate_native_rows,
    fit_temperature,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import load_run
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.native_member import prompt_groups

app = typer.Typer()

CONCENTRATIONS = (None, 10.0, 5.0, 3.0, 1.0)


def uot_uniform(
    proba: np.ndarray,
    tau_ratio: float = 0.5,
    strength: float = 0.1,
    n_iter: int = 50,
) -> np.ndarray:
    """Uniform-target KL-relaxed Unbalanced Optimal Transport (P^2OT-style)."""
    if strength <= 0:
        return proba
    n, k = proba.shape
    p0 = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    p0 = p0 / p0.sum(axis=1, keepdims=True)
    q = p0.copy()
    target = n / k
    for _ in range(n_iter):
        col_sum = np.clip(q.sum(axis=0, keepdims=True), 1e-12, None)
        q = q * ((target / col_sum) ** tau_ratio)
        q = q / np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)
    logp = (1.0 - strength) * np.log(p0) + strength * np.log(np.clip(q, 1e-12, 1.0))
    logp = logp - logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def _min_class_recall(y_idx: np.ndarray, pred_idx: np.ndarray, k: int) -> float:
    support = np.bincount(y_idx, minlength=k)
    hits = np.bincount(y_idx[pred_idx == y_idx], minlength=k)
    present = support > 0
    return float(np.min(hits[present] / support[present]))


def _draw_prior_shift_indices(
    y: np.ndarray, n_cls: int, conc: float | None, n_draw: int, rng: np.random.Generator
) -> np.ndarray:
    by_c = [np.flatnonzero(y == c) for c in range(n_cls)]
    if conc is None:
        pi = np.full(n_cls, 1.0 / n_cls)
    else:
        pi = rng.dirichlet(np.full(n_cls, conc))
    counts = rng.multinomial(n_draw, pi)
    idx = [
        rng.choice(by_c[c], size=int(counts[c]), replace=True) for c in range(n_cls) if counts[c]
    ]
    return np.concatenate(idx)


def _nll_paired_ci(lp_cand: np.ndarray, lp_ref: np.ndarray, y: np.ndarray, boot: list) -> dict:
    row_r = np.arange(len(y))
    diff_vec = -lp_cand[row_r, y] + lp_ref[row_r, y]
    boots = np.array([float(diff_vec[idx].mean()) for idx in boot])
    return {
        "delta": round(float(diff_vec.mean()), 4),
        "ci95_lo": round(float(np.quantile(boots, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(boots, 0.975)), 4),
        "win": round(float((boots < 0).mean()), 4),
    }


def _build_v25_components():
    v = V18Parts()
    labels = v.labels
    n, n_cls = len(v.y), len(labels)
    rows_all = np.arange(n)
    words = np.array([len(t.split()) for t in v.text], dtype=np.float64)
    tfidf_groups = prompt_groups(v.text)

    at_path = (
        INTERIM_DATA_DIR / "atlas_4b_5fold_out" / "atlas_4b_5fold" / "oof_atlas_scores.parquet"
    )
    oof_at = pd.read_parquet(at_path).set_index("id").loc[v.ids]
    assert np.array_equal(oof_at["fold"].to_numpy(), v.fold), "Fold mismatch with V18Parts"
    raw_at = oof_at[[f"clipped_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cen_at = raw_at - raw_at.mean(axis=1, keepdims=True)

    q8_p = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, rows_all, False) / V18["q8"][1]
    )
    wm_p = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, rows_all, False) / V18["wemm4"][1]
    )
    q8_tf = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, tfidf_groups, True) / V18["q8"][1]
    )
    wm_tf = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, tfidf_groups, True) / V18["wemm4"][1]
    )

    gemma_cal = log_softmax(load_run(v, GEMMA4_RUN) / 1.7678)
    w_q14_v24 = V18["q14"][0] - 0.16375
    w_g4_v24 = 0.16375

    base_weights = {
        "svm": float(V18["svm"][0]),
        "mbert": float(V18["mbert"][0]),
        "q14": float(w_q14_v24),
        "gemma4": float(w_g4_v24),
        "q8": float(V18["q8"][0]),
        "wemm4": float(V18["wemm4"][0]),
    }
    lp_base_p = {
        "svm": v.lp["svm"],
        "mbert": v.lp["mbert"],
        "q14": v.lp["q14"],
        "gemma4": gemma_cal,
        "q8": q8_p,
        "wemm4": wm_p,
    }
    lp_base_tf = {**lp_base_p, "q8": q8_tf, "wemm4": wm_tf}

    v24_plain = log_softmax(sum(base_weights[m] * lp_base_p[m] for m in base_weights))
    v24_tfidf = log_softmax(sum(base_weights[m] * lp_base_tf[m] for m in base_weights))

    x_pb, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    drift115 = pd.read_csv(REPORTS_DIR / "glm_drift_columns_115.csv")
    x_drift = [
        apply_drift(x_pb, col_names, drift115, np.random.default_rng(42 + i)) for i in range(3)
    ]

    return {
        "v": v,
        "labels": labels,
        "n": n,
        "n_cls": n_cls,
        "rows_all": rows_all,
        "words": words,
        "tfidf_groups": tfidf_groups,
        "cen_at": cen_at,
        "base_weights": base_weights,
        "lp_base_p": lp_base_p,
        "lp_base_tf": lp_base_tf,
        "v24_plain": v24_plain,
        "v24_tfidf": v24_tfidf,
        "x_pb": x_pb,
        "col_names": col_names,
        "x_drift": x_drift,
    }


def _fit_glm_oof(
    x_pb: np.ndarray,
    x_drift: list[np.ndarray],
    col_names: list[str],
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    *,
    mode: str = "hybrid_rbf_svc",
    llr_cap: float = 2.0,
    w3: float = V18_GLM_W3,
    w18: float = V18_GLM_W18,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    str_y = np.asarray(labels)[y]
    n, n_cls = len(y), len(labels)
    d_glm = np.zeros((n, n_cls), dtype=np.float64)
    d_drift = [np.zeros((n, n_cls), dtype=np.float64) for _ in range(len(x_drift))]
    x_short10 = x_pb.copy()
    tok_idx = col_names.index("flash:n_tok")
    x_short10[:, tok_idx] = 8.0
    if "glm53:n_tok" in col_names:
        x_short10[:, col_names.index("glm53:n_tok")] = 8.0
    d_short10 = np.zeros((n, n_cls), dtype=np.float64)
    for f in range(5):
        fit_m, held_m = fold != f, fold == f
        hd = fit_glm_head(
            x_pb[fit_m], str_y[fit_m], labels, mode=mode, C=1.0, C18=0.02, col_names=col_names
        )
        d_glm[held_m] = glm_log_delta(hd, x_pb[held_m], weight=w3, w18=w18, llr_cap=llr_cap)
        d_short10[held_m] = glm_log_delta(
            hd, x_short10[held_m], weight=w3, w18=w18, llr_cap=llr_cap
        )
        for di, xd in enumerate(x_drift):
            d_drift[di][held_m] = glm_log_delta(
                hd, xd[held_m], weight=w3, w18=w18, llr_cap=llr_cap
            )
    return d_glm, d_drift, d_short10


def _v25_pre_glm_and_post(
    base_lp: np.ndarray,
    cen_at: np.ndarray,
    d_glm: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
):
    """Exact 5-fold nested V25 (`pre_glm clipped_ll top4_budget40`) preserving per-fold updates."""
    uncert_ref = np.exp(base_lp).max(axis=1)
    lp_pre = np.zeros_like(base_lp)
    atlas_delta_only = np.zeros_like(base_lp)
    nested_post = np.zeros_like(base_lp)
    fold_params = []
    for f in range(5):
        tr, va = fold != f, fold == f
        tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
        a = fit_temperature(cen_at[tr_rows], y[tr_rows], lo=0.01, hi=200.0)
        thr = float(np.quantile(uncert_ref[tr_rows], 0.40))

        def _pred(rows: np.ndarray, w_val: float, _a=a, _thr=thr) -> np.ndarray:
            lp_p = apply_atlas_update(base_lp[rows], cen_at[rows], _a, w_val, 4, 0.40, _thr)
            return _apply_glm_delta(lp_p, d_glm[rows], _glm_top_mask(lp_p, labels, 0.30))

        res = minimize(
            lambda w, _tr=tr_rows, _pr=_pred: nll_score(_pr(_tr, float(w[0])), y[_tr]),
            np.array([0.20]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.5)],
        )
        w_opt = float(res.x[0])
        lp_va_pre = apply_atlas_update(base_lp[va_rows], cen_at[va_rows], a, w_opt, 4, 0.40, thr)
        lp_pre[va_rows] = lp_va_pre
        atlas_delta_only[va_rows] = lp_va_pre - base_lp[va_rows]
        nested_post[va_rows] = _pred(va_rows, w_opt)
        fold_params.append({"alpha": round(a, 4), "w": round(w_opt, 4), "thr": round(thr, 4)})
    return lp_pre, atlas_delta_only, nested_post, fold_params


def _stress_eval_posts(
    post_p: list[np.ndarray],
    post_tf: list[np.ndarray],
    v: V18Parts,
    stress_draws: int,
    seed_offset: int = 0,
) -> dict[str, dict[str, float]]:
    """Evaluate 3 drifted 115-col testlike structures given plain and tfidf post log-probs."""
    n_cls = len(v.labels)
    out = {}
    for si, st in enumerate(STRESS_STRUCTURES[:3]):
        bas = []
        rng = np.random.default_rng(700 + seed_offset + si)
        for di in range(stress_draws):
            idx_s, _ = st.draw(v.y, v.prompt, v.text, n_cls, rng)
            lp_src = post_tf[di % len(post_tf)] if st.native_cent else post_p[di % len(post_p)]
            lp = lp_src[idx_s]
            bas.append(balanced_accuracy(v.y[idx_s], lp.argmax(1), n_cls))
        mean_ba = float(np.mean(bas))
        se_ba = float(np.std(bas, ddof=1) / np.sqrt(len(bas)))
        out[st.name] = {"mean_ba": round(mean_ba, 4), "se": round(se_ba, 4)}
    out["mean_drifted_ba"] = round(float(np.mean([out[k]["mean_ba"] for k in out])), 4)
    return out


def _stress_eval_pre(
    lp_pre_plain: np.ndarray,
    lp_pre_tfidf: np.ndarray,
    d_glm_drift: list[np.ndarray],
    v: V18Parts,
    tfidf_groups: np.ndarray,
    stress_draws: int,
    seed_offset: int = 0,
    post_fn=None,
) -> dict[str, dict[str, float]]:
    """Evaluate fixed pre-GLM log-probs across the 3 drifted 115-col testlike structures."""
    del tfidf_groups
    glm_pre_tf = _glm_top_mask(lp_pre_tfidf, v.labels, 0.30)
    glm_pre_p = _glm_top_mask(lp_pre_plain, v.labels, 0.30)
    post_tf = [_apply_glm_delta(lp_pre_tfidf, dg, glm_pre_tf) for dg in d_glm_drift]
    post_p = [_apply_glm_delta(lp_pre_plain, dg, glm_pre_p) for dg in d_glm_drift]
    if post_fn is not None:
        post_tf = [post_fn(x) for x in post_tf]
        post_p = [post_fn(x) for x in post_p]
    return _stress_eval_posts(post_p, post_tf, v, stress_draws, seed_offset=seed_offset)


def eval_a1_glm_sweep(
    comp: dict,
    lp_pre_tf: np.ndarray,
    lp_pre_p: np.ndarray,
    v25_tf: np.ndarray,
    v25_p: np.ndarray,
    boot: list,
    stress_draws: int,
) -> list[dict]:
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    short60 = words < 60
    cl_glm_mask = np.array([c.startswith(("claude-", "glm-")) for c in labels])[v.y]
    mask_tf = _glm_top_mask(lp_pre_tf, labels, 0.30)
    mask_p = _glm_top_mask(lp_pre_p, labels, 0.30)

    configs = [
        ("hybrid_rbf_svc", 2.0, 1.25),
        ("hybrid_rbf_svc", 1.0, 1.25),
        ("hybrid_rbf_svc", 1.25, 1.25),
        ("hybrid_rbf_svc", 1.5, 1.25),
        ("hybrid_rbf_svc", 1.75, 1.25),
        ("hybrid_rbf_svc", 2.5, 1.25),
        ("hybrid_rbf_svc", 1.25, 1.0),
        ("hybrid_rbf_svc", 1.5, 1.0),
        ("hybrid_rbf_svc", 1.5, 1.5),
        ("hybrid_winsor_rbf_svc", 2.0, 1.25),
        ("hybrid_winsor_rbf_svc", 1.5, 1.25),
        ("hybrid_winsor_rbf_svc", 1.25, 1.25),
    ]
    rows = []
    for mode, cap, w3 in configs:
        d_glm, d_drift, d_s10 = _fit_glm_oof(
            comp["x_pb"],
            comp["x_drift"],
            comp["col_names"],
            v.y,
            v.fold,
            labels,
            mode=mode,
            llr_cap=cap,
            w3=w3,
        )
        post_tf = _apply_glm_delta(lp_pre_tf, d_glm, mask_tf)
        post_p = _apply_glm_delta(lp_pre_p, d_glm, mask_p)
        post_s10_tf = _apply_glm_delta(lp_pre_tf, d_s10, mask_tf)
        stress = _stress_eval_pre(
            lp_pre_p, lp_pre_tf, d_drift, v, comp["tfidf_groups"], stress_draws, seed_offset=10
        )
        pred_tf, pred_p = post_tf.argmax(1), post_p.argmax(1)
        rows.append(
            {
                "mode": mode,
                "llr_cap": cap,
                "w3": w3,
                "tfidf_ba": round(balanced_accuracy(v.y, pred_tf, n_cls), 4),
                "tfidf_ba_ci": paired_ci(v.y, pred_tf, v25_tf.argmax(1), n_cls, boot),
                "tfidf_nll": round(nll_score(post_tf, v.y), 4),
                "tfidf_nll_ci": _nll_paired_ci(post_tf, v25_tf, v.y, boot),
                "plain_ba": round(balanced_accuracy(v.y, pred_p, n_cls), 4),
                "plain_nll": round(nll_score(post_p, v.y), 4),
                "short60_ba": round(balanced_accuracy(v.y[short60], pred_tf[short60], n_cls), 4),
                "claude_glm_acc": round(
                    float((pred_tf[cl_glm_mask] == v.y[cl_glm_mask]).mean()), 4
                ),
                "ood_short10_ba": round(balanced_accuracy(v.y, post_s10_tf.argmax(1), n_cls), 4),
                "stress": stress,
            }
        )
    return rows


def eval_a2_uot_sweep(
    comp: dict,
    v25_tf: np.ndarray,
    v25_p: np.ndarray,
    lp_pre_tf: np.ndarray,
    lp_pre_p: np.ndarray,
    d_glm_drift: list[np.ndarray],
    boot: list,
    stress_draws: int,
) -> list[dict]:
    v = comp["v"]
    n_cls = comp["n_cls"]
    p25_tf = np.exp(v25_tf)
    p25_p = np.exp(v25_p)

    # Pre-draw prior-shifted index pools so all (tau, strength) share identical test sets
    rng = np.random.default_rng(2026)
    prior_draws = {}
    for conc in CONCENTRATIONS:
        key = "uniform" if conc is None else f"conc_{conc:g}"
        prior_draws[key] = [
            _draw_prior_shift_indices(v.y, n_cls, conc, 2000, rng) for _ in range(100)
        ]

    grid = [(0.0, 0.0)] + [
        (tau, strg) for tau in (0.10, 0.25, 0.50, 0.75, 1.0) for strg in (0.05, 0.10, 0.15, 0.20)
    ]
    rows = []
    for tau, strg in grid:
        if strg == 0.0:
            out_tf, out_p = p25_tf, p25_p
        else:
            out_tf = uot_uniform(p25_tf, tau_ratio=tau, strength=strg)
            out_p = uot_uniform(p25_p, tau_ratio=tau, strength=strg)
        lp_out_tf = np.log(np.clip(out_tf, 1e-12, 1.0))
        lp_out_p = np.log(np.clip(out_p, 1e-12, 1.0))

        prior_res = {}
        for key, draw_list in prior_draws.items():
            bas, mins = [], []
            for idx in draw_list:
                q = (
                    out_tf[idx]
                    if strg == 0
                    else uot_uniform(p25_tf[idx], tau_ratio=tau, strength=strg)
                )
                pr = q.argmax(1)
                bas.append(balanced_accuracy(v.y[idx], pr, n_cls))
                mins.append(_min_class_recall(v.y[idx], pr, n_cls))
            prior_res[key] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mins)), 4),
            }

        row = {
            "tau_ratio": tau,
            "strength": strg,
            "tfidf_ba": round(balanced_accuracy(v.y, out_tf.argmax(1), n_cls), 4),
            "tfidf_min_rec": round(_min_class_recall(v.y, out_tf.argmax(1), n_cls), 4),
            "tfidf_nll": round(nll_score(lp_out_tf, v.y), 4),
            "tfidf_ba_ci": paired_ci(v.y, out_tf.argmax(1), v25_tf.argmax(1), n_cls, boot),
            "plain_ba": round(balanced_accuracy(v.y, out_p.argmax(1), n_cls), 4),
            "plain_min_rec": round(_min_class_recall(v.y, out_p.argmax(1), n_cls), 4),
            "plain_nll": round(nll_score(lp_out_p, v.y), 4),
            "prior_shift": prior_res,
        }
        if (tau, strg) in ((0.0, 0.0), (0.25, 0.10), (0.50, 0.10), (0.50, 0.15), (1.0, 0.10)):
            post_fn = (
                None
                if strg == 0.0
                else (
                    lambda lp, _t=tau, _s=strg: np.log(
                        np.clip(uot_uniform(np.exp(lp), _t, _s), 1e-12, 1.0)
                    )
                )
            )
            row["stress"] = _stress_eval_pre(
                lp_pre_p,
                lp_pre_tf,
                d_glm_drift,
                v,
                comp["tfidf_groups"],
                stress_draws,
                seed_offset=200,
                post_fn=post_fn,
            )
        rows.append(row)
    return rows


def eval_a3a_stacker(
    comp: dict,
    atlas_delta_tf: np.ndarray,
    atlas_delta_p: np.ndarray,
    d_glm: np.ndarray,
    d_glm_drift: list[np.ndarray],
    v25_tf: np.ndarray,
    v25_p: np.ndarray,
    boot: list,
    stress_draws: int,
) -> list[dict]:
    """Shrinkage-anchored Bayesian hierarchical stacker on V25 members."""
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    short60 = words < 60
    names = list(comp["base_weights"].keys())
    w_prior = np.array([comp["base_weights"][m] for m in names], dtype=np.float64)

    def _fit_and_eval(
        lp_map: dict, at_delta: np.ndarray, ref_lp: np.ndarray, mode_tag: str, sigma: float
    ):
        lp_stack = np.stack([lp_map[m] for m in names], axis=0)  # (6, N, 18)
        base_lp = np.tensordot(w_prior, lp_stack, axes=(0, 0))
        base_lp = log_softmax(base_lp)
        pre_lp = log_softmax(base_lp + at_delta)
        mask_glm = _glm_top_mask(pre_lp, labels, 0.30)
        glm_eff = np.where(mask_glm[:, None], d_glm, 0.0)

        p_base = np.exp(base_lp)
        ent_raw = -(p_base * base_lp).sum(axis=1)
        top2 = -np.partition(-p_base, 1, axis=1)[:, :2]
        margin_raw = top2[:, 0] - top2[:, 1]
        logw_raw = np.log(words)

        feats_raw = np.column_stack([logw_raw, ent_raw, margin_raw])
        nested = np.zeros_like(ref_lp)
        nested_s10 = np.zeros_like(ref_lp)
        beta_norms = []
        stress_lp_list = [np.zeros_like(ref_lp) for _ in d_glm_drift]

        n_terms = len(names) + 2  # 6 base members + atlas_scale + glm_scale
        for f in range(5):
            tr, va = v.fold != f, v.fold == f
            tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
            lo = np.quantile(feats_raw[tr_rows], 0.01, axis=0)
            hi = np.quantile(feats_raw[tr_rows], 0.99, axis=0)
            f_tr = np.clip(feats_raw[tr_rows], lo, hi)
            mu, sd = f_tr.mean(axis=0), np.clip(f_tr.std(axis=0), 1e-6, None)
            z_all = (np.clip(feats_raw, lo, hi) - mu) / sd
            z_s10 = z_all.copy()
            # Simulate OOD <10-token clamped length feature
            z_s10[:, 0] = (lo[0] - mu[0]) / sd[0]

            def _predict(
                rows: np.ndarray, b_flat: np.ndarray, z_mat: np.ndarray, g_mat: np.ndarray
            ) -> np.ndarray:
                b = b_flat.reshape(n_terms, 4)
                x4 = np.column_stack([np.ones(len(rows)), z_mat[rows]])  # (M, 4)
                scales = np.exp(np.clip(x4 @ b.T, -2.0, 2.0))  # (M, 8)
                s_base = scales[:, :6] * w_prior[None, :]  # (M, 6)
                out = (s_base.T[:, :, None] * lp_stack[:, rows, :]).sum(axis=0)
                out = out + scales[:, 6:7] * at_delta[rows]
                out = out + scales[:, 7:8] * g_mat[rows]
                return log_softmax(out)

            reg_coeff = 0.5 / ((sigma**2) * len(tr_rows))

            def _obj(
                b_flat: np.ndarray,
                _tr=tr_rows,
                _z=z_all,
                _g=glm_eff,
                _reg=reg_coeff,
                _pr=_predict,
            ) -> float:
                pred_tr = _pr(_tr, b_flat, _z, _g)
                return nll_score(pred_tr, v.y[_tr]) + _reg * float(np.sum(b_flat * b_flat))

            res = minimize(
                _obj,
                np.zeros(n_terms * 4, dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(-1.5, 1.5)] * (n_terms * 4),
            )
            b_opt = res.x
            beta_norms.append(float(np.linalg.norm(b_opt)))
            nested[va_rows] = _predict(va_rows, b_opt, z_all, glm_eff)
            nested_s10[va_rows] = _predict(va_rows, b_opt, z_s10, glm_eff)
            for di, dg in enumerate(d_glm_drift):
                g_eff_d = np.where(mask_glm[:, None], dg, 0.0)
                stress_lp_list[di][va_rows] = _predict(va_rows, b_opt, z_all, g_eff_d)

        pred = nested.argmax(1)
        return (
            {
                "mode": mode_tag,
                "sigma": sigma,
                "ba": round(balanced_accuracy(v.y, pred, n_cls), 4),
                "ba_ci": paired_ci(v.y, pred, ref_lp.argmax(1), n_cls, boot),
                "nll": round(nll_score(nested, v.y), 4),
                "nll_ci": _nll_paired_ci(nested, ref_lp, v.y, boot),
                "short60_ba": round(balanced_accuracy(v.y[short60], pred[short60], n_cls), 4),
                "ood_short10_lenclamp_ba": round(
                    balanced_accuracy(v.y, nested_s10.argmax(1), n_cls), 4
                ),
                "mean_beta_norm": round(float(np.mean(beta_norms)), 4),
            },
            nested,
            stress_lp_list,
        )

    out_rows = []
    for sigma in (0.02, 0.05, 0.10, 0.20, 0.35):
        r_tf, _, st_tf = _fit_and_eval(comp["lp_base_tf"], atlas_delta_tf, v25_tf, "tfidf", sigma)
        r_p, _, st_p = _fit_and_eval(comp["lp_base_p"], atlas_delta_p, v25_p, "plain", sigma)
        stress = _stress_eval_posts(st_p, st_tf, v, stress_draws, seed_offset=200)
        out_rows.append({"sigma": sigma, "tfidf": r_tf, "plain": r_p, "stress": stress})
    return out_rows


def _adaptive_ks(base_lp: np.ndarray, thr_easy: float, q_aps: float) -> np.ndarray:
    """Selection-safe APS-style candidate count in {0, 2, 3, 4, 6} per row."""
    probs = np.exp(base_lp)
    top1_p = probs.max(axis=1)
    sorted_p = -np.sort(-probs, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    k_raw = np.argmax(cum_p >= q_aps, axis=1) + 1
    ks = np.where(
        top1_p > thr_easy,
        0,
        np.where(k_raw <= 2, 2, np.where(k_raw <= 3, 3, np.where(k_raw <= 4, 4, 6))),
    )
    return ks.astype(np.int64)


def _apply_adaptive_atlas(
    base_lp: np.ndarray, cen_at: np.ndarray, a: float, w: float, ks: np.ndarray
) -> np.ndarray:
    out = base_lp.copy()
    order = np.argsort(-base_lp, axis=1, kind="stable")
    for k_val in (2, 3, 4, 6):
        rows = np.flatnonzero(ks == k_val)
        if not len(rows):
            continue
        cols = order[rows, :k_val]
        sub = a * cen_at[rows[:, None], cols]
        sub = sub - sub.mean(axis=1, keepdims=True)
        out[rows[:, None], cols] += w * sub
    return log_softmax(out)


def eval_a3b_conformal(
    comp: dict, d_glm: np.ndarray, v25_tf: np.ndarray, v25_p: np.ndarray, boot: list
) -> list[dict]:
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]

    # Budgets are mean passes/row on 4,000-row equivalent (V25 top4_b40 = 1.60 -> 6400 passes)
    targets = [("budget_6400", 1.60), ("budget_4800", 1.20), ("budget_3600", 0.90)]
    results = []
    for mode_name, base_lp, ref_lp in (
        ("tfidf", comp["v24_tfidf"], v25_tf),
        ("plain", comp["v24_plain"], v25_p),
    ):
        for bname, target_passes in targets:
            nested = np.zeros_like(base_lp)
            mean_passes = []
            for f in range(5):
                tr, va = v.fold != f, v.fold == f
                tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
                a = fit_temperature(comp["cen_at"][tr_rows], v.y[tr_rows], lo=0.01, hi=200.0)
                top1_tr = np.exp(base_lp[tr_rows]).max(axis=1)
                best_cfg = None
                for easy_q in (0.35, 0.45, 0.55, 0.65, 0.72):
                    thr_easy = float(np.quantile(top1_tr, easy_q))
                    # binary search q_aps to match target mean passes <= target_passes
                    lo_q, hi_q = 0.50, 0.995
                    for _ in range(18):
                        mid = 0.5 * (lo_q + hi_q)
                        ks_try = _adaptive_ks(base_lp[tr_rows], thr_easy, mid)
                        if float(ks_try.mean()) > target_passes:
                            hi_q = mid
                        else:
                            lo_q = mid
                    q_aps = lo_q
                    ks_tr = _adaptive_ks(base_lp[tr_rows], thr_easy, q_aps)

                    def _pred_tr(
                        w_val: float, _ks=ks_tr, _a=a, _tr=tr_rows, _bl=base_lp
                    ) -> np.ndarray:
                        lp_p = _apply_adaptive_atlas(_bl[_tr], comp["cen_at"][_tr], _a, w_val, _ks)
                        return _apply_glm_delta(
                            lp_p, d_glm[_tr], _glm_top_mask(lp_p, labels, 0.30)
                        )

                    res = minimize(
                        lambda w, _fn=_pred_tr, _tr=tr_rows: nll_score(_fn(float(w[0])), v.y[_tr]),
                        np.array([0.22]),
                        method="L-BFGS-B",
                        bounds=[(0.0, 1.5)],
                    )
                    cand = (float(res.fun), thr_easy, q_aps, float(res.x[0]), a)
                    if best_cfg is None or cand[0] < best_cfg[0]:
                        best_cfg = cand

                _, thr_easy, q_aps, w_opt, a = best_cfg
                ks_va = _adaptive_ks(base_lp[va_rows], thr_easy, q_aps)
                mean_passes.append(float(ks_va.mean()))
                lp_va_pre = _apply_adaptive_atlas(
                    base_lp[va_rows], comp["cen_at"][va_rows], a, w_opt, ks_va
                )
                nested[va_rows] = _apply_glm_delta(
                    lp_va_pre, d_glm[va_rows], _glm_top_mask(lp_va_pre, labels, 0.30)
                )
            pred = nested.argmax(1)
            avg_p = float(np.mean(mean_passes))
            results.append(
                {
                    "mode": mode_name,
                    "budget": bname,
                    "avg_passes_per_row": round(avg_p, 4),
                    "est_t4_min_4k": round(43.0 * (avg_p / 1.60), 1),
                    "ba": round(balanced_accuracy(v.y, pred, n_cls), 4),
                    "ba_ci": paired_ci(v.y, pred, ref_lp.argmax(1), n_cls, boot),
                    "nll": round(nll_score(nested, v.y), 4),
                    "nll_ci": _nll_paired_ci(nested, ref_lp, v.y, boot),
                }
            )
    return results


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    boot = make_prompt_bootstrap(v.prompt, draws)

    d_glm_ref, d_drift_ref, _ = _fit_glm_oof(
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
    lp_pre_tf, at_d_tf, v25_tf, fp_tf = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels
    )
    lp_pre_p, at_d_p, v25_p, fp_p = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels
    )
    v25_tf_ba = round(balanced_accuracy(v.y, v25_tf.argmax(1), n_cls), 4)
    v25_p_ba = round(balanced_accuracy(v.y, v25_p.argmax(1), n_cls), 4)
    logger.info(f"V25 parity check: tfidf={v25_tf_ba:.4f}, plain={v25_p_ba:.4f}")
    assert abs(v25_tf_ba - 0.7572) <= 0.0005, f"Unexpected v25_tfidf BA {v25_tf_ba}"
    assert abs(v25_p_ba - 0.7424) <= 0.0005, f"Unexpected v25_plain BA {v25_p_ba}"

    logger.info("Running A1 (GLM head sweep)...")
    a1 = eval_a1_glm_sweep(comp, lp_pre_tf, lp_pre_p, v25_tf, v25_p, boot, stress_draws)
    logger.info("Running A2 (UOT uniform P^2OT)...")
    a2 = eval_a2_uot_sweep(
        comp, v25_tf, v25_p, lp_pre_tf, lp_pre_p, d_drift_ref, boot, stress_draws
    )
    logger.info("Running A3a (Bayesian hierarchical stacker)...")
    a3a = eval_a3a_stacker(
        comp, at_d_tf, at_d_p, d_glm_ref, d_drift_ref, v25_tf, v25_p, boot, stress_draws
    )
    logger.info("Running A3b (Selection-Safe Conformal top-k)...")
    a3b = eval_a3b_conformal(comp, d_glm_ref, v25_tf, v25_p, boot)

    out = {
        "reference_v25": {
            "tfidf_ba": v25_tf_ba,
            "tfidf_nll": round(nll_score(v25_tf, v.y), 4),
            "plain_ba": v25_p_ba,
            "plain_nll": round(nll_score(v25_p, v.y), 4),
            "fold_params_tfidf": fp_tf,
            "fold_params_plain": fp_p,
        },
        "a1_glm_sweep": a1,
        "a2_uot_uniform": a2,
        "a3a_hierarchical_stacker": a3a,
        "a3b_conformal_topk": a3b,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "tier_a_v25_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
